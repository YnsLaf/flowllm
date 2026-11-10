"""Runtime: pin what fits, prefetch the rest, and let transformers generate."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from .download import load_tokenizer
from .hardware import Hardware, default_compute_dtype, detect, dtype_name, parse_dtype
from .kv import make_int8_cache
from .manifest import Manifest, is_prepared
from .moe import install_moe
from .packed import PackedEmbedding, PackedLMHead
from .mps_gemv import Gate
from .planner import budgets_for, plan_shards, reclaimable_bytes
from .quant import packed_bytes
from .sparsity import install_cats
from .predictor import (
    PredictorSet,
    coalesce_ranges,
    install_predictor,
    load_predictors,
    swiglu,
)
from .prefetch import Prefetcher
from .profile_clock import add_time, sync_device, use_profile
from .store import ShardStore, read_raw
from .weights import assign_tensors, release_keys, revive_rope


@dataclass
class RuntimeStats:
    experts_ran: int = 0
    experts_skipped: int = 0
    expert_runs: dict[tuple[int, int], int] = field(default_factory=dict)
    seq_lengths: list[int] = field(default_factory=list)
    neuron_fraction: list[float] = field(default_factory=list)
    mlp_cosine: list[float] = field(default_factory=list)
    bundle_reads: int = 0
    profile_s: dict[str, float] = field(default_factory=lambda: {"read": 0.0, "copy": 0.0, "dequant": 0.0, "matmul": 0.0})

    def add_time(self, kind: str, seconds: float) -> None:
        self.profile_s[kind] = self.profile_s.get(kind, 0.0) + float(seconds)

    def note_expert(self, layer: int, expert: int) -> None:
        self.experts_ran += 1
        key = (layer, expert)
        self.expert_runs[key] = self.expert_runs.get(key, 0) + 1

    def reset(self) -> None:
        self.experts_ran = 0
        self.experts_skipped = 0
        self.expert_runs.clear()
        self.seq_lengths.clear()
        self.neuron_fraction.clear()
        self.mlp_cosine.clear()
        self.bundle_reads = 0
        self.profile_s = {"read": 0.0, "copy": 0.0, "dequant": 0.0, "matmul": 0.0}


@dataclass
class Generation:
    sequences: list[int]
    new_token_ids: list[int]
    text: str
    new_tokens: int
    seconds: float
    ttft_seconds: float
    tokens_per_second: float
    disk_loads: int
    disk_bytes: int


class _FiniteLogits(LogitsProcessor):
    """Turn a raw multinomial crash into a dtype/device diagnosis."""

    def __init__(self, dtype: str, device: torch.device):
        self.dtype = dtype
        self.device = device

    def __call__(self, input_ids, scores):
        if torch.isfinite(scores).all():
            return scores
        n_nan = int(torch.isnan(scores).sum().item())
        n_inf = int(torch.isinf(scores).sum().item())
        hint = ""
        if self.device.type == "mps" and self.dtype == "float16":
            hint = (
                " float16 on Apple Silicon overflows on models this deep."
                " Run again with --dtype bfloat16, or --dtype float32."
            )
        raise RuntimeError(
            f"Logits are not finite ({n_nan} NaN, {n_inf} inf)"
            f" on {self.device} in {self.dtype}.{hint}"
        )


class _FirstToken(LogitsProcessor):
    def __init__(self, device: torch.device | None = None):
        self.device = device
        self.when: float | None = None

    def __call__(self, input_ids, scores):
        if self.when is None:
            sync_device(self.device)
            self.when = time.perf_counter()
        return scores


class FlowLLM:
    """A transformers causal LM whose weights are fetched per the memory plan.

    Generation itself is ``model.generate``. KV cache, masks, and sampling stay
    in transformers. FlowLLM only decides where each shard lives and makes
    sure it is on the compute device for the forward that needs it.
    """

    def __init__(
        self,
        path: str | Path,
        device: str | None = None,
        dtype: str | None = None,
        max_ram_bytes: int | None = None,
        max_vram_bytes: int | None = None,
        max_resident_layers: int | None = None,
        kv_bits: int = 16,
        low_memory: bool = False,
        sparse: str | None = None,
        sparse_keep: float = 0.5,
        prefetch: bool = True,
        predictor: bool = False,
        auto_predictor: bool = False,
        predict_budget: float = 0.5,
        measure_sparsity: bool = False,
        attn_implementation: str = "sdpa",
        trace: bool = False,
        trust_remote_code: bool = False,
        on_step=None,
    ):
        directory = Path(path)
        if not is_prepared(directory):
            raise FileNotFoundError(
                f"{directory} has no flowllm.json. Run `flowllm prepare` first."
            )
        self.directory = directory
        self.manifest = Manifest.load(directory)
        self.hardware: Hardware = detect(device)
        self.device = torch.device(self.hardware.device)
        self.dtype = parse_dtype(dtype) if dtype else default_compute_dtype(self.hardware)
        # Packed cost has to be known before the planner runs.
        # CPU uses the native GEMV. MPS keeps the packed bytes on device and
        # uses the Metal GEMV, so the planner must price the file, not bf16.
        self.packed_compute = bool(self.manifest.quant) and self.device.type in {"cpu", "mps"}
        if low_memory and max_resident_layers is None:
            max_resident_layers = 0
        if low_memory and kv_bits == 16:
            kv_bits = 8
        self.low_memory = low_memory
        self.sparse = sparse
        self.sparse_keep = sparse_keep
        self.max_resident_layers = max_resident_layers
        self.kv_bits = kv_bits
        self.prefetch_enabled = prefetch
        self.predict_budget = float(predict_budget)
        self.auto_predictor = auto_predictor
        self.predictor_disabled = False
        self._predictor_probed = False
        self.measure_sparsity = measure_sparsity
        self.trace = trace
        self.stats = RuntimeStats()
        self._cpu_cache: dict[str, dict[str, torch.Tensor]] = {}
        self._expert_hits: dict[int, list[int]] = {}
        self._stage_free: list[torch.Tensor] = []
        self._stage_live: list[torch.Tensor] = []
        self.gate = Gate()

        vram_budget, ram_budget = budgets_for(self.hardware, max_vram_bytes, max_ram_bytes)
        self.plan = plan_shards(
            self.manifest.shards,
            vram_budget,
            ram_budget,
            dtype_bytes=self.dtype.itemsize,
            max_layers=max_resident_layers,
            cost_of=self._shard_cost,
        )
        if self.hardware.unified:
            # One physical pool. A "ram" shard would be a second CPU copy that
            # is copied to the GPU on every token, and the packed embedding is
            # never staged there at all, so it is placed on the device.
            for name, where in self.plan.where.items():
                if where == "ram":
                    self.plan.where[name] = "vram"
        self.pin_budget_bytes = int(self.plan.vram_budget)
        self.weight_bytes = sum(
            self._shard_cost(shard) for shard in self.manifest.shards if shard.kind != "expert"
        )
        self.ram_free_at_plan = int(self.hardware.ram_free)
        self.reclaimable_bytes = int(reclaimable_bytes())
        self.store = ShardStore(directory, self.manifest)
        self.layer_prefetch = Prefetcher(self._load_for_prefetch, enabled=prefetch)
        self.expert_prefetch = Prefetcher(self._load_for_prefetch, enabled=prefetch)
        self.stream_order = [
            shard.name for shard in self.manifest.shards if shard.kind != "expert"
        ]
        self._order_index = {name: i for i, name in enumerate(self.stream_order)}

        self.predictors = PredictorSet(bundle_size=0)
        if predictor:
            loaded = load_predictors(directory, self.device)
            if loaded is None:
                raise FileNotFoundError(
                    f"{directory} has no predictor. Run `flowllm predictor` on it first."
                )
            self.predictors = loaded

        self.model, self.tokenizer = _build_shell(
            directory, attn_implementation, trust_remote_code
        )
        self.attn_implementation = getattr(self.model, "_flow_attn", attn_implementation)
        self.model.eval()
        self.packed_embed = None
        # Packed weights stay packed. CPU multiplies them in the native GEMV.
        # MPS multiplies them in the Metal GEMV. CUDA still expands once.
        if self.packed_compute:
            self._install_packed_io()
        install_moe(self.model, self)
        install_predictor(self.model, self)
        if sparse == "cats":
            install_cats(self.model, sparse_keep)
        self._install_stream_hooks()
        self._pin(on_step)
        if self.manifest.tie_word_embeddings and self.packed_embed is None:
            self.model.tie_weights()
        revive_rope(self.model, self.device)
        self.store.reset_counters()
        self.stats.reset()

    # -- memory movement --------------------------------------------------
    def _shard_cost(self, shard) -> int:
        path = self.directory / shard.file
        if self.packed_compute and path.is_file():
            return path.stat().st_size
        if self.manifest.quant == "int4" and shard.kind in {"embed", "head"}:
            return packed_bytes(shard.numel, "int8")
        if self.packed_compute:
            return packed_bytes(shard.numel, self.manifest.quant)
        if self.manifest.quant and shard.kind in {"embed", "head"}:
            return packed_bytes(shard.numel, self.manifest.quant)
        return shard.numel * self.dtype.itemsize

    def _install_packed_io(self) -> None:
        shard = self.manifest.shard("embed")
        tensors, meta = read_raw(self.directory / shard.file)
        key = next(
            name
            for name in tensors
            if name.endswith("embed_tokens.weight") and not name.endswith("__scale")
        )
        padding = getattr(self.model.config, "pad_token_id", None)
        packed = PackedEmbedding(
            tensors[key],
            tensors[key + "__scale"],
            meta[key],
            self.dtype,
            padding_idx=padding,
        )
        if self.device.type == "mps":
            mode = self.gate.choose(
                tensors[key].to(self.device),
                tensors[key + "__scale"].to(self.device),
                meta[key],
                self.dtype,
                self.device,
                True,
            )
            packed.gemv_mode = mode
            if mode == "expand":
                from .quant import dequantize_tensor

                packed.expanded = dequantize_tensor(
                    tensors[key], tensors[key + "__scale"], meta[key], dtype=self.dtype
                ).to(device=self.device, dtype=self.dtype)
        self.model.model.embed_tokens = packed
        if self.device.type != "cpu":
            packed.to(self.device)
        if self.manifest.tie_word_embeddings:
            self.model.lm_head = PackedLMHead(packed)
        self.packed_embed = packed

    def _pin(self, on_step) -> None:
        # The packed embedding already holds the embed shard, and the head
        # too when the two are tied. An untied head (Qwen2.5-7B) is its own
        # matrix and must still be loaded, or lm_head keeps meta weights.
        owned = set()
        if self.packed_embed is not None:
            owned.add("embed")
            if self.manifest.tie_word_embeddings:
                owned.add("head")
        resident = [
            shard
            for shard in self.manifest.shards
            if self.plan.placement(shard.name) != "disk" and shard.kind not in owned
        ]
        total = len(resident)
        for index, shard in enumerate(resident):
            if on_step is not None:
                on_step(index, total, shard.name)
            if self.packed_compute and shard.kind in {"layer", "expert", "head"}:
                self._pin_packed(shard)
                continue
            tensors = self.store.load(shard.name, skip_neuron_rows=True, dtype=self.dtype)
            where = self.plan.placement(shard.name)
            if where == "vram" or self.device.type == "cpu":
                assign_tensors(self.model, tensors, self.device, self.dtype)
            else:
                self._cpu_cache[shard.name] = _cast_map(tensors, torch.device("cpu"), self.dtype)
        if on_step is not None:
            on_step(total, total, "ready")

    def _pin_packed(self, shard) -> None:
        """Resident quantized layer. Shader only if it matched MPS matmul."""
        from .qlinear import apply_quantized_shard
        from .store import read_raw

        tensors, meta = read_raw(self.directory / shard.file)
        tensors = self._on_device(tensors, pooled=False)
        apply_quantized_shard(
            self.model, tensors, meta, self.device, self.dtype, resident=True, gate=self.gate
        )

    def _install_stream_hooks(self) -> None:
        modules = {
            "embed": self.model.model.embed_tokens,
            "norm": self.model.model.norm,
        }
        if not self.manifest.tie_word_embeddings and hasattr(self.model, "lm_head"):
            modules["lm_head"] = self.model.lm_head
        for index, layer in enumerate(self.model.model.layers):
            modules[f"layer_{index:03d}"] = layer
        for name, module in modules.items():
            if name not in self.plan.where:
                continue
            module.register_forward_pre_hook(self._make_pre(name), with_kwargs=True)
            module.register_forward_hook(self._make_post(name))

    def _make_pre(self, name: str):
        def hook(module, args, kwargs):
            self._ensure_layer(name, module)
            if self.trace and name == "layer_000":
                hidden = args[0] if args else kwargs.get("hidden_states")
                if hidden is not None and hasattr(hidden, "shape") and hidden.ndim >= 2:
                    self.stats.seq_lengths.append(int(hidden.shape[1]))
            if not getattr(module, "_flow_moe", False):
                self._kick_after(name)

        return hook

    def _make_post(self, name: str):
        def hook(module, args, output):
            for linear, previous in getattr(module, "_flow_packed", None) or ():
                linear.forward = previous
            module._flow_packed = None
            keys = getattr(module, "_flow_keys", None)
            if keys:
                release_keys(self.model, keys)
                module._flow_keys = None
            # The layer is finished, so its device buffers can be reused.
            self._recycle_stage()

        return hook

    def _on_device(self, tensors: dict, pooled: bool = False) -> dict:
        """Copy a packed shard into device memory.

        Resident layers own their storage. Streamed layers copy once into a
        buffer that is reused on the next token, instead of allocating a new
        MPS tensor per call. The safetensors read stays mmap'd; this is the
        one device copy, and it is synchronized here so the timer is the
        copy rather than the previous kernel.
        """
        started = time.perf_counter()
        moved = {}
        copied = False
        for key, value in tensors.items():
            if not torch.is_tensor(value) or value.device.type == self.device.type:
                moved[key] = value
                continue
            copied = True
            source = value.detach().contiguous()
            if pooled:
                buf = self._take_stage(source)
                buf.copy_(source, non_blocking=True)
                moved[key] = buf
                self._stage_live.append(buf)
            else:
                moved[key] = source.to(self.device, non_blocking=True)
        if copied:
            sync_device(self.device)
        self.stats.add_time("copy", time.perf_counter() - started)
        return moved

    def _take_stage(self, source: torch.Tensor) -> torch.Tensor:
        for index, buf in enumerate(self._stage_free):
            if buf.shape == source.shape and buf.dtype == source.dtype and buf.device == self.device:
                return self._stage_free.pop(index)
        return torch.empty(source.shape, dtype=source.dtype, device=self.device)

    def _recycle_stage(self) -> None:
        if not self._stage_live:
            return
        self._stage_free.extend(self._stage_live)
        self._stage_live = []

    def _load_for_prefetch(self, name: str):
        # Packed bytes, not a bf16 expansion. The Metal GEMV reads them on
        # device. CUDA still dequantizes; its packed kernel is opt-in.
        started = time.perf_counter()
        if self.packed_compute and self.manifest.quant and self.plan.placement(name) == "disk":
            from .store import read_raw

            path = self.directory / self.manifest.shard(name).file
            from .io_advice import advise_sequential

            advise_sequential(path)
            with self.store._lock:
                self.store.loads += 1
            loaded = read_raw(path)
            self.stats.add_time("read", time.perf_counter() - started)
            return loaded
        loaded = self.store.load(name, dtype=self.dtype)
        self.stats.add_time("read", time.perf_counter() - started)
        return loaded

    def _ensure_layer(self, name: str, module) -> None:
        where = self.plan.placement(name)
        if where == "disk":
            loaded = self.layer_prefetch.take(name)
            if isinstance(loaded, tuple):
                tensors, meta = loaded
                tensors = self._on_device(tensors, pooled=True)
                extra = {
                    key: value
                    for key, value in tensors.items()
                    if key not in meta and not key.endswith("__scale") and not key.endswith(".neuron_rows")
                }
                extra = self._without_sparse_mlp(name, extra)
                trimmed = dict(extra)
                for key, value in tensors.items():
                    if key in meta or key.endswith("__scale") or key.endswith(".neuron_rows"):
                        trimmed[key] = value
                from .qlinear import apply_quantized_shard

                restores, keys = apply_quantized_shard(
                    self.model, trimmed, meta, self.device, self.dtype, resident=False, gate=self.gate
                )
                module._flow_keys = keys
                module._flow_packed = restores
            else:
                tensors = self._without_sparse_mlp(name, loaded)
                module._flow_keys = assign_tensors(self.model, tensors, self.device, self.dtype)
                module._flow_packed = None
        elif where == "ram" and self.device.type != "cpu":
            tensors = self._cpu_cache[name]
            module._flow_keys = assign_tensors(self.model, tensors, self.device, self.dtype)
        else:
            module._flow_keys = None

    def _without_sparse_mlp(self, name: str, tensors: dict[str, torch.Tensor]):
        shard = self.manifest.shard(name)
        if shard.kind != "layer" or shard.layer is None:
            return tensors
        if self.predictors.get(shard.layer) is None:
            return tensors
        if self.plan.placement(name) != "disk":
            return tensors
        return {key: value for key, value in tensors.items() if not _is_dense_mlp_weight(key)}

    def _kick_after(self, name: str) -> None:
        pos = self._order_index.get(name)
        if pos is None:
            return
        for nxt in self.stream_order[pos + 1 :]:
            if self.plan.placement(nxt) == "disk":
                self.layer_prefetch.start(nxt)
                return

    def _kick_first_disk(self) -> None:
        for name in self.stream_order:
            if self.plan.placement(name) == "disk":
                self.layer_prefetch.start(name)
                return

    def materialize(self, name: str, module) -> bool:
        """Load a shard onto the module. True means the caller should release it."""
        where = self.plan.placement(name)
        if where == "vram" or (where == "ram" and self.device.type == "cpu"):
            return False
        if where == "ram":
            assign_tensors(self.model, self._cpu_cache[name], self.device, self.dtype)
            return True
        loader = self.expert_prefetch if "_expert_" in name else self.layer_prefetch
        loaded = loader.take(name)
        if isinstance(loaded, tuple):
            tensors, meta = loaded
            tensors = self._on_device(tensors, pooled=False)
            from .qlinear import apply_quantized_shard

            module._flow_packed, _keys = apply_quantized_shard(
                self.model, tensors, meta, self.device, self.dtype, resident=False, gate=self.gate
            )
        else:
            assign_tensors(self.model, loaded, self.device, self.dtype)
        return True

    def arm_experts(self, layer: int, hits: list[int], num_experts: int) -> None:
        self._expert_hits[layer] = list(hits)
        self.stats.experts_skipped += max(0, num_experts - len(hits))
        if not hits:
            self._kick_after(f"layer_{layer:03d}")
            return
        shard = f"layer_{layer:03d}_expert_{hits[0]:03d}"
        if self.plan.placement(shard) == "disk":
            self.expert_prefetch.start(shard)

    def prefetch_after_expert(self, layer: int, expert_idx: int) -> None:
        hits = self._expert_hits.get(layer, [])
        if expert_idx not in hits:
            return
        pos = hits.index(expert_idx)
        if pos + 1 < len(hits):
            shard = f"layer_{layer:03d}_expert_{hits[pos + 1]:03d}"
            if self.plan.placement(shard) == "disk":
                self.expert_prefetch.start(shard)
            return
        self._kick_after(f"layer_{layer:03d}")

    # -- sparse FFN -------------------------------------------------------
    def sparse_mlp(self, layer: int, mlp, hidden: torch.Tensor) -> torch.Tensor:
        predictor = self.predictors.get(layer)
        if predictor is None:
            return mlp._dense_forward(hidden) if hasattr(mlp, "_dense_forward") else hidden
        index = predictor.select(hidden, self.predict_budget)
        self.stats.neuron_fraction.append(index.numel() / predictor.n_neurons)
        placement = self.plan.placement(f"layer_{layer:03d}")
        if placement == "disk":
            gate_w, up_w, down_w = self._read_neuron_rows(layer, index.tolist())
        else:
            idx = index.to(device=mlp.gate_proj.weight.device)
            gate_w = mlp.gate_proj.weight.index_select(0, idx)
            up_w = mlp.up_proj.weight.index_select(0, idx)
            down_w = mlp.down_proj.weight.index_select(1, idx)
        sparse = swiglu(hidden, gate_w, up_w, down_w, mlp.act_fn)
        if self.measure_sparsity and placement != "disk":
            dense = swiglu(
                hidden,
                mlp.gate_proj.weight,
                mlp.up_proj.weight,
                mlp.down_proj.weight,
                mlp.act_fn,
            )
            self.stats.mlp_cosine.append(_cosine(sparse, dense))
        return sparse

    def _read_neuron_rows(self, layer: int, neurons: list[int]):
        shard = self.manifest.shard(f"layer_{layer:03d}")
        gate = up = rows = None
        for key in shard.keys:
            if _is_dense_mlp_weight(key) and key.endswith("mlp.gate_proj.weight"):
                gate = key
            elif _is_dense_mlp_weight(key) and key.endswith("mlp.up_proj.weight"):
                up = key
            elif _is_dense_mlp_weight(key) and key.endswith("mlp.down_proj.weight"):
                rows = key[: -len(".weight")] + ".neuron_rows"
        if not (gate and up and rows):
            raise KeyError(f"Layer {layer} has no bundled MLP. Fit the predictor first.")
        reader = self.store.open_rows(shard.name)
        try:
            gates, ups, downs = [], [], []
            for start, end in coalesce_ranges(sorted(neurons)):
                gates.append(reader.rows(gate, start, end, dtype=self.dtype))
                ups.append(reader.rows(up, start, end, dtype=self.dtype))
                downs.append(reader.rows(rows, start, end, dtype=self.dtype))
            self.stats.bundle_reads += reader.reads
        finally:
            reader.close()
        down_t = torch.cat(downs, dim=0)
        return torch.cat(gates, dim=0), torch.cat(ups, dim=0), down_t.transpose(0, 1).contiguous()

    # -- generation -------------------------------------------------------
    def _maybe_disable_predictor(self, ids: torch.Tensor) -> None:
        """Drop the learned sparse FFN when a one-token probe is slower than dense."""
        if not self.auto_predictor or self._predictor_probed or not self.predictors.layers:
            return
        self._predictor_probed = True
        sample = ids[:, :1].to(self.device)

        def elapsed():
            started = time.perf_counter()
            with torch.no_grad():
                self.model(sample)
            return time.perf_counter() - started

        sparse_s = elapsed()
        swapped = []
        for layer in self.model.model.layers:
            mlp = getattr(layer, "mlp", None)
            dense = getattr(mlp, "_flow_dense_forward", None) if mlp is not None else None
            if dense is None:
                continue
            swapped.append((mlp, mlp.forward))
            mlp.forward = dense
        dense_s = elapsed()
        if sparse_s <= dense_s * 0.95:
            for mlp, forward in swapped:
                mlp.forward = forward
            self.predictor_disabled = False
            return
        self.predictor_disabled = True

    def prefill(self, input_ids: torch.Tensor):
        self._kick_first_disk()
        with torch.no_grad():
            return self.model(input_ids=input_ids.to(self.device), use_cache=False)

    def generate(
        self,
        prompt: str | None = None,
        input_ids: torch.Tensor | None = None,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 0.9,
        stream: bool = False,
    ):
        ids = self._input_ids(prompt, input_ids)
        prompt_len = int(ids.shape[-1])
        self._maybe_disable_predictor(ids)
        self.store.reset_counters()
        self.stats.reset()
        timer = _FirstToken(self.device)
        sync_device(self.device)
        started = time.perf_counter()
        with use_profile(self.stats.profile_s):
            sequences = self._run_generate(
                ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                timer=timer,
                stream=stream,
            )
        if stream:
            return sequences
        sync_device(self.device)
        finished = time.perf_counter()
        return self._generation(sequences, prompt_len, started, finished, timer)

    def _run_generate(self, ids, max_new_tokens, temperature, top_p, timer, stream):
        pad_id, eos_id = _stop_ids(self.tokenizer, self.model.config)
        kwargs = dict(
            input_ids=ids.to(self.device),
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            use_cache=True,
            logits_processor=LogitsProcessorList([
                timer,
                _FiniteLogits(dtype_name(self.dtype), self.device),
            ]),
            pad_token_id=pad_id,
        )
        if eos_id is not None:
            kwargs["eos_token_id"] = eos_id
        if temperature > 0:
            kwargs["temperature"] = temperature
            kwargs["top_p"] = top_p
        if self.kv_bits in (4, 8):
            kwargs["past_key_values"] = make_int8_cache(self.model.config, bits=self.kv_bits)

        self._kick_first_disk()
        import warnings

        warnings.filterwarnings("ignore", message=".*generation flags are not valid.*")
        if not stream:
            with torch.no_grad():
                output = self.model.generate(**kwargs)
            self._end_lookahead()
            return output

        from threading import Thread

        from transformers import TextIteratorStreamer

        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        kwargs["streamer"] = streamer
        error: list[BaseException] = []

        def run():
            try:
                with torch.no_grad():
                    self.model.generate(**kwargs)
            except BaseException as exc:  # noqa: BLE001 - re-raised on the caller thread
                error.append(exc)
                streamer.text_queue.put(streamer.stop_signal)

        worker = Thread(target=run, name="flowllm-generate")
        worker.start()

        def pieces():
            try:
                yield from streamer
            finally:
                worker.join()
                self._end_lookahead()
                if error:
                    raise error[0]

        return pieces()

    def _generation(self, output, prompt_len, started, finished, timer) -> Generation:
        row = output[0].detach().cpu().tolist()
        new_ids = row[prompt_len:]
        text = ""
        if self.tokenizer is not None:
            text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        elapsed = max(finished - started, 1e-9)
        if timer.when is None:
            ttft = elapsed
            rate = len(new_ids) / elapsed
        else:
            ttft = max(timer.when - started, 0.0)
            decode = max(finished - timer.when, 1e-9)
            rate = ((len(new_ids) - 1) / decode) if len(new_ids) > 1 else (len(new_ids) / elapsed)
        return Generation(
            sequences=row,
            new_token_ids=new_ids,
            text=text,
            new_tokens=len(new_ids),
            seconds=elapsed,
            ttft_seconds=ttft,
            tokens_per_second=rate,
            disk_loads=self.store.loads,
            disk_bytes=self.store.bytes_read,
        )

    def _input_ids(self, prompt, input_ids) -> torch.Tensor:
        if input_ids is not None:
            if input_ids.ndim == 1:
                input_ids = input_ids.unsqueeze(0)
            return input_ids.long()
        if prompt is None:
            raise ValueError("Pass prompt or input_ids.")
        if self.tokenizer is None:
            raise RuntimeError("This checkpoint has no tokenizer. Pass input_ids instead.")
        return self.encode(prompt)

    def encode(self, prompt: str, messages: list[dict] | None = None) -> torch.Tensor:
        tokenizer = self.tokenizer
        if messages and hasattr(tokenizer, "apply_chat_template"):
            try:
                templated = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    return_tensors="pt",
                )
                if hasattr(templated, "input_ids"):
                    return templated.input_ids
                if isinstance(templated, torch.Tensor):
                    return templated
            except Exception:
                prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        return tokenizer(prompt, return_tensors="pt").input_ids

    def _end_lookahead(self) -> None:
        self.layer_prefetch.discard()
        self.expert_prefetch.discard()

    def close(self) -> None:
        self.layer_prefetch.close()
        self.expert_prefetch.close()


def _build_shell(directory: Path, attn_implementation: str, trust_remote_code: bool):
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(directory, trust_remote_code=trust_remote_code)
    last_error = None
    for impl in (attn_implementation, "sdpa", "eager"):
        try:
            config._attn_implementation = impl
        except Exception:
            pass
        try:
            with torch.device("meta"):
                model = AutoModelForCausalLM.from_config(
                    config,
                    attn_implementation=impl,
                    trust_remote_code=trust_remote_code,
                )
            model._flow_attn = impl
            return _finish_shell(model, directory, trust_remote_code)
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Could not build the model shell ({last_error}).")


def _finish_shell(model, directory: Path, trust_remote_code: bool):
    # from_config builds a default GenerationConfig and drops the checkpoint's
    # (repetition penalty, eos list, sampling defaults). generate() would then
    # disagree with transformers on the same weights.
    gen_file = directory / "generation_config.json"
    if gen_file.is_file():
        from transformers import GenerationConfig

        model.generation_config = GenerationConfig.from_pretrained(directory)
    tokenizer = load_tokenizer(directory, trust_remote_code=trust_remote_code)
    return model, tokenizer


def _cast_map(tensors, device, dtype):
    out = {}
    for key, value in tensors.items():
        if value.is_floating_point():
            out[key] = value.to(device=device, dtype=dtype)
        else:
            out[key] = value.to(device=device)
    return out


def _is_dense_mlp_weight(key: str) -> bool:
    if ".experts." in key or "shared_expert" in key:
        return False
    return (
        key.endswith("mlp.gate_proj.weight")
        or key.endswith("mlp.up_proj.weight")
        or key.endswith("mlp.down_proj.weight")
        or key.endswith("mlp.down_proj.neuron_rows")
    )


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    flat_a = a.float().reshape(-1)
    flat_b = b.float().reshape(-1)
    denom = flat_a.norm() * flat_b.norm()
    if float(denom) == 0.0:
        return 1.0
    return float(torch.dot(flat_a, flat_b) / denom)


def _stop_ids(tokenizer, config) -> tuple[int | None, int | None]:
    eos = None
    if tokenizer is not None and tokenizer.eos_token_id is not None:
        eos = int(tokenizer.eos_token_id)
    elif getattr(config, "eos_token_id", None) is not None:
        value = config.eos_token_id
        eos = int(value[0] if isinstance(value, (list, tuple)) else value)
    pad = None
    if tokenizer is not None and tokenizer.pad_token_id is not None:
        pad = int(tokenizer.pad_token_id)
    elif eos is not None:
        pad = eos
    else:
        pad = 0
    return pad, eos
