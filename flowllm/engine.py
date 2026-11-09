"""Runtime: pin what fits, prefetch the rest, and let transformers generate."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from .hardware import Hardware, default_compute_dtype, detect, parse_dtype
from .manifest import Manifest, is_prepared
from .moe import install_moe
from .planner import budgets_for, plan_shards
from .predictor import (
    PredictorSet,
    coalesce_ranges,
    install_predictor,
    load_predictors,
    swiglu,
)
from .prefetch import Prefetcher
from .store import ShardStore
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


class _FirstToken(LogitsProcessor):
    def __init__(self):
        self.when: float | None = None

    def __call__(self, input_ids, scores):
        if self.when is None:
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
        prefetch: bool = True,
        predictor: bool = False,
        predict_budget: float = 0.5,
        measure_sparsity: bool = False,
        attn_implementation: str = "eager",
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
        self.prefetch_enabled = prefetch
        self.predict_budget = float(predict_budget)
        self.measure_sparsity = measure_sparsity
        self.trace = trace
        self.stats = RuntimeStats()
        self._cpu_cache: dict[str, dict[str, torch.Tensor]] = {}
        self._expert_hits: dict[int, list[int]] = {}

        vram_budget, ram_budget = budgets_for(self.hardware, max_vram_bytes, max_ram_bytes)
        self.plan = plan_shards(
            self.manifest.shards,
            vram_budget,
            ram_budget,
            dtype_bytes=self.dtype.itemsize,
        )
        self.store = ShardStore(directory, self.manifest)
        self.layer_prefetch = Prefetcher(self.store.load, enabled=prefetch)
        self.expert_prefetch = Prefetcher(self.store.load, enabled=prefetch)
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
        self.model.eval()
        install_moe(self.model, self)
        install_predictor(self.model, self)
        self._install_stream_hooks()
        self._pin(on_step)
        if self.manifest.tie_word_embeddings:
            self.model.tie_weights()
        revive_rope(self.model, self.device)
        self.store.reset_counters()
        self.stats.reset()

    # -- memory movement --------------------------------------------------
    def _pin(self, on_step) -> None:
        resident = [s for s in self.manifest.shards if self.plan.placement(s.name) != "disk"]
        total = len(resident)
        for index, shard in enumerate(resident):
            if on_step is not None:
                on_step(index, total, shard.name)
            tensors = self.store.load(shard.name, skip_neuron_rows=True)
            where = self.plan.placement(shard.name)
            if where == "vram" or self.device.type == "cpu":
                assign_tensors(self.model, tensors, self.device, self.dtype)
            else:
                self._cpu_cache[shard.name] = _cast_map(tensors, torch.device("cpu"), self.dtype)
        if on_step is not None:
            on_step(total, total, "ready")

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
            keys = getattr(module, "_flow_keys", None)
            if keys:
                release_keys(self.model, keys)
                module._flow_keys = None

        return hook

    def _ensure_layer(self, name: str, module) -> None:
        where = self.plan.placement(name)
        if where == "disk":
            tensors = self._without_sparse_mlp(name, self.layer_prefetch.take(name))
            module._flow_keys = assign_tensors(self.model, tensors, self.device, self.dtype)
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
        assign_tensors(self.model, loader.take(name), self.device, self.dtype)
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
                gates.append(reader.rows(gate, start, end))
                ups.append(reader.rows(up, start, end))
                downs.append(reader.rows(rows, start, end))
            self.stats.bundle_reads += reader.reads
        finally:
            reader.close()
        down_t = torch.cat(downs, dim=0)
        return torch.cat(gates, dim=0), torch.cat(ups, dim=0), down_t.transpose(0, 1).contiguous()

    # -- generation -------------------------------------------------------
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
        self.store.reset_counters()
        self.stats.reset()
        timer = _FirstToken()
        started = time.perf_counter()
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
        finished = time.perf_counter()
        return self._generation(sequences, prompt_len, started, finished, timer)

    def _run_generate(self, ids, max_new_tokens, temperature, top_p, timer, stream):
        pad_id, eos_id = _stop_ids(self.tokenizer, self.model.config)
        kwargs = dict(
            input_ids=ids.to(self.device),
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            use_cache=True,
            logits_processor=LogitsProcessorList([timer]),
            pad_token_id=pad_id,
        )
        if eos_id is not None:
            kwargs["eos_token_id"] = eos_id
        if temperature > 0:
            kwargs["temperature"] = temperature
            kwargs["top_p"] = top_p

        self._kick_first_disk()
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
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    config = AutoConfig.from_pretrained(directory, trust_remote_code=trust_remote_code)
    try:
        config._attn_implementation = attn_implementation
    except Exception:
        pass
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(
            config,
            attn_implementation=attn_implementation,
            trust_remote_code=trust_remote_code,
        )
    # from_config builds a default GenerationConfig and drops the checkpoint's
    # (repetition penalty, eos list, sampling defaults). generate() would then
    # disagree with transformers on the same weights.
    gen_file = directory / "generation_config.json"
    if gen_file.is_file():
        from transformers import GenerationConfig

        model.generation_config = GenerationConfig.from_pretrained(directory)
    try:
        tokenizer = AutoTokenizer.from_pretrained(directory, trust_remote_code=trust_remote_code)
    except Exception:
        tokenizer = None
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
