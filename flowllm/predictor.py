"""Optional FFN sparsity in the spirit of PowerInfer and LLM in a Flash.

Calibration records which SwiGLU neurons fire together. Those neurons are
stored as contiguous row bundles. A tiny two-layer net then picks a budgeted
subset of bundles at runtime. The dense path is unchanged when this is off,
and the degradation is reported as the cosine between the sparse and dense
FFN outputs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .manifest import Manifest, is_prepared
from .prepare import neuron_row_key, resave_shard_tensors
from .store import read_shard

SPEC_NAME = "predictor/spec.json"

_CALIBRATION = (
    "A transformer layer reads the hidden state, mixes tokens with attention, "
    "and writes a new hidden state through a feed-forward network.",
    "The capital of France is Paris, and the river through it is the Seine.",
    "def add(a, b):\n    return a + b\n",
    "Sparse models skip the parameters a given token does not need.",
    "Numbers: 3.14, 2024, 1/2, and 10 kg of apples.",
)


@dataclass
class LayerPredictor:
    layer: int
    hidden: int
    n_neurons: int
    bundle_size: int
    hot: list[int]
    net: nn.Module

    @property
    def n_bundles(self) -> int:
        return (self.n_neurons + self.bundle_size - 1) // self.bundle_size

    def select(self, hidden: torch.Tensor, budget: float) -> torch.Tensor:
        """Neuron indices (on ``hidden.device``) covering about ``budget`` of the FFN."""
        if budget >= 0.999:
            return torch.arange(self.n_neurons, device=hidden.device)
        flat = hidden.detach().float().reshape(-1, hidden.shape[-1])
        if flat.shape[0] > 32:
            flat = flat[:32]
        scores = self.net(flat.to(next(self.net.parameters()).device)).mean(dim=0)
        keep = max(1, int(round(self.n_bundles * budget)))
        chosen: list[int] = []
        for bundle in self.hot:
            if bundle not in chosen:
                chosen.append(int(bundle))
            if len(chosen) >= keep:
                break
        ranking = torch.argsort(scores, descending=True).tolist()
        for bundle in ranking:
            if len(chosen) >= keep:
                break
            if int(bundle) not in chosen:
                chosen.append(int(bundle))
        neurons: list[int] = []
        for bundle in sorted(chosen):
            start = bundle * self.bundle_size
            end = min(start + self.bundle_size, self.n_neurons)
            neurons.extend(range(start, end))
        return torch.tensor(neurons, dtype=torch.long, device=hidden.device)


@dataclass
class PredictorSet:
    bundle_size: int
    layers: dict[int, LayerPredictor] = field(default_factory=dict)

    def get(self, layer: int) -> LayerPredictor | None:
        return self.layers.get(layer)


class BundleNet(nn.Module):
    def __init__(self, hidden: int, width: int, n_bundles: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden, width)
        self.fc2 = nn.Linear(width, n_bundles)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


def bundle_order(active: torch.Tensor, bundle_size: int) -> list[int]:
    """Greedy co-activation order.

    ``active`` is a boolean matrix ``[samples, neurons]``. Neurons that fire
    on the same tokens are placed next to each other, then cut into bundles.
    """
    if active.ndim != 2:
        raise ValueError("active must be [samples, neurons].")
    n_neurons = int(active.shape[1])
    if bundle_size < 1:
        raise ValueError("bundle_size must be positive.")
    flags = active.to(dtype=torch.float32)
    freq = flags.mean(dim=0)
    co = flags.T @ flags
    remaining = set(range(n_neurons))
    order: list[int] = []
    while remaining:
        start = max(remaining, key=lambda i: (float(freq[i]), -i))
        bundle = [start]
        remaining.remove(start)
        scores = co[start].clone()
        while len(bundle) < bundle_size and remaining:
            scores[bundle[-1]] = -1
            for done in range(n_neurons):
                if done not in remaining:
                    scores[done] = -1
            nxt = int(torch.argmax(scores).item())
            if nxt not in remaining:
                break
            bundle.append(nxt)
            remaining.remove(nxt)
            scores = scores + co[nxt]
        order.extend(bundle)
    return order


def coalesce_ranges(indices: list[int]) -> list[tuple[int, int]]:
    """Merge a sorted index list into half-open ranges."""
    if not indices:
        return []
    ranges: list[tuple[int, int]] = []
    start = prev = indices[0]
    for idx in indices[1:]:
        if idx == prev + 1:
            prev = idx
            continue
        ranges.append((start, prev + 1))
        start = prev = idx
    ranges.append((start, prev + 1))
    return ranges


def swiglu(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
    act,
) -> torch.Tensor:
    gate_w = gate_w.to(device=x.device, dtype=x.dtype)
    up_w = up_w.to(device=x.device, dtype=x.dtype)
    down_w = down_w.to(device=x.device, dtype=x.dtype)
    gate = F.linear(x, gate_w)
    up = F.linear(x, up_w)
    return F.linear(act(gate) * up, down_w)


def install_predictor(model, runtime) -> int:
    """Replace dense SwiGLU forwards. MoE blocks are left to :mod:`flowllm.moe`."""
    installed = 0
    for index, layer in enumerate(model.model.layers):
        mlp = getattr(layer, "mlp", None)
        if not _is_dense_swiglu(mlp):
            continue
        if runtime.predictors.get(index) is None:
            continue
        mlp._flow_layer_index = index
        mlp._flow_dense_forward = mlp.forward
        mlp.forward = _make_forward(mlp, index, runtime)
        installed += 1
    return installed


def fit_predictor(
    model_dir: str | Path,
    bundle_size: int = 64,
    epochs: int = 6,
    budget_hint: float = 0.5,
    max_tokens: int = 64,
    texts: tuple[str, ...] | None = None,
    device: str | None = None,
    on_layer=None,
) -> Path:
    """Calibrate ``model_dir`` and rewrite its FFN shards into bundle order.

    The rewrite is an exact permutation of neurons, so a dense forward on the
    rewritten checkpoint matches the original. Sparsity only appears when the
    runtime is asked to use the predictor.
    """
    from .engine import FlowLLM
    from .hardware import parse_dtype

    directory = Path(model_dir)
    if not is_prepared(directory):
        raise FileNotFoundError(f"{directory} is not a prepared flowllm model.")
    spec_path = directory / SPEC_NAME
    if spec_path.exists():
        raise FileExistsError(
            f"{spec_path} already exists. Prepare the model again before refitting."
        )

    manifest = Manifest.load(directory)
    engine = FlowLLM(
        directory,
        device=device,
        dtype=manifest.storage_dtype,
        prefetch=True,
        predictor=False,
    )
    input_ids = _calibration_ids(engine, texts or _CALIBRATION, max_tokens)
    captured = _capture(engine, input_ids)

    storage_dtype = parse_dtype(manifest.storage_dtype)
    layers_meta = {}
    items = sorted(captured.items())
    for done, (layer_idx, (hidden, neuron_act)) in enumerate(items):
        if on_layer is not None:
            on_layer(done, len(items), layer_idx)
        active = _top_fraction(neuron_act, fraction=0.10)
        perm = bundle_order(active, bundle_size)
        reordered = neuron_act[:, perm]
        labels = _bundle_labels(reordered, bundle_size)
        hot = _hot_bundles(labels, rate=0.5)
        net = _train_net(hidden, labels, epochs=epochs)
        _rewrite_layer(directory, manifest, layer_idx, perm, storage_dtype)
        _save_net(directory, layer_idx, net)
        layers_meta[str(layer_idx)] = {
            "hidden": int(hidden.shape[-1]),
            "n_neurons": int(neuron_act.shape[-1]),
            "bundle_size": int(bundle_size),
            "hot": hot,
            "file": f"predictor/layer_{layer_idx:03d}.safetensors",
        }
    if on_layer is not None:
        on_layer(len(items), len(items), -1)

    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(
        json.dumps(
            {
                "version": 1,
                "bundle_size": bundle_size,
                "budget_hint": budget_hint,
                "layers": layers_meta,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    engine.close()
    return spec_path


def load_predictors(directory: Path, device: torch.device) -> PredictorSet | None:
    path = Path(directory) / SPEC_NAME
    if not path.is_file():
        return None
    spec = json.loads(path.read_text(encoding="utf-8"))
    layers: dict[int, LayerPredictor] = {}
    for key, meta in spec["layers"].items():
        layer = int(key)
        n_bundles = (int(meta["n_neurons"]) + int(meta["bundle_size"]) - 1) // int(meta["bundle_size"])
        width = min(128, int(meta["hidden"]))
        net = BundleNet(int(meta["hidden"]), width, n_bundles)
        weights = read_shard(Path(directory) / meta["file"], skip_neuron_rows=False)
        net.fc1.weight = nn.Parameter(weights["fc1.weight"].float(), requires_grad=False)
        net.fc1.bias = nn.Parameter(weights["fc1.bias"].float(), requires_grad=False)
        net.fc2.weight = nn.Parameter(weights["fc2.weight"].float(), requires_grad=False)
        net.fc2.bias = nn.Parameter(weights["fc2.bias"].float(), requires_grad=False)
        net.to(device=device)
        net.eval()
        layers[layer] = LayerPredictor(
            layer=layer,
            hidden=int(meta["hidden"]),
            n_neurons=int(meta["n_neurons"]),
            bundle_size=int(meta["bundle_size"]),
            hot=[int(v) for v in meta["hot"]],
            net=net,
        )
    return PredictorSet(bundle_size=int(spec["bundle_size"]), layers=layers)


def _is_dense_swiglu(module) -> bool:
    if module is None or hasattr(module, "experts"):
        return False
    return all(hasattr(module, name) for name in ("gate_proj", "up_proj", "down_proj", "act_fn"))


def _make_forward(mlp, layer_idx: int, runtime):
    def forward(x):
        return runtime.sparse_mlp(layer_idx, mlp, x)

    return forward


def _capture(engine, input_ids: torch.Tensor) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    captured: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    hooks = []

    def make(index, mlp):
        def pre(module, args):
            module._flow_x = args[0].detach()

        def post(module, args, output):
            x = module._flow_x
            act = mlp.act_fn(F.linear(x, mlp.gate_proj.weight)) * F.linear(x, mlp.up_proj.weight)
            captured[index] = (
                x.reshape(-1, x.shape[-1]).float().cpu(),
                act.reshape(-1, act.shape[-1]).float().cpu(),
            )

        return pre, post

    for index, layer in enumerate(engine.model.model.layers):
        mlp = getattr(layer, "mlp", None)
        if not _is_dense_swiglu(mlp):
            continue
        pre, post = make(index, mlp)
        hooks.append(mlp.register_forward_pre_hook(pre))
        hooks.append(mlp.register_forward_hook(post))
    with torch.no_grad():
        engine.prefill(input_ids)
    for hook in hooks:
        hook.remove()
    return captured


def _calibration_ids(engine, texts: tuple[str, ...], max_tokens: int) -> torch.Tensor:
    tokenizer = engine.tokenizer
    vocab = int(engine.model.config.vocab_size)
    # Toy checkpoints have no text vocabulary. Random ids still exercise the FFN.
    if tokenizer is None or vocab < 1000:
        generator = torch.Generator().manual_seed(0)
        return torch.randint(3, max(4, vocab), (1, max_tokens), generator=generator)
    pieces = []
    for text in texts:
        encoded = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
        pieces.append(encoded)
        if sum(int(p.numel()) for p in pieces) >= max_tokens:
            break
    ids = torch.cat(pieces)[:max_tokens]
    return ids.view(1, -1)


def _top_fraction(acts: torch.Tensor, fraction: float) -> torch.Tensor:
    """Neurons in the top fraction of a token, ignoring ties at zero.

    A threshold of ``>= kth`` marks every zero when only a few neurons fire,
    and the predictor then cannot tell them apart.
    """
    magnitude = acts.abs()
    k = max(1, int(round(magnitude.shape[-1] * fraction)))
    k = min(k, magnitude.shape[-1])
    threshold = torch.topk(magnitude, k, dim=-1).values[..., -1]
    peak = magnitude.amax(dim=-1, keepdim=True).clamp(min=1e-8)
    return (magnitude >= threshold.unsqueeze(-1)) & (magnitude >= 0.01 * peak)


def _bundle_labels(acts: torch.Tensor, bundle_size: int) -> torch.Tensor:
    active = _top_fraction(acts, 0.10)
    n = active.shape[-1]
    n_bundles = (n + bundle_size - 1) // bundle_size
    labels = torch.zeros(active.shape[0], n_bundles)
    for bundle in range(n_bundles):
        start = bundle * bundle_size
        end = min(start + bundle_size, n)
        labels[:, bundle] = active[:, start:end].any(dim=-1).float()
    return labels


def _hot_bundles(labels: torch.Tensor, rate: float) -> list[int]:
    freq = labels.mean(dim=0)
    hot = [(float(freq[i]), int(i)) for i in range(freq.shape[0]) if float(freq[i]) >= rate]
    hot.sort(reverse=True)
    return [index for _, index in hot]


def _train_net(hidden: torch.Tensor, labels: torch.Tensor, epochs: int) -> BundleNet:
    n_bundles = int(labels.shape[-1])
    width = min(128, int(hidden.shape[-1]))
    net = BundleNet(int(hidden.shape[-1]), width, n_bundles)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    net.train()
    for _ in range(max(1, epochs)):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(net(hidden), labels)
        loss.backward()
        opt.step()
    net.eval()
    for param in net.parameters():
        param.requires_grad_(False)
    return net


def _rewrite_layer(directory: Path, manifest: Manifest, layer: int, perm: list[int], dtype) -> None:
    shard = manifest.shard(f"layer_{layer:03d}")
    path = directory / shard.file
    tensors = read_shard(path, skip_neuron_rows=True)
    index = torch.tensor(perm, dtype=torch.long)
    gate_key, up_key, down_key = _mlp_keys(tensors)
    tensors[gate_key] = tensors[gate_key].index_select(0, index).contiguous()
    tensors[up_key] = tensors[up_key].index_select(0, index).contiguous()
    down = tensors[down_key].index_select(1, index).contiguous()
    tensors[down_key] = down
    tensors[neuron_row_key(down_key)] = down.transpose(0, 1).contiguous()
    resave_shard_tensors(path, tensors, manifest.quant, dtype)


def _mlp_keys(tensors: dict[str, torch.Tensor]) -> tuple[str, str, str]:
    gate = up = down = None
    for key in tensors:
        if key.endswith("mlp.gate_proj.weight") and ".experts." not in key and "shared_expert" not in key:
            gate = key
        elif key.endswith("mlp.up_proj.weight") and ".experts." not in key and "shared_expert" not in key:
            up = key
        elif key.endswith("mlp.down_proj.weight") and ".experts." not in key and "shared_expert" not in key:
            down = key
    if not (gate and up and down):
        raise KeyError("Layer shard is missing a dense SwiGLU MLP.")
    return gate, up, down


def _save_net(directory: Path, layer: int, net: BundleNet) -> None:
    from safetensors.torch import save_file

    path = directory / "predictor" / f"layer_{layer:03d}.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {name: param.detach().cpu().contiguous() for name, param in net.state_dict().items()},
        str(path),
    )
