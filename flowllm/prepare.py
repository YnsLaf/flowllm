"""Split a Hugging Face checkpoint into one safetensors file per layer.

Experts are their own files. A later step can quantize the stored matrices
and, optionally, reorder FFN neurons so co-activated ones sit in contiguous
row bundles.
"""

from __future__ import annotations

import gc
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from .download import download_progress, load_causal_lm, load_tokenizer
from .hardware import dtype_name
from .manifest import Manifest, Shard, classify_key, group_keys
from .quant import quant_metadata, split_quantized


def prepare(
    source: str,
    out_dir: str | Path,
    quant: str | None = None,
    storage_dtype: torch.dtype = torch.float16,
    trust_remote_code: bool = False,
    on_shard=None,
    on_download=None,
    console=None,
) -> Manifest:
    """Write ``out_dir`` and return the manifest.

    ``source`` is a Hugging Face repo id or a directory from ``save_pretrained``.
    ``quant`` is ``None``, ``"int8"``, or ``"int4"``.

    A local directory with ``model.safetensors.index.json`` is converted one
    layer at a time, so a sharded 14B or 32B checkpoint is not loaded whole.
    A single-file checkpoint still goes through the loader below.
    """
    source_path = Path(source).expanduser()
    if source_path.is_dir() and (source_path / "model.safetensors.index.json").is_file():
        from .prepare_layers import prepare_layers

        return prepare_layers(
            source,
            out_dir,
            quant=quant,
            storage_dtype=storage_dtype,
            trust_remote_code=trust_remote_code,
            on_shard=on_shard,
            console=console,
        ).manifest

    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shard_dir = out / "shards"
    shard_dir.mkdir()

    from transformers import AutoConfig

    with download_progress(console, on_progress=on_download):
        config = AutoConfig.from_pretrained(source, trust_remote_code=trust_remote_code)
        tokenizer = load_tokenizer(source, trust_remote_code=trust_remote_code)
        model = load_causal_lm(source, storage_dtype, trust_remote_code=trust_remote_code)
    model.eval()
    config.save_pretrained(out)
    if tokenizer is not None:
        tokenizer.save_pretrained(out)
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.save_pretrained(out)

    tie = bool(getattr(config, "tie_word_embeddings", False))
    activations = _collect_activations(model, tokenizer) if _canonical_quant(quant) == "int4" else {}
    named = {name: param.detach() for name, param in model.named_parameters()}
    groups = group_keys(list(named), tie_word_embeddings=tie)

    order = _shard_order(groups)
    shards: list[Shard] = []
    total = len(order)
    for index, name in enumerate(order):
        if on_shard is not None:
            on_shard(index, total, name)
        keys = groups[name]
        tensors = {key: named[key].cpu().contiguous() for key in keys}
        numel = sum(int(tensor.numel()) for tensor in tensors.values())
        stored, meta = split_quantized(tensors, quant, storage_dtype, activations)
        filename = f"shards/{name}.safetensors"
        save_file(stored, str(out / filename), metadata=quant_metadata(meta) or None)
        kind, layer, expert = classify_key(keys[0])
        shards.append(
            Shard(
                name=name,
                file=filename,
                kind=kind,
                keys=keys,
                numel=numel,
                layer=layer,
                expert=expert,
            )
        )
    if on_shard is not None:
        on_shard(total, total, "done")

    manifest = Manifest(
        source=str(source),
        model_type=str(getattr(config, "model_type", "unknown")),
        num_hidden_layers=int(config.num_hidden_layers),
        tie_word_embeddings=tie,
        storage_dtype=dtype_name(storage_dtype),
        quant=_canonical_quant(quant),
        shards=shards,
    )
    manifest.save(out)

    del named, model
    gc.collect()
    return manifest


_CALIBRATION = (
    "The transformer block reads the residual stream, attends over earlier tokens, "
    "and writes an update back. A feed-forward network then processes each position "
    "on its own. Ada Lovelace wrote notes on the Analytical Engine. "
    "A river delta forms where sediment meets the sea. "
    "Quartz watches count the vibrations of a small crystal. "
)


def _collect_activations(model, tokenizer) -> dict:
    """One short forward, kept only for the MLP GPTQ pass."""
    if tokenizer is None:
        return {}
    try:
        ids = tokenizer(_CALIBRATION, return_tensors="pt").input_ids[:, :512]
    except Exception:
        return {}
    captured: dict[str, list] = {}
    hooks = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue

        def hook(mod, inputs, name=name):
            value = inputs[0] if inputs else None
            if torch.is_tensor(value):
                captured.setdefault(name, []).append(value.detach().float().reshape(-1, value.shape[-1]).cpu())

        hooks.append(module.register_forward_pre_hook(hook))
    device = next(model.parameters()).device
    with torch.no_grad():
        model(ids.to(device))
    for handle in hooks:
        handle.remove()
    return {name + ".weight": torch.cat(parts, dim=0)[:512] for name, parts in captured.items() if parts}


def _shard_order(groups: dict[str, list[str]]) -> list[str]:
    def sort_key(name: str):
        if name == "embed":
            return (0, 0, 0, name)
        if name.startswith("layer_"):
            layer = int(name.split("_")[1])
            expert = int(name.split("_")[3]) if "_expert_" in name else -1
            return (1, layer, expert, name)
        if name == "norm":
            return (2, 0, 0, name)
        if name == "lm_head":
            return (3, 0, 0, name)
        return (4, 0, 0, name)

    return sorted(groups, key=sort_key)


def _canonical_quant(quant: str | None) -> str | None:
    if quant is None:
        return None
    key = quant.lower()
    if key in ("8bit", "int8"):
        return "int8"
    if key in ("4bit", "int4"):
        return "int4"
    raise ValueError(f"Unknown quant scheme {quant!r}. Use int8 or int4.")


def neuron_row_key(down_key: str) -> str:
    if not down_key.endswith(".weight"):
        raise ValueError(down_key)
    return down_key[: -len(".weight")] + ".neuron_rows"


def resave_shard_tensors(
    path: Path,
    tensors: dict[str, torch.Tensor],
    quant: str | None,
    storage_dtype: torch.dtype,
) -> None:
    """Rewrite one shard after a neuron permutation."""
    stored, meta = split_quantized(tensors, quant, storage_dtype)
    save_file(stored, str(path), metadata=quant_metadata(meta) or None)
