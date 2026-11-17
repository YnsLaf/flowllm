"""One backend, one process. Writes a JSON result and nothing else to the file."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch
from transformers import LogitsProcessor, LogitsProcessorList


class _FirstToken(LogitsProcessor):
    def __init__(self, device: torch.device | None = None):
        self.device = device
        self.when: float | None = None
        self.steps = 0

    def __call__(self, input_ids, scores):
        if self.when is None:
            _sync(self.device)
            self.when = time.perf_counter()
        self.steps += 1
        return scores


def _mps_allocated(device: torch.device) -> int | None:
    if device.type != "mps":
        return None
    current = getattr(torch.mps, "current_allocated_memory", None)
    if current is None:
        return None
    try:
        return int(current())
    except Exception:
        return None


def _sync(device: torch.device | None) -> None:
    if device is None:
        return
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def main(argv: list[str] | None = None) -> int:
    from .download import quiet_libraries

    quiet_libraries()
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", required=True, choices=("transformers", "flowllm", "airllm", "llamacpp"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--max-ram", default=None)
    parser.add_argument("--max-layers", type=int, default=None)
    parser.add_argument("--low-memory", action="store_true")
    parser.add_argument("--kv-bits", type=int, default=16)
    parser.add_argument("--predictor", action="store_true")
    parser.add_argument("--auto-predictor", action="store_true")
    parser.add_argument("--budget", type=float, default=0.5)
    parser.add_argument("--attn", default="eager")
    parser.add_argument("--draft", default="none", help="llamacpp: draft GGUF for speculative decoding, or none")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(os.cpu_count() or 1)
    try:
        if args.backend == "transformers":
            result = run_transformers(args)
        elif args.backend == "flowllm":
            result = run_flowllm(args)
        elif args.backend == "llamacpp":
            result = run_llamacpp(args)
        else:
            result = run_airllm(args)
        result["status"] = "ok"
    except Exception as exc:
        result = {
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-2000:]}",
        }
    result["peak_rss_bytes"] = result.get("peak_rss_bytes", _peak_rss())
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0 if result["status"] == "ok" else 1


def run_transformers(args) -> dict:
    from .download import load_causal_lm, load_tokenizer

    dtype = _dtype(args.dtype)
    tokenizer = load_tokenizer(args.model)
    model = load_causal_lm(args.model, dtype, attn_implementation="eager")
    model.eval()
    ids = _prompt_ids(tokenizer, args.prompt)
    _warmup_hf(model, ids, tokenizer, args.tokens)
    return _timed_hf(model, tokenizer, ids, args.tokens, dtype=args.dtype)


def run_flowllm(args) -> dict:
    from .engine import FlowLLM

    max_ram = int(args.max_ram) if args.max_ram else None
    dtype = None if args.dtype in {"auto", "default"} else args.dtype
    from .hardware import dtype_name

    engine = FlowLLM(
        args.model,
        dtype=dtype,
        max_ram_bytes=max_ram,
        max_resident_layers=args.max_layers,
        kv_bits=8 if args.low_memory and args.kv_bits == 16 else args.kv_bits,
        low_memory=args.low_memory,
        prefetch=True,
        predictor=args.predictor,
        auto_predictor=args.auto_predictor,
        predict_budget=args.budget,
        attn_implementation=args.attn,
    )
    # One short generate compiles the device kernels. The timed call is the next one.
    engine.generate(prompt=args.prompt, max_new_tokens=max(4, min(8, args.tokens)), temperature=0.0)
    generated = engine.generate(prompt=args.prompt, max_new_tokens=args.tokens, temperature=0.0)
    mps_allocated = _mps_allocated(engine.device)
    modes: dict[str, int] = {}
    gate = getattr(engine, "gate", None)
    if gate is not None:
        for mode in gate.cache.values():
            modes[str(mode)] = modes.get(str(mode), 0) + 1
    engine.close()
    return {
        "tokens_per_second": generated.tokens_per_second,
        "ttft_seconds": generated.ttft_seconds,
        "seconds": generated.seconds,
        "new_tokens": generated.new_tokens,
        "text": generated.text,
        "disk_loads": generated.disk_loads,
        "disk_bytes": generated.disk_bytes,
        "peak_rss_bytes": _peak_rss(),
        "new_token_ids": generated.new_token_ids,
        "dtype": dtype_name(engine.dtype),
        "quant": engine.manifest.quant,
        "kv_bits": engine.kv_bits,
        "pinned": engine.plan.counts(),
        "neuron_fraction": (
            sum(engine.stats.neuron_fraction) / len(engine.stats.neuron_fraction)
            if engine.stats.neuron_fraction
            else None
        ),
        "predictor_disabled": bool(getattr(engine, "predictor_disabled", False)),
        "profile_seconds": {key: float(value) for key, value in engine.stats.profile_s.items()},
        "pin_budget_bytes": int(getattr(engine, "pin_budget_bytes", 0)),
        "weight_bytes": int(getattr(engine, "weight_bytes", 0)),
        "ram_free_bytes": int(getattr(engine, "ram_free_at_plan", 0)),
        "reclaimable_bytes": int(getattr(engine, "reclaimable_bytes", 0)),
        "mps_allocated_bytes": mps_allocated,
        "gemv_modes": modes,
        "profile_per_token": {
            key: float(value) / max(generated.new_tokens, 1)
            for key, value in engine.stats.profile_s.items()
        },
    }


def run_llamacpp(args) -> dict:
    """A GGUF on llama.cpp. tok/s and TTFT are llama.cpp's own counters."""
    from .backends.llamacpp import LlamaCppSession

    max_ram = int(args.max_ram) if args.max_ram else None
    session = LlamaCppSession(Path(args.model), n_ctx=2048, max_ram=max_ram, draft=args.draft)
    try:
        # The first call compiles the Metal pipelines. The timed call is the next one.
        session.generate(args.prompt, max_new_tokens=4, temperature=0.0)
        result = session.generate(args.prompt, max_new_tokens=args.tokens, temperature=0.0)
    finally:
        session.close()
    plan = result["plan"]
    layers = plan.get("n_layers") or 0
    on_gpu = layers if plan["n_gpu_layers"] < 0 else min(layers, int(plan["n_gpu_layers"]))
    return {
        "tokens_per_second": result["tokens_per_second"],
        "ttft_seconds": result["ttft_seconds"],
        "seconds": result["seconds"],
        "new_tokens": result["new_tokens"],
        "text": result["text"],
        "peak_rss_bytes": _peak_rss(),
        "dtype": "gguf",
        "quant": "gguf",
        "pinned": {"vram": on_gpu, "ram": 0, "disk": max(0, layers - on_gpu)},
        "pin_budget_bytes": int(plan.get("pin_budget") or 0),
        "weight_bytes": int(plan.get("file_bytes") or 0),
        "llamacpp_plan": plan,
    }


def run_airllm(args) -> dict:
    import inspect

    from airllm import AutoModel

    dtype = _dtype(args.dtype)
    kwargs = {"device": "cpu", "prefetching": True}
    signature = inspect.signature(AutoModel.from_pretrained)
    if "dtype" in signature.parameters:
        kwargs["dtype"] = dtype
    model = AutoModel.from_pretrained(args.model, **kwargs)
    tokenizer = model.tokenizer
    ids = _prompt_ids(tokenizer, args.prompt)
    _warmup_hf(model, ids, tokenizer, args.tokens)
    measured = _timed_hf(model, tokenizer, ids, args.tokens)
    # Only claim a dtype we actually passed. Otherwise the checkpoint default stands.
    measured["dtype"] = args.dtype if "dtype" in kwargs else "checkpoint-default"
    measured["airllm_kwargs"] = {key: str(value) for key, value in kwargs.items()}
    return measured


def _warmup_hf(model, ids, tokenizer, tokens: int = 8) -> None:
    pad, eos = _stops(tokenizer)
    with torch.no_grad():
        model.generate(
            ids,
            max_new_tokens=max(4, tokens),
            do_sample=False,
            use_cache=True,
            pad_token_id=pad,
            eos_token_id=eos,
        )
    _sync(getattr(model, "device", None))


def _timed_hf(model, tokenizer, ids, tokens, dtype=None) -> dict:
    pad, eos = _stops(tokenizer)
    device = getattr(model, "device", None)
    timer = _FirstToken(device if isinstance(device, torch.device) else None)
    _sync(timer.device)
    started = time.perf_counter()
    with torch.no_grad():
        output = model.generate(
            ids,
            max_new_tokens=tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad,
            eos_token_id=eos,
            logits_processor=LogitsProcessorList([timer]),
        )
    _sync(timer.device)
    finished = time.perf_counter()
    row = output[0].detach().cpu().tolist() if hasattr(output, "shape") else output.sequences[0].detach().cpu().tolist()
    new_ids = row[ids.shape[-1] :]
    text = tokenizer.decode(new_ids, skip_special_tokens=True)
    return {
        **_rates(started, finished, timer.when, len(new_ids)),
        "new_tokens": len(new_ids),
        "text": text,
        "peak_rss_bytes": _peak_rss(),
        "dtype": dtype,
    }


def _rates(started, finished, first, n_new) -> dict:
    elapsed = max(finished - started, 1e-9)
    if first is None:
        return {"seconds": elapsed, "ttft_seconds": elapsed, "tokens_per_second": n_new / elapsed}
    ttft = max(first - started, 0.0)
    decode = max(finished - first, 1e-9)
    rate = ((n_new - 1) / decode) if n_new > 1 else n_new / elapsed
    return {"seconds": elapsed, "ttft_seconds": ttft, "tokens_per_second": rate}


def _prompt_ids(tokenizer, prompt):
    return tokenizer(prompt, return_tensors="pt").input_ids


def _stops(tokenizer):
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    return pad, eos


def _dtype(name: str) -> torch.dtype:
    return {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[name]


def _peak_rss() -> int:
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    import resource

    # Linux reports kilobytes. macOS already reports bytes.
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return rss
    return rss * 1024


if __name__ == "__main__":
    raise SystemExit(main())
