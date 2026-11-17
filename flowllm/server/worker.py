"""Child process for one job. stdout is a stream of JSON lines.

The parent kills this process group to cancel. A download that dies here
leaves the hub's ``.incomplete`` blob, and the next download resumes it.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading

from .errors import Cancelled, HubError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="flowllm.server.worker")
    sub = parser.add_subparsers(dest="command", required=True)

    download = sub.add_parser("download")
    download.add_argument("--id", required=True)
    download.add_argument("--prepare", action="store_true")
    download.add_argument("--quant", default=None)

    prepare = sub.add_parser("prepare")
    prepare.add_argument("--source", required=True)
    prepare.add_argument("--quant", default=None)

    selftest = sub.add_parser("selftest")
    selftest.add_argument("--mode", required=True, choices=("quick", "decode", "big"))
    selftest.add_argument("--size", default="14b", choices=("14b", "32b", "moe"))

    tune = sub.add_parser("tune")
    tune.add_argument("--model", required=True)

    bench = sub.add_parser("bench")
    bench.add_argument("--model", required=True)
    bench.add_argument("--tokens", type=int, default=None)

    image = sub.add_parser("image")
    image.add_argument("--prompt", required=True)
    image.add_argument("--model", default=None)
    image.add_argument("--steps", type=int, default=20)
    image.add_argument("--width", type=int, default=1024)
    image.add_argument("--height", type=int, default=1024)

    args = parser.parse_args(argv)
    try:
        if args.command == "download":
            _download(args)
        elif args.command == "prepare":
            _prepare(args)
        elif args.command == "selftest":
            _selftest(args)
        elif args.command == "tune":
            _tune(args)
        elif args.command == "bench":
            _bench(args)
        elif args.command == "image":
            _image(args)
        else:
            raise RuntimeError(f"unknown command {args.command}")
    except Cancelled:
        _out({"type": "error", "message": "cancelled"})
        return 1
    except (HubError, ValueError, FileNotFoundError, RuntimeError) as exc:
        _out({"type": "error", "message": str(exc)})
        return 1
    except Exception as exc:
        _out({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        return 1
    return 0


def _download(args) -> None:
    from .hub import parse_quant, run_download

    quant = parse_quant(args.quant)
    result = run_download(
        args.id,
        on_event=_out,
        cancel=threading.Event(),
        prepare=bool(args.prepare),
        quant=quant,
    )
    _out({"type": "result", **result})


def _prepare(args) -> None:
    from pathlib import Path

    from flowllm.manifest import is_prepared

    from .hub import _prepare_payload, parse_quant, prepare_destination

    source = args.source
    quant = parse_quant(args.quant)
    path = Path(source).expanduser()
    if path.is_dir() and is_prepared(path):
        _out({"type": "result", "path": str(path), "already_prepared": True, "fake": False})
        return
    _out({"type": "log", "line": "prepare_layers reads the checkpoint one layer at a time"})
    if not path.is_dir():
        _out({"type": "log", "line": "the source is not a local directory; prepare_layers will use the hub cache and may download"})

    def on_shard(index, total, name):
        fraction = (index / total) if total else None
        _out(
            {
                "type": "progress",
                "phase": "prepare",
                "fraction": fraction,
                "label": name,
                "bytes_done": None,
                "bytes_total": None,
                "speed": None,
            }
        )

    from flowllm.prepare_layers import prepare_layers

    # A hub id and a local checkpoint both land in ~/FlowLLM/models, so the
    # source folder is never overwritten.
    label = path.name if path.is_dir() else source
    origin = str(path) if path.is_dir() else source
    destination = prepare_destination(label, quant)
    report = prepare_layers(origin, destination, quant=quant, on_shard=on_shard)
    _out({"type": "result", **_prepare_payload(report, destination)})


def _selftest(args) -> None:
    from flowllm.selftest import run_suite

    from .reports import default_dirs

    dest = default_dirs()[0]
    _out({"type": "log", "line": f"selftest mode {args.mode}; this can download weights. Results go to {dest}"})
    report = run_suite(
        quick=args.mode == "quick",
        big=args.size if args.mode == "big" else False,
        decode=args.mode == "decode",
        dest=dest,
        banner=False,
        out=_console(),
    )
    # The suite's own dict. Do not pick numbers out and recompute them.
    _out({"type": "result", "report": report, "fake": False})


def _tune(args) -> None:
    from flowllm.cli import _resolve_mlx

    _out({"type": "log", "line": f"tune {args.model}; this measures the model and can download it"})
    path = _resolve_mlx(args.model)
    if path is not None:
        from flowllm.backends.mlx_tune import entry_for, save_tuned, tune

        best, defaults, trials = tune(path, report=lambda line: _out({"type": "log", "line": str(line)}))
        if best is None:
            raise RuntimeError("no safe configuration; the defaults were not safe here")
        save_tuned(path, entry_for(best, defaults, trials))
        _out(
            {
                "type": "result",
                "model": args.model,
                "tokens_per_second": best.tokens_per_second,
                "label": best.knobs.label(),
                "fake": False,
            }
        )
        return
    from flowllm.tune import tune

    prompt = "Explain what a transformer layer does in two short sentences."
    best, _trials = tune(path=args.model, prompt=prompt, max_new_tokens=8)
    if best is None:
        raise RuntimeError("no config stayed within the agreement floor")
    _out(
        {
            "type": "result",
            "model": args.model,
            "tokens_per_second": best.tokens_per_second,
            "label": best.name,
            "agreement": best.agreement,
            "fake": False,
        }
    )


def _bench(args) -> None:
    from flowllm.benchmark import run_benchmark

    from .reports import default_dirs

    tokens = 16 if args.tokens is None else args.tokens
    _out({"type": "log", "line": f"bench {args.model}; {tokens} new tokens. This can download weights."})
    payload = run_benchmark(model_id=args.model, tokens=tokens, out_dir=default_dirs()[0], console=_console())
    _out(
        {
            "type": "result",
            "model": payload.get("model"),
            "json": payload.get("json"),
            "runs": payload.get("runs"),
            "fake": False,
        }
    )


def _image(args) -> None:
    import json
    import subprocess

    from flowllm import images
    from flowllm.cli import IMAGE_SWAP_LIMIT
    from flowllm.models import MODEL_DIRS
    from flowllm.selftest import MemoryWatch

    from .reports import default_dirs

    python = images.mflux_python()
    if python is None:
        raise FileNotFoundError("mflux is not installed; install it with: uv tool install mflux")
    model = images.resolve(args.model or _only_image(), MODEL_DIRS)
    named = images.default_out(args.prompt)
    target = default_dirs()[0] / "images" / named.name
    target.parent.mkdir(parents=True, exist_ok=True)
    # seed 42 and reserve 6 GB are the defaults of `flowllm image`.
    command = images.command(
        python,
        model,
        args.prompt,
        target,
        width=args.width,
        height=args.height,
        steps=args.steps,
        seed=42,
        reserve_gb=6.0,
    )
    _out({"type": "log", "line": f"image {images.display_name(model)} {args.width}x{args.height} {args.steps} steps"})
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    result = None
    assert proc.stdout is not None
    with MemoryWatch(swap_limit=IMAGE_SWAP_LIMIT, stop=proc.kill) as watch:
        for line in proc.stdout:
            line = line.rstrip()
            if line.startswith("{"):
                try:
                    result = json.loads(line)
                    continue
                except json.JSONDecodeError:
                    pass
            if line:
                _out({"type": "log", "line": line})
        proc.wait()
    if watch.breach:
        raise RuntimeError(f"stopped to protect the Mac: {watch.breach}")
    if proc.returncode != 0 or result is None or not target.is_file():
        raise RuntimeError(f"the image run ended with code {proc.returncode}")
    _out({"type": "result", "path": str(target), "result": result, "fake": False})


def _only_image() -> str:
    from flowllm.images import scan_images
    from flowllm.models import MODEL_DIRS

    found = scan_images(MODEL_DIRS)
    if len(found) == 1:
        return str(found[0])
    if not found:
        raise FileNotFoundError("no image model; pull mflux-community/qwen-image-2512-mflux-q4")
    raise ValueError("more than one image model; pass model")


def _out(event: dict) -> None:
    sys.stdout.write(json.dumps(event, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _console():
    from rich.console import Console

    class _Lines:
        def write(self, text):
            for line in str(text).splitlines():
                clean = line.strip()
                if clean:
                    _out({"type": "log", "line": clean})
            return len(text)

        def flush(self):
            return None

        def isatty(self):
            return False

    return Console(file=_Lines(), force_terminal=False, no_color=True, width=100)


if __name__ == "__main__":
    sys.exit(main())
