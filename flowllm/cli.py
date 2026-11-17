"""Command line. ``flowllm`` with no arguments prints the banner and the commands."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from . import __version__
from .manifest import Manifest, is_prepared
from .ui import ACCENT, MUTED, console, format_bytes, plan_table, show_banner, welcome

CACHE = Path.home() / ".cache" / "flowllm"


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    parser = build_parser()
    parser.suggestion = suggest_command(argv)
    args = parser.parse_args(argv)
    args.argv = list(argv)
    from .shell import interactive
    from .terminal_theme import TerminalTheme
    from .title import TitleStatus

    try:
        # In Apple's Terminal the tab shows flowllm's look while it runs.
        with TerminalTheme(), TitleStatus():
            if args.command is None:
                if interactive() and not args.no_banner:
                    return _home(console())
                welcome(console(), animate=False if args.no_banner else None, clear=not args.no_banner)
                return 0
            return args.func(args)
    except KeyboardInterrupt:
        console().print("\n[dim]stopped[/dim]")
        return 130
    except Exception as exc:
        from .errors import translate

        known = translate(exc)
        if known is not None:
            console().print(f"[red]error:[/red] {known.message}")
            if known.hint:
                console().print(f"[dim]hint:[/dim] {known.hint}")
            return known.exit_code
        console().print(f"[red]error:[/red] unexpected error: {exc}")
        console().print('[dim]hint:[/dim] run again with --debug and include "flowllm doctor --json" in the issue')
        if args.debug:
            console().print_exception()
        return 1


def _home(out) -> int:
    """`flowllm` alone in a terminal: the app, until exit."""
    from .tui import run

    return run(run_command)


def run_command(argv: list[str]) -> int:
    """One command from the home screen: no banner of its own, errors printed, never raised."""
    parser = build_parser()
    args = parser.parse_args([*argv, "--no-banner"] if argv and argv[0] in COMMANDS else argv)
    if args.command is None:
        return 0
    try:
        return args.func(args)
    except Exception as exc:
        from .errors import translate

        known = translate(exc)
        console().print(f"[red]error:[/red] {(known.message if known else exc)}")
        if known and known.hint:
            console().print(f"[dim]hint:[/dim] {known.hint}")
        if args.debug:
            console().print_exception()
        return 1


COMMANDS = ("info", "prepare", "plan", "chat", "run", "models", "doctor", "image", "predictor", "bench", "mps-check", "selftest", "pull", "tune")


class _Parser(argparse.ArgumentParser):
    suggestion: str | None = None

    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        hint = f"\ndid you mean: {self.suggestion}" if self.suggestion else ""
        self.exit(2, f"{self.prog}: error: {message}{hint}\n")


def suggest_command(argv: list[str]) -> str | None:
    """Turn ``chat/qwen`` or a near-miss into a command the user can run."""
    if not argv or argv[0].startswith("-"):
        return None
    token = argv[0]
    if token in COMMANDS:
        return None
    if "/" in token or "\\" in token:
        head, tail = re.split(r"[/\\]", token, maxsplit=1)
        if head in COMMANDS:
            if head == "chat" and "/" not in tail and "\\" not in tail:
                tail = f"models/{tail}"
            return f"flowllm {head} {tail}"
    import difflib

    match = difflib.get_close_matches(token, COMMANDS, n=1, cutoff=0.6)
    if not match:
        return None
    rest = " ".join(argv[1:])
    return f"flowllm {match[0]}" + (f" {rest}" if rest else "")


def build_parser() -> _Parser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--no-banner", action="store_true", help="skip the startup animation")
    common.add_argument("--debug", action="store_true", help="print a traceback on failure")
    parser = _Parser(
        prog="flowllm",
        description="Run a Hugging Face model by pinning the layers that fit and streaming the rest.",
        parents=[common],
    )
    parser.add_argument("--version", action="version", version=f"flowllm {__version__}")
    sub = parser.add_subparsers(dest="command")

    info = sub.add_parser("info", parents=[common], help="show the device and free memory")
    info.add_argument("--device", default=None, help="cuda, cuda:N, mps, or cpu")
    info.set_defaults(func=cmd_info)

    models = sub.add_parser("models", parents=[common], help="list tested model recommendations")
    models.set_defaults(func=cmd_models)

    doctor = sub.add_parser("doctor", parents=[common], help="check this machine and installed backends")
    doctor.add_argument("--json", action="store_true", help="print machine-readable diagnostics")
    doctor.set_defaults(func=cmd_doctor)

    prepare = sub.add_parser("prepare", parents=[common], help="split a model into per-layer safetensors")
    prepare.add_argument("model", help="Hugging Face repo id or a local model directory")
    prepare.add_argument("--out", required=True, help="directory to write")
    prepare.add_argument("--quant", choices=("int8", "int4"), default=None)
    prepare.add_argument("--dtype", default="float16", help="storage dtype: float16 or float32")
    prepare.add_argument("--predictor", action="store_true", help="also fit the FFN predictor")
    prepare.add_argument("--bundle-size", type=int, default=64)
    prepare.add_argument("--predict-budget", type=float, default=0.5)
    prepare.set_defaults(func=cmd_prepare)

    plan = sub.add_parser("plan", parents=[common], help="show the pin plan for a prepared model")
    plan.add_argument("model", help="prepared model directory")
    _add_runtime_flags(plan, with_predictor=False)
    plan.set_defaults(func=cmd_plan)

    chat = sub.add_parser("chat", parents=[common], help="chat with a model")
    chat.add_argument(
        "model",
        help="prepared directory, local HF directory, repo id, a .gguf file, or ollama:NAME:TAG",
    )
    _add_runtime_flags(chat, with_predictor=True)
    chat.add_argument("--max-new-tokens", type=int, default=256)
    chat.add_argument("--temperature", type=float, default=0.7)
    chat.add_argument("--top-p", type=float, default=0.9)
    chat.add_argument("--quant", choices=("int8", "int4"), default=None)
    chat.add_argument(
        "--backend",
        choices=("auto", "flowllm", "llamacpp"),
        default="auto",
        help="auto runs a GGUF on llama.cpp and everything else on the flowllm engine",
    )
    chat.add_argument("--gpu-layers", type=int, default=None, help="llama.cpp: blocks on the GPU (-1 = all)")
    chat.add_argument("--n-ctx", type=int, default=4096, help="llama.cpp: context length in tokens")
    chat.add_argument(
        "--draft",
        default="auto",
        help="llama.cpp, streamed models only: a small GGUF that guesses ahead, auto, or none",
    )
    chat.add_argument("--draft-k", type=int, default=None, help="tokens the draft guesses per pass (default 8)")
    chat.set_defaults(func=cmd_chat)

    run = sub.add_parser("run", parents=[common], help="run a model, or open an interactive chat")
    run.add_argument("model")
    run.add_argument("prompt", nargs="*")
    _add_runtime_flags(run, with_predictor=True)
    run.add_argument("--max-new-tokens", type=int, default=256)
    run.add_argument("--temperature", type=float, default=0.7)
    run.add_argument("--top-p", type=float, default=0.9)
    run.add_argument("--quant", choices=("int8", "int4"), default=None)
    run.add_argument("--backend", choices=("auto", "flowllm", "llamacpp", "mlx"), default="auto")
    run.add_argument("--gpu-layers", type=int, default=None)
    run.add_argument("--n-ctx", type=int, default=4096)
    run.add_argument("--draft", default="auto")
    run.add_argument("--draft-k", type=int, default=None)
    run.set_defaults(func=cmd_run)

    image = sub.add_parser("image", parents=[common], help="draw a picture with an image model (Qwen-Image, through mflux)")
    image.add_argument("model", help="image:<folder>, an mflux Qwen-Image folder, or its repo id")
    image.add_argument("prompt", nargs="+", help="what to draw; quotes are optional")
    image.add_argument("--out", default=None, help="png to write (default: ~/flowllm-results/images/)")
    image.add_argument("--width", type=int, default=1024)
    image.add_argument("--height", type=int, default=1024)
    image.add_argument("--steps", type=int, default=20)
    image.add_argument("--seed", type=int, default=42)
    image.add_argument("--reserve-gb", type=float, default=6.0, help="memory left to macOS and the activations")
    image.add_argument("--no-open", action="store_true", help="do not open the picture when it is done")
    image.set_defaults(func=cmd_image)

    predict = sub.add_parser("predictor", parents=[common], help="fit the optional activation predictor")
    predict.add_argument("model", help="prepared model directory")
    predict.add_argument("--bundle-size", type=int, default=64)
    predict.add_argument("--epochs", type=int, default=6)
    predict.add_argument("--tokens", type=int, default=64)
    predict.add_argument("--budget", type=float, default=0.5)
    predict.add_argument("--device", default=None)
    predict.set_defaults(func=cmd_predictor)

    check = sub.add_parser("mps-check", parents=[common], help="compare the Metal int4 kernel with the CPU reference")
    check.set_defaults(func=cmd_mps_check)

    bench = sub.add_parser("bench", parents=[common], help="compare flowllm, transformers, and AirLLM")
    bench.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    bench.add_argument("--tokens", type=int, default=16)
    bench.add_argument("--out", default="assets", help="directory for the json and png")
    bench.add_argument("--prepared", default=None, help="reuse a prepared directory")
    bench.add_argument("--dtype", default="float16")
    bench.add_argument("--skip-airllm", action="store_true")
    bench.add_argument("--airllm-python", default=None, help="interpreter that has airllm installed")
    bench.add_argument("--max-ram", type=parse_bytes, default=None, help="RAM cap for one streaming point")
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument("--long-tokens", type=int, default=256, help="prompt length for the prefill timing")
    bench.set_defaults(func=cmd_bench)

    selftest = sub.add_parser(
        "selftest",
        parents=[common],
        help="prepare, benchmark, and zip a report (the Mac suite)",
    )
    selftest.add_argument("--quick", action="store_true", help="skip Qwen2.5-7B")
    selftest.add_argument(
        "--big",
        nargs="?",
        const="14b",
        default=None,
        choices=("14b", "32b", "moe"),
        help="only the larger-than-RAM rows: 14b (8.99 GB GGUF, the default), 32b (19.85 GB), "
        "or moe (Qwen3-30B-A3B: MLX 17.2 GB against an 18.56 GB GGUF)",
    )
    selftest.add_argument("--airllm", action="store_true", help="also time AirLLM when it imports")
    selftest.add_argument("--compare", action="store_true", help="time Ollama and llama.cpp even if you want to force it")
    selftest.add_argument("--no-compare", action="store_true", help="do not time Ollama or llama.cpp")
    selftest.add_argument("--repeats", type=int, default=3)
    selftest.add_argument("--tokens", type=int, default=16)
    selftest.add_argument("--dest", default=str(Path.home() / "flowllm-results"), help="directory for the zip")
    selftest.add_argument("--no-wait", action="store_true", help="--big moe: start without freeing memory first")
    selftest.set_defaults(func=cmd_selftest)


    pull = sub.add_parser("pull", parents=[common], help="download a model repo, or one GGUF file, from Hugging Face")
    pull.add_argument("repo", help="repo id, for example mlx-community/Qwen2.5-7B-Instruct-4bit")
    pull.add_argument("--file", default=None, help="one file of the repo, for a GGUF repo with several quantizations")
    pull.set_defaults(func=cmd_pull)

    tune = sub.add_parser(
        "tune", parents=[common], help="measure the fastest safe settings for a model on this machine and keep them"
    )
    tune.add_argument("model", help="an MLX model (folder or mlx:owner/name), or a prepared model directory")
    tune.add_argument("--min-reserve", type=float, default=None, help="MLX: never leave macOS less than this many GB")
    tune.add_argument("--no-wait", action="store_true", help="MLX: start without freeing memory first")
    tune.add_argument("--prompt", default="Explain what a transformer layer does in two short sentences.")
    tune.add_argument("--tokens", type=int, default=8)
    tune.add_argument("--min-agreement", type=float, default=0.9)
    tune.set_defaults(func=cmd_tune)
    return parser


def _add_runtime_flags(parser: argparse.ArgumentParser, with_predictor: bool) -> None:
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None, help="compute dtype (default: float16 on CPU)")
    parser.add_argument("--max-ram", type=parse_bytes, default=None, help="pin budget, e.g. 512MB")
    parser.add_argument("--max-vram", type=parse_bytes, default=None)
    parser.add_argument("--max-layers", type=int, default=None, help="cap on permanently resident decoder layers")
    parser.add_argument("--low-memory", action="store_true", help="keep one layer in flight and quantize the KV cache")
    parser.add_argument("--kv-bits", type=int, choices=(8, 16), default=None)
    parser.add_argument("--no-prefetch", action="store_true")
    if with_predictor:
        parser.add_argument("--predictor", action="store_true")
        parser.add_argument("--budget", type=float, default=0.5, help="fraction of FFN neurons")
        parser.add_argument("--measure", action="store_true", help="record sparse-vs-dense FFN cosine")


def cmd_info(args) -> int:
    from rich.table import Table
    from .hardware import detect

    hw = detect(args.device)
    out = console()
    if not args.no_banner:
        show_banner(out, animate=False)
    table = Table(show_header=False, box=None, pad_edge=False)
    table.add_column(style=MUTED, min_width=12)
    table.add_column()
    table.add_row("backend", hw.backend)
    table.add_row("device", hw.device)
    table.add_row("name", hw.name)
    table.add_row("processor", hw.processor or "—")
    table.add_row("ram free", f"{format_bytes(hw.ram_free)}  /  {format_bytes(hw.ram_total)}")
    if hw.vram_total:
        table.add_row("vram free", f"{format_bytes(hw.vram_free)}  /  {format_bytes(hw.vram_total)}")
    else:
        table.add_row("vram", "none")
    out.print(table)
    return 0


def cmd_models(args) -> int:
    from rich.table import Table
    from .registry import load_registry

    table = Table(title="tested models")
    table.add_column("name")
    table.add_column("size")
    table.add_column("backend")
    table.add_column("min memory")
    table.add_column("status")
    for entry in load_registry():
        table.add_row(entry.name, entry.params, entry.backend, f"{entry.min_memory_gb} GB", entry.status)
    console().print(table)
    return 0


def cmd_doctor(args) -> int:
    import json

    from rich.table import Table

    from .doctor import as_json, checks

    if args.json:
        console().print_json(json.dumps(as_json()))
        return 0 if not any(item.status == "fail" for item in checks()) else 1
    table = Table(title="flowllm doctor")
    table.add_column("status")
    table.add_column("check")
    table.add_column("detail")
    table.add_column("fix")
    result = checks()
    for item in result:
        table.add_row(item.status, item.name, item.detail, item.fix)
    console().print(table)
    return 0 if not any(item.status == "fail" for item in result) else 1


def cmd_run(args) -> int:
    from .registry import lookup

    entry = lookup(args.model)
    if entry is not None:
        args.model = entry.source
    if args.prompt:
        raise ValueError("one-shot prompts are not available yet; run without a prompt to open chat")
    return cmd_chat(args)


def cmd_mps_check(args) -> int:
    """Compile the Metal shader, if MPS is present, and compare it to CPU math."""
    from .mps_gemv import check

    out = console()
    result = check()
    if result["status"] == "skipped":
        out.print("[yellow]MPS is not available in this process.[/]")
        out.print("The shader source is still packaged. On a Mac, run this from the venv:")
        out.print("  flowllm mps-check")
        return 0
    for case in result.get("cases") or []:
        err = case.get("max_abs_error")
        err_text = f"{err:.3e}" if isinstance(err, float) else "n/a"
        color = "green" if case.get("status") == "ok" else "red"
        out.print(
            f"[{color}]{case.get('status')}[/]  {case.get('name')}  "
            f"{case.get('rows')}x{case.get('cols')}  {case.get('dtype')}  max abs {err_text}"
        )
    if result["status"] != "ok":
        out.print(f"[red]{result.get('reason', 'mps-check failed')}[/]")
        out.print("[dim]Generation will not use the shader for a shape that failed.[/]")
        return 1
    out.print("[green]Metal GEMV matches dequantize + matmul on MPS for every generation shape.[/]")
    return 0


def cmd_prepare(args) -> int:
    from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

    from .hardware import parse_dtype
    from .prepare import prepare

    out = console()
    out.print(f"[{ACCENT}]prepare[/]  {args.model}")
    out.print(f"[dim]writing {args.out}  storage {args.dtype}  quant {args.quant or 'none'}[/dim]")
    with Progress(
        SpinnerColumn(style=ACCENT),
        TextColumn("{task.description}"),
        BarColumn(bar_width=32),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=out,
    ) as progress:
        task = progress.add_task("loading", total=1)

        def on_shard(index, total, name):
            progress.update(task, completed=index, total=max(total, 1), description=name)

        prepare(
            args.model,
            args.out,
            quant=args.quant,
            storage_dtype=parse_dtype(args.dtype),
            on_shard=on_shard,
            console=out,
        )
    manifest = Manifest.load(args.out)
    counts: dict[str, int] = {}
    for shard in manifest.shards:
        counts[shard.kind] = counts.get(shard.kind, 0) + 1
    summary = "  ".join(f"{n} {kind}" for kind, n in sorted(counts.items()))
    out.print(f"[{ACCENT}]done[/]  {summary}")
    if args.predictor:
        return _fit(Path(args.out), args.bundle_size, 6, args.predict_budget, 64, None)
    return 0


def cmd_plan(args) -> int:
    from .hardware import default_compute_dtype, detect, dtype_name, parse_dtype
    from .planner import budgets_for, plan_shards

    directory = Path(args.model)
    if not is_prepared(directory):
        raise FileNotFoundError(f"{directory} is not a prepared model.")
    from .quant import packed_bytes

    manifest = Manifest.load(directory)
    hardware = detect(args.device)
    dtype = parse_dtype(args.dtype) if args.dtype else default_compute_dtype(hardware)
    vram, ram = budgets_for(hardware, args.max_vram, args.max_ram)
    layers = 0 if args.low_memory and args.max_layers is None else args.max_layers

    def cost(shard):
        if manifest.quant == "int4" and shard.kind in {"embed", "head"}:
            return packed_bytes(shard.numel, "int8")
        if manifest.quant and shard.kind in {"embed", "head"}:
            return packed_bytes(shard.numel, manifest.quant)
        return shard.numel * dtype.itemsize

    plan = plan_shards(manifest.shards, vram, ram, dtype.itemsize, max_layers=layers, cost_of=cost)
    out = console()
    out.print(plan_table(manifest, plan, dtype.itemsize))
    counts = plan.counts()
    if hardware.unified:
        budget_line = (
            f"budget  unified {format_bytes(vram + ram)}  "
            f"on device {format_bytes(vram)}  staged {format_bytes(ram)}  "
            f"compute {dtype_name(dtype)}"
        )
        placed = (
            f"placed  {counts['vram']} on device   {counts['ram']} staged   "
            f"{counts['disk']} disk"
        )
    else:
        budget_line = (
            f"budget  vram {format_bytes(vram)}  ram {format_bytes(ram)}  "
            f"compute {dtype_name(dtype)}"
        )
        placed = f"placed  {counts['vram']} vram   {counts['ram']} ram   {counts['disk']} disk"
    out.print(
        f"\n[dim]{hardware.describe()}[/dim]\n"
        f"{budget_line}\n"
        f"{placed}"
    )
    if plan.forced:
        out.print(f"[dim]kept resident over budget: {', '.join(plan.forced)}[/dim]")
    return 0


def cmd_chat(args) -> int:
    from .shell import interactive

    out = console()
    if args.no_banner:
        return _chat(args, out)
    if interactive() and getattr(args, "argv", None):
        # In a terminal the chat opens in the app: banner on top, the
        # conversation scrollable, /bye to the menu, /exit to leave.
        from .tui import run

        start = [token for token in args.argv[args.argv.index("chat") + 1 :] if token != "--no-banner"]
        return run(run_command, start_chat=start)
    show_banner(out, animate=out.is_terminal)
    return _chat(args, out)


def _chat(args, out) -> int:
    from .backends.gguf_files import resolve as resolve_gguf
    from .hardware import dtype_name

    mlx_dir = _resolve_mlx(args.model)
    if mlx_dir is not None and args.backend == "auto":
        return _chat_mlx(args, mlx_dir, out)
    gguf = resolve_gguf(args.model) if args.backend != "flowllm" else None
    if args.backend == "llamacpp" and gguf is None:
        raise FileNotFoundError(f"{args.model} is not a GGUF file or an Ollama model (ollama:NAME:TAG).")
    if gguf is not None:
        return _chat_gguf(args, gguf, out)
    directory = resolve_model(args.model, args.quant, out)
    engine = _engine_from_args(args, directory, out)
    counts = engine.plan.counts()
    out.print(
        f"[{ACCENT}]{engine.manifest.model_type}[/]  {engine.hardware.device}  "
        f"{counts['vram']} vram  {counts['ram']} ram  {counts['disk']} disk  "
        f"{dtype_name(engine.dtype)}"
    )
    out.print("[dim]/exit  /clear  /plan[/dim]\n")
    messages: list[dict] = []
    while True:
        try:
            prompt = out.input("[bold]you[/]  ").strip()
        except EOFError:
            out.print()
            break
        if not prompt:
            continue
        if prompt in {"/exit", "/quit"}:
            break
        if prompt == "/clear":
            messages.clear()
            out.print("[dim]context cleared[/dim]")
            continue
        if prompt == "/plan":
            out.print(plan_table(engine.manifest, engine.plan, engine.dtype.itemsize))
            continue
        messages.append({"role": "user", "content": prompt})
        ids = engine.encode("", messages=messages)
        out.print(f"[{ACCENT}]flowllm[/]  ", end="")
        parts: list[str] = []
        for piece in engine.generate(
            input_ids=ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            stream=True,
        ):
            parts.append(piece)
            out.print(piece, end="")
        out.print("\n")
        messages.append({"role": "assistant", "content": "".join(parts).strip()})
        if engine.measure_sparsity and engine.stats.mlp_cosine:
            avg = sum(engine.stats.mlp_cosine) / len(engine.stats.mlp_cosine)
            frac = sum(engine.stats.neuron_fraction) / len(engine.stats.neuron_fraction)
            out.print(f"[dim]sparsity  neurons {frac:.0%}  ffn cosine {avg:.3f}[/dim]")
    engine.close()
    return 0


def _resolve_mlx(source: str) -> Path | None:
    """An MLX model folder, or ``mlx:owner/name`` for one in the Hugging Face cache."""
    try:
        from .backends.mlx_stream import is_mlx_model, repo_name, scan_mlx
    except ImportError:
        return None
    if source.startswith("mlx:"):
        wanted = source[len("mlx:"):]
        return next((path for path in scan_mlx() if repo_name(path) == wanted), None)
    path = Path(source).expanduser()
    return path if path.is_dir() and is_mlx_model(path) else None


def _chat_mlx(args, path: Path, out) -> int:
    from .backends.mlx_stream import MlxSession, repo_name

    session = MlxSession(path, draft=args.draft)
    info = session.info()
    where = (
        f"experts {info['experts_cached']} cached"
        if info.get("experts_cached")
        else f"layers {info['in_memory']} in memory, {info['on_disk']} streamed"
    )
    out.print(f"[{ACCENT}]mlx[/]  {repo_name(path)}  {where}" + (f"  draft {info['draft']}" if info.get("draft") else ""))
    out.print("[dim]/exit  /clear[/dim]\n")
    messages: list[dict] = []
    while True:
        try:
            prompt = out.input("[bold]you[/]  ").strip()
        except EOFError:
            out.print()
            break
        if not prompt:
            continue
        if prompt in {"/exit", "/quit"}:
            break
        if prompt == "/clear":
            messages.clear()
            out.print("[dim]context cleared[/dim]")
            continue
        messages.append({"role": "user", "content": prompt})
        out.print(f"[{ACCENT}]flowllm[/]  ", end="")
        parts: list[str] = []
        for piece in session.chat(messages, args.max_new_tokens, args.temperature, args.top_p):
            parts.append(piece)
            out.print(piece, end="")
        rate = session.last.get("tokens_per_second")
        out.print(f"\n[dim]{rate:.2f} tok/s[/dim]\n" if rate else "\n")
        messages.append({"role": "assistant", "content": "".join(parts).strip()})
    session.close()
    return 0


def _chat_gguf(args, path: Path, out) -> int:
    from .backends.llamacpp import LlamaCppSession

    session = LlamaCppSession(
        path,
        n_ctx=args.n_ctx,
        max_ram=args.max_ram,
        n_gpu_layers=args.gpu_layers,
        draft=args.draft,
        draft_k=args.draft_k,
    )
    plan = session.plan
    gpu = "all" if plan["n_gpu_layers"] < 0 else plan["n_gpu_layers"]
    out.print(
        f"[{ACCENT}]llama.cpp[/]  {path.name}  {format_bytes(plan['file_bytes'])}  "
        f"gpu layers {gpu} of {plan.get('n_layers') or '?'}  mlock {'on' if plan['use_mlock'] else 'off'}"
    )
    if plan.get("stream"):
        draft = Path(plan["draft"]).name if plan.get("draft") else "none"
        out.print(f"[dim]larger than memory: streamed on the CPU, draft {draft}[/dim]")
    out.print("[dim]/exit  /clear[/dim]\n")
    messages: list[dict] = []
    while True:
        try:
            prompt = out.input("[bold]you[/]  ").strip()
        except EOFError:
            out.print()
            break
        if not prompt:
            continue
        if prompt in {"/exit", "/quit"}:
            break
        if prompt == "/clear":
            messages.clear()
            out.print("[dim]context cleared[/dim]")
            continue
        messages.append({"role": "user", "content": prompt})
        out.print(f"[{ACCENT}]flowllm[/]  ", end="")
        parts: list[str] = []
        for piece in session.chat(messages, args.max_new_tokens, args.temperature, args.top_p):
            parts.append(piece)
            out.print(piece, end="")
        tok_s, _ttft = session.perf()
        out.print(f"\n[dim]{tok_s:.2f} tok/s[/dim]\n" if tok_s else "\n")
        messages.append({"role": "assistant", "content": "".join(parts).strip()})
    session.close()
    return 0


def cmd_predictor(args) -> int:
    directory = Path(args.model)
    if not is_prepared(directory):
        raise FileNotFoundError(f"{directory} is not a prepared model.")
    return _fit(directory, args.bundle_size, args.epochs, args.budget, args.tokens, args.device)


def _spread(row: dict, key: str, fmt: str) -> str:
    text = fmt.format(row[key])
    std = row.get(key + "_std")
    if std:
        text += " ± " + fmt.format(std)
    return text


def cmd_selftest(args) -> int:
    from .selftest import run_suite

    report = run_suite(
        quick=args.quick,
        big=args.big,
        airllm=args.airllm,
        compare=True if args.compare else False if args.no_compare else None,
        repeats=max(1, args.repeats),
        tokens=max(1, args.tokens),
        dest=Path(args.dest),
        banner=not args.no_banner,
        wait_for_memory=not args.no_wait,
    )
    return 0 if report.get("zip") else 1


# The run is stopped past this much new swap or at critical pressure.
# Plain mflux reached critical pressure within 8 s on this Mac
# (docs/image-streaming.md); streamed, the 1024 x 1024 run grew swap by 0.34 GB.
IMAGE_SWAP_LIMIT = 3 * 1024**3


def cmd_image(args) -> int:
    import json
    import os
    import subprocess

    from . import images
    from .models import MODEL_DIRS
    from .selftest import MemoryWatch

    out = console()
    model = images.resolve(args.model, MODEL_DIRS)
    python = images.mflux_python()
    if python is None:
        raise FileNotFoundError("mflux is not installed; install it with: uv tool install mflux")
    prompt = " ".join(args.prompt)
    target = Path(args.out).expanduser() if args.out else images.default_out(prompt)
    target.parent.mkdir(parents=True, exist_ok=True)
    out.print(f"[{ACCENT}]image[/]  {images.display_name(model)}  ·  {args.width} x {args.height}  ·  {args.steps} steps  ·  seed {args.seed}")
    out.print(f"[{MUTED}]{prompt}[/]")
    out.print(f"[{MUTED}]Ctrl+C stops it[/]")
    command = images.command(
        python, model, prompt, target, width=args.width, height=args.height,
        steps=args.steps, seed=args.seed, reserve_gb=args.reserve_gb,
    )
    # stderr (mflux's progress bar) goes straight to the terminal; stdout
    # carries image_stream's report lines and, last, its result as JSON.
    # The script leaves with os._exit (MLX's Metal teardown has aborted), so
    # multiprocessing's tracker warns about a semaphore it would have freed.
    env = {**os.environ, "PYTHONWARNINGS": "ignore:resource_tracker:UserWarning"}
    child = subprocess.Popen(command, stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
    result = None
    try:
        with MemoryWatch(swap_limit=IMAGE_SWAP_LIMIT, stop=child.kill) as watch:
            for line in child.stdout:
                line = line.rstrip()
                if line.startswith("{"):
                    try:
                        result = json.loads(line)
                        continue
                    except ValueError:
                        pass
                if line:
                    out.print(f"[{MUTED}]{line}[/]")
            child.wait()
    except KeyboardInterrupt:
        child.kill()
        child.wait()
        raise
    if watch.breach:
        out.print(f"[red]stopped to protect the Mac:[/red] {watch.breach}")
        return 1
    if child.returncode != 0 or result is None or not target.is_file():
        out.print(f"[red]error:[/red] the image run ended with code {child.returncode}")
        return 1
    out.print(
        f"[{ACCENT}]done[/]  {target}\n"
        f"[{MUTED}]{result['seconds']:.0f} s  ·  {result['resident_blocks']} of "
        f"{result['resident_blocks'] + result['streamed_blocks']} blocks in memory  ·  "
        f"peak {result['peak_mlx_gb']:.1f} GB[/]"
    )
    if not args.no_open and sys.platform == "darwin":
        subprocess.run(["open", str(target)], check=False)
    return 0


def cmd_pull(args) -> int:
    from huggingface_hub import hf_hub_download, snapshot_download

    out = console()
    out.print(f"[{ACCENT}]pull[/]  {args.repo}" + (f"  {args.file}" if args.file else ""))
    if args.file:
        path = hf_hub_download(args.repo, args.file)
    else:
        path = snapshot_download(args.repo)
    out.print(f"[{ACCENT}]done[/]  {path}")
    return 0


def cmd_tune(args) -> int:
    mlx_path = _resolve_mlx(args.model)
    if mlx_path is not None:
        return _tune_mlx(args, mlx_path, console())

    from .tune import tune

    out = console()
    best, trials = tune(args.model, args.prompt, args.tokens, args.min_agreement)
    from rich.table import Table

    table = Table(title="tune", header_style=f"bold {ACCENT}")
    table.add_column("config")
    table.add_column("tok/s", justify="right")
    table.add_column("agreement", justify="right")
    table.add_column("kept")
    for trial in trials:
        table.add_row(trial.name, f"{trial.tokens_per_second:.2f}", f"{trial.agreement:.0%}", "yes" if trial.kept else "no")
    out.print(table)
    if best is None:
        out.print("[red]no config stayed within the agreement floor[/red]")
        return 1
    out.print(f"[{ACCENT}]fastest kept[/]  {best.name}  {best.tokens_per_second:.2f} tok/s")
    return 0


def _tune_mlx(args, path: Path, out) -> int:
    from .backends.mlx_stream import repo_name
    from .backends.mlx_tune import STORE_PATH, entry_for, save_tuned, tune

    out.print(f"[{ACCENT}]tune[/]  {repo_name(path)}")
    out.print("[dim]Each setting runs in its own process, greedy, 3 prompts.[/dim]")
    if not args.no_wait:
        from .memory_prep import prepare_memory

        prepare_memory(out)
    out.print()
    best, defaults, trials = tune(path, report=out.print, min_reserve_gb=args.min_reserve)
    if best is None:
        out.print("[red]The defaults themselves were not safe here. Close other apps and run tune again.[/red]")
        return 1
    save_tuned(path, entry_for(best, defaults, trials))
    gain = best.tokens_per_second / defaults.tokens_per_second - 1 if defaults.tokens_per_second else 0
    out.print(
        f"\n[{ACCENT}]kept[/]  {best.knobs.label()}  {best.tokens_per_second:.2f} tok/s"
        f"  (defaults {defaults.tokens_per_second:.2f}, {gain:+.0%})"
    )
    out.print(f"[dim]saved to {STORE_PATH}; chat uses it from now on[/dim]")
    return 0


def cmd_bench(args) -> int:
    from rich.table import Table

    from .benchmark import run_benchmark

    out = console()
    out.print(f"[{ACCENT}]bench[/]  {args.model}  {args.tokens} new tokens  {args.dtype}")
    results = run_benchmark(
        model_id=args.model,
        tokens=args.tokens,
        out_dir=Path(args.out),
        prepared=args.prepared,
        dtype=args.dtype,
        skip_airllm=args.skip_airllm,
        airllm_python=args.airllm_python,
        stream_ram_bytes=args.max_ram,
        repeats=args.repeats,
        long_tokens=args.long_tokens,
        console=out,
    )
    table = Table(title="measured", header_style=f"bold {ACCENT}", border_style="grey37")
    table.add_column("backend")
    table.add_column("tok/s", justify="right")
    table.add_column("ttft", justify="right")
    table.add_column("peak rss", justify="right")
    table.add_column("status")
    for row in results["runs"]:
        if row.get("status") != "ok":
            table.add_row(row["name"], "—", "—", "—", row.get("status", "failed"))
            continue
        table.add_row(
            row["name"],
            _spread(row, "tokens_per_second", "{:.2f}"),
            _spread(row, "ttft_seconds", "{:.3f}") + "s",
            format_bytes(int(row["peak_rss_bytes"])),
            f"n={row.get('n', 1)}",
        )
    out.print(table)
    out.print(f"[dim]{results.get('hardware', '')}[/dim]")
    out.print(f"[dim]wrote {results['json']}[/dim]")
    if results.get("chart"):
        out.print(f"[dim]wrote {results['chart']}[/dim]")
    return 0 if any(row.get("status") == "ok" for row in results["runs"]) else 1


def _fit(directory, bundle_size, epochs, budget, tokens, device) -> int:
    from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

    from .predictor import fit_predictor

    out = console()
    out.print(f"[{ACCENT}]predictor[/]  bundle {bundle_size}  budget hint {budget:.0%}")
    with Progress(
        SpinnerColumn(style=ACCENT),
        TextColumn("{task.description}"),
        BarColumn(bar_width=32),
        TimeElapsedColumn(),
        console=out,
    ) as progress:
        task = progress.add_task("calibrating", total=None)

        def on_layer(done, total, layer):
            label = "saving" if layer < 0 else f"layer {layer}"
            progress.update(task, description=label, completed=done, total=max(total, 1))

        path = fit_predictor(
            directory,
            bundle_size=bundle_size,
            epochs=epochs,
            budget_hint=budget,
            max_tokens=tokens,
            device=device,
            on_layer=on_layer,
        )
    out.print(f"[{ACCENT}]done[/]  {path}")
    out.print("[dim]enable it at runtime with --predictor[/dim]")
    return 0


def _engine_from_args(args, directory: Path, out):
    from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

    from .engine import FlowLLM

    holder: dict = {}

    def on_step(index, total, name):
        progress = holder.get("progress")
        task = holder.get("task")
        if progress is not None and total:
            progress.update(task, completed=index, total=total, description=name)

    with Progress(
        SpinnerColumn(style=ACCENT),
        TextColumn("{task.description}"),
        BarColumn(bar_width=32),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=out,
    ) as progress:
        holder["progress"] = progress
        holder["task"] = progress.add_task("pinning", total=1)
        kv_bits = args.kv_bits if args.kv_bits is not None else (8 if args.low_memory else 16)
        return FlowLLM(
            directory,
            device=args.device,
            dtype=args.dtype,
            max_ram_bytes=args.max_ram,
            max_vram_bytes=args.max_vram,
            max_resident_layers=args.max_layers,
            kv_bits=kv_bits,
            low_memory=args.low_memory,
            prefetch=not args.no_prefetch,
            predictor=bool(getattr(args, "predictor", False)),
            auto_predictor=bool(getattr(args, "predictor", False)),
            predict_budget=float(getattr(args, "budget", 0.5)),
            measure_sparsity=bool(getattr(args, "measure", False)),
            on_step=on_step,
        )


def resolve_model(source: str, quant: str | None, out) -> Path:
    """Return a prepared directory, preparing ``source`` into the cache if needed."""
    path = Path(source)
    if path.is_dir() and is_prepared(path):
        return path
    if path.is_dir() and (path / "config.json").is_file():
        dest = CACHE / _slug(path.name)
        origin: str | Path = path
    else:
        dest = CACHE / _slug(source)
        origin = source
    if is_prepared(dest):
        return dest
    from .prepare import prepare

    out.print(f"[dim]preparing {source} -> {dest}[/dim]")
    dest.parent.mkdir(parents=True, exist_ok=True)
    prepare(str(origin), dest, quant=quant, console=out)
    return dest


def parse_bytes(text: str) -> int:
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([kmgt]?b)?", str(text).strip().lower())
    if not match:
        raise argparse.ArgumentTypeError(f"not a size: {text!r} (try 512MB or 1.5GB)")
    number = float(match.group(1))
    unit = match.group(2) or "b"
    scale = {"b": 1, "kb": 1024, "mb": 1024**2, "gb": 1024**3, "tb": 1024**4}[unit]
    return int(number * scale)


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-") or "model"


if __name__ == "__main__":
    sys.exit(main())
