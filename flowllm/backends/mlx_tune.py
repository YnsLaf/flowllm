"""Find the fastest safe settings for one MLX model on this Mac, by measuring.

The MLX engine has a few switches whose best value depends on the machine
and the model: how much memory to leave to macOS (the rest goes to the
expert cache or to resident layers), how many threads read from the SSD,
and whether a small draft model guesses ahead and by how much. Fixed
defaults were measured once, on one Mac. This module measures them again
where they will run.

Every candidate runs in its own process, watched from outside: it is
stopped at critical memory pressure or when swap grows, and a candidate
that raised the pressure or swapped at all is never chosen. Generation is
greedy, and a candidate must produce the same text as the defaults, so a
switch that changes the answer cannot win on speed. At the end the winner
and the defaults run once more, defaults-winner-winner-defaults, so a Mac that warmed up during
the search does not decide the result.

The result is stored per machine and model in ``~/.cache/flowllm/tuned.json``
and used by ``MlxSession`` from then on.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

STORE_PATH = Path.home() / ".cache" / "flowllm" / "tuned.json"

PROMPTS = (
    "Explain what a transformer layer does in two short sentences.",
    "Erkläre in einfachen Worten, wie ein Kühlschrank funktioniert.",
    "Write a Python function that checks whether a string is a palindrome.",
)
WARMUP = "Say hello in one short sentence."
TOKENS = 48

# A candidate is safe only if it never left normal pressure (level 1) and
# swap grew by at most this much while it ran.
SAFE_SWAP_BYTES = 256 * 1024**2
# Stop a candidate at critical pressure (level 4) or this much new swap.
KILL_SWAP_BYTES = int(1.5 * 1024**3)
# Below this gain a change is noise, not a win.
MIN_GAIN = 0.03
# Agreement with the defaults' greedy text, as a share of the longer text.
MIN_AGREEMENT = 0.9
RESERVE_STEP_GB = 0.5
# The reserve is fixed when the model loads, and MLX memory cannot be
# swapped, so it is also what apps opened later have to share. On the M5
# with nothing else open, 1.5 GB stayed at normal pressure and was 6 %
# faster than 2 GB (25.9 against 24.4 tok/s); 2 GB is kept as the floor
# for apps opened during a chat. `--min-reserve` lowers it.
MOE_MIN_RESERVE_GB = 2.0
# With 4 GB left the 32B reached critical pressure.
DENSE_MIN_RESERVE_GB = 4.5


@dataclass(frozen=True)
class Knobs:
    reserve_gb: float
    workers: int
    draft: str | None = None  # a draft model folder, or None
    draft_k: int = 0

    def label(self) -> str:
        draft = f", draft k={self.draft_k}" if self.draft and self.draft_k else ""
        return f"reserve {self.reserve_gb:g} GB, {self.workers} readers{draft}"


@dataclass
class Trial:
    knobs: Knobs
    tokens_per_second: float | None = None
    ttft_seconds: float | None = None
    text: str = ""
    worst_pressure: int = 1
    swap_growth_bytes: int = 0
    killed: str | None = None
    error: str | None = None
    detail: dict = field(default_factory=dict)
    agreement: float | None = None

    @property
    def safe(self) -> bool:
        return (
            self.killed is None
            and self.error is None
            and self.worst_pressure <= 1
            and self.swap_growth_bytes <= SAFE_SWAP_BYTES
            and self.tokens_per_second is not None
        )

    @property
    def usable(self) -> bool:
        return self.safe and (self.agreement is None or self.agreement >= MIN_AGREEMENT)


# -- where results live ----------------------------------------------------------


def machine_key() -> str:
    """``Apple M5, 16 GB``: the chip and the RAM, which decide the results."""
    import psutil

    chip = ""
    if sys.platform == "darwin":
        try:
            chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2).strip()
        except (OSError, subprocess.SubprocessError):
            chip = ""
    import platform

    chip = chip or platform.processor() or platform.machine()
    return f"{chip}, {round(psutil.virtual_memory().total / 2**30)} GB"


def model_key(model_dir: str | Path) -> str:
    from .mlx_stream import model_bytes, repo_name

    return f"{repo_name(model_dir)} ({model_bytes(model_dir)} bytes)"


def load_tuned(model_dir: str | Path, path: Path = STORE_PATH, machine: str | None = None) -> dict | None:
    """The stored settings for this model on this machine, or None."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    entry = (data.get(machine or machine_key()) or {}).get(model_key(model_dir))
    if not isinstance(entry, dict) or not isinstance(entry.get("knobs"), dict):
        return None
    return entry


def save_tuned(model_dir: str | Path, entry: dict, path: Path = STORE_PATH, machine: str | None = None) -> None:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    data.setdefault(machine or machine_key(), {})[model_key(model_dir)] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


# -- one candidate -----------------------------------------------------------------


def _pressure() -> int:
    try:
        return int(subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True, timeout=2))
    except (OSError, ValueError, subprocess.SubprocessError):
        return 1


def run_trial(
    model_dir: str | Path,
    knobs: Knobs,
    prompts=PROMPTS,
    tokens: int = TOKENS,
    *,
    available_bytes: int | None = None,
    timeout: float = 600,
) -> Trial:
    """Run one candidate in a child process and watch its memory from here."""
    import psutil

    request = {
        "model": str(model_dir),
        "knobs": asdict(knobs),
        "prompts": list(prompts),
        "tokens": tokens,
        "available_bytes": available_bytes,
    }
    swap_start = psutil.swap_memory().used
    child = subprocess.Popen(
        [sys.executable, "-m", "flowllm.backends.mlx_tune", "--worker", json.dumps(request)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    trial = Trial(knobs)
    started = time.monotonic()
    while child.poll() is None:
        level = _pressure()
        grown = max(0, psutil.swap_memory().used - swap_start)
        trial.worst_pressure = max(trial.worst_pressure, level)
        trial.swap_growth_bytes = max(trial.swap_growth_bytes, grown)
        if level >= 4 or grown > KILL_SWAP_BYTES:
            trial.killed = f"memory pressure {level}, swap +{grown / 2**30:.1f} GB"
        elif time.monotonic() - started > timeout:
            trial.killed = f"no result after {timeout:.0f} s"
        if trial.killed:
            os.killpg(child.pid, signal.SIGKILL)
            break
        time.sleep(0.25)
    out, err = child.communicate()
    if trial.killed:
        return trial
    result = _last_json(out)
    if result is None:
        trial.error = (err or out or f"exit code {child.returncode}").strip()[-400:]
        return trial
    trial.tokens_per_second = result.get("tokens_per_second")
    trial.ttft_seconds = result.get("ttft_seconds")
    trial.text = result.get("text", "")
    trial.detail = {key: result[key] for key in ("slots", "hit_rate", "peak_gb", "tokens", "words") if key in result}
    return trial


def _last_json(text: str) -> dict | None:
    for line in reversed((text or "").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return None


def _worker(request: dict) -> None:
    """Child side of ``run_trial``: load once, warm up, then time the prompts."""
    import mlx.core as mx

    from .mlx_stream import MlxSession

    knobs = Knobs(**request["knobs"])
    session = MlxSession(
        request["model"],
        draft=knobs.draft if knobs.draft and knobs.draft_k else "none",
        draft_k=max(1, knobs.draft_k),
        reserve_bytes=int(knobs.reserve_gb * 1024**3),
        available_bytes=request.get("available_bytes"),
        workers=knobs.workers,
        use_tuned=False,
    )
    tokens = int(request["tokens"])
    # Fills the caches, so the first measured prompt is not a cold start.
    for _ in session.chat([{"role": "user", "content": WARMUP}], 16, temperature=0.0):
        pass
    decoded = 0
    seconds = 0.0
    generated = 0
    ttfts = []
    texts = []
    for prompt in request["prompts"]:
        texts.append("".join(session.chat([{"role": "user", "content": prompt}], tokens, temperature=0.0)))
        last = session.last
        generated += last.get("tokens") or 0
        if last.get("tokens_per_second"):
            decoded += last["tokens"] - 1
            seconds += (last["tokens"] - 1) / last["tokens_per_second"]
        ttfts.append(last.get("ttft_seconds") or 0.0)
    info = session.info()
    result = {
        "tokens_per_second": round(decoded / seconds, 3) if seconds else None,
        "ttft_seconds": round(sum(ttfts) / len(ttfts), 3) if ttfts else None,
        "text": "\n\n".join(texts),
        "tokens": generated,
        "words": sum(len(text.split()) for text in texts),
        "slots": info.get("experts_cached"),
        "hit_rate": info.get("expert_hit_rate"),
        "peak_gb": round(mx.get_peak_memory() / 2**30, 2),
    }
    print(json.dumps(result, ensure_ascii=False), flush=True)
    sys.stdout.flush()
    # MLX's Metal teardown at interpreter exit has aborted before; the
    # result is out, so leave without it.
    os._exit(0)


# -- the search ----------------------------------------------------------------------


def agreement(reference: str, other: str) -> float:
    """Shared prefix as a share of the longer text: 1.0 means the same answer."""
    if not reference and not other:
        return 1.0
    shared = 0
    for a, b in zip(reference, other):
        if a != b:
            break
        shared += 1
    return shared / max(len(reference), len(other))


def defaults_for(model_dir: str | Path) -> Knobs:
    """The settings ``MlxSession`` uses without tuning."""
    from . import mlx_experts
    from .mlx_stream import DRAFT_K, EXPERT_RESERVE_BYTES, RESERVE_BYTES, pick_draft, scan_mlx

    if mlx_experts.is_moe(model_dir):
        return Knobs(EXPERT_RESERVE_BYTES / 1024**3, mlx_experts.READ_WORKERS)
    draft = pick_draft(model_dir, scan_mlx())
    return Knobs(RESERVE_BYTES / 1024**3, 2, str(draft) if draft else None, DRAFT_K if draft else 0)


def _faster(candidate: Trial, best: Trial) -> bool:
    return candidate.usable and candidate.tokens_per_second > best.tokens_per_second * (1 + MIN_GAIN)


def tune(model_dir: str | Path, *, report=print, prompts=PROMPTS, tokens: int = TOKENS, min_reserve_gb: float | None = None, runner=run_trial):
    """Search the switches for ``model_dir`` and return ``(best, defaults, trials)``.

    ``runner`` runs one candidate; tests pass a fake one.
    """
    from . import mlx_experts
    from .mlx_stream import DRAFT_K, available_memory, draft_candidates, scan_mlx

    moe = mlx_experts.is_moe(model_dir)
    base = defaults_for(model_dir)
    floor = min_reserve_gb if min_reserve_gb is not None else (MOE_MIN_RESERVE_GB if moe else DENSE_MIN_RESERVE_GB)
    trials: list[Trial] = []
    # Free memory is read once, here, and every candidate plans with it.
    # Read in each child, it drifted while the previous child's memory came
    # back: the same settings got 48 expert slots in one trial and 59 in
    # another, and that, not the setting, decided which was faster.
    available = available_memory(moe)

    def measure(knobs: Knobs) -> Trial:
        trial = runner(model_dir, knobs, prompts, tokens, available_bytes=available)
        if trials and trials[0].text and trial.text:
            trial.agreement = round(agreement(trials[0].text, trial.text), 3)
        trials.append(trial)
        report(_line(trial))
        return trial

    reference = measure(base)
    if not reference.safe:
        return None, reference, trials
    best = reference

    # 1. Less memory for macOS, more for the model, while it stays safe and pays.
    reserve = base.reserve_gb - RESERVE_STEP_GB
    while reserve >= floor - 1e-9:
        trial = measure(Knobs(round(reserve, 2), best.knobs.workers, best.knobs.draft, best.knobs.draft_k))
        # Unsafe, or not clearly faster: the memory stays with macOS.
        if not _faster(trial, best):
            break
        best = trial
        reserve -= RESERVE_STEP_GB

    # 2. How many threads read from the SSD.
    for workers in sorted({max(1, base.workers // 2), base.workers * 2} - {base.workers}):
        trial = measure(Knobs(best.knobs.reserve_gb, workers, best.knobs.draft, best.knobs.draft_k))
        if _faster(trial, best):
            best = trial

    # 3. Every draft model with the same tokenizer that is on disk, at a few
    #    k, and no draft at all. A draft's memory comes out of the budget.
    drafts = [str(path) for path in draft_candidates(model_dir, scan_mlx())]
    if best.knobs.draft and best.knobs.draft not in drafts:
        drafts.append(best.knobs.draft)
    options = [(path, k) for path in drafts for k in (2, DRAFT_K, DRAFT_K + 2)]
    if drafts:
        options.append((None, 0))
    start = best.knobs
    for path, k in options:
        knobs = Knobs(start.reserve_gb, start.workers, path, k)
        if knobs == best.knobs or (path is None and not start.draft):
            continue
        trial = measure(knobs)
        if _faster(trial, best):
            best = trial

    # 4. The winner against the defaults once more, in the order defaults,
    #    winner, winner, defaults. A fanless Mac slows down over a search:
    #    the defaults went from 24.6 to 22.3 tok/s in one, and run in that
    #    order a steady slowdown costs both sides the same.
    if best is not reference:
        first = measure(base)
        winner = [measure(best.knobs), measure(best.knobs)]
        last = measure(base)
        defaults = _mean([first, last])
        challenger = _mean(winner)
        if defaults is None:
            return None, first if not first.safe else last, trials
        if challenger is not None and challenger.tokens_per_second > defaults.tokens_per_second * (1 + MIN_GAIN):
            return challenger, defaults, trials
        report("The defaults were as fast in the final check; keeping them.")
        return defaults, defaults, trials
    return best, reference, trials


def _mean(runs: list[Trial]) -> Trial | None:
    """One trial standing for several runs of the same settings, or None if one failed."""
    if not all(run.usable for run in runs):
        return None
    merged = Trial(runs[0].knobs, text=runs[0].text, detail=runs[-1].detail, agreement=min((run.agreement for run in runs if run.agreement is not None), default=None))
    merged.tokens_per_second = round(sum(run.tokens_per_second for run in runs) / len(runs), 3)
    merged.ttft_seconds = runs[-1].ttft_seconds
    merged.worst_pressure = max(run.worst_pressure for run in runs)
    merged.swap_growth_bytes = max(run.swap_growth_bytes for run in runs)
    return merged


def entry_for(best: Trial, defaults: Trial, trials: list[Trial]) -> dict:
    return {
        "knobs": asdict(best.knobs),
        "tokens_per_second": best.tokens_per_second,
        "defaults_tokens_per_second": defaults.tokens_per_second,
        "trials": len(trials),
        "tuned_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _line(trial: Trial) -> str:
    if trial.killed:
        return f"{trial.knobs.label():<40} stopped: {trial.killed}"
    if trial.error:
        return f"{trial.knobs.label():<40} failed: {trial.error.splitlines()[-1] if trial.error else ''}"
    notes = []
    if trial.detail.get("slots"):
        notes.append(f"experts {trial.detail['slots']}")
    if trial.worst_pressure > 1 or trial.swap_growth_bytes > SAFE_SWAP_BYTES:
        notes.append(f"unsafe: pressure {trial.worst_pressure}, swap +{trial.swap_growth_bytes / 2**20:.0f} MB")
    if trial.agreement is not None and trial.agreement < MIN_AGREEMENT:
        notes.append(f"different text ({trial.agreement:.0%} same)")
    return f"{trial.knobs.label():<40} {trial.tokens_per_second or 0:6.2f} tok/s  " + "  ".join(notes)


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--worker":
    _worker(json.loads(sys.argv[2]))
