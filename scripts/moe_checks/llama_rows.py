"""llama.cpp on the MoE GGUF at several -ngl values, the self-test's way.

usage: python llama_rows.py <gguf> <ngl> [<ngl> ...]

Each setting: one warm-up answer, two timed, the faster counts (as in
`flowllm selftest --big moe`). Each process is watched: stopped at critical
pressure or 1.5 GB of new swap, and the sweep stops at the first setting
that was not safe. One JSON line per setting.
"""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path
import time

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowllm.selftest import MOE_CHAT, MOE_TOKENS, parse_llama_timings, plausible_llama_eval  # noqa: E402

SWAP_LIMIT = int(1.5 * 2**30)


def pressure() -> int:
    try:
        return int(subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True))
    except Exception:
        return 1


def run(command: list[str]) -> dict:
    swap0 = psutil.swap_memory().used
    started = time.perf_counter()
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                             text=True, start_new_session=True, env={**os.environ, "LC_ALL": "C"})
    worst, grown, killed = 1, 0, None
    while child.poll() is None:
        level = pressure()
        worst = max(worst, level)
        grown = max(grown, psutil.swap_memory().used - swap0)
        if level >= 4 or grown > SWAP_LIMIT:
            killed = f"pressure {level}, swap +{grown / 2**30:.1f} GB"
            os.killpg(child.pid, signal.SIGKILL)
            break
        time.sleep(0.25)
    out, err = child.communicate()
    elapsed = time.perf_counter() - started
    rate, ttft = parse_llama_timings(err)
    if rate is not None and not plausible_llama_eval(err, elapsed):
        rate = None
    return {"tok_s": rate, "ttft": ttft, "worst_pressure": worst, "swap_mb": round(grown / 2**20), "killed": killed,
            "seconds": round(elapsed, 1), "text": out.strip()[:80], "err": None if rate else err[-300:]}


gguf = sys.argv[1]
for ngl in (int(value) for value in sys.argv[2:]):
    command = ["llama-completion", "-m", gguf, "-p", MOE_CHAT, "-n", str(MOE_TOKENS), "--no-display-prompt",
               "--temp", "0", "-no-cnv", "-ngl", str(ngl), "--no-repack", "-t", str(os.cpu_count() or 4)]
    runs = [run(command) for _ in range(3)]
    timed = runs[1:]
    safe = all(r["killed"] is None and r["worst_pressure"] <= 1 and r["swap_mb"] <= 256 for r in runs)
    best = max(timed, key=lambda r: r["tok_s"] or 0)
    print(json.dumps({"gguf": os.path.basename(gguf), "ngl": ngl, "safe": safe, "best_tok_s": best["tok_s"],
                      "best_ttft": best["ttft"], "runs": runs}), flush=True)
    if not safe:
        break
