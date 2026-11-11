"""Five minutes of non-stop generation: words per 30 s window, for one engine.

usage: python sustained.py flowllm
       python sustained.py llama <gguf> <ngl>

Both write a long essay with the end token ignored, greedy, and both are
timed the same way: words of the streamed text per 30-second window,
counted from the first token. Prints one JSON line.
"""

import json
import os
import select
import subprocess
import sys
from pathlib import Path
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

SECONDS = 300
WINDOW = 30
ESSAY = ("Write a very long and detailed essay about the history of computing, from the abacus to modern "
         "artificial intelligence. Use many sections and go into depth in each one.")


def windows(stamps: list[tuple[float, str]], start: float) -> list[float]:
    """Words per second in each full window after ``start``."""
    counts = [0] * (SECONDS // WINDOW)
    after_space = True
    for when, piece in stamps:
        index = int((when - start) // WINDOW)
        # A word is counted in the window where its first letter arrived.
        starts = 0
        for char in piece:
            if char.isspace():
                after_space = True
            elif after_space:
                starts += 1
                after_space = False
        if 0 <= index < len(counts):
            counts[index] += starts
    return [round(count / WINDOW, 2) for count in counts]


def flowllm() -> dict:
    import mlx.core as mx
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    from flowllm.backends.mlx_stream import MlxSession, repo_name, scan_mlx
    from flowllm.selftest import MOE_MLX

    path = next(found for found in scan_mlx() if repo_name(found) == MOE_MLX)
    session = MlxSession(path)
    info = session.info()
    session.tokenizer._eos_token_ids = set()
    prompt = session.tokenizer.apply_chat_template([{"role": "user", "content": ESSAY}], add_generation_prompt=True)
    stamps, tokens = [], []
    began = time.perf_counter()
    first = None
    for response in stream_generate(session.model, session.tokenizer, prompt, max_tokens=20000, sampler=make_sampler(temp=0.0)):
        now = time.perf_counter()
        if first is None:
            first = now
        stamps.append((now, response.text))
        tokens.append(now)
        if now - first >= SECONDS:
            break
    per_window = [0] * (SECONDS // WINDOW)
    for when in tokens:
        index = int((when - first) // WINDOW)
        if 0 <= index < len(per_window):
            per_window[index] += 1
    return {
        "engine": "flowllm", "settings": info.get("experts_cached"), "tuned": info.get("tuned"),
        "first_token_s": round(first - began, 2), "tokens": len(tokens),
        "words_per_s": windows(stamps, first), "tokens_per_s": [round(c / WINDOW, 2) for c in per_window],
        "hit_rate": session.info().get("expert_hit_rate"), "peak_gb": round(mx.get_peak_memory() / 2**30, 2),
        "text_start": "".join(piece for _w, piece in stamps)[:120],
    }


def llama(gguf: str, ngl: int) -> dict:
    from flowllm.selftest import MOE_CHAT

    prompt = MOE_CHAT.replace("Explain what a transformer layer does in two short sentences.", ESSAY)
    command = ["llama-completion", "-m", gguf, "-p", prompt, "-n", "20000", "-c", "16384", "--ignore-eos",
               "--no-display-prompt", "--temp", "0", "-no-cnv", "-ngl", str(ngl), "--no-repack", "-t", str(os.cpu_count() or 4)]
    began = time.perf_counter()
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                             env={**os.environ, "LC_ALL": "C"}, start_new_session=True)
    stamps = []
    first = None
    fd = child.stdout.fileno()
    pending = b""
    while True:
        ready, _, _ = select.select([fd], [], [], 1.0)
        now = time.perf_counter()
        if ready:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            pending += chunk
            try:
                text, pending = pending.decode("utf-8"), b""
            except UnicodeDecodeError:
                continue
            if first is None and text.strip():
                first = now
            if first is not None:
                stamps.append((now, text))
        if first is not None and now - first >= SECONDS:
            break
        if child.poll() is not None and not ready:
            break
    os.killpg(child.pid, 9)
    child.wait()
    return {
        "engine": f"llama.cpp ngl {ngl}", "gguf": os.path.basename(gguf),
        "first_output_s": round((first or now) - began, 2),
        "words_per_s": windows(stamps, first) if first else [],
        "text_start": "".join(piece for _w, piece in stamps)[:120],
    }


if __name__ == "__main__":
    result = flowllm() if sys.argv[1] == "flowllm" else llama(sys.argv[2], int(sys.argv[3]))
    print(json.dumps(result, ensure_ascii=False), flush=True)
    os._exit(0)
