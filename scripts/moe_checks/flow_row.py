"""flowllm's MoE self-test row, alone: tuned settings, same prompt, 3 answers after a warm-up."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowllm.backends import mlx_tune  # noqa: E402
from flowllm.backends.mlx_stream import available_memory, repo_name, scan_mlx  # noqa: E402
from flowllm.selftest import MOE_MLX, MOE_TOKENS, PROMPT  # noqa: E402

path = next(found for found in scan_mlx() if repo_name(found) == MOE_MLX)
tuned = mlx_tune.load_tuned(path)
knobs = mlx_tune.Knobs(**tuned["knobs"]) if tuned else mlx_tune.defaults_for(path)
available = available_memory(True)
trial = mlx_tune.run_trial(path, knobs, (PROMPT,) * 3, MOE_TOKENS, available_bytes=available)
print(json.dumps({"engine": "flowllm", "available_gb": round(available / 2**30, 2), "knobs": knobs.label(),
                  "tok_s": trial.tokens_per_second, "ttft": trial.ttft_seconds, "detail": trial.detail,
                  "worst_pressure": trial.worst_pressure, "swap_mb": round(trial.swap_growth_bytes / 2**20),
                  "killed": trial.killed, "error": (trial.error or "")[-300:] or None}), flush=True)
