# `flowllm tune`: measure the settings on the machine that runs them

flowllm's MLX engine combines several methods: layer streaming for dense
models, the expert cache for mixture-of-experts models, reads past the page
cache, and speculative decoding with a small draft model. Each has a switch
whose best value depends on the Mac and the model, and the defaults were
measured once, on one MacBook Air. `flowllm tune` measures them again where
they will run, and keeps the result.

```bash
flowllm tune mlx:mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit
```

## What it changes

| switch | what it decides | tried |
|---|---|---|
| reserve | memory left to macOS when the model loads; the rest goes to the expert cache or to resident layers | from the default down in 0.5 GB steps to a floor (2 GB for MoE, 4.5 GB for dense) |
| readers | threads reading from the SSD | half and double the default |
| draft k | tokens a same-tokenizer draft model guesses ahead, if one is on disk | 0, 2, 4, 6 |

The reserve goes down only while each step is safe and more than 3 % faster.
Readers and draft are tried at the best reserve.

## How it stays safe and correct

- **One process per candidate**, watched from outside. A candidate is stopped
  at critical memory pressure or 1.5 GB of new swap. One that left normal
  pressure or grew swap by more than 256 MB is never chosen.
- **Greedy text must match.** Every candidate answers the same three prompts
  (an English and a German explanation, a Python function, 48 tokens each,
  after a warm-up) with greedy decoding. Its text must agree with the
  defaults' for at least 90 % of the longer answer, so a switch that changes
  the answer cannot win on speed.
- **The winner runs again next to the defaults** at the end, back to back. It
  is kept only if it is still more than 3 % faster, so a Mac that warmed up
  during the search does not decide.
- **The floor is a choice, not a measurement.** The reserve is fixed when the
  model loads, and MLX memory cannot be swapped, so it is also what apps
  opened later have to share. With nothing else open, 1.5 GB stayed at
  normal pressure and was 6 % faster than 2 GB; 2 GB is the default floor.
  `--min-reserve` changes it.

The result goes to `~/.cache/flowllm/tuned.json`, keyed by the chip and RAM
(`Apple M5, 16 GB`) and by the model's repo and size. `MlxSession`, used by
`flowllm chat` and the web page, reads it, and anything the caller sets
explicitly still wins.

## Measured

MacBook Air M5, 16 GB, Qwen3-30B-A3B-Instruct-2507-4bit, nothing else
open (11.2 GB available before the first of the two tuning runs):

| candidate | tok/s | experts per layer |
|---|---:|---:|
| defaults: reserve 3 GB, 8 readers | 20.97 | 56 |
| reserve 2.5 GB | 22.86 | 60 |
| reserve 2 GB | 24.60 | 65 |
| reserve 2 GB, 4 readers | 24.39 | 65 |
| reserve 2 GB, 16 readers | 24.56 | 65 |
| final check: defaults | 21.35 | 57 |
| final check: reserve 2 GB, 8 readers | **24.61** | 65 |

Kept: reserve 2 GB, 8 readers, **+15 %** over the defaults. Every candidate
stayed at normal pressure with no swap. The number of readers made no
difference. A first run with a 1.5 GB floor reached 25.90 and 25.99 tok/s
at 1.5 GB (69 experts per layer), +21 % against 21.44 for the defaults in
its own final check.

After tuning, the same four chat prompts as in [moe-experts.md](moe-experts.md)
(temperature 0.7) ran at 25.4, 31.8, 21.7 and 24.3 tok/s with 64 experts per
layer, against 20.6, 25.7, 16.1 and 18.1 in the earlier run with 53. Those two
runs started with different free memory, so the tuner's back-to-back numbers
above are the comparison.

No draft model was tried: none with Qwen3's tokenizer is on disk. The dense
path has unit tests for the search but has not been tuned on this Mac; the
32B was deleted before the tuner existed.
