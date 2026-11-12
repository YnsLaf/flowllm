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
| draft | every model on disk with the same tokenizer and at most 1/16 the size, at k = 2, 4, 6, and no draft | at the best reserve and readers |

The reserve goes down only while each step is safe and more than 3 % faster.
A draft model's memory comes out of the expert cache, not the reserve.

## How it stays safe and correct

- **One process per candidate**, watched from outside. A candidate is stopped
  at critical memory pressure or 1.5 GB of new swap. One that left normal
  pressure or grew swap by more than 256 MB is never chosen.
- **Greedy text must match.** Every candidate answers the same three prompts
  (an English and a German explanation, a Python function, 48 tokens each,
  after a warm-up) with greedy decoding. Its text must agree with the
  defaults' for at least 90 % of the longer answer, so a switch that changes
  the answer cannot win on speed.
- **Free memory is read once.** Every candidate plans with the memory that was
  free when the search started. Read in each child process, it drifted while
  the previous child's memory came back: the defaults got 48 expert slots in
  one trial and 59 in another, and that decided more than the setting did.
- **The final check cancels heat.** The fanless MacBook Air slows down over a
  search (the defaults went from 24.6 to 22.3 tok/s within one). At the end
  the defaults and the winner run in the order defaults, winner, winner,
  defaults, and the means are compared, so a steady slowdown costs both the
  same. The winner is kept only if it is still more than 3 % faster.
- **The floor is a choice, not a measurement.** The reserve is fixed when the
  model loads, and MLX memory cannot be swapped, so it is also what apps
  opened later have to share. With nothing else open, 1.5 GB stayed at
  normal pressure and was 6 % faster than 2 GB; 2 GB is the default floor.
  `--min-reserve` changes it.

The result goes to `~/.cache/flowllm/tuned.json`, keyed by the chip and RAM
(`Apple M5, 16 GB`) and by the model's repo and size. `MlxSession`, used by
`flowllm chat` and the home screen, reads it, and anything the caller sets
explicitly still wins.

## Measured

MacBook Air M5, 16 GB, Qwen3-30B-A3B-Instruct-2507-4bit, nothing else open,
11.0 GB available at the start:

| candidate | tok/s | experts per layer |
|---|---:|---:|
| defaults: reserve 3 GB, 8 readers | 22.17 | 60 |
| reserve 2.5 GB | 24.34 | 64 |
| reserve 2 GB | 25.61 | 68 |
| reserve 2 GB, 4 readers | 25.12 | 68 |
| reserve 2 GB, 16 readers | 25.64 | 68 |
| final check: defaults, 2 GB, 2 GB, defaults | 22.82, 25.03, 24.71, 21.55 | 60 / 68 |

Kept: reserve 2 GB, 8 readers, **24.87 against 22.19 tok/s, +12 %**. Every
candidate stayed at normal pressure with no swap. The number of readers made
no difference in any run.

### Draft models make the MoE model slower

An earlier search on the same day had Qwen3-0.6B-4bit (0.34 GB) and
Qwen3-1.7B-4bit (0.97 GB) on disk, both with the same `tokenizer.json` as the
30B. With 2 GB reserve and 8 readers, same free memory for every candidate:

| | k = 2 | k = 4 | k = 6 |
|---|---:|---:|---:|
| no draft | 27.22 | | |
| Qwen3-0.6B | 23.58 | 19.55 | 16.73 |
| Qwen3-1.7B | 21.92 | 19.13 | 14.10 |

One token of this model already costs little: about 3B of its 30B
parameters run, and most of the experts it needs are cached. A draft
costs nearly as much as it saves, and checking several guesses at once
touches more experts. The dense 32B was the opposite case: every token read
the whole model, and a 1.5B draft about doubled its speed. Both drafts were
deleted after this.

With k = 2, both drafts gave greedy text that differed from the plain run
after the first few words (8 % shared); with k = 4 and 6 the text matched.
That was not investigated further, since the draft is slower either way.

### Earlier runs, before the two fixes above

The first search (each child read free memory itself, final check defaults
then winner) kept 2 GB at 24.61 against 21.35 tok/s (+15 %); with a 1.5 GB
floor, 25.99 against 21.44 (+21 %). A later one with the drafts on disk
measured the winner 10 % ahead at first, then rejected it in a final check
run after six minutes of load (22.33 for the defaults, then 21.51 for the
winner); that is what led to the defaults-winner-winner-defaults order.

The dense path has unit tests for the search but has not been tuned on
this Mac; the 32B was deleted before the tuner existed.
