# A 30B mixture-of-experts model on 16 GB: the expert cache

Qwen3-30B-A3B is about as large on disk as Qwen2.5-32B: 17.2 GB as an MLX
4-bit folder, against 16 GB of RAM. But it is a mixture-of-experts model.
Each of its 48 layers has 128 small feed-forward experts, and a router picks
8 of them for each token. A token runs about 3B of the 30B parameters.

The dense 32B has to read every weight for every token, so streaming it is
bound by the SSD (about 1 tok/s, see [mlx-streaming.md](mlx-streaming.md)).
The MoE model only needs the experts the router picked, and the same experts
come back token after token. That is what this engine uses.

## How it works

`flowllm/backends/mlx_experts.py`, used by `MlxSession` for any MLX model
whose experts are stacked in `switch_mlp` tensors and that does not fit:

1. Everything except the experts stays in memory: attention, norms, the
   router, embeddings and the output head. For Qwen3-30B-A3B that is under
   1 GB.
2. Each MoE layer gets a fixed cache of expert slots on the GPU, all the same
   size, allocated once. One expert is 2.53 MB (three projections with their
   scales and biases).
3. When a layer runs, its router's choice is evaluated first. The chosen
   experts that are not cached are read from the SSD straight into free
   slots, past the page cache, eight reads in parallel. The least recently
   used expert gives up its slot.
4. mlx-lm's own `SwitchGLU` then runs on the slots, with expert ids
   replaced by slot ids. When one call needs more experts than there are
   slots, as a prompt does, the experts go through in groups that fit and the
   outputs are summed.

The cache fills from use. All memory left after a 3 GB reserve goes to it,
counting the file cache macOS can give back. Right after a llama.cpp run,
counting only psutil's "available" left 23 slots per layer and 8.4 to 11.2
tok/s; counting the file cache too gave 53 slots, at normal pressure. A
minute later psutil reported 8.5 GB while vm_stat showed 4.1 GB free plus
6.4 GB of file pages.

Correctness: `tests/test_mlx_experts.py` builds a small random Qwen3-MoE
model, and checks that the logits for a prompt and four single tokens match
the fully loaded model with 16, 6 and 2 slots per layer. With 2 slots every
call goes through the grouped path and evicts.

## Measured

MacBook Air M5, 16 GB, macOS 27.0.1, `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit`,
temperature 0.7, top-p 0.9, decode rate after the first token. Four chat
prompts: a short English explanation (stops at about 55 tokens), a German
explanation and a Python function (256 tokens each), and the first prompt
again.

How much memory the cache gets is what matters:

| reserve | slots per layer | decode hit rate | tok/s (3 prompts, 64 tokens) | peak MLX memory |
|---:|---:|---:|---|---:|
| 6.5 GB | 17 | 0.59 to 0.68 | 7.4 / 8.9 / 7.8 | 2.86 GB |
| 4.5 GB | 32 | 0.73 to 0.83 | 12.6 / 13.3 / 10.0 | 4.64 GB |
| 3.5 GB | 39 | 0.78 to 0.88 | 15.1 / 16.2 / 11.3 | 5.47 GB |
| 2.5 GB | 51 | 0.87 to 0.94 | 19.3 / 20.9 / 14.7 | 6.90 GB |

Every run stayed at normal memory pressure with no swap growth, under a
guard that stops the run at critical pressure or 3 GB of new swap. With
Chrome and another model open, only 6.3 GB was available and the same
engine ran at 6.5 to 8.4 tok/s with the minimum of 16 slots.

The same four prompts through `MlxSession` (3 GB reserve, 53 slots) and,
right before it, through llama.cpp on the CPU with the Q4_K_M GGUF of the
same model (18.56 GB, `-ngl 0 --no-repack -t 10`, the file mapped, as
TinyGiant measured its baseline):

| prompt | flowllm tok/s | first token | llama.cpp tok/s | llama.cpp prompt |
|---|---:|---:|---:|---:|
| transformer, short | **20.6** | 2.1 s | 15.6 | 4.3 s |
| German, 256 tokens | **25.7** | 1.2 s | 23.2 | 4.6 s |
| Python, 256 tokens | **16.1** | 1.1 s | 13.1 | 3.7 s |
| transformer, again | **18.1** | 1.2 s | 16.1 | 4.1 s |

flowllm is 11 to 32 % faster per token and reaches the first token about
three times sooner. llama.cpp is close because macOS keeps the experts it
uses in the page cache by itself; llama.cpp's own `llama-bench` (random
tokens, 64 generated) gave 16.9 ± 1.0 tok/s at 10 threads and 10.4 ± 2.6 at
the default 4. The CPU repack had to be off: with it, swap grew by 3 GB
within 30 s and the guard stopped the run. llama.cpp on the GPU and Ollama
were not run: the file is larger than the Metal limit (12.7 GB), and the
same setup with the 32B ran macOS out of memory.

Code needs other experts than chat: the Python prompt has the lowest hit
rate and speed in every run.

A draft model makes this model slower: Qwen3-0.6B and Qwen3-1.7B gave 14 to
24 tok/s at k = 2 to 6, against 27 without a draft (greedy, measured by
`flowllm tune`, see [tune.md](tune.md)). A token of this model is already
cheap, so the draft stays off by default for MoE models.

## The self-test row

```bash
flowllm selftest --big moe
```

runs the comparison as a report: flowllm's MLX engine with the settings
`flowllm tune` kept, then llama.cpp on the CPU with the Q4_K_M GGUF
(18.56 GB, downloaded once). Every engine gets the same chat prompt in
Qwen's template, greedy, 64 tokens. llama.cpp uses all cores, answers once
to warm the page cache, and the faster of two timed answers counts.

On the M5 (2026-11-11, after `flowllm tune`):

| | tok/s | first token |
|---|---:|---:|
| **flowllm, MLX, 75 experts per layer** | **30.88** | 0.47 s |
| llama.cpp, CPU, 10 threads | 14.53 | 3.88 s |
| Ollama | not run | |

llama.cpp's speed depends on how much of the file is in the page cache:
the same row gave 10.25, 10.44 and 15.24 tok/s in three earlier runs with
one timed answer, which is why it now gets the faster of two.

One run on the same Mac, from a terminal set to German, reported llama.cpp
at 56.00 tok/s with no prompt time, for an answer that took 16.9 s. The
next run kept llama.cpp's timing lines and showed why: its printf follows
the locale and wrote `16,95 tokens per second`, and the parser read only
the digits after the comma. llama.cpp now runs with `LC_ALL=C`, the parser
reads decimal commas too, and a rate whose eval line counts fewer than four
tokens or takes longer than the run itself is dropped. In that German run
llama.cpp was really at 16.95 and 15.61 tok/s. Later self-tests: flowllm
28.21 tok/s (first token 0.54 s) against llama.cpp 15.19 (3.98 s), and,
with a German locale, 24.96 against 12.59 (4.46 s).

### When the Mac has less free memory, llama.cpp can win

Seven self-tests in a row on the same M5, from Younes' terminal, with the
Mac's free memory going down between them (other apps, compressed memory):

| run | flowllm tok/s | experts per layer | llama.cpp tok/s |
|---:|---:|---:|---:|
| 1 | 26.8 | 66 | (misread, see above) |
| 2 | 23.1 | 58 | 16.95 (from the kept lines) |
| 3 | 25.4 | 63 | 16.6 |
| 4 | 23.1 | 58 | 17.4 |
| 5 | 20.4 | 53 | 17.1 |
| 6 | 13.1 | 33 | 15.0 |
| 7 | 13.5 | 34 | 17.8 |

llama.cpp stayed between 15 and 18. flowllm's speed follows its expert
cache, which is sized from the memory free when the model loads; below
about 45 experts per layer llama.cpp was faster. llama.cpp's cache is the
page cache, which macOS grows and shrinks with free memory, and in these
runs it kept up to 8 GB of the GGUF from the runs before.

Two ideas for the small-cache case did not help (same free memory for both
sides, order A, B, B, A):

- **The page cache behind the expert cache** (reads without `F_NOCACHE`, so
  an evicted expert might come back from RAM): 13.94 and 14.24 tok/s against
  13.11 and 15.24 without, 38 experts per layer. No gain.
- **Least frequently used instead of least recently used** eviction, the way
  TinyGiant pins its hot experts: 18.17 and 17.57 against 19.12 and 18.91,
  hit rate 0.850 against 0.855, 53 experts per layer. Slower.

At 38 experts per layer, a quarter of the chosen experts miss, about 240 MB
read per token, and each layer waits for its reads.

- **Reading the next layer's experts ahead.** Each MoE layer asked the next
  layer's router with its own input, rescaled from its RMS norm to the next
  one's (`x * w_next / w_this`), and started reading the guessed experts
  while the GPU computed. The guesses were good: 87 to 88 % of the experts
  read ahead were then used, and the hit rate rose from 0.73 to 0.86 (35
  experts per layer) and from 0.82 to 0.89 (47). It was still slower:
  10.51 and 10.68 against 12.73 and 12.76 tok/s with 35 per layer, 13.55
  and 13.13 against 16.49 and 16.53 with 47. Giving the guessed reads
  threads of their own and waiting only for the experts a layer uses
  changed nothing (10.58 and 10.74 against 12.64 and 12.69). The guess
  alone, without reading, cost nothing (12.59 and 12.52 against 12.68 and
  12.03). So the reads themselves cost: one in eight was not needed, and
  they ran alongside the reads a layer was waiting for, while the GPU work
  they could hide is only about half a millisecond per layer. The first
  version also showed that refilling a slot before MLX had run the lazily
  built computation of the previous token can corrupt the output, which
  the logits test caught.

At the end of the run, the self-test prints flowllm, llama.cpp and Ollama
one under the other, with tokens per second, words per second (the words
of each answer at its token rate) and the time to the first token.

**Ollama is not run on a 16 GB Mac.** It loads the file in its own server
process. With `num_gpu 0`, swap grew by 3.3, 3.2 and 4.2 GB within seconds
of the load in three runs, and a watch on the self-test's side cannot stop a
load inside Ollama's server in time. The row runs where RAM is at least 1.5
times the file. Every compare row now runs under a memory watch that stops
llama.cpp, and asks Ollama to unload, when swap grows by 1.5 GB or pressure
turns critical.

## Three checks before calling it a result

Asked for after the self-test, all on the same Mac on 2026-11-11, under the
memory guard. The raw numbers are in `docs/progress/moe_checks.json`.

**1. llama.cpp with layers on the GPU.** The self-test runs llama.cpp on the
CPU. With part of the model on the GPU (`-ngl`, Q4_K_M, same prompt, warm-up
plus the faster of two):

| `-ngl` | tok/s | memory |
|---:|---:|---|
| 0 (CPU only) | 14.41 | normal |
| 8 | 2.78 | normal |
| 16 | stopped | critical pressure |

The file is larger than Metal's working-set limit (12.7 GB), so all layers on
the GPU is not possible here. With 8 layers on the GPU llama.cpp was five
times slower, and 16 reached critical memory pressure. On this Mac the CPU
setting the self-test uses is llama.cpp's fastest.

**2. Same file size.** The MLX folder is 4-bit with groups of 64 (17.18 GB);
Q4_K_M mixes 4 and 6 bits (18.56 GB), so llama.cpp read about 8 % more per
token. Q4_0 (17.38 GB) is nearly the same size. Back to back:

| | tok/s | first token |
|---|---:|---:|
| **flowllm, MLX 4-bit, 66 experts per layer, 10.75 GB free** | **25.68** | 0.62 s |
| llama.cpp, CPU, Q4_0 | 16.58 | 3.94 s |

**3. Five minutes without a break.** One long essay each, greedy, the end
token ignored, words per 30-second window counted the same way from both
streams; flowllm first, then 180 s idle, then llama.cpp with Q4_0 on the CPU.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/progress/sustained_moe_dark.png">
    <img src="../assets/progress/sustained_moe_light.png" alt="Words per second over five minutes: flowllm from 19.4 to about 12, llama.cpp from 14.9 to about 5" width="920">
  </picture>
</p>

flowllm went from 26.4 tok/s in the first half minute to 19 to 20 from the
third minute on, 21.2 on average (6361 tokens in 300 s), with 65 experts per
layer, a hit rate of 0.96, normal memory pressure and no swap. llama.cpp went
from 14.9 to 4.3 to 5.6 words per second. Both slow down; the fanless Mac
warms up and the text grows, so every new token attends to more of it. Which
of the two costs more was not measured. llama.cpp lost about 70 % from the
first window to the last, flowllm 35 % in words (28 % in tokens). From the
third minute on flowllm wrote 2.0 to 3.0 times as many words per second.

What this does not cover: one Mac, one prompt per check, and temperature 0.
The two texts differ, so words per token differ a little between them.

## Other projects

Two projects were named as comparisons:

- **TinyGiant** ([github.com/jerryjokesalot/tinygiant](https://github.com/jerryjokesalot/tinygiant))
  runs the same model family (Qwen3-30B-A3B, Q4_K_M GGUF) on the CPU with a
  re-laid-out expert file, a calibrated hot set of experts pinned in RAM and
  fused Q4×Q8 kernels. Its README reports 2.68 tok/s on an M1 with 16 GB
  (llama.cpp CPU 1.06 there) and 4.83 to 5.08 on an M3 with 16 GB. Those
  are different Macs, so they are not compared with the table above. What
  was taken from it: keep everything but the experts resident, and cache the
  experts that are used. What is different here: the GPU instead of the CPU,
  mlx-lm's kernels, and a cache that fills from use instead of a calibration
  pass.
- **VeloxQuant-MLX** ([pypi.org/project/VeloxQuant-MLX](https://pypi.org/project/VeloxQuant-MLX/))
  compresses the KV cache of mlx-lm models to fit longer contexts. Its own
  tables show decode speed equal to or below plain fp16, and no tok/s figure
  of 4.2 appears on its pages (there is a kernel speedup of "1.2 to 4.2×").
  The KV cache is not what limits flowllm on short chats, so nothing was
  taken from it yet. It may matter for long conversations.

## Not done yet

- Reading the next layer's experts while the current one runs. The router of
  the next layer needs this layer's output, so it would have to be a guess.
- A smarter eviction rule than least recently used, or a pinned hot set like
  TinyGiant's.
- Heat: the runs above are a minute or two each.
