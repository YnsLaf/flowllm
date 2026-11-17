# Benchmarks

The charts on this page are drawn by `python scripts/make_charts.py` from
[`docs/benchmarks/results.json`](benchmarks/results.json). Every number in that
file was copied out of a self-test report or out of a write-up that recorded a
run. Nothing on this page was measured again, and a missing run is written as
a sentence rather than drawn as a zero.

The machine on every chart is a MacBook Air, Apple M5, 16 GB, macOS 27.0.1.
The footer of each chart names that machine and either the self-test report id
or, when the run was never given one, the file the number was copied from.

Labels are rounded so they can be read. The JSON keeps the copied value. A ±
is the sample standard deviation of the repeats, and it is drawn only when the
source recorded one. llama.cpp and Ollama rows are usually a single figure.

The Xeon numbers, including the group-wise int4 chart, stay in
[cpu-benchmark.md](cpu-benchmark.md). They are a different machine. The older
per-row int4 sweep and long charts were removed: those runs were not repeated
for the group-wise weights, so they were not redrawn.

## How the clocks were read

`flowllm selftest` is greedy. The prompt asks what a transformer layer does.
Where a row says 16 tokens, that is 16 new tokens and three repeats for the
flowllm rows. The 7B engine rows are 8 new tokens. The 30B mixture-of-experts
self-test is 64 tokens.

llama.cpp's tok/s is `n_eval / t_eval_ms` and its time to first token is
`t_p_eval_ms`, both from `llama_perf_context`. Ollama's tok/s is
`eval_count / eval_duration` and its time to first token is
`prompt_eval_duration`. The details are in
[llamacpp-backend.md](llamacpp-backend.md).

On the 30B run, llama.cpp answers once to warm the page cache and the faster
of two timed answers counts. It uses all cores. Ollama is not run on this Mac
for that model: in three earlier loads, with `num_gpu 0`, swap grew by 3.2 to
4.2 GB within seconds, and a watch on the self-test cannot stop a load inside
Ollama's server in time.

The MLX 32B table in [mlx-streaming.md](mlx-streaming.md) is single runs of one
prompt, 32 tokens, greedy. That page does not name a clock beyond tok/s, and
those rows have no self-test report id. They are not the same experiment as
the GGUF self-tests plotted under them.

## Qwen3-30B-A3B, the self-test

<img src="../assets/benchmarks/moe_qwen3.png" alt="Qwen3-30B-A3B: flowllm 30.6 tok/s and 0.49 s to the first token, llama.cpp 19.5 tok/s and 3.76 s. Ollama was not run." width="920">

Report `mac-20261111-213719`, `flowllm selftest --big moe`, after `flowllm tune`.
11.6 GB was free at the start. flowllm's MLX engine kept an expert cache;
llama.cpp mapped the 18.56 GB Q4_K_M GGUF and ran on the CPU.

| | tok/s | words/s | first token |
|---|---:|---:|---:|
| flowllm, MLX, expert cache | 30.607 | 26.91 | 0.491 s |
| llama.cpp, CPU, Q4_K_M | 19.52 | 16.79 | 3.762 s |
| Ollama | not run | | |

This is the run where flowllm is ahead. It is not the only run. Q4_K_M is
also a larger file than the MLX 4-bit folder (17.18 GB), which is why the
same-size check is below.

## When free memory drops, llama.cpp wins

<img src="../assets/benchmarks/moe_low_memory.png" alt="Seven 30B self-tests. flowllm falls from 26.8 to 13.5 tok/s as the expert cache shrinks. llama.cpp stays near 15 to 18 and is faster on the last two runs." width="920">

Seven self-tests in a row, from the same Mac, written up in
[moe-experts.md](moe-experts.md). No per-run report id was kept. Free memory
fell between them because other apps were open. flowllm's speed follows how
many experts it can cache. llama.cpp stayed between 15 and 18 tok/s.

| run | experts per layer | flowllm tok/s | llama.cpp tok/s |
|---:|---:|---:|---:|
| 1 | 66 | 26.8 | misread, not plotted |
| 2 | 58 | 23.1 | 16.95 |
| 3 | 63 | 25.4 | 16.6 |
| 4 | 58 | 23.1 | 17.4 |
| 5 | 53 | 20.4 | 17.1 |
| 6 | 33 | 13.1 | 15.0 |
| 7 | 34 | 13.5 | 17.8 |

Run 1's llama.cpp figure was a locale bug (the parser read a decimal comma)
and is left off the chart. Below about 45 experts per layer, llama.cpp was
faster. That is the case the headline chart does not show.

## Five minutes, both slowing down

<img src="../assets/benchmarks/moe_sustained.png" alt="Five minutes of Qwen3-30B-A3B. flowllm words per second fall from 19.4 to 12.6. llama.cpp falls from 14.9 to 4.3." width="920">

Copied from [`docs/progress/moe_checks.json`](progress/moe_checks.json), measured
2026-11-11. No self-test report id. One essay each, greedy, the end token
ignored, words counted the same way from both streams. flowllm ran first, then
180 seconds idle, then llama.cpp on the CPU with Q4_0 (17.38 GB). Each point
is one 30-second window.

flowllm's words went from 19.43 to 12.63. Its tokens, which llama.cpp's side
did not record per window, went from 26.43 to 19.17, 6361 tokens in 300
seconds, 65 experts per layer, hit rate 0.9638, first token at 2.36 s. Memory
pressure stayed normal and swap did not grow. llama.cpp's words went from
14.9 to 4.27. Both slow down: the Mac has no fan, and every new token attends
to a longer text. Which of those two costs more was not measured. From the
third minute on, flowllm still wrote more words per second than llama.cpp.
The first window is not the number to quote on its own.

## Same file size

<img src="../assets/benchmarks/moe_same_size.png" alt="Qwen3-30B-A3B at a matched file size: flowllm 25.68 tok/s and 0.62 s, llama.cpp Q4_0 16.58 tok/s and 3.94 s." width="920">

Same file, same day, still no report id. The MLX folder is 4-bit with groups
of 64 (17.18 GB). Q4_0 is 17.38 GB, close to that, where Q4_K_M is 18.56 GB.
Back to back, with 10.75 GB free and 66 experts per layer: flowllm 25.682
tok/s, first token 0.621 s; llama.cpp 16.58 tok/s, first token 3.942 s.
flowllm is still ahead when the files are the same size. It is a slower
absolute number than the 30.6 tok/s self-test, which had more of the cache
resident.

## llama.cpp on the GPU was slower

<img src="../assets/benchmarks/moe_llama_gpu.png" alt="llama.cpp on Qwen3-30B-A3B: 14.41 tok/s on the CPU, 2.78 with 8 GPU layers, 16 GPU layers stopped for memory pressure." width="920">

The self-test runs llama.cpp on the CPU. This check, again from
`moe_checks.json` with no report id, is why. Q4_K_M, the same prompt, greedy,
64 tokens, warm-up plus the faster of two:

| GPU layers | tok/s | first token | memory |
|---:|---:|---:|---|
| 0 | 14.41 | 5.11 s | normal |
| 8 | 2.78 | 6.42 s | normal |
| 16 | stopped | | critical pressure |

The file is larger than Metal's working-set limit (12.7 GB), so every layer
on the GPU is not possible here. Eight layers was about five times slower.
The CPU setting is the fastest llama.cpp setting that finished.

## Qwen2.5-32B, MLX next to the GGUF runs

<img src="../assets/benchmarks/qwen25_32b.png" alt="Qwen2.5-32B. MLX streamed rows from 0.317 to 0.819 tok/s. flowllm on llama.cpp 0.177, llama.cpp 0.050, Ollama 0.047. Not one run." width="920">

These are not one bake-off, and the chart is split so it does not pretend
they are.

The MLX rows are the whole table from [mlx-streaming.md](mlx-streaming.md),
11 November 2026, `mlx-community/Qwen2.5-32B-Instruct-4bit` (18.4 GB). One
prompt, greedy, 32 tokens, single runs, no report id. The text was the same
in every row. A draft helps: 0.819 tok/s with 12 resident layers and a 0.5B
draft at k=4, against 0.398 with no draft and 0.317 with nothing resident.
k=5 with the 1.5B draft (0.685) does not beat k=4 (0.815). k=6 (0.807) is a
hair under k=4. Twelve resident layers needed about 10.5 GB free. Zero
resident layers happened with 6.7 GB free.

The GGUF rows are self-tests of the 19.85 GB Q4_K_M file, which is larger
than RAM:

| row | tok/s | report | tokens |
|---|---:|---|---:|
| flowllm on llama.cpp, stream, no draft | 0.177 ± 0.030 | `mac-20261111-144053` | 16 |
| llama.cpp, CPU, mapped file | 0.050 | `mac-20261111-144053` | 16 |
| Ollama, defaults | 0.047 | `mac-20261110-211533` | 8 |

Ollama is the day before, with its default settings, 8 tokens, one run. On
the later run the memory guard stopped Ollama at +3.0 GB of swap, so there
is no CPU-only Ollama number. llama.cpp's all-GPU default and its direct-I/O
mode also ran out of memory. The 0.050 row is the fastest setting that
finished: CPU, mapped file, no repack.

Conversation numbers from the same MLX page (temperature 0.7, German, 1.00,
0.82, and 1.78 tok/s) are a different prompt and a different sampler. They
are not on this chart.

## The 32B draft loses once the Mac is hot

<img src="../assets/benchmarks/qwen25_32b_draft.png" alt="Qwen2.5-32B draft. In both self-tests the draft is slower than no draft. Single runs on a cool machine reach about 0.5 tok/s." width="920">

The MacBook Air has no fan. In both self-tests the draft row came after the
machine had already been busy, and it was slower than the plain row.

| | no draft | draft | report |
|---|---:|---:|---|
| 3 repeats, draft after a long load | 0.195 ± 0.013 | 0.119 ± 0.015 | `mac-20261111-153247` |
| 3 repeats, draft after the plain row | 0.177 ± 0.030 | 0.098 ± 0.007 | `mac-20261111-144053` |

The lower bars are single runs from the same notes, with no report id of
their own, in the order they were written down. They are not averaged into
the rows above.

- Draft on its own: 0.485.
- Three plain runs, 0.200, 0.194, 0.195, then a draft run at 0.159.
- After three minutes idle, three draft runs: 0.494, 0.497, 0.441.
- After four minutes of a pure CPU load (ten `yes` processes, no model): 0.257.

So the draft is faster while the machine is cool, and it stops paying off
under sustained load. macOS reported no thermal warning in `pmset -g therm`.
The slowdown still follows the heat. The write-up is in
[llamacpp-backend.md](llamacpp-backend.md).

A separate set of single runs, 24 tokens, with no report id, found k=8 at
0.795 and 0.738 against 0.225 with no draft. Those are not plotted here.
Above eight guesses the same notes record the pass getting much slower
(k=10 at 0.246, k=12 at 0.227 and 0.195), and a 1.5B draft at k=8 was 0.274.
One configuration of the draft wins. It is not a stable win on this Mac.

## 14B ties, and Ollama is a little ahead

<img src="../assets/benchmarks/qwen25_14b.png" alt="Qwen2.5-14B: flowllm 13.76 tok/s, llama.cpp 13.88, Ollama 14.29. Time to first token 0.36 s, 0.34 s, 0.40 s." width="920">

Report `mac-20261110-210309`. One 8.99 GB Q4_K_M file, greedy, 16 tokens.
About 9 GB of the 16 GB was free, so the file still fit, and all three ran
the same Metal kernels.

| | tok/s | first token |
|---|---:|---:|
| flowllm on llama.cpp | 13.76 ± 0.14 | 0.36 s |
| llama.cpp | 13.88 | 0.34 s |
| Ollama | 14.29 | 0.40 s |

flowllm does not win this one. The tok/s gap is inside the spread of the
flowllm repeats, and llama.cpp is slightly sooner to the first token. This
is not the case flowllm is built for: the model fits.

## 7B ties on llama.cpp, and the engine does not

<img src="../assets/benchmarks/qwen25_7b.png" alt="Qwen2.5-7B: Ollama 26.38, llama.cpp 25.60, flowllm on llama.cpp 25.20. The flowllm engine is 4.31 int8 and 4.00 int4." width="920">

Report `mac-20261110-204452`, greedy. The three top rows are one GGUF. The
engine rows are the prepared int8 and int4 files, 8 new tokens.

| | tok/s | first token |
|---|---:|---:|
| Ollama | 26.38 | 0.21 s |
| llama.cpp (llama-bench) | 25.60 | 0.11 s |
| flowllm on llama.cpp | 25.20 ± 1.12 | 0.19 s |
| flowllm engine, int8 | 4.31 ± 0.01 | 2.21 s |
| flowllm engine, int4 | 4.00 ± 0.01 | 2.32 s |

On the llama.cpp path this is a tie, and llama.cpp is the quickest to the
first token. The flowllm engine is several times slower and is not close.
For a model that fits in memory, matching llama.cpp is the result, not
beating it.

## Regenerating

From the repo root, with matplotlib installed:

```bash
python scripts/make_charts.py
```

The script reads `docs/benchmarks/results.json` and writes
`assets/benchmarks/<id>.png`. It refuses a chart that has no machine line, or
that has neither a report id nor a source. Adding a number means editing the
JSON, and only with a value that already exists in a report or a write-up.
