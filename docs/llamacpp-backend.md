# llama.cpp as a compute backend

llama.cpp is MIT-licensed. flowllm does not vendor it. The binding is the optional package `llama-cpp-python`. The rest of flowllm installs and runs without it, and without a compiler.

## What was evaluated

Four ways to put llama.cpp under the existing streaming engine were checked against the current C API and `llama-cpp-python`.

**Per-layer load and evict.** Not available. `llama_model_load` builds the whole model. There is no supported call that means "map layer 12, run it, free it" while flowllm's prefetch thread owns the schedule. Driving that from Python would mean forking ggml and calling its graph API ourselves. That is the same class of bug as the Metal GEMV: a private kernel with no numerical check against the library. It is not the path here.

**mmap and partial residency.** This is the path llama.cpp actually ships. `use_mmap=True` (the default) maps the GGUF and faults pages when a tensor is read. `use_mlock=True` pins those pages. `n_gpu_layers` copies that many transformer blocks onto the GPU backend. On a Mac that backend is Metal, which is the reason to use llama.cpp at all: its Metal kernels, not ours.

A dense model multiplies every layer on every token. mmap does not leave unused layers on the SSD, because none of them are unused. If the file fits in RAM, the pages stay hot. If it does not, the OS pages them in and out. That is slower than flowllm's one-shard window, and it is still the mechanism llama.cpp provides for a model larger than RAM. MoE models are the case where mmap skips experts. Qwen2.5 is dense.

**Convert flowllm prepare output to GGUF.** Not a faithful conversion. flowllm int4 is groups of 128 with a scale and a minimum, stored in safetensors. llama.cpp Q4_K is a different layout. Loading one as the other would be a silent wrong answer. `flowllm prepare` stays the safetensors path. `--backend llamacpp` reads a `.gguf` only.

**`n_gpu_layers` plus mmap.** This is the viable path, and it is what `--backend llamacpp` does.

## What the backend does

At load, flowllm reads the file size and `{architecture}.block_count` from the GGUF header. It does not read the tensor payload to do that. The pin budget is the same unified-memory budget as the safetensors planner (free or inactive memory, minus the OS reserve, minus 1 GB), unless `--max-ram` is set.

| File vs budget | mmap | mlock | n_gpu_layers |
| --- | --- | --- | --- |
| Fits, GPU present | yes | yes | all (`-1`) |
| Fits, CPU only | yes | yes | 0 |
| Larger than the budget, unified memory (Apple Silicon), file within Metal's working-set limit | yes | no | all (`-1`) |
| Larger than the budget, unified memory, file above that limit | yes | no | as many blocks as the limit holds |
| Larger than the budget, discrete GPU, layer count known | yes | no | as many blocks as the budget can hold |
| Larger than the budget, layer count unknown | yes | no | 0 |

The unified-memory rows were added after the first Mac run. With 4.9 GB free, the 7B Q4_K_M file (4.68 GB) did not fit the budget, and the discrete-GPU rule put 10 of 28 blocks on Metal and the rest on the CPU: 21.5 tok/s. On Apple Silicon the CPU and the GPU read the same pages, so the CPU blocks saved no memory and only ran slower. Every block on Metal measured 25.6 tok/s on the same file. Metal's working-set limit is estimated as three quarters of RAM; the M5 with 16 GB reported `recommendedMaxWorkingSetSize = 12713.12 MB`.

mlock is refused when the file is larger than the budget. Locking a 20 GB file on a 16 GB machine fails or swaps immediately.

`posix_fadvise(SEQUENTIAL)` is applied before load where the OS has it (Linux). macOS does not, so that call is a no-op there. llama.cpp's own readahead still runs.

The Python object is `llama_cpp.Llama`. Generation uses its completion call. tok/s is `n_eval / t_eval_ms` and TTFT is `t_p_eval_ms` from `llama_perf_context`. If that struct is missing, tok/s falls back to completion tokens over wall time, and TTFT stays empty rather than a made-up number.

## 14B and 32B on 16 GB

`bartowski/Qwen2.5-14B-Instruct-GGUF` file `Qwen2.5-14B-Instruct-Q4_K_M.gguf` is one file. Its content-length on the Hub is 8,988,110,976 bytes (8.99 GB). That fits in 16 GB of RAM and does not fit in a pin budget of about 6 GB (what ~7 GB free becomes after the 1 GB headroom). The plan therefore leaves mlock off and puts on the GPU only as many blocks as the budget holds. The rest of the file is mmap'd. Because the model is dense, those CPU blocks are still touched every token. If the machine can hold the 8.99 GB working set, it will. If it cannot, it will page.

Qwen2.5-32B Q4_K_M is about 20 GB. The same plan applies, and on 16 GB a dense 20 GB file will page. `--big` does not download the 32B file.

Measured on the M5 (16 GB, about 9.3 GB available before the run), `flowllm selftest --big`, report `mac-20261110-210309`, greedy, 16 tokens: flowllm on llama.cpp 13.76 ± 0.14 tok/s (TTFT 0.36 s, all 48 blocks on Metal, mlock off), `llama-bench` 13.88 tok/s, Ollama 14.29 tok/s (the same GGUF under a temporary tag). Swap in use peaked at 3.7 GB during the flowllm row (2.0 GB before the run). The file still fit in the free memory, so this is the same-speed case, not yet the larger-than-RAM case. 32B has not been measured.

`--big` does not run `flowllm prepare` on Qwen2.5-14B. That prepare downloads the float16 checkpoint, which is about 28 GB, and holds it in RAM. The 14B target in the selftest is the 8.99 GB GGUF through this backend.

## Larger than RAM: streaming the GGUF

A file above Metal's working-set limit (estimated as three quarters of RAM) is planned as `stream`. Every block runs on the CPU, the CPU backend's repacked weight copy is switched off, and a background thread reads the block region of the file front to back in 32 MB requests, in a loop, while llama.cpp computes.

Why each part is there, from runs on the M5 (16 GB) with `Qwen2.5-32B-Instruct-Q4_K_M.gguf` (19,851,336,576 bytes):

- **All blocks on Metal** (llama.cpp's default) ran macOS out of application memory. Metal keeps the buffers it uses resident, and 19.85 GB does not fit. `llama-bench` finished at 0.040 tok/s and Ollama at 0.047 tok/s (report `mac-20261110-211533`, 8 tokens). flowllm's earlier partial-GPU plan failed with `llama_decode returned -3`.
- **CPU with the repacked copy:** swap grew by 3 GB in 20 seconds and the run was stopped by a memory guard. The repacked weights are anonymous memory, which macOS can only swap.
- **CPU without the repacked copy, no streamer:** 0.059 tok/s, 4 tokens, one run. Pressure stayed normal. The pages are file-backed, and llama.cpp faults them in 16 KB at a time: about 0.8 GB/s, against 6.98 GB/s measured for 64 MB sequential reads of the same file.
- **Same, with the streamer:** 0.239 tok/s, 4 tokens, one run. Correct text, normal pressure.
- Variants that did not help: 3 or 5 GB of the file locked with `mlock` (0.237, 0.220), 4/8/10 threads instead of the default 5 (0.226, 0.220, 0.207), one streaming pass per decode step instead of a free-running loop (0.229, 0.223).

`flowllm selftest --big 32b --no-compare`, report `mac-20261110-215949`, 3 repeats of 8 tokens: **0.181 ± 0.025 tok/s**, TTFT 9.4 s, text "A transformer layer processes input data by attending", the same words llama.cpp and Ollama produced. The memory pressure level stayed at normal (level 1) in all 121 samples taken during the run. That is 4.5 times `llama-bench` and 3.9 times Ollama on the same file. The compare rows were not re-run with the streamer row, because their all-GPU mode is the one that exhausted memory.

What is not known yet: where the remaining 5.5 s per token go. Neither the SSD (pinning did not help) nor the thread count is the limit. Page-table work for the remapped pages is a candidate and has not been measured.

## Larger than RAM, part two: a draft model guesses ahead

### What the remaining time was

`sample` on the streaming 32B run (12 tokens, 0.258 tok/s, 15 s sampled): the top of the stack was `ggml_vec_dot_q4_K_q8_K` (42,566 samples) and `ggml_vec_dot_q6_K_q8_K` (4,628), against 9,647 in the streamer's `preadv`, while the rest of the samples were idle thread waits. So the time went into the CPU's matrix-vector work, not into waiting for the SSD.

Putting part of the model on Metal did not change that. With 16 of 64 blocks on the GPU the run was 0.259 tok/s, and with 24 it was 0.194 (12 tokens each, single runs, streamer on).

### llama.cpp's direct I/O is not an alternative

`llama-bench -lm dio` reads the whole file into memory instead of mapping it. On the CPU (`-ngl 0 --repack 0`) the memory guard stopped it at critical pressure after 3.5 s, and on the GPU (`-ngl -1`) after 14 s. llama.cpp's best setting that finished was `-lm mmap -ngl 0 --repack 0`: 0.0529 tok/s (8 tokens, 1 repeat).

### Speculative decoding on the stream plan

A pass over the 32B model costs about the same whether it scores one token or nine: the weights are read and unpacked once either way. A small model of the same family (`Qwen2.5-0.5B-Instruct-Q8_0.gguf`, 531 MB, on Metal) guesses the next `k` tokens. One big pass checks all of them and keeps the prefix it agrees with. With greedy decoding the output is the big model's own text, and every run below produced the same words as the run without a draft.

32B Q4_K_M, stream plan, 24 tokens, single runs:

| draft | k | tok/s | big passes |
|---|---:|---:|---:|
| none | | 0.225 | 24 |
| 0.5B Q8_0 | 6 | 0.506 | 9 |
| 0.5B Q8_0 | 8 | 0.795, repeat 0.738 | 7 |
| 0.5B Q8_0 | 10 | 0.246 | 6 |
| 0.5B Q8_0 | 12 | 0.227, repeat 0.195 | 7 |
| 1.5B Q8_0 | 8 | 0.274 | 6 |

With the self-test prompt ("...in two short sentences."), 16 tokens, single runs: no draft 0.242, draft k=8 0.528 (7 passes instead of 16), the same with `n_ctx=2048` 0.457.

### Heat decides whether the draft helps

The MacBook Air has no fan. In `flowllm selftest --big 32b` the draft row came after several minutes of full load and was slower than no draft: 0.119 ± 0.015 against 0.195 ± 0.013 (report `mac-20261111-153247`, 3 repeats each). Run on its own, the same bench worker with the draft measured 0.485. A sequence of three no-draft runs (0.200, 0.194, 0.195) followed by a draft run gave 0.159. After three minutes idle, three draft runs in a row gave 0.494, 0.497, and 0.441. After four minutes of a pure CPU load (ten `yes` processes, no model, no I/O), a draft run gave 0.257. macOS reported no thermal or performance warning in `pmset -g therm` at any point, but the slowdown follows the heat.

So the draft roughly doubles the speed while the machine is cool, as in a chat with pauses, and stops paying off under sustained load on a fanless Mac. It stays on by default for the stream plan. `--draft none` turns it off.

Above eight guesses each pass got roughly four times slower, in both repeats. The cause is not known; a different CPU matmul path for wider batches is a guess. The larger 1.5B draft was slow for a reason that is not known either. `k=8` with the smallest matching draft is the default.

The session picks a draft on its own only for the stream plan: the smallest GGUF on disk with the same architecture, tokenizer model, pre-tokenizer, and merge count, at most 1/8 the size of the big file. The token table may differ in length (the 32B pads it to 152,064 entries and the 0.5B to 151,936, over the same 151,387 merges). `flowllm chat --draft none` turns it off, and `--draft PATH` names one. With a draft, llama.cpp's own counters include rejected guesses, so the tok/s comes from the wall clock after the prompt instead.

This idea is not new. Speculative decoding is well known, and pairing it with offloaded weights is what SpecExec does. What is measured here is that it works on top of llama.cpp's kernels and the streamer, on a 16 GB Mac, with a model larger than RAM.

## 32B: all programs in one run

`flowllm selftest --big 32b`, report `mac-20261111-144053`, 16 tokens, greedy, behind a memory guard. llama.cpp and Ollama ran on the CPU from the mapped file (`-ngl 0 --no-repack`, Ollama `num_gpu: 0`), because their all-GPU default grew swap by 3.2 GB until the guard stopped the run.

| row | tok/s | text |
|---|---|---|
| flowllm, stream plan | 0.177 ± 0.030 (3 repeats) | "A transformer layer processes input data by attending to different parts of the input to compute" |
| flowllm, stream plan + draft | 0.098 ± 0.007 (3 repeats, after the row above; see "Heat") | same |
| llama.cpp (`llama-bench -ngl 0 --repack 0`) | 0.050 | "A transformer layer processes input data using self-attention mechanisms..." |
| Ollama (`num_gpu: 0`) | not measured: the guard stopped it at +3.0 GB swap | |

The Ollama figure that exists is from the day before with Ollama's default settings: 0.047 tok/s, 8 tokens, one run (report `mac-20261110-211533`).

`selftest --big` skips `mps-check`: its 152064x3584 test matrices pushed the Mac to critical memory pressure before the 32B run started.

## Where the GGUF comes from

`flowllm chat` and the web page accept a `.gguf` path, a GGUF in the Hugging Face cache, or `ollama:NAME:TAG`. Ollama keeps each model as a content-addressed blob whose manifest names it; that blob is a plain GGUF, so flowllm maps it in place and nothing is downloaded or copied. The self-test uses the same order for both llama.cpp rows: `FLOWLLM_LLAMA_GGUF`, then a pulled Ollama model of the right size, then the bartowski single-file download.

## Install

```bash
pip install 'flowllm[llamacpp]'
```

A Mac that should use Metal builds the binding from source:

```bash
CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python
```

There is no Metal wheel in the default `pip install llama-cpp-python` for every macOS version. If the import fails, `flowllm chat --backend llamacpp` stops with that reason, and the selftest row is skipped. The safetensors engine is unchanged.

## Commands

```bash
flowllm chat ollama:qwen2.5:7b
flowllm chat ~/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf --gpu-layers -1 --n-ctx 4096
```

A GGUF runs on llama.cpp automatically; `--backend flowllm` or `--backend llamacpp` forces one. `--backend llamacpp` does not accept a `flowllm prepare` directory. When `llama-cpp-python` imports, `flowllm selftest` adds a `bench 7b-llamacpp` row (`0.5b-llamacpp` with `--quick`) that times the same GGUF as the `llama.cpp` comparison, through this backend, with llama.cpp's own counters. `flowllm selftest --big` runs only the 14B rows: flowllm on llama.cpp, `llama-bench`, and Ollama, all on the one 8.99 GB GGUF. Ollama gets that file through `ollama create` under a temporary tag that is removed after the timing, so nothing is downloaded twice.
