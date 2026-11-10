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
