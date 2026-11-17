# What was measured

## Apple M5, 16 GB, the run before this fix

`flowllm selftest` on macOS 27.0.1, Python 3.12.16, torch 2.15.0, MPS, NEON kernel. Swap stayed under 2 MB, so the machine was not under memory pressure.

Qwen2.5-0.5B fit entirely on device (26 shards in vram). int8 greedy agreement with float16 was 1.0 and the last-token cosine was 0.999. int4 agreement was 0.31 and cosine 0.959, the same quality band as on the Xeon. A fully resident int4 or int8 model dequantizes once and uses the ordinary MPS matmul, and that path was fine. Decode was about 71 tok/s for all three, once the kernels were warm. The earlier quick run's float16 spread (±21 tok/s) was that first-process compile, which is why the benchmark now warms up with a short generate and synchronizes MPS before it reads the clock.

![Apple M5, 0.5B, fully resident](../assets/mac_m5_0.5b.png)

Qwen2.5-7B int8 was split 10 on device, 10 staged, 11 on disk, and the text was garbage (`坳 tô_琛 [ Erectile [ G`) at 0.32 tok/s. int4 on the same placement raised 152064 NaN logits. Streamed quantized layers were going through a Metal GEMV. Two bugs were in that shader: Apple's plain `char` is unsigned, so negative int8 codes became large positive ones, and the launch grid followed the first buffer. That buffer was the activation, length K, so an output taller than K kept uninitialized rows. Those rows are NaNs. A resident model never entered the shader, which is why 0.5B looked healthy.

A later run on the same Mac, after that dequant fix, produced sensible 7B text (int4 vs int8 cosine 0.959, agreement 0.25) but was unusably slow: int8 0.167 tok/s with 13 layers on disk, int4 0.082 tok/s with 11 layers on disk. Swap stayed under 1 MB. The files are 7.1 GB (int8) and 4.6 GB (int4), and about 7.8 GB was free, so int4 should have been fully resident. The planner was pricing the expanded bf16 matrix, about twice the int8 file and four times the int4 file, and it was also reserving a quarter of free memory. Each streamed layer was then dequantized to bf16 on every token.

![7B streamed, before packed-on-device](../assets/mac_m5_7b_streamed.png)

A later Mac run put the shader back on every quantized decode. `mps-check` only compared a 64×128 int4 matrix and passed, while 7B int8 generation was `!!!!!!!!` and 7B int4 produced NaN logits. The check now runs the same `gemv` entry generation uses: signed int8, grouped int4, rows taller than K, and the Qwen2.5-7B shapes `3584×3584`, `18944×3584`, `3584×18944`, and `152064×3584`, with bfloat16 activations around magnitude 1. The reference is dequantize + matmul on MPS. Each shape is checked once at load. A failure stays on dequantize + matmul for that shape. A pass is timed against matmul, and the faster one is kept. Small resident matrices (the 0.5B linears and its tied head) may be expanded once, which is the path that was quicker than the shader. A 7B MLP is not expanded. The shader launches in tiles of 4096 rows so a tall matrix is not one grid.

The unified pin budget is the larger of psutil's available memory and `vm_stat` free + inactive pages, capped by total RAM minus 2.5 GB, then minus 1 GB for the KV cache and activations. A quantized shard still costs its file size. With about 7 GB free that budget covers the 4.6 GB int4 file. With about 8.9 GB free it also covers the 7.1 GB int8 file. The bench records the budget, the weight bytes, free memory at plan time, and `torch.mps` allocated bytes. Peak RSS on macOS does not include every Metal buffer, so a small RSS next to a full pin is not by itself a failed pin.

Streamed layers are still read from the safetensors mmap. The device copy goes into a buffer that is reused on the next token, with one non-blocking copy, and the timer waits for that copy before it stops. Read of the next layer still overlaps the current layer. The profile synchronizes around matmul as well, so a GPU kernel is not charged to the following copy.

Ollama is timed with `POST /api/generate` and `stream: false`. tok/s is `eval_count / eval_duration` and TTFT is `prompt_eval_duration` (both durations are nanoseconds). The CLI transcript is not parsed. llama.cpp uses the single-file `bartowski/Qwen2.5-7B-Instruct-GGUF` `Qwen2.5-7B-Instruct-Q4_K_M.gguf`. The official Qwen repo splits that quant into `-00001-of-00002` and a second shard, and the unsuffixed name 404s. tok/s is parsed from the `eval time` line and TTFT from `prompt eval time`. `--no-compare` skips both. `--quick` uses the 0.5B tags. This VM has no MPS device, so none of those speeds are claimed here.

`flowllm tune` on a prepared model still tries a few switches of the PyTorch engine and keeps the fastest one that matches the reference tokens; that path has not been run on this Mac. On an MLX model it measures the MLX engine's switches instead, see [tune.md](tune.md).

## Xeon measurements from earlier rounds


Hardware for every number below, unless a command is explicitly for a Mac: Intel Xeon, 4 vCPU, 15.6 GB RAM, no GPU. Qwen2.5-0.5B-Instruct unless named otherwise. Greedy. Warm page cache. 9 November 2026.

## Group-wise int4

Per-row symmetric int4 used one scale for an entire row. Greedy agreement with float16 on the benchmark prompt was 0.125 and the last-token cosine was 0.767. The completion talked about an electrical transformer.

The format now is groups of 128 along the input dimension. A code in `0..15` restores as `code * scale + minimum`. Attention projections, the embedding, and `lm_head` stay int8. The MLP (gate, up, down) is GPTQ'd from one calibration forward of a few hundred tokens. Rounding the groups with no Hessian was worse (agreement about 0.4). Activation-ordered GPTQ, and GPTQ on the attention weights, were worse than leaving attention in int8.

Pinned, KV in float16:

| | Cosine | Greedy agreement | WikiText-2 nll | Perplexity |
|---|---:|---:|---:|---:|
| int8 | 0.999 / 0.999 | 1.00 / 1.00 | 3.136 | 23.01 |
| int4 | 0.959 / 0.972 | 0.56 / 0.81 | 3.403 | 30.06 |

The two prompts are the benchmark sentence and "Write a two sentence biography of Ada Lovelace." Float16 perplexity on the same 1024 WikiText-2 raw test tokens is 23.01. int8 matches it. int4 does not.

Decode on this CPU, 16 tokens, 3 repeats:

| | tok/s | TTFT | Peak RSS |
|---|---:|---:|---:|
| float16 FlowLLM | 14.29 ± 0.34 | 0.078 s | 1.38 GB |
| int8 pinned | 21.44 ± 0.04 | 0.146 s | 0.93 GB |
| int4 pinned | 22.78 ± 0.86 | 0.194 s | 0.79 GB |
| int4, no decoder layer resident | 14.38 ± 0.12 | 0.200 s | 0.60 GB |

The packed GEMV is why int8 and int4 beat float16 here. An output projection of shape `[4864, 896]` was 0.16 ms in float16 and 0.20 ms in grouped int4. The int8 embedding GEMV was 6.4 ms against 13.4 ms for the float16 table.

## Native kernels

`flowllm/csrc/packed_gemv.cpp` is the CPU GEMV. It dispatches to AVX2, AVX-512, or NEON, and there is a scalar loop. The first call builds it with `torch.utils.cpp_extension` when ninja and a C++20 compiler are present. If that fails, the same file is compiled with `g++` or `clang++` into a shared library. If there is no compiler, PyTorch dequantizes and multiplies. `FLOWLLM_NO_NATIVE=1` forces that path. `pip install` does not require a compiler.

AVX-512 on this Xeon was slower: 0.81 ms against 0.20 ms for the same projection. The default is AVX2. `FLOWLLM_ISA=avx512` forces the wider kernel.

NEON, including a 4-wide loop, is compiled only on ARM. It was not run here. The arithmetic is the scalar one, which the unit tests check against dequantization.

The Metal shader is `flowllm/mps_gemv.py`. `flowllm mps-check` compiles it on MPS and compares it with dequantize + matmul for the shapes above. This VM cannot do that. The commands for a MacBook Air (M-series, 16 GB, macOS, Python 3.12) are in the README.

The CUDA kernel is `flowllm/csrc/packed_gemv.cu`. It is not built unless `FLOWLLM_CUDA_GEMV=1` and `nvcc` exists. This machine has neither a GPU nor nvcc, so CUDA keeps the dequantize-and-GEMM path, which does run wherever PyTorch has CUDA.

## I/O

Warm safetensors reads of the 24 int4 decoder layers took 6.5 ms total, about 0.27 ms each. A layer's matmuls cost more than that. A native async loader would not have moved the decode rate, so it was not added. `posix_fadvise` sequential is still used when the OS has it.

## 1.5B, streaming

int8, no decoder layer resident, SDPA, 8 new tokens, 2 repeats: 5.60 ± 0.12 tok/s, TTFT 0.566 ± 0.011 s, peak RSS 739 MB. AirLLM, one run: 0.40 tok/s, TTFT 2.74 s, peak RSS 980 MB. The texts differ. Qwen2.5-7B was not prepared. `prepare` loads the float16 model first, and 7B float16 does not fit this guest.

## What did not win

Speculative decoding with a resident 0.5B draft and a streaming 1.5B int8 target, k=4, produced 4.14 tok/s against 5.83 for the plain stream, and 4 of 8 tokens matched the target's greedy ids. It stays out of the default path.

The predictor still turns itself off when a one-token probe is slower than the dense MLP. CATS at keep 0.5 was slower and disagreed. Neither is on by default.

llama-cpp-python has no prebuilt wheel for this platform (`pip install --only-binary=:all:` found nothing). A source build was not run.

The per-row int4 charts, `benchmark_qwen25_0.5b_sweep.png` and `benchmark_qwen25_0.5b_long.png`, were removed. Those runs were not repeated for the group-wise weights, so the files were not redrawn. The Mac charts are in [benchmarks.md](benchmarks.md).
