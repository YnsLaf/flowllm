# What was measured

## Apple M5, 16 GB, the run before this fix

`flowllm selftest` on macOS 27.0.1, Python 3.12.16, torch 2.15.0, MPS, NEON kernel. Swap stayed under 2 MB, so the machine was not under memory pressure.

Qwen2.5-0.5B fit entirely on device (26 shards in vram). int8 greedy agreement with float16 was 1.0 and the last-token cosine was 0.999. int4 agreement was 0.31 and cosine 0.959, the same quality band as on the Xeon. A fully resident int4 or int8 model dequantizes once and uses the ordinary MPS matmul, and that path was fine. Decode was about 71 tok/s for all three, once the kernels were warm. The earlier quick run's float16 spread (±21 tok/s) was that first-process compile, which is why the benchmark now warms up with a short generate and synchronizes MPS before it reads the clock.

![Apple M5, 0.5B, fully resident](../assets/mac_m5_0.5b.png)

Qwen2.5-7B int8 was split 10 on device, 10 staged, 11 on disk, and the text was garbage (`坳 tô_琛 [ Erectile [ G`) at 0.32 tok/s. int4 on the same placement raised 152064 NaN logits. Streamed quantized layers were going through a Metal GEMV. Two bugs were in that shader: Apple's plain `char` is unsigned, so negative int8 codes became large positive ones, and the launch grid followed the first buffer. That buffer was the activation, length K, so an output taller than K kept uninitialized rows. Those rows are NaNs. A resident model never entered the shader, which is why 0.5B looked healthy.

A later run on the same Mac, after that dequant fix, produced sensible 7B text (int4 vs int8 cosine 0.959, agreement 0.25) but was unusably slow: int8 0.167 tok/s with 13 layers on disk, int4 0.082 tok/s with 11 layers on disk. Swap stayed under 1 MB. The files are 7.1 GB (int8) and 4.6 GB (int4), and about 7.8 GB was free, so int4 should have been fully resident. The planner was pricing the expanded bf16 matrix, about twice the int8 file and four times the int4 file, and it was also reserving a quarter of free memory. Each streamed layer was then dequantized to bf16 on every token.

![7B streamed, before packed-on-device](../assets/mac_m5_7b_streamed.png)

The pin budget on unified memory is now free memory minus 2 GB, and a quantized shard costs its file size. Packed weights stay packed on MPS and decode uses the Metal GEMV (signed int8, one thread per output row). A streamed layer is read, copied onto the device once, and multiplied. The self-test records read, copy, dequant, and matmul seconds per token. This VM cannot time the 7B after the change. The next Mac run is the measurement.

Ollama and llama.cpp are timed automatically when `ollama` or `llama-cli` is on PATH. A missing `qwen2.5:7b` is pulled, and a Q4_K_M GGUF is downloaded unless `FLOWLLM_LLAMA_GGUF` is set. `--no-compare` skips both. `--quick` compares the 0.5B tags instead, about 0.4 GB rather than 4.7 GB.

`flowllm tune` still tries a few switches and keeps the fastest one that matches the reference tokens. It has not been run on this Mac. The MLX module only reports whether `mlx` imports. Generation does not dispatch to it.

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

The Metal shader is `flowllm/mps_gemv.py`. `flowllm mps-check` compiles it on MPS and compares a random matmul to the CPU reference. This VM cannot do that. The commands for a MacBook Air (M-series, 16 GB, macOS, Python 3.12) are in the README.

The CUDA kernel is `flowllm/csrc/packed_gemv.cu`. It is not built unless `FLOWLLM_CUDA_GEMV=1` and `nvcc` exists. This machine has neither a GPU nor nvcc, so CUDA keeps the dequantize-and-GEMM path, which does run wherever PyTorch has CUDA.

## I/O

Warm safetensors reads of the 24 int4 decoder layers took 6.5 ms total, about 0.27 ms each. A layer's matmuls cost more than that. A native async loader would not have moved the decode rate, so it was not added. `posix_fadvise` sequential is still used when the OS has it.

## 1.5B, streaming

int8, no decoder layer resident, SDPA, 8 new tokens, 2 repeats: 5.60 ± 0.12 tok/s, TTFT 0.566 ± 0.011 s, peak RSS 739 MB. AirLLM, one run: 0.40 tok/s, TTFT 2.74 s, peak RSS 980 MB. The texts differ. Qwen2.5-7B was not prepared. `prepare` loads the float16 model first, and 7B float16 does not fit this guest.

## What did not win

Speculative decoding with a resident 0.5B draft and a streaming 1.5B int8 target, k=4, produced 4.14 tok/s against 5.83 for the plain stream, and 4 of 8 tokens matched the target's greedy ids. It stays out of the default path.

The predictor still turns itself off when a one-token probe is slower than the dense MLP. CATS at keep 0.5 was slower and disagreed. Neither is on by default.

llama-cpp-python has no prebuilt wheel for this platform (`pip install --only-binary=:all:` found nothing). A source build was not run.

`assets/benchmark_qwen25_0.5b_sweep.png` and `assets/benchmark_qwen25_0.5b_long.png` are the previous per-row int4 quantizer. They were not regenerated for the group-wise weights.
