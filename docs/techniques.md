# What was tried

Measurements are `Qwen/Qwen2.5-0.5B-Instruct` on the Xeon CPU VM in the [benchmark](../README.md#benchmark) (greedy, eager attention, warm page cache, 3 repeats unless noted). A technique stays in the default path only when it was faster and did not wreck the text. The rest are still callable, and this page says so.

## Packed int4 / int8 GEMV

Each row is a scale plus nibbles (int4) or int8 values. Decode walks those bytes and writes only the activation. It does not materialize the weight. On CPU the kernel is AVX2 and OpenMP. A prefill longer than 48 tokens dequantizes that call and uses a GEMM, because the fat matmul wins. Resident layers stay packed too. Other devices have no packed kernel: a resident shard is expanded once, and a streamed shard is expanded for that call.

On this VM, pinned int4 decode was 26.03 ± 0.89 tok/s at 0.69 GB, against float16 FlowLLM at 14.11 ± 0.20 tok/s and 1.38 GB. Streaming int4 (no decoder layer resident) was 15.46 ± 0.32 tok/s at 0.53 GB. The previous loader, which dequantized the whole matrix per token, was 2.39 tok/s streaming and 7.38 tok/s with everything pinned.

The speed is real. The int4 text is not. Greedy agreement with float16 on the benchmark prompt is 0.125, and the last-token logit cosine is 0.767. int8 streaming was 13.43 ± 0.14 tok/s at 0.61 GB, cosine 0.990, and 14 of the 16 greedy tokens matched. Use int8 when the sentence has to stay.

## Predictor

The neuron predictor reorders co-activated SwiGLU rows into bundles and runs a small net to pick a fraction of them. `--predictor` times one sparse token against the dense FFN and keeps the sparse path only when it is at least a little faster. On this CPU the probe lost, `predictor_disabled` is true, and the measured run matches streaming int4 (14.67 tok/s). Forcing the sparse path on the old dequantizing loader was 1.49 tok/s with token agreement 0. The reorder itself is exact at budget 1.0; that is a unit test, not a speed claim.

## CATS-style magnitude sparsity

`sparse="cats"` keeps the largest gate activations and gathers the matching up/down rows. No calibration. On pinned float16 at keep 0.5 it was slower (5.19 tok/s against 15.51) and agreement was 0.19. It is not on by default.

## Speculative decoding

`flowllm/speculative.py` drafts tokens and checks them on the target, cropping the cache on a reject so the output stays the target's greedy tokens. An earlier k=4 run against an int8 target agreed on only a quarter of the tokens, which was a reject bug. The reject path was rewritten and the identical-draft unit test passes. It was not faster in a clean rerun, so it is not in the benchmark table.

## KV cache

Low-memory runs store the cache as int8 (int4 exists in the same helper). Cropping slices the scales with the keys. int8 KV is part of the streaming numbers above. It is not what makes int4 disagree with float16: pinned int4 with a float16 cache disagrees the same way.

## I/O, hot weights, MLX

Streamed reads call `posix_fadvise` sequential when the OS has it. There is no O_DIRECT path. No separate I/O configuration beat the packed GEMV, so nothing else is advertised.

An optional MLX module reports whether `mlx` imports. This VM is Linux, and generation does not dispatch to MLX.

## Not measured here

Unified-memory planning (one pool, split between the device and a staged copy) and the MPS bfloat16 default are unit-tested with a fake device. Qwen2.5-7B was not run. llama.cpp and Ollama were not installed. A 1.5B eager float16 forward produces NaN logits in stock transformers as well; FlowLLM defaults to SDPA for that reason. The 0.5B table is eager, matching the earlier runs.
