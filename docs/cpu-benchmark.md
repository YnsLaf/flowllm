# CPU benchmark against transformers and AirLLM

Moved here from the README unchanged. These runs are from a CPU-only cloud VM, before the Mac work.


`Qwen/Qwen2.5-0.5B-Instruct`, greedy, 16 new tokens, prompt *"Explain what a transformer layer does in two short sentences."* Attention is eager. One warmup token, then 3 repeats. The ± is the sample standard deviation. The page cache was warm.

**Hardware.** Intel Xeon (KVM guest, 4 vCPU, ~2.7 GHz), 15.6 GB RAM, no GPU. Python 3.12.3, torch 2.15.0+cpu, transformers 4.57.6, AirLLM 4.0.0. 9 November 2026.

FlowLLM rows are this round's group-wise int4 and packed int8. transformers and AirLLM are the previous 3-repeat on this same machine and prompt. Those two code paths were not changed.

| Backend | Decode tok/s | Time to first token | Peak RSS | Weights |
|---|---:|---:|---:|---|
| transformers | 14.15 ± 0.48 | 0.087 ± 0.007 s | 2.24 GB | float16, full load |
| flowllm-fp16 | 14.29 ± 0.34 | 0.078 ± 0.008 s | 1.38 GB | float16, pinned |
| flowllm-int8 | 21.44 ± 0.04 | 0.146 ± 0.003 s | 0.93 GB | int8 packed, pinned, KV float16 |
| flowllm-int4 | 22.78 ± 0.86 | 0.194 ± 0.033 s | 0.79 GB | MLP group-int4, attention and embedding int8 |
| flowllm-int4-low | 14.38 ± 0.12 | 0.200 ± 0.002 s | 0.60 GB | same weights, 24 layers streamed, KV int8 |
| AirLLM 4.0.0 | 0.46 ± 0.03 | 2.38 ± 0.59 s | 0.72 GB | checkpoint default (bfloat16) |

<p align="center">
  <img src="../assets/benchmark_qwen25_0.5b.png" alt="Decode speed, time to first token, and peak RSS" width="920">
</p>

Pinned int8 matches the float16 greedy text on both prompts tried (agreement 1.0, last-token cosine 0.999 and 0.999). Pinned int4 does not. On the benchmark prompt agreement is 0.56 and cosine is 0.959. On "Write a two sentence biography of Ada Lovelace." agreement is 0.81 and cosine is 0.972. The int4 completion still starts as a neural-network sentence. It is not the electrical-transformer failure of per-row int4.

Perplexity on the first 1024 tokens of WikiText-2 raw test, one forward at a time, no quantized KV:

| Weights | NLL | Perplexity |
|---|---:|---:|
| float16 | 3.136 | 23.01 |
| int8 | 3.136 | 23.01 |
| int4 (MLP GPTQ, rest int8) | 3.403 | 30.06 |

Streaming int4 reloads every decoder layer and stays under AirLLM's RSS, at about the same decode rate as pinned float16. int8 is the setting to use when the sentence has to stay.

`Qwen/Qwen2.5-1.5B-Instruct` does not fit a one-layer budget. int8 low-memory, SDPA, 8 new tokens, 2 repeats, against one AirLLM run:

| Backend | Decode tok/s | TTFT | Peak RSS | Text |
|---|---:|---:|---:|---|
| flowllm-int8-low | 5.60 ± 0.12 | 0.566 ± 0.011 s | 0.72 GB | "A transformer layer is used to process input" |
| AirLLM 4.0.0 | 0.40 | 2.74 s | 0.96 GB | "A transformer layer is a type of neural" |

<p align="center">
  <img src="../assets/benchmark_qwen25_1.5b.png" alt="1.5B streaming int8 against AirLLM" width="920">
</p>

A 0.5B draft in front of that streaming 1.5B target (k=4) ran at 4.14 tok/s against 5.83 for plain streaming, and only 4 of 8 tokens matched the target's greedy output. It is not enabled. llama-cpp-python has no prebuilt wheel for this platform. A source build was not finished. Details and the Mac commands are in [`docs/techniques.md`](techniques.md).

