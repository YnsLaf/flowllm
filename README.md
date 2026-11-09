<p align="center">
  <img src="docs/banner.png" alt="flowllm" width="720">
</p>

<p align="center">
  Run a Hugging Face model on the machine you already have.<br>
  Pin every layer that fits in VRAM, then RAM. Stream only the rest,<br>
  and for MoE models fetch only the experts the router actually picked.
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB">
  <img alt="CUDA, MPS, CPU" src="https://img.shields.io/badge/device-CUDA%20%7C%20MPS%20%7C%20CPU-1F6F78">
</p>

FlowLLM is a pip-installable runtime for ordinary hardware: an NVIDIA GPU, an Apple Silicon Mac, or a CPU with no accelerator at all. It prepares a model once into per-layer safetensors, plans what fits in free memory, and lets Hugging Face `transformers` own the forward pass and the KV cache.

It is aimed at the same job as [AirLLM](https://github.com/lyogavin/airllm), and at three things that make AirLLM slow on a machine that has spare RAM:

- AirLLM reads every streamed layer back from disk for every token.
- The layer compute is strictly serial with that read, apart from a one-layer prefetch.
- Free VRAM and RAM are not used as a cache, and MoE experts that the router did not select are still part of the layer read.

FlowLLM keeps a resident set, prefetches the next streamed shard while the current one runs, and stores MoE experts as their own files.

## Installation

> [!NOTE]
> The distribution name and the command are both **`flowllm`**. Python **3.10 or newer**.
> macOS system Python is often 3.9, and the pip that comes with it (21.x) cannot install this package in editable mode.

### macOS and Linux, one command

```bash
curl -fsSL https://raw.githubusercontent.com/YnsLaf/flowllm/main/install.sh | sh
flowllm
```

The script looks for Python 3.10+, creates `~/.local/share/flowllm/venv`, upgrades pip inside that environment, installs FlowLLM, and links `flowllm` into `~/.local/bin`. If that directory is not on `PATH`, it adds it to `~/.zprofile` (macOS) or `~/.bashrc` (Linux).

### From a checkout

Upgrade pip first. pip 21.2 (common on older macOS) errors with `editable mode currently requires a setuptools-based build` if you skip this.

```bash
git clone https://github.com/YnsLaf/flowllm
cd flowllm
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade "pip>=23" "setuptools>=64" wheel
pip install -e .
flowllm
```

`setup.py` is only there so an older pip can fall back to a setuptools install. It refuses to run on Python 3.9 and tells you how to get a newer interpreter (`brew install python`, or the installer from python.org).

On a CPU-only Linux machine, install the CPU wheel of PyTorch first. The default PyPI wheel is large and built for CUDA. Macs should use the default wheel, which includes MPS.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

### With pip, once the package is published

```bash
python3 -m pip install --upgrade "pip>=23"
pip install flowllm
flowllm
```

## First commands

```bash
flowllm info
flowllm prepare Qwen/Qwen2.5-0.5B-Instruct --out models/qwen
flowllm plan models/qwen
flowllm chat models/qwen
```

`prepare` accepts a Hugging Face repo id or a local `save_pretrained` directory. It writes one mmap-friendly safetensors file per layer, and one file per MoE expert. `--quant int8` or `--quant int4` stores each matrix as a symmetric per-row integer plus a scale. On CPU, decode multiplies those packed bytes directly and does not expand the matrix. A prefill longer than 48 tokens dequantizes that call and uses a GEMM. Other devices expand a resident shard once. The embedding and the final norm stay resident even when the budget is tight, because `generate` needs a real parameter to place the input ids.

`chat` understands `/exit`, `/clear`, and `/plan`. Pass `--max-ram 512MB` to force a smaller resident set, `--predictor` after `flowllm predictor`, and `--temperature 0` for greedy decoding.

| Command | What it does |
|---|---|
| `info` | Device, free RAM, free VRAM. |
| `prepare` | Split a checkpoint into layer shards. |
| `plan` | Show which shards will be pinned or streamed. |
| `chat` | Talk to a prepared model. |
| `predictor` | Fit the optional FFN neuron predictor. |
| `bench` | Time FlowLLM against transformers and AirLLM. |

## How it decides what to load

1. **Hardware.** CUDA, then MPS, then CPU. On Apple Silicon the memory is one pool: the planner splits it into an on-device part and a staged part, and the two add up to that pool instead of both claiming it. Compute there defaults to bfloat16 (float32 if the GPU build cannot do bfloat16). float16 on MPS overflows on deeper models and comes back as NaN logits. On CUDA, VRAM and system RAM are separate budgets. If logits are ever non-finite, generation stops with the device and dtype instead of a raw sampling error.
2. **Plan.** Embeddings and the final norm are pinned first. Decoder layers follow, largest first. Experts are last, so when memory runs out the shards we can skip are the ones left on disk. Anything that does not fit is streamed.
3. **Prefetch.** A single background thread loads the next streamed shard while the current layer runs. A second thread does the same for the next routed expert. One slot is enough: a decoder step only needs the next layer.
4. **KV cache.** `transformers` runs `generate`. Tokens already produced are not run through the stack again. A decode step sees a sequence length of 1.
5. **MoE.** Mixtral and Qwen2-MoE keep the stock router. Each expert is wrapped so its weights are read only when that expert has tokens, then dropped if they were not pinned.
6. **Dense FFN, optional.** `flowllm predictor` records which SwiGLU neurons fire together, stores them as contiguous row bundles, and trains a two-layer net to pick a budgeted subset. The reorder is an exact permutation, so a budget of 1.0 matches the dense layer. Lower budgets drop neurons. `--predictor` probes one token and keeps the sparse FFN only when it is faster than the dense one. The runtime can report the cosine between the sparse and dense FFN outputs (`--measure`). This path is off unless you ask for it.

## Benchmark

`Qwen/Qwen2.5-0.5B-Instruct`, greedy, 16 new tokens, prompt *"Explain what a transformer layer does in two short sentences."* Attention is eager. One warmup token, then 3 repeats. The table is the mean; the ± is the sample standard deviation. The page cache was warm.

**Hardware.** Intel Xeon (KVM guest, 4 vCPU, ~2.7 GHz), 15.6 GB RAM, no GPU. Python 3.12.3, torch 2.15.0+cpu, transformers 4.57.6, AirLLM 4.0.0. 9 November 2026.

FlowLLM rows are the packed-GEMV rerun. transformers and AirLLM are the previous 3-repeat on this same machine and the same prompt; those two code paths were not changed.

| Backend | Decode tok/s | Time to first token | Peak RSS | What it kept |
|---|---:|---:|---:|---|
| transformers | 14.15 ± 0.48 | 0.087 ± 0.007 s | 2.24 GB | float16, full load |
| flowllm-fp16 | 14.11 ± 0.20 | 0.079 ± 0.005 s | 1.38 GB | float16, 26 shards pinned |
| flowllm-int4 | 26.03 ± 0.89 | 0.092 ± 0.002 s | 0.69 GB | int4 packed, all resident, KV float16 |
| flowllm-int4-low | 15.46 ± 0.32 | 0.125 ± 0.008 s | 0.53 GB | int4 packed, 24 layers streamed, KV int8 |
| flowllm-int8-low | 13.43 ± 0.14 | 0.198 ± 0.003 s | 0.61 GB | int8 packed, 24 layers streamed, KV int8 |
| flowllm-int4-predict | 14.67 ± 0.39 | 0.120 ± 0.003 s | 0.56 GB | predictor probed, then turned off |
| AirLLM 4.0.0 | 0.46 ± 0.03 | 2.38 ± 0.59 s | 0.72 GB | checkpoint default (bfloat16) |

<p align="center">
  <img src="assets/benchmark_qwen25_0.5b.png" alt="Decode speed, time to first token, and peak RSS" width="920">
</p>

Pinned int4 is faster than float16 here because the embedding GEMV reads a quarter of the bytes and never writes the unpacked matrix. Streaming int4 reloads each of the 24 decoder layers on every token (384 loads) and is still faster than float16, at about 0.53 GB. That is under AirLLM's 0.72 GB, and about 34× the decode rate. int8 streaming is the one that keeps the text: 14 of these 16 greedy tokens match float16 (agreement 0.875, last-token logit cosine 0.990). int4 does not. Agreement with float16 on this prompt is 0.125, cosine 0.767, and the completion talks about an electrical transformer.

`--predictor` is not a win on this CPU. The probe was slower than the dense FFN, so the runtime disabled it and the measured tokens match int4-low. Forcing the sparse path earlier, on the dequantizing loader, produced 1.49 tok/s and agreement 0.

Keeping more int4 layers resident raises decode rate and barely moves RSS, because a resident layer stays packed:

<p align="center">
  <img src="assets/benchmark_qwen25_0.5b_sweep.png" alt="int4 decode speed against peak RSS" width="720">
</p>

A long prompt (the builder was asked for 256 tokens and produced 346) with one new token, so TTFT is the prefill. Prefill dequantizes, which is why int4-low's first token is slower than its decode:

| Backend | TTFT | Peak RSS |
|---|---:|---:|
| transformers | 0.426 ± 0.009 s | 2.24 GB |
| flowllm-int4-low | 0.614 ± 0.008 s | 0.55 GB |
| AirLLM 4.0.0 | 2.90 ± 0.41 s | 0.73 GB |

<p align="center">
  <img src="assets/benchmark_qwen25_0.5b_long.png" alt="Long-prompt time to first token" width="920">
</p>

Float16 completions from transformers and flowllm-fp16 matched. AirLLM's did not ("…an intermediate layer between the input and output layers…"). `AutoModel.from_pretrained` in 4.0.0 accepted `device` and `prefetching` and did not accept `dtype`, so it kept the checkpoint default. `config.json` says `bfloat16`. Prefetching was on. Raw JSON is in [`assets/benchmark_qwen25_0.5b.json`](assets/benchmark_qwen25_0.5b.json). What each idea did, including the ones that lost, is in [`docs/techniques.md`](docs/techniques.md).

```bash
flowllm bench --model Qwen/Qwen2.5-0.5B-Instruct --tokens 16 --dtype float16 --out assets
```

## Development

```bash
git clone https://github.com/YnsLaf/flowllm
cd flowllm
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -m "not integration"
```

`pytest -m integration` downloads `Qwen/Qwen2.5-0.5B-Instruct` and checks that a short greedy generation matches transformers. The unit tests build tiny Qwen2, Mixtral, and Qwen2-MoE models locally and do not need a network.

## Limitations

- The numbers above are one CPU VM and one 0.5B model, three repeats. They are not a 7B or a GPU result. CUDA and MPS are implemented. MPS compute defaults to bfloat16, and a unified-memory machine splits one pool between the device and a staged copy. Neither was measured here: this machine has no GPU. The packed GEMV is AVX2 on CPU. Other devices dequantize a resident shard once, and a streamed shard on the way into the matmul.
- int4 per-row scales are fast and small, and they change the greedy text. int8 on this prompt kept 14 of 16 tokens. Use int8 when the words matter.
- `--predictor` turns itself off when a one-token probe is not faster than the dense FFN. A budget below 1.0 drops neurons. `--measure` reports the cosine against the dense FFN.
- Architectures are the ones whose weights live under `model.layers` and whose MoE block has `.gate` and `.experts` (tested: Qwen2, Mixtral, Qwen2-MoE). Anything else fails loudly instead of silently loading the wrong tensor.
- AirLLM still uses less memory than pinned float16. int4 streaming is the configuration that is both smaller and faster than AirLLM on this model. The int4 text is not the float16 text.

## About

FlowLLM is made by [YnsLaf](https://github.com/YnsLaf). Bugs and ideas: [open an issue](https://github.com/YnsLaf/flowllm/issues).
