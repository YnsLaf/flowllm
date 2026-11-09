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
> The distribution name and the command are both **`flowllm`**. Python 3.10 or newer.

### From a checkout

```bash
git clone https://github.com/YnsLaf/flowllm
cd flowllm
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
flowllm
```

On a CPU-only machine, install the CPU wheel of PyTorch first. The default PyPI wheel is large and built for CUDA:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

### macOS and Linux, one command

```bash
curl -fsSL https://raw.githubusercontent.com/YnsLaf/flowllm/main/install.sh | sh
flowllm
```

The installer checks Python, installs [pipx](https://pipx.pypa.io) if it is missing, and installs FlowLLM from this repository.

### With pip, once the package is published

```bash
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

`prepare` accepts a Hugging Face repo id or a local `save_pretrained` directory. It writes one mmap-friendly safetensors file per layer, and one file per MoE expert. `--quant int8` or `--quant int4` stores each matrix as a symmetric per-row integer plus a scale, which the loader dequantizes on the way in. The embedding and the final norm stay resident even when the budget is tight, because `generate` needs a real parameter to place the input ids.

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

1. **Hardware.** CUDA, then MPS, then CPU. On a Mac, GPU and CPU share one pool, so the planner spends that pool once. On CUDA, VRAM and system RAM are separate budgets.
2. **Plan.** Embeddings and the final norm are pinned first. Decoder layers follow, largest first. Experts are last, so when memory runs out the shards we can skip are the ones left on disk. Anything that does not fit is streamed.
3. **Prefetch.** A single background thread loads the next streamed shard while the current layer runs. A second thread does the same for the next routed expert. One slot is enough: a decoder step only needs the next layer.
4. **KV cache.** `transformers` runs `generate`. Tokens already produced are not run through the stack again. A decode step sees a sequence length of 1.
5. **MoE.** Mixtral and Qwen2-MoE keep the stock router. Each expert is wrapped so its weights are read only when that expert has tokens, then dropped if they were not pinned.
6. **Dense FFN, optional.** `flowllm predictor` records which SwiGLU neurons fire together, stores them as contiguous row bundles, and trains a two-layer net to pick a budgeted subset. The reorder is an exact permutation, so a budget of 1.0 matches the dense layer. Lower budgets drop neurons. The runtime can report the cosine between the sparse and dense FFN outputs (`--measure`). This path is off unless you ask for it.

## Benchmark

Measured on this VM, one run per backend, after a one-token warmup in the same process. The model is `Qwen/Qwen2.5-0.5B-Instruct`, greedy decoding, 24 new tokens, prompt *"Explain what a transformer layer does in two short sentences."* Attention is eager. The OS page cache was warm, so the gap is the reload strategy, not a cold disk.

**Hardware.** Intel Xeon (KVM guest, 4 vCPU), 15.6 GB RAM, no GPU. Python 3.12.3, torch 2.15.0+cpu, transformers 4.57.6, AirLLM 4.0.0. 9 November 2026.

| Backend | Decode tok/s | Time to first token | Peak RSS | Weights |
|---|---:|---:|---:|---|
| transformers | 13.07 | 0.094 s | 2.24 GB | float16, full load |
| **flowllm** | **14.75** | **0.076 s** | 1.38 GB | float16, all 26 shards pinned |
| flowllm-stream | 10.33 | 0.102 s | 901 MB | float16, 7 pinned / 19 streamed (424 MB cap) |
| AirLLM 4.0.0 | 0.43 | 2.538 s | 731 MB | checkpoint default (bfloat16) |

<p align="center">
  <img src="assets/benchmark_qwen25_0.5b.png" alt="Decode speed, time to first token, and peak RSS" width="920">
</p>

On this run FlowLLM's pinned plan was a little faster than a normal `from_pretrained` and used less RSS. The streaming plan, which was not allowed to hold the whole model, was still about 24× the decode rate of AirLLM (10.33 vs 0.43 tok/s) and about 25× faster to the first token (0.102 s vs 2.538 s), at 901 MB peak versus AirLLM's 731 MB. The pinned plan did **zero** shard reloads during the 24 tokens. The streaming plan reloaded each of its 19 disk shards on every step (456 loads). That is the cost AirLLM pays for every layer, on every token.

The greedy completion from transformers, pinned FlowLLM, and streaming FlowLLM was the same:

> A transformer layer is an advanced neural network architecture that combines multiple layers of convolutional and pooling operations to perform complex image processing

AirLLM's completion was different ("…an intermediate layer between the input and output layers…"). `AutoModel.from_pretrained` in 4.0.0 accepted `device` and `prefetching` and did not accept `dtype`, so it kept the checkpoint default. `config.json` says `bfloat16`. Prefetching was on. Numbers and the raw JSON are in [`assets/benchmark_qwen25_0.5b.json`](assets/benchmark_qwen25_0.5b.json). Reproduce with:

```bash
flowllm bench --model Qwen/Qwen2.5-0.5B-Instruct --tokens 24 --dtype float16 --out assets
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

- The numbers above are one run on one CPU VM and one 0.5B model. They are not a 70B or a GPU result. CUDA and MPS are implemented (separate budgets, staging through RAM on CUDA) and were not measured here: this machine has no GPU.
- The predictor and the int4/int8 storage are off in the benchmark, so the speed comparison is about residency and prefetch, not about a smaller matmul.
- A budget below 1.0 on the predictor drops FFN neurons. That is approximate. `--measure` reports the cosine against the dense FFN; it does not claim the text is unchanged.
- Architectures are the ones whose weights live under `model.layers` and whose MoE block has `.gate` and `.experts` (tested: Qwen2, Mixtral, Qwen2-MoE). Anything else fails loudly instead of silently loading the wrong tensor.
- AirLLM used less memory than the pinned plan. That is what "do not keep a cache" buys. FlowLLM spends free RAM on purpose.

## About

FlowLLM is made by [YnsLaf](https://github.com/YnsLaf). Bugs and ideas: [open an issue](https://github.com/YnsLaf/flowllm/issues).
