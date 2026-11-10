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
  <a href="docs/progress.md"><img alt="Progress: every measured run" src="https://img.shields.io/badge/progress-every%20measured%20run-2A78D6"></a>
</p>

<p align="center">
  <a href="docs/progress.md">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/progress/progress_7b_dark.png">
      <img src="assets/progress/progress_7b_light.png" alt="Qwen2.5-7B tokens per second for each flowllm version on a 16 GB MacBook Air. Click for the full history and the comparison with Ollama, llama.cpp, and AirLLM." width="760">
    </picture>
  </a>
  <br>
  <sub><a href="docs/progress.md">Click the chart for the full history and the comparison with Ollama, llama.cpp, and AirLLM.</a></sub>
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

`prepare` accepts a Hugging Face repo id or a local `save_pretrained` directory. It writes one mmap-friendly safetensors file per layer, and one file per MoE expert. `--quant int8` stores each matrix with one symmetric scale per row. `--quant int4` keeps attention, the embedding, and `lm_head` in int8, and stores each MLP matrix as groups of 128 with a scale and a minimum. A short calibration forward runs GPTQ on those MLP weights. On CPU, decode multiplies the packed bytes in a native GEMV and does not expand the matrix. A prefill longer than 48 tokens dequantizes that call and uses a GEMM. MPS uses a Metal shader for the same arithmetic when it compiles. The embedding and the final norm stay resident even when the budget is tight, because `generate` needs a real parameter to place the input ids.

`chat` understands `/exit`, `/clear`, and `/plan`. Pass `--max-ram 512MB` to force a smaller resident set, `--predictor` after `flowllm predictor`, and `--temperature 0` for greedy decoding.

| Command | What it does |
|---|---|
| `info` | Device, free RAM, free VRAM. |
| `prepare` | Split a checkpoint into layer shards. |
| `plan` | Show which shards will be pinned or streamed. |
| `chat` | Talk to a prepared model. |
| `predictor` | Fit the optional FFN neuron predictor. |
| `bench` | Time FlowLLM against transformers and AirLLM. |
| `ui` | Open a local web page for chat, models, benchmarks, and settings. |

### Web page

```bash
flowllm ui
```

This opens `http://127.0.0.1:8642` in the browser. It lists the prepared models and the raw Hugging Face downloads, downloads and prepares new ones, chats with a loaded model, runs `mps-check` and `selftest` and shows their reports, and edits every engine, generation, and benchmark setting. Settings are stored in `~/.cache/flowllm/ui-settings.json`.

It uses only the standard library and listens on 127.0.0.1. One job runs at a time, as its own `flowllm` process, and the chat model is unloaded before a job starts, so the page does not take memory a benchmark or a prepare needs. The tok/s shown under a chat answer re-tokenizes the streamed text and is approximate; the benchmark tab has the measured numbers.

### GGUF files on llama.cpp

```bash
CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python
flowllm chat ollama:qwen2.5:7b
```

A GGUF file runs on llama.cpp's kernels (Metal on a Mac) instead of the flowllm engine. It can be a `.gguf` path, a GGUF in the Hugging Face cache, or a model you already pulled with Ollama (`ollama:NAME:TAG`), which is used in place without a copy. flowllm chooses mmap, mlock, and how many blocks go on the GPU from the same memory budget as its own planner. The web page lists these files next to the prepared models. The plan and what was measured are in [`docs/llamacpp-backend.md`](docs/llamacpp-backend.md).

A GGUF larger than about three quarters of RAM is streamed: the blocks run on the CPU from the mapped file, and flowllm reads the file ahead of the compute in large requests. On a 16 GB MacBook Air M5, Qwen2.5-32B Q4_K_M (19.85 GB) ran at 0.181 ± 0.025 tok/s this way, against 0.040 for `llama-bench` and 0.047 for Ollama on the same file. Details and the runs that did not work are in the same document, and the charts are on the [progress page](docs/progress.md).

## How it decides what to load

1. **Hardware.** CUDA, then MPS, then CPU. On Apple Silicon the memory is one pool, and the pin budget stays on the device. A second CPU copy of the same bytes is not staged. Compute there defaults to bfloat16 (float32 if the GPU build cannot do bfloat16). float16 on MPS overflows on deeper models and comes back as NaN logits. On CUDA, VRAM and system RAM are separate budgets. If logits are ever non-finite, generation stops with the device and dtype instead of a raw sampling error.
2. **Plan.** Embeddings and the final norm are pinned first. Decoder layers follow, largest first. Experts are last, so when memory runs out the shards we can skip are the ones left on disk. Anything that does not fit is streamed.
3. **Prefetch.** A single background thread loads the next streamed shard while the current layer runs. A second thread does the same for the next routed expert. One slot is enough: a decoder step only needs the next layer.
4. **KV cache.** `transformers` runs `generate`. Tokens already produced are not run through the stack again. A decode step sees a sequence length of 1.
5. **MoE.** Mixtral and Qwen2-MoE keep the stock router. Each expert is wrapped so its weights are read only when that expert has tokens, then dropped if they were not pinned.
6. **Dense FFN, optional.** `flowllm predictor` records which SwiGLU neurons fire together, stores them as contiguous row bundles, and trains a two-layer net to pick a budgeted subset. The reorder is an exact permutation, so a budget of 1.0 matches the dense layer. Lower budgets drop neurons. `--predictor` probes one token and keeps the sparse FFN only when it is faster than the dense one. The runtime can report the cosine between the sparse and dense FFN outputs (`--measure`). This path is off unless you ask for it.

## Benchmark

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
  <img src="assets/benchmark_qwen25_0.5b.png" alt="Decode speed, time to first token, and peak RSS" width="920">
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
  <img src="assets/benchmark_qwen25_1.5b.png" alt="1.5B streaming int8 against AirLLM" width="920">
</p>

A 0.5B draft in front of that streaming 1.5B target (k=4) ran at 4.14 tok/s against 5.83 for plain streaming, and only 4 of 8 tokens matched the target's greedy output. It is not enabled. llama-cpp-python has no prebuilt wheel for this platform. A source build was not finished. Details and the Mac commands are in [`docs/techniques.md`](docs/techniques.md).

## Mac test suite

One command prepares the models it does not already have, times them, and zips a report. A later run skips any directory that already contains `flowllm.json`. The banner clears the screen and the scrollback first, and only when stdout is a terminal. `--no-banner` and a pipe skip that clear.

```bash
cd ~/flowllm
source .venv/bin/activate
git pull
pip install -e .

# full suite: 0.5B fp16/int8/int4, then 7B int8 and int4
flowllm mps-check
flowllm selftest

# same thing from a git checkout
bash scripts/mac_bench.sh

# skip 7B
flowllm selftest --quick
bash scripts/mac_bench.sh --quick

# also time AirLLM, if `import airllm` works in this venv
flowllm selftest --airllm

# Ollama and llama-cli are timed automatically when they are on PATH.
# A missing qwen2.5:7b is pulled. The GGUF is the single-file
# bartowski Q4_K_M (the official Qwen file is split into two shards).
# Set FLOWLLM_LLAMA_GGUF to skip the download. --quick uses the 0.5B tags.
flowllm selftest
flowllm selftest --no-compare
```

The zip is printed at the end, `~/flowllm-results/mac-<timestamp>.zip`. Inside it: `summary.md`, `results.json`, `environment.json`, `log.txt`, and a chart when a run produced numbers. Prepared weights stay in `~/.cache/flowllm/selftest/` so the zip is not huge.

The plan at the top is an estimate, not a measurement from this VM. The 0.5B trio wants on the order of 4 GB. The full run wants on the order of 30 GB because the 7B download is about 15 GB and prepare writes another copy. 7B prepare holds the float16 weights in RAM. On a 16 GB Mac, quit other large apps before that step; it will swap. Compute dtype is chosen by the machine (bfloat16 on MPS).

`flowllm mps-check` compares the Metal GEMV with dequantize + matmul on MPS for int8 (including negative codes), grouped int4, tall outputs, and the real 7B shapes (`3584x3584`, `18944x3584`, `3584x18944`, `152064x3584`) in bfloat16. A shape that fails is not used for generation. At load, each shape is timed against matmul and the faster correct path is kept. Small resident matrices can be expanded once. A 7B MLP stays packed so the int4 file does not grow back into bf16. The summary records the pin budget, the weight bytes, and the MPS allocation next to peak RSS, because Metal buffers are not all in RSS. Ollama tok/s comes from `POST /api/generate` (`eval_count`, `eval_duration`, `prompt_eval_duration`). llama.cpp tok/s comes from the eval timing line.

Chat on that Mac, if you want it separately:

```bash
flowllm chat ~/.cache/flowllm/selftest/Qwen2.5-0.5B-Instruct-int8
flowllm chat ~/.cache/flowllm/selftest/Qwen2.5-7B-Instruct-int4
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

- The 0.5B table is three repeats on one CPU VM. The 1.5B AirLLM number is one run. Qwen2.5-7B was not prepared here: loading its float16 weights during `prepare` needs more RAM than this 15.6 GB guest can spare. The Mac commands above are the way to try it.
- int4 is faster than float16 on this CPU and closer to the original text than per-row int4 was. It is not int8. WikiText perplexity moved from 23.0 to 30.1. Use int8 when the words matter.
- The Metal and NEON kernels match the CPU arithmetic by construction and were not timed on Apple Silicon. The CUDA packed kernel is off unless `FLOWLLM_CUDA_GEMV=1`, and this VM has no nvcc, so CUDA still dequantizes and uses a GEMM.
- `--predictor` turns itself off when a one-token probe is not faster than the dense FFN.
- Architectures are the ones whose weights live under `model.layers` and whose MoE block has `.gate` and `.experts` (tested: Qwen2, Mixtral, Qwen2-MoE). Anything else fails loudly instead of silently loading the wrong tensor.

## About

FlowLLM is made by [YnsLaf](https://github.com/YnsLaf). Bugs and ideas: [open an issue](https://github.com/YnsLaf/flowllm/issues).
