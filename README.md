<p align="center">
  <img src="docs/banner.png" alt="flowllm" width="720">
</p>

<p align="center">
  Run open models that are larger than your RAM, on the machine you already have.<br>
  flowllm keeps what fits in memory and streams the rest from the SSD,<br>
  on its own engine or on llama.cpp's kernels.
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB">
  <img alt="CUDA, MPS, CPU" src="https://img.shields.io/badge/device-CUDA%20%7C%20MPS%20%7C%20CPU-1F6F78">
  <a href="docs/progress.md"><img alt="Progress: every measured run" src="https://img.shields.io/badge/progress-every%20measured%20run-2A78D6"></a>
</p>

<p align="center">
  <a href="docs/progress.md">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/progress/hero_dark.png">
      <img src="assets/progress/hero_light.png" alt="Largest model flowllm runs on a 16 GB MacBook Air over time: 0.5B, 7B, 14B, then a 32B model of 19.85 GB, larger than the RAM." width="820">
    </picture>
  </a>
  <br>
  <sub>Every point is a self-test run with correct output. <a href="docs/progress.md">Click for the full history and the comparisons.</a></sub>
</p>

## The result so far

**New: a 30B mixture-of-experts model at 16 to 26 tok/s.** Qwen3-30B-A3B (17.2 GB, larger than the RAM) runs only 8 of 128 experts per layer for each token. flowllm keeps the rest of the model in memory, caches the experts that get used on the GPU, and reads the missing ones from the SSD:

| Qwen3-30B-A3B, 4-bit, MacBook Air M5 16 GB, same 4 chat prompts | tok/s | first token |
|---|---:|---:|
| **flowllm, MLX engine, expert cache** | **16.1 to 25.7** | 1.1 to 2.1 s |
| llama.cpp, CPU, file mapped (Q4_K_M, 18.56 GB) | 13.1 to 23.2 | 3.7 to 4.6 s (prompt) |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/progress/versus_moe_dark.png">
    <img src="assets/progress/versus_moe_light.png" alt="Qwen3-30B-A3B on a 16 GB MacBook Air M5: flowllm 26.9 words per second and first token after 0.49 s, llama.cpp 16.8 words per second and 3.76 s, Ollama not run because it swaps" width="820">
  </picture>
</p>

After `flowllm tune`, with 11.6 GB free at the start, the self-test (`flowllm selftest --big moe`, greedy, 64 tokens) measured flowllm at **30.6 tok/s** (26.9 words/s) against **19.5** (16.8 words/s) for llama.cpp on the CPU (the faster of two warm runs), with the first token after 0.49 s against 3.76 s. With less memory free flowllm's expert cache is smaller and llama.cpp can be faster (13.5 against 17.8 tok/s with 34 experts per layer), so the self-test now frees memory first. Ollama is not run on a 16 GB Mac: it swapped by 3.2 to 4.2 GB within seconds of loading this file.

Three checks on that result, same Mac: llama.cpp with layers on the GPU is slower (2.8 tok/s with 8 layers) or unsafe (critical memory pressure with 16), so its CPU setting is its best here; against a GGUF of the same size (Q4_0, 17.38 GB) flowllm ran at 25.7 tok/s and llama.cpp at 16.6; and over five minutes without a break flowllm settled at 19 to 20 tok/s while llama.cpp fell from 14.9 to about 5 words per second.

How it works, the memory sweep, these checks, and the two projects it was compared with: [`docs/moe-experts.md`](docs/moe-experts.md).

`flowllm tune` then measures the engine's switches on your Mac and keeps the fastest safe set. On the M5 it gave this model 1 GB more for its experts: **+12 %**, 22.19 to 24.87 tok/s, greedy, in a final check that cancels the Mac warming up. It also tried two small draft models: both made this model slower (k = 2: 23.6 and 21.9 against 27.2 tok/s). How the search stays safe and correct: [`docs/tune.md`](docs/tune.md).

A dense 32B model is larger than a 16 GB MacBook Air's whole memory. On flowllm's MLX engine it answers at **about one token per second**, fast enough to chat with:

| Qwen2.5-32B, 4-bit, MacBook Air M5 16 GB | tok/s | how |
|---|---:|---|
| **flowllm, MLX engine** | **0.8 to 1.8** in German chat, 0.82 greedy benchmark | GPU, layers streamed from the SSD, 1.5B draft model |
| flowllm, llama.cpp engine | 0.177 to 0.195 | CPU, file streamed ahead |
| llama.cpp | 0.050 | its fastest setting that finished |
| Ollama | 0.047 | default settings |

Details and every run, including the ones that failed: [`docs/mlx-streaming.md`](docs/mlx-streaming.md). The older llama.cpp-engine comparison on the same GGUF file:

| Qwen2.5-32B Q4_K_M, 19.85 GB, MacBook Air M5 16 GB | tok/s | seconds per word |
|---|---:|---:|
| **flowllm** | **0.177 to 0.195** | ~5.5 |
| llama.cpp, its fastest setting that finished (CPU, no repack) | 0.050 | ~20 |
| Ollama (default settings, one run on the day before) | 0.047 | ~21 |

flowllm and llama.cpp were measured in the same run (16 tokens). llama.cpp's direct-I/O load mode cannot load this model on 16 GB: it reads the whole file into memory and hit critical memory pressure within 15 seconds.

With a small Qwen2.5-0.5B guessing ahead (speculative decoding), flowllm reached 0.44 to 0.80 tok/s with the same text, but only while the Mac is cool. Under minutes of sustained load the fanless MacBook Air throttles, and the gain disappears.

That is still slow. A long answer takes minutes, not seconds. For models that fit in memory, flowllm runs on llama.cpp's kernels and matches Ollama, but does not beat it:

| MacBook Air M5 16 GB, greedy | flowllm | llama.cpp | Ollama |
|---|---:|---:|---:|
| Qwen2.5-7B Q4_K_M (4.68 GB) | 25.2 ± 1.1 | 25.6 | 26.4 |
| Qwen2.5-14B Q4_K_M (8.99 GB) | 13.76 ± 0.14 | 13.88 | 14.29 |

All rows are measured, not estimated. Reports, settings, and the runs that failed are on the [progress page](docs/progress.md). The 32B method and every variant that was tried are in [`docs/llamacpp-backend.md`](docs/llamacpp-backend.md).

**Images, too: Qwen-Image 20B (27.6 GB) on 16 GB.** Plain mflux reached critical memory pressure within 8 seconds. Streamed the same way (the text encoder layer by layer, then 44 of the 60 image blocks from the SSD each pass), it made a 1024 x 1024 image in 20 steps in 815 s, at 40 s per step, with swap growing by 0.34 GB; the GPU, not the SSD, sets that pace. In flowllm, the model shows up in the list, and `image <n> "a red fox in the snow"` draws one. Details and the failed first attempts: [`docs/image-streaming.md`](docs/image-streaming.md).

## How the 32B runs on 16 GB

**MLX engine (fastest).** An MLX model folder runs on Apple's GPU. The first layers that fit stay in memory. Two threads read the remaining layers straight from the SSD into a fixed set of buffers, three layers ahead, past the page cache. A small model of the same family (Qwen2.5-1.5B) guesses the next four tokens, and one pass of the 32B checks them all. Per layer the GPU needs 2 to 7 ms and the SSD 47 ms, so the read sets the pace, and every accepted guess saves a whole read of the model.

**llama.cpp engine (for GGUF files):**

llama.cpp and Ollama map the model file and let macOS load pieces of it when a layer needs them, 16 KB at a time. For a file larger than RAM that happens again for every word. llama.cpp's 25 seconds per word for 19.85 GB works out to about 0.8 GB/s, on an SSD that measured 7 GB/s in large requests.

When a GGUF is larger than about three quarters of RAM, flowllm:

1. runs every block on the CPU from the mapped file. Putting it all on the GPU ran macOS out of memory, because Metal keeps the memory it uses resident;
2. turns off llama.cpp's repacked copy of the weights, which would be 20 GB of memory that can only go to swap;
3. reads the file ahead of the compute on a background thread, in 32 MB requests, so the next layers are already in memory when llama.cpp gets there.

Smaller models skip all of this and run fully on the GPU.

## Quick start

```bash
git clone https://github.com/YnsLaf/flowllm
cd flowllm
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade "pip>=23" "setuptools>=64" wheel
pip install -e .
CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python   # for GGUF files and Ollama models
flowllm
```

`flowllm` on its own opens its terminal app and stays there until you type `exit`. The banner keeps streaming at the top; below it, in an area you scroll with the mouse wheel or Page Up and Page Down, are this Mac with its free memory, the models on it, numbered, and the commands. `chat 1` clears the screen and chats with the first model: `/bye` goes back to the menu, `/exit` leaves flowllm, Ctrl+C stops an answer. Other commands (`tune 1`, `info`, `selftest --big moe`) run in the plain terminal and come back with Enter. `flowllm chat <model>` opens the same app straight in a chat. The commands also run directly:

```bash
pip install "mlx-lm==0.29.1"                   # for MLX models on Apple Silicon
flowllm tune mlx:mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit   # a few minutes, once: finds and keeps the fastest safe settings
flowllm chat mlx:mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit   # 30B MoE, expert cache, 16 to 26 tok/s on 16 GB
flowllm chat mlx:mlx-community/Qwen2.5-32B-Instruct-4bit   # 32B, streamed, about 1 tok/s on 16 GB
flowllm chat ollama:qwen2.5:7b                 # a model you already pulled with Ollama, used in place
flowllm chat ~/models/some-model-Q4_K_M.gguf   # any GGUF file
flowllm selftest --big 32b                     # the 32B comparison above (downloads 19.85 GB)
flowllm selftest --big moe                     # 30B MoE: flowllm against llama.cpp (downloads an 18.56 GB GGUF)
```

> [!NOTE]
> Python **3.10 or newer**. macOS system Python is often 3.9, and its pip (21.x) cannot install this package in editable mode. There is also a one-command installer: `curl -fsSL https://raw.githubusercontent.com/YnsLaf/flowllm/main/install.sh | sh`. On a CPU-only Linux machine, install the CPU wheel of PyTorch first (`pip install torch --index-url https://download.pytorch.org/whl/cpu`).

## Two engines

| | flowllm engine | llama.cpp engine |
|---|---|---|
| Model format | Hugging Face checkpoint, split by `flowllm prepare` into per-layer safetensors | GGUF: a file, the Hugging Face cache, or an Ollama model |
| Math | `transformers` plus flowllm's own packed int8/int4 kernels (Metal, NEON, AVX) | llama.cpp's kernels (Metal, CPU, CUDA) |
| Larger than memory | pins what fits, streams the other layers per token | streams the file ahead of the compute (above) |
| Mixture of experts | loads only the experts the router picked | as llama.cpp |
| Speed, 7B on the M5 | 4.0 tok/s (int4) | 25.2 tok/s |

A GGUF goes to llama.cpp automatically. Everything else goes to the flowllm engine.

## Commands

| Command | What it does |
|---|---|
| (none) | The terminal app: models, commands, and chats until `exit`. |
| `chat` | Talk to a prepared model, a GGUF, or `ollama:NAME:TAG`. |
| `tune` | Measure the fastest safe settings for an MLX model on this Mac and keep them for `chat`. |
| `selftest` | Prepare, benchmark, and zip a report. `--quick` (0.5B), `--big` (14B), `--big 32b`, `--big moe`. |
| `prepare` | Split a Hugging Face checkpoint into layer shards, optionally `--quant int8` or `int4`. |
| `plan` | Show which layers will be pinned and which streamed. |
| `info` | Device, free RAM, free VRAM. |
| `mps-check` | Check the Metal kernel against the reference math on every shape a 7B model uses. |
| `bench` | Time the flowllm engine against transformers and AirLLM. |
| `predictor` | Fit the optional FFN neuron predictor (experimental). |

While a command runs, the terminal's title shows CPU, memory, swap and memory pressure (`FLOWLLM_NO_TITLE=1` turns it off). Before `tune` on an MLX model and `selftest --big moe`, flowllm unloads models Ollama keeps in memory, lists the apps that use the most, and waits until 10 GB are free or you press Enter (`--no-wait` skips this). It never closes other apps.

`chat` understands `/exit` and `/clear`. Useful flags: `--temperature 0` for greedy decoding, `--max-ram 6GB` to cap the memory budget, `--gpu-layers` and `--n-ctx` for a GGUF.

## How the flowllm engine decides what to load

1. **Hardware.** CUDA, then MPS, then CPU. On Apple Silicon CPU and GPU share one memory pool, so the budget stays on the device and no second copy is staged. MPS computes in bfloat16, because float16 overflows on deeper models.
2. **Plan.** Embeddings and the final norm are pinned first, then decoder layers, largest first, then experts. A quantized layer is priced by its file size. Whatever does not fit is streamed.
3. **Prefetch.** A background thread loads the next streamed layer while the current one runs.
4. **Quantization.** int8 keeps one scale per row. int4 keeps attention, the embedding, and `lm_head` in int8 and stores the MLP in groups of 128, tuned with a short GPTQ pass. Decode multiplies the packed bytes directly. On MPS the Metal kernel is used for a shape only after it matched the reference math on that shape at load time.
5. **KV cache.** `transformers` runs `generate`, so a decode step only processes the new token.
6. **MoE.** Mixtral and Qwen2-MoE keep their router. An expert's weights are read only when the router sends it tokens.

## Measuring on a Mac

```bash
flowllm mps-check
flowllm selftest --quick       # 0.5B only, a few minutes
flowllm selftest               # adds 7B (flowllm engine and llama.cpp), Ollama, llama.cpp
flowllm selftest --big 32b     # larger than RAM
```

Each run writes `~/flowllm-results/mac-<timestamp>/` and a zip: `summary.md`, `results.json`, `environment.json`, `log.txt`. Models that are already prepared are skipped. Both llama.cpp rows reuse a model you already pulled with Ollama before downloading anything. The 14B and 32B Ollama rows get the same GGUF through a temporary tag that is deleted afterwards. Close large apps first. On a 16 GB Mac the 7B prepare swaps.

To add a run to the progress page: list the report in `docs/progress/runs.json`, then `python scripts/progress_charts.py collect && python scripts/progress_charts.py draw`.

## Limitations

- **The 30B MoE speed depends on free memory.** Its expert cache gets what is left after a 3 GB reserve. With Chrome and another model open it ran at 6.5 to 8.4 tok/s; with them closed, 16 to 26. Code prompts are the slowest.
- **32B is usable, not fast.** About one token per second on the MLX engine, more for short ordinary answers, less for unusual text. It depends on free memory at load time.
- **The draft model depends on heat.** It roughly doubles 32B speed on a cool Mac and was slower than no draft after several minutes of full load.
- **Narrow measurements.** One MacBook Air M5 with 16 GB, one model family (Qwen2.5), short answers (8 to 16 tokens). The 32B Ollama row is one run from the day before; Ollama could not be run safely on the CPU. No CUDA machine has been measured.
- **The flowllm engine is slower than llama.cpp** on a model that fits in memory: 4 against 25 tok/s on 7B.
- **int4 changes the text.** On Qwen2.5-0.5B, int8 matched float16 word for word, and int4 did not (WikiText-2 perplexity 23.0 → 30.1). Details are in [`docs/cpu-benchmark.md`](docs/cpu-benchmark.md).
- **Architectures:** the flowllm engine is tested on Qwen2, Mixtral, and Qwen2-MoE and fails loudly on anything else. The llama.cpp engine runs what llama.cpp runs.

## More

- [Progress page](docs/progress.md): every Mac run as charts and tables.
- [llama.cpp backend](docs/llamacpp-backend.md): the plan, the streaming method, and every 14B and 32B run.
- [CPU benchmark](docs/cpu-benchmark.md): the flowllm engine against transformers and AirLLM on a CPU-only VM (AirLLM 0.46 tok/s, flowllm int8 21.4 tok/s on Qwen2.5-0.5B).
- [Techniques](docs/techniques.md): what was tried and why it stayed or went.

## Development

```bash
pip install -e ".[dev]"
pytest -m "not integration"
```

The unit tests build tiny Qwen2, Mixtral, and Qwen2-MoE models locally and need no network. Tests marked `mps` run only on an Apple GPU. `pytest -m integration` downloads `Qwen/Qwen2.5-0.5B-Instruct`.

## About

flowllm is made by [YnsLaf](https://github.com/YnsLaf). Bugs and ideas: [open an issue](https://github.com/YnsLaf/flowllm/issues).
