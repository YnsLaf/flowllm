<p align="center">
  <img src="assets/demo/banner.gif" alt="flowllm: stream layers, keep what fits, fetch only what fires" width="720">
</p>

<p align="center">
  <b>Run open models that are larger than your RAM, on the machine you already have.</b><br>
  flowllm keeps what fits in memory and streams the rest from the SSD,<br>
  on its own engine, on Apple's MLX, or on llama.cpp's kernels.
</p>

<p align="center">
  <a href="https://github.com/YnsLaf/flowllm/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/YnsLaf/flowllm/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://github.com/YnsLaf/flowllm/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/YnsLaf/flowllm?color=2EC4B6"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB">
  <img alt="macOS and Linux" src="https://img.shields.io/badge/platform-macOS%20%7C%20Linux-555">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-2A78D6"></a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-to-use">How to use</a> ·
  <a href="#results">Results</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#commands">Commands</a> ·
  <a href="docs/progress.md">Progress</a>
</p>

<p align="center">
  <img src="assets/demo/terminal-app.gif" alt="The flowllm terminal app: the home screen lists this Mac's free memory and four models, then a chat with Qwen3-30B-A3B streams its answer at 18.9 tok/s." width="860">
  <br>
  <sub>The terminal app. For this recording a stand-in replays a written answer at the speed Qwen3-30B-A3B measured on a 16 GB MacBook Air M5; <a href="#results">the measurements</a> are below. <a href="scripts/demo_gif.py">How it was recorded.</a></sub>
</p>

## Highlights

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/progress/glance_dark.png">
    <img src="assets/progress/glance_light.png" alt="What flowllm runs on a 16 GB MacBook Air M5: Qwen2.5-7B (4.68 GB) at 25.2 tok/s, Qwen2.5-14B (8.99 GB) at 13.8 tok/s, Qwen3-30B-A3B (17.2 GB) at 16 to 26 tok/s, Qwen2.5-32B (18.4 GB) at about 1 tok/s, and Qwen-Image 20B (27.6 GB) at 815 s for a 1024 x 1024 image; the last three are larger than the 16 GB of RAM." width="820">
  </picture>
</p>

Measured on a MacBook Air M5 with 16 GB:

- **30B mixture of experts at 16 to 26 tok/s.** Qwen3-30B-A3B (17.2 GB, larger than the RAM) with an expert cache on the GPU.
- **A dense 32B model at about 1 tok/s.** Qwen2.5-32B streamed from the SSD on Apple's GPU, fast enough to chat with.
- **Models that fit run at full speed** on llama.cpp's kernels, on par with Ollama.
- **Images too.** Qwen-Image 20B (27.6 GB) draws a 1024 x 1024 image in 815 s.
- **`flowllm tune`** measures the fastest safe settings for your Mac and keeps them.
- **Models you already have:** Hugging Face checkpoints, MLX folders, GGUF files, and models pulled with Ollama, used in place.

## Install

**One command** (macOS and Linux):

```bash
curl -fsSL https://raw.githubusercontent.com/YnsLaf/flowllm/main/install.sh | sh
```

The installer finds Python 3.10 or newer, puts flowllm in its own virtualenv (`~/.local/share/flowllm/venv`), and links the `flowllm` command into `~/.local/bin`. On Apple Silicon it includes the MLX engine. On Linux without an NVIDIA driver it installs the CPU build of PyTorch. Run it again to update.

**Windows:** flowllm does not run natively on Windows. Use [WSL2](https://learn.microsoft.com/en-us/windows/wsl/install) and run the same command in its Linux shell. Keep the models in WSL's own file system (the Hugging Face cache, `~/.cache/huggingface`, already is), not under `/mnt/c`: WSL2 reads Windows drives much more slowly, and flowllm streams the weights from the disk. flowllm has not been tested or measured on WSL2 yet.

To also run GGUF files and Ollama models on llama.cpp (builds `llama-cpp-python`, which takes a few minutes):

```bash
curl -fsSL https://raw.githubusercontent.com/YnsLaf/flowllm/main/install.sh | FLOWLLM_EXTRAS=mlx,llamacpp sh
```

<details>
<summary><b>From source, with pip</b></summary>

```bash
git clone https://github.com/YnsLaf/flowllm
cd flowllm
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[mlx]"                                    # Apple Silicon; plain `pip install -e .` elsewhere
CMAKE_ARGS="-DGGML_METAL=on" pip install -e ".[llamacpp]"  # optional: GGUF files and Ollama models
flowllm
```

On a CPU-only Linux machine, install the CPU wheel of PyTorch first: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

</details>

<details>
<summary><b>Requirements and uninstall</b></summary>

- **Python 3.10 or newer.** macOS system Python is often 3.9, and its pip (21.x) cannot install this package. Install a current one with `brew install python` or from [python.org](https://www.python.org/downloads/macos/).
- **macOS** (Apple Silicon for the MLX engine) or **Linux** (CUDA or CPU).
- Disk space for the models you download.
- Optional extras: `mlx` (Apple Silicon), `llamacpp` (GGUF and Ollama models).
- Image models run in mflux's own environment: `uv tool install mflux`.

Uninstall: `rm -rf ~/.local/share/flowllm ~/.local/bin/flowllm`.

</details>

## Quick start

```bash
flowllm
```

`flowllm` on its own opens its terminal app and stays there until you type `exit`. It shows this machine with its free memory, the models on it, numbered, and the commands. `chat 1` chats with the first model: `/bye` goes back to the menu, `/exit` leaves flowllm, Ctrl+C stops an answer. Other commands (`tune 1`, `info`, `selftest --big moe`) run in the plain terminal and come back with Enter.

Every command also runs directly:

```bash
flowllm tune mlx:mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit   # a few minutes, once: finds and keeps the fastest safe settings
flowllm chat mlx:mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit   # 30B MoE, expert cache, 16 to 26 tok/s on 16 GB
flowllm chat mlx:mlx-community/Qwen2.5-32B-Instruct-4bit          # 32B, streamed, about 1 tok/s on 16 GB
flowllm chat ollama:qwen2.5:7b                                    # a model you already pulled with Ollama, used in place
flowllm chat ~/models/some-model-Q4_K_M.gguf                      # any GGUF file
flowllm selftest --quick                                          # a 0.5B benchmark in a few minutes
```

## How to use

### 1. Pick a model for your memory

What decides the speed is how the model's size compares with your Mac's memory, and whether it is a mixture of experts:

| The model is | What flowllm does | Measured on a 16 GB MacBook Air M5 |
|---|---|---|
| well under your RAM | runs it fully in memory, on the GPU | Qwen2.5-7B: 25.2 tok/s, Qwen2.5-14B: 13.8 tok/s |
| larger than your RAM, **mixture of experts** | keeps the shared part in memory, caches the experts that get used on the GPU, reads the rest from the SSD | Qwen3-30B-A3B: 16 to 26 tok/s |
| larger than your RAM, dense | reads the layers that do not fit from the SSD for every token | Qwen2.5-32B: about 1 tok/s |

On a Mac, a **mixture-of-experts** model in **MLX 4-bit** gets the most out of the memory: on 16 GB, `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit` ran at 16 to 26 tok/s although it is larger than the RAM. A dense model larger than your RAM works, but it is for short answers, not for long chats. All measurements so far come from a 16 GB Mac; with more memory, more of a model stays in memory.

Which engine runs it follows from the model: an `mlx:` model goes to MLX (fastest on Apple Silicon), a GGUF file or an Ollama model to llama.cpp, and a Hugging Face checkpoint to flowllm's own engine, which is slower than llama.cpp on a model that fits (4 against 25 tok/s on 7B).

### 2. Download it

```bash
flowllm pull mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit
```

`mlx:` models are found in the Hugging Face cache, so pull them first. A model you already pulled with Ollama needs nothing: `flowllm chat ollama:qwen2.5:7b`. For a GGUF repo with several quantizations, pick one file with `--file`.

### 3. Tune it once

```bash
flowllm tune mlx:mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit
```

A few minutes, once per model and Mac. It measures how much memory to leave to macOS, how many threads read from the SSD, and whether a small draft model helps, keeps the fastest setting that stayed safe and correct, and `chat` uses it from then on. On the M5 it made the 30B model 12 % faster.

### 4. Free memory before a big model

Close large apps first, above all browsers and other models. The 30B model ran at 16 to 26 tok/s with them closed and at 6.5 to 8.4 tok/s with Chrome and another model open. The home screen shows the free memory; under 10 GB it says so. `tune` and `selftest --big moe` unload Ollama's models and wait until 10 GB are free, but flowllm never closes other apps for you.

### 5. Chat

```bash
flowllm          # then: chat 1
```

`/clear` empties the conversation when the context bar at the bottom fills up, `/bye` goes back to the models, and Ctrl+C stops an answer. `flowllm chat <model> --temperature 0` decodes greedily: the most likely word every time.

<details>
<summary><b>More tips</b></summary>

- **Dense models larger than RAM:** keep a small model of the same family on disk, for example `flowllm pull mlx-community/Qwen2.5-1.5B-Instruct-4bit` next to Qwen2.5-32B. flowllm picks it as a draft model by itself (same tokenizer, at most 1/16 of the size), which roughly doubled the 32B's speed on a cool Mac. A fanless MacBook Air under minutes of full load can be faster without it; `tune` measures which.
- **Heat:** a fanless MacBook Air slows down under long full load: over five minutes without a break the 30B model settled at 19 to 20 tok/s.
- **Check your machine:** `flowllm info` shows the device and free memory, and `flowllm selftest --quick` runs a 0.5B benchmark in a few minutes.
- **Images:** install mflux (`uv tool install mflux`), pull `mflux-community/qwen-image-2512-mflux-q4`, and type `image <n> "a red fox in the snow"` in the app.

</details>

## Results

All rows are measured, not estimated. Reports, settings, and the runs that failed are on the [progress page](docs/progress.md).

### 30B mixture of experts at 16 to 26 tok/s

Qwen3-30B-A3B (17.2 GB, larger than the RAM) runs only 8 of 128 experts per layer for each token. flowllm keeps the rest of the model in memory, caches the experts that get used on the GPU, and reads the missing ones from the SSD:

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

Three checks on that result, same Mac: llama.cpp with layers on the GPU is slower (2.8 tok/s with 8 layers) or unsafe (critical memory pressure with 16), so its CPU setting is its best here; against a GGUF of the same size (Q4_0, 17.38 GB) flowllm ran at 25.7 tok/s and llama.cpp at 16.6; and over five minutes without a break flowllm settled at 19 to 20 tok/s while llama.cpp fell from 14.9 to about 5 words per second. Method, memory sweep and checks: [`docs/moe-experts.md`](docs/moe-experts.md).

`flowllm tune` measures the engine's switches on your Mac and keeps the fastest safe set. On the M5 it gave this model 1 GB more for its experts: **+12 %**, 22.19 to 24.87 tok/s, greedy, in a final check that cancels the Mac warming up. It also tried two small draft models: both made this model slower (k = 2: 23.6 and 21.9 against 27.2 tok/s). How the search stays safe and correct: [`docs/tune.md`](docs/tune.md).

### A dense 32B model on 16 GB

A dense 32B model is larger than a 16 GB MacBook Air's whole memory. On flowllm's MLX engine it answers at **about one token per second**:

| Qwen2.5-32B, 4-bit, MacBook Air M5 16 GB | tok/s | how |
|---|---:|---|
| **flowllm, MLX engine** | **0.8 to 1.8** in German chat, 0.82 greedy benchmark | GPU, layers streamed from the SSD, 1.5B draft model |
| flowllm, llama.cpp engine | 0.177 to 0.195 | CPU, file streamed ahead |
| llama.cpp | 0.050 | its fastest setting that finished |
| Ollama | 0.047 | default settings |

flowllm and llama.cpp were measured in the same run (16 tokens); the Ollama row is one run from the day before. llama.cpp's direct-I/O load mode cannot load this model on 16 GB: it reads the whole file into memory and hit critical memory pressure within 15 seconds. With a small Qwen2.5-0.5B guessing ahead (speculative decoding), flowllm reached 0.44 to 0.80 tok/s on the llama.cpp engine, but only while the Mac is cool: under minutes of sustained load the fanless MacBook Air throttles, and the gain disappears. Every run, including the ones that failed: [`docs/mlx-streaming.md`](docs/mlx-streaming.md) and [`docs/llamacpp-backend.md`](docs/llamacpp-backend.md).

### Models that fit in memory

For models that fit, flowllm runs on llama.cpp's kernels and matches Ollama, but does not beat it:

| MacBook Air M5 16 GB, greedy | flowllm | llama.cpp | Ollama |
|---|---:|---:|---:|
| Qwen2.5-7B Q4_K_M (4.68 GB) | 25.2 ± 1.1 | 25.6 | 26.4 |
| Qwen2.5-14B Q4_K_M (8.99 GB) | 13.76 ± 0.14 | 13.88 | 14.29 |

### Images: Qwen-Image 20B on 16 GB

Plain mflux reached critical memory pressure within 8 seconds. Streamed the same way (the text encoder layer by layer, then 44 of the 60 image blocks from the SSD each pass), Qwen-Image 20B (27.6 GB) made a 1024 x 1024 image in 20 steps in 815 s, at 40 s per step, with swap growing by 0.34 GB; the GPU, not the SSD, sets that pace. In flowllm, the model shows up in the list, and `image <n> "a red fox in the snow"` draws one. Details and the failed first attempts: [`docs/image-streaming.md`](docs/image-streaming.md).

## How it works

### MLX engine (Apple Silicon, fastest)

An MLX model folder runs on Apple's GPU. The first layers that fit stay in memory. Two threads read the remaining layers straight from the SSD into a fixed set of buffers, three layers ahead, past the page cache. A small model of the same family (Qwen2.5-1.5B) guesses the next four tokens, and one pass of the 32B checks them all. Per layer the GPU needs 2 to 7 ms and the SSD 47 ms, so the read sets the pace, and every accepted guess saves a whole read of the model. For mixture-of-experts models, the experts that get used are cached on the GPU and the missing ones are read from the SSD.

### llama.cpp engine (GGUF files and Ollama models)

llama.cpp and Ollama map the model file and let macOS load pieces of it when a layer needs them, 16 KB at a time. For a file larger than RAM that happens again for every word. llama.cpp's 25 seconds per word for 19.85 GB works out to about 0.8 GB/s, on an SSD that measured 7 GB/s in large requests.

When a GGUF is larger than about three quarters of RAM, flowllm:

1. runs every block on the CPU from the mapped file. Putting it all on the GPU ran macOS out of memory, because Metal keeps the memory it uses resident;
2. turns off llama.cpp's repacked copy of the weights, which would be 20 GB of memory that can only go to swap;
3. reads the file ahead of the compute on a background thread, in 32 MB requests, so the next layers are already in memory when llama.cpp gets there.

Smaller models skip all of this and run fully on the GPU.

### flowllm engine (Hugging Face checkpoints)

1. **Hardware.** CUDA, then MPS, then CPU. On Apple Silicon CPU and GPU share one memory pool, so the budget stays on the device and no second copy is staged. MPS computes in bfloat16, because float16 overflows on deeper models.
2. **Plan.** Embeddings and the final norm are pinned first, then decoder layers, largest first, then experts. A quantized layer is priced by its file size. Whatever does not fit is streamed.
3. **Prefetch.** A background thread loads the next streamed layer while the current one runs.
4. **Quantization.** int8 keeps one scale per row. int4 keeps attention, the embedding, and `lm_head` in int8 and stores the MLP in groups of 128, tuned with a short GPTQ pass. Decode multiplies the packed bytes directly. On MPS the Metal kernel is used for a shape only after it matched the reference math on that shape at load time.
5. **KV cache.** `transformers` runs `generate`, so a decode step only processes the new token.
6. **MoE.** Mixtral and Qwen2-MoE keep their router. An expert's weights are read only when the router sends it tokens.

### Which engine runs a model

| | flowllm engine | MLX engine | llama.cpp engine |
|---|---|---|---|
| Model format | Hugging Face checkpoint, split by `flowllm prepare` into per-layer safetensors | MLX folder (`mlx:` prefix) | GGUF: a file, the Hugging Face cache, or an Ollama model |
| Math | `transformers` plus flowllm's packed int8/int4 kernels (Metal, NEON, AVX) | MLX on Apple's GPU | llama.cpp's kernels (Metal, CPU, CUDA) |
| Larger than memory | pins what fits, streams the other layers per token | streams layers from the SSD, caches MoE experts | streams the file ahead of the compute |
| Speed, 7B on the M5 | 4.0 tok/s (int4) | not measured | 25.2 tok/s |

`mlx:` models go to the MLX engine, a GGUF goes to llama.cpp, everything else goes to the flowllm engine.

## Commands

| Command | What it does |
|---|---|
| (none) | The terminal app: models, commands, and chats until `exit`. |
| `chat` | Talk to a prepared model, an MLX folder, a GGUF, or `ollama:NAME:TAG`. |
| `pull` | Download a model repo, or one GGUF file, from Hugging Face. |
| `tune` | Measure the fastest safe settings for an MLX model on this Mac and keep them for `chat`. |
| `image` | Draw a picture with an image model (Qwen-Image, through mflux). |
| `selftest` | Prepare, benchmark, and zip a report. `--quick` (0.5B), `--big` (14B), `--big 32b`, `--big moe`. |
| `prepare` | Split a Hugging Face checkpoint into layer shards, optionally `--quant int8` or `int4`. |
| `plan` | Show which layers will be pinned and which streamed. |
| `info` | Device, free RAM, free VRAM. |
| `mps-check` | Check the Metal kernel against the reference math on every shape a 7B model uses. |
| `bench` | Time the flowllm engine against transformers and AirLLM. |
| `predictor` | Fit the optional FFN neuron predictor (experimental). |

`flowllm <command> --help` lists every flag. Useful ones for `chat`: `--temperature 0` for greedy decoding, `--max-ram 6GB` to cap the memory budget, `--gpu-layers` and `--n-ctx` for a GGUF. `chat` understands `/exit` and `/clear`.

While a command runs, the terminal's title shows CPU, memory, swap and memory pressure (`FLOWLLM_NO_TITLE=1` turns it off). Before `tune` on an MLX model and `selftest --big moe`, flowllm unloads models Ollama keeps in memory, lists the apps that use the most, and waits until 10 GB are free or you press Enter (`--no-wait` skips this). It never closes other apps.

## Measuring on your Mac

```bash
flowllm mps-check
flowllm selftest --quick       # 0.5B only, a few minutes
flowllm selftest               # adds 7B (flowllm engine and llama.cpp), Ollama, llama.cpp
flowllm selftest --big 32b     # larger than RAM (downloads 19.85 GB)
flowllm selftest --big moe     # 30B MoE: flowllm against llama.cpp (downloads an 18.56 GB GGUF)
```

Each run writes `~/flowllm-results/mac-<timestamp>/` and a zip: `summary.md`, `results.json`, `environment.json`, `log.txt`. Models that are already prepared are skipped. Both llama.cpp rows reuse a model you already pulled with Ollama before downloading anything. The 14B and 32B Ollama rows get the same GGUF through a temporary tag that is deleted afterwards. Close large apps first. On a 16 GB Mac the 7B prepare swaps.

To add a run to the progress page: list the report in `docs/progress/runs.json`, then `python scripts/progress_charts.py collect && python scripts/progress_charts.py draw`.

## Limitations

- **The 30B MoE speed depends on free memory.** Its expert cache gets what is left after a 3 GB reserve. With Chrome and another model open it ran at 6.5 to 8.4 tok/s; with them closed, 16 to 26. Code prompts are the slowest.
- **32B is usable, not fast.** About one token per second on the MLX engine, more for short ordinary answers, less for unusual text. It depends on free memory at load time. A long answer takes minutes, not seconds.
- **The draft model depends on heat.** It roughly doubles 32B speed on a cool Mac and was slower than no draft after several minutes of full load.
- **Narrow measurements.** One MacBook Air M5 with 16 GB, one model family (Qwen2.5), short answers (8 to 16 tokens). The 32B Ollama row is one run from the day before; Ollama could not be run safely on the CPU. No CUDA machine has been measured.
- **The flowllm engine is slower than llama.cpp** on a model that fits in memory: 4 against 25 tok/s on 7B.
- **int4 changes the text.** On Qwen2.5-0.5B, int8 matched float16 word for word, and int4 did not (WikiText-2 perplexity 23.0 → 30.1). Details are in [`docs/cpu-benchmark.md`](docs/cpu-benchmark.md).
- **Architectures:** the flowllm engine is tested on Qwen2, Mixtral, and Qwen2-MoE and fails loudly on anything else. The llama.cpp engine runs what llama.cpp runs.

## Documentation

| | |
|---|---|
| [Progress](docs/progress.md) | Every Mac run as charts and tables. |
| [MoE experts](docs/moe-experts.md) | The expert cache, the memory sweep, and the checks on the 30B result. |
| [MLX streaming](docs/mlx-streaming.md) | The 32B on Apple's GPU, with every run. |
| [llama.cpp backend](docs/llamacpp-backend.md) | The plan, the streaming method, and every 14B and 32B run. |
| [Tune](docs/tune.md) | How `flowllm tune` searches safely. |
| [Image streaming](docs/image-streaming.md) | Qwen-Image 20B on 16 GB. |
| [CPU benchmark](docs/cpu-benchmark.md) | The flowllm engine against transformers and AirLLM on a CPU-only VM. |
| [Techniques](docs/techniques.md) | What was tried, and why it stayed or went. |

## Development

```bash
pip install -e ".[dev]"
pytest -m "not integration"
```

The unit tests build tiny Qwen2, Mixtral, and Qwen2-MoE models locally and need no network. Tests marked `mps` run only on an Apple GPU. `pytest -m integration` downloads `Qwen/Qwen2.5-0.5B-Instruct`. The version lives in `flowllm/__init__.py`.

What changed in each version: [CHANGELOG.md](CHANGELOG.md). Bugs and ideas: [open an issue](https://github.com/YnsLaf/flowllm/issues).

## License

[MIT](LICENSE) © [YnsLaf](https://github.com/YnsLaf)
