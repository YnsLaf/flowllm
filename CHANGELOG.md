# Changelog

## 0.4.0 (2026-12-17)

flowllm is a terminal tool. This release removes the local API that was built for a macOS app.

### Removed

- **`flowllm serve`** and the `app` extra (`starlette`, `uvicorn`). The macOS app it was built for is not part of flowllm. `pip install 'flowllm[app]'` now warns that the extra does not exist and installs flowllm without it.

### Documentation

- The README explains how to run flowllm on Windows through WSL2 (not yet tested or measured there).

## 0.3.0 (2026-12-17)

The first public release of flowllm: run open models that are larger than your RAM, on the machine you already have. flowllm keeps what fits in memory and streams the rest from the SSD, on its own engine, on Apple's MLX, or on llama.cpp's kernels.

### Highlights

Measured on a MacBook Air M5 with 16 GB:

- **Qwen3-30B-A3B** (mixture of experts, 17.2 GB) at **16 to 26 tok/s**: the experts that get used are cached on the GPU, the missing ones read from the SSD.
- **Qwen2.5-32B** at **about 1 tok/s**, streamed from the SSD on Apple's GPU with a small draft model.
- **Qwen-Image 20B** (27.6 GB): a 1024 x 1024 image in 815 s.
- Models that fit in memory run on llama.cpp's kernels at Ollama's speed (Qwen2.5-7B: 25.2 tok/s against 26.4).
- `flowllm tune` measures the fastest safe settings for an MLX model on your Mac and keeps them.

Every number, with the runs that failed, is on the [progress page](https://github.com/YnsLaf/flowllm/blob/main/docs/progress.md).

### What is in it

- **Three engines.** MLX for Apple Silicon (`mlx:` models), llama.cpp for GGUF files and models you already pulled with Ollama, and flowllm's own engine for Hugging Face checkpoints, with packed int8/int4 kernels for Metal, NEON and AVX.
- **A terminal app.** `flowllm` opens a home screen with this machine's free memory, the models on it, and the commands; `chat 1` chats with the first one.
- **Self-tests.** `flowllm selftest` benchmarks flowllm against llama.cpp and Ollama on your machine and zips a report.
- **`flowllm serve`**, a local API on 127.0.0.1 for a desktop app.
- **One-command install** for macOS and Linux, with the MLX engine on Apple Silicon.

### Install

```bash
curl -fsSL https://raw.githubusercontent.com/YnsLaf/flowllm/main/install.sh | sh
flowllm
```

Python 3.10 or newer. Other ways to install, and the optional engines: [README](https://github.com/YnsLaf/flowllm#install).

### Limits

The measurements come from one MacBook Air M5 with 16 GB and mostly one model family; no CUDA machine has been measured. The 30B speed depends on free memory, and a 32B model is usable, not fast. The full list is in the [README](https://github.com/YnsLaf/flowllm#limitations).
