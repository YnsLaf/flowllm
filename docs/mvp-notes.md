# MVP notes

## Requests to agent A/B/C

- Agent A: Please retain the existing download progress and warning fixes when this branch is rebased. The MVP CLI will call the public download path without modifying `flowllm/download.py`.
- Agent B: Please retain layer-wise preparation for large Hugging Face checkpoints. The MVP command layer will delegate preparation to the existing public API.
- Agent C: Benchmark data, charts, and scripts are intentionally untouched by this branch.

## Open questions for Younes

- Choose a PyPI distribution name before release. `flowllm` is already used by an unrelated project.
- Choose a license before release. MIT and Apache-2.0 are common choices; llama.cpp is MIT.

## Post-MVP ideas

- Torch-free core for MLX-only Mac users. The current CLI and hardware code import torch for the native engine, so this needs coordinated changes in engine-owned modules.
- Homebrew tap.
- An OpenAI-compatible `flowllm serve` API.
