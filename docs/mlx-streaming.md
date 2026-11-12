# MLX streaming: a 32B model at about 1 token per second on a 16 GB Mac

`flowllm chat mlx:mlx-community/Qwen2.5-32B-Instruct-4bit` runs an MLX model folder on Apple's GPU. When the model is larger than the memory budget, the first layers that fit stay resident and the rest are read from the SSD for every pass. A small model of the same family guesses ahead (speculative decoding).

Everything below was measured on a MacBook Air M5 with 16 GB, macOS 27.0.1, MLX 0.32.4 and mlx-lm 0.29.1, on 2026-11-11, with `mlx-community/Qwen2.5-32B-Instruct-4bit` (18.4 GB, 64 layers of 274 MB).

## Why not the llama.cpp path

With llama.cpp the 32B reached its weights through the page cache. One pass took about 4 s, and the CPU did the math. The plain pieces of the alternative were measured first, per 32B layer:

| step | time |
|---|---|
| read 274 MB with `F_NOCACHE` | 47 ms (5.8 GB/s) |
| copy into MLX with `mx.array(numpy)` | 22 ms |
| GPU matmuls, 1 token | 2.4 ms |
| GPU matmuls, 9 tokens | 7.4 ms |

The GPU is not the limit. The read is.

## How it works

- `read_index` parses the safetensors headers into byte ranges per tensor. Layers are found by their `model.layers.N.` prefix.
- `load_streamed` builds the mlx-lm model lazily, keeps the first layers that fit in the budget, and replaces every other block with a `StreamedBlock`.
- `LayerPrefetcher` keeps a fixed pool of slots (MLX `uint8` arrays allocated once). Two reader threads read layers, three ahead, with `F_NOCACHE` directly into a slot through numpy. MLX memory is unified and writable that way, so there is no copy and no MLX call on the reader threads.
- `StreamedBlock` builds the tensor views on the compute thread, runs the block, evaluates it, and gives the slot back.
- `MlxSession` decides between streamed and resident, picks a draft, and streams the answer. The draft is the largest MLX model on disk with the same `tokenizer.json`, at most 1/16 of the big model's size. Here that is `Qwen2.5-1.5B-Instruct-4bit` (0.87 GB).

## What went wrong on the way

| problem | effect | fix |
|---|---|---|
| A layer requested while a reader was already reading it got queued again. | The duplicate stayed in memory: Metal out of memory, swap +3 GB. | Track in-flight layers. |
| `mx.zeros` per layer on the GPU stream | The readers waited behind the compute. | A fixed pool of slots, allocated once. |
| The same allocation on the CPU stream | 5.2 s per token, slower | Same fix. |
| Views created on the reader threads | `There is no Stream(gpu, N) in current thread` | Build the views on the compute thread. |
| The web page (removed since) loaded on one thread and answered on another | The same stream error | One worker thread does all MLX work. |
| Budget = free memory − 4 GB | Critical memory pressure (MLX memory is wired) | Reserve 6.5 GB. |

## Results

`mlx-community/Qwen2.5-32B-Instruct-4bit`, prompt "Explain what a transformer layer does in two short sentences.", greedy, 32 tokens, single runs. The text was identical in every row.

| resident layers | draft | k | tok/s |
|---:|---|---:|---:|
| 12 | none | | 0.398 |
| 12 | 0.5B 4-bit | 4 | 0.819 |
| 12 | 0.5B 4-bit | 6 | 0.807 |
| 0 | none | | 0.317 |
| 0 | 1.5B 4-bit | 3 | 0.771 |
| 0 | 1.5B 4-bit | 4 | 0.815 |
| 0 | 1.5B 4-bit | 5 | 0.685 |

The resident count depends on free memory at load time: 12 resident layers needed about 10.5 GB free, and 0 resident layers happened with 6.7 GB free.

### In conversation

Sampling at temperature 0.7, German, `flowllm chat`, 15 resident layers, 1.5B draft. Memory pressure stayed normal and swap did not grow.

- "Hallo! Wer bist du?": 1.00 tok/s
- "Erkläre einem 16-Jährigen in drei Sätzen, was ein neuronales Netz ist.": 0.82 tok/s (cut at 90 tokens)
- Through the web page's chat session (the web page was removed since), "Was ist die Hauptstadt von Frankreich? Ein Satz.": 1.78 tok/s, 9 tokens, first token after 3.4 s.

For comparison, on the same Mac with the GGUF of the same model: Ollama 0.047 tok/s, llama.cpp 0.050, and flowllm on llama.cpp 0.177 without a draft.

## Limits

- Speed depends on free memory and on how predictable the answer is. Short, ordinary answers reach 1 to 1.8 tok/s. Unusual text drops toward 0.4 to 0.8.
- The heat behaviour of the fanless MacBook Air was measured for the llama.cpp path, not yet for this one.
- Only Qwen2.5 MLX models were tested.
- mlx-lm 0.30 and newer require transformers 5, while flowllm's own engine needs transformers 4. `mlx-lm==0.29.1` works with both.
