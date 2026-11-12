# Qwen-Image 20B on a 16 GB Mac

Qwen-Image (`Qwen/Qwen-Image-2512`, 20B parameters) as mflux's 4-bit pack
`mflux-community/qwen-image-2512-mflux-q4` is 27.6 GB: a 14 GB text encoder
(16-bit, 28 layers), a 13.3 GB image transformer (4-bit, 60 blocks) and a
0.25 GB VAE. The MacBook Air M5 has 16 GB.

## Plain mflux does not fit

mflux 0.24.0 builds the model without reading any weights (0 GB of MLX
memory after the weights are applied); they load the first time they are
used, and then stay. With `--low-ram`, which drops the text encoder after
encoding and decodes the VAE in tiles, the memory guard (stop at critical
pressure or 3 GB of new swap) stopped `mflux-generate-qwen` both times,
before the first step:

| free memory at the start | stopped after | at |
|---:|---:|---|
| 5.7 GB | 8.0 s | critical pressure, swap +1.4 GB |
| 6.7 GB | 5.5 s | critical pressure, swap +0.8 GB |

## Streaming it

`flowllm/backends/image_stream.py` streams both large parts the way
flowllm streams a language model (`mlx_stream.py`):

1. **Text encoder.** All 28 layers stream through a few fixed buffers,
   read past the page cache two or three layers ahead; the prompt and the
   empty negative prompt are encoded; then the encoder is dropped.
2. **Image transformer.** The first blocks that fit next to a reserve stay
   resident, the others are read again for each of the two passes (with
   and without the prompt) of every step. An mflux after-loop callback
   drops the transformer and its buffers before the VAE runs.
3. **VAE.** Decoded in 512-pixel tiles.

mflux needs transformers 5 and flowllm needs transformers 4, so this runs
in mflux's own environment (`uv tool install mflux`) and loads
`mlx_stream.py` by path; the flowllm package is not imported there:

```bash
~/.local/share/uv/tools/mflux/bin/python flowllm/backends/image_stream.py \
  --model ~/.cache/huggingface/hub/models--mflux-community--qwen-image-2512-mflux-q4/snapshots/<hash> \
  --prompt 'A neon sign on a red brick wall that says "flowllm" in clear letters, rainy night, reflections on the wet street' \
  --out sign.png --reserve-gb 6
```

From flowllm itself, the model is in the list on the home screen (kind
`image`), found in the Hugging Face cache, and

```
image 9 a red fox in the snow
flowllm image mflux-community/qwen-image-2512-mflux-q4 "a red fox in the snow" --steps 20
```

run that script in mflux's environment under the same memory watch as the
selftest (stopped at critical pressure or 3 GB of new swap), save the
picture to `~/flowllm-results/images/` and open it. `chat` on an image model
says to use `image`. A 512 x 512 run with 2 steps that way: 34 s, 9 of 60
blocks in memory with the default 6 GB reserve, peak 5.1 GB.

`tests/test_image_stream.py` checks that a stack of blocks saved the way
mflux saves Qwen-Image gives the same output streamed as resident, with
none, some or all blocks streamed, over several passes.

## Measured

MacBook Air M5, 16 GB, after a restart (8.8 GB free; before it, 6.3 GB sat
in macOS's compressor and nothing could run). Seed 42, the neon-sign
prompt above, guidance 4, Qwen-Image's default of 20 steps.

| | 512 x 512, 2 steps | 1024 x 1024, 20 steps |
|---|---:|---:|
| reserve | 3.5 GB | 6 GB |
| blocks resident / streamed | 27 / 33 | 16 / 44 |
| prompt encoding | 4.9 s, 26.1 GB read | 4.8 s, 26.1 GB read |
| steps | 18.2 s (8.9 s per step) | 806 s (40.3 s per step) |
| steps and VAE decode | | 815 s (mflux's own clock) |
| transformer bytes read | 29.6 GB | 387.2 GB |
| peak MLX memory | 7.55 GB | 6.27 GB |
| worst pressure, swap growth | warn, +0.86 GB | warn, +0.34 GB |

The 1024 x 1024 image reads "flowllm" correctly, on a red brick wall with
rain and reflections.

At 1024 x 1024 the 44 streamed blocks are 9.7 GB per pass, about 0.5 GB/s
over the run, a tenth of what the SSD reads in large requests. The steps
are bound by the GPU, not by the reads, so keeping more blocks resident
would save little.

The run's own clock (`time.monotonic`, which stops while macOS sleeps)
gave 803 s for the whole process, less than mflux's 815 s for the steps
and the decode alone (wall clock); the longer figure is the one above.

## What did not work first

- **Counting inactive pages as free.** psutil's "available" includes
  them; macOS reclaims them only by compressing or swapping. Counted
  that way the budget was 7.0 GB, 34 blocks stayed resident at
  1024 x 1024, and the first step reached critical pressure after 97 s.
  Free pages plus the file cache, as flowllm's planner counts them, is
  what the module uses now.
- **Keeping the transformer through the decode.** With 27 blocks still
  resident, the VAE decode reached critical pressure right after the
  last step at 512 x 512. The after-loop callback fixed it.
- **A 3.5 GB reserve at 1024 x 1024.** The activations of a 4096-token
  image need more room; 6 GB worked.
