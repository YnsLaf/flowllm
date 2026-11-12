"""Generate images with a diffusion model larger than memory: Qwen-Image 20B on 16 GB.

mflux builds Qwen-Image without reading any weights; they load the first
time they are used and then stay. On a 16 GB Mac that fails within seconds:
the text encoder alone is 14 GB (16-bit), the image transformer 13.3 GB
(4-bit). This module streams both the way flowllm streams a language model:

1. Text encoder (28 layers): every layer is read from the SSD past the page
   cache, a few ahead of the GPU, into a fixed set of buffers; the prompt
   and the empty negative prompt are encoded; then all of it is dropped.
2. Image transformer (60 blocks): the first blocks that fit stay resident,
   the others are read again for each of the two passes of every step.
3. VAE: decoded in tiles.

mflux needs transformers 5 and flowllm needs transformers 4, so this runs
in mflux's own environment (`uv tool install mflux`), as a script:

    <mflux python> flowllm/backends/image_stream.py --model <folder> --prompt "..." --out image.png

It loads flowllm's mlx_stream.py by path, which needs only MLX, so the
flowllm package (and its torch engine) is never imported there.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    # Run as a file, this folder comes first on sys.path, and flowllm's own
    # backends/mlx.py would stand in for the mlx package.
    _here = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != _here]

TRANSFORMER = "transformer_blocks."
TEXT_LAYERS = "encoder.layers."
# Left to macOS, the activations, MLX's cache and the read buffers.
RESERVE_BYTES = int(3.5 * 1024**3)


def _mlx_stream():
    """flowllm/backends/mlx_stream.py, without importing the flowllm package."""
    name = "flowllm_mlx_stream"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("mlx_stream.py"))
    module = importlib.util.module_from_spec(spec)
    # Registered first: its dataclasses look their module up while it loads.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def available_bytes() -> int:
    """Free memory, counting what macOS gives back: inactive pages, or the file cache.

    mflux's environment has no psutil, so this reads vm_stat (the larger of
    free + inactive, which is psutil's figure, and free + file-backed, as
    flowllm's planner counts it), or sysconf off macOS.
    """
    if sys.platform != "darwin":
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    text = subprocess.check_output(["vm_stat"], text=True, timeout=2)
    page = int(re.search(r"page size of (\d+)", text).group(1))

    def pages(*labels: str) -> int:
        return sum(int(m.group(1)) for label in labels if (m := re.search(rf"^{re.escape(label)}:\s+(\d+)", text, re.M)))

    return page * max(pages("Pages free", "Pages inactive"), pages("Pages free", "File-backed pages"))


def stream_blocks(blocks: list, index: dict, prefix: str, keep: int, depth: int = 3, workers: int = 2):
    """Stream ``blocks[keep:]`` from the files in ``index``; returns the prefetcher, or None.

    ``blocks`` must be the model's own list, still unevaluated, so the
    streamed blocks' lazy weights are dropped before anything reads them.
    """
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    ms = _mlx_stream()
    streamed = list(range(keep, len(blocks)))
    if not streamed:
        return None
    placeholders = {}
    for number in streamed:
        flat = tree_flatten(blocks[number].parameters())
        placeholder = tree_unflatten([(name, mx.zeros((1,), dtype=value.dtype)) for name, value in flat])
        blocks[number].update(placeholder)
        placeholders[number] = placeholder
    prefetcher = ms.LayerPrefetcher(index, streamed, depth=depth, workers=workers, prefix=prefix)
    for number in streamed:
        blocks[number] = ms.StreamedBlock(blocks[number], number, f"{prefix}{number}.", prefetcher, placeholders[number])
    prefetcher.schedule_after(streamed[-1])
    return prefetcher


def generate(
    model_dir: str | Path,
    prompt: str,
    out: str | Path,
    *,
    seed: int = 42,
    width: int = 1024,
    height: int = 1024,
    steps: int = 20,
    guidance: float = 4.0,
    negative: str | None = None,
    reserve_bytes: int = RESERVE_BYTES,
    vae_tile: int = 512,
    report=print,
) -> dict:
    """One image. Returns the timings and what stayed in memory."""
    import mlx.core as mx

    from mflux.models.qwen.model.qwen_text_encoder.qwen_prompt_encoder import QwenPromptEncoder
    from mflux.models.qwen.variants.txt2img.qwen_image import QwenImage

    ms = _mlx_stream()
    model_dir = Path(model_dir)
    started = time.perf_counter()
    model = QwenImage(model_path=str(model_dir))
    text_index = ms.read_index(model_dir / "text_encoder", "*.safetensors")
    image_index = ms.read_index(model_dir / "transformer", "*.safetensors")

    # 1. The prompt, through a fully streamed text encoder, which is then dropped.
    layers = model.text_encoder.encoder.layers
    text_reader = stream_blocks(layers, text_index, TEXT_LAYERS, keep=0, depth=3, workers=2)
    encode_started = time.perf_counter()
    encoded = QwenPromptEncoder.encode_prompt(
        prompt=prompt,
        negative_prompt=negative,
        prompt_cache=model.prompt_cache,
        qwen_tokenizer=model.tokenizers["qwen"],
        qwen_text_encoder=model.text_encoder,
    )
    mx.eval(encoded)
    encode_seconds = time.perf_counter() - encode_started
    text_read = text_reader.bytes_read
    text_reader.close()
    del text_reader, layers, encoded
    # generate_image finds the prompt in model.prompt_cache and never calls it again.
    model.text_encoder = None
    gc.collect()
    mx.clear_cache()
    report(f"prompt encoded in {encode_seconds:.1f} s, {text_read / 1e9:.1f} GB read")

    # 2. The transformer: what fits stays, the rest streams.
    count = len(model.transformer.transformer_blocks)
    budget = max(0, available_bytes() - reserve_bytes)
    keep = ms.resident_layers(image_index, count, budget, TRANSFORMER)
    report(f"transformer: {keep} of {count} blocks in memory, {count - keep} streamed (budget {budget / 2**30:.1f} GB)")
    # The VAE decode needs room the resident blocks hold: drop the
    # transformer as soon as the last step is done, as mflux's --low-ram does.
    # Only the callback holds the reader, so dropping it frees the buffers.
    release = ReleaseTransformer(
        model, stream_blocks(model.transformer.transformer_blocks, image_index, TRANSFORMER, keep=keep, depth=3, workers=2)
    )
    model.callbacks.register(release)

    # 3. A tiled VAE decode, as mflux's --vae-tiling sets it.
    from mflux.models.common.vae.tiling_config import TilingConfig

    model.tiling_config = TilingConfig(vae_decode_tile_size=vae_tile)

    image = model.generate_image(
        seed=seed, prompt=prompt, num_inference_steps=steps, height=height, width=width,
        guidance=guidance, negative_prompt=negative,
    )
    total = time.perf_counter() - started
    image.save(path=str(out), export_json_metadata=False, overwrite=True)
    return {
        "seconds": round(total, 1),
        "encode_seconds": round(encode_seconds, 1),
        "denoise_seconds": round(float(image.generation_time), 1),
        "steps": steps,
        "width": width,
        "height": height,
        "resident_blocks": keep,
        "streamed_blocks": count - keep,
        "text_encoder_read_gb": round(text_read / 1e9, 1),
        "transformer_read_gb": round(release.bytes_read / 1e9, 1),
        "peak_mlx_gb": round(mx.get_peak_memory() / 2**30, 2),
        "out": str(out),
    }


class ReleaseTransformer:
    """An mflux after-loop callback: frees the transformer and its read buffers before the VAE decode."""

    def __init__(self, model, reader):
        self.model = model
        self.reader = reader
        self.bytes_read = 0

    def call_after_loop(self, seed, prompt, latents, config) -> None:
        import mlx.core as mx

        if self.reader is not None:
            self.bytes_read = self.reader.bytes_read
            self.reader.close()
            self.reader = None
        self.model.transformer = None
        gc.collect()
        mx.clear_cache()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Qwen-Image 20B on a Mac with less memory than the model.")
    parser.add_argument("--model", required=True, help="the mflux folder (transformer/, text_encoder/, vae/, tokenizer/)")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=4.0)
    parser.add_argument("--reserve-gb", type=float, default=RESERVE_BYTES / 1024**3)
    args = parser.parse_args(argv)
    result = generate(
        args.model, args.prompt, args.out, seed=args.seed, width=args.width, height=args.height,
        steps=args.steps, guidance=args.guidance, reserve_bytes=int(args.reserve_gb * 1024**3),
        report=lambda line: print(line, flush=True),
    )
    print(json.dumps(result), flush=True)
    sys.stdout.flush()
    # MLX's Metal teardown at exit has aborted before; the result is out.
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
