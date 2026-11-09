"""8-bit KV cache.

Keys and values are stored as int8 with one scale per token per head, and
dequantized only for the attention matmul that is about to run. The stored
cache is about half of fp16. On a 0.5B model the cache is small next to the
weights; the saving shows up on long prompts.
"""

from __future__ import annotations

import torch
from transformers import DynamicCache


def install_int8_cache(cache: DynamicCache, bits: int = 8) -> DynamicCache:
    """Quantize every layer of an existing ``DynamicCache`` as it grows."""
    for layer in cache.layers:
        _wrap(layer, bits=bits)
    return cache


def make_int8_cache(config, bits: int = 8) -> DynamicCache:
    return install_int8_cache(DynamicCache(config=config), bits=bits)


def quantize_kv(states: torch.Tensor, bits: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token symmetric int8 or int4. ``states`` is ``[batch, heads, seq, dim]``."""
    if bits not in (4, 8):
        raise ValueError("KV bits must be 4 or 8.")
    qmax = 127 if bits == 8 else 7
    scale = states.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
    rounded = torch.round(states.detach() / scale).clamp(-qmax, qmax)
    if bits == 8:
        packed = rounded.to(torch.int8)
    else:
        q = rounded.to(torch.int8)
        if q.shape[-1] % 2:
            q = torch.nn.functional.pad(q, (0, 1))
        shifted = (q + 8).to(torch.uint8)
        packed = (shifted[..., 0::2] | (shifted[..., 1::2] << 4)).contiguous()
    return packed, scale.to(dtype=torch.float16)


def dequantize_kv(
    packed: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
    bits: int = 8,
    dim: int | None = None,
) -> torch.Tensor:
    if bits == 4:
        lo = (packed & 0x0F).to(torch.float32)
        hi = ((packed >> 4) & 0x0F).to(torch.float32)
        values = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2) - 8
        if dim is not None:
            values = values[..., :dim]
    else:
        values = packed.float()
    return (values * scale.float()).to(dtype=dtype)


def _wrap(layer, bits: int = 8) -> None:
    original_crop = layer.crop

    def update(key_states, value_states, cache_kwargs=None):
        del cache_kwargs
        kq, ks = quantize_kv(key_states, bits=bits)
        vq, vs = quantize_kv(value_states, bits=bits)
        layer._kv_bits = bits
        layer._kv_dim = key_states.shape[-1]
        if not getattr(layer, "_flow_q", False):
            layer.keys = kq
            layer.values = vq
            layer._k_scale = ks
            layer._v_scale = vs
            layer.is_initialized = True
            layer.dtype = key_states.dtype
            layer.device = key_states.device
            layer._flow_q = True
        else:
            layer.keys = torch.cat((layer.keys, kq), dim=-2)
            layer.values = torch.cat((layer.values, vq), dim=-2)
            layer._k_scale = torch.cat((layer._k_scale, ks), dim=-2)
            layer._v_scale = torch.cat((layer._v_scale, vs), dim=-2)
        window = getattr(layer, "sliding_window", None)
        if window and layer.keys.shape[-2] > window:
            layer.keys = layer.keys[..., -window:, :]
            layer.values = layer.values[..., -window:, :]
            layer._k_scale = layer._k_scale[..., -window:, :]
            layer._v_scale = layer._v_scale[..., -window:, :]
        return (
            dequantize_kv(layer.keys, layer._k_scale, key_states.dtype, bits=bits, dim=layer._kv_dim),
            dequantize_kv(layer.values, layer._v_scale, value_states.dtype, bits=bits, dim=layer._kv_dim),
        )

    def crop(max_length: int) -> None:
        original_crop(max_length)
        if not getattr(layer, "_flow_q", False):
            return
        length = layer.keys.shape[-2]
        layer._k_scale = layer._k_scale[..., :length, :]
        layer._v_scale = layer._v_scale[..., :length, :]

    layer.update = update
    layer.crop = crop
