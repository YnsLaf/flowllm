"""Keep a quantized embedding table packed.

The table is the largest single resident tensor in a small model. Dequantizing
it once would erase most of the memory win of int4. Lookup and the tied
output projection only touch the rows they need.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .qlinear import int_linear
from .quant import dequantize_tensor


class PackedEmbedding(nn.Module):
    """Drop-in for ``embed_tokens`` when the matrix is stored as int4 or int8."""

    def __init__(self, packed, scale, meta: dict, compute_dtype: torch.dtype, padding_idx: int | None = None):
        super().__init__()
        # A real 1-element parameter so ``module.device`` is a CPU/GPU, not meta.
        self.weight = nn.Parameter(torch.zeros(1, dtype=compute_dtype), requires_grad=False)
        self.register_buffer("packed", packed.contiguous())
        self.register_buffer("scale", scale.contiguous())
        self.meta = dict(meta)
        self.compute_dtype = compute_dtype
        self.padding_idx = padding_idx
        self.vocab, self.hidden = (int(meta["shape"][0]), int(meta["shape"][1]))
        self.chunk = 4096

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        flat = input_ids.reshape(-1).to(device=self.packed.device)
        values = dequantize_tensor(
            self.packed.index_select(0, flat),
            self.scale.index_select(0, flat),
            self.meta,
            dtype=self.compute_dtype,
        )
        if self.padding_idx is not None:
            values = values.clone()
            values[flat == self.padding_idx] = 0
        return values.view(*input_ids.shape, self.hidden)

    def project(self, hidden: torch.Tensor) -> torch.Tensor:
        """Tied ``lm_head``. The mode was chosen at load against MPS matmul."""
        mode = getattr(self, "gemv_mode", "shader")
        expanded = getattr(self, "expanded", None)
        if mode == "expand" and expanded is not None:
            return F.linear(hidden.to(dtype=expanded.dtype), expanded)
        return int_linear(hidden, self.packed, self.scale, self.meta, mode=mode)


class PackedLMHead(nn.Module):
    def __init__(self, embed: PackedEmbedding):
        super().__init__()
        self.embed = embed
        # Same object as the embedding anchor, so nothing allocates a second copy.
        self.weight = embed.weight

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.embed.project(hidden)
