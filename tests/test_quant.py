import torch

from flowllm.quant import dequantize_tensor, quantize_tensor


def test_int8_roundtrip_error_is_half_a_bin():
    torch.manual_seed(0)
    weight = torch.randn(16, 32)
    packed, scale, meta = quantize_tensor(weight, "int8")
    restored = dequantize_tensor(packed, scale, meta)
    step = scale.float().max()
    assert restored.shape == weight.shape
    assert (weight - restored).abs().max() <= float(step) * 0.51


def test_int4_roundtrip_handles_odd_columns():
    torch.manual_seed(1)
    weight = torch.randn(8, 7)
    packed, scale, meta = quantize_tensor(weight, "int4")
    assert packed.dtype == torch.uint8
    assert packed.shape[-1] == 4  # 7 columns padded to 8, packed 2:1
    restored = dequantize_tensor(packed, scale, meta)
    assert restored.shape == weight.shape
    step = scale.float().max()
    assert (weight - restored).abs().max() <= float(step) * 0.51


def test_packed_gemv_matches_dequantized_matmul():
    from flowllm.qlinear import int_linear

    torch.manual_seed(0)
    weight = torch.randn(64, 32)
    packed, scale, meta = quantize_tensor(weight, "int4")
    x = torch.randn(2, 32)
    got = int_linear(x, packed, scale, meta)
    ref = torch.nn.functional.linear(x, dequantize_tensor(packed, scale, meta))
    assert torch.allclose(got.float(), ref.float(), atol=1e-4, rtol=1e-4)


def test_int8_row_slice_matches_the_full_matrix():
    weight = torch.linspace(-3, 3, 40).reshape(10, 4)
    packed, scale, meta = quantize_tensor(weight, "int8")
    full = dequantize_tensor(packed, scale, meta)
    part = dequantize_tensor(packed[2:6], scale[2:6], meta)
    assert torch.allclose(part, full[2:6])
