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
    step = scale[..., 0].float().max()
    assert (weight - restored).abs().max() <= float(step) * 0.51 + 1e-3


def test_packed_gemv_matches_dequantized_matmul():
    from flowllm.qlinear import int_linear

    torch.manual_seed(0)
    weight = torch.randn(64, 160)
    packed, scale, meta = quantize_tensor(weight, "int4")
    assert meta["group"] == 128 and meta["zero"] is True
    x = torch.randn(2, 160)
    got = int_linear(x, packed, scale, meta)
    ref = torch.nn.functional.linear(x, dequantize_tensor(packed, scale, meta))
    assert torch.allclose(got.float(), ref.float(), atol=1e-3, rtol=1e-3)


def test_int8_gemv_and_python_reference_match():
    from flowllm.qlinear import int_linear
    from flowllm.quant import reference_gemv

    torch.manual_seed(1)
    weight = torch.randn(32, 40)
    packed, scale, meta = quantize_tensor(weight, "int8")
    x = torch.randn(1, 40)
    native = int_linear(x, packed, scale, meta)
    python = reference_gemv(x, packed, scale, meta)
    ref = torch.nn.functional.linear(x, dequantize_tensor(packed, scale, meta))
    assert torch.allclose(native.float(), ref.float(), atol=1e-3, rtol=1e-3)
    assert torch.allclose(python.float(), ref.float(), atol=1e-4, rtol=1e-4)


def test_metal_shader_uses_the_grouped_formula():
    from flowllm.mps_gemv import shader_source

    source = shader_source()
    assert "scale[slot] * dot + zero[slot] * sum" in source
    assert "int8_gemv" in source


def test_gptq_beats_plain_rounding_on_a_skewed_matrix():
    from flowllm.quant import quantize_gptq

    torch.manual_seed(2)
    weight = torch.randn(48, 128)
    weight[:, 0] *= 20
    activations = torch.randn(64, 128)
    activations[:, 0] *= 0.05
    plain, plain_scale, plain_meta = quantize_tensor(weight, "int4")
    packed, scale, meta = quantize_gptq(weight, activations)
    plain_w = dequantize_tensor(plain, plain_scale, plain_meta)
    gptq_w = dequantize_tensor(packed, scale, meta)
    target = activations @ weight.T
    plain_err = (activations @ plain_w.float().T - target).pow(2).mean()
    gptq_err = (activations @ gptq_w.float().T - target).pow(2).mean()
    assert meta["gptq"] is True
    assert float(gptq_err) < float(plain_err)


def test_int8_row_slice_matches_the_full_matrix():
    weight = torch.linspace(-3, 3, 40).reshape(10, 4)
    packed, scale, meta = quantize_tensor(weight, "int8")
    full = dequantize_tensor(packed, scale, meta)
    part = dequantize_tensor(packed[2:6], scale[2:6], meta)
    assert torch.allclose(part, full[2:6])
