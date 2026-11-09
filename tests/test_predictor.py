import torch

from flowllm.engine import FlowLLM
from flowllm.predictor import fit_predictor
from flowllm.prepare import prepare

from .helpers import save_tiny_qwen


def _sparse_model(tmp_path):
    source = tmp_path / "hf"
    save_tiny_qwen(source, intermediate=64)
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=torch.float32)
    with torch.no_grad():
        for layer in model.model.layers:
            layer.mlp.gate_proj.weight.zero_()
            layer.mlp.gate_proj.weight[:4].fill_(0.8)
    model.save_pretrained(source)
    prepared = tmp_path / "flow"
    prepare(source, prepared, storage_dtype=torch.float32)
    fit_predictor(prepared, bundle_size=8, epochs=8, max_tokens=16)
    return prepared


def test_full_budget_matches_the_dense_path(tmp_path):
    prepared = _sparse_model(tmp_path)
    dense = FlowLLM(prepared, dtype="float32", predictor=False, attn_implementation="eager")
    sparse = FlowLLM(
        prepared,
        dtype="float32",
        predictor=True,
        predict_budget=1.0,
        measure_sparsity=True,
        attn_implementation="eager",
    )
    ids = torch.tensor([[3, 4, 5, 6, 7]])
    left = dense.generate(input_ids=ids, max_new_tokens=3, temperature=0.0)
    right = sparse.generate(input_ids=ids, max_new_tokens=3, temperature=0.0)
    assert left.sequences == right.sequences
    assert sparse.stats.mlp_cosine
    assert min(sparse.stats.mlp_cosine) > 0.999
    dense.close()
    sparse.close()


def test_low_budget_keeps_the_neurons_that_matter(tmp_path):
    prepared = _sparse_model(tmp_path)
    dense = FlowLLM(prepared, dtype="float32", predictor=False, attn_implementation="eager")
    sparse = FlowLLM(
        prepared,
        dtype="float32",
        predictor=True,
        predict_budget=0.25,
        measure_sparsity=True,
        attn_implementation="eager",
    )
    ids = torch.tensor([[3, 4, 5, 6, 7]])
    with torch.no_grad():
        full = dense.model(input_ids=ids).logits
        # The sparse engine's forward goes through the patched MLP.
        partial = sparse.model(input_ids=ids).logits
    cosine = torch.nn.functional.cosine_similarity(full.float().reshape(1, -1), partial.float().reshape(1, -1))
    fraction = sum(sparse.stats.neuron_fraction) / len(sparse.stats.neuron_fraction)
    assert fraction <= 0.30
    assert float(cosine) > 0.98
    assert min(sparse.stats.mlp_cosine) > 0.98
    dense.close()
    sparse.close()


def test_disk_bundles_match_the_resident_sparse_path(tmp_path):
    prepared = _sparse_model(tmp_path)
    resident = FlowLLM(
        prepared,
        dtype="float32",
        predictor=True,
        predict_budget=0.25,
        attn_implementation="eager",
    )
    streamed = FlowLLM(
        prepared,
        dtype="float32",
        predictor=True,
        predict_budget=0.25,
        max_ram_bytes=0,
        max_vram_bytes=0,
        attn_implementation="eager",
    )
    ids = torch.tensor([[3, 4, 5, 6]])
    left = resident.generate(input_ids=ids, max_new_tokens=2, temperature=0.0)
    right = streamed.generate(input_ids=ids, max_new_tokens=2, temperature=0.0)
    assert left.sequences == right.sequences
    assert streamed.plan.placement("layer_000") == "disk"
    assert streamed.stats.bundle_reads > 0
    resident.close()
    streamed.close()
