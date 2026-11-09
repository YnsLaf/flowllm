"""End-to-end check on Qwen2.5-0.5B-Instruct. Marked so the unit suite stays offline."""

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from flowllm.engine import FlowLLM
from flowllm.prepare import prepare

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.mark.integration
def test_qwen_0_5b_greedy_matches_transformers(tmp_path):
    prepared = tmp_path / "qwen"
    prepare(MODEL, prepared, storage_dtype=torch.float16)
    prompt = "Say hello in one word."
    tokenizer = AutoTokenizer.from_pretrained(prepared)
    ids = tokenizer(prompt, return_tensors="pt").input_ids

    reference = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, attn_implementation="eager"
    )
    reference.eval()
    with torch.no_grad():
        expected = reference.generate(
            ids,
            max_new_tokens=8,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )[0].tolist()
    del reference

    engine = FlowLLM(prepared, dtype="float16", prefetch=True, attn_implementation="eager")
    generated = engine.generate(input_ids=ids, max_new_tokens=8, temperature=0.0)
    engine.close()
    assert generated.sequences == expected
    assert generated.new_tokens >= 1
    assert generated.text.strip()
