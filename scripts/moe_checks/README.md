# Checks on the 30B MoE comparison

The scripts behind "Three checks before calling it a result" in
[docs/moe-experts.md](../../docs/moe-experts.md). They need the MLX model
(`mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit`), `llama-completion` on the
PATH and the GGUF files from `unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF`
(Q4_K_M and Q4_0). Run each under the guard, which stops it at critical
memory pressure or 3 GB of new swap:

```bash
python scripts/moe_checks/guard.py ngl -- python scripts/moe_checks/llama_rows.py <Q4_K_M.gguf> 0 8 16 24 32
python scripts/moe_checks/guard.py flow -- python scripts/moe_checks/flow_row.py
python scripts/moe_checks/guard.py q40 -- python scripts/moe_checks/llama_rows.py <Q4_0.gguf> 0
python scripts/moe_checks/guard.py sus-flow -- python scripts/moe_checks/sustained.py flowllm
python scripts/moe_checks/guard.py sus-llama -- python scripts/moe_checks/sustained.py llama <Q4_0.gguf> 0
```

Each prints JSON; the numbers in `docs/progress/moe_checks.json` were copied
from that output.
