"""Check a local DeepSeek-Coder config and weight index without loading weights."""

import sys
from typing import Optional

from pcc_llm.deepseek_coder import plan_checkpoint


def inspect_checkpoint(config_path: str, model_path: str, window: Optional[int] = None) -> str:
    layout, plan = plan_checkpoint(config_path, model_path, window)
    config = layout.config
    groups = layout.groups.values()
    count = sum(len(group) for group in groups)
    parameters = sum(entry.count for group in groups for entry in group)
    c = config.geometry
    return (f"{c.n_layers} layers, width {c.dim}, {c.n_heads} heads, {c.seq_len} positions\n"
            f"{count} BF16 tensors, {parameters} parameters, {plan.file_bytes} file bytes\n"
            f"{plan.kv_bytes} KV bytes, {plan.rope_bytes} RoPE bytes, {plan.scratch_bytes} scratch bytes\n"
            f"{plan.total_bytes} bytes in the file and device tensors")


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise ValueError("expected config.json and model.safetensors paths and an optional window")
    print(inspect_checkpoint(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) == 4 else None))
