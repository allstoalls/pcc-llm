"""Check a local DeepSeek-Coder config and weight index without loading weights."""

import os
import sys

from pcc_llm.deepseek_coder import load_config, read_layout


def inspect_checkpoint(config_path: str, model_path: str) -> str:
    config = load_config(config_path)
    with open(model_path, "rb") as src:
        size = os.fstat(src.fileno()).st_size
        layout = read_layout(src, size, config)
    groups = layout.groups.values()
    count = sum(len(group) for group in groups)
    parameters = sum(entry.count for group in groups for entry in group)
    c = config.geometry
    return (f"{c.n_layers} layers, width {c.dim}, {c.n_heads} heads, {c.seq_len} positions\n"
            f"{count} BF16 tensors, {parameters} parameters, {size} file bytes")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("expected config.json and model.safetensors paths")
    print(inspect_checkpoint(sys.argv[1], sys.argv[2]))
