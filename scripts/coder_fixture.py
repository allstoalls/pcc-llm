"""A deterministic BF16 checkpoint shared by the host and device gates."""

import json
import math
import random
import struct

TINY = dict(
    architectures=["LlamaForCausalLM"], model_type="llama", torch_dtype="bfloat16",
    hidden_act="silu", tie_word_embeddings=False, hidden_size=8, intermediate_size=13,
    num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
    vocab_size=17, max_position_embeddings=16, bos_token_id=15, eos_token_id=16,
    rms_norm_eps=1e-6, rope_theta=100000, rope_scaling={"type": "linear", "factor": 4.0},
)


def tiny_checkpoint(tmp_path, change=None, *, text_vocab=None):
    """Write little-endian BF16 values exactly representable in the reference."""
    config = tmp_path / "config.json"
    settings = dict(TINY)
    if text_vocab is not None:
        settings.update(text_vocab)
    config.write_text(json.dumps(settings))
    size = settings["vocab_size"]
    shapes = {"model.embed_tokens": [size, 8], "model.norm": [8], "lm_head": [size, 8]}
    for layer in range(2):
        base = f"model.layers.{layer}."
        shapes[base + "input_layernorm"] = shapes[base + "post_attention_layernorm"] = [8]
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            shapes[base + "self_attn." + name] = [8, 8]
        shapes[base + "mlp.gate_proj"] = shapes[base + "mlp.up_proj"] = [13, 8]
        shapes[base + "mlp.down_proj"] = [8, 13]
    rng = random.Random(237)
    weights, header = {}, {"__metadata__": {"format": "pt"}}
    payload = bytearray()
    for name in sorted(shapes, reverse=True):
        shape = shapes[name]
        start = len(payload)
        if len(shape) == 1:
            values = [rng.randint(48, 80) / 64 for _ in range(shape[0])]
        else:
            values = [rng.randint(-32, 32) / 64 for _ in range(math.prod(shape))]
        weights[name] = values
        for value in values:
            payload.extend(struct.pack("<f", value)[2:])
        header[name + ".weight"] = dict(dtype="BF16", shape=shape, data_offsets=[start, len(payload)])
    if change is not None:
        change(header)
    data = json.dumps(header, sort_keys=True).encode()
    data += b" " * (-len(data) % 8)
    path = tmp_path / "model.safetensors"
    path.write_bytes(struct.pack("<Q", len(data)) + data + payload)
    return str(config), str(path), weights
