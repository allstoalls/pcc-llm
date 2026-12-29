"""Small deterministic model images for the host and Metal acceptance tests."""

import random
import struct
from itertools import pairwise


def string(value):
    wire = value.encode()
    return struct.pack("<Q", len(wire)) + wire


def gguf(metadata, tensors):
    buf = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))
    for key, value in metadata.items():
        buf += string(key)
        if isinstance(value, str):
            buf += struct.pack("<I", 8) + string(value)
        elif isinstance(value, list):
            if value and isinstance(value[0], str):
                buf += struct.pack("<IIQ", 9, 8, len(value))
                for entry in value:
                    buf += string(entry)
            elif value and type(value[0]) is int:
                buf += struct.pack("<IIQ", 9, 5, len(value))
                buf += struct.pack(f"<{len(value)}i", *value)
            else:
                buf += struct.pack("<IIQ", 9, 7, len(value)) + bytes(value)
        elif isinstance(value, float):
            buf += struct.pack("<If", 6, value)
        else:
            buf += struct.pack("<II", 4, value)
    payload = bytearray()
    for name, shape, code, raw in tensors:
        payload += bytes(-len(payload) % 32)
        buf += string(name) + struct.pack("<I", len(shape))
        buf += struct.pack(f"<{len(shape)}QIQ", *reversed(shape), code, len(payload))
        payload += raw
    if tensors:
        buf += bytes(-len(buf) % 32)
    return bytes(buf + payload)


def packed_block(rng, code):
    def scale(x):
        return struct.pack("<e", x)

    if code == 0:
        return struct.pack("<256f", *(rng.uniform(-0.05, 0.05) for _ in range(256)))
    if code == 1:
        return struct.pack("<256e", *(rng.uniform(-0.05, 0.05) for _ in range(256)))
    if code == 30:
        return b"".join(struct.pack("<f", rng.uniform(-0.05, 0.05))[2:] for _ in range(256))
    if code in (2, 3, 6, 7, 8, 20, 42):
        shift = scale(-0.035) if code in (3, 7) else b""
        n = {2: 16, 3: 16, 6: 20, 7: 20, 8: 32, 20: 16, 42: 16}[code]
        d = 0.0004 if code in (8, 20) else 0.004
        return b"".join(scale(d) + shift + rng.randbytes(n)
                        for _ in range(4 if code == 42 else 8))
    if code == 10:
        return rng.randbytes(80) + scale(0.001) + scale(0.002)
    if code == 11:
        return rng.randbytes(108) + scale(0.0005)
    if code in (12, 13):
        return scale(0.00008) + scale(0.0006) + rng.randbytes(140 if code == 12 else 172)
    if code == 14:
        return rng.randbytes(208) + scale(0.000015)
    if code in (16, 17, 18, 19, 21, 22):
        n = {16: 64, 17: 72, 18: 96, 19: 48, 21: 108, 22: 80}[code]
        return scale(0.0002) + rng.randbytes(n)
    if code == 40:
        return b"".join(bytes(rng.randrange(1, 20) for _ in range(4)) + rng.randbytes(32)
                        for _ in range(4))
    if code == 29:
        bits = int.from_bytes(scale(0.003), "little")
        scales = [rng.randrange(4096) + (((bits >> (4*i)) & 15) << 12) for i in range(4)]
        return rng.randbytes(48) + struct.pack("<4H", *scales)
    if code == 23:
        return scale(0.00002) + rng.randbytes(134)
    raise ValueError(code)


def muse_image(layers=2, head_size=64, *, paired_kv=False, context=8, window=2, width=256):
    if width <= 0 or width % 256:
        raise ValueError("fixture width must contain whole 256-value blocks")
    meta = {
        "general.architecture": "muse-glimmer",
        "muse-glimmer.block_count": layers, "muse-glimmer.context_length": context,
        "muse-glimmer.embedding_length": width, "muse-glimmer.feed_forward_length": width,
        "muse-glimmer.attention.head_count": width // head_size,
        "muse-glimmer.attention.head_count_kv": 128 // head_size,
        "muse-glimmer.attention.key_length": head_size, "muse-glimmer.attention.value_length": head_size,
        "muse-glimmer.attention.sliding_window_pattern": [i % 2 == 0 for i in range(layers)],
        "muse-glimmer.attention.sliding_window": window, "muse-glimmer.rope.freq_base": 500000.0,
        "muse-glimmer.attention.layer_norm_rms_epsilon": 1e-6,
        "muse-glimmer.final_logit_softcapping": 20.0, "muse-glimmer.logit_scale": 0.2,
    }
    rng = random.Random(1214)
    tensors = []

    def weight(name, rows, code):
        data = b"".join(packed_block(rng, code) for _ in range(rows * (width // 256)))
        tensors.append((name + ".weight", (rows, width), code, data))

    def norm(name, n):
        tensors.append((name + ".weight", (n,), 0, struct.pack("<f", 1.0) * n))

    weight("token_embd", 11, 30)
    weight("output", 11, 12)
    norm("output_norm", width)
    # Exercise different packed paths in the same model and GPU run.
    types = ((12, 8, 14, 13, 42, 12, 10, 11), (2, 3, 6, 7, 20, 23, 1, 30),
             (17, 16, 18, 19, 21, 22, 29, 40))
    for layer in range(layers):
        prefix = f"blk.{layer}."
        for name in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
            norm(prefix + name, width)
        for name in ("attn_q_norm", "attn_k_norm"):
            norm(prefix + name, head_size)
        names = ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output",
                 "ffn_gate", "ffn_up", "ffn_down")
        for name, code in zip(names, types[layer % len(types)]):
            if paired_kv:
                # A full-width BF16 query makes the overlap large enough
                # to bind both Q8_0 projections in the tiny fixture.
                code = {"attn_q": 30, "attn_k": 8, "attn_v": 8}.get(name, code)
            weight(prefix + name, 128 if name in ("attn_k", "attn_v") else width, code)
    return gguf(meta, tensors)


def moe_image():
    rng = random.Random(42)
    tensors = []
    for name, code in (("gate", 12), ("up", 12), ("down", 14)):
        data = b"".join(packed_block(rng, code) for _ in range(3 * 256))
        tensors.append((f"blk.0.ffn_{name}_exps.weight", (3, 256, 256), code, data))
    for name in ("gate", "up", "down"):
        data = b"".join(packed_block(rng, 8) for _ in range(256))
        tensors.append((f"blk.0.ffn_{name}_shexp.weight", (256, 256), 8, data))
    tensors.append(("blk.0.ffn_gate_inp.weight", (3, 256), 0, bytes(3 * 256 * 4)))
    tensors.append(("blk.0.ffn_gate_inp_shexp.weight", (256,), 0, bytes(256 * 4)))
    return gguf({"general.architecture": "qwen35moe", "qwen35moe.expert_used_count": 2}, tensors)


def muse_chat_image(metadata):
    """A synthetic one-layer transition test using the user's real text metadata.

    Only a few embedding and output rows are populated. The transition from
    assistant through the public recipient to a fixed answer tests framing
    and stopping. It has no learned language capability.
    """
    from pcc_llm.muse_chat import MuseChat

    tok = MuseChat(metadata).tokenizer
    meta = {k: v for k, v in metadata.items() if k.startswith("tokenizer.")}
    dim = 16
    vocab = tok.vocab_size
    meta.update({
        "general.architecture": "muse-glimmer",
        "muse-glimmer.block_count": 1, "muse-glimmer.context_length": 1024,
        "muse-glimmer.embedding_length": dim, "muse-glimmer.feed_forward_length": dim,
        "muse-glimmer.attention.head_count": 2, "muse-glimmer.attention.head_count_kv": 1,
        "muse-glimmer.attention.key_length": 8, "muse-glimmer.attention.value_length": 8,
        "muse-glimmer.attention.sliding_window_pattern": [True],
        "muse-glimmer.attention.sliding_window": 4, "muse-glimmer.rope.freq_base": 500000.0,
        "muse-glimmer.attention.layer_norm_rms_epsilon": 1e-6,
        "muse-glimmer.final_logit_softcapping": 20.0, "muse-glimmer.logit_scale": 0.2,
    })
    sequence = [tok.encode("<|start|>assistant", bos=False)[-1],
                *tok.encode(" to=user<|message|>好<|eot|>", bos=False)]
    if len(sequence) > dim or len(set(sequence)) != len(sequence):
        raise ValueError("unexpected Muse transition vocabulary")
    embedding = bytearray(vocab * dim * 2)
    output = bytearray(len(embedding))
    for i, (a, b) in enumerate(pairwise(sequence)):
        struct.pack_into("<e", embedding, 2*(a*dim+i), 1)
        struct.pack_into("<e", output, 2*(b*dim+i), 1)
    tensors = [("token_embd.weight", (vocab, dim), 1, embedding),
               ("output.weight", (vocab, dim), 1, output)]
    for name in ("output_norm", "blk.0.attn_norm", "blk.0.post_attention_norm",
                 "blk.0.ffn_norm", "blk.0.post_ffw_norm", "blk.0.attn_q_norm", "blk.0.attn_k_norm"):
        size = 8 if name in ("blk.0.attn_q_norm", "blk.0.attn_k_norm") else dim
        tensors.append((name + ".weight", (size,), 0, struct.pack("<f", 1) * size))
    for name in ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output",
                 "ffn_gate", "ffn_up", "ffn_down"):
        rows = 8 if name in ("attn_k", "attn_v") else dim
        tensors.append((f"blk.0.{name}.weight", (rows, dim), 1, bytes(rows*dim*2)))
    return gguf(meta, tensors)
