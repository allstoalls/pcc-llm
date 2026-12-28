"""Independent NumPy and gguf-py reference for short local Muse prompts.

Read all layers once in bounded row tiles. This tool never fetches a model.
The normal inference package does not import these reference dependencies.
"""

import argparse
import json

from pcc_llm.muse import MuseLayout
from pcc_llm.packs import open_pack


def passage(metadata):
    """Pinned bilingual passage for the 100-position IQ2_S comparison."""
    from pcc_llm.muse_tokenizer import MuseTokenizer

    text = (
        "The capital of France is Paris. The first five primes are 2, 3, 5, 7 and 11.\n"
        "下面是一个 Python 函数，返回给定列表中所有偶数的平方。\n\n"
        "def even_squares(values):\n    return [v * v for v in values if v % 2 == 0]\n\n"
        "输入 [1, 2, 3, 4]，输出 [4, 16]。\n"
        "A concise explanation of what the function returns and why the result"
    )
    ids = MuseTokenizer(metadata).encode(text)
    if len(ids) != 101 or ids[-1] != 1289:
        raise ValueError("unexpected tokenization for the Muse reference passage")
    return ids[:-1]


def reference(pack, tokens):
    import gguf
    import numpy as np

    c = MuseLayout(pack)
    length = len(tokens)
    if not 1 <= length <= min(128, c.context):
        raise ValueError("reference needs 1..128 tokens")
    if any(not 0 <= x < c.vocab for x in tokens):
        raise ValueError("invalid token")

    def decode(data, fmt):
        # gguf-py 0.19 does not have Strata's type 42.
        if fmt == "Q2_0":
            blocks = np.frombuffer(data, dtype=[("scale", "<f2"), ("bits", "u1", 16)])
            codes = (blocks["bits"][:, :, None] >> np.arange(0, 8, 2)) & 3
            return ((codes.reshape(-1, 64)-1) * blocks["scale"][:, None]).astype(np.float32)
        raw = np.frombuffer(data, dtype=np.uint8)
        return gguf.quants.dequantize(raw, gguf.GGMLQuantizationType[fmt])

    def norm(a, name=None, eps=c.eps):
        out = a / np.sqrt(np.mean(a*a, axis=-1, keepdims=True) + eps)
        if name:
            tensor = c.tensors[name]
            out *= decode(pack.read(tensor.span), tensor.encoding).reshape(-1)
        return out

    def project(a, name):
        tensor = c.tensors[name]
        rows, cols = tensor.shape
        stride = tensor.span.size // rows
        tile = max(1, (2 << 20) // cols)
        out = np.empty((length, rows), dtype=np.float32)
        for start in range(0, rows, tile):
            n = min(rows-start, tile)
            raw = pack.read(tensor.span.slice(start*stride, n*stride))
            out[:, start:start+n] = a @ decode(raw, tensor.encoding).reshape(n, cols).T
        return out

    def sigmoid(a):
        return np.exp(-np.logaddexp(0.0, -a))

    def rotate(a):
        phase = np.arange(length)[:, None, None] / c.base**(np.arange(0, c.size, 2)/c.size)
        sine, cosine = np.sin(phase), np.cos(phase)
        real, imag = a[..., ::2], a[..., 1::2]
        return np.stack((real*cosine-imag*sine, real*sine+imag*cosine), axis=-1).reshape(a.shape).astype(np.float32)

    raw = b"".join(pack.read_row("token_embd.weight", t) for t in tokens)
    x = norm(decode(raw, c.tensors["token_embd"].encoding).reshape(length, c.width))
    distance = np.arange(length)[:, None] - np.arange(length)[None, :]
    for i, local in enumerate(c.local):
        prefix = f"blk.{i}."
        z = norm(x, prefix+"attn_norm")
        q = norm(project(z, prefix+"attn_q").reshape(length, c.heads, c.size), prefix+"attn_q_norm")
        k = norm(project(z, prefix+"attn_k").reshape(length, c.kv, c.size), prefix+"attn_k_norm")
        v = project(z, prefix+"attn_v").reshape(length, c.kv, c.size)
        if local:
            q, k = rotate(q), rotate(k)
        k = np.repeat(k, c.heads // c.kv, axis=1)
        v = np.repeat(v, c.heads // c.kv, axis=1)
        scores = np.einsum("ihd,jhd->hij", q, k) / c.size**0.5
        scores[:, (distance < 0) | (distance >= (c.window if local else length))] = -np.inf
        weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
        y = np.einsum("hij,jhd->ihd", weights, v).reshape(length, -1)
        y *= sigmoid(project(z, prefix+"attn_gate"))
        x += norm(project(y, prefix+"attn_output"), prefix+"post_attention_norm", 1e-8)
        z = norm(x, prefix+"ffn_norm")
        g = project(z, prefix+"ffn_gate")
        activation = g * sigmoid(g) * project(z, prefix+"ffn_up")
        x += norm(project(activation, prefix+"ffn_down"), prefix+"post_ffw_norm", 1e-8)
    logits = project(norm(x, "output_norm"), "output") * c.scale
    if c.cap:
        logits = c.cap * np.tanh(logits/c.cap)
    if not np.isfinite(logits).all():
        raise ArithmeticError("nonfinite reference logits")
    return logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tokens", type=int, nargs="+")
    source.add_argument("--passage", action="store_true", help="use the pinned 100-position text")
    args = parser.parse_args()
    with open_pack(args.model) as pack:
        tokens = passage(pack.metadata) if args.passage else args.tokens
        logits = reference(pack, tokens)
        descriptor = {"tokens": tokens, "model_bytes": pack.sources[0].size,
                      "vocab": logits.shape[1], "layers": pack.metadata["muse-glimmer.block_count"]}
        with open(args.output, "xb") as target:
            target.write(json.dumps(descriptor).encode() + b"\n")
            target.write(logits.astype("<f4").tobytes())


if __name__ == "__main__":
    main()
