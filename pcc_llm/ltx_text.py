"""Gemma 3 12B and joint prompt projection for the LTX 2.3 distilled model."""

import math
from array import array

from .media_metal import Model, Scratch, bf16_pack, bits
from .media_transformer import angles, embedding
from .packs import open_pack


def tokenize(meta, prompt):
    """Ranked SentencePiece merges with UTF-8 fallback and no space prefix."""
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2048:
        raise ValueError("expected a short video prompt")
    terms = meta["tokenizer.ggml.tokens"]
    scores = meta["tokenizer.ggml.scores"]
    vocab = {s: i for i, s in enumerate(terms)}
    parts = list(prompt.strip().replace(" ", "▁"))
    while True:
        best, pair = -math.inf, None
        for i, (a, b) in enumerate(zip(parts, parts[1:])):
            token = vocab.get(a+b)
            if token is not None and scores[token] > best and scores[token] < 0:
                best, pair = scores[token], i
        if pair is None:
            break
        parts[pair:pair+2] = [parts[pair]+parts[pair+1]]
    ids = [meta["tokenizer.ggml.bos_token_id"]]
    for word in parts:
        if word in vocab:
            ids.append(vocab[word])
        else:
            ids.extend(vocab[f"<0x{b:02X}>"] for b in word.encode())
    if len(ids) > 128:
        raise ValueError("LTX supports up to 128 prompt tokens")
    return ids


STATES = r"""
kernel void collect_state(ARGS) {
    uint i=tid.x;
    if (i<p[0]) a[p[2]+i*49+p[3]]=a[p[1]+i];
}
"""


class Encoder(Scratch):
    def __init__(self, n):
        super().__init__()
        self.x, self.tmp, self.dx = (self.alloc(n*3840) for _ in range(3))
        self.q, self.out = (self.alloc(n*4096) for _ in range(2))
        self.k, self.v = (self.alloc(n*2048) for _ in range(2))
        self.up, self.gate = (self.alloc(n*15360) for _ in range(2))
        self.local, self.full = (self.alloc(n*256) for _ in range(2))
        self.states = self.alloc(n*3840*49)

    def encode(self, m, pack, ids):
        n, w = len(ids), 3840
        m.put(self.x, (v*math.sqrt(w) for v in embedding(pack, "token_embd.weight", ids)))
        m.put(self.local, angles(n, 256, 10000))
        m.put(self.full, array("f", (trig(t/8*1e6**(-i/128)) for t in range(n)
                                     for i in range(128) for trig in (math.cos, math.sin))))
        for i in range(49):
            m.norm(self.x, self.tmp, n, w)
            m.add("collect_state", (n*w//128, 1, 1), 128, n*w, self.tmp, self.states, i)
            if i == 48:
                break
            prefix = f"blk.{i}."
            m.norm(self.x, self.tmp, n, w, prefix+"attn_norm.weight")
            for name, heads, buf in (("q", 16, self.q), ("k", 8, self.k), ("v", 8, self.v)):
                m.linear(prefix+"attn_"+name, n, w, heads*256, self.tmp, buf, bias=False)
                if name != "v":
                    m.norm(buf, buf, n*heads, 256, prefix+"attn_"+name+"_norm.weight")
                    m.rotate(buf, n, heads, 256, self.full if i%6 == 5 else self.local, split=True)
            m.attention(self.q, self.k, self.v, self.out, n, 16, 8, 256, causal=True)
            m.linear(prefix+"attn_output", n, 4096, w, self.out, self.dx, bias=False)
            m.norm(self.dx, self.dx, n, w, prefix+"post_attention_norm.weight")
            m.op(n*w, 2, self.x, self.x, self.dx)
            m.norm(self.x, self.tmp, n, w, prefix+"ffn_norm.weight")
            for name, buf in (("gate", self.gate), ("up", self.up)):
                m.linear(prefix+"ffn_"+name, n, w, 15360, self.tmp, buf, bias=False)
            m.op(n*15360, 7, self.gate, self.gate, self.up)
            m.linear(prefix+"ffn_down", n, 15360, w, self.gate, self.dx, bias=False)
            m.norm(self.dx, self.dx, n, w, prefix+"post_ffw_norm.weight")
            m.op(n*w, 2, self.x, self.x, self.dx)
        return m.get(self.states, n*w*49)


def project(paths, runner, prompt):
    with open_pack(paths[0]) as pack:
        if pack.architecture != "gemma3" or pack.metadata.get("gemma3.block_count") != 48:
            raise ValueError("expected the Gemma 3 12B encoder")
        ids = tokenize(pack.metadata, prompt)
        n = len(ids)
        net = Encoder(n)
        with Model(pack, runner, net, STATES) as m:
            states = net.encode(m, pack, ids)
    plan = Scratch()
    x, scaled, y = plan.alloc(len(states)), plan.alloc(len(states)), plan.alloc(n*4096)
    result = []
    with bf16_pack(paths[1]) as pack, Model(pack, runner, plan) as m:
        m.put(x, states)
        for kind, width in (("video", 4096), ("audio", 2048)):
            m.op(len(states), 8, x, scaled, bits(math.sqrt(width/3840)))
            m.linear("text_embedding_projection."+kind+"_aggregate_embed", n, 49*3840, width, scaled, y)
            result.append(m.get(y, n*width))
    return result
