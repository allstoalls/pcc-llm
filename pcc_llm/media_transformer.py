"""Local text embeddings and attention for audio and image models."""

from array import array
from math import cos, sin

from .byte_bpe import ByteBPE, _alphabet
from .media_metal import Scratch
from .quant import decode_row
from .qwen4 import _split


class TextTokens(ByteBPE):
    def __init__(self, tokens, merges):
        self.vocab = {text: i for i, text in enumerate(tokens)}
        self.tokens = tokens
        self.alphabet = _alphabet()
        self.byte_ids = [-1]*256
        for c, b in self.alphabet.items():
            self.byte_ids[b] = self.vocab[c]
        self.rules = {}
        for rank, pair in enumerate(merges):
            x, y = pair.split(" ") if isinstance(pair, str) else pair
            self.rules[self.vocab[x], self.vocab[y]] = rank, self.vocab[x+y]

    def encode(self, text):
        return [i for part in _split(text) for i in self._merge(part.encode())]

    def decode(self, ids):
        return bytes(self.alphabet[c] for i in ids for c in self.tokens[i]).decode(errors="replace")


def embedding(pack, name, ids):
    w = pack.weights[name]
    data = array("f")
    for i in ids:
        data.extend(decode_row(w.encoding, pack.read_row(name, i), w.shape[1]))
    return data


def angles(length, head, base):
    values = array("f")
    for pos in range(length):
        for i in range(0, head, 2):
            angle = pos*base**(-i/head)
            values.extend((cos(angle), sin(angle)))
    return values


class Transformer(Scratch):
    """Allocate the common causal text path, including request-local KV state."""

    def __init__(self, capacity, batch, width, heads, kv, ffn, layers, base, *, split):
        super().__init__()
        self.capacity, self.batch, self.width = capacity, batch, width
        self.heads, self.kv, self.layers = heads, kv, layers
        self.ffn = ffn
        self.split, self.base = split, base
        self.head = 128
        self.x = self.alloc(batch*width)
        self.angle = self.alloc(capacity*128)
        self.temp = self.alloc(batch*width)
        self.q = self.alloc(batch*heads*128)
        self.o = self.alloc(batch*heads*128)
        self.keys = [self.alloc(capacity*kv*128) for _ in range(layers)]
        self.values = [self.alloc(capacity*kv*128) for _ in range(layers)]
        self.gate = self.alloc(ffn*batch)
        self.up = self.alloc(ffn*batch)
        self.delta = self.alloc(width*batch)

    def forward(self, model, inputs, pos=0):
        n, d = divmod(len(inputs), self.width)
        if d or not 0 < n <= self.batch or not 0 <= pos <= self.capacity-n:
            raise ValueError("invalid transformer tile")
        if pos == 0:
            model.put(self.angle, angles(self.capacity, 128, self.base))
        model.put(self.x, inputs)
        w = self.width
        eps = 1e-6 if self.split else 1e-5
        for i in range(self.layers):
            key = f"blk.{i}."
            model.norm(self.x, self.temp, n, w, key+"attn_norm.weight", eps=eps)
            for name, heads, buf in (("q", self.heads, self.q), ("k", self.kv, self.keys[i]+pos*self.kv*128),
                                     ("v", self.kv, self.values[i]+pos*self.kv*128)):
                model.linear(key+"attn_"+name, n, w, heads*128, self.temp, buf, bias=self.split)
                if name != "v":
                    model.rotate(buf, n, heads, 128, self.angle+pos*128, split=self.split)
            model.attention(self.q, self.keys[i], self.values[i], self.o, n, self.heads, self.kv, 128,
                            causal=True, past=pos)
            model.linear(key+"attn_output", n, self.heads*128, w, self.o, self.delta, bias=False)
            model.op(n*w, 2, self.x, self.x, self.delta)
            model.norm(self.x, self.temp, n, w, key+"ffn_norm.weight", eps=eps)
            model.linear(key+"ffn_gate", n, w, self.ffn, self.temp, self.gate, bias=False)
            model.linear(key+"ffn_up", n, w, self.ffn, self.temp, self.up, bias=False)
            model.op(n*self.ffn, 5, self.gate, self.gate, self.up)
            model.linear(key+"ffn_down", n, self.ffn, w, self.gate, self.delta, bias=False)
            model.op(n*w, 2, self.x, self.x, self.delta)
        model.norm(self.x, self.temp, n, w, "output_norm.weight", eps=eps)
        return self.temp
