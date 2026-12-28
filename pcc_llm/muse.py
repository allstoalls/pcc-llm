"""Incremental Muse Glimmer GGUF inference from token IDs.

The caller selects the packed matrix backend. Attention, residuals, KV state
and sampling are explicit host operations. No server or tokenizer is used.
"""

import math
from collections import deque

from .experts import project, swiglu
from .quant import decode_row, row_bytes


def _norm(x, weights, eps):
    scale = 1 / math.sqrt(math.fsum(v * v for v in x) / len(x) + eps)
    if weights is None:
        return [v * scale for v in x]
    return [v * scale * w for v, w in zip(x, weights, strict=True)]


def _rotate(x, pos, base):
    for j in range(0, len(x), 2):
        phase = pos / (base ** (j / len(x)))
        c, s = math.cos(phase), math.sin(phase)
        a, b = x[j], x[j + 1]
        x[j], x[j + 1] = c * a - s * b, s * a + c * b


def _attention(query, history, kv_head):
    scores = [math.fsum(q * k for q, k in zip(query, keys[kv_head])) / math.sqrt(len(query))
              for keys, values in history]
    best = max(scores)
    p = [math.exp(score - best) for score in scores]
    denom = sum(p)
    y = [0.0] * len(query)
    for weight, (_, values) in zip(p, history):
        for i, v in enumerate(values[kv_head]):
            y[i] += v * (weight / denom)
    return y


class MuseLayout:
    """Check every shape before the first position or weight read."""

    def __init__(self, pack):
        if pack.format != "GGUF" or pack.architecture != "muse-glimmer":
            raise ValueError("expected Muse Glimmer GGUF")
        meta = {k.removeprefix("muse-glimmer."): v for k, v in pack.metadata.items()
                if k.startswith("muse-glimmer.")}

        def positive(key):
            value = meta.get(key)
            if type(value) is not int or value < 1:
                raise ValueError(f"invalid Muse {key}")
            return value

        self.context = positive("context_length")
        self.layers = positive("block_count")
        self.width = width = positive("embedding_length")
        self.hidden = hidden = positive("feed_forward_length")
        self.heads = positive("attention.head_count")
        self.kv = positive("attention.head_count_kv")
        self.size = size = positive("attention.key_length")
        if size % 2 or positive("attention.value_length") != size or self.heads % self.kv:
            raise ValueError("invalid Muse head geometry")
        self.window = positive("attention.sliding_window")
        self.local = meta.get("attention.sliding_window_pattern")
        if (not isinstance(self.local, list) or len(self.local) != self.layers
                or not all(type(v) is bool for v in self.local)):
            raise ValueError("invalid Muse window pattern")
        self.eps = meta.get("attention.layer_norm_rms_epsilon")
        self.base = meta.get("rope.freq_base_swa", meta.get("rope.freq_base"))
        self.scale = meta.get("logit_scale")
        self.cap = meta.get("final_logit_softcapping", 0.0)
        if (not all(type(v) in (int, float) and math.isfinite(v) and v > 0
                    for v in (self.eps, self.base, self.scale))
                or type(self.cap) not in (int, float) or not math.isfinite(self.cap) or self.cap < 0):
            raise ValueError("invalid Muse scaling")
        if "token_embd.weight" not in pack.weights or self.layers > len(pack.weights) // 14:
            raise ValueError("missing Muse tensors")
        self.vocab = pack.weights["token_embd.weight"].shape[0]
        q, k = self.heads * size, self.kv * size
        layout = {"token_embd": (self.vocab, width), "output": (self.vocab, width),
                  "output_norm": (width,)}
        for layer in range(self.layers):
            dims = {"attn_q": (q, width), "attn_k": (k, width), "attn_v": (k, width),
                    "attn_q_norm": (size,), "attn_k_norm": (size,),
                    "attn_gate": (q, width), "attn_output": (width, q),
                    "attn_norm": (width,), "post_attention_norm": (width,),
                    "ffn_norm": (width,), "post_ffw_norm": (width,),
                    "ffn_gate": (hidden, width), "ffn_up": (hidden, width),
                    "ffn_down": (width, hidden)}
            for name, shape in dims.items():
                layout[f"blk.{layer}.{name}"] = shape
        self.tensors = {}
        for name, shape in layout.items():
            weight = pack.weights.get(name + ".weight")
            if weight is None or weight.shape != shape:
                raise ValueError(f"missing or invalid Muse weight {name}")
            self.tensors[name] = weight

    def check_encodings(self):
        for weight in self.tensors.values():
            row_bytes(weight.encoding, weight.shape[-1])


class Muse:
    """Single sequence with atomic KV publication at token boundaries."""

    def __init__(self, pack, matvec, context):
        self.pack = pack
        self.matvec = matvec
        self.layout = c = MuseLayout(pack)
        if type(context) is not int or not 0 < context <= c.context:
            raise ValueError("invalid Muse context")
        self.context = context
        c.check_encodings()
        self.norms = {name: decode_row(w.encoding, pack.read(w.span), w.shape[0])
                      for name, w in c.tensors.items() if len(w.shape) == 1}
        self.reset()

    def reset(self):
        self.position = 0
        self.cache = [deque(maxlen=self.layout.window if local else self.context)
                      for local in self.layout.local]

    def step(self, token, cancel=None):
        c = self.layout
        if type(token) is not int or not 0 <= token < c.vocab:
            raise ValueError("invalid Muse token")
        if self.position >= self.context:
            raise ValueError("Muse context exceeded")
        embedding = c.tensors["token_embd"]
        row = self.pack.read_row("token_embd.weight", token)
        x = _norm(decode_row(embedding.encoding, row, c.width), None, c.eps)
        pending = []

        def apply(name, v):
            if cancel is not None and cancel():
                raise InterruptedError("Muse evaluation cancelled")
            return project(self.pack, name + ".weight", v, self.matvec)

        for layer, local in enumerate(c.local):
            prefix = f"blk.{layer}."
            z = _norm(x, self.norms[prefix + "attn_norm"], c.eps)

            def heads(kind, prefix=prefix, z=z, local=local):
                flat = apply(prefix + "attn_" + kind, z)
                result = []
                for i in range(0, len(flat), c.size):
                    h = flat[i:i + c.size]
                    if kind != "v":
                        h = _norm(h, self.norms[prefix + "attn_" + kind + "_norm"], c.eps)
                        if local:
                            _rotate(h, self.position, c.base)
                    result.append(h)
                return result

            query, key, value = heads("q"), heads("k"), heads("v")
            pending.append((key, value))
            history = list(self.cache[layer])
            if local and len(history) == c.window:
                history.pop(0)
            history.append((key, value))
            y = []
            for i, q in enumerate(query):
                y.extend(_attention(q, history, i // (c.heads // c.kv)))
            gate = apply(prefix + "attn_gate", z)
            for i, g in enumerate(gate):
                e = math.exp(-abs(g))
                y[i] *= (1 if g >= 0 else e) / (1 + e)
            y = apply(prefix + "attn_output", y)
            y = _norm(y, self.norms[prefix + "post_attention_norm"], 1e-8)
            x = [a + b for a, b in zip(x, y, strict=True)]
            z = _norm(x, self.norms[prefix + "ffn_norm"], c.eps)
            y = swiglu(apply(prefix + "ffn_gate", z), apply(prefix + "ffn_up", z))
            y = apply(prefix + "ffn_down", y)
            y = _norm(y, self.norms[prefix + "post_ffw_norm"], 1e-8)
            x = [a + b for a, b in zip(x, y, strict=True)]

        logits = apply("output", _norm(x, self.norms["output_norm"], c.eps))
        logits = [x * c.scale for x in logits]
        if c.cap:
            logits = [c.cap * math.tanh(x / c.cap) for x in logits]
        if not all(map(math.isfinite, logits)):
            raise ArithmeticError("nonfinite Muse logits")
        for state, kv in zip(self.cache, pending):
            state.append(kv)
        self.position += 1
        return logits

    def generate(self, tokens, count, cancel=None):
        if not tokens or type(count) is not int or count <= 0 or len(tokens) + count > self.context:
            raise ValueError("invalid Muse generation budget")
        stops = {self.pack.metadata.get("tokenizer.ggml." + name + "_token_id")
                 for name in ("eos", "eot")}
        self.reset()
        for token in tokens:
            logits = self.step(token, cancel)
        result = []
        for i in range(count):
            token = max(range(len(logits)), key=logits.__getitem__)
            result.append(token)
            if token in stops or i + 1 == count:
                break
            logits = self.step(token, cancel)
        return result
