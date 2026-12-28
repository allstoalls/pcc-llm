"""Single-sequence expert residency and packed GGUF feed-forward inference."""

import math
import struct
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass

from .quant import row_bytes


@dataclass(frozen=True)
class Resident:
    blocks: tuple[bytes, ...]
    size: int


class ExpertCache:
    """A byte-bounded LRU for one open pack. Pin entries for the entire launch."""

    def __init__(self, pack, budget_bytes):
        if type(budget_bytes) is not int or budget_bytes <= 0:
            raise ValueError("invalid expert budget")
        self.pack = pack
        self.budget = budget_bytes
        self.used = self.hits = self.misses = self.evictions = 0
        self._resident = OrderedDict()
        self._pins = {}

    def matrices(self, layer, expert):
        """GGUF stores the expert dimension outside each projection matrix."""
        prefix = f"blk.{layer}.ffn_"
        try:
            tables = tuple(self.pack.weights[prefix + name + "_exps.weight"]
                           for name in ("gate", "up", "down"))
        except KeyError as exc:
            raise ValueError("missing expert projections") from exc
        if len({w.shape[0] for w in tables}) != 1:
            raise ValueError("inconsistent expert counts")
        gate, up, down = (w.expert(expert) for w in tables)
        if gate.shape != up.shape or gate.shape[::-1] != down.shape:
            raise ValueError("incompatible expert matrices")
        return gate, up, down

    def spans(self, layer, expert):
        if min(layer, expert) < 0:
            raise ValueError("invalid expert key")
        if self.pack.format == "Strata":
            try:
                return (self.pack.experts[layer, expert].body,)
            except KeyError as exc:
                raise ValueError("missing expert body") from exc
        return tuple(w.span for w in self.matrices(layer, expert))

    def _load(self, key):
        spans = self.spans(*key)
        size = sum(span.size for span in spans)
        if size > self.budget:
            raise MemoryError("expert exceeds cache budget")
        victims = []
        available = self.budget - self.used
        for old, item in self._resident.items():
            if available >= size:
                break
            if old not in self._pins:
                victims.append(old)
                available += item.size
        if available < size:
            raise MemoryError("all remaining expert bytes pinned")
        self.misses += 1
        # Stage one incoming expert before committing the replacement. A read
        # fault leaves every previous entry intact and publishes no partial hit.
        blocks = tuple(self.pack.read(span) for span in spans)
        if any(len(block) != span.size for block, span in zip(blocks, spans)):
            raise ValueError("short expert read")
        for old in victims:
            self.used -= self._resident.pop(old).size
            self.evictions += 1
        self._resident[key] = Resident(blocks, size)
        self.used += size

    @contextmanager
    def acquire(self, layer, expert):
        key = layer, expert
        if key in self._resident:
            self.hits += 1
            self._resident.move_to_end(key)
        else:
            self._load(key)
        self._pins[key] = self._pins.get(key, 0) + 1
        try:
            yield self._resident[key].blocks
        finally:
            self._pins[key] -= 1
            if not self._pins[key]:
                del self._pins[key]

    def clear(self):
        if self._pins:
            raise RuntimeError("expert in use")
        self._resident.clear()
        self.used = 0


def project(pack, name, vector, matvec):
    """Read aligned row chunks. Each call uses the explicitly selected backend."""
    w = pack.weights[name]
    if len(w.shape) != 2 or w.shape[1] != len(vector):
        raise ValueError(f"{name}: unexpected projection shape")
    rows, width = w.shape
    stride = row_bytes(w.encoding, width)
    if stride * rows != w.span.size or w.attributes.get("fwht128"):
        raise ValueError(f"{name}: unsupported projection layout")
    chunk = max(1, (64 << 20) // stride)
    result = []
    for start in range(0, rows, chunk):
        count = min(chunk, rows - start)
        if w.encoding == "Q8_ROW":
            data = (pack.read(w.span.slice(4 * start, 4 * count))
                    + pack.read(w.span.slice(4 * rows + width * start, width * count)))
        else:
            data = pack.read(w.span.slice(start * stride, count * stride))
        result.extend(matvec(w.encoding, data, vector, count))
    return result


def topk_softmax(scores, k):
    """Select the largest logits, then normalize over those selected experts."""
    if not 1 <= k <= len(scores) or not all(map(math.isfinite, scores)):
        raise ValueError("invalid routing logits or top-k")
    ids = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    weights = [math.exp(scores[i] - scores[ids[0]]) for i in ids]
    total = sum(weights)
    return [(i, weight / total) for i, weight in zip(ids, weights)]


def swiglu(gate, up):
    def silu(x):
        e = math.exp(-abs(x))
        return x * (1 if x >= 0 else e) / (1 + e)

    return [silu(g) * u for g, u in zip(gate, up, strict=True)]


def routed_ffn(cache, layer, vector, routes, matvec):
    """Evaluate a GGUF SwiGLU routed branch with caller-supplied routing weights."""
    if cache.pack.format != "GGUF" or not routes:
        raise ValueError("expected GGUF expert routes")
    if len({e for e, _ in routes}) != len(routes):
        raise ValueError("duplicate expert route")
    out = [0.0] * len(vector)
    for expert, coefficient in sorted(routes):
        matrices = cache.matrices(layer, expert)
        if matrices[0].shape[1] != len(vector) or not math.isfinite(coefficient):
            raise ValueError("invalid routed input")
        for w in matrices:
            row_bytes(w.encoding, w.shape[1])
        with cache.acquire(layer, expert) as blocks:
            gate, up, down = matrices
            g = matvec(gate.encoding, blocks[0], vector, gate.shape[0])
            u = matvec(up.encoding, blocks[1], vector, up.shape[0])
            y = matvec(down.encoding, blocks[2], swiglu(g, u), down.shape[0])
            for i, value in enumerate(y):
                out[i] += coefficient * value
    return out


def _sf4_projection(raw, rows, vector, outer, matvec):
    # Each planar weight byte contains adjacent low/high E2M1 values. Move
    # each E4M3 scale beside its eight bytes without expanding any weights.
    blocks = rows * len(vector) // 16
    if len(raw) < blocks * 9 or not math.isfinite(outer):
        raise ValueError("invalid SF4 matrix")
    packed = bytearray(blocks * 9)
    packed[::9] = raw[8 * blocks:9 * blocks]
    for i in range(8):
        packed[i+1::9] = raw[i:8 * blocks:8]
    return [v * outer for v in matvec("SF4", bytes(packed), vector, rows)]


def inkling_expert(cache, layer, expert, vector, matvec):
    """One physical Inkling 2 expert, with unquantized activations."""
    if cache.pack.architecture != "inkling2_loop":
        raise ValueError("expected Inkling 2")
    geometry = cache.pack.metadata["config"]["text_config"]
    dim, inter = geometry["hidden_size"], geometry["intermediate_size"]
    if len(vector) != dim or dim % 256 or inter <= 0 or inter % 128:
        raise ValueError("invalid Inkling expert geometry")
    entry = cache.pack.experts[layer, expert]
    sf4 = entry.gate_type == entry.down_type == 15
    with cache.acquire(layer, expert) as (body,):
        if sf4:
            if entry.down != 16 + 2 * inter * dim // 16 * 9:
                raise ValueError("invalid SF4 down offset")
            a, b, c, d = struct.unpack_from("<4f", body)
            if not b or not d:
                raise ValueError("invalid SF4 denominator")
            gu = _sf4_projection(body[16:entry.down], 2 * inter, vector, a / b, matvec)
        else:
            gate = f"S{entry.gate_type}_K"
            down = f"S{entry.down_type}_K"
            start = inter * 2
            if entry.down != start + 2 * inter * row_bytes(gate, dim):
                raise ValueError("invalid Inkling down offset")
            scales = struct.unpack_from(f"<{inter}e", body)
            if not all(v and math.isfinite(v) for v in scales):
                raise ValueError("invalid Inkling activation scales")
            gu = matvec(gate, body[start:entry.down], vector, 2 * inter)
        activation = []
        for j in range(inter):
            g, u = gu[2*j:2*j+2]
            e = math.exp(-abs(g))
            sigmoid = (1 if g >= 0 else e) / (1 + e)
            y = 4 * math.tanh(g / 4) * sigmoid * 25 * math.tanh(u / 25)
            activation.append(y if sf4 else y / scales[j])
        if sf4:
            return _sf4_projection(body[entry.down:], dim, activation, c / d, matvec)
        # At width 1152 the center block straddles two consecutive rows.
        # Two masked dots keep that block's scales and bit positions intact.
        pairs = dim // 2
        size = row_bytes(down, 2 * inter) * pairs
        matrix = body[entry.down:entry.down + size]
        zeros = [0.0] * inter
        even = matvec(down, matrix, activation + zeros, pairs)
        odd = matvec(down, matrix, zeros + activation, pairs)
        return [value for pair in zip(even, odd, strict=True) for value in pair]


def qwen_moe(cache, layer, vector, matvec):
    """Qwen35MoE MLP from normalized input, including the gated shared expert."""
    pack = cache.pack
    if pack.architecture != "qwen35moe":
        raise ValueError("expected Qwen35MoE")
    prefix = f"blk.{layer}.ffn_"

    def run(name, x):
        return project(pack, prefix + name + ".weight", x, matvec)

    scores = run("gate_inp", vector)
    k = pack.metadata["qwen35moe.expert_used_count"]
    routes = topk_softmax(scores, k)
    routed = routed_ffn(cache, layer, vector, routes, matvec)
    gate = pack.weights[prefix + "gate_inp_shexp.weight"]
    if gate.shape != (len(vector),):
        raise ValueError("invalid shared expert gate")
    (logit,) = matvec(gate.encoding, pack.read(gate.span), vector, 1)
    e = math.exp(-abs(logit))
    weight = (1 if logit >= 0 else e) / (1 + e)
    hidden = swiglu(run("gate_shexp", vector), run("up_shexp", vector))
    shared = run("down_shexp", hidden)
    return [a + weight * b for a, b in zip(routed, shared, strict=True)]
