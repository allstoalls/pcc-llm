"""The binary32 oracle of a llama2.c model (M5, E3, E5).

The oracle runs the model as the kernels do, and every operation rounds once
to binary32, in the order written here. With the ``SEQUENTIAL`` reduction
(E3) that is ``run.c``'s order, with no fused multiply-add:

- a matrix-vector product accumulates each row from 0.0, column by column:
  ``acc = acc + w[i * n + j] * x[j]``;
- RMSNorm: ``ss`` accumulates ``x[j] * x[j]`` from 0.0, then
  ``ss = ss / dim``, ``ss = ss + 1e-5``, ``ss = 1.0 / math.sqrt(ss)`` and
  ``out[j] = w[j] * (ss * x[j])``;
- the rotation of the pair ``(v0, v1)`` at even ``i`` of q (and of k while
  ``i < kv_dim``), with ``c`` and ``s`` from the tables at row ``pos`` and
  column ``(i % head_size) / 2``: ``v0 * c - v1 * s`` and ``v0 * s + v1 * c``;
- attention: for head ``h`` and key head ``h // (n_heads / n_kv_heads)``, a
  score accumulates ``q[i] * k[i]`` from 0.0 and is divided by
  ``math.sqrt(head_size)``; the softmax takes the first largest score, then
  ``e = math.exp(score - largest)``, sums the ``e`` from 0.0 in position
  order and divides each by the sum; each output element accumulates
  ``a[t] * v[t]`` from 0.0 in position order;
- the residual adds ``x[i] + y[i]``;
- SwiGLU: ``v = v * (1.0 / (1.0 + math.exp(-v)))``, then ``v = v * g``;
- greedy decoding takes the first index of the largest logit, and
  constrained decoding the first index of the largest logit among the
  allowed tokens.

The ``LANES`` reduction (E5) is the engine's: the sums of a matrix-vector
row, of RMSNorm's squares and of the softmax's exponentials are split over
32 lanes. Lane ``l`` adds the terms at ``l``, ``l + 32``, ... in order from
0.0; then, for each mask ``m`` of 16, 8, 4, 2 and 1, every lane adds the
partial sum of lane ``l ^ m`` to its own (``own + other``). The softmax's
largest score is found the same way: lane ``l`` starts from the first score
and keeps a later one of its positions only when it is larger, then takes
lane ``l ^ m``'s when that is larger, for the same masks; each score's
exponential uses its own lane's largest. A score and an output element of
attention are summed in order, as with ``SEQUENTIAL``. Every lane ends with
the same sum, as ``a + b == b + a`` in binary32; the oracle computes all 32.

``math.sqrt`` is the correctly rounded square root and ``math.exp`` the fixed
sequence of ``pcc/kernel_ir/binary32.py``, as in a ``@gpu.kernel``. An
operation for which a kernel raises raises the same exception here (a
negative pre-activation below about -88.7 makes ``math.exp(-v)`` overflow).


The oracle runs under CPython: ``pcc/kernel_ir/binary32.py`` belongs to the
kernel compiler, which a compiled program does not import. The engine
(``engine``) runs the same operations as ``@gpu.kernel`` code and is checked
against this oracle bit for bit.
"""

from __future__ import annotations

from pcc.kernel_ir.binary32 import exp_f32, f32, sqrt_f32
from pcc_llm.attention_bias import AttentionBias, bind_bias
from pcc_llm.llama2c import BOS, Config, read_checkpoint

RMS_EPS = f32(1e-5)
SEQUENTIAL = "sequential"
LANES = "lanes"
LANE_COUNT = 32
BUTTERFLY_MASKS = (16, 8, 4, 2, 1)


def lane_sum(terms) -> float:
    """The ``LANES`` sum of ``terms``, each already rounded to binary32."""
    partial = [0.0] * LANE_COUNT
    for index, term in enumerate(terms):
        lane = index % LANE_COUNT
        partial[lane] = f32(partial[lane] + term)
    for mask in BUTTERFLY_MASKS:
        partial = [f32(partial[lane] + partial[lane ^ mask]) for lane in range(LANE_COUNT)]
    return partial[0]


def lane_largest(values) -> list[float]:
    """Each lane's largest value under the ``LANES`` order."""
    largest = [values[0]] * LANE_COUNT
    for index, value in enumerate(values):
        lane = index % LANE_COUNT
        if value > largest[lane]:
            largest[lane] = value
    for mask in BUTTERFLY_MASKS:
        largest = [
            largest[lane ^ mask] if largest[lane ^ mask] > largest[lane] else largest[lane]
            for lane in range(LANE_COUNT)
        ]
    return largest


def matmul(x, w, base: int, n: int, d: int, reduction: str = SEQUENTIAL) -> list[float]:
    """``d`` rows of ``n`` columns of ``w`` from ``base``, times ``x``."""
    out = [0.0] * d
    for i in range(d):
        row = base + i * n
        if reduction == LANES:
            out[i] = lane_sum([f32(w[row + j] * x[j]) for j in range(n)])
            continue
        acc = 0.0
        for j in range(n):
            acc = f32(acc + f32(w[row + j] * x[j]))
        out[i] = acc
    return out


def rmsnorm(
    x, w, base: int, reduction: str = SEQUENTIAL, epsilon: float = RMS_EPS,
) -> list[float]:
    size = len(x)
    if reduction == LANES:
        ss = lane_sum([f32(value * value) for value in x])
    else:
        ss = 0.0
        for value in x:
            ss = f32(ss + f32(value * value))
    ss = f32(ss / float(size))
    ss = f32(ss + epsilon)
    ss = f32(1.0 / sqrt_f32(ss))
    return [f32(w[base + j] * f32(ss * x[j])) for j in range(size)]


def softmax(x, reduction: str = SEQUENTIAL) -> list[float]:
    if reduction == LANES:
        largest = lane_largest(x)
        exps = [
            exp_f32(f32(value - largest[index % LANE_COUNT])) for index, value in enumerate(x)
        ]
        total = lane_sum(exps)
        return [f32(value / total) for value in exps]
    largest = x[0]
    for value in x[1:]:
        if value > largest:
            largest = value
    exps = [exp_f32(f32(value - largest)) for value in x]
    total = 0.0
    for value in exps:
        total = f32(total + value)
    return [f32(value / total) for value in exps]


def argmax(logits) -> int:
    """The first index of the largest logit."""
    best = 0
    for index in range(1, len(logits)):
        if logits[index] > logits[best]:
            best = index
    return best


def argmax_allowed(logits, allowed) -> int:
    """The first index of the largest logit among the indices in ``allowed``."""
    if not allowed:
        raise ValueError("no token is allowed")
    best = min(allowed)
    for index in sorted(allowed):
        if logits[index] > logits[best]:
            best = index
    return best


def _rotate(vec, i: int, j: int, c: float, s: float) -> None:
    v0 = vec[i]
    v1 = vec[j]
    vec[i] = f32(f32(v0 * c) - f32(v1 * s))
    vec[j] = f32(f32(v0 * s) + f32(v1 * c))


def rope(q, k, cosines, sines, pos: int, head_size: int, split_half: bool = False) -> None:
    """Rotate adjacent pairs (llama2.c) or the two halves of each head (HF)."""
    half = head_size // 2
    for head in range(0, len(q), head_size):
        for pair in range(half):
            column = pos * half + pair
            c = cosines[column]
            s = sines[column]
            i = head + (pair if split_half else 2 * pair)
            j = i + (half if split_half else 1)
            _rotate(q, i, j, c, s)
            if i < len(k):
                _rotate(k, i, j, c, s)


def attention(
    q, keys, values, pos: int, config: Config, reduction: str = SEQUENTIAL,
    *, bias=None,
) -> list[float]:
    """Every query head over the cached positions ``0`` to ``pos``."""
    hs = config.head_size
    kv_dim = config.kv_dim
    root = sqrt_f32(float(hs))
    out = [0.0] * config.dim
    for h in range(config.n_heads):
        qh = h * hs
        kvh = (h // config.kv_mul) * hs
        scores = []
        for t in range(pos + 1):
            kt = t * kv_dim + kvh
            score = 0.0
            for i in range(hs):
                score = f32(score + f32(q[qh + i] * keys[kt + i]))
            scaled = f32(score / root)
            if bias is not None and bias[0] <= t < bias[1]:
                scaled = f32(scaled + bias[2])
            scores.append(scaled)
        att = softmax(scores, reduction)
        for i in range(hs):
            acc = 0.0
            for t in range(pos + 1):
                acc = f32(acc + f32(att[t] * values[t * kv_dim + kvh + i]))
            out[qh + i] = acc
    return out


def swiglu(hb, hb2) -> list[float]:
    """``silu(hb[i]) * hb2[i]``, the gate written as llama2.c writes it."""
    out = []
    for i in range(len(hb)):
        value = hb[i]
        value = f32(value * f32(1.0 / f32(1.0 + exp_f32(-value))))
        out.append(f32(value * hb2[i]))
    return out


class Oracle:
    """The model of a checkpoint, run token by token with a KV cache."""

    def __init__(
        self, config: Config, tensors: dict,
        reduction: str = SEQUENTIAL, *, epsilon: float = RMS_EPS,
        split_half: bool = False, stop_token: int | None = None,
        bias: AttentionBias | None = None,
    ) -> None:
        if reduction not in (SEQUENTIAL, LANES):
            raise ValueError(f"llama2.c oracle: unknown reduction {reduction!r}")
        self.config = config
        self._attention_bias = bind_bias(config, bias)
        self.w = tensors
        self.reduction = reduction
        self.epsilon = f32(epsilon)
        self.split_half = split_half
        self.stop_token = stop_token
        cache = config.seq_len * config.kv_dim
        self.key_cache = [[0.0] * cache for _ in range(config.n_layers)]
        self.value_cache = [[0.0] * cache for _ in range(config.n_layers)]

    @classmethod
    def from_bytes(cls, data, reduction: str = SEQUENTIAL, *, bias: AttentionBias | None = None) -> "Oracle":
        config, tensors = read_checkpoint(data)
        return cls(config, tensors, reduction, bias=bias)

    def forward(self, token: int, pos: int) -> list[float]:
        """The logits after ``token`` at position ``pos``; positions before
        ``pos`` must have been run, in order."""
        c = self.config
        w = self.w
        if not 0 <= token < c.vocab_size:
            raise ValueError(
                f"llama2.c oracle: token {token} is outside the vocabulary of {c.vocab_size}"
            )
        if not 0 <= pos < c.seq_len:
            raise ValueError(
                f"llama2.c oracle: position {pos} is outside the context of {c.seq_len}"
            )
        dim, kv_dim, hidden = c.dim, c.kv_dim, c.hidden_dim
        r = self.reduction
        x = list(w["token_embedding_table"][token * dim:(token + 1) * dim])
        for layer in range(c.n_layers):
            xb = rmsnorm(x, w["rms_att_weight"], layer * dim, r, self.epsilon)
            q = matmul(xb, w["wq"], layer * dim * dim, dim, dim, r)
            k = matmul(xb, w["wk"], layer * kv_dim * dim, dim, kv_dim, r)
            v = matmul(xb, w["wv"], layer * kv_dim * dim, dim, kv_dim, r)
            rope(q, k, w["freq_cis_real"], w["freq_cis_imag"], pos, c.head_size, self.split_half)
            keys = self.key_cache[layer]
            values = self.value_cache[layer]
            keys[pos * kv_dim:(pos + 1) * kv_dim] = k
            values[pos * kv_dim:(pos + 1) * kv_dim] = v
            selected, start, stop, first, amount = self._attention_bias
            shift = (start, stop, amount) if layer == selected and pos >= first else None
            xb = attention(q, keys, values, pos, c, r, bias=shift)
            out = matmul(xb, w["wo"], layer * dim * dim, dim, dim, r)
            x = [f32(x[i] + out[i]) for i in range(dim)]
            xb = rmsnorm(x, w["rms_ffn_weight"], layer * dim, r, self.epsilon)
            hb = matmul(xb, w["w1"], layer * hidden * dim, dim, hidden, r)
            hb2 = matmul(xb, w["w3"], layer * hidden * dim, dim, hidden, r)
            out = matmul(swiglu(hb, hb2), w["w2"], layer * dim * hidden, hidden, dim, r)
            x = [f32(x[i] + out[i]) for i in range(dim)]
        x = rmsnorm(x, w["rms_final_weight"], 0, r, self.epsilon)
        return matmul(x, w["wcls"], 0, dim, c.vocab_size, r)

    def generate(self, prompt: list[int], steps: int) -> tuple[list[int], list[list[float]]]:
        """llama2.c's greedy generation: the prompt is fed token by token, then
        each next token is the argmax of the logits, for at most ``steps``
        positions or until the configured stop token (llama2.c uses BOS). Returns the tokens
        produced after the prompt and the logits of every position run."""
        if not prompt:
            raise ValueError("llama2.c oracle: the prompt is empty")
        if steps > self.config.seq_len:
            raise ValueError(
                f"llama2.c oracle: {steps} steps exceed the context of {self.config.seq_len}"
            )
        produced = []
        rows = []
        token = prompt[0]
        pos = 0
        while pos < steps:
            logits = self.forward(token, pos)
            rows.append(logits)
            if pos < len(prompt) - 1:
                following = prompt[pos + 1]
            else:
                following = argmax(logits)
                produced.append(following)
            pos += 1
            # run.c stops at BOS even inside a prompt. A chat model can
            # have EOS between earlier turns and stops only on generated EOS.
            if self.stop_token is None:
                if following == BOS:
                    break
            elif pos >= len(prompt) and following == self.stop_token:
                break
            token = following
        return produced, rows
