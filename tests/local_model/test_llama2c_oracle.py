"""E3: llama2.c checkpoints (``pcc_llm/llama2c.py``) and their binary32
oracle (``pcc_llm/llama2c_oracle.py``).

Contract: PCC's docs/design/pcc-local-model-architecture.md, section 5, M5 plan, E3.
The layout is checked against ``memory_map_weights`` of llama2.c's ``run.c``,
written out here on its own. Each operation of the oracle is checked bit for
bit against a step-by-step binary32 evaluation written in its test, on
operands where the order the module documents gives a different result from
the nearest other order. The whole model is checked against a binary64
implementation of ``run.c``'s forward pass that reads the file by itself and
computes the rotations from ``math.cos`` and ``math.sin``: every logit of a
32-position greedy generation is close to it and every generated token is its
argmax, with a margin far above the difference. Nothing here runs on a
device; E4 runs the same operations as kernels against this oracle.
"""

from __future__ import annotations

import math
import struct

import pytest

from pcc.kernel_ir import binary32
from pcc_llm import llama2c, llama2c_oracle
from pcc_llm.llama2c import Config

f32 = binary32.f32
PROMPT = [1, 17, 42, 5]


def _run_c_offsets(dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len):
    """Float offsets after the header, in run.c's ``memory_map_weights`` order."""
    shared = vocab_size > 0
    vocab_size = abs(vocab_size)
    head_size = dim // n_heads
    offsets = {}
    ptr = 0
    for name, count in (
        ("token_embedding_table", vocab_size * dim),
        ("rms_att_weight", n_layers * dim),
        ("wq", n_layers * dim * (n_heads * head_size)),
        ("wk", n_layers * dim * (n_kv_heads * head_size)),
        ("wv", n_layers * dim * (n_kv_heads * head_size)),
        ("wo", n_layers * (n_heads * head_size) * dim),
        ("rms_ffn_weight", n_layers * dim),
        ("w1", n_layers * dim * hidden_dim),
        ("w2", n_layers * hidden_dim * dim),
        ("w3", n_layers * dim * hidden_dim),
        ("rms_final_weight", dim),
        # What used to be freq_cis_real and freq_cis_imag; run.c skips them.
        ("freq_cis_real", seq_len * head_size // 2),
        ("freq_cis_imag", seq_len * head_size // 2),
    ):
        offsets[name] = (ptr, count)
        ptr += count
    if not shared:
        offsets["wcls"] = (ptr, vocab_size * dim)
        ptr += vocab_size * dim
    return offsets, ptr


@pytest.mark.parametrize("words", [
    (48, 128, 2, 6, 2, -96, 32),
    (48, 128, 2, 6, 2, 96, 32),
    # stories15M's header (E6).
    (288, 768, 6, 6, 6, 32000, 256),
])
def test_layout_follows_run_c(words):
    header = struct.pack("<7i", *words)
    config = llama2c.parse_header(header + bytes(8))
    assert config.header() == header
    assert config.shared_classifier == (words[5] > 0)
    assert config.vocab_size == abs(words[5])
    offsets, floats = _run_c_offsets(*words)
    layout = llama2c.weight_layout(config)
    assert [name for name, _, _ in layout] == list(offsets)
    for name, offset, count in layout:
        assert (offset, count) == (llama2c.HEADER_BYTES + 4 * offsets[name][0], offsets[name][1])
    assert llama2c.checkpoint_bytes(config) == llama2c.HEADER_BYTES + 4 * floats


def test_header_and_checkpoint_refusals():
    with pytest.raises(ValueError, match="shorter than the 28-byte header"):
        llama2c.parse_header(bytes(27))
    for words, message in (
        ((48, 128, 2, 5, 5, 96, 32), "dim 48 is not a multiple of n_heads 5"),
        ((48, 128, 2, 6, 4, 96, 32), "n_heads 6 is not a multiple of n_kv_heads 4"),
        ((48, 128, 2, 16, 16, 96, 32), "head size 3 is odd"),
        ((48, 128, 0, 6, 2, 96, 32), "n_layers must be from 1"),
        ((48, 128, 2, 6, 2, 0, 32), "vocab_size must be from 1"),
    ):
        with pytest.raises(ValueError, match=message):
            llama2c.parse_header(struct.pack("<7i", *words))
    data = llama2c.synthetic_checkpoint(llama2c.synthetic_config(), 3)
    with pytest.raises(ValueError, match=f"{len(data) - 1} bytes, but Config"):
        llama2c.read_checkpoint(data[:-1])


def test_synthetic_checkpoint_is_seeded_and_holds_the_rotary_tables():
    config = llama2c.synthetic_config()
    assert (config.head_size, config.kv_dim, config.kv_mul) == (8, 16, 3)
    assert not config.shared_classifier
    data = llama2c.synthetic_checkpoint(config, llama2c.SYNTHETIC_SEED)
    assert len(data) == llama2c.checkpoint_bytes(config)
    assert data == llama2c.synthetic_checkpoint(config, llama2c.SYNTHETIC_SEED)
    assert data[28:] != llama2c.synthetic_checkpoint(config, llama2c.SYNTHETIC_SEED + 1)[28:]
    parsed, tensors = llama2c.read_checkpoint(data)
    assert parsed == config
    half = config.head_size // 2
    for pos in range(config.seq_len):
        for j in range(half):
            angle = pos * 10000.0 ** (-(2 * j) / config.head_size)
            assert tensors["freq_cis_real"][pos * half + j] == f32(math.cos(angle))
            assert tensors["freq_cis_imag"][pos * half + j] == f32(math.sin(angle))
    for name, values in tensors.items():
        if name.startswith("rms_"):
            assert all(0.5 <= value <= 1.5 for value in values), name
        elif name == "token_embedding_table":
            assert all(-1.0 <= value <= 1.0 for value in values)
    bound = 1.0 / math.sqrt(config.hidden_dim)
    assert all(-bound <= value <= bound for value in tensors["w2"])
    assert tensors["wcls"] != tensors["token_embedding_table"]
    shared = llama2c.synthetic_config(shared_classifier=True)
    _, shared_tensors = llama2c.read_checkpoint(llama2c.synthetic_checkpoint(shared, 3))
    assert shared_tensors["wcls"] is shared_tensors["token_embedding_table"]


# --- operations, bit for bit -------------------------------------------------


def test_matmul_accumulates_each_row_in_order_without_fusing():
    one_and_a_bit = 1.0 + 2.0**-12
    w = [1.0, 2.0**-24, 2.0**-24, 1.0, one_and_a_bit, 0.0]
    x = [1.0, 1.0, 1.0]
    w2 = [1.0, one_and_a_bit]
    x2 = [-1.0, one_and_a_bit]
    # Row 0: 1 + 2**-24 rounds to 1 twice; one rounding at the end, or the
    # small terms first, would give 1 + 2**-23.
    # Row 1: 1 + (1 + 2**-12) = 2 + 2**-12 exactly.
    assert llama2c_oracle.matmul(x, w, 0, 3, 2) == [1.0, 2.0 + 2.0**-12]
    assert f32(1.0 + 2.0**-23) != 1.0
    # The product is rounded before the sum: (1 + 2**-12)**2 rounds to
    # 1 + 2**-11, so the row is 2**-11; a fused multiply-add keeps 2**-24.
    assert llama2c_oracle.matmul(x2, w2, 0, 2, 1) == [2.0**-11]
    assert -1.0 + one_and_a_bit * one_and_a_bit == 2.0**-11 + 2.0**-24


def test_rmsnorm_adds_the_epsilon_and_scales_x_before_the_weight():
    generator = __import__("random").Random(5)
    x = [f32(generator.uniform(-3.0, 3.0)) for _ in range(48)]
    w = [f32(generator.uniform(0.5, 1.5)) for _ in range(50)]
    ss = 0.0
    for value in x:
        ss = f32(ss + f32(value * value))
    ss = f32(ss / 48.0)
    ss = f32(ss + f32(1e-5))
    ss = f32(1.0 / binary32.sqrt_f32(ss))
    expected = [f32(w[2 + j] * f32(ss * x[j])) for j in range(48)]
    assert llama2c_oracle.rmsnorm(x, w, 2) == expected
    assert expected != [f32(f32(w[2 + j] * ss) * x[j]) for j in range(48)]
    # The epsilon decides the scale of a tiny vector.
    tiny = [1e-3, -2e-3]
    scale = f32(1.0 / binary32.sqrt_f32(f32(f32(f32(f32(1e-3 * 1e-3) + f32(4e-6)) / 2.0)
                                              + f32(1e-5))))
    assert llama2c_oracle.rmsnorm(tiny, [1.0, 1.0], 0) == [f32(scale * 1e-3), f32(scale * -2e-3)]
    assert scale < 300.0 < 1.0 / math.sqrt(2.5e-6)


def test_softmax_uses_the_kernel_exponential_and_sums_in_order():
    # Scores whose exponentials differ between binary32.exp_f32 and a
    # correctly rounded exponential.
    candidates = [f32(-k / 64.0) for k in range(1, 4000)]
    differing = [x for x in candidates if binary32.exp_f32(x) != f32(math.exp(x))]
    assert differing
    scores = [0.0] + differing[:7]
    exps = [binary32.exp_f32(f32(value - 0.0)) for value in scores]
    total = 0.0
    for value in exps:
        total = f32(total + value)
    assert llama2c_oracle.softmax(scores) == [f32(value / total) for value in exps]
    shifted = [f32(value + 3.25) for value in scores[::-1]]
    largest = max(shifted)
    exps = [binary32.exp_f32(f32(value - largest)) for value in shifted]
    total = 0.0
    for value in exps:
        total = f32(total + value)
    assert llama2c_oracle.softmax(shifted) == [f32(value / total) for value in exps]


def test_argmax_takes_the_first_largest():
    assert llama2c_oracle.argmax([0.5, 2.0, -1.0, 2.0, 1.0]) == 1
    assert llama2c_oracle.argmax([3.0]) == 0


def test_swiglu_gate_is_written_as_llama2c_writes_it():
    generator = __import__("random").Random(9)
    hb = [f32(generator.uniform(-6.0, 6.0)) for _ in range(256)]
    hb2 = [f32(generator.uniform(-2.0, 2.0)) for _ in range(256)]
    expected = []
    other = []
    for v, g in zip(hb, hb2):
        gate = f32(1.0 / f32(1.0 + binary32.exp_f32(-v)))
        expected.append(f32(f32(v * gate) * g))
        other.append(f32(f32(v / f32(1.0 + binary32.exp_f32(-v))) * g))
    assert llama2c_oracle.swiglu(hb, hb2) == expected
    assert expected != other
    with pytest.raises(OverflowError):
        llama2c_oracle.swiglu([-90.0], [1.0])


def test_rope_reads_the_table_column_of_each_pair_and_spares_k_past_kv_dim():
    config = llama2c.synthetic_config()
    cosines, sines = llama2c.rope_tables(config)
    pos = 7
    q = [f32(0.25 * i - 3.0) for i in range(config.dim)]
    k = [f32(1.5 - 0.125 * i) for i in range(config.kv_dim)]
    want_q = list(q)
    want_k = list(k)
    for vec in (want_q, want_k):
        for i in range(0, len(vec), 2):
            column = pos * 4 + (i % 8) // 2
            c, s = cosines[column], sines[column]
            v0, v1 = vec[i], vec[i + 1]
            vec[i] = f32(f32(v0 * c) - f32(v1 * s))
            vec[i + 1] = f32(f32(v0 * s) + f32(v1 * c))
    llama2c_oracle.rope(q, k, cosines, sines, pos, config.head_size)
    assert (q, k) == (want_q, want_k)


def test_attention_maps_query_heads_to_their_shared_key_head():
    config = llama2c.synthetic_config()
    generator = __import__("random").Random(11)
    pos = 4
    q = [f32(generator.uniform(-1.0, 1.0)) for _ in range(config.dim)]
    size = config.seq_len * config.kv_dim
    keys = [f32(generator.uniform(-1.0, 1.0)) for _ in range(size)]
    values = [f32(generator.uniform(-1.0, 1.0)) for _ in range(size)]
    root = binary32.sqrt_f32(8.0)
    expected = [0.0] * config.dim
    for h in range(config.n_heads):
        kvh = (h // 3) * 8
        scores = []
        for t in range(pos + 1):
            score = 0.0
            for i in range(8):
                score = f32(score + f32(q[h * 8 + i] * keys[t * 16 + kvh + i]))
            scores.append(f32(score / root))
        att = llama2c_oracle.softmax(scores)
        for i in range(8):
            acc = 0.0
            for t in range(pos + 1):
                acc = f32(acc + f32(att[t] * values[t * 16 + kvh + i]))
            expected[h * 8 + i] = acc
    assert llama2c_oracle.attention(q, keys, values, pos, config) == expected


# --- the model against a binary64 implementation of run.c ----------------------


class _Binary64RunC:
    """run.c's forward pass in binary64, reading the file by itself and
    rotating with math.cos and math.sin instead of the file's tables."""

    def __init__(self, data: bytes) -> None:
        words = struct.unpack_from("<7i", data, 0)
        self.dim, self.hidden, self.layers, self.heads, self.kv_heads, vocab, self.seq_len = words
        self.vocab = abs(vocab)
        offsets, floats = _run_c_offsets(*words)
        everything = struct.unpack_from(f"<{floats}f", data, 28)
        self.w = {
            name: everything[start:start + count] for name, (start, count) in offsets.items()
        }
        if vocab > 0:
            self.w["wcls"] = self.w["token_embedding_table"]
        self.head_size = self.dim // self.heads
        self.kv_dim = self.kv_heads * self.head_size
        self.keys = [[0.0] * (self.seq_len * self.kv_dim) for _ in range(self.layers)]
        self.values = [[0.0] * (self.seq_len * self.kv_dim) for _ in range(self.layers)]

    @staticmethod
    def _matmul(x, w, base, n, d):
        return [sum(w[base + i * n + j] * x[j] for j in range(n)) for i in range(d)]

    @staticmethod
    def _rmsnorm(x, w, base):
        scale = 1.0 / math.sqrt(sum(v * v for v in x) / len(x) + 1e-5)
        return [w[base + j] * scale * x[j] for j in range(len(x))]

    def forward(self, token, pos):
        dim, hs, kv_dim, w = self.dim, self.head_size, self.kv_dim, self.w
        x = list(w["token_embedding_table"][token * dim:(token + 1) * dim])
        for layer in range(self.layers):
            xb = self._rmsnorm(x, w["rms_att_weight"], layer * dim)
            q = self._matmul(xb, w["wq"], layer * dim * dim, dim, dim)
            k = self._matmul(xb, w["wk"], layer * dim * kv_dim, dim, kv_dim)
            v = self._matmul(xb, w["wv"], layer * dim * kv_dim, dim, kv_dim)
            for i in range(0, dim, 2):
                head_dim = i % hs
                angle = pos * (1.0 / 10000.0 ** (head_dim / hs))
                c, s = math.cos(angle), math.sin(angle)
                for vec in ((q, k) if i < kv_dim else (q,)):
                    v0, v1 = vec[i], vec[i + 1]
                    vec[i] = v0 * c - v1 * s
                    vec[i + 1] = v0 * s + v1 * c
            self.keys[layer][pos * kv_dim:(pos + 1) * kv_dim] = k
            self.values[layer][pos * kv_dim:(pos + 1) * kv_dim] = v
            xb = [0.0] * dim
            for h in range(self.heads):
                kvh = (h // (self.heads // self.kv_heads)) * hs
                scores = [
                    sum(q[h * hs + i] * self.keys[layer][t * kv_dim + kvh + i] for i in range(hs))
                    / math.sqrt(hs)
                    for t in range(pos + 1)
                ]
                top = max(scores)
                exps = [math.exp(score - top) for score in scores]
                att = [e / sum(exps) for e in exps]
                for i in range(hs):
                    xb[h * hs + i] = sum(
                        att[t] * self.values[layer][t * kv_dim + kvh + i] for t in range(pos + 1)
                    )
            out = self._matmul(xb, w["wo"], layer * dim * dim, dim, dim)
            x = [a + b for a, b in zip(x, out)]
            xb = self._rmsnorm(x, w["rms_ffn_weight"], layer * dim)
            hb = self._matmul(xb, w["w1"], layer * dim * self.hidden, dim, self.hidden)
            hb2 = self._matmul(xb, w["w3"], layer * dim * self.hidden, dim, self.hidden)
            hb = [a / (1.0 + math.exp(-a)) * b for a, b in zip(hb, hb2)]
            out = self._matmul(hb, w["w2"], layer * dim * self.hidden, self.hidden, dim)
            x = [a + b for a, b in zip(x, out)]
        x = self._rmsnorm(x, w["rms_final_weight"], 0)
        return self._matmul(x, w["wcls"], 0, dim, self.vocab)


def _compare_with_binary64(config, seed, steps, reduction=llama2c_oracle.SEQUENTIAL):
    data = llama2c.synthetic_checkpoint(config, seed)
    oracle = llama2c_oracle.Oracle.from_bytes(data, reduction)
    produced, rows = oracle.generate(PROMPT, steps)
    reference = _Binary64RunC(data)
    fed = PROMPT + produced
    worst = 0.0
    gaps = []
    for pos, row in enumerate(rows):
        assert all(f32(value) == value for value in row)
        want = reference.forward(fed[pos], pos)
        worst = max(worst, max(abs(a - b) for a, b in zip(row, want)))
        if pos >= len(PROMPT) - 1:
            ranked = sorted(range(len(want)), key=lambda index: -want[index])
            assert ranked[0] == fed[pos + 1]
            gaps.append(want[ranked[0]] - want[ranked[1]])
    return produced, rows, worst, gaps


def test_synthetic_model_generation_equals_run_c_in_binary64():
    config = llama2c.synthetic_config()
    produced, rows, worst, gaps = _compare_with_binary64(config, llama2c.SYNTHETIC_SEED, 32)
    assert len(rows) == 32 and len(produced) == 32 - (len(PROMPT) - 1)
    # A sequence that is not one repeated token, with no BOS before the end.
    assert len(set(produced)) >= 10 and llama2c.BOS not in produced
    # Binary32 rounding moves no logit by more than 2e-6 (5.9e-7 on this
    # model), and no generated token was decided by less than 100 times that.
    assert worst < 2e-6
    assert min(gaps) > 100 * 2e-6


def test_shared_classifier_model_equals_run_c_in_binary64():
    config = llama2c.synthetic_config(shared_classifier=True)
    produced, rows, worst, gaps = _compare_with_binary64(config, 3, 8)
    assert len(rows) == 8
    # Logits up to about 24 here; the difference was 4.4e-6.
    assert worst < 2e-5
    assert min(gaps) > 100 * 2e-5


# --- the LANES reduction (E5) ------------------------------------------------


def _butterfly_lane_zero(partial):
    """Lane 0's sum after the masks 16, 8, 4, 2 and 1, written as the tree of
    additions it is: at each step a lane adds the partner its mask names."""
    def value(lane, steps):
        if not steps:
            return partial[lane]
        mask = steps[-1]
        return f32(value(lane, steps[:-1]) + value(lane ^ mask, steps[:-1]))
    return value(0, (16, 8, 4, 2, 1))


def test_lane_sum_adds_each_lanes_terms_in_order_then_xor_partners():
    # One then 63 halves of an ulp: in order each rounds away (ties to even),
    # while in lanes 1 to 31 they pair up first.
    halves = [1.0] + [2.0**-24] * 63
    assert llama2c_oracle.lane_sum(halves) == f32(1.0 + 31 * 2.0**-23) != 1.0
    # Seed 5 gives terms on which the order, and the order of the masks,
    # change the sum.
    generator = __import__("random").Random(5)
    terms = [f32(generator.uniform(-1.0, 1.0)) for _ in range(77)]
    partial = [0.0] * 32
    for index, term in enumerate(terms):
        partial[index % 32] = f32(partial[index % 32] + term)
    expected = _butterfly_lane_zero(partial)
    assert llama2c_oracle.lane_sum(terms) == expected
    sequential = 0.0
    for term in terms:
        sequential = f32(sequential + term)
    assert expected != sequential
    reversed_masks = list(partial)
    for mask in (1, 2, 4, 8, 16):
        reversed_masks = [f32(reversed_masks[lane] + reversed_masks[lane ^ mask]) for lane in range(32)]
    assert expected != reversed_masks[0]
    # Fewer terms than lanes: the empty lanes add 0.0.
    assert llama2c_oracle.lane_sum([1.0, 2.0**-24, 2.0**-24]) == f32(f32(1.0 + 2.0**-24) + 2.0**-24)


def test_lane_largest_starts_every_lane_from_the_first_value():
    values = [f32(-5.0 + index * 0.25) for index in range(40)][::-1]
    assert llama2c_oracle.lane_largest(values) == [values[0]] * 32
    few = [1.0, 3.0, -2.0]
    assert llama2c_oracle.lane_largest(few) == [3.0] * 32
    late = [0.0] * 70
    late[69] = 2.5
    assert llama2c_oracle.lane_largest(late) == [2.5] * 32


def test_lanes_softmax_and_matmul_follow_the_lane_order():
    generator = __import__("random").Random(13)
    scores = [f32(generator.uniform(-8.0, 8.0)) for _ in range(45)]
    largest = max(scores)
    exps = [binary32.exp_f32(f32(value - largest)) for value in scores]
    total = llama2c_oracle.lane_sum(exps)
    assert llama2c_oracle.softmax(scores, llama2c_oracle.LANES) == [f32(e / total) for e in exps]
    x = [f32(generator.uniform(-2.0, 2.0)) for _ in range(70)]
    w = [f32(generator.uniform(-2.0, 2.0)) for _ in range(140)]
    rows = llama2c_oracle.matmul(x, w, 0, 70, 2, llama2c_oracle.LANES)
    assert rows == [
        llama2c_oracle.lane_sum([f32(w[row * 70 + j] * x[j]) for j in range(70)])
        for row in range(2)
    ]
    assert rows != llama2c_oracle.matmul(x, w, 0, 70, 2)
    norm = llama2c_oracle.rmsnorm(x, w, 3, llama2c_oracle.LANES)
    ss = llama2c_oracle.lane_sum([f32(value * value) for value in x])
    ss = f32(1.0 / binary32.sqrt_f32(f32(f32(ss / 70.0) + f32(1e-5))))
    assert norm == [f32(w[3 + j] * f32(ss * x[j])) for j in range(70)]
    with pytest.raises(ValueError, match="unknown reduction 'tree'"):
        llama2c_oracle.Oracle(llama2c.synthetic_config(), {}, "tree")


def test_lanes_generation_equals_run_c_in_binary64_and_the_sequential_tokens():
    config = llama2c.synthetic_config()
    produced, rows, worst, gaps = _compare_with_binary64(
        config, llama2c.SYNTHETIC_SEED, 32, llama2c_oracle.LANES,
    )
    sequential, sequential_rows, _, _ = _compare_with_binary64(
        config, llama2c.SYNTHETIC_SEED, 32,
    )
    assert produced == sequential
    # The order changes every row's bits, by at most 6e-7 on this model.
    assert all(row != other for row, other in zip(rows, sequential_rows))
    assert worst < 2e-6
    assert min(gaps) > 100 * 2e-6


def test_generation_feeds_the_prompt_then_takes_argmax_and_stops_at_bos():
    data = llama2c.synthetic_checkpoint(llama2c.synthetic_config(), llama2c.SYNTHETIC_SEED)
    produced, rows = llama2c_oracle.Oracle.from_bytes(data).generate(PROMPT, 10)
    assert len(rows) == 10
    assert produced == [llama2c_oracle.argmax(row) for row in rows[len(PROMPT) - 1:]]
    # Logits do not depend on the oracle's history beyond the KV cache.
    again = llama2c_oracle.Oracle.from_bytes(data)
    for pos, token in enumerate((PROMPT + produced)[:10]):
        assert again.forward(token, pos) == rows[pos]
    # A next token equal to BOS ends the generation, as in run.c, even when
    # the prompt supplies it.
    produced, rows = llama2c_oracle.Oracle.from_bytes(data).generate([5, llama2c.BOS, 9], 10)
    assert (produced, len(rows)) == ([], 1)
    oracle = llama2c_oracle.Oracle.from_bytes(data)
    with pytest.raises(ValueError, match="the prompt is empty"):
        oracle.generate([], 4)
    with pytest.raises(ValueError, match="33 steps exceed the context of 32"):
        oracle.generate(PROMPT, 33)
    with pytest.raises(ValueError, match="token 96 is outside the vocabulary of 96"):
        oracle.forward(96, 0)
    with pytest.raises(ValueError, match="position 32 is outside the context of 32"):
        oracle.forward(3, 32)
