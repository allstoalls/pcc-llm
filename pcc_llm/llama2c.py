"""llama2.c checkpoints (M5, E3).

A checkpoint has llama2.c's layout, the one ``read_checkpoint`` in its
``run.c`` reads: seven little-endian int32 header words (``dim``,
``hidden_dim``, ``n_layers``, ``n_heads``, ``n_kv_heads``, ``vocab_size``,
``seq_len``), then little-endian binary32 tensors in the order of
``weight_layout``. A negative ``vocab_size`` means the classifier has its own
weights after the rotary tables; otherwise it shares the token embedding.

The two rotary tables (``freq_cis_real`` and ``freq_cis_imag``, one row of
``head_size / 2`` values per position) are the host tables a kernel reads, so
no kernel computes a cosine or a sine. ``run.c`` skips them and computes the
rotation itself; the oracle (``llama2c_oracle``) and the engine (``engine``)
read them from the file. ``rope_tables`` gives the values
``synthetic_checkpoint`` stores: the cosine and sine of
``pos * 10000 ** (-2 j / head_size)``, computed in binary64 and rounded once
to binary32.

This module does no binary32 arithmetic of its own, so a compiled program can
import it; the engine reads its checkpoints with it.
"""

from __future__ import annotations

import math
import random
import struct

HEADER_WORDS = 7
HEADER_BYTES = HEADER_WORDS * 4
FLOAT_BYTES = 4
BOS = 1
"""Token 1 begins a sequence; llama2.c's generation stops when it is next."""
ROPE_THETA = 10000.0
SYNTHETIC_SEED = 20261206
"""The seed of the E3 model's weights."""


def _binary32(value: float) -> float:
    """``value`` rounded to binary32, to nearest even."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


class Config:
    """The seven header words and the sizes derived from them."""

    def __init__(
        self, dim: int, hidden_dim: int, n_layers: int, n_heads: int,
        n_kv_heads: int, vocab_size: int, seq_len: int, shared_classifier: bool = True,
    ) -> None:
        for name, value in (
            ("dim", dim), ("hidden_dim", hidden_dim), ("n_layers", n_layers),
            ("n_heads", n_heads), ("n_kv_heads", n_kv_heads),
            ("vocab_size", vocab_size), ("seq_len", seq_len),
        ):
            if not isinstance(value, int) or value < 1 or value > 2**31 - 1:
                raise ValueError(f"llama2.c config: {name} must be from 1 to 2**31 - 1, not {value!r}")
        if dim % n_heads != 0:
            raise ValueError(f"llama2.c config: dim {dim} is not a multiple of n_heads {n_heads}")
        if n_heads % n_kv_heads != 0:
            raise ValueError(
                f"llama2.c config: n_heads {n_heads} is not a multiple of n_kv_heads {n_kv_heads}"
            )
        if (dim // n_heads) % 2 != 0:
            raise ValueError(f"llama2.c config: head size {dim // n_heads} is odd")
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.shared_classifier = shared_classifier
        self.head_size = dim // n_heads
        self.kv_dim = n_kv_heads * self.head_size
        self.kv_mul = n_heads // n_kv_heads

    def header(self) -> bytes:
        vocab = self.vocab_size if self.shared_classifier else -self.vocab_size
        return struct.pack(
            "<7i", self.dim, self.hidden_dim, self.n_layers, self.n_heads,
            self.n_kv_heads, vocab, self.seq_len,
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Config) and self.header() == other.header()

    def __repr__(self) -> str:
        return (
            f"Config(dim={self.dim}, hidden_dim={self.hidden_dim}, n_layers={self.n_layers}, "
            f"n_heads={self.n_heads}, n_kv_heads={self.n_kv_heads}, "
            f"vocab_size={self.vocab_size}, seq_len={self.seq_len}, "
            f"shared_classifier={self.shared_classifier})"
        )


def synthetic_config(shared_classifier: bool = False) -> Config:
    """The E3 model: two layers of width 48, six query heads sharing two key
    and value heads (head size 8), a hidden width of 128, 96 tokens and a
    context of 32 positions. Its classifier has its own weights: with random
    weights, a classifier shared with the embedding makes the model repeat
    its input token."""
    return Config(48, 128, 2, 6, 2, 96, 32, shared_classifier)


def parse_header(data) -> Config:
    """The config of a checkpoint from its first ``HEADER_BYTES`` bytes."""
    if len(data) < HEADER_BYTES:
        raise ValueError(
            f"llama2.c checkpoint: {len(data)} bytes is shorter than the {HEADER_BYTES}-byte header"
        )
    dim, hidden, layers, heads, kv_heads, vocab, seq_len = struct.unpack_from("<7i", data, 0)
    return Config(dim, hidden, layers, heads, kv_heads, abs(vocab), seq_len, vocab > 0)


def weight_layout(config: Config) -> list[tuple[str, int, int]]:
    """``(name, byte offset, element count)`` of each tensor, in file order.

    Layer tensors hold every layer, layer after layer; a matrix of ``d`` rows
    and ``n`` columns is row-major, ``w[i * n + j]``.
    """
    c = config
    layers = c.n_layers
    entries = [
        ("token_embedding_table", c.vocab_size * c.dim),
        ("rms_att_weight", layers * c.dim),
        ("wq", layers * c.dim * c.dim),
        ("wk", layers * c.dim * c.kv_dim),
        ("wv", layers * c.dim * c.kv_dim),
        ("wo", layers * c.dim * c.dim),
        ("rms_ffn_weight", layers * c.dim),
        ("w1", layers * c.hidden_dim * c.dim),
        ("w2", layers * c.dim * c.hidden_dim),
        ("w3", layers * c.hidden_dim * c.dim),
        ("rms_final_weight", c.dim),
        ("freq_cis_real", c.seq_len * (c.head_size // 2)),
        ("freq_cis_imag", c.seq_len * (c.head_size // 2)),
    ]
    if not c.shared_classifier:
        entries.append(("wcls", c.vocab_size * c.dim))
    layout = []
    offset = HEADER_BYTES
    for name, count in entries:
        layout.append((name, offset, count))
        offset += count * FLOAT_BYTES
    return layout


def checkpoint_bytes(config: Config) -> int:
    name, offset, count = weight_layout(config)[-1]
    return offset + count * FLOAT_BYTES


def rope_tables(config: Config) -> tuple[list[float], list[float]]:
    """The cosine and sine tables, ``seq_len`` rows of ``head_size / 2``."""
    half = config.head_size // 2
    cosines = []
    sines = []
    for pos in range(config.seq_len):
        for j in range(half):
            angle = pos * ROPE_THETA ** (-(2 * j) / config.head_size)
            cosines.append(_binary32(math.cos(angle)))
            sines.append(_binary32(math.sin(angle)))
    return cosines, sines


def synthetic_checkpoint(config: Config, seed: int) -> bytes:
    """A checkpoint of ``config`` whose weights come from ``random.Random(seed)``.

    A matrix with ``n`` columns is uniform in ``[-1/sqrt(n), 1/sqrt(n)]``, the
    embedding uniform in ``[-1, 1]`` and each RMSNorm weight uniform in
    ``[0.5, 1.5]``, all rounded to binary32; the rotary tables are
    ``rope_tables``.
    """
    generator = random.Random(seed)
    c = config
    columns = {
        "wq": c.dim, "wk": c.dim, "wv": c.dim, "wo": c.dim,
        "w1": c.dim, "w2": c.hidden_dim, "w3": c.dim, "wcls": c.dim,
    }
    cosines, sines = rope_tables(config)
    parts = [config.header()]
    for name, offset, count in weight_layout(config):
        if name == "freq_cis_real":
            values = cosines
        elif name == "freq_cis_imag":
            values = sines
        elif name.startswith("rms_"):
            values = [_binary32(generator.uniform(0.5, 1.5)) for _ in range(count)]
        elif name == "token_embedding_table":
            values = [_binary32(generator.uniform(-1.0, 1.0)) for _ in range(count)]
        else:
            bound = 1.0 / math.sqrt(columns[name])
            values = [_binary32(generator.uniform(-bound, bound)) for _ in range(count)]
        parts.append(struct.pack(f"<{count}f", *values))
    return b"".join(parts)


def read_checkpoint(data) -> tuple[Config, dict[str, tuple[float, ...]]]:
    """The config and every tensor of a checkpoint held in ``data``."""
    config = parse_header(data)
    size = checkpoint_bytes(config)
    if len(data) < size:
        raise ValueError(
            f"llama2.c checkpoint: {len(data)} bytes, but {config!r} needs {size}"
        )
    tensors = {}
    for name, offset, count in weight_layout(config):
        tensors[name] = struct.unpack_from(f"<{count}f", data, offset)
    if config.shared_classifier:
        tensors["wcls"] = tensors["token_embedding_table"]
    return config, tensors
