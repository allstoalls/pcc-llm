"""The local-model engine: a llama2.c model run by ``@gpu.kernel`` code (M5, E4, E5).

``engine_open`` maps a checkpoint (``llama2c``) read-only with
``gpu.map_file`` and binds every weight tensor where it lies in the file,
with no copy. The activations and the KV cache are device tensors. One
position runs as a chain of kernel launches over them, and every operation
rounds to binary32 in the order ``llama2c_oracle`` documents for its
``LANES`` reduction, so the logits equal the oracle's bit for bit. A
matrix-vector product runs one group of 32 threads per row, RMSNorm one
group, and attention one group per head: each sum is split over the 32
lanes, lane ``l`` adding the terms at ``l``, ``l + 32``, ... in order, and
the lanes' partial sums are then combined by ``gpu.shuffle_xor`` with masks
16, 8, 4, 2 and 1, which leaves every lane with the same sum. The other
kernels have one thread per output element. Only the logits are read back,
for greedy decoding on the host. The engine owner label is
``pcc-inprocess``: it runs in the process that imports it.

The interface is L3's (PCC's docs/design/pcc-local-model-architecture.md):

- ``engine_open(model_path, record_logits=False, tokenizer_path=None, bias=None)``
  opens a checkpoint and, when ``tokenizer_path`` is given, its llama2.c
  ``tokenizer.bin`` (``llama2c_tokenizer``), read for the checkpoint's
  ``vocab_size``. The files' exceptions are ``open()``'s; a short or
  malformed file raises ``ValueError``.
- ``engine_limits(engine)`` reports the context window (the checkpoint's
  ``seq_len``), the largest output budget (one position less, for the
  prompt's first token) and one slot.
- ``engine_tokenize(engine, text)`` gives the prompt tokens of ``text`` as
  llama2.c's generation makes them, ``encode(text, bos=1, eos=0)``, and
  ``engine_detokenize(engine, prev, token)`` the bytes ``token`` stands for
  after ``prev``, ``run.c``'s ``decode``. Both raise ``NoTokenizer`` when the
  engine was opened without a tokenizer: a llama2.c checkpoint has none of
  its own.
- ``engine_prefill(engine, tokens, max_tokens)`` starts a sequence and runs
  the prompt. A prompt whose tokens and output budget exceed the window
  raises ``ContextExceeded`` before anything runs; the prompt is never
  truncated, and the refusal leaves the engine as it was.
  The prompt runs from its first position whose key and value are not
  already in the cache: the cache keeps every position an earlier sequence
  ran, through a cancel or a refusal, until a later sequence runs a
  different token at that position. The key and value of a position depend
  only on the tokens up to it, so a prompt that extends an earlier sequence
  or shares its beginning runs only its new positions, and every logit is
  the one a run from position 0 gives. The last prompt token always runs:
  its logits choose the first token. Earlier prompt rows skip the final
  normalization, classifier and logit readback unless recording. The optional
  cancel callback is checked before each uncached prompt position. A true
  result raises PrefillCancelled. The completed prefix stays reusable.
- ``engine_decode(engine, sampling="greedy", allowed=None)`` returns the
  next token, the first index of the largest logit, or None at the end: when
  that token is BOS, when ``max_tokens`` tokens have been returned, or after
  ``engine_cancel``. A returned token is run at the next call, so the last
  one is never run, as in llama2.c's generation. With ``allowed``, a list of
  token ids, the token is the first index of the largest logit among them.
  An empty list or an id outside the vocabulary raises ``ValueError``
  before anything runs.
- ``engine_grammar(engine, schema)`` compiles a JSON schema (``grammar``)
  for the engine's tokenizer; without one it raises ``NoTokenizer``.
- ``engine_decode_value(engine, grammar)`` decodes the current sequence with
  only the tokens that keep to the grammar, from the last token run or
  returned, and returns the ``grammar.Constraint`` it followed. When the
  value is complete, it ends the sequence as ``engine_cancel`` does, so the
  value's last token is never run. If the sequence ends first, the value is
  incomplete: ``grammar.constraint_complete`` tells which.
- ``engine_identity(engine)`` reports the engine's ``trace.Identity``: the
  SHA-256 of the checkpoint and of the tokenizer file (None without one),
  computed when the engine is opened, and ``ENGINE_REVISION``.
- ``engine_run(engine, prompt, max_tokens, schema=None)`` runs one greedy
  call and returns its ``trace.Trace``. It prefills ``prompt`` and decodes
  until the sequence ends, or, with ``schema``, decodes one value as
  ``engine_decode_value`` does. A schema outside the grammar's subset raises
  ``ValueError`` before anything runs. The call ends its sequence.
- ``engine_replay(engine, trace)`` runs a trace's call again and returns the
  new trace. A trace of another identity raises ``trace.IdentityMismatch``
  before anything runs. On an engine of the same identity, the replay returns
  the recorded tokens, whatever the cache holds.
- ``engine_cancel(engine)`` ends the current sequence; the engine stays open.
- ``engine_counters(engine)`` reports what the engine has done since it was
  opened: sequences started, their prompt tokens, how many of those were
  taken from the cache, tokens returned, positions run on the device and
  prompts refused with ``ContextExceeded``.
- ``engine_close(engine)`` releases the device tensors and the mapping. A
  later call other than ``engine_close`` raises ``ValueError``.

With ``record_logits``, the engine keeps the logits of every position the
current sequence ran in ``engine.rows``, as the little-endian binary32 bytes
the device wrote. Positions taken from the cache have no row.
"""

from __future__ import annotations

import math
import struct
from typing import Optional

from pcc import gpu
from pcc_llm import llama2c
from pcc_llm.attention_bias import AttentionBias, bias_revision, bind_bias
from pcc_llm.grammar import (
    Constraint,
    Grammar,
    TokenGrammar,
    compile_schema,
    constraint_advance,
    constraint_allowed,
    constraint_complete,
    constraint_start,
    token_grammar,
)
from pcc_llm.llama2c_tokenizer import (
    Tokenizer,
    decode_token,
    encode_text,
    load_tokenizer,
)
from pcc_llm.trace import (
    Identity,
    Trace,
    file_sha256,
    identity_check,
    schema_copy,
)

ENGINE_OWNER = "pcc-inprocess"
# The revision of everything that decides a returned token besides the model
# and tokenizer files: the arithmetic, the decoding rules and the grammar. A
# change that can change a returned token takes the next number.
ENGINE_REVISION = "pcc-llm-engine-1"


class ContextExceeded(ValueError):
    """A prompt that, with its output budget, does not fit the window."""

    def __init__(self, tokens: int, max_tokens: int, window: int) -> None:
        super().__init__(
            f"{tokens} prompt tokens and an output budget of {max_tokens} "
            f"exceed the context window of {window}"
        )
        self.tokens = tokens
        self.max_tokens = max_tokens
        self.window = window


class PrefillCancelled(Exception):
    """The caller stopped prefill. Completed KV positions remain reusable."""


class NoTokenizer(ValueError):
    """The model has no tokenizer."""


class Limits:
    """What the engine can hold: tokens in its window, tokens it may
    generate for a one-token prompt, and sequences at a time."""

    def __init__(self, context_window: int, output_budget: int, slots: int) -> None:
        self.context_window = context_window
        self.output_budget = output_budget
        self.slots = slots


class Counters:
    """What an engine has done since it was opened.

    ``prefills`` counts the sequences ``engine_prefill`` started and
    ``prompt_tokens`` their prompt tokens, of which ``reused_tokens`` were
    taken from the cache. ``generated_tokens`` counts the tokens
    ``engine_decode`` returned. ``positions`` counts the positions run on the
    device. ``context_refusals`` counts the prompts refused with
    ``ContextExceeded``. ``logit_rows`` counts vocabulary projections read
    back, including intermediate prompt rows when recording."""

    def __init__(
        self, prefills: int, prompt_tokens: int, reused_tokens: int,
        generated_tokens: int, positions: int, context_refusals: int, logit_rows: int = 0,
    ) -> None:
        self.prefills = prefills
        self.prompt_tokens = prompt_tokens
        self.reused_tokens = reused_tokens
        self.generated_tokens = generated_tokens
        self.positions = positions
        self.context_refusals = context_refusals
        self.logit_rows = logit_rows


@gpu.kernel
def _embed(table: gpu.ptr_f32, x: gpu.ptr_f32, row: gpu.u32):
    i = gpu.thread_id_x()
    x[i] = table[row + i]


@gpu.kernel
def _rmsnorm(x: gpu.ptr_f32, w: gpu.ptr_f32, out: gpu.ptr_f32, size: gpu.u32):
    # One group of 32 threads.
    lane = gpu.lane_id()
    ss = 0.0
    for j in range(lane, size, 32):
        ss = ss + x[j] * x[j]
    other = gpu.shuffle_xor(ss, 16)
    ss = ss + other
    other = gpu.shuffle_xor(ss, 8)
    ss = ss + other
    other = gpu.shuffle_xor(ss, 4)
    ss = ss + other
    other = gpu.shuffle_xor(ss, 2)
    ss = ss + other
    other = gpu.shuffle_xor(ss, 1)
    ss = ss + other
    ss = ss / float(size)
    ss = ss + 1e-5
    ss = 1.0 / math.sqrt(ss)
    for i in range(lane, size, 32):
        out[i] = w[i] * (ss * x[i])


@gpu.kernel
def _matmul(x: gpu.ptr_f32, w: gpu.ptr_f32, out: gpu.ptr_f32, n: gpu.u32, at: gpu.u32):
    # One group of 32 threads per row.
    i = gpu.thread_id_y()
    lane = gpu.lane_id()
    row = i * n
    acc = 0.0
    for j in range(lane, n, 32):
        acc = acc + w[row + j] * x[j]
    other = gpu.shuffle_xor(acc, 16)
    acc = acc + other
    other = gpu.shuffle_xor(acc, 8)
    acc = acc + other
    other = gpu.shuffle_xor(acc, 4)
    acc = acc + other
    other = gpu.shuffle_xor(acc, 2)
    acc = acc + other
    other = gpu.shuffle_xor(acc, 1)
    acc = acc + other
    if lane == 0:
        out[at + i] = acc


@gpu.kernel
def _rope(
    q: gpu.ptr_f32, k: gpu.ptr_f32, cosines: gpu.ptr_f32, sines: gpu.ptr_f32,
    row: gpu.u32, head_size: gpu.u32, kv_dim: gpu.u32, k_at: gpu.u32,
):
    i = gpu.thread_id_x() * 2
    column = row + (i % head_size) // 2
    c = cosines[column]
    s = sines[column]
    v0 = q[i]
    v1 = q[i + 1]
    q[i] = v0 * c - v1 * s
    q[i + 1] = v0 * s + v1 * c
    if i < kv_dim:
        v0 = k[k_at + i]
        v1 = k[k_at + i + 1]
        k[k_at + i] = v0 * c - v1 * s
        k[k_at + i + 1] = v0 * s + v1 * c


@gpu.kernel
def _attention(
    q: gpu.ptr_f32, keys: gpu.ptr_f32, values: gpu.ptr_f32, att: gpu.ptr_f32,
    out: gpu.ptr_f32, positions: gpu.u32, head_size: gpu.u32, kv_dim: gpu.u32,
    kv_mul: gpu.u32, seq_len: gpu.u32,
    bias_start: gpu.u32, bias_stop: gpu.u32, bias_value: gpu.f32,
):
    # One group of 32 threads per head: the lanes take the positions in
    # turn for the scores and the softmax, and the output elements in turn
    # for the weighted sum of the values.
    h = gpu.thread_id_y()
    lane = gpu.lane_id()
    qh = h * head_size
    kvh = (h // kv_mul) * head_size
    base = h * seq_len
    for t in range(lane, positions, 32):
        kt = t * kv_dim + kvh
        score = 0.0
        for i in range(head_size):
            score = score + q[qh + i] * keys[kt + i]
        scaled = score / math.sqrt(float(head_size))
        if t >= bias_start and t < bias_stop:
            scaled = scaled + bias_value
        att[base + t] = scaled
    gpu.barrier()
    largest = att[base]
    for t in range(lane, positions, 32):
        if att[base + t] > largest:
            largest = att[base + t]
    other = gpu.shuffle_xor(largest, 16)
    if other > largest:
        largest = other
    other = gpu.shuffle_xor(largest, 8)
    if other > largest:
        largest = other
    other = gpu.shuffle_xor(largest, 4)
    if other > largest:
        largest = other
    other = gpu.shuffle_xor(largest, 2)
    if other > largest:
        largest = other
    other = gpu.shuffle_xor(largest, 1)
    if other > largest:
        largest = other
    total = 0.0
    for t in range(lane, positions, 32):
        e = math.exp(att[base + t] - largest)
        att[base + t] = e
        total = total + e
    other = gpu.shuffle_xor(total, 16)
    total = total + other
    other = gpu.shuffle_xor(total, 8)
    total = total + other
    other = gpu.shuffle_xor(total, 4)
    total = total + other
    other = gpu.shuffle_xor(total, 2)
    total = total + other
    other = gpu.shuffle_xor(total, 1)
    total = total + other
    for t in range(lane, positions, 32):
        att[base + t] = att[base + t] / total
    gpu.barrier()
    for i in range(lane, head_size, 32):
        acc = 0.0
        for t in range(positions):
            acc = acc + att[base + t] * values[t * kv_dim + kvh + i]
        out[qh + i] = acc


@gpu.kernel
def _add(x: gpu.ptr_f32, y: gpu.ptr_f32):
    i = gpu.thread_id_x()
    x[i] = x[i] + y[i]


@gpu.kernel
def _swiglu(hb: gpu.ptr_f32, hb2: gpu.ptr_f32):
    i = gpu.thread_id_x()
    value = hb[i]
    value = value * (1.0 / (1.0 + math.exp(-value)))
    hb[i] = value * hb2[i]


def _shared_prefix(cached: list[int], tokens: list[int], limit: int) -> int:
    """How many of the first ``limit`` tokens equal ``cached`` position by position."""
    count = 0
    while count < limit and count < len(cached) and cached[count] == tokens[count]:
        count = count + 1
    return count


def _argmax(data: bytes, count: int) -> int:
    """The first index of the largest of ``count`` binary32 values."""
    best = 0
    best_value = struct.unpack_from("<f", data, 0)[0]
    for index in range(1, count):
        value = struct.unpack_from("<f", data, index * 4)[0]
        if value > best_value:
            best = index
            best_value = value
    return best


def _argmax_allowed(data: bytes, allowed: list[int]) -> int:
    """The first index of the largest of the binary32 values at ``allowed``."""
    best = allowed[0]
    best_value = struct.unpack_from("<f", data, best * 4)[0]
    for index in allowed:
        value = struct.unpack_from("<f", data, index * 4)[0]
        if value > best_value or (value == best_value and index < best):
            best = index
            best_value = value
    return best


class Engine:
    """One llama2.c model on the device, with one sequence at a time."""

    def __init__(
        self, model_path: str, record_logits: bool, tokenizer_path: Optional[str],
        bias: Optional[AttentionBias] = None,
    ) -> None:
        with open(model_path, "rb") as f:
            header = f.read(llama2c.HEADER_BYTES)
        config = llama2c.parse_header(header)
        bound = bind_bias(config, bias)
        self._tokenizer: Optional[Tokenizer] = None
        tokenizer_digest: Optional[str] = None
        if tokenizer_path is not None:
            self._tokenizer = load_tokenizer(tokenizer_path, config.vocab_size)
            tokenizer_digest = file_sha256(tokenizer_path)
        self._identity = Identity(file_sha256(model_path), tokenizer_digest,
                                  bias_revision(ENGINE_REVISION, bound))
        mapping = gpu.map_file(model_path)
        size = llama2c.checkpoint_bytes(config)
        if len(mapping) < size:
            mapping.release()
            raise ValueError(
                f"llama2.c checkpoint: {len(mapping)} bytes, but {config!r} needs {size}"
            )
        self.config = config
        self.owner = ENGINE_OWNER
        self.record_logits = record_logits
        self.rows: list[bytes] = []
        self._mapping = mapping
        self._open = True
        self._tensors: list = []
        offsets: dict[str, int] = {}
        for name, offset, count in llama2c.weight_layout(config):
            offsets[name] = offset
        c = config
        dim = c.dim
        kv_dim = c.kv_dim
        hidden = c.hidden_dim
        half = c.head_size // 2
        self._embedding = self._weights(offsets, "token_embedding_table", 0, c.vocab_size * dim)
        self._rms_att = self._layers(offsets, "rms_att_weight", dim)
        self._wq = self._layers(offsets, "wq", dim * dim)
        self._wk = self._layers(offsets, "wk", kv_dim * dim)
        self._wv = self._layers(offsets, "wv", kv_dim * dim)
        self._wo = self._layers(offsets, "wo", dim * dim)
        self._rms_ffn = self._layers(offsets, "rms_ffn_weight", dim)
        self._w1 = self._layers(offsets, "w1", hidden * dim)
        self._w2 = self._layers(offsets, "w2", dim * hidden)
        self._w3 = self._layers(offsets, "w3", hidden * dim)
        self._rms_final = self._weights(offsets, "rms_final_weight", 0, dim)
        self._cosines = self._weights(offsets, "freq_cis_real", 0, c.seq_len * half)
        self._sines = self._weights(offsets, "freq_cis_imag", 0, c.seq_len * half)
        if c.shared_classifier:
            self._wcls = self._embedding
        else:
            self._wcls = self._weights(offsets, "wcls", 0, c.vocab_size * dim)
        self._allocate_state(llama2c.BOS)
        self._attention_bias = bound

    def _allocate_state(self, stop_token: int) -> None:
        c = self.config
        self._attention_bias = bind_bias(c, None)
        dim = c.dim
        kv_dim = c.kv_dim
        hidden = c.hidden_dim
        self._stop_token = stop_token
        self._logit_rows = 0
        self._x = self._zeros(dim)
        self._xb = self._zeros(dim)
        self._xb2 = self._zeros(dim)
        self._q = self._zeros(dim)
        self._hb = self._zeros(hidden)
        self._hb2 = self._zeros(hidden)
        self._att = self._zeros(c.n_heads * c.seq_len)
        self._logits = self._zeros(self._output_size())
        self._key_cache: list = []
        self._value_cache: list = []
        for layer in range(c.n_layers):
            self._key_cache.append(self._zeros(c.seq_len * kv_dim))
            self._value_cache.append(self._zeros(c.seq_len * kv_dim))
        self._pos = 0
        self._last: Optional[bytes] = None
        self._pending = -1
        self._remaining = 0
        # The token of every position whose key and value are in the cache.
        self._cached: list[int] = []
        self._prefills = 0
        self._prompt_tokens = 0
        self._reused_tokens = 0
        self._generated_tokens = 0
        self._positions = 0
        self._context_refusals = 0

    def _weights(self, offsets: dict[str, int], name: str, first: int, count: int):
        tensor = self._mapping.tensor(gpu.f32, offsets[name] + first * 4, count)
        self._tensors.append(tensor)
        return tensor

    def _layers(self, offsets: dict[str, int], name: str, per_layer: int) -> list:
        out = []
        for layer in range(self.config.n_layers):
            out.append(self._weights(offsets, name, layer * per_layer, per_layer))
        return out

    def _zeros(self, count: int):
        tensor = gpu.zeros(gpu.f32, count)
        self._tensors.append(tensor)
        return tensor

    def _check_open(self) -> None:
        if not self._open:
            raise ValueError("the engine is closed")

    def chat_template(self):
        return None

    def _output_size(self) -> int:
        if self._tokenizer is not None:
            return self._tokenizer.vocab_size
        return self.config.vocab_size

    def _no_tokenizer_message(self) -> str:
        return "a llama2.c checkpoint has no tokenizer"

    def limits(self) -> Limits:
        self._check_open()
        return Limits(self.config.seq_len, self.config.seq_len - 1, 1)

    def identity(self) -> Identity:
        self._check_open()
        return self._identity

    def prefill(self, tokens: list[int], max_tokens: int, cancel=None) -> None:
        self._check_open()
        c = self.config
        if len(tokens) == 0:
            raise ValueError("the prompt is empty")
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError(f"the output budget must be at least 1, not {max_tokens}")
        vocab = self._output_size()
        for token in tokens:
            if type(token) is not int or token < 0 or token >= vocab:
                raise ValueError(
                    f"token {token} is outside the vocabulary of {vocab}"
                )
        if len(tokens) + max_tokens > c.seq_len:
            self._context_refusals = self._context_refusals + 1
            raise ContextExceeded(len(tokens), max_tokens, c.seq_len)
        reused = _shared_prefix(self._cached, tokens, len(tokens) - 1)
        self._cached = self._cached[:reused]
        self.rows = []
        self._pos = reused
        self._last = None
        self._pending = -1
        self._remaining = max_tokens
        self._prefills = self._prefills + 1
        self._prompt_tokens = self._prompt_tokens + len(tokens)
        self._reused_tokens = self._reused_tokens + reused
        self._first_logits = len(tokens) - 1
        try:
            for token in tokens[reused:]:
                if cancel is not None and cancel():
                    raise PrefillCancelled("prefill cancelled")
                self._run(token)
        except Exception:
            # A position enters the cache only after all its launches succeed.
            # Never decode from a partially completed prompt.
            self._last = None
            self._remaining = 0
            raise

    def decode(self, sampling: str, allowed: Optional[list[int]]) -> Optional[int]:
        self._check_open()
        if sampling != "greedy":
            raise ValueError(f"sampling {sampling!r} is not supported; use 'greedy'")
        vocab = self._output_size()
        if allowed is not None:
            if len(allowed) == 0:
                raise ValueError("no token is allowed")
            for token in allowed:
                if type(token) is not int or token < 0 or token >= vocab:
                    raise ValueError(
                        f"token {token} is outside the vocabulary of {vocab}"
                    )
        last = self._last
        if last is None:
            raise ValueError("no sequence: engine_prefill starts one")
        if self._remaining == 0:
            return None
        if self._pending >= 0:
            self._run(self._pending)
            last = self._last
        if allowed is None:
            token = _argmax(last, vocab)
        else:
            token = _argmax_allowed(last, allowed)
        if token == self._stop_token:
            self._remaining = 0
            self._pending = -1
            return None
        self._pending = token
        self._remaining = self._remaining - 1
        self._generated_tokens = self._generated_tokens + 1
        return token

    def cancel(self) -> None:
        self._check_open()
        self._remaining = 0
        self._pending = -1

    def previous_token(self) -> int:
        """The token a value decoded next follows: the last one returned, or
        else the last one run."""
        self._check_open()
        if self._last is None:
            raise ValueError("no sequence: engine_prefill starts one")
        if self._pending >= 0:
            return self._pending
        return self._cached[len(self._cached) - 1]

    def counters(self) -> Counters:
        self._check_open()
        return Counters(
            self._prefills, self._prompt_tokens, self._reused_tokens,
            self._generated_tokens, self._positions, self._context_refusals, self._logit_rows,
        )

    def close(self) -> None:
        if not self._open:
            return
        self._open = False
        for tensor in self._tensors:
            tensor.release()
        self._tensors = []
        self._release_weights()

    def _release_weights(self) -> None:
        self._mapping.release()

    def _run(self, token: int) -> None:
        logits = self._forward(token, self._pos)
        self._cached.append(token)
        self._positions = self._positions + 1
        self._pos = self._pos + 1
        self._last = logits
        if len(logits) > 0:
            self._logit_rows = self._logit_rows + 1
        if self.record_logits:
            self.rows.append(logits)

    def _embed_token(self, token: int, dim: int) -> None:
        gpu.launch(_embed, self._embedding, self._x, token * dim, count=dim)

    def _normalize(self, weights, dim: int) -> None:
        gpu.launch(_rmsnorm, self._x, weights, self._xb, dim, count=32, group=32)

    def _project_into(self, x, weights, out, width: int, rows: int, at: int) -> None:
        gpu.launch(_matmul, x, weights, out, width, at, count=(32, rows), group=(32, 1))

    def _rotate_heads(self, keys, pos: int, at: int) -> None:
        c = self.config
        gpu.launch(
            _rope, self._q, keys, self._cosines, self._sines,
            pos * (c.head_size // 2), c.head_size, c.kv_dim, at, count=c.dim // 2,
        )

    def _forward(self, token: int, pos: int) -> bytes:
        c = self.config
        dim = c.dim
        kv_dim = c.kv_dim
        hs = c.head_size
        hidden = c.hidden_dim
        positions = pos + 1
        at = pos * kv_dim
        self._embed_token(token, dim)
        bias_layer, start, stop, first, value = self._attention_bias
        for layer in range(c.n_layers):
            keys = self._key_cache[layer]
            values = self._value_cache[layer]
            self._normalize(self._rms_att[layer], dim)
            self._project_into(self._xb, self._wq[layer], self._q, dim, dim, 0)
            self._project_into(self._xb, self._wk[layer], keys, dim, kv_dim, at)
            self._project_into(self._xb, self._wv[layer], values, dim, kv_dim, at)
            self._rotate_heads(keys, pos, at)
            limit = stop if layer == bias_layer and pos >= first else 0
            gpu.launch(
                _attention, self._q, keys, values, self._att, self._xb, positions, hs,
                kv_dim, c.kv_mul, c.seq_len, start, limit, value,
                count=(32, c.n_heads), group=(32, 1),
            )
            self._project_into(self._xb, self._wo[layer], self._xb2, dim, dim, 0)
            gpu.launch(_add, self._x, self._xb2, count=dim)
            self._normalize(self._rms_ffn[layer], dim)
            self._project_into(self._xb, self._w1[layer], self._hb, dim, hidden, 0)
            self._project_into(self._xb, self._w3[layer], self._hb2, dim, hidden, 0)
            gpu.launch(_swiglu, self._hb, self._hb2, count=hidden)
            self._project_into(self._hb, self._w2[layer], self._xb2, hidden, dim, 0)
            gpu.launch(_add, self._x, self._xb2, count=dim)
        # Earlier prompt positions provide KV only. Always run the last
        # prompt position, including when replaying an entirely cached prefix.
        if pos < self._first_logits and not self.record_logits:
            return b""
        self._normalize(self._rms_final, dim)
        self._project_into(self._xb, self._wcls, self._logits, dim, self._output_size(), 0)
        return self._logits.read()


def engine_open(
    model_path: str, record_logits: bool = False, tokenizer_path: Optional[str] = None,
    bias: Optional[AttentionBias] = None,
) -> Engine:
    return Engine(model_path, record_logits, tokenizer_path, bias)


def engine_limits(engine: Engine) -> Limits:
    return engine.limits()


def _tokenizer_of(engine: Engine) -> Tokenizer:
    engine._check_open()
    tokenizer = engine._tokenizer
    if tokenizer is None:
        raise NoTokenizer(engine._no_tokenizer_message())
    return tokenizer


def engine_tokenize(engine: Engine, text: str) -> list[int]:
    return encode_text(_tokenizer_of(engine), text, True, False)


def engine_detokenize(engine: Engine, prev: int, token: int) -> bytes:
    return decode_token(_tokenizer_of(engine), prev, token)


def engine_prefill(engine: Engine, tokens: list[int], max_tokens: int, cancel=None) -> None:
    engine.prefill(tokens, max_tokens, cancel)


def engine_decode(
    engine: Engine, sampling: str = "greedy", allowed: Optional[list[int]] = None,
) -> Optional[int]:
    return engine.decode(sampling, allowed)


def engine_grammar(engine: Engine, schema) -> TokenGrammar:
    return engine_bind_grammar(engine, compile_schema(schema))


def engine_bind_grammar(engine: Engine, grammar: Grammar) -> TokenGrammar:
    """Bind a previously checked automaton to this engine's vocabulary."""
    return token_grammar(grammar, _tokenizer_of(engine))


def engine_decode_constrained(engine: Engine, constraint: Constraint) -> Optional[int]:
    """Take one masked step and end the sequence as soon as the value ends."""
    if constraint_complete(constraint):
        return None
    token = engine.decode("greedy", constraint_allowed(constraint))
    if token is not None:
        constraint_advance(constraint, token)
        if constraint_complete(constraint):
            engine.cancel()
    return token


def engine_decode_value(engine: Engine, grammar: TokenGrammar) -> Constraint:
    constraint = constraint_start(grammar, engine.previous_token())
    while engine_decode_constrained(engine, constraint) is not None:
        pass
    return constraint


def engine_identity(engine: Engine) -> Identity:
    return engine.identity()


def engine_run(
    engine: Engine, prompt: list[int], max_tokens: int, schema=None,
) -> Trace:
    identity = engine.identity()
    recorded = schema_copy(schema)
    grammar: Optional[TokenGrammar] = None
    if recorded is not None:
        grammar = engine_grammar(engine, recorded)
    engine.prefill(prompt, max_tokens)
    tokens: list[int] = []
    if grammar is None:
        token = engine.decode("greedy", None)
        while token is not None:
            tokens.append(token)
            token = engine.decode("greedy", None)
    else:
        constraint = engine_decode_value(engine, grammar)
        for token in constraint.tokens:
            tokens.append(token)
    return Trace(identity, "greedy", list(prompt), max_tokens, recorded, tokens)


def engine_replay(engine: Engine, trace: Trace) -> Trace:
    identity_check(trace.identity, engine.identity())
    if trace.sampling != "greedy":
        raise ValueError(f"sampling {trace.sampling!r} is not supported; use 'greedy'")
    return engine_run(engine, trace.prompt, trace.max_tokens, trace.schema)


def engine_cancel(engine: Engine) -> None:
    engine.cancel()


def engine_counters(engine: Engine) -> Counters:
    return engine.counters()


def engine_close(engine: Engine) -> None:
    engine.close()
