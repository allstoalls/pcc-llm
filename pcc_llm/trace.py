"""Engine identities and replayable traces.

An identity names what decides the tokens an engine returns:

- ``model``: the SHA-256 of the checkpoint file, as 64 lowercase hex digits;
- ``tokenizer``: the SHA-256 of the tokenizer file, or None for an engine
  opened without one;
- ``engine``: the engine's revision (``engine.ENGINE_REVISION``). It names the
  engine's arithmetic, its decoding rules and its grammar. A change that can
  change a returned token gives the engine a new revision.

Decoding is greedy, so two engines with the same identity return the same
tokens for the same prompt, output budget and schema.

A trace records one call of ``engine.engine_run``: the identity, the sampling
(always ``"greedy"``), the prompt tokens, the output budget, the schema or None,
and the tokens returned. ``trace_text`` writes a trace as one line of JSON, with
its keys in ``TRACE_KEYS`` order, no spaces and ASCII only. ``trace_parse``
reads such a line back. It accepts only text that ``trace_text`` would write,
so a trace has one text. ``trace_id`` is the SHA-256 of that text: equal traces
have equal ids, and the id names the call.

``identity_check(recorded, actual)`` raises ``IdentityMismatch`` when two
identities differ. The exception names the first field that differs and both
values.

``identity_fingerprint(identity)`` is the SHA-256 of the identity's three
fields as a JSON list. It names an identity in one string, as OpenAI's
``system_fingerprint`` does.

``file_sha256(path)`` is the SHA-256 of a file, read in chunks.
"""

from __future__ import annotations

import hashlib
import json
from typing import Optional

TRACE_FORMAT = 1
TRACE_KEYS = [
    "trace", "model", "tokenizer", "engine", "sampling",
    "prompt", "max_tokens", "schema", "tokens",
]
HEX_DIGITS = "0123456789abcdef"
CHUNK_BYTES = 1 << 20


class Identity:
    """What decides an engine's tokens: model, tokenizer and engine revision."""

    def __init__(self, model: str, tokenizer: Optional[str], engine: str) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.engine = engine


class IdentityMismatch(ValueError):
    """A trace is replayed on an engine of another identity."""

    def __init__(self, field: str, recorded: Optional[str], actual: Optional[str]) -> None:
        super().__init__(
            f"trace: the {field} differs: the trace has {recorded}, the engine has {actual}"
        )
        self.field = field
        self.recorded = recorded
        self.actual = actual


class Trace:
    """One greedy call of an engine and the tokens it returned."""

    def __init__(
        self, identity: Identity, sampling: str, prompt: list[int], max_tokens: int,
        schema, tokens: list[int],
    ) -> None:
        self.identity = identity
        self.sampling = sampling
        self.prompt = prompt
        self.max_tokens = max_tokens
        self.schema = schema
        self.tokens = tokens


def file_sha256(path: str, chunk: int = CHUNK_BYTES) -> str:
    """The SHA-256 of the file at ``path``, as lowercase hex."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            data = f.read(chunk)
            if len(data) == 0:
                break
            digest.update(data)
    return digest.hexdigest()


def identity_fingerprint(identity: Identity) -> str:
    text = json.dumps([identity.model, identity.tokenizer, identity.engine], separators=(",", ":"))
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def identity_check(recorded: Identity, actual: Identity) -> None:
    """Raise ``IdentityMismatch`` for the first field in which they differ."""
    if recorded.model != actual.model:
        raise IdentityMismatch("model", recorded.model, actual.model)
    if recorded.tokenizer != actual.tokenizer:
        raise IdentityMismatch("tokenizer", recorded.tokenizer, actual.tokenizer)
    if recorded.engine != actual.engine:
        raise IdentityMismatch("engine", recorded.engine, actual.engine)


def schema_copy(schema):
    """A copy of ``schema`` as JSON reads it back, so a trace keeps the schema
    it ran with; None stays None."""
    if schema is None:
        return None
    return json.loads(json.dumps(schema))


def trace_text(trace: Trace) -> str:
    record = {
        "trace": TRACE_FORMAT,
        "model": trace.identity.model,
        "tokenizer": trace.identity.tokenizer,
        "engine": trace.identity.engine,
        "sampling": trace.sampling,
        "prompt": trace.prompt,
        "max_tokens": trace.max_tokens,
        "schema": trace.schema,
        "tokens": trace.tokens,
    }
    return json.dumps(record, separators=(",", ":"))


def trace_id(trace: Trace) -> str:
    return hashlib.sha256(trace_text(trace).encode("ascii")).hexdigest()


def _digest(value, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"trace: {name} must be 64 lowercase hex digits")
    for character in value:
        if character not in HEX_DIGITS:
            raise ValueError(f"trace: {name} must be 64 lowercase hex digits")
    return value


def _whole(value, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"trace: {name} must be a whole number")
    return value


def _tokens(value, name: str) -> list[int]:
    if not isinstance(value, list):
        raise ValueError(f"trace: {name} must be a list of token ids")
    out: list[int] = []
    for item in value:
        out.append(_whole(item, name))
    return out


def trace_parse(text: str) -> Trace:
    """The trace ``trace_text`` wrote as ``text``; ``ValueError`` for any
    other text."""
    try:
        record = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"trace: not JSON: {exc}") from None
    if not isinstance(record, dict) or list(record) != TRACE_KEYS:
        raise ValueError("trace: the keys must be " + ", ".join(TRACE_KEYS) + ", in order")
    if type(record["trace"]) is not int or record["trace"] != TRACE_FORMAT:
        raise ValueError(f"trace: the format must be {TRACE_FORMAT}")
    model = _digest(record["model"], "model")
    tokenizer = None
    if record["tokenizer"] is not None:
        tokenizer = _digest(record["tokenizer"], "tokenizer")
    engine = record["engine"]
    if not isinstance(engine, str) or len(engine) == 0:
        raise ValueError("trace: engine must be a revision name")
    if record["sampling"] != "greedy":
        raise ValueError("trace: sampling must be 'greedy'")
    prompt = _tokens(record["prompt"], "prompt")
    if len(prompt) == 0:
        raise ValueError("trace: the prompt is empty")
    max_tokens = _whole(record["max_tokens"], "max_tokens")
    schema = record["schema"]
    if schema is not None and not isinstance(schema, dict):
        raise ValueError("trace: schema must be an object or null")
    tokens = _tokens(record["tokens"], "tokens")
    trace = Trace(Identity(model, tokenizer, engine), "greedy", prompt, max_tokens, schema, tokens)
    if trace_text(trace) != text:
        raise ValueError("trace: the text is not the one trace_text writes")
    return trace
