"""Chat completions on an engine: ``chat`` run by ``engine``.

``chat_models(engine, model_id)`` is the ``GET /v1/models`` body for the
engine.

``chat_open(engine, model_id, body)`` checks a request, tokenizes its prompt
text and starts the sequence with ``engine_prefill``. It raises
``chat.ChatError`` before anything is sent: a request the engine does not
serve, or a prompt and budget that the engine refuses as
``ContextExceeded`` (``context_length_exceeded``, counted as a refusal).

``chat_stream(engine, opened, call_id, created, write)`` then decodes the
sequence greedily and passes each server-sent event's bytes to ``write``, as
the tokens arrive. It ends the sequence. ``cancel()``, when given, is asked
before each token; when it returns True the sequence is cancelled and the
stream stops without its final events. A failed write also ends the sequence.
A JSON schema masks each step until one complete value (stop) or the token
budget (length). An incomplete UTF-8 character at that limit is withheld.
"""

from __future__ import annotations

from typing import Optional

from pcc_llm.grammar import Constraint, constraint_complete, constraint_start
from pcc_llm.chat import ChatCall, ChatStream, context_error, models_body, parse_chat
from pcc_llm.engine import (
    ContextExceeded,
    Engine,
    engine_bind_grammar,
    engine_cancel,
    engine_decode,
    engine_decode_constrained,
    engine_detokenize,
    engine_identity,
    engine_limits,
    engine_prefill,
    engine_tokenize,
)


class OpenedChat:
    """A request whose sequence the engine has started."""

    def __init__(
        self, call: ChatCall, tokens: list[int], max_tokens: int, constraint: Optional[Constraint],
    ) -> None:
        self.constraint = constraint
        self.call = call
        self.tokens = tokens
        self.max_tokens = max_tokens


def chat_models(engine: Engine, model_id: str) -> bytes:
    limits = engine_limits(engine)
    return models_body(
        model_id, limits.context_window, limits.output_budget, engine_identity(engine), engine.owner,
    )


def chat_open(engine: Engine, model_id: str, body: bytes, cancel=None) -> OpenedChat:
    template = engine.chat_template()
    call = parse_chat(body, model_id, template)
    completed = []
    if template is None:
        tokens = engine_tokenize(engine, call.text)
    else:
        tokens, completed = template.prepare_chat(call.segments)
    max_tokens = call.max_tokens
    if max_tokens is None:
        max_tokens = engine_limits(engine).context_window - len(tokens)
        if max_tokens < 1:
            max_tokens = 1
    constraint: Optional[Constraint] = None
    if call.grammar is not None:
        bound = engine_bind_grammar(engine, call.grammar)
        constraint = constraint_start(bound, tokens[len(tokens) - 1])
    try:
        engine_prefill(engine, tokens, max_tokens, cancel)
    except ContextExceeded as exc:
        raise context_error(exc.window, exc.tokens, exc.max_tokens) from None
    if template is not None:
        template.remember_chat(completed)
    return OpenedChat(call, tokens, max_tokens, constraint)


def chat_stream(engine: Engine, opened: OpenedChat, call_id: str, created: int, write, cancel=None) -> None:
    try:
        stream = ChatStream(call_id, created, opened.call.model, engine_identity(engine), opened.call.include_usage)
        _stream(engine, opened, stream, write, cancel)
    finally:
        engine_cancel(engine)


def _stream(engine: Engine, opened: OpenedChat, stream: ChatStream, write, cancel) -> None:
    write(stream.start())
    previous = opened.tokens[len(opened.tokens) - 1]
    count = 0
    constraint = opened.constraint
    reason = "stop"
    while True:
        if cancel is not None and cancel():
            return
        if constraint is not None and constraint_complete(constraint):
            break
        if count == opened.max_tokens:
            reason = "length"
            break
        if constraint is None:
            token = engine_decode(engine)
        else:
            token = engine_decode_constrained(engine, constraint)
        if token is None:
            break
        count = count + 1
        out = stream.piece(engine_detokenize(engine, previous, token))
        if len(out) > 0:
            write(out)
        previous = token
    write(stream.finish(reason, len(opened.tokens), count, constraint is None))
