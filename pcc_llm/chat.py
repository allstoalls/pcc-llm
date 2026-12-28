"""OpenAI-compatible chat completions, without the HTTP server.

An engine process serves its engine through a subset of OpenAI's chat
completions protocol, the one the Harness's local route reads. This module
holds that protocol: request checks, the prompt text of a request, the
streamed response and the error bodies. ``chat_engine`` runs a request on an
engine with it.

``GET /v1/models`` answers ``models_body``: one model whose entry adds
``context_window``, ``max_output_tokens`` and ``engine`` (the identity's
digests, revision and owner label) to OpenAI's fields.

``POST /v1/chat/completions`` takes a JSON object. ``parse_chat`` checks it
and raises ``ChatError`` for anything else:

- ``model`` must name the served model (404, ``model_not_found``).
- ``messages`` is a non-empty list of messages with a ``role`` of
  ``system``, ``user``, ``assistant`` or ``tool`` and string ``content``. An
  assistant's content may be null when it has ``tool_calls``.
- ``stream`` must be true, and ``stream_options`` may set ``include_usage``.
- ``max_tokens`` (or ``max_completion_tokens``) is the output budget, at
  least 1. Without it, the budget is what the window leaves.
- Sampling is greedy: ``temperature`` may only be 0, ``top_p`` only 1 and
  ``n`` only 1. ``seed`` and ``user`` change nothing and are accepted.
- ``tools`` is a list of functions, and ``tool_choice`` may be ``"auto"`` or
  ``"none"``.
- ``response_format`` may ask for ``text`` or for a named ``json_schema``
  in the subset supported by ``grammar``. The schema always constrains decoding.
- Any other field, or another value of these, is refused with
  ``unsupported`` and the field in ``param``: the engine never ignores a
  request it cannot honor.

A DeepSeek-Coder session applies its Instruct template with the role of
each message intact. It refuses tool declarations and calls because the
template has no tool role.

A llama2.c model has no chat template. Its prompt is BOS and then the text of
the request: the leading system messages, each tool's function as JSON, and
then the other messages, each as its content (an assistant's tool calls as
JSON), all joined by blank lines. A request of one user message is therefore
the message's text alone.

The response is a stream of server-sent events, each ``data: <JSON>`` and a
blank line, ASCII only. The first chunk gives the assistant role, each later
chunk the text of one or more tokens, and the last chunk the finish reason:
``stop`` when the model ends the text, ``length`` when the budget runs out.
With ``include_usage``, a chunk without choices then reports the prompt and
completion tokens. ``data: [DONE]`` ends the stream. Text is sent when its
UTF-8 is complete; bytes that are not UTF-8 become U+FFFD. Every chunk
carries the engine's identity fingerprint as ``system_fingerprint``.

An error is a JSON body ``{"error": {"message", "type", "param", "code"}}``
with ``type`` ``invalid_request_error``. A prompt and budget that do not fit
the window are ``context_length_exceeded``, decided by the engine.
"""

from __future__ import annotations

import json
from typing import Optional

from pcc_llm.grammar import Grammar, compile_schema
from pcc_llm.trace import Identity, identity_fingerprint

ROLES = ["system", "user", "assistant", "tool"]
REQUEST_FIELDS = [
    "model", "messages", "stream", "stream_options", "max_tokens",
    "max_completion_tokens", "temperature", "top_p", "n", "seed", "user",
    "tools", "tool_choice", "response_format",
]
# One dense row of 256 transitions per state, shared by all nested schemas.
MAX_CHAT_STATES = 8192


class ChatError(ValueError):
    """A request the engine refuses, with the HTTP status of its answer."""

    def __init__(self, status: int, code: str, param: Optional[str], message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.param = param
        self.message = message


class ChatCall:
    """A checked request: its prompt text and how to answer it."""

    def __init__(
        self, model: str, text: str, max_tokens: Optional[int], include_usage: bool,
        grammar: Optional[Grammar] = None,
    ) -> None:
        self.model = model
        self.text = text
        self.max_tokens = max_tokens
        self.grammar = grammar
        self.segments: list[str] = []
        self.include_usage = include_usage


def _dumps(value) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode("ascii")


def error_body(error: ChatError) -> bytes:
    return _dumps({
        "error": {
            "message": error.message,
            "type": "invalid_request_error",
            "param": error.param,
            "code": error.code,
        },
    })


def context_error(window: int, prompt_tokens: int, max_tokens: int) -> ChatError:
    return ChatError(
        400, "context_length_exceeded", "messages",
        f"This model's maximum context length is {window} tokens. However, you "
        f"requested {prompt_tokens + max_tokens} tokens ({prompt_tokens} in the "
        f"messages, {max_tokens} in the completion).",
    )


def models_body(model_id: str, window: int, max_output: int, identity: Identity, owner: str) -> bytes:
    return _dumps({
        "object": "list",
        "data": [{
            "id": model_id,
            "object": "model",
            "created": 0,
            "owned_by": "pcc-llm",
            "context_window": window,
            "max_output_tokens": max_output,
            "engine": {
                "model": identity.model,
                "tokenizer": identity.tokenizer,
                "revision": identity.engine,
                "owner": owner,
            },
        }],
    })


def _unsupported(param: str, message: str) -> ChatError:
    return ChatError(400, "unsupported", param, message)


def _invalid(param: str, message: str) -> ChatError:
    return ChatError(400, "invalid_value", param, message)


def _is_whole(value) -> bool:
    return type(value) is int


def _is_number(value) -> bool:
    return type(value) is int or type(value) is float


def _budget(record: dict, name: str) -> Optional[int]:
    if name not in record or record[name] is None:
        return None
    value = record[name]
    if not _is_whole(value) or value < 1:
        raise _invalid(name, f"'{name}' must be a whole number of at least 1")
    return value


def _message_text(message, index: int, leading: bool) -> tuple[str, bool]:
    """The text of one message and whether it is a leading system message."""
    param = f"messages[{index}]"
    if not isinstance(message, dict):
        raise _invalid(param, f"'{param}' must be an object")
    for key in message:
        if key not in ("role", "content", "name", "tool_calls", "tool_call_id"):
            raise _unsupported(f"{param}.{key}", f"'{param}.{key}' is not supported")
    role = message.get("role")
    if role not in ROLES:
        raise _invalid(f"{param}.role", f"'{param}.role' must be one of " + ", ".join(ROLES))
    content = message.get("content")
    calls = message.get("tool_calls")
    if calls is not None and role != "assistant":
        raise _invalid(f"{param}.tool_calls", "only an assistant message has tool calls")
    if role == "tool":
        call_id = message.get("tool_call_id")
        if not isinstance(call_id, str) or len(call_id) == 0:
            raise _invalid(f"{param}.tool_call_id", "a tool message needs its 'tool_call_id'")
    if isinstance(content, list):
        raise _unsupported(f"{param}.content", "content parts are not supported; send a string")
    if content is None:
        if role != "assistant" or calls is None:
            raise _invalid(f"{param}.content", f"'{param}.content' must be a string")
        content = ""
    if not isinstance(content, str):
        raise _invalid(f"{param}.content", f"'{param}.content' must be a string")
    parts: list[str] = []
    if len(content) > 0:
        parts.append(content)
    if calls is not None:
        if not isinstance(calls, list) or len(calls) == 0:
            raise _invalid(f"{param}.tool_calls", f"'{param}.tool_calls' must be a non-empty list")
        parts.append(json.dumps(calls, separators=(",", ":"), ensure_ascii=False))
    return "\n\n".join(parts), leading and role == "system"


def _tool_text(tool, index: int) -> str:
    param = f"tools[{index}]"
    if not isinstance(tool, dict) or tool.get("type") != "function" or not isinstance(tool.get("function"), dict):
        raise _unsupported(param, "only tools of type 'function' are supported")
    function = tool["function"]
    if not isinstance(function.get("name"), str) or len(function["name"]) == 0:
        raise _invalid(f"{param}.function.name", "a tool function needs a name")
    return json.dumps(function, separators=(",", ":"), ensure_ascii=False)


def _response_grammar(value) -> Optional[Grammar]:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise _invalid("response_format", "'response_format' must be an object")
    kind = value.get("type")
    if kind != "text" and kind != "json_schema":
        raise _unsupported("response_format.type", "only 'text' and 'json_schema' are supported")
    for key in value:
        if key != "type" and not (kind == "json_schema" and key == "json_schema"):
            raise _unsupported(f"response_format.{key}", "unsupported response format field")
    if kind == "text":
        return None
    param = "response_format.json_schema"
    spec = value.get("json_schema")
    if not isinstance(spec, dict):
        raise _invalid(param, "'json_schema' must be an object")
    for key in spec:
        if key not in ("name", "description", "strict", "schema"):
            raise _unsupported(f"{param}.{key}", "unsupported JSON schema field")
    name = spec.get("name")
    if not isinstance(name, str) or len(name) == 0 or len(name) > 64:
        raise _invalid(param + ".name", "a schema name must have 1 to 64 characters")
    for char in name:
        if char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-":
            raise _invalid(param + ".name", "use ASCII letters, digits, '_' or '-' in a schema name")
    if "description" in spec and not isinstance(spec["description"], str):
        raise _invalid(param + ".description", "a schema description must be a string")
    if "strict" in spec and type(spec["strict"]) is not bool:
        raise _invalid(param + ".strict", "'strict' must be a boolean")
    schema = spec.get("schema")
    if not isinstance(schema, dict):
        raise _invalid(param + ".schema", "'schema' must be an object")
    try:
        return compile_schema(schema, MAX_CHAT_STATES)
    except ValueError as exc:
        raise _unsupported(param + ".schema", str(exc)) from None
    except RecursionError:
        raise _unsupported(param + ".schema", "the schema is nested too deeply") from None


def parse_chat(body: bytes, model_id: str, template=None) -> ChatCall:
    """The checked request ``body``; ``ChatError`` for anything this engine
    does not serve as asked."""
    try:
        record = json.loads(body.decode("utf-8"))
    except RecursionError:
        raise _invalid("", "the request body is nested too deeply") from None
    except UnicodeDecodeError:
        raise _invalid("", "the request body is not UTF-8") from None
    except ValueError as exc:
        raise _invalid("", f"the request body is not JSON: {exc}") from None
    if not isinstance(record, dict):
        raise _invalid("", "the request body must be a JSON object")
    for key in record:
        if key not in REQUEST_FIELDS:
            raise _unsupported(key, f"'{key}' is not supported")
    if record.get("model") != model_id:
        raise ChatError(404, "model_not_found", "model", f"The model '{record.get('model')}' does not exist; this engine serves '{model_id}'")
    if record.get("stream") is not True:
        raise _unsupported("stream", "only streamed responses are supported; set 'stream' to true")
    include_usage = False
    options = record.get("stream_options")
    if options is not None:
        if not isinstance(options, dict):
            raise _invalid("stream_options", "'stream_options' must be an object")
        for key in options:
            if key != "include_usage":
                raise _unsupported(f"stream_options.{key}", f"'stream_options.{key}' is not supported")
        usage = options.get("include_usage", False)
        if type(usage) is not bool:
            raise _invalid("stream_options.include_usage", "'include_usage' must be a boolean")
        include_usage = usage
    if "max_tokens" in record and "max_completion_tokens" in record:
        raise _invalid("max_completion_tokens", "send 'max_tokens' or 'max_completion_tokens', not both")
    max_tokens = _budget(record, "max_tokens")
    if max_tokens is None:
        max_tokens = _budget(record, "max_completion_tokens")
    temperature = record.get("temperature")
    if temperature is not None and (not _is_number(temperature) or temperature != 0):
        raise _unsupported("temperature", "sampling is greedy; 'temperature' may only be 0")
    top_p = record.get("top_p")
    if top_p is not None and (not _is_number(top_p) or top_p != 1):
        raise _unsupported("top_p", "sampling is greedy; 'top_p' may only be 1")
    n = record.get("n")
    if n is not None and (not _is_whole(n) or n != 1):
        raise _unsupported("n", "one choice is returned; 'n' may only be 1")
    seed = record.get("seed")
    if seed is not None and not _is_whole(seed):
        raise _invalid("seed", "'seed' must be a whole number")
    user = record.get("user")
    if user is not None and not isinstance(user, str):
        raise _invalid("user", "'user' must be a string")
    choice = record.get("tool_choice")
    if choice is not None and choice != "auto" and choice != "none":
        raise _unsupported("tool_choice", "'tool_choice' may only be 'auto' or 'none'")
    tools = record.get("tools")
    if template is not None and tools:
        raise _unsupported("tools", "this chat template has no tool definitions")
    if template is not None and choice == "auto":
        raise _unsupported("tool_choice", "this chat template cannot select tools")
    tool_texts: list[str] = []
    if tools is not None:
        if not isinstance(tools, list):
            raise _invalid("tools", "'tools' must be a list")
        for index in range(len(tools)):
            tool_texts.append(_tool_text(tools[index], index))
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) == 0:
        raise _invalid("messages", "'messages' must be a non-empty list")
    leading: list[str] = []
    rest: list[str] = []
    in_lead = True
    for index in range(len(messages)):
        text, is_lead = _message_text(messages[index], index, in_lead)
        if template is not None:
            message = messages[index]
            if message["role"] == "tool":
                raise _unsupported(f"messages[{index}].role", "this chat template has no tool role")
            for field in ("tool_calls", "tool_call_id", "name"):
                if message.get(field) is not None:
                    raise _unsupported(f"messages[{index}].{field}", "field unavailable in this template")
        if is_lead:
            leading.append(text)
        else:
            in_lead = False
            rest.append(text)
    parts = leading + tool_texts + rest
    prompt = "\n\n".join(parts)
    if template is None and "\0" in prompt:
        raise _invalid("messages", "the prompt contains NUL")
    try:
        prompt.encode("utf-8")
    except UnicodeEncodeError:
        raise _invalid("messages", "the prompt contains an unpaired surrogate") from None
    call = ChatCall(model_id, prompt, max_tokens, include_usage, _response_grammar(record.get("response_format")))
    if template is not None:
        call.segments = template.chat_segments(messages)
        call.text = template.bos_text + template.eos_text.join(call.segments)
    return call


def _complete_utf8(data: bytes) -> int:
    """The length of the longest prefix of ``data`` that does not end inside
    a UTF-8 sequence."""
    end = len(data)
    start = end - 1
    while start >= 0 and end - start <= 4 and (data[start] & 0xC0) == 0x80:
        start = start - 1
    if start < 0 or end - start > 4:
        return end
    lead = data[start]
    need = 1
    if 0xC2 <= lead <= 0xDF:
        need = 2
    elif 0xE0 <= lead <= 0xEF:
        need = 3
    elif 0xF0 <= lead <= 0xF4:
        need = 4
    if end - start < need:
        return start
    return end


class ChatStream:
    """The server-sent events of one streamed response."""

    def __init__(
        self, call_id: str, created: int, model: str, identity: Identity, include_usage: bool,
    ) -> None:
        self.call_id = call_id
        self.created = created
        self.model = model
        self.fingerprint = identity_fingerprint(identity)
        self.include_usage = include_usage
        self.pending = b""

    def _event(self, choices: list, usage) -> bytes:
        record = {
            "id": self.call_id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "system_fingerprint": self.fingerprint,
            "choices": choices,
        }
        if usage is not None:
            record["usage"] = usage
        return b"data: " + _dumps(record) + b"\n\n"

    def _delta(self, delta: dict, reason: Optional[str]) -> bytes:
        return self._event([{"index": 0, "delta": delta, "finish_reason": reason}], None)

    def start(self) -> bytes:
        return self._delta({"role": "assistant", "content": ""}, None)

    def piece(self, data: bytes) -> bytes:
        """The event for the text of one more token, or nothing while its
        UTF-8 is incomplete."""
        self.pending = self.pending + data
        cut = _complete_utf8(self.pending)
        if cut == 0:
            return b""
        text = self.pending[:cut].decode("utf-8", "replace")
        self.pending = self.pending[cut:]
        return self._delta({"content": text}, None)

    def finish(
        self, reason: str, prompt_tokens: int, completion_tokens: int, flush_incomplete: bool = True,
    ) -> bytes:
        out = b""
        if flush_incomplete and len(self.pending) > 0:
            out = self._delta({"content": self.pending.decode("utf-8", "replace")}, None)
        self.pending = b""
        out = out + self._delta({}, reason)
        if self.include_usage:
            out = out + self._event([], {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            })
        return out + b"data: [DONE]\n\n"
