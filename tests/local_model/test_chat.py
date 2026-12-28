"""The chat completions protocol on the host: requests, prompt text, events and errors."""

import json
import random

import pytest

from pcc_llm import chat, trace

IDENTITY = trace.Identity("a" * 64, "b" * 64, "pcc-llm-engine-1")
FINGERPRINT = trace.identity_fingerprint(IDENTITY)


def _body(**fields) -> bytes:
    record = {
        "model": "stories15M",
        "messages": [{"role": "user", "content": "Once upon a time"}],
        "stream": True,
    }
    record.update(fields)
    return json.dumps({key: value for key, value in record.items() if value is not ...}).encode()


def _parse(**fields) -> chat.ChatCall:
    return chat.parse_chat(_body(**fields), "stories15M")


def test_identity_fingerprint_is_the_digest_of_its_fields():
    import hashlib

    text = json.dumps(["a" * 64, "b" * 64, "pcc-llm-engine-1"], separators=(",", ":"))
    assert FINGERPRINT == hashlib.sha256(text.encode()).hexdigest()
    other = trace.identity_fingerprint(trace.Identity("a" * 64, None, "pcc-llm-engine-1"))
    assert other != FINGERPRINT


def test_one_user_message_is_its_text():
    call = _parse()
    assert (call.model, call.text, call.max_tokens, call.include_usage) == (
        "stories15M", "Once upon a time", None, False,
    )


def test_an_agent_request_is_joined_text():
    tool = {"type": "function", "function": {"name": "echo", "description": "Echo",
                                             "parameters": {"type": "object"}}}
    calls = [{"id": "call-1", "type": "function", "function": {"name": "echo", "arguments": "{}"}}]
    call = _parse(
        messages=[
            {"role": "system", "content": "Be brief."},
            {"role": "system", "content": "Use tools."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": None, "tool_calls": calls},
            {"role": "tool", "content": "done", "tool_call_id": "call-1"},
            {"role": "system", "content": "Late."},
            {"role": "assistant", "content": "Bye"},
        ],
        tools=[tool], tool_choice="auto", max_tokens=7,
        stream_options={"include_usage": True}, temperature=0.0, top_p=1, n=1, seed=3, user="u",
    )
    assert call.text == "\n\n".join([
        "Be brief.", "Use tools.",
        '{"name":"echo","description":"Echo","parameters":{"type":"object"}}',
        "Hi",
        '[{"id":"call-1","type":"function","function":{"name":"echo","arguments":"{}"}}]',
        "done", "Late.", "Bye",
    ])
    assert (call.max_tokens, call.include_usage) == (7, True)


def test_response_format_compiles_without_changing_the_prompt():
    from pcc_llm.grammar import grammar_accepts

    plain = _parse()
    assert plain.grammar is None
    assert _parse(response_format={"type": "text"}).grammar is None
    for strict in (True, False):
        call = _parse(response_format={"type": "json_schema", "json_schema": {
            "name": "extract_1-a", "description": "result", "strict": strict,
            "schema": {"enum": ["yes"]},
        }})
        assert call.text == plain.text
        assert grammar_accepts(call.grammar, b'"yes"')
        assert not grammar_accepts(call.grammar, b'"no"')


@pytest.mark.parametrize(("change", "field", "code"), [
    ({"schema": None}, "schema", "invalid_value"),
    ({"schema": {"type": "number"}}, "schema", "unsupported"),
    ({"schema": {"type": "object", "required": [[]]}}, "schema", "unsupported"),
    ({"schema": {"type": "string", "maxLength": 10**9}}, "schema", "unsupported"),
    ({"name": "a b"}, "name", "invalid_value"),
    ({"name": "x" * 65}, "name", "invalid_value"),
    ({"description": 0}, "description", "invalid_value"),
    ({"strict": 1}, "strict", "invalid_value"),
    ({"extra": {}}, "extra", "unsupported"),
])
def test_bad_schema_is_a_typed_refusal(change, field, code):
    spec = {"name": "x", "schema": {"type": "boolean"}}
    spec.update(change)
    with pytest.raises(chat.ChatError) as caught:
        _parse(response_format={"type": "json_schema", "json_schema": spec})
    error = caught.value
    assert (error.status, error.code, error.param) == (400, code, "response_format.json_schema." + field)


def test_budget_fields():
    assert _parse(max_completion_tokens=3).max_tokens == 3
    assert _parse(max_tokens=None).max_tokens is None
    assert _parse(temperature=0).text == "Once upon a time"


def test_text_keeps_unicode_and_assistant_text_with_calls():
    calls = [{"id": "c", "type": "function", "function": {"name": "f", "arguments": "你"}}]
    call = _parse(messages=[{"role": "user", "content": "你好"},
                            {"role": "assistant", "content": "ok", "tool_calls": calls}])
    assert call.text == "你好\n\nok\n\n" + json.dumps(calls, separators=(",", ":"), ensure_ascii=False)


REFUSED = [
    (b"{", 400, "invalid_value", ""),
    (b"\xff", 400, "invalid_value", ""),
    (b"[1]", 400, "invalid_value", ""),
    (_body(logprobs=True), 400, "unsupported", "logprobs"),
    (_body(model="other"), 404, "model_not_found", "model"),
    (_body(model=...), 404, "model_not_found", "model"),
    (_body(stream=False), 400, "unsupported", "stream"),
    (_body(stream=...), 400, "unsupported", "stream"),
    (_body(stream=1), 400, "unsupported", "stream"),
    (_body(stream_options=True), 400, "invalid_value", "stream_options"),
    (_body(stream_options={"include_usage": 1}), 400, "invalid_value", "stream_options.include_usage"),
    (_body(stream_options={"continuous_usage_stats": True}), 400, "unsupported",
     "stream_options.continuous_usage_stats"),
    (_body(max_tokens=0), 400, "invalid_value", "max_tokens"),
    (_body(max_tokens="5"), 400, "invalid_value", "max_tokens"),
    (_body(max_tokens=True), 400, "invalid_value", "max_tokens"),
    (_body(max_tokens=2.0), 400, "invalid_value", "max_tokens"),
    (_body(max_completion_tokens=-1), 400, "invalid_value", "max_completion_tokens"),
    (_body(max_tokens=2, max_completion_tokens=2), 400, "invalid_value", "max_completion_tokens"),
    (_body(response_format=True), 400, "invalid_value", "response_format"),
    (_body(response_format={"type": "json_object"}), 400, "unsupported", "response_format.type"),
    (_body(response_format={"type": "text", "json_schema": {}}), 400, "unsupported", "response_format.json_schema"),
    (_body(response_format={"type": "json_schema"}), 400, "invalid_value", "response_format.json_schema"),
    (_body(messages=[{"role": "user", "content": "\ud800"}]), 400, "invalid_value", "messages"),
    (_body(temperature=0.7), 400, "unsupported", "temperature"),
    (_body(temperature=False), 400, "unsupported", "temperature"),
    (_body(top_p=0.9), 400, "unsupported", "top_p"),
    (_body(n=2), 400, "unsupported", "n"),
    (_body(n=1.0), 400, "unsupported", "n"),
    (_body(seed="x"), 400, "invalid_value", "seed"),
    (_body(user=5), 400, "invalid_value", "user"),
    (_body(tool_choice="required"), 400, "unsupported", "tool_choice"),
    (_body(tool_choice={"type": "function"}), 400, "unsupported", "tool_choice"),
    (_body(tools={}), 400, "invalid_value", "tools"),
    (_body(tools=[{"type": "retrieval"}]), 400, "unsupported", "tools[0]"),
    (_body(tools=[{"type": "function", "function": {"description": "x"}}]), 400, "invalid_value",
     "tools[0].function.name"),
    (_body(messages=[]), 400, "invalid_value", "messages"),
    (_body(messages="hi"), 400, "invalid_value", "messages"),
    (_body(messages=["hi"]), 400, "invalid_value", "messages[0]"),
    (_body(messages=[{"role": "developer", "content": "x"}]), 400, "invalid_value", "messages[0].role"),
    (_body(messages=[{"role": "user", "content": "x", "refusal": None}]), 400, "unsupported",
     "messages[0].refusal"),
    (_body(messages=[{"role": "user", "content": [{"type": "text", "text": "x"}]}]), 400, "unsupported",
     "messages[0].content"),
    (_body(messages=[{"role": "user", "content": None}]), 400, "invalid_value", "messages[0].content"),
    (_body(messages=[{"role": "user"}]), 400, "invalid_value", "messages[0].content"),
    (_body(messages=[{"role": "assistant", "content": None}]), 400, "invalid_value", "messages[0].content"),
    (_body(messages=[{"role": "user", "content": 3}]), 400, "invalid_value", "messages[0].content"),
    (_body(messages=[{"role": "tool", "content": "x"}]), 400, "invalid_value", "messages[0].tool_call_id"),
    (_body(messages=[{"role": "user", "content": "x", "tool_calls": [{}]}]), 400, "invalid_value",
     "messages[0].tool_calls"),
    (_body(messages=[{"role": "assistant", "content": "x", "tool_calls": []}]), 400, "invalid_value",
     "messages[0].tool_calls"),
]


@pytest.mark.parametrize("body, status, code, param", REFUSED)
def test_parse_chat_refuses(body, status, code, param):
    with pytest.raises(chat.ChatError) as caught:
        chat.parse_chat(body, "stories15M")
    error = caught.value
    assert (error.status, error.code, error.param) == (status, code, param), error.message
    record = json.loads(chat.error_body(error))
    assert record == {"error": {"message": error.message, "type": "invalid_request_error",
                                "param": param, "code": code}}


def test_context_error_and_models_body():
    error = chat.context_error(256, 300, 20)
    assert (error.status, error.code, error.param) == (400, "context_length_exceeded", "messages")
    assert error.message == (
        "This model's maximum context length is 256 tokens. However, you requested 320 tokens "
        "(300 in the messages, 20 in the completion)."
    )
    assert chat.models_body("stories15M", 256, 255, IDENTITY, "pcc-inprocess") == (
        b'{"object":"list","data":[{"id":"stories15M","object":"model","created":0,'
        b'"owned_by":"pcc-llm","context_window":256,"max_output_tokens":255,"engine":{"model":"'
        + b"a" * 64 + b'","tokenizer":"' + b"b" * 64
        + b'","revision":"pcc-llm-engine-1","owner":"pcc-inprocess"}}]}'
    )


def _event(choices, usage=None) -> bytes:
    record = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 7,
              "model": "stories15M", "system_fingerprint": FINGERPRINT, "choices": choices}
    if usage is not None:
        record["usage"] = usage
    return b"data: " + json.dumps(record, separators=(",", ":")).encode() + b"\n\n"


def _delta(delta, reason=None) -> bytes:
    return _event([{"index": 0, "delta": delta, "finish_reason": reason}])


def test_stream_events_written_by_hand():
    stream = chat.ChatStream("chatcmpl-1", 7, "stories15M", IDENTITY, True)
    out = stream.start() + stream.piece(b" Once") + stream.piece(b' "a"\n') + stream.finish("length", 5, 2)
    assert out == (
        b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":7,"model":"stories15M",'
        b'"system_fingerprint":"' + FINGERPRINT.encode() + b'","choices":[{"index":0,'
        b'"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\n'
        + _delta({"content": " Once"}) + _delta({"content": ' "a"\n'})
        + _delta({}, "length")
        + _event([], {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7})
        + b"data: [DONE]\n\n"
    )
    assert out.isascii()


def test_stream_holds_incomplete_utf8():
    stream = chat.ChatStream("chatcmpl-1", 7, "stories15M", IDENTITY, False)
    assert stream.piece(b"\xe4") == b""
    assert stream.piece(b"\xbd") == b""
    assert stream.piece(b"\xa0!") == _delta({"content": "你!"})
    assert b"\\u4f60" in _delta({"content": "你!"})
    assert stream.piece(b"\xf0\x9f") == b""
    assert stream.finish("stop", 1, 4) == _delta({"content": "�"}) + _delta({}, "stop") + b"data: [DONE]\n\n"


def _content(events: bytes) -> str:
    text = ""
    for block in events.split(b"\n\n")[:-1]:
        assert block.startswith(b"data: ")
        payload = block[6:]
        if payload == b"[DONE]":
            continue
        record = json.loads(payload)
        for choice in record["choices"]:
            text += choice["delta"].get("content", "")
    return text


@pytest.mark.parametrize("seed", range(300))
def test_streamed_text_equals_the_whole_decoded(seed):
    rng = random.Random(seed)
    alphabet = [b"a", b"\xc3\xa9", b"\xe4\xbd\xa0", b"\xf0\x9f\x98\x80", b"\x80", b"\xc3", b"\xe4\xbd",
                b"\xf0\x9f", b"\xff", b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"\xc0\xaf", b"\xe0\x80"]
    data = b"".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))
    cuts = sorted(rng.sample(range(len(data) + 1), min(len(data) + 1, rng.randint(0, 6))))
    pieces = [data[a:b] for a, b in zip([0] + cuts, cuts + [len(data)])]
    stream = chat.ChatStream("chatcmpl-1", 7, "stories15M", IDENTITY, False)
    out = stream.start()
    for piece in pieces:
        out += stream.piece(piece)
    out += stream.finish("stop", 1, len(pieces))
    assert _content(out) == data.decode("utf-8", "replace"), (data, pieces)
