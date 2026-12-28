"""Host chat tests with deterministic logits and the engine's real decoder."""

import json

import pytest

from pcc_llm import chat, chat_engine, engine, trace


def request(budget, schema=None, text="hi"):
    fields = dict(model="fixed", stream=True, messages=[dict(role="user", content=text)],
                  max_tokens=budget, stream_options={"include_usage": True})
    if schema is not None:
        fields["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "answer", "strict": True, "schema": schema,
        }}
    return json.dumps(fields).encode()


@pytest.mark.parametrize(("budget", "schema", "answer", "reason"), [
    (4, None, "xxxx", "length"),
    (4, {"enum": ["ok"]}, '"ok"', "stop"),
    (7, {"enum": ["ok"]}, '"ok"', "stop"),
    (3, {"enum": ["ok"]}, '"ok', "length"),
    (12, {"enum": ["好"]}, '"好"', "stop"),
    (20, {"type": "object", "properties": {"x": {"type": "boolean"}},
          "required": ["x"]}, '{"x":false}', "stop"),
])
def test_stream_with_mask(fixed_engine, budget, schema, answer, reason):
    e = fixed_engine
    opened = chat_engine.chat_open(e, "fixed", request(budget, schema))
    events = []
    chat_engine.chat_stream(e, opened, "id", 123, events.append)
    data = b"".join(events).split(b"\n\n")
    assert data[-2:] == [b"data: [DONE]", b""]
    records = [json.loads(event.removeprefix(b"data: ")) for event in data[:-2]]
    assert all(r["system_fingerprint"] == trace.identity_fingerprint(e.identity()) for r in records)
    choices = [r["choices"][0] for r in records[:-1]]
    assert "".join(c["delta"].get("content", "") for c in choices) == answer
    assert choices[-1]["finish_reason"] == reason
    count = len(answer.encode())
    assert records[-1]["usage"]["completion_tokens"] == count == e.counters().generated_tokens
    assert engine.engine_decode(e) is None


@pytest.mark.parametrize(("body", "code"), [
    (request(3, {"type": "number"}), "unsupported"),
    (request(3, {"type": "integer"}), "unsupported"),
    (request(3, text="a\0b"), "invalid_value"),
    (request(128, {"type": "boolean"}), "context_length_exceeded"),
])
def test_refusal_before_prefill(fixed_engine, body, code):
    with pytest.raises(chat.ChatError) as caught:
        chat_engine.chat_open(fixed_engine, "fixed", body)
    assert caught.value.code == code
    counters = fixed_engine.counters()
    assert counters.prefills == counters.positions == counters.generated_tokens == 0
    assert counters.context_refusals == int(code == "context_length_exceeded")
