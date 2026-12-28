"""The external Strata route must preserve model selection, event bytes and ownership."""

import json

import pytest

from pcc_llm.strata import StrataClient, StrataError
from scripts.verify_strata import MODELS


def wire(model="fixture", content="你好", finish="stop"):
    obj = {"model": model, "choices": [{"delta": {"content": content}, "finish_reason": finish}]}
    return b": keepalive\r\n\r\ndata: " + json.dumps(obj, ensure_ascii=False).encode() + b"\r\n\r\ndata: [DONE]\r\n\r\n"


class Reply:
    def __init__(self, data, status=200):
        self.data = data
        self.status = status
        self.closes = 0

    def read(self):
        chunk, self.data = self.data[:1], self.data[1:]
        return chunk

    def read_all(self):
        return self.data

    def close(self):
        self.closes += 1


class Transport:
    address = "127.0.0.1"
    port = 8888

    def __init__(self, payload, status=200, name="fixture"):
        self.selected = name
        self.models = Reply(json.dumps({"data": [
            {"id": name, "owned_by": "strata", "context_length": 4096},
            {"id": "vision", "owned_by": "strata", "architecture": {"output_modalities": ["image"]}},
        ]}).encode())
        self.answer = Reply(payload, status)
        self.requests = []

    def request(self, method, path, headers=None, body=None, cancelled=None):
        self.requests.append((method, path, body))
        if method == "GET":
            assert path == "/v1/models"
            return self.models
        assert method == "POST" and path == "/v1/chat/completions"
        return self.answer


def request(name="fixture"):
    return {"model": name, "messages": [{"role": "user", "content": "hi"}], "stream": True}


@pytest.mark.parametrize("name", MODELS)
def test_advertised_names_pass_through_without_retokenizing(name):
    client = Transport(wire(name), name=name)
    body = dict(request(name), tools=[{"type": "function", "function": {"name": "read"}}],
                thinking={"type": "disabled"}, max_tokens=72)
    events = []
    StrataClient(8888, client).chat(body, events.append)
    assert events[0]["choices"][0]["delta"]["content"] == "你好"
    assert json.loads(client.requests[-1][2]) == body
    assert client.answer.closes == client.models.closes == 1


def test_preserves_tool_reasoning_and_usage_events():
    records = [
        {"model": "fixture", "choices": [{"delta": {"reasoning_content": "a"}}]},
        {"model": "fixture", "choices": [{"delta": {"tool_calls": [{"index": 0}]}, "finish_reason": "tool_calls"}]},
        {"model": "fixture", "choices": [], "usage": {"total_tokens": 14}},
    ]
    chunks = [b"data: " + json.dumps(r, indent=2).encode().replace(b"\n", b"\ndata: ") for r in records]
    transport = Transport(b"\n\n".join(chunks + [b"data: [DONE]", b""]))
    events = []
    StrataClient(8888, transport).chat(request(), events.append)
    assert records == events


@pytest.mark.parametrize(("payload", "status", "code"), [
    (wire("other"), 200, "model_mismatch"),
    (wire()[:-6], 200, "stream_incomplete"),
    (wire(finish=None), 200, "stream_incomplete"),
    (b"data: [DONE]\n\n", 200, "stream_incomplete"),
    (b"data: not-json\n\n", 200, "invalid_response"),
    (b'data: {"error":{"code":"overloaded","message":"busy"}}\n\n', 200, "overloaded"),
    (b'{"error":{"code":"context_length_exceeded","message":"overflow"}}', 400, "context_length_exceeded"),
    (b"bad gateway", 502, "engine_error"),
])
def test_stream_errors_close_once(payload, status, code):
    transport = Transport(payload, status)
    with pytest.raises(StrataError) as exc:
        StrataClient(8888, transport).chat(request(), lambda chunk: None)
    assert exc.value.code == code
    assert transport.answer.closes == 1


@pytest.mark.parametrize("name", ["unknown", "vision"])
def test_wrong_model_never_posts(name):
    transport = Transport(b"")
    with pytest.raises(StrataError, match="advertise"):
        StrataClient(8888, transport).chat(request(name), lambda chunk: None)
    assert [r[0] for r in transport.requests] == ["GET"]
    assert transport.models.closes == 1


def test_loopback_only_and_no_redirects():
    transport = Transport(b"")
    transport.address = "example.org"
    with pytest.raises(ValueError):
        StrataClient(8888, transport)
    for port in [0, True, 65536, -1]:
        with pytest.raises(ValueError):
            StrataClient(port)
    redirect = Transport(b"", 302)
    with pytest.raises(StrataError) as caught:
        StrataClient(8888, redirect).chat(request(), lambda chunk: None)
    assert caught.value.status == 302 and len(redirect.requests) == 2


def test_cancel_or_callback_failure_releases_the_stream():
    transport = Transport(wire())
    events = []
    with pytest.raises(StrataError) as exc:
        StrataClient(8888, transport).chat(request(), events.append, lambda: bool(events))
    assert exc.value.code == "cancelled" and len(events) == transport.answer.closes == 1
    transport = Transport(wire())
    def fail(event):
        raise BrokenPipeError
    with pytest.raises(BrokenPipeError):
        StrataClient(8888, transport).chat(request(), fail)
    assert transport.answer.closes == 1


def test_pre_cancel_does_not_contact_the_engine():
    transport = Transport(wire())
    with pytest.raises(StrataError, match="cancelled"):
        StrataClient(8888, transport).models(lambda: True)
    assert not transport.requests


class TokenTransport(Transport):
    def request(self, method, path, headers=None, body=None, cancelled=None):
        if method == "GET":
            return super().request(method, path, headers, body, cancelled)
        assert path in ("/v1/tokenize", "/v1/detokenize")
        self.requests.append((method, path, body))
        return self.answer


@pytest.mark.parametrize("output", [
    {"count": 1, "tokens": [1, 2]},
    {"count": True, "tokens": [42]},
    {"count": 1, "tokens": [False]},
    {"count": 2, "tokens": [-1, 2]},
    {"count": 0, "tokens": "bad"},
])
def test_reject_inconsistent_external_token_ids(output):
    transport = TokenTransport(json.dumps(output).encode())
    with pytest.raises(StrataError, match="token count"):
        StrataClient(8888, transport).tokenize(dict(model="fixture", prompt="hi"))
    assert transport.answer.closes == 1


def test_external_template_preserves_request_and_reports_context():
    transport = TokenTransport(b'{"count":2,"tokens":[1,12],"max_model_len":8192}')
    req = dict(request(), add_generation_prompt=False, tools=[{"type": "function"}])
    result = StrataClient(8888, transport).tokenize(req)
    assert json.loads(transport.requests[-1][2]) == req
    assert result == dict(count=2, tokens=[1, 12], max_model_len=8192)


def test_legacy_token_endpoint_has_no_local_tokenizer_fallback():
    transport = TokenTransport(b"", 404)
    with pytest.raises(StrataError) as caught:
        StrataClient(8888, transport).detokenize("fixture", [1, 12])
    assert caught.value.code == "unsupported"
    assert transport.answer.closes == 1


@pytest.mark.parametrize("fields", [{}, {"messages": [], "prompt": "hi"}, {"prompt": 5}, {"messages": []}])
def test_bad_token_request_does_not_connect(fields):
    transport = TokenTransport(b"")
    client = StrataClient(8888, transport)
    with pytest.raises(ValueError):
        client.tokenize(dict(model="fixture", **fields))
    with pytest.raises(ValueError):
        client.detokenize("fixture", [False])
    assert not transport.requests


def test_non_stream_answer_preserves_native_tool_calls_and_reasoning():
    message = {"role": "assistant", "reasoning_content": "decide", "tool_calls": [{"id": "call"}]}
    response = {"model": "fixture", "choices": [{"message": message, "finish_reason": "tool_calls"}]}
    transport = Transport(json.dumps(response).encode())
    assert StrataClient(8888, transport).chat(dict(request(), stream=False)) == response
    assert transport.answer.closes == 1
