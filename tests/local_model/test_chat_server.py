"""Host gateway routes with an actual engine worker and fixed logits."""

import json

import pytest

from pcc_llm import chat_worker

pytestmark = pytest.mark.gateway


@pytest.fixture
def app(monkeypatch, fixed_engine):
    from pcc_llm.chat_server import build_server

    monkeypatch.setattr(chat_worker, "engine_open", lambda *a, **kw: fixed_engine)
    server = build_server("test", "model", "tokenizer", 8197)
    assert (server.host, server.port, server.carrier_count) == ("127.0.0.1", 8197, 1)
    server.app.startup()
    try:
        yield server.app
    finally:
        server.app.shutdown()
        assert not fixed_engine._open


def _post(app, **fields):
    from pcc_gateway.web import BodyStream, Request

    record = dict(model="test", stream=True, max_tokens=2, messages=[dict(role="user", content="hi")])
    record.update(fields)
    body = BodyStream()
    body.feed(json.dumps(record).encode())
    body.finish()
    return app.dispatch(Request("POST", "/v1/chat/completions", body=body))


def test_busy_does_not_block_models_or_replace_the_first_stream(app, fixed_engine):
    from pcc_gateway.web import Request

    first = _post(app)
    assert first.status == 200 and first.streaming
    assert dict(first.headers)["content-type"] == "text/event-stream"
    busy = _post(app)
    assert busy.status == 503 and not busy.streaming
    assert json.loads(busy.body)["error"]["code"] == "engine_busy"
    discovery = app.dispatch(Request("GET", "/v1/models"))
    model = json.loads(discovery.body)["data"][0]
    assert (model["context_window"], model["max_output_tokens"]) == (128, 127)
    assert model["engine"]["revision"] == "fixed-logits"
    assert fixed_engine.counters().generated_tokens == 0
    assert b"[DONE]" in b"".join(first.body)
    assert fixed_engine.counters().prefills == 1
    assert b"[DONE]" in b"".join(_post(app).body)


@pytest.mark.parametrize(("fields", "status", "code"), [
    ({"model": "missing"}, 404, "model_not_found"),
    ({"max_tokens": 128}, 400, "context_length_exceeded"),
    ({"temperature": 0.7}, 400, "unsupported"),
    ({"response_format": {"type": "json_schema"}}, 400, "invalid_value"),
])
def test_refusals_are_json_before_headers(app, fixed_engine, fields, status, code):
    response = _post(app, **fields)
    assert response.status == status and not response.streaming
    assert dict(response.headers)["content-type"] == "application/json"
    assert json.loads(response.body)["error"]["code"] == code
    assert fixed_engine.counters().positions == 0


def test_failed_device_is_unavailable_without_exposing_details(app, fixed_engine, monkeypatch):
    from pcc_gateway.web import Request

    def fail(token, pos):
        raise ValueError("device detail")

    monkeypatch.setattr(fixed_engine, "_forward", fail)
    for response in (_post(app), _post(app), app.dispatch(Request("GET", "/v1/models"))):
        assert response.status == 503
        assert b"device detail" not in response.body
        assert json.loads(response.body)["error"]["code"] == "model_unavailable"


def test_external_server_resolves_installed_engine_and_gateway(tmp_path, package_site, monkeypatch):
    import os
    from pathlib import Path
    import shutil

    import pcc_gateway
    from pcc.frontends.python import pipeline_dependency_closure as closure

    entry = tmp_path / "serve.py"
    shutil.copyfile(Path(__file__).resolve().parents[2] / "examples/serve.py", entry)
    gateway = Path(pcc_gateway.__file__).resolve().parent
    monkeypatch.setenv("PCC_PACKAGE_SITE", os.pathsep.join([str(package_site), str(gateway.parent)]))
    sources, modules = closure._collect_relative_module_closure(str(entry))
    resolved = dict(zip(modules, sources, strict=True))
    closure._expand_required_native_builtin_providers(sources, modules, resolved)
    for name in ("chat_server", "chat_worker", "chat_exchange", "chat_engine", "chat", "engine", "grammar"):
        assert Path(resolved["pcc_llm." + name]) == package_site / "pcc_llm" / (name + ".py")
    assert Path(resolved["pcc_gateway.server"]) == gateway / "server.py"
    assert Path(resolved["pcc_gateway.web.app"]) == gateway / "web" / "app.py"
    assert "pcc_llm.llama2c_oracle" not in resolved


@pytest.mark.bf16
def test_coder_server_uses_the_installed_tokenizer_and_no_external_client(tmp_path, monkeypatch, package_site):
    import os
    from pathlib import Path
    import shutil

    import pcc_gateway
    from pcc.frontends.python import pipeline_dependency_closure as closure

    entry = tmp_path / "serve_coder.py"
    shutil.copyfile(Path(__file__).resolve().parents[2] / "examples" / entry.name, entry)
    gateway = Path(pcc_gateway.__file__).resolve().parent
    monkeypatch.setenv("PCC_PACKAGE_SITE", os.pathsep.join([str(package_site), str(gateway.parent)]))
    sources, modules = closure._collect_relative_module_closure(str(entry))
    resolved = dict(zip(modules, sources, strict=True))
    closure._expand_required_native_builtin_providers(sources, modules, resolved)
    for name in ("coder_server", "coder_tokenizer", "coder_engine", "coder_weights", "chat_worker"):
        assert Path(resolved["pcc_llm." + name]) == package_site / "pcc_llm" / (name + ".py")
    assert Path(resolved["pcc_gateway.server"]) == gateway / "server.py"
    assert not set(resolved).intersection({"pcc_llm.strata", "pcc_llm.strata_host", "transformers", "jinja2"})
