"""An engine's owner, admission, cancellation, shutdown and errors on CPython."""

import json
import threading

import pytest

from pcc_llm import chat_worker


class Connection:
    def __init__(self):
        self.disconnected = threading.Event()

    def is_cancelled(self):
        return self.disconnected.is_set()


BODY = json.dumps({"model": "test", "stream": True, "max_tokens": 2,
                   "messages": [{"role": "user", "content": "hi"}]}).encode()


@pytest.fixture
def worker(monkeypatch, fixed_engine):
    monkeypatch.setattr(chat_worker, "engine_open", lambda *a, **kw: fixed_engine)
    owner = chat_worker.EngineWorker("test", "checkpoint", "tokenizer")
    owner.start()
    try:
        yield owner
    finally:
        owner.shutdown()
        assert not owner.thread.is_alive()
        assert not fixed_engine._open


def test_worker_owns_the_engine(monkeypatch, fixed_engine):
    calls = []

    def record(operation):
        def observed(*args, **kwargs):
            calls.append((operation.__name__, threading.get_ident()))
            return operation(*args, **kwargs)
        return observed

    def open_model(path, tokenizer_path):
        assert (path, tokenizer_path) == ("file", "tok")
        return fixed_engine

    monkeypatch.setattr(chat_worker, "engine_open", record(open_model))
    for name in ("chat_models", "chat_open", "chat_stream", "engine_close"):
        monkeypatch.setattr(chat_worker, name, record(getattr(chat_worker, name)))
    owner = chat_worker.EngineWorker("test", "file", "tok")
    owner.start()
    try:
        call = owner.submit(BODY, Connection())
        assert call.ready.wait(2)
        assert owner.submit(BODY, Connection()) is None
        assert json.loads(owner.models)["data"][0]["id"] == "test"
        assert b"[DONE]" in b"".join(call.chunks())
    finally:
        owner.shutdown()
    assert [name for name, _ in calls] == ["open_model", "chat_models", "chat_open", "chat_stream", "engine_close"]
    assert {ident for _, ident in calls} == {owner.thread.ident}
    assert owner.thread.ident != threading.get_ident()
    assert owner.submit(BODY, Connection()) is None


def test_refusal_disconnect_and_retry(worker, fixed_engine):
    refused = worker.submit(b"{}", Connection())
    assert refused.finished.wait(2)
    assert refused.error.code == "model_not_found"
    conn = Connection()
    call = worker.submit(BODY, conn)
    assert call.ready.wait(2)
    assert worker.submit(BODY, Connection()) is None
    conn.disconnected.set()
    assert call.finished.wait(2)
    assert fixed_engine.counters().generated_tokens == 0
    retry = worker.submit(BODY, Connection())
    assert retry.call_id != call.call_id
    assert b"[DONE]" in b"".join(retry.chunks())
    assert fixed_engine.counters().generated_tokens == 2


def test_shutdown_with_unread_stream(worker):
    call = worker.submit(BODY, Connection())
    assert call.ready.wait(2)
    worker.shutdown()
    assert call.finished.is_set() and call.cancelled()
    assert not worker.thread.is_alive()


def test_missing_model_leaves_no_thread(tmp_path):
    owner = chat_worker.EngineWorker("test", str(tmp_path / "absent"), "no-tokenizer")
    with pytest.raises(FileNotFoundError):
        owner.start()
    assert not owner.thread.is_alive()


def test_engine_failure_is_terminal(worker, fixed_engine, monkeypatch):
    def fail(token, pos):
        raise RuntimeError("failed launch")

    monkeypatch.setattr(fixed_engine, "_forward", fail)
    call = worker.submit(BODY, Connection())
    assert call.finished.wait(2)
    assert call.failed
    assert str(worker.failure) == "failed launch"
    assert worker.submit(BODY, Connection()) is None


def test_disconnect_during_prefill_retains_completed_prefix(worker, fixed_engine, monkeypatch):
    conn = Connection()
    original = fixed_engine._forward

    def disconnect(token, pos):
        if pos == 1:
            conn.disconnected.set()
        return original(token, pos)

    monkeypatch.setattr(fixed_engine, "_forward", disconnect)
    interrupted = worker.submit(BODY, conn)
    assert interrupted.finished.wait(2)
    assert interrupted.cancelled() and not interrupted.failed and not interrupted.chunk
    assert fixed_engine.counters().positions == 2
    assert fixed_engine.counters().generated_tokens == 0
    retry = worker.submit(BODY, Connection())
    assert b"[DONE]" in b"".join(retry.chunks())
    assert fixed_engine.counters().reused_tokens == 2
