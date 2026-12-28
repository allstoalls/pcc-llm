"""Real loopback TCP and GatewayConnection, with host sockets and fixed logits.

CPython owns the sockets and threads in this test. The gateway owns HTTP/1
parsing, dispatch, response framing and disconnect notification.
"""

from contextlib import contextmanager
import http.client
import json
import socket
import threading
import time

import pytest

from pcc_llm import chat, chat_worker

pytestmark = pytest.mark.gateway
PATH = "/v1/chat/completions"


class HostSocket:
    native_virtual_threads = False
    local_body_streaming = False

    def __init__(self, sock):
        self.sock = sock
        self.writing = threading.Event()
        self.resume = threading.Event()
        self.resume.set()

    def now_ms(self):
        return int(time.monotonic() * 1000)

    def read(self, fd, limit):
        from pcc_gateway.server import PCC_SOCKET_EOF, PCC_SOCKET_PROGRESS

        data = self.sock.recv(min(limit, 17))
        return (PCC_SOCKET_PROGRESS if data else PCC_SOCKET_EOF), data

    def write(self, fd, data):
        from pcc_gateway.server import PCC_SOCKET_PROGRESS

        if b"data: " in data:
            self.writing.set()
            assert self.resume.wait(5)
        return PCC_SOCKET_PROGRESS, self.sock.send(data[:71])

    def shutdown(self, fd):
        return 0

    def close(self, fd):
        self.sock.close()
        return 0


@contextmanager
def connect(app):
    from pcc_gateway.lifecycle import GatewayLifecycle
    from pcc_gateway.server import GatewayConfig, GatewayConnection

    with socket.create_server(("127.0.0.1", 0)) as listener:
        client = http.client.HTTPConnection(*listener.getsockname(), timeout=5)
        client.connect()
        peer, _ = listener.accept()
    peer.settimeout(5)
    io = HostSocket(peer)
    config = GatewayConfig()
    lifecycle = GatewayLifecycle(config, config.admission)
    lifecycle.start()
    lifecycle.started()
    assert lifecycle.admit_connection()
    generation = lifecycle.acquire_generation()
    connection = GatewayConnection(app, peer.fileno(), io, lifecycle, generation, config)

    def run():
        try:
            connection.run()
        except (BrokenPipeError, ConnectionResetError):
            # The disconnect test closes a peer during the first SSE write.
            if not io.writing.is_set():
                raise

    thread = threading.Thread(target=run)
    thread.start()
    try:
        yield client, io
    finally:
        client.close()
        io.resume.set()
        thread.join(6)
        assert not thread.is_alive()
        generation.release()
        lifecycle.release_connection()
        assert lifecycle.metrics.get("requests_active") == 0


@pytest.fixture
def service(monkeypatch, fixed_engine):
    from pcc_llm.chat_server import ChatRoutes

    monkeypatch.setattr(chat_worker, "engine_open", lambda *a, **kw: fixed_engine)
    worker = chat_worker.EngineWorker("test", "file", "tokenizer")
    app = ChatRoutes(worker).app()
    app.startup()
    try:
        yield app, worker
    finally:
        app.shutdown()


def post(client, **fields):
    body = dict(model="test", messages=[dict(role="user", content="hi")],
                stream=True, max_tokens=5, stream_options={"include_usage": True})
    body.update(fields)
    data = json.dumps(body).encode()
    client.request("POST", PATH, [data[:3], data[3:]], {"Content-Type": "application/json"}, encode_chunked=True)
    return client.getresponse()


def test_loopback_refusal_then_exact_sse(service, fixed_engine):
    app, worker = service
    with connect(app) as (client, _):
        response = post(client, max_tokens=128)
        assert response.status == 400
        assert response.read() == chat.error_body(chat.context_error(128, 4, 128))
        assert fixed_engine.counters().positions == 0
        assert fixed_engine.counters().context_refusals == 1
        response = post(client, response_format={"type": "json_schema", "json_schema": {
            "name": "choice", "schema": {"enum": ["yes"]},
        }})
        assert response.status == 200 and response.chunked
        assert response.getheader("Content-Type") == "text/event-stream"
        data = response.read()
        first = json.loads(data.split(b"\n")[0][6:])
        expected = chat.ChatStream("chatcmpl-2", first["created"], "test", fixed_engine.identity(), True)
        events = expected.start() + b"".join(expected.piece(bytes([byte])) for byte in b'"yes"')
        assert data == events + expected.finish("stop", 4, 5)
        assert worker.active is None


def test_busy_disconnect_and_retry_over_tcp(service, fixed_engine):
    app, worker = service
    with connect(app) as (slow, io), connect(app) as (client, _):
        io.resume.clear()
        response = post(slow, max_tokens=100)
        assert response.status == 200 and io.writing.wait(2)
        call = worker.active
        assert call is not None
        busy = post(client)
        assert busy.status == 503 and json.loads(busy.read())["error"]["code"] == "engine_busy"
        client.request("GET", "/v1/models")
        assert client.getresponse().read() == worker.models
        assert fixed_engine.counters().generated_tokens == 0
        slow.sock.shutdown(socket.SHUT_RDWR)
        response.close()
        slow.close()
        io.resume.set()
        assert call.finished.wait(3)
        assert call.cancellation.is_cancelled()
        assert fixed_engine.counters().generated_tokens < 100
        assert post(client).read().endswith(b"data: [DONE]\n\n")
        assert fixed_engine.counters().prefills == 2
