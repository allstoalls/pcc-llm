"""Serve chat on IPv4 loopback with the optional pcc-gateway package."""

from __future__ import annotations

from pcc_gateway.server import GatewayServer
from pcc_gateway.web import App, Request, Response, get, post

from pcc_llm.chat import error_body
from pcc_llm.chat_worker import EngineWorker


def _unavailable(code: str, message: str) -> Response:
    return Response.json({
        "error": {"type": "server_error", "message": message, "code": code, "param": None},
    }, status=503)


def _json(body: bytes, status: int = 200) -> Response:
    return Response.bytes(body, status=status, headers=[("content-type", "application/json")])


class ChatRoutes:
    def __init__(self, worker: EngineWorker) -> None:
        self.worker = worker

    def models(self, request: Request) -> Response:
        if self.worker.failure is not None or self.worker.stopping or not self.worker.models:
            return _unavailable("model_unavailable", "The engine is unavailable.")
        return _json(self.worker.models)

    def completions(self, request: Request) -> Response:
        call = self.worker.submit(request.read_body(), request.cancellation)
        if call is None:
            if self.worker.failure is not None or self.worker.stopping or not self.worker.models:
                return _unavailable("model_unavailable", "The engine is unavailable.")
            return _unavailable("engine_busy", "The engine is serving another request.")
        # The first event can only arrive after prefill. Do not commit an
        # HTTP 200 status before the engine has accepted the request.
        try:
            call.ready.wait()
            if call.error is not None:
                return _json(error_body(call.error), call.error.status)
            if call.failed or call.cancelled():
                return _unavailable("model_unavailable", "The engine is unavailable.")
            return Response.stream(call.chunks(), headers=[
                ("content-type", "text/event-stream"),
                ("cache-control", "no-cache"),
            ])
        except Exception:
            call.cancel()
            raise

    def app(self) -> App:
        return App(
            routes=[get("/v1/models", self.models), post("/v1/chat/completions", self.completions)],
            startup=[self.worker.start],
            shutdown=[self.worker.shutdown],
        )


def build_server(model_id: str, checkpoint: str, tokenizer: str, port: int) -> GatewayServer:
    if not model_id:
        raise ValueError("expected a model id")
    worker = EngineWorker(model_id, checkpoint, tokenizer)
    return GatewayServer(ChatRoutes(worker).app(), host="127.0.0.1", port=port, carrier_count=1)
