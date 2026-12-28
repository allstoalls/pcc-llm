"""Connect explicitly to a Strata engine on IPv4 loopback.

The external engine owns its model pack, tokenizer, chat template, sampling
and tools. Model IDs come from that instance, never a hard-coded family
alias. No connection failure selects a different model or another service.
"""

from __future__ import annotations

import json


class StrataError(Exception):
    def __init__(self, code: str, message: str, status: int = 0) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


def _check_cancel(cancelled):
    if cancelled is not None and cancelled():
        raise StrataError("cancelled", "Strata request cancelled")


def _error(data, status):
    error = data.get("error") if isinstance(data, dict) else None
    if isinstance(error, dict):
        return StrataError(str(error.get("code") or "engine_error"),
                           str(error.get("message") or "Strata refused the request"), status)
    return StrataError("engine_error", f"Strata returned HTTP {status}", status)


def _json(data):
    try:
        obj = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError):
        raise StrataError("invalid_response", "invalid Strata JSON") from None
    if not isinstance(obj, dict):
        raise StrataError("invalid_response", "expected a JSON object from Strata")
    return obj


def _response(response):
    data = response.read_all()
    if response.status != 200:
        try:
            error = _json(data)
        except StrataError:
            error = {}
        raise _error(error, response.status)
    obj = _json(data)
    if "error" in obj:
        raise _error(obj, response.status)
    return obj


def _text_models(obj):
    if not isinstance(obj.get("data"), list):
        raise StrataError("invalid_response", "missing model list")
    result = []
    seen = set()
    for item in obj["data"]:
        if not isinstance(item, dict) or item.get("owned_by") != "strata":
            raise StrataError("invalid_response", "expected a Strata model")
        architecture = item.get("architecture", {})
        if not isinstance(architecture, dict):
            raise StrataError("invalid_response", "invalid model architecture")
        outputs = architecture.get("output_modalities", ["text"])
        if not isinstance(outputs, list):
            raise StrataError("invalid_response", "invalid Strata output modalities")
        if "text" not in outputs:
            continue
        if "alias_of" in item and (not isinstance(item["alias_of"], str) or not item["alias_of"]):
            raise StrataError("invalid_response", "invalid Strata alias")
        name = item.get("id")
        if not isinstance(name, str) or not name or name in seen:
            raise StrataError("invalid_response", "missing or duplicate Strata model ID")
        seen.add(name)
        result.append(item)
    return result


def _event_data(response, cancelled):
    """Parse HTTP body chunks independent of line, JSON and UTF-8 boundaries."""
    pending = b""
    lines = []
    size = 0
    while True:
        _check_cancel(cancelled)
        chunk = response.read()
        if not chunk:
            raise StrataError("stream_incomplete", "Strata stream ended before [DONE]")
        parts = (pending + chunk).split(b"\n")
        pending = parts.pop()
        for raw in parts:
            line = raw.removesuffix(b"\r")
            if line.startswith(b"data:"):
                part = line[5:].removeprefix(b" ")
                size += len(part) + 1
                lines.append(part)
            elif not line and lines:
                data = b"\n".join(lines)
                lines = []
                size = 0
                if data == b"[DONE]":
                    return
                yield _json(data)
            if size > 4 * 1024 * 1024:
                raise StrataError("invalid_response", "oversize Strata event")
        if len(pending) > 4 * 1024 * 1024:
            raise StrataError("invalid_response", "oversize Strata line")


def _validate_reply(record, names):
    if "error" in record:
        raise _error(record, 200)
    if record.get("model") not in names:
        raise StrataError("model_mismatch", "Strata replied for a different model")
    choices = record.get("choices")
    if not isinstance(choices, list) or not all(isinstance(choice, dict) for choice in choices):
        raise StrataError("invalid_response", "invalid Strata choices")
    return choices


class StrataClient:
    """One explicit service. Supply a gateway HTTP client or use the Python host adapter."""

    def __init__(self, port: int, transport=None) -> None:
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("expected a loopback port")
        if transport is None:
            from pcc_llm.strata_host import HostClient
            transport = HostClient(port)
        if transport.address != "127.0.0.1" or transport.port != port:
            raise ValueError("Strata requires the configured IPv4 loopback endpoint")
        self.transport = transport

    def models(self, cancelled=None) -> list[dict]:
        _check_cancel(cancelled)
        response = self.transport.request("GET", "/v1/models", cancelled=cancelled)
        try:
            return _text_models(_response(response))
        finally:
            response.close()

    def _select(self, model, cancelled):
        for item in self.models(cancelled):
            if item["id"] == model:
                return item
        raise StrataError("model_not_found", f"Strata does not advertise {model!r}", 404)

    def _post(self, path, request, cancelled):
        _check_cancel(cancelled)
        body = json.dumps(request, ensure_ascii=False, allow_nan=False).encode("utf-8")
        return self.transport.request("POST", path, [("content-type", "application/json")], body, cancelled)

    def _tokens(self, path, request, cancelled):
        if not isinstance(request, dict) or not isinstance(request.get("model"), str):
            raise ValueError("select an exact model ID")
        self._select(request["model"], cancelled)
        response = self._post(path, request, cancelled)
        try:
            if response.status == 404:
                raise StrataError("unsupported", f"this Strata server lacks {path}", 404)
            return _response(response)
        finally:
            response.close()

    def tokenize(self, request: dict, cancelled=None) -> dict:
        """Use this server's exact tokenizer and template, without generation."""
        if not isinstance(request, dict) or ("prompt" in request) == ("messages" in request):
            raise ValueError("provide either prompt or messages")
        if "prompt" in request and not isinstance(request["prompt"], str):
            raise ValueError("expected a text prompt")
        if "messages" in request and (not isinstance(request["messages"], list) or not request["messages"]):
            raise ValueError("send a nonempty message list")
        answer = self._tokens("/v1/tokenize", request, cancelled)
        ids = answer.get("tokens")
        count = answer.get("count")
        if (not isinstance(ids, list) or type(count) is not int or count != len(ids)
                or any(type(t) is not int or t < 0 for t in ids)):
            raise StrataError("invalid_response", "invalid Strata token count or IDs")
        return answer

    def detokenize(self, model: str, tokens: list[int], cancelled=None) -> str:
        """Decode with the selected server, never a tokenizer from another family."""
        if not isinstance(tokens, list) or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError("expected nonnegative token IDs")
        answer = self._tokens("/v1/detokenize", {"model": model, "tokens": tokens}, cancelled)
        text = answer.get("content")
        if not isinstance(text, str):
            raise StrataError("invalid_response", "missing Strata text")
        return text

    def chat(self, request: dict, on_chunk=None, cancelled=None):
        """Send a chat body unchanged. A streaming call requires an event consumer."""
        if not isinstance(request, dict) or not isinstance(request.get("model"), str):
            raise ValueError("select an exact model ID")
        if not isinstance(request.get("messages"), list) or not request["messages"]:
            raise ValueError("send a nonempty message list")
        stream = request.get("stream", False)
        if type(stream) is not bool or stream != (on_chunk is not None):
            raise ValueError("supply on_chunk exactly when stream is true")
        if stream and not callable(on_chunk):
            raise ValueError("on_chunk must be callable")
        model = request["model"]
        selected = self._select(model, cancelled)
        names = (model, selected.get("alias_of", model))
        response = self._post("/v1/chat/completions", request, cancelled)
        try:
            if response.status != 200 or not stream:
                answer = _response(response)
                if not _validate_reply(answer, names):
                    raise StrataError("invalid_response", "empty Strata answer")
                return answer
            finished = False
            for event in _event_data(response, cancelled):
                _check_cancel(cancelled)
                for choice in _validate_reply(event, names):
                    if choice.get("finish_reason") is not None:
                        finished = True
                on_chunk(event)
            _check_cancel(cancelled)
            if not finished:
                raise StrataError("stream_incomplete", "Strata omitted the finish reason")
            return None
        finally:
            response.close()
