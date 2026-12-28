"""One chat stream between an engine thread and a gateway request.

The first event doubles as the signal that prefill succeeded. The consumer
acknowledges each event only when it asks for the next one. This bounds the
handoff to one chunk even for a stalled client. Only the producer uses timed
waits, to notice a disconnected gateway request whose iterator was dropped.
"""

from __future__ import annotations

import threading
from typing import Optional

from pcc_llm.chat import ChatError


class ChatExchange:
    def __init__(self, body: bytes, call_id: str, created: int, cancellation) -> None:
        self.body = body
        self.call_id = call_id
        self.created = created
        self.cancellation = cancellation
        self.ready = threading.Event()
        self.consumed = threading.Event()
        self.stopped = threading.Event()
        self.finished = threading.Event()
        self.chunk = b""
        self.error: Optional[ChatError] = None
        self.failed = False

    def cancelled(self) -> bool:
        return self.stopped.is_set() or self.cancellation.is_cancelled()

    def cancel(self) -> None:
        self.stopped.set()
        self.consumed.set()

    def write(self, chunk: bytes) -> None:
        """Called only by the producer, including for the terminal SSE events."""
        if self.cancelled():
            return
        self.chunk = chunk
        self.ready.set()
        while not self.consumed.wait(0.05):
            if self.cancelled():
                return
        self.consumed.clear()

    def finish(self) -> None:
        """Publish the terminal state after relinquishing the engine slot."""
        self.finished.set()
        self.ready.set()

    def chunks(self):
        """After HTTP headers, a producer failure must break the stream."""
        try:
            while True:
                self.ready.wait()
                if self.failed:
                    raise RuntimeError("engine failed during the stream")
                if self.finished.is_set() or self.cancelled():
                    return
                self.ready.clear()
                yield self.chunk
                self.consumed.set()
        finally:
            self.cancel()
