"""One OS thread owns the engine from file mapping through device shutdown.

Admission is non-queuing. A refusal never takes a sequence, and a second
client cannot replace the active request. Model metadata is a snapshot
taken on startup, so discovery does not need to wait for a busy engine.
"""

from __future__ import annotations

import threading
import time
from typing import Optional

from pcc_llm.chat import ChatError
from pcc_llm.chat_engine import chat_models, chat_open, chat_stream
from pcc_llm.chat_exchange import ChatExchange
from pcc_llm.engine import Engine, PrefillCancelled, engine_close, engine_open


class EngineWorker:
    def __init__(self, model_id: str, checkpoint: str, tokenizer: str) -> None:
        self.model_id = model_id
        self.checkpoint = checkpoint
        self.tokenizer = tokenizer
        self.models = b""
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.started = threading.Event()
        self.thread = threading.Thread(target=self._run)
        self.stopping = False
        self.active: Optional[ChatExchange] = None
        self.sequence = 0
        self.failure: Optional[Exception] = None

    def start(self) -> None:
        self.thread.start()
        self.started.wait()
        if self.failure is not None:
            self.thread.join()
            raise self.failure

    def shutdown(self) -> None:
        with self.lock:
            self.stopping = True
            if self.active is not None:
                self.active.cancel()
            self.wake.set()
        self.thread.join()

    def submit(self, body: bytes, cancellation) -> Optional[ChatExchange]:
        with self.lock:
            if self.stopping or self.failure is not None or not self.started.is_set():
                return None
            if self.active is not None:
                return None
            self.sequence += 1
            call = ChatExchange(body, f"chatcmpl-{self.sequence}", int(time.time()), cancellation)
            self.active = call
            self.wake.set()
            return call

    def open_engine(self) -> Engine:
        return engine_open(self.checkpoint, tokenizer_path=self.tokenizer)

    def _run(self) -> None:
        try:
            engine = self.open_engine()
            try:
                self.models = chat_models(engine, self.model_id)
                self.started.set()
                self._serve(engine)
            finally:
                engine_close(engine)
        except Exception as error:
            with self.lock:
                self.failure = error
                if self.active is not None:
                    self.active.failed = True
                    self.active.finish()
                    self.active = None
            self.started.set()

    def _serve(self, engine: Engine) -> None:
        while True:
            self.wake.wait()
            self.wake.clear()
            with self.lock:
                call = self.active
                if call is None and self.stopping:
                    return
            if call is None:
                continue
            if not call.cancelled():
                try:
                    opened = chat_open(engine, self.model_id, call.body, call.cancelled)
                except PrefillCancelled:
                    call.cancel()
                except ChatError as refusal:
                    call.error = refusal
                else:
                    chat_stream(engine, opened, call.call_id, call.created, call.write, call.cancelled)
            with self.lock:
                self.active = None
                call.finish()
                if self.stopping:
                    return
