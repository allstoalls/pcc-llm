"""Deterministic handoff and disconnection checks without a gateway."""

import threading

import pytest

from pcc_llm.chat_exchange import ChatExchange


class Disconnect:
    def __init__(self):
        self.event = threading.Event()

    def is_cancelled(self):
        return self.event.is_set()


def test_demand_controls_each_decode():
    call = ChatExchange(b"", "id", 1, Disconnect())
    decoded = []

    def produce():
        for value in [b"a", b"b"]:
            decoded.append(value)
            call.write(value)
        call.finish()

    worker = threading.Thread(target=produce)
    worker.start()
    try:
        assert call.ready.wait(2)
        chunks = call.chunks()
        assert next(chunks) == b"a"
        assert decoded == [b"a"]
        assert next(chunks) == b"b"
        assert not call.finished.is_set()
        assert list(chunks) == []
        assert call.finished.is_set()
    finally:
        call.cancel()
        worker.join(2)
        assert not worker.is_alive()


@pytest.mark.parametrize("action", ["drop", "close", "shutdown"])
def test_abandonment_unblocks_a_waiting_writer(action):
    call = ChatExchange(b"", "id", 1, Disconnect())
    worker = threading.Thread(target=call.write, args=(b"event",))
    worker.start()
    try:
        assert call.ready.wait(2)
        chunks = call.chunks()
        if action == "drop":
            call.cancellation.event.set()
        elif action == "close":
            assert next(chunks) == b"event"
            chunks.close()
        else:
            call.cancel()
        worker.join(2)
        assert not worker.is_alive()
        assert call.cancelled()
    finally:
        call.cancel()
        worker.join(2)


def test_failure_does_not_look_like_a_successful_end():
    call = ChatExchange(b"", "id", 1, Disconnect())
    call.failed = True
    call.finish()
    with pytest.raises(RuntimeError, match="failed"):
        next(call.chunks())
