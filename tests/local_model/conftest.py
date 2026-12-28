"""A host-only engine with deterministic logits. No device or weights are used."""

import struct

import pytest

from pcc_llm import engine, llama2c, llama2c_tokenizer, trace


class FixedLogits(engine.Engine):
    """Use the production cache, tokenizer, masking, decoding and counters."""

    def __init__(self):
        pieces = [b"unk", b"bos", b"eos"] + [b"<0x%02X>" % byte for byte in range(256)] + [b" "]
        self._tokenizer = llama2c_tokenizer.Tokenizer(pieces, [0.0] * len(pieces), 6)
        self.config = llama2c.Config(8, 16, 1, 2, 1, len(pieces), 128)
        self._identity = trace.Identity("a" * 64, "b" * 64, "fixed-logits")
        self.owner = "test"
        self._open = True
        self.record_logits = False
        self._cached = []
        self._stop_token = llama2c.BOS
        self._logit_rows = 0
        self._prefills = self._prompt_tokens = self._reused_tokens = 0
        self._generated_tokens = self._positions = self._context_refusals = 0
        # Prefer raw 'x', then non-space bytes. An unconstrained step is visible.
        scores = [0.0] * len(pieces)
        scores[ord("x") + 3] = 2.0
        scores[ord(" ") + 3] = scores[-1] = -1.0
        self.logits = struct.pack("<260f", *scores)

    def _forward(self, token, pos):
        return self.logits

    def close(self):
        self._open = False


@pytest.fixture
def fixed_engine():
    return FixedLogits()
