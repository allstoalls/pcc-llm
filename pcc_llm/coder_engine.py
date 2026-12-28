"""Dense DeepSeek-Coder inference over token IDs or text, using PCC Metal.

The session uses the same attention, residuals, SwiGLU, prefix reuse and
decoding as the llama2.c engine. Only the BF16 weight operations and rotary
pairing differ. Supply tokenizer_dir for text and chat. Otherwise callers
provide exact prompt IDs including any BOS and prior EOS tokens.
"""

from __future__ import annotations

import hashlib
import math
from typing import Optional

from pcc import gpu
from pcc_llm.coder_tokenizer import load_tokenizer
from pcc_llm.coder_weights import CoderWeights
from pcc_llm.engine import ENGINE_OWNER, Engine
from pcc_llm.trace import Identity, file_sha256

CODER_REVISION = "pcc-llm-coder-1"


@gpu.kernel
def _embed_bf16(table: gpu.ptr_bf16, x: gpu.ptr_f32, row: gpu.u32):
    i = gpu.thread_id_x()
    x[i] = table[row + i]


@gpu.kernel
def _rms_bf16(x: gpu.ptr_f32, w: gpu.ptr_bf16, out: gpu.ptr_f32, size: gpu.u32, epsilon: gpu.f32):
    lane = gpu.lane_id()
    ss = 0.0
    for j in range(lane, size, 32):
        ss = ss + x[j] * x[j]
    other = gpu.shuffle_xor(ss, 16)
    ss = ss + other
    other = gpu.shuffle_xor(ss, 8)
    ss = ss + other
    other = gpu.shuffle_xor(ss, 4)
    ss = ss + other
    other = gpu.shuffle_xor(ss, 2)
    ss = ss + other
    other = gpu.shuffle_xor(ss, 1)
    ss = ss + other
    ss = ss / float(size)
    ss = 1.0 / math.sqrt(ss + epsilon)
    for i in range(lane, size, 32):
        out[i] = w[i] * (ss * x[i])


@gpu.kernel
def _split_rope(
    q: gpu.ptr_f32, keys: gpu.ptr_f32, cosines: gpu.ptr_f32, sines: gpu.ptr_f32,
    row: gpu.u32, half_width: gpu.u32, at: gpu.u32,
):
    pair = gpu.thread_id_x()
    column = row + pair % half_width
    first = pair + (pair // half_width) * half_width
    second = first + half_width
    c = cosines[column]
    s = sines[column]
    a = q[first]
    b = q[second]
    q[first] = a * c - b * s
    q[second] = a * s + b * c
    a = keys[at + first]
    b = keys[at + second]
    keys[at + first] = a * c - b * s
    keys[at + second] = a * s + b * c


class CoderEngine(Engine):
    """Single-sequence engine. The memory cap covers the file and device payloads."""

    def __init__(
        self, config_path: str, model_path: str, window: int,
        record_logits: bool = False, budget_bytes: Optional[int] = None,
        tokenizer_dir: Optional[str] = None,
    ) -> None:
        tokenizer = None
        tokenizer_digest = None
        if tokenizer_dir is not None:
            tokenizer = load_tokenizer(tokenizer_dir)
            tokenizer_digest = tokenizer.digest
        self._coder = CoderWeights(config_path, model_path, window, budget_bytes)
        self._tensors: list = []
        self._open = True
        try:
            cfg = self._coder.config
            self.config = cfg.geometry
            self.plan = self._coder.plan
            self.owner = ENGINE_OWNER
            self._tokenizer = tokenizer
            if tokenizer is not None:
                if cfg.bos != tokenizer.bos_id or cfg.eos != tokenizer.eos_id:
                    raise ValueError("checkpoint and tokenizer disagree on BOS or EOS")
                if tokenizer.vocab_size > self.config.vocab_size:
                    raise ValueError("tokenizer exceeds checkpoint vocabulary")
            self.record_logits = record_logits
            self.rows: list[bytes] = []
            # File digests have a fixed 64-character width. Include config
            # and window so a trace cannot be replayed with different limits.
            inputs = file_sha256(config_path) + file_sha256(model_path) + str(window)
            digest = hashlib.sha256(inputs.encode("ascii")).hexdigest()
            self._identity = Identity(digest, tokenizer_digest, CODER_REVISION)
            groups = self._coder.groups
            self._embedding = groups["token_embedding_table"][0]
            self._rms_att = groups["rms_att_weight"]
            self._wq = groups["wq"]
            self._wk = groups["wk"]
            self._wv = groups["wv"]
            self._wo = groups["wo"]
            self._rms_ffn = groups["rms_ffn_weight"]
            self._w1 = groups["w1"]
            self._w2 = groups["w2"]
            self._w3 = groups["w3"]
            self._rms_final = groups["rms_final_weight"][0]
            self._wcls = groups["wcls"][0]
            self._allocate_state(cfg.eos)
        except Exception:
            self.close()
            raise

    def chat_template(self):
        return self._tokenizer

    def _no_tokenizer_message(self) -> str:
        return "DeepSeek-Coder requires token IDs"

    def _release_weights(self) -> None:
        self._coder.close()

    def _embed_token(self, token: int, dim: int) -> None:
        gpu.launch(_embed_bf16, self._embedding, self._x, token * dim, count=dim)

    def _normalize(self, weights, dim: int) -> None:
        gpu.launch(_rms_bf16, self._x, weights, self._xb, dim,
                   self._coder.config.epsilon, count=32, group=32)

    def _project_into(self, x, weights, out, width: int, rows: int, at: int) -> None:
        self._coder.project(x, weights, out, width, rows, at)

    def _rotate_heads(self, keys, pos: int, at: int) -> None:
        half = self.config.head_size // 2
        gpu.launch(_split_rope, self._q, keys, self._coder.cosines, self._coder.sines,
                   pos * half, half, at, count=self.config.dim // 2)
