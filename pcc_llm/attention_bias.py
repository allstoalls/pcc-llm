"""One immutable attention intervention per engine and KV cache."""

from __future__ import annotations

import math
import struct
from typing import Optional

from pcc_llm.llama2c import Config


class AttentionBias:
    """Add a binary32 logit bias to keys [start, stop) from query first onward."""

    def __init__(self, layer: int, start: int, stop: int, first: int, value: float) -> None:
        self.layer = layer
        self.start = start
        self.stop = stop
        self.first = first
        self.value = value


def bind_bias(config: Config, bias: Optional[AttentionBias]):
    """Snapshot before allocating state so later caller edits cannot affect replay."""
    if bias is None:
        return (-1, 0, 0, 0, 0.0)
    layer, start, stop, first = bias.layer, bias.start, bias.stop, bias.first
    for index in (layer, start, stop, first):
        if type(index) is not int:
            raise ValueError("attention indices must be integers")
    if not 0 <= layer < config.n_layers:
        raise ValueError("attention layer outside model")
    if not 0 <= start < stop <= config.seq_len or not 0 <= first < config.seq_len:
        raise ValueError("attention positions outside context")
    if type(bias.value) is not float or not math.isfinite(bias.value):
        raise ValueError("attention bias must be a finite float")
    if abs(bias.value) > 3.4028234663852886e38:
        raise ValueError("attention bias exceeds binary32")
    value = struct.unpack("<f", struct.pack("<f", bias.value))[0]
    if value == 0.0:
        return (-1, 0, 0, 0, 0.0)
    return (layer, start, stop, first, value)


def bias_revision(revision: str, bound) -> str:
    layer, start, stop, first, value = bound
    if layer < 0:
        return revision
    bits = struct.pack("<f", value).hex()
    return f"{revision}/attention-1/{layer}/{start}/{stop}/{first}/{bits}"
