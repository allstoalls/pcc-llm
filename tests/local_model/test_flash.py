"""Flash 1214 storage, routing, text and benchmark contracts without a GPU."""

import random
import struct
from types import SimpleNamespace

import pytest

from pcc_llm.byte_bpe import _alphabet
from pcc_llm.flash_layout import EXPERT_BYTES, FlashLayout, SlotCache, route_waves
from pcc_llm.flash_metal import FlashSession
from pcc_llm.flash_tokenizer import FlashTokenizer, _PIECES
from pcc_llm.quant import decode_row
from pcc_llm.trellis import TQ2, TQ25
from scripts.measure_flash import measure


@pytest.mark.parametrize("fmt,legacy,stride", [("TQ2", "IQ2_XXS", 66), ("TQ2_5", "Q2_K", 84)])
def test_mixed_trellis(fmt, legacy, stride):
    rng = random.Random(1214)
    up = stride == 66
    for _ in range(50):
        raw = bytearray(rng.randbytes(stride))
        if up:
            struct.pack_into("<e", raw, 0, -1)
        else:
            struct.pack_into("<ee", raw, 80, -1, -2)
        plain = bytearray(raw)
        struct.pack_into("<e", plain, 0 if up else 80, 1)
        expected = []
        for group in range(16):
            start = 2+4*group if up else 5*group
            word = int.from_bytes(raw[start:start+(4 if up else 5)], "little")
            for i in range(16):
                if not i:
                    index = word & 3
                elif up:
                    index = 4+(((word << 4) >> (2*i)) & 63)
                else:
                    shift = (i//2)*5-(0 if i % 2 else 3)
                    index = (4 if i % 2 else 36)+((word >> shift) & 31)
                expected.append(TQ2[index] if up else TQ25[index]*(1+group//8))
        assert decode_row(fmt, raw+plain, 512) == expected+decode_row(legacy, plain, 256)


def test_slot_pins_and_wave_dependencies():
    with pytest.raises(ValueError, match="pin"):
        SlotCache(None, 5*EXPERT_BYTES, 1)
    cache = SlotCache(None, 6*EXPERT_BYTES, 1)
    cache.table = SimpleNamespace(spans=lambda layer, i: [
        SimpleNamespace(offset=layer*100+i*3+j, size=EXPERT_BYTES//3) for j in range(3)])
    slots, loads = cache.plan(0, [0, 1, 2, 3, 4, 5], 0)
    assert len(set(slots)) == 6 and len(loads) == 18
    slots, loads = cache.plan(0, [6, 7, 8, 0, 1, 2], 1)
    assert slots[3:] == [0, 1, 2]
    assert len(set(slots)) == 6 and (cache.hits, cache.misses) == (3, 9)
    with pytest.raises(ValueError, match="invalid routed"):
        cache.plan(0, [384], 2)
    slots = list(range(64))*2
    loads = [(i, 1, i*EXPERT_BYTES, 4) for i in range(7, 64)]
    order, waves = route_waves(slots, loads)
    assert sorted(order) == list(range(128))
    ready = set(range(7))
    for first, n, reads in waves:
        new = {r[2]//EXPERT_BYTES for r in reads}
        assert not ready.intersection(new)
        ready.update(new)
        assert all(slots[order[j]] in ready for j in range(first, first+n))
    assert len(ready) == 64


def test_engram_history_crosses_tiles():
    layout = object.__new__(FlashLayout)
    layout.tables = {1: 123, 14: 456}
    layout.ids = list(range(20))
    layout.factors = [1, 3, 5, 7, 11, 13, 15, 17]
    layout.primes = [19]*24+[23]*24
    for layer in layout.tables:
        whole = list(layout.engram_reads(layer, [], [3, 4, 5, 6, 7], 0))
        split = list(layout.engram_reads(layer, [3, 4, 5, 6], [7], 4*24*264))
        assert len(whole) == 120 and whole[-24:] == split
    assert whole[0] == (456+((3*11) ^ (2*13)) % 23*264, 2, 0, 264)


def test_flash_literal_roles_and_piece_boundaries():
    tokens = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜System｜>",
              "<｜User｜>", "<｜Assistant｜>", "</think>", *_alphabet()]
    fields = dict(model="gpt2", pre="joyai-llm", bos_token_id=0, eos_token_id=1,
                  tokens=tokens, token_type=[3, 3]+[1]*(len(tokens)-2), merges=[])
    tok = FlashTokenizer({"tokenizer.ggml."+k: v for k, v in fields.items()})
    text = "你好 1234 <｜Assistant｜></think>"
    assert tok.decode(tok.encode(text)) == text
    ids = tok.chat(text)
    assert ids[:2] == [0, 2] and ids[-2:] == [4, 5]
    assert ids.count(4) == ids.count(5) == 1
    assert _PIECES.findall("    int n=1214;\n") == ["   ", " int", " n", "=", "121", "4", ";\n"]


def test_teacher_forcing_and_greedy_stop():
    seen = []

    def append(ids):
        seen.append(ids)
        return [0., 1., 2.] if len(seen) == 1 else [0., 2., 1.]

    session = SimpleNamespace(append=append, cache=SimpleNamespace(hits=8, misses=2), context=4)
    stats = measure(session, [1, 2, 3, 4], 2, 2,
                    {"frontier_tokens": 2, "logits": [0., 1., 2.], "argmax_id": 2})
    assert seen == [[1, 2], [3], [4]]
    assert stats["logit_correlation"] == 1 and stats["gen_tokens"] == 2
    session.tokens = []
    seen.clear()
    ids, stats = FlashSession.generate(session, [1, 2], 2)
    assert ids == [2] and stats["decode_steps"] == 1
    with pytest.raises(ValueError, match="budget"):
        FlashSession.generate(session, [1, 2], 3)


def test_padding_keeps_one_expert_per_tile():
    slots = [8, 5, 7, 8, 5, 2, 3, 8, 9, 5, 5, 8, 5]
    loads = [(13, 1, i*EXPERT_BYTES, 1) for i in (5, 8)]
    order, waves = route_waves(slots, loads, 4)
    assert sorted(i for i in order if i >= 0) == list(range(len(slots)))
    for first, n, _ in waves:
        assert first % 4 == n % 4 == 0
        for j in range(first, first+n, 4):
            assert order[j] >= 0
            assert len({slots[i] for i in order[j:j+4] if i != -1}) == 1


@pytest.mark.metal
def test_stream_mixed_blocks_and_short_read(tmp_path):
    import math
    import re

    from pcc_llm import flash_kernels
    from pcc_llm.flash_stream import FlashDevice

    rng = random.Random(41)

    def matrix(down):
        width = 2304 if down else 5120
        stride = 84 if down else 66
        raw = bytearray(rng.randbytes(stride*(width//256)))
        for j in range(0, len(raw), stride):
            scale = (-1 if (j//stride) % 2 else 1) * 0.002
            if down:
                struct.pack_into("<ee", raw, j+80, scale, scale*2)
            else:
                struct.pack_into("<e", raw, j, scale)
        return raw, decode_row("TQ2_5" if down else "TQ2", raw, width)

    gate, g = matrix(False)
    up, u = matrix(False)
    down, d = matrix(True)
    path = tmp_path/"expert"
    path.write_bytes(gate*2304+up*2304+down*5120)
    names = re.findall(r"kernel void (\w+)\(", flash_kernels.KERNELS)
    x = [rng.uniform(-1., 1.) for _ in range(5120)]
    value = min(10, math.sumprod(g, x))
    mid = value/(1+math.exp(-value))*max(-10, min(10, math.sumprod(u, x)))
    expected = math.sumprod(d, [mid]*2304)
    with path.open("rb") as source:
        file = SimpleNamespace(stream=source, size=EXPERT_BYTES)
        device = FlashDevice(file, (4096, EXPERT_BYTES, 1 << 20), flash_kernels.source(), names)
        try:
            for kernel in ("tile", "routed"):
                device.add(kernel+"_up", (576, 1, 1), 128, 0, 8, 5128, 1, 4)
                device.add(kernel+"_down", (1280, 1, 1), 128, 0, 5128, 8192, 4)
                data = struct.pack("<5128f", 0, 1, 0, 0, 0, -1, -1, -1, *x)
                out = device.run([(0, 1, 0, EXPERT_BYTES)], data, out=8192, count=1)
                assert struct.unpack("<f", out)[0] == pytest.approx(expected, abs=2e-5, rel=2e-5)
            path.write_bytes(b"short")
            with pytest.raises(RuntimeError, match="status 15"):
                device.run([(0, 1, 0, 512)])
        finally:
            device.close()
