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


def test_measure_records_the_frontier_and_every_continuation():
    from array import array
    from hashlib import sha256

    outputs = [array("f", values) for values in ([2., 0.], [0., 1.], [0., 3.])]
    session = SimpleNamespace(append=lambda ids: outputs[ids[0]],
                              context=3, cache=SimpleNamespace(misses=0))
    trace = []
    measure(session, [0, 1, 2], 1, 2, trace=trace)
    assert [x["first"] for x in trace] == [0, 1, 1]
    assert [x["sha256"] for x in trace] == [sha256(x.tobytes()).hexdigest() for x in outputs]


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


def test_mapped_ranges_skip_experts_and_preserve_word_offsets():
    from pcc_llm.flash_layout import DenseRef, map_ranges
    from pcc_llm.packs import Span

    dense = {"last": Span(0, 1 << 35, 32), "b": Span(0, 8192, 8), "a": Span(0, 4112, 4)}
    regions, refs = map_ranges(dense, 4096)
    assert regions == [(4096, 4104), (1 << 35, 32)]
    assert refs == {"a": DenseRef(1, 4), "b": DenseRef(1, 1024), "last": DenseRef(2, 0)}
    with pytest.raises(ValueError, match="misaligned"):
        map_ranges({"bad": Span(0, 1, 4)})


def test_flash_arena_lifetimes_and_capacity():
    from pcc_llm.flash_metal import Arena

    for batch, context in ((1, 1), (17, 65), (4096, 4608)):
        a = Arena(batch, context)
        assert a.ring == batch+127
        assert a.heads == a.query
        assert a.groups >= a.heads+32768*batch
        assert a.groups+batch*8192 <= a.size
        assert a.rows+batch*24*66 <= a.chosen
        assert a.chosen+batch*30 <= a.gain
        assert a.down+batch*5120*6 <= a.size
        assert a.size*4 < 2 << 30


def test_reuse_cache_after_sequence_reset():
    cache = SlotCache(None, 6*EXPERT_BYTES, 1)
    cache.table = SimpleNamespace(spans=lambda layer, i: [
        SimpleNamespace(offset=i*EXPERT_BYTES, size=EXPERT_BYTES)])
    old, loads = cache.plan(0, [0, 1, 2, 3, 4, 5], 4096)
    assert len(loads) == 6
    session = SimpleNamespace(closed=False, cache=cache, tokens=[1]*4097)
    FlashSession.reset(session)
    assert session.tokens == []
    assert all(1 < score <= 4 for score in cache.scores.values())
    assert cache.plan(0, [0, 1, 2, 3, 4, 5], 0) == (old, [])
    assert len(cache.plan(0, [3, 4, 5, 6, 7, 8], 1)[1]) == 3


def test_long_prompt_retention_and_streaming():
    cache = SlotCache(None, 384*EXPERT_BYTES, 4096)
    cache.table = SimpleNamespace(spans=lambda layer, i: [
        SimpleNamespace(offset=i*EXPERT_BYTES, size=EXPERT_BYTES)])
    cache.plan(0, [0, 1, 2, 3, 4, 5]*3904+[6, 7, 8, 9, 10, 11]*192, 0)
    assert cache.scores[0, 6] > cache.scores[0, 0]
    got = []
    outputs = iter(([0, 0, 1], [0, 1, 0]))
    session = SimpleNamespace(tokens=[], context=3, cache=SimpleNamespace(hits=4, misses=2),
                              append=lambda ids: next(outputs))
    ids, stats = FlashSession.generate(session, [0], 2, on_token=got.append)
    assert got == ids == [2]
    assert stats["expert_hits"] == stats["expert_misses"] == 0


def test_decode_read_slices_cover_each_matrix_once():
    from pcc_llm.flash_layout import decode_reads

    jobs = [(1 << 35, 1, EXPERT_BYTES*2017, 3041280),
            (1 << 36, 1, EXPERT_BYTES*2017+6082560, 3870720)]
    chunks = decode_reads(jobs)
    assert len(chunks) == 4
    for i, (offset, _, dest, size) in enumerate(jobs):
        first, second = chunks[i*2:i*2+2]
        assert first == (offset, 1, dest, 2 << 20)
        assert second == (offset+first[3], 1, dest+first[3], size-first[3])
    assert decode_reads([]) == []


def test_reject_split_dense_weights_in_one_dispatch():
    from pcc_llm.flash_layout import DenseRef
    from pcc_llm.flash_stream import FlashDevice

    dev = object.__new__(FlashDevice)
    dev.keys, dev.ops = {"mixes": 0}, bytearray()
    with pytest.raises(ValueError, match="split Flash"):
        dev.add("mixes", (1, 1, 1), 32, 0, 0, DenseRef(1, 0), DenseRef(2, 512))
    assert not dev.ops
    dev.add("mixes", (1, 1, 1), 32, 0, 0, DenseRef(1, 0), DenseRef(1, 512))
    assert len(dev.ops) == 128
    assert struct.unpack_from("<q", dev.ops, 120) == (1,)


@pytest.mark.metal
def test_mapped_projections_match_the_original_reduction(tmp_path):
    import mmap
    import re

    from pcc_llm import flash_kernels
    from pcc_llm.flash_layout import DenseRef
    from pcc_llm.flash_stream import FlashDevice

    rng = random.Random(4096)
    width = 256
    q8 = b"".join(struct.pack("<e", .03125)+rng.randbytes(32) for _ in range(8*width//32))
    dense = struct.pack("<2048e", *(rng.uniform(-1., 1.) for _ in range(8*width)))
    data = struct.pack("<2048f", *(rng.uniform(-1., 1.) for _ in range(8*width)))
    path = tmp_path/"matrices"
    page = mmap.PAGESIZE
    path.write_bytes(q8.ljust(2*page, b"\0")+dense)
    regions = [(0, len(q8)), (2*page, len(dense))]
    names = re.findall(r"kernel void (\w+)\(", flash_kernels.KERNELS)
    with path.open("rb") as stream:
        file = SimpleNamespace(stream=stream, size=path.stat().st_size)
        device = FlashDevice(file, (4096, 4096, 16384), flash_kernels.source(), names, regions=regions)
        try:
            for key, y, groups in (("q8", 2048, (2, 2, 1)), ("q8_tile", 2112, (1, 1, 1))):
                device.add(key, groups, 128, DenseRef(1, 0), 0, y, width, 8, 8, 4, 1, 0)
            for key, y, groups in (("dense", 2176, (2, 8, 1)), ("dense_tile", 2240, (2, 1, 1))):
                device.add(key, groups, 128, DenseRef(2, 0), 0, y, width, 8, 0)
            results = device.run(upload=data, out=2048, count=4*64)
            assert results[:256] == results[256:512]
            assert results[512:768] == results[768:]
            assert results[:256] != results[512:768]
        finally:
            device.close()
