"""Flash 1214 storage, routing, text, benchmarks and Metal contracts."""

import random
import struct
from types import SimpleNamespace

import pytest

from pcc_llm.byte_bpe import _alphabet
from pcc_llm.flash_layout import EXPERT_BYTES, FlashLayout, SlotCache, route_waves, wide_jobs
from pcc_llm.flash_metal import Arena, FlashEngine, FlashSession, SessionStats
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
        session.stats.misses += 2
        session.stats.expert_bytes += 2*EXPERT_BYTES
        session.stats.overlapped_bytes += EXPERT_BYTES
        return [0., 1., 2.] if len(seen) == 1 else [0., 2., 1.]

    session = SimpleNamespace(append=append, _append=append, context=4, tokens=[],
                              stats=SessionStats(8, 2, 2*EXPERT_BYTES, EXPERT_BYTES))
    stats = measure(session, [1, 2, 3, 4], 2, 2,
                    {"frontier_tokens": 2, "logits": [0., 1., 2.], "argmax_id": 2})
    assert seen == [[1, 2], [3], [4]]
    assert stats["logit_correlation"] == 1 and stats["gen_tokens"] == 2
    assert stats["prefill_loads"] == stats["prefill_misses"] == 2
    assert stats["prefill_overlapped_bytes"] == EXPERT_BYTES
    assert stats["gen_expert_bytes"] == 4*EXPERT_BYTES and stats["gen_misses"] == 4
    seen.clear()
    ids, stats = FlashSession._generate(session, [1, 2], 2, None)
    assert ids == [2] and stats["decode_steps"] == 1
    with pytest.raises(ValueError, match="budget"):
        FlashSession._generate(session, [1, 2], 3, None)


def test_measure_records_the_frontier_and_every_continuation():
    from array import array
    from hashlib import sha256

    outputs = [array("f", values) for values in ([2., 0.], [0., 1.], [0., 3.])]
    session = SimpleNamespace(append=lambda ids: outputs[ids[0]],
                              context=3, stats=SessionStats())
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
    shader = flash_kernels.source(fused_ffn=True)
    names = re.findall(r"kernel void (\w+)\(", shader)
    x = [rng.randrange(-128, 129)/128 for _ in range(5120)]
    value = min(10, math.sumprod(g, x))
    mid = value/(1+math.exp(-value))*max(-10, min(10, math.sumprod(u, x)))
    expected = math.sumprod(d, [mid]*2304)
    with path.open("rb") as source:
        file = SimpleNamespace(stream=source, size=EXPERT_BYTES)
        device = FlashDevice(file, (4096, EXPERT_BYTES, 1 << 20), shader, names)
        try:
            reference = None
            for kernel in ("tile", "routed", "wide"):
                wide = kernel == "wide"
                if wide:
                    high = struct.unpack("<5120I", struct.pack("<5120f", *x))
                    device.run(upload=struct.pack("<5120H", *(u >> 16 for u in high)), at=8192)
                    device.add("wide_up", (576, 1, 1), 128, 4, 8192, 12288, 1)
                    device.add("wide_down", (640, 2, 1), 128, 4, 12288, 16384)
                    data = struct.pack("<4f16I", 0, 1, 0, 0, *wide_jobs([0], [0]+[-1]*15))
                else:
                    device.add(kernel+"_up", (576, 1, 1), 128, 0, 20, 12288, 1, 4)
                    device.add(kernel+"_down", (1280, 1, 1), 128, 0, 12288, 16384, 4)
                    data = struct.pack("<5140f", 0, 1, 0, 0, 0, *([-1]*15), *x)
                out = device.run([(0, 1, 0, EXPERT_BYTES)], data, out=16384, count=5120)
                assert struct.unpack_from("<f", out)[0] == pytest.approx(expected, abs=2e-5, rel=2e-5)
                if reference is None:
                    reference = out
                assert out == reference
            assert device.expert_bytes == 3*EXPERT_BYTES
            assert device.overlapped_bytes == 0
            path.write_bytes(b"short")
            with pytest.raises(RuntimeError, match="status 15"):
                device.run([(0, 1, 0, 512)])
            assert device.expert_bytes == 3*EXPERT_BYTES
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
    cache.restart(4097)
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
    session = SimpleNamespace(tokens=[], context=3, stats=SessionStats(4, 2),
                              _append=lambda ids: next(outputs))
    ids, stats = FlashSession._generate(session, [0], 2, on_token=got.append)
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
    dev.region_count = 2
    with pytest.raises(ValueError, match="unmapped"):
        dev.add("mixes", (1, 1, 1), 32, 0, 0, DenseRef(3, 0))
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
    q8 = b"".join(struct.pack("<e", .03125)+rng.randbytes(32) for _ in range(16*width//32))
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
            for key, y, groups in (("q8", 2048, (4, 1, 1)), ("q8_tile", 2112, (1, 1, 1))):
                device.add(key, groups, 128, DenseRef(1, 0), 0, y, width, 16, 4, 4, 1, 0)
            for key, y, groups in (("dense", 2176, (2, 8, 1)), ("dense_tile", 2240, (2, 1, 1))):
                device.add(key, groups, 128, DenseRef(2, 0), 0, y, width, 8, 0)
            results = device.run(upload=data, out=2048, count=4*64)
            assert results[:256] == results[256:512]
            assert results[512:768] == results[768:]
            assert results[:256] != results[512:768]
        finally:
            device.close()


@pytest.mark.parametrize("batch, fused, hybrid", [
    (2048, False, False), (2049, False, False), (2048, True, False), (2049, True, False),
    (4096, False, True),
])
def test_engram_prefetch_schedule_and_sparse_fallback(batch, fused, hybrid):
    from collections import Counter, defaultdict

    arena = Arena(batch, batch, fused_ffn=fused)
    received = Counter()
    requested = Counter()
    cache = SlotCache(None, 384*EXPERT_BYTES, batch)
    cache.table = SimpleNamespace(spans=lambda layer, i: [
        SimpleNamespace(offset=(layer*384+i)*EXPERT_BYTES, size=EXPERT_BYTES)])

    class Device:
        def __init__(self):
            self.ops = bytearray()
            self.layer = 0
            self.routed = 0
            self.confirmed = set()
            self.kernels = Counter()
            self.cpu = []

        def cpu_down(self, jobs, mid, down):
            assert not self.ops and self.layer != 21
            assert (mid, down) == (arena.mid, arena.down)
            assert len({job >> 16 for job in jobs}) == len(jobs)
            assert all((job & 65535) >= 6*batch-64 for job in jobs)
            self.cpu.append(len(jobs))
            self.ops.extend(bytes(128))

        def set_direct(self, direct):
            self.direct = direct

        def add(self, name, grid, threads, *args):
            self.kernels[name] += 1
            self.ops.extend(bytes(128))

        def run(self, reads=(), upload=b"", at=0, out=0, count=0, early=0, *, prepare=None):
            if prepare is not None:
                assert self.ops
                assert (self.layer == 0 and count == 0) or (1 <= self.layer < 13 and count)
                prepare()
            for offset, buf, dst, length in reads:
                if buf == 1:
                    layer, expert = divmod(offset//EXPERT_BYTES, 384)
                    assert (layer, expert) in self.confirmed and early
                    assert 0 <= dst < 384*EXPERT_BYTES
                    requested[layer, expert] += 1
                    if layer == self.layer:
                        assert self.routed and count and early == len(self.ops)//128
                if buf == 2 and length == 264:
                    received[self.layer] += 1
                    assert early
                    start = 0 if self.layer == 0 else 2*batch*(self.layer-2)
                    assert dst == arena.rows*4+(start+received[self.layer]-1)*264
            self.ops.clear()
            if out == arena.mid:
                assert count == 2 and not reads and not upload and self.cpu
                return struct.pack("<q", len(self.cpu) == 1)
            if count:
                # Limit the first segment to a strict subset. No unseen
                # expert may be fetched before the remaining routes arrive.
                limit = 6 if self.layer == 20 else (384 if self.routed or count == 6*batch else 96)
                ids = [i % limit for i in range(count)]
                if hybrid and limit == 384:
                    # Enough hot work for a single cold wave, with 64
                    # experts used exactly once at the end of that wave.
                    hot = count*2//3
                    ids = ([i % 64 for i in range(hot)] +
                           [96+i%224 for i in range(count-hot-64)] + list(range(320, 384)))
                self.confirmed.update((self.layer, i) for i in ids)
                self.routed += count
                if self.routed == 6*batch:
                    self.layer += 1
                    self.routed = 0
                return struct.pack(f"<{count}f", *ids)

    def rows(layer, history, ids, dst):
        for j in range(24*len(ids)):
            yield (j*264, 2, dst+j*264, 264)

    model = FlashEngine.__new__(FlashEngine)
    model.a, model.cache, model.device = arena, cache, Device()
    model._clock, model.context, model.hybrid = 0, batch, hybrid
    session = SimpleNamespace(tokens=[], _kv=arena.states[0], stats=SessionStats())
    model.layout = SimpleNamespace(embedding=0, dense=defaultdict(int), engram_reads=rows)
    model._tile(session, [0]*batch, False)
    assert model.device.layer == 40 and model.device.direct
    if hybrid:
        counts = model.device.cpu
        assert len(counts) == 39 and counts[0] > 4
        assert counts[1] == counts[0]//2 and counts[2] == counts[1]+1
        assert session.stats.cpu_down == sum(counts) and session.stats.cpu_late == 1
    assert model.device.kernels["q8_swiglu"] == (40 if fused else 0)
    assert model.device.kernels["pack_input"] == (0 if fused else 40)
    assert model.device.kernels["shared_gate"] == (0 if fused else 40)
    assert received == {0: 24*batch, **dict.fromkeys(range(2, 14), 2*batch)}
    assert requested == {(layer, i): 1 for layer in range(40)
                         for i in range(6 if layer == 20 else 384)}
    assert cache.misses == len(requested)
    assert cache.prefetched == cache.useful == (39*80+6 if batch % 8 == 0 else 0)


@pytest.mark.parametrize("missing", [0, 1, 16, 17, 32, 96, 97, 224, 225, 384])
def test_wide_reads_are_disjoint_and_follow_confirmed_routes(missing):
    # Repeat a few experts heavily and interleave resident routes.
    slots = list(range(384))+list(range(8))*53+list(range(128))*3
    rng = random.Random(missing)
    rng.shuffle(slots)
    absent = set(rng.sample(range(384), missing))
    reads = [(j+slot*EXPERT_BYTES, 1, j+slot*EXPERT_BYTES, 16)
             for slot in absent for j in (0, 16, 32)]
    order, waves = route_waves(slots, reads, 16)
    assert sorted(i for i in order if i >= 0) == list(range(len(slots)))
    assert sorted(read for _, _, jobs in waves for read in jobs) == sorted(reads)
    seen = set()
    for index, (first, n, jobs) in enumerate(waves):
        destinations = {j[2]//EXPERT_BYTES for j in jobs}
        used = {slots[i] for i in order[first:first+n] if i >= 0}
        assert used == (destinations if index else set(slots)-absent)
        assert not used.intersection(seen)
        seen.update(used)
        assert n % 16 == 0 and (index == 0 or n > 0)
    assert seen == set(slots)
    if missing == 384:
        assert [len(jobs)//3 for _, _, jobs in waves] == [0, 16, 80, 128, 160]


def test_wide_strips_never_mix_experts_and_fit_in_arena():
    for count in (2048, 4096):
        slots = list(range(383))+[383]*(count*6-383)
        order, waves = route_waves(slots, [], 16)
        assert len(waves) == 1
        assert sorted(i for i in order if i >= 0) == list(range(len(slots)))
        for i in range(0, len(order), 16):
            assert order[i] >= 0
            assert len({slots[t] for t in order[i:i+16] if t >= 0}) == 1
        arena = Arena(count, 4608, fused_ffn=True)
        assert arena.routing+384*count <= arena.packed
        assert arena.packed+count*2560 <= arena.mid
        assert arena.packed+128*2560 <= arena.query+128*32768
        assert arena.chosen+len(order) <= arena.gain
        for i, job in zip(order, wide_jobs(slots, order), strict=True):
            if i == -1:
                assert job == 0xffff0000
            else:
                assert job >> 16 == slots[i] and job & 0xffff == i


@pytest.mark.metal
def test_grouped_attention_reuses_kv_without_changing_the_reduction(tmp_path):
    import re

    from pcc_llm import flash_kernels
    from pcc_llm.flash_stream import FlashDevice

    # The first query sees 512 compressed rows. The second must use the
    # indirect list. Both queries share a ring with wrapped raw positions.
    path = tmp_path/"sinks"
    path.write_bytes(struct.pack("<64f", *(i/100 for i in range(64))))
    names = re.findall(r"kernel void (\w+)\(", flash_kernels.KERNELS)
    rng = random.Random(4096)
    n = 2*64*512
    queries = struct.pack(f"<{n}f", *(rng.uniform(-1., 1.) for _ in range(n)))
    raw, latent = 2*n, 2*n+129*256
    indices = latent+513*256
    with path.open("rb") as stream:
        file = SimpleNamespace(stream=stream, size=path.stat().st_size)
        device = FlashDevice(file, (4096, 4096, 2 << 20), flash_kernels.source(), names)
        try:
            codes = [rng.randrange(0x3d80, 0x3f80) for _ in range((indices-raw)*2)]
            kv = struct.pack(f"<{len(codes)}H", *codes)
            rows = struct.pack("<1024f", *(list(range(512))+list(range(512, 0, -1))))
            device.run([(0, 0, 0, 256)], kv+rows, raw)
            for key, groups, at in (("attention", 64, 0), ("attention_tile", 16, n)):
                device.add(key, (groups, 2, 1), 256, at, raw, latent, at, 0, 511, 1, 129, indices)
            result = device.run(upload=queries*2, count=n*2)
            assert result[:4*n] == result[4*n:]
            assert result[:4*n] != queries
        finally:
            device.close()


@pytest.mark.metal
def test_parallel_index_cutoff_keeps_order_and_ties(tmp_path):
    from pcc_llm import flash_kernels
    from pcc_llm.flash_stream import FlashDevice

    path = tmp_path/"scores"
    path.write_bytes(bytes(4096))
    rng = random.Random(512)
    with path.open("rb") as stream:
        file = SimpleNamespace(stream=stream, size=4096)
        device = FlashDevice(file, (4096, 4096, 32768), flash_kernels.source(), ["index_top"])
        try:
            for n, ratio in ((513, 1), (1025, 2), (2304, 2), (4097, 1), (4608, 1)):
                # Include positive, negative and repeated scores across
                # SIMD group boundaries and in the last partial group.
                values = [rng.randrange(-8, 9) for _ in range(n)]
                if n == 513:
                    values = [-1]*n
                cutoff = sorted(values, reverse=True)[511]
                expected = [i for i, v in enumerate(values) if v > cutoff]
                expected.extend(i for i, v in enumerate(values) if v == cutoff)
                device.add("index_top", (1, 1, 1), 256, 0, 4608, n*ratio-1, ratio, 4608)
                out = device.run(upload=struct.pack(f"<{n}f", *values), out=4608, count=512)
                assert list(struct.unpack("<512f", out)) == expected[:512]
        finally:
            device.close()


def test_session_storage_is_disjoint_and_only_kv_scales():
    one = Arena(4096, 4608)
    two = Arena(4096, 4608, 2)
    first, second = two.states
    stride = second.raw-first.raw
    assert two.size-one.size == stride
    assert first.raw < second.raw < two.logits
    for state, end in ((first, second.raw), (second, two.logits)):
        assert state.raw+two.ring*256*40 <= min(state.latent.values())
        assert max(state.latent.values()) < min(state.index.values())
        assert max(state.index.values()) < min(k for k, _ in state.pairs.values())
        assert max(v for _, v in state.pairs.values())+4608*512 <= end
    with pytest.raises(ValueError, match="offsets"):
        Arena(4096, 4608, 100)


@pytest.fixture
def shared_flash(monkeypatch):
    from pcc_llm import flash_metal

    class Device:
        def __init__(self, *args, **kwargs):
            self.expert_bytes = self.overlapped_bytes = self.closes = 0

        def run(self, *args, **kwargs):
            pass

        def close(self):
            self.closes += 1

    monkeypatch.setattr(flash_metal, "FlashLayout", lambda pack: SimpleNamespace(regions=()))
    monkeypatch.setattr(flash_metal, "FlashDevice", Device)
    pack = SimpleNamespace(sources=[None])
    with FlashEngine(pack, max_sessions=2, context=16, batch=4, cache_gib=1) as engine:
        def tile(session, ids, final):
            engine.cache.misses += len(ids)
            engine.device.expert_bytes += EXPERT_BYTES*len(ids)
            session.tokens.extend(ids)
            return [0., 0., 1.] if final else None

        monkeypatch.setattr(engine, "_tile", tile)
        yield engine
    assert engine.device.closes == 1


def test_shared_session_capacity_counters_and_slot_reuse(shared_flash):
    engine = shared_flash
    with engine.session() as left, engine.session() as right:
        assert left._kv is not right._kv
        with pytest.raises(RuntimeError, match="no free"):
            engine.session()
        left.append([4, 5, 6, 7, 8])
        right.append([9, 10])
        assert engine._clock == 7
        assert left.stats.misses == 5 and right.stats.misses == 2
        assert left.stats.expert_bytes == 5*EXPERT_BYTES
        left.reset()
        assert left.tokens == [] and right.tokens == [9, 10]
        assert engine._clock == 7
        with pytest.raises(ValueError, match="overflow"):
            right.append([2]*15)
        with pytest.raises(ValueError, match="invalid Flash token"):
            left.append([-1])
        assert not engine.closed
        slot = left._kv
        left.close()
        left.close()
        with engine.session() as replacement:
            assert replacement._kv is slot and not replacement.tokens
            assert replacement.stats == SessionStats()
            with pytest.raises(RuntimeError, match="closed"):
                left.append([2])
            with pytest.raises(RuntimeError, match="no free"):
                engine.session()
            right.append([11])
            assert right.tokens == [9, 10, 11]
    assert not engine.closed


def test_generation_releases_engine_but_keeps_session_exclusive(shared_flash):
    from concurrent.futures import ThreadPoolExecutor

    engine = shared_flash
    with engine.session() as left, engine.session() as right, ThreadPoolExecutor(1) as pool:
        def emit(token):
            for action in (left.reset, left.close, lambda: left.append([2])):
                with pytest.raises(RuntimeError, match="already in use"):
                    action()
            pool.submit(right.append, [token+1]).result(timeout=3)

        result, stats = left.generate([5], 3, on_token=emit)
        assert result == [2, 2, 2] and stats["expert_misses"] == 3
        assert left.tokens == [5, 2, 2] and right.tokens == [3, 3, 3]

        def abort(token):
            raise InterruptedError

        with pytest.raises(InterruptedError):
            left.generate([5], 1, on_token=abort)
        left.reset()
        assert not engine.closed and right.tokens == [3, 3, 3]


def test_device_failure_invalidates_every_session(shared_flash, monkeypatch):
    def fail(*args):
        raise OSError("short read")

    engine = shared_flash
    monkeypatch.setattr(engine, "_tile", fail)
    with engine.session() as left, engine.session() as right:
        with pytest.raises(OSError, match="short read"):
            left.append([0])
        assert left.closed and right.closed
        with pytest.raises(RuntimeError, match="closed"):
            right.append([2])
        with pytest.raises(RuntimeError, match="closed"):
            engine.session()


def test_prefix_slot_pins_preserve_heat_and_counters():
    # Occupy every slot, then admit a prefix from the next layer.
    # The confirmed subset must survive eviction of the entire first layer.
    def make():
        cache = SlotCache(None, 384*EXPERT_BYTES, 4096)
        cache.table = SimpleNamespace(spans=lambda layer, i: [
            SimpleNamespace(offset=(layer*384+i)*EXPERT_BYTES, size=EXPERT_BYTES)])
        cache.plan(0, list(range(384)), 0)
        return cache

    ids = list(range(383, -1, -1))*8
    expected = make()
    expected.plan(1, ids, 64)
    cache = make()
    first = cache.stage_prefix(1, ids[:768])
    assert len(first) == 80 and cache.prefetched == 80 and cache.useful == 0
    pins = {key: slot for key, slot in cache.live.items() if key[0] == 1}
    with pytest.raises(RuntimeError, match="unconsumed"):
        cache.stage_prefix(1, ids)
    with pytest.raises(RuntimeError, match="not included"):
        cache.plan(1, [0]*6, 64)
    slots, rest = cache.plan(1, ids, 64)
    assert len(set(slots)) == len(first+rest) == 384
    assert {job[2] for job in first+rest} == {i*EXPERT_BYTES for i in range(384)}
    assert all(cache.live[key] == slot for key, slot in pins.items())
    assert cache.scores == expected.scores
    assert cache.hits == expected.hits and cache.misses == expected.misses
    assert cache.prefetched == cache.useful == 80
    assert cache.stage_prefix(1, ids[:768]) == []
    assert not cache.plan(1, ids, 576)[1]
    with pytest.raises(ValueError, match="invalid routed"):
        cache.stage_prefix(2, [-1])


def test_ready_expert_wave_only_reads_the_missing_tail():
    slots = list(range(80))*160+list(range(80, 384))
    reads = [(i, 1, i*EXPERT_BYTES, 4) for i in range(80, 384)]
    order, waves = route_waves(slots, reads, 16)
    assert len(waves) == 2
    assert waves[0] == (0, 12800, [])
    assert waves[1][2] == reads
    assert all(slots[j] < 80 for j in order[:12800])
    assert {slots[j] for j in order[12800:] if j >= 0} == set(range(80, 384))


def test_session_positions_survive_shared_heat_rebase(shared_flash):
    engine = shared_flash
    with engine.session() as left, engine.session() as right:
        left.append([9, 10])
        engine._clock = 8192
        right.append([11])
        assert engine._clock == 1
        assert left.tokens == [9, 10] and right.tokens == [11]
        assert left.stats.misses == 2 and right.stats.misses == 1


def test_fused_mapping_pair_does_not_change_command_size():
    from pcc_llm.flash_layout import DenseRef
    from pcc_llm.flash_stream import FlashDevice

    dev = object.__new__(FlashDevice)
    dev.keys, dev.ops = {"q8_swiglu": 0}, bytearray()
    dev.region_count = 1024
    for name in dev.keys:
        for other in (7, 1024):
            dev.add(name, (1, 1, 1), 128, DenseRef(7, 23), DenseRef(other, 19), 32, 64, 256)
            assert len(dev.ops) == 128
            assert struct.unpack_from("<5I", dev.ops, 40) == (23, 19, 32, 64, 256)
            assert struct.unpack_from("<q", dev.ops, 120) == (7 | other << 16,)
            dev.ops.clear()
        for invalid in (0, DenseRef(1025, 0), DenseRef(-1, 7)):
            with pytest.raises(ValueError):
                dev.add(name, (1, 1, 1), 128, DenseRef(1, 0), invalid)
        assert not dev.ops


def test_flash_plans_only_while_the_worker_owns_the_command():
    from pcc_llm.flash_stream import FlashDevice

    events = []
    dev = object.__new__(FlashDevice)
    dev.ops = bytearray()
    dev.expert_bytes = dev.overlapped_bytes = 0
    dev._write = lambda data: events.append("sent")
    dev._read = lambda size: events.append(("drain", size))
    dev.run(count=7, prepare=lambda: events.append("next"))
    assert events == ["sent", "next", ("drain", 28)]

    def stop():
        raise InterruptedError

    with pytest.raises(InterruptedError):
        dev.run(prepare=stop)
    assert events[-2:] == ["sent", ("drain", 0)]


@pytest.mark.metal
def test_shared_expert_matches_unfused_q8_and_bf16(tmp_path):
    import mmap
    import re

    from pcc_llm import flash_kernels
    from pcc_llm.flash_layout import DenseRef
    from pcc_llm.flash_stream import FlashDevice

    rng = random.Random(1214)
    widths = (32, 64, 128, 224, 256, 512, 1024, 1280, 2304, 5120)
    counts = (1, 2, 3, 4, 5, 7, 8, 12, 16, 33)
    rows = 16

    def weights():
        return b"".join(struct.pack("<e", rng.uniform(.0001, .002))+rng.randbytes(32)
                        for _ in range(rows*max(widths)//32))

    norm = struct.pack("<5120f", *(rng.uniform(.2, 1.5) for _ in range(5120)))
    gate, up = weights(), weights()
    second = ((len(norm)+len(gate))//mmap.PAGESIZE+2)*mmap.PAGESIZE
    path = tmp_path/"mapped"
    path.write_bytes((norm+gate).ljust(second, b"\0")+up)
    regions = [(0, len(norm)+len(gate)), (second, len(up))]
    shader = flash_kernels.source(fused_ffn=True)+"""
kernel void reference_gate(ARGS) {
    uint i=128*g.x+tid;
    if(i<p[2]) a[p[0]+i]=bf(swiglu(a[p[0]+i],a[p[1]+i]));
}
"""
    names = re.findall(r"kernel void (\w+)\(", shader)
    packed = max(counts)*max(widths)
    reference = packed+packed//2
    actual = reference+rows*max(counts)
    scratch = actual+rows*max(counts)+32
    first, other = DenseRef(1, len(norm)//4), DenseRef(2, 0)
    values = struct.pack(f"<{packed}f", *(rng.uniform(-2., 2.) for _ in range(packed)))
    with path.open("rb") as stream:
        src = SimpleNamespace(stream=stream, size=path.stat().st_size)
        dev = FlashDevice(src, (4096, 4096, 1 << 20), shader, names, regions=regions)
        try:
            for width in widths:
                for n in counts:
                    # Clear both destinations, including guard words. A skipped
                    # dispatch must not inherit an earlier correct result.
                    dev.run(upload=b"\xff"*(4*(scratch+rows*max(counts)-reference)), at=reference)
                    dev.add("norm", (1, n, 1), 256, 0, 0, DenseRef(1, 0), width, packed)
                    if n % 8 == 0:
                        kernel, grid = "q8_tile", (1, n//4, 1)
                    else:
                        kernel, grid = "q8", (4, (n+3)//4, 1)
                    for matrix, dest in ((first, reference), (other, scratch)):
                        dev.add(kernel, grid, 128, matrix, 0, dest, width, rows, n, min(n, 4), 1, 1)
                    dev.add("reference_gate", ((n*rows+127)//128, 1, 1), 128, reference, scratch, n*rows)
                    dev.add("q8_swiglu", (2, (n+3)//4, 1), 128, first, other, packed, actual,
                            width, rows, n)
                    result = dev.run(upload=values[:4*width*n], out=reference, count=scratch-reference)
                    length = n*rows*4
                    start = (actual-reference)*4
                    assert result[:length] != b"\xff"*length
                    assert result[:length] == result[start:start+length], (width, n)
                    assert result[start+length:] == b"\xff"*(len(result)-start-length)
        finally:
            dev.close()


def test_cpu_jobs_share_only_retired_single_use_slots():
    from collections import Counter
    from pcc_llm.flash_layout import expert_waves

    # A 17th route is the tail of a popular expert. It stays on Metal.
    slots = [3]*12288+[0]*512+[1]*17+[2]*3+[4]+[5]
    loads = [(i, 1, i*EXPERT_BYTES, EXPERT_BYTES) for i in [0, 1, 2, 4, 5]]
    order, waves = expert_waves(slots, loads, 16, hybrid=True)
    ready, cold = waves
    assert not ready.incoming and ready.cpu == 0
    assert cold.incoming == loads and cold.cpu == 1
    assert cold.groups == ((16, 528), (8, 0), (4, 4), (1, 2))
    assert slots[order[-1]] in (4, 5)
    assert sorted(i for i in order if i >= 0) == list(range(len(slots)))
    assert expert_waves(slots, loads, 1, hybrid=True) == expert_waves(slots, loads, 1)
    for seed in range(100):
        rng = random.Random(seed)
        slots = [i for i in range(64) for _ in range(rng.choice((1, 1, 2, 4, 5, 15, 16, 17, 128)))]
        rng.shuffle(slots)
        freq = Counter(slots)
        loads = [(i, 1, i*EXPERT_BYTES, EXPERT_BYTES) for i in rng.sample(range(64), seed % 65)]
        order, waves = expert_waves(slots, loads, 16, hybrid=True)
        assert sorted(i for i in order if i >= 0) == list(range(len(slots)))
        assert sorted(r for w in waves for r in w.incoming) == sorted(loads)
        for wave in waves:
            owned = {r[2]//EXPERT_BYTES for r in wave.incoming}
            if not owned:
                owned = set(slots)-{r[2]//EXPERT_BYTES for r in loads}
            at = wave.first
            for width, count in wave.groups:
                assert count % width == 0
                for i in range(at, at+count, width):
                    group = {slots[j] for j in order[i:i+width] if j >= 0}
                    assert len(group) == 1 and group <= owned
                at += count
            if wave.cpu:
                assert wave is waves[-1] and 0 < wave.cpu <= 24
                assert all(freq[slots[i]] == 1 and slots[i] in owned for i in order[at:])
            assert at+wave.cpu == wave.first+wave.length


def test_cpu_command_is_bounded_and_must_start_a_region():
    from pcc_llm.flash_stream import FlashDevice

    dev = FlashDevice.__new__(FlashDevice)
    dev.ops = bytearray()
    for jobs in ([], list(range(25))):
        with pytest.raises(ValueError, match="CPU projection"):
            dev.cpu_down(jobs, 100, 400000)
    dev.cpu_down([123, 456], 100, 400000)
    assert struct.unpack("<4q24I", dev.ops) == (-1, 2, 100, 400000, 123, 456, *([0]*22))
    with pytest.raises(ValueError, match="CPU projection"):
        dev.cpu_down([1], 100, 400000)
    with pytest.raises(ValueError, match="route layouts"):
        FlashEngine(None, hybrid=True, fused_ffn=True)


@pytest.mark.metal
def test_neon_and_metal_write_disjoint_mixed_experts(tmp_path):
    from pcc_llm import flash_kernels
    from pcc_llm.flash_stream import FlashDevice

    rng = random.Random(41214)
    path = tmp_path/"experts"
    with path.open("wb") as file:
        for i in range(2):
            file.seek(i*EXPERT_BYTES+6082560)
            blocks = bytearray(rng.randbytes(5120*756))
            for j in range(0, len(blocks), 84):
                scale = rng.uniform(0.0001, 0.005)*rng.choice((-1, 1))
                struct.pack_into("<ee", blocks, j+80, scale, scale*1.5)
            file.write(blocks)
    mid, down = 64, 64+2*2304
    names = ["routed_down"]
    with path.open("rb") as file:
        source = SimpleNamespace(stream=file, size=2*EXPERT_BYTES)
        dev = FlashDevice(source, (4096, source.size, 4*(down+10240)),
                          flash_kernels.source(), names, hybrid=True)
        try:
            data = struct.pack("<4f", 1, 0, 0, 1)
            dev.run([(0, 1, 0, source.size)], data)
            for i in range(3):
                x = [rng.uniform(-1, 1) for _ in range(4608)]
                dev.add("routed_down", (1280, 2, 1), 128, 0, mid, down, 2)
                expected = dev.run(upload=struct.pack("<4608f", *x), at=mid, out=down, count=10240)
                dev.cpu_down([(1-i%2)<<16 | i%2], mid, down)
                dev.add("routed_down", (1280, 1, 1), 128, 0, mid, down, 3-i%2)
                result = dev.run(upload=bytes(4*10240), at=down, out=down, count=10240)
                assert result == expected
            assert dev.expert_bytes == source.size
            dev.cpu_down([2<<16], mid, down)
            dev.add("routed_down", (1280, 1, 1), 128, 0, mid, down, 3)
            with pytest.raises(RuntimeError, match="status 28"):
                dev.run()
        finally:
            dev.close()


@pytest.mark.parametrize("available, expected", [(36, 20), (39, 24), (43, 28), (47, 32), (75, 32)])
def test_flash_cache_reserves_dense_and_arena(available, expected):
    from pcc_llm.flash_metal import _cache_budget

    gib = 1 << 30
    pages = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
             "Pages free: 32768.\nPages speculative: 32768.\n"
             f"Pages inactive: {(available-1)*65536}.\nPages active: 9999999.\n")
    assert _cache_budget(96*gib, 1, pages, 2*gib) == expected
    assert _cache_budget(64*gib, 1, pages, 2*gib) == 20
    assert _cache_budget(96*gib, 2, pages, 2*gib) == 20
    assert _cache_budget(96*gib, 1, pages.split("inactive")[0], 2*gib) == 20


def test_decode_plan_matches_all_hit_masks():
    from pcc_llm.flash_layout import decode_reads, expert_waves

    slots = [41, 2, 0, 77, 5, 3201]
    for mask in range(64):
        jobs = decode_reads([(i << 30, 1, slot*EXPERT_BYTES, 3041280)
                             for i, slot in reversed(list(enumerate(slots))) if mask & (1 << i)])
        order, waves = expert_waves(slots, jobs, 1)
        expected, original = route_waves(slots, jobs, 1)
        assert order == expected
        assert [wave[:3] for wave in waves] == original
        assert all(not wave.cpu and wave.groups == ((1, wave.length),) for wave in waves)


def test_mixed_strip_plan_uses_eight_routes_without_a_second_down_grid():
    from pcc_llm.flash_layout import expert_waves

    slots = [0]*17+[1]*8+[2]*5+[3]*9+[4]*4
    order, (wave,) = expert_waves(slots, [], 16, hybrid=True)
    assert wave.groups == ((16, 32), (8, 16), (4, 4), (1, 1))
    assert sorted(i for i in order if i >= 0) == list(range(len(slots)))
    for start in range(0, 48, 8):
        assert len({slots[i] for i in order[start:start+8] if i >= 0}) <= 1


@pytest.mark.metal
def test_packed_tail_matches_full_strip(tmp_path):
    from array import array
    from pcc_llm import flash_kernels
    from pcc_llm.flash_stream import FlashDevice

    rng = random.Random(1214)
    path = tmp_path / "strips"
    with path.open("wb") as f:
        block = bytearray(rng.randbytes(1320))
        for i in range(20):
            struct.pack_into("<e", block, i*66, (-1)**i * 0.001)
        f.write(block*4608)
        down = bytearray(rng.randbytes(756))
        for i in range(9):
            struct.pack_into("<ee", down, 84*i+80, -0.005, -0.003)
        f.write(down*5120)
    names = ["wide_up", "half_strip_up", "wide_down"]
    # Two adjacent strips, with the second starting in the next token.
    count = 16
    mid = 64+3*2560
    out = mid+count*2304
    x = array("f", [rng.uniform(-1, 1) for _ in range(3*5120)])
    high = array("H", (w >> 16 for w in memoryview(x).cast("B").cast("I")))
    with path.open("rb") as f:
        src = SimpleNamespace(stream=f, size=EXPERT_BYTES)
        dev = FlashDevice(src, (4096, EXPERT_BYTES, (out+count*5120)*4),
                          flash_kernels.source(), names)
        try:
            dev.run([(0, 1, 0, EXPERT_BYTES)], high.tobytes(), at=64)
            for n in range(5, 9):
                data = struct.pack("<48f", *([0]*16), *([0.1]*16),
                                   *range(8+n), *([-1]*(8-n)))
                outputs = []
                for kernel, strips in (("wide_up", 1), ("half_strip_up", 2)):
                    dev.run(upload=bytes(count*(2304+5120)*4), at=mid)
                    dev.add(kernel, (576, strips, 1), 128, 0, 64, mid, 16, 32)
                    dev.add("wide_down", (640, 2, 1), 128, 0, mid, out, 32)
                    outputs.append(dev.run(upload=data, out=mid, count=count*(2304+5120)))
                assert outputs[0] == outputs[1]
                assert any(outputs[0][4*(count*2304+8*5120):])
        finally:
            dev.close()


def test_decode_prepares_only_shared_weights_while_routing():
    import re
    from collections import defaultdict

    from pcc_llm import flash_kernels
    from pcc_llm.flash_stream import FlashDevice

    engine = FlashEngine.__new__(FlashEngine)
    engine.context, engine.hybrid, engine._clock = 32, True, 0
    engine.a = Arena(1, 32, 2)
    engine._decode_shared = [None]*40
    engine.layout = SimpleNamespace(embedding=0, dense=defaultdict(int), engram_reads=lambda *args: [])
    engine.cache = SlotCache(None, 384*EXPERT_BYTES, 1)
    engine.cache.table = SimpleNamespace(spans=lambda l, i: [
        SimpleNamespace(offset=(l*384+i)*EXPERT_BYTES, size=EXPERT_BYTES)])
    dev = engine.device = FlashDevice.__new__(FlashDevice)
    dev.ops = bytearray()
    dev.expert_bytes = dev.overlapped_bytes = 0
    names = re.findall(r"kernel void (\w+)\(", flash_kernels.KERNELS)
    dev.keys = {name: i for i, name in enumerate(names)}
    dev.set_direct = lambda direct: None
    dev._write = lambda data: None
    prepared = []

    def read(size):
        if not size:
            return b""
        # This is before the router response reaches the caller. No slot
        # or session-specific dispatch should have been scheduled yet.
        assert size == 24 and len(dev.ops) == 4*128
        assert [names[struct.unpack_from("<q", dev.ops, offset)[0]] for offset in range(0, 512, 128)] == [
            "q8_mv", "q8_mv", "shared_gate", "q8_mv"]
        prepared.append(bytes(dev.ops))
        base = 6 if len(prepared) > 40 else 0
        return struct.pack("<6f", *range(base, base+6))

    dev._read = read
    for i, state in enumerate(engine.a.states):
        session = SimpleNamespace(tokens=[], _kv=state, stats=SessionStats())
        engine._tile(session, [10+i], False)
        assert not dev.ops
        if i == 0:
            assert engine._decode_shared == prepared
            initial = tuple(engine._decode_shared)
    assert prepared[:40] == prepared[40:] and len(prepared) == 80
    assert all(a is b for a, b in zip(initial, engine._decode_shared))
    assert engine.cache.misses == 40*12 and engine.cache.prefetched == 0
