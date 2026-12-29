"""Local images only. No hub client, network, model checkout or GPU required."""

import hashlib
import json
import math
import os
import struct

import pytest

from examples.packed_model import describe
from pcc_llm.experts import (
    ExpertCache,
    inkling_expert,
    project,
    qwen_moe,
    routed_ffn,
    topk_softmax,
)
from pcc_llm.muse import Muse, MuseLayout
from pcc_llm.packs import Expert, Pack, Span, open_pack
from pcc_llm.quant import reference_matvec
from scripts.pack_fixture import gguf, moe_image, muse_image


def _strata(page=4096, *, duplicate=False, bad_order=False, overlap=False, bad_hash=False):
    try:
        from compression import zstd
    except ImportError:
        from backports import zstd
    trunk = struct.pack("<2f4b", 0.5, 1, -4, 3, 2, 4)
    manifest = {
        "arch": "inkling2_loop", "num_physical_layers": 1, "num_experts_per_layer": 2,
        "trunk_tensors": [{"name": "embed", "format": "Q8_ROW", "shape": [2, 2],
                           "offset": 0, "bytes": 12}],
    }
    blob = zstd.compress(json.dumps(manifest).encode())
    if page == 16384:
        blob += struct.pack("<II", 0x184D2A50, 2) + b"\0\0"
    directory = b""
    for i in range(2):
        directory += struct.pack("<HBBHHQIIII", 1 if duplicate else 1-i, 3, 2, 1, 0,
                                 0 if overlap else i * 8, 8, 4, 0, 0)
    if page == 4096:
        directory += struct.pack("<2H", 1, 1 if bad_order else 0)
    image = bytearray(5 * page)
    struct.pack_into("<8sIHH", image, 0, b"STRATA\0\1", 1, 0, 6)
    for i, (index, data) in enumerate([(4, blob), (1, trunk), (0, b""), (2, directory),
                                       (3, b"abcdefghijklmnop"), (0, b"")]):
        start = index * page
        image[start:start + len(data)] = data
        base = 16 if page == 4096 else 32
        digest = hashlib.sha256(data).digest()
        if bad_hash and i == 3:
            digest = bytes(32)
        struct.pack_into("<QQ32sIIQ", image, base + 64*i, start, len(data), digest, i, i == 3, 0)
    return image


@pytest.mark.parametrize("page", [4096, 16384])
def test_raw_split_permutation_and_scale_plane(tmp_path, page):
    data = _strata(page)
    a, b = tmp_path / "part-aa", tmp_path / "part-ab"
    cut = 3 * page + 5
    a.write_bytes(data[:cut])
    b.write_bytes(data[cut:])
    with open_pack(a, b) as pack:
        assert pack.architecture == "inkling2_loop"
        assert describe(pack)["largest_expert_bytes"] == 8
        assert pack.priority == ((1, 0) if page == 4096 else ())
        assert pack.read_row("embed", 1) == struct.pack("<f2b", 1, 2, 4)
        assert project(pack, "embed", [2, 1], reference_matvec) == [-2.5, 8]
        cache = ExpertCache(pack, 8)
        with cache.acquire(0, 1) as blocks:
            assert blocks == (b"abcdefgh",)
            with cache.acquire(0, 1) as second:
                assert second is blocks
            with pytest.raises(MemoryError), cache.acquire(0, 0):
                pytest.fail("pinned expert was evicted")
            with pytest.raises(RuntimeError):
                cache.clear()
        with cache.acquire(0, 0) as blocks:
            assert blocks == (b"ijklmnop",)
        assert (cache.hits, cache.misses, cache.evictions, cache.used) == (1, 2, 1, 8)
        cache.clear()
        assert cache.used == 0
    with pytest.raises(ValueError):
        pack.read_row("embed", 0)


@pytest.mark.parametrize("field", ["duplicate", "overlap", "bad_order", "bad_hash"])
def test_strata_directory_rejects_corruption(tmp_path, field):
    file = tmp_path / "bad.strata"
    file.write_bytes(_strata(**{field: True}))
    with pytest.raises(ValueError), open_pack(file):
        pytest.fail("corrupt directory accepted")


def test_metadata_only_shard_and_order(tmp_path):
    files = [tmp_path / str(i) for i in range(3)]
    for i, path in enumerate(files):
        meta = {"split.no": i, "split.count": 3, "split.tensors.count": 2}
        if not i:
            meta["general.architecture"] = "deepseek41"
        path.write_bytes(gguf(meta, [(f"w{i}", (2, 2), 0, bytes([i])*16)] if i else []))
    with open_pack(*files) as pack:
        assert pack.architecture == "deepseek41"
        assert pack.weights["w2"].span.source == 2
        assert pack.read_row("w1", 1) == bytes([1])*8
        with pytest.raises(ValueError):
            pack.read_row("w1", 2)
    for order in (files[:2], files[::-1], [files[0], files[1], files[1]]):
        with pytest.raises(ValueError), open_pack(*order):
            pytest.fail("accepted missing or unordered shard")


@pytest.mark.parametrize("shape, code, payload", [
    ((2, 2), 0, 15), ((2, 0), 0, 16), ((1, 128), 12, 144), ((32,), 9999, 512),
])
def test_bad_gguf_tensor(tmp_path, shape, code, payload):
    file = tmp_path / "tensor"
    file.write_bytes(gguf({"general.architecture": "test"}, [("x", shape, code, bytes(payload))]))
    with pytest.raises(ValueError), open_pack(file):
        pytest.fail("malformed tensor accepted")


def test_ds41_tq_storage_and_expert_slices(tmp_path):
    path = tmp_path/"mix.gguf"
    tensors = [
        ("blk.0.engram_embd.weight", (2, 264), 24, bytes(528)),
        ("blk.0.engram_kv.weight", (1, 8), 1, bytes(16)),
    ]
    blocks = []
    for i, (name, code, size) in enumerate([("gate", 128, 66), ("up", 128, 66), ("down", 129, 84)]):
        block = bytes([i+1]) * (256 * size)
        blocks.append(block)
        tensors.append((f"blk.0.ffn_{name}_exps.weight", (2, 256, 256), code, bytes(len(block))+block))
    path.write_bytes(gguf({"general.architecture": "deepseek41"}, tensors))
    with open_pack(path) as pack:
        info = describe(pack)
        assert info["engram_table_bytes"] == 528
        assert info["routed_expert_bytes"] == 2 * 256 * (66 + 66 + 84)
        assert info["other_tensor_bytes"] == 16
        size = info["layer_zero_expert_bytes"]
        cache = ExpertCache(pack, size)
        assert [w.encoding for w in cache.matrices(0, 1)] == ["TQ2", "TQ2", "TQ2_5"]
        with cache.acquire(0, 1) as raw:
            assert list(raw) == blocks
    path.write_bytes(gguf({"general.architecture": "other"}, tensors))
    with pytest.raises(ValueError, match="storage 128"), open_pack(path):
        pytest.fail("private ds4 encoding accepted for unrelated architecture")


def test_cache_failed_load_and_lru(tmp_path, monkeypatch):
    file = tmp_path / "moe"
    file.write_bytes(moe_image())
    with open_pack(file) as pack:
        size = (144 * 2 + 210) * 256
        cache = ExpertCache(pack, size * 2)
        for e in [0, 1, 0, 2]:
            with cache.acquire(0, e):
                pass
        assert cache.evictions == 1 and cache.hits == 1
        with monkeypatch.context() as patch:
            patch.setattr(pack, "read", lambda span: b"")
            with pytest.raises(ValueError, match="short expert"), cache.acquire(0, 1):
                pytest.fail("short expert published")
            with cache.acquire(0, 0), cache.acquire(0, 2):
                assert cache.used == size * 2
        with pytest.raises(MemoryError), ExpertCache(pack, size - 1).acquire(0, 0):
            pytest.fail("oversized slot")
        with pytest.raises(ValueError), cache.acquire(0, 3):
            pytest.fail("invalid expert")


def test_routed_projection_and_exception_release(tmp_path):
    file = tmp_path / "moe"
    file.write_bytes(moe_image())
    with open_pack(file) as pack:
        cache = ExpertCache(pack, 130000)
        x = [1 - i/128 for i in range(256)]
        routes = topk_softmax([1000, 998, 1000], 2)
        assert routes == [(0, 0.5), (2, 0.5)]
        a, b = [routed_ffn(cache, 0, x, [(e, 1)], reference_matvec) for e in (0, 2)]
        assert a != b
        assert routed_ffn(cache, 0, x, routes[::-1], reference_matvec) == [
            (u + v)/2 for u, v in zip(a, b)]

        def fail(*args):
            raise RuntimeError("projection failed")

        with pytest.raises(RuntimeError, match="projection failed"):
            routed_ffn(cache, 0, x, routes, fail)
        cache.clear()
        with pytest.raises(ValueError):
            topk_softmax([float("nan")], 1)


@pytest.mark.skipif(not hasattr(os, "pread"), reason="requires positional file reads")
def test_muse_reference_after_mapping_seek(tmp_path):
    image = muse_image(layers=1, paired_kv=True)
    path = tmp_path / "mapped.gguf"
    path.write_bytes(image)
    with open_pack(path) as pack:
        span = pack.weights["blk.0.attn_q.weight"].span
        fd = pack.sources[0].stream.fileno()
        os.lseek(fd, 0, os.SEEK_END)
        assert pack.read(span) == image[span.offset:span.offset+span.size]
        assert os.lseek(fd, 0, os.SEEK_CUR) == len(image)


def test_muse_mixed_windows_retry_and_reset(tmp_path):
    file = tmp_path / "muse"
    file.write_bytes(muse_image())
    with open_pack(file) as pack:
        assert describe(pack)["local_layers"] == 1
        layout = MuseLayout(pack)
        assert (layout.layers, layout.vocab, layout.kv) == (2, 11, 2)
        engine = Muse(pack, reference_matvec, 3)
        first = engine.step(2)
        assert len(first) == 11 and all(-20 < value < 20 for value in first)
        callbacks = iter([False] * 9 + [True])
        with pytest.raises(InterruptedError):
            engine.step(3, lambda: next(callbacks))
        assert engine.position == 1 and list(map(len, engine.cache)) == [1, 1]
        retry = engine.step(3)
        assert first != retry
        engine.step(4)
        assert list(map(len, engine.cache)) == [2, 3]
        with pytest.raises(ValueError, match="context"):
            engine.step(5)
        engine.reset()
        assert engine.step(2) == first and engine.step(3) == retry
        with pytest.raises(ValueError):
            engine.generate([2, 3], 2)
        assert engine.position == 2
        assert engine.generate([2], 1) == [first.index(max(first))]
        del pack.weights["blk.0.attn_gate.weight"]
        with pytest.raises(ValueError):
            MuseLayout(pack)


def test_qwen_shared_gate(tmp_path):
    file = tmp_path / "qwen"
    file.write_bytes(moe_image())
    with open_pack(file) as pack:
        cache = ExpertCache(pack, 300000)
        projected = iter(([0, -100, 0], [1]*256, [1]*256, [2]*256, [1]*256,
                          [1]*256, [4]*256, [0], [1]*256, [1]*256, [10]*256))

        def known_projection(fmt, data, x, rows):
            result = next(projected)
            assert len(result) == rows
            return result

        assert qwen_moe(cache, 0, [1]*256, known_projection) == [8]*256
        assert describe(pack)["layer_zero_expert_bytes"] == 127488
        assert cache.misses == 2


@pytest.mark.parametrize("sf4", [True, False])
def test_inkling_physical_expert(sf4):
    # The two halves of every down block have opposite signs. A row-by-row
    # decoder that rounds width 128 up or down loses one or both outputs.
    width, inter = 256, 128
    if sf4:
        code = 15
        header = struct.pack("<4f", 1, 2, 2, 1)
        gate = bytes([0x22] * 128 + [0x44] * 128) * inter + bytes([56]) * (width*inter//8)
        down = bytes([0x22] * 64 + [0xaa] * 64) * 128 + bytes([56]) * (width*inter//16)
        g, u, down_scale = 0.5, 1.0, 2.0
    else:
        code = 2
        header = struct.pack("<e", 2) * inter
        scale = struct.pack("<e", 1) + bytes([255]*4)
        gate = (scale + bytes([0xaa]*64) + scale + bytes([0xff]*64)) * inter
        down = (scale + bytes([0xaa]*32 + [0x55]*32)) * 128
        g, u, down_scale = 0.5, 1.5, 0.25
    raw = header + gate + down + bytes(32)

    class Source:
        size = len(raw)

        def read_at(self, pos, n):
            return raw[pos:pos+n]

    meta = {"config": {"text_config": {"hidden_size": width, "intermediate_size": inter}}}
    entry = Expert(Span(0, 0, len(raw)), len(header + gate), code, code, 0, 0, (0, 0))
    pack = Pack("Strata", "inkling2_loop", meta, {}, (Source(),), {(0, 3): entry})
    cache = ExpertCache(pack, len(raw))
    result = inkling_expert(cache, 0, 3, [1.0] + [0.0]*255, reference_matvec)
    expected = 4 * math.tanh(g/4) / (1 + math.exp(-g)) * 25 * math.tanh(u/25) * inter * down_scale
    assert result == pytest.approx([expected, -expected] * 128)
