"""Qwen4 packed projections compared with independent scalar decoders."""

import math
import random
import struct
from contextlib import closing
from types import SimpleNamespace

import pytest

from pcc_llm.flash_layout import DenseRef
from pcc_llm.flash_stream import FlashDevice
from pcc_llm.quant import reference_matvec
from pcc_llm.qwen4_kernels import NAMES, SOURCE


@pytest.mark.metal
def test_qwen4_routed_matvec(tmp_path):
    rng = random.Random(1214)
    x = [rng.uniform(-1, 1) for _ in range(512)]
    q6 = b"".join(rng.randbytes(208)+struct.pack("<e", 0.0001) for _ in range(16))
    q8 = b"".join(struct.pack("<e", 0.01)+rng.randbytes(32) for _ in range(512))
    path = tmp_path/"matrices"
    path.write_bytes(q6+q8)
    with path.open("rb") as stream:
        source = SimpleNamespace(stream=stream, size=path.stat().st_size)
        with closing(FlashDevice(source, (4096, 4096, 4 << 20), SOURCE, NAMES, regions=[(0, source.size)])) as dev:
            dev.add("project", (1, 2, 1), 128, DenseRef(1, 0), 0, 600, 512, 4, 512, 0, 1)
            dev.add("project", (1, 1, 1), 128, DenseRef(1, len(q6)//4), 0, 608, 512, 4, 0, 0, 0)
            data = dev.run(upload=struct.pack("<514f", *x, 1, 0), out=600, count=12)
            _check_matrix(dev, len(q6)//4, rng)
            _check_delta_state(dev, rng)
            _check_tiles(dev, len(q6)//4, rng)
            _check_greedy(dev)
    result = struct.unpack("<12f", data)
    routed = list(reference_matvec("Q6_K", q6, x, 8))
    shared = list(reference_matvec("Q8_0", q8[:2176], x, 4))
    assert result == pytest.approx(routed[4:]+routed[:4]+shared, rel=2e-5, abs=2e-5)


def _check_matrix(dev, weight, rng):
    # Compare a partial second 32-position block with scalar projections.
    n, pitch = 39, 544
    data = struct.pack(f"<{n*pitch}f", *(rng.uniform(-1, 1) for _ in range(n*pitch)))
    values = []
    for name, grid, args in (("project", (8, 1, n), (32,)), ("project_matrix", (1, 1, 2), (n,))):
        params = [DenseRef(1, weight), 0, 512, 512, *args]
        dev.add(name, grid, 128, *params, *([0]*(19-len(params))), pitch)
        raw = dev.run(upload=data, count=n*pitch)
        values.append([x for i in range(n) for x in struct.unpack_from("<32f", raw, (pitch*i+512)*4)])
    assert values[1] == pytest.approx(values[0], abs=3e-5, rel=2e-5)


def _check_tiles(dev, weight, rng):
    # Odd number of positions, plus a partial threadgroup of output rows.
    n, pitch, width, rows = 7, 544, 512, 4
    values = [rng.uniform(-1, 1) for _ in range(pitch*n)]
    data = struct.pack(f"<{n*pitch}f", *values)
    for name, grid, args in (("project", (1, 1, n), (rows,)),
                             ("project_pair", (1, 1, n), (rows,)),
                             ("project_tile", (1, 1, 2), (n, rows))):
        params = [DenseRef(1, weight), 0, width, width, *args]
        dev.add(name, grid, 128, *params, *([0]*(19-len(params))), pitch)
        actual = dev.run(upload=data, count=n*pitch)
        if name == "project":
            gold = actual
        else:
            assert actual == gold


def _check_greedy(dev):
    scores = [-1.]*777
    scores[257] = scores[776] = 7.
    for expected in (257, -1):
        dev.add("greedy", (4, 1, 1), 32, 0, len(scores), 800)
        dev.add("greedy_final", (1, 1, 1), 32, 0, 4, 800, 900)
        raw = dev.run(upload=struct.pack("<777f", *scores), out=900, count=1)
        assert struct.unpack("<f", raw)[0] == expected
        scores[100] = math.nan


def _check_delta_state(dev, rng):
    # Compare one late value head with a scalar recurrence across two steps.
    # Head 17 shares its Q and K projections with head 1.
    row = 17*128+53
    state = [0.]*128
    previous = 0
    for position in (0, 1):
        x = [rng.uniform(-.1, .1) for _ in range(8192)]
        ba = [rng.uniform(.1, .9) for _ in range(64)]
        q, k = x[128:256], x[2176:2304]
        state = [s*ba[49] for s in state]
        delta = ba[17]*(x[4096+row]-sum(s*t for s, t in zip(state, k)))
        state = [s+delta*t for s, t in zip(state, k)]
        expected = sum(s*t for s, t in zip(state, q))/math.sqrt(128)
        dev.add("delta_step", (1024, 1, 1), 128, 0, 16384, 8192, 9216, 8256, 1)
        data = dev.run(upload=struct.pack("<8257f", *x, *ba, position), out=9216+row, count=1)
        assert struct.unpack("<f", data)[0] == pytest.approx(expected, abs=1.e-8)
        assert expected != previous
        previous = expected


@pytest.mark.metal
@pytest.mark.models
def test_qwen4_chat_with_both_memory_plans():
    import os

    from pcc_llm.packs import open_pack
    from pcc_llm.qwen4 import Qwen4Tokenizer, model_parts
    from pcc_llm.qwen4_metal import generate

    path = os.getenv("PCC_QWEN4_GGUF")
    if not path:
        pytest.skip("set PCC_QWEN4_GGUF to the AD-Q6_K folder or first shard")
    with open_pack(*model_parts([path])) as pack:
        tok = Qwen4Tokenizer(pack.metadata)
        ids = tok.chat([{"role": "user", "content": "17乘以23等于多少？只输出数字。"},
                        {"role": "assistant", "content": "391"},
                        {"role": "user", "content": "从刚才的答案减去91，结果是多少？只输出数字。"}])
        expected = tok.encode("300")
        capital = tok.chat([{"role": "user", "content": "日本的首都是哪里？请只回答城市名。"}])
        for limit, batch in ((None, None), (4096, 17)):
            streamed = []
            result, stats = generate(pack, ids, 16, buffer_mib=limit, batch_size=batch,
                                     on_token=streamed.append)
            print(stats, result, tok.decode(result))
            assert stats["streamed_experts"] == (limit is not None)
            assert stats["driver"]["compiler"] == "pcc1"
            assert result == streamed == expected
            if limit:
                # Cold reads are fewer than the uncached total. Hits retain
                # the same projections throughout the tile and across tiles.
                per_token = 3*8*(10*512*2048//32*34+30*512*2048//256*210)
                assert 0 < stats["expert_bytes"] < (len(ids)+stats["decode_steps"])*per_token
                assert stats["prefill_hits"] + stats["prefill_misses"] == 40*8*len(ids)
                assert stats["decode_hits"] + stats["decode_misses"] == 40*8*stats["decode_steps"]
                assert stats["decode_hits"] > 0
                assert stats["planned_bytes"] <= limit << 20
            else:
                assert stats["expert_bytes"] == 0
                tokens, _ = generate(pack, capital, 16)
                answer = tok.decode(tokens)
                print(answer)
                assert "东京" in answer
