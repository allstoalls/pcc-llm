"""Numeric checks for wide diffusion projections, attention and profiling."""

import random
import struct
from array import array
from types import SimpleNamespace

import pytest

from pcc_llm import ltx
from pcc_llm.ltx_audio import AudioDecoder
from pcc_llm.ltx_vae import Decoder
from pcc_llm.media_metal import Model, Scratch
from pcc_llm.muse_driver import flash_runner
from pcc_llm.packs import Span, Weight
from scripts.measure_media import Recorder


def test_long_clip_allocations():
    net = ltx.Denoiser(512, 512, 57)
    assert net.streams[0].n == 2048
    assert net.attn.k-net.attn.q >= 2048*4096
    assert net.words-net.attn.up >= 2048*16384
    net = ltx.Denoiser(384, 224, 121)
    assert net.streams[0].n == 1344
    sound = AudioDecoder(net.streams[1].n)
    assert 0 <= 121*2000-sound.samples*3 < 2400
    assert Decoder(384, 224, 121).words < 2**29
    for width, height, frames in [(128, 128, 129), (512, 512, 65), (256, 160, 122)]:
        with pytest.raises(ValueError):
            ltx.dimensions(width, height, frames)


def test_exclusive_stage_timing(monkeypatch):
    from scripts import measure_media

    clock = iter([2., 4., 9., 14.])
    recorder = Recorder(lambda pid: 1234)
    monkeypatch.setattr(measure_media, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    recorder.last = 0.
    inner = recorder.timed(recorder.sample, "denoise")
    recorder.timed(inner, "image")()
    assert recorder.times == {"other": 2., "image": 7., "denoise": 5.}
    assert recorder.peaks == {"denoise": 1234}
    assert recorder.current == "other"


def _matrix(rng, fmt, n, out):
    if fmt == "BF16":
        return b"".join(struct.pack("<f", rng.uniform(-1., 1.))[2:] for _ in range(n*out))
    def block():
        if fmt == "Q6_K":
            return rng.randbytes(208)+struct.pack("<e", .000013)
        size = 140 if fmt == "Q4_K" else 172
        return struct.pack("<ee", .000031, .000027)+rng.randbytes(size)
    return b"".join(block() for _ in range(n*out//256))


@pytest.mark.metal
def test_diffusion_matrices_and_attention(tmp_path):
    """Compare every output word, including incomplete matrix and query tiles."""
    rng = random.Random(1214)
    path = tmp_path/"matrix"
    n, out = 512, 128
    weights = {}
    with path.open("wb") as f:
        for fmt in ("Q4_K", "Q5_K", "Q6_K", "BF16"):
            raw = _matrix(rng, fmt, n, out)
            weights[fmt] = Weight((out, n), fmt, Span(0, f.tell(), len(raw)))
            f.write(raw)
    net = Scratch()
    x, k, v, y = (net.alloc(1024*512) for _ in range(4))
    with path.open("rb") as f, flash_runner() as (runner, _):
        pack = SimpleNamespace(weights=weights, sources=[SimpleNamespace(stream=f, size=path.stat().st_size)])
        with Model(pack, runner, net) as m:
            m.put(x, array("f", (rng.uniform(-.25, .25) for _ in range(512*257))))
            for name in weights:
                ref, fmt = m.tensor(name, (out, n))
                for rows in (8, 48, 64, 69, 127, 129, 192, 253, 257):
                    args = ref, x, y, n, out, fmt, rows
                    m.add("mm", (out//32, (rows+31)//32, 1), 128, *args)
                    expected = m.get(y, rows*out)
                    m.put(y, [0.]*(rows*out))
                    m.matrix(*args)
                    actual = m.get(y, rows*out)
                    assert expected.tobytes() == actual.tobytes(), (name, rows)
            for width, queries, keys in ((64, 53, 129), (128, 69, 257), (128, 128, 128)):
                size = width*4
                for ptr in (k, v):
                    m.put(ptr, (rng.uniform(-.25, .25) for _ in range(size*keys)))
                m.add("attention", (4, queries, 1), 32, x, k, v, y, width, 4, 4, keys, 0, 0)
                gold = m.get(y, size*queries)
                m.put(y, [0.]*(size*queries))
                m.dense_attention(x, k, v, y, queries, keys, 4, width)
                assert m.get(y, size*queries).tobytes() == gold.tobytes()
