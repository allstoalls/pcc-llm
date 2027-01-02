"""Shared PCC Metal operations over checked, local media checkpoints."""

import mmap
import re
import struct
from array import array
from contextlib import contextmanager
from pathlib import Path

from .flash_layout import DenseRef
from .flash_stream import FlashDevice
from .media_kernels import BASE
from .packs import Pack, Span, Weight, _File
from .safetensors import read_index

TYPES = ("F32", "BF16", "F16", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS")


@contextmanager
def bf16_pack(path):
    with Path(path).open("rb") as f:
        source = _File(f)
        index = read_index(f, source.size)
        weights = {k: Weight(tuple(v.shape), "BF16", Span(0, v.offset, v.count*2))
                   for k, v in index.items()}
        yield Pack("safetensors", "bf16", {}, weights, (source,))


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


class Scratch:
    def __init__(self):
        self.words = 0

    def alloc(self, n):
        if not 0 < n < 2**31-self.words:
            raise ValueError("invalid media buffer size")
        start = self.words
        self.words += (n+31)//32*32
        return start


def mappings(weights):
    regions, refs = [], {}
    for key, w in sorted(weights.items(), key=lambda item: item[1].span.offset):
        src, size = w.span.offset, w.span.size
        if w.span.source or src%2 or size > (2 << 30):
            raise ValueError(f"unsupported media tensor mapping {key}")
        if not regions or src+size-regions[-1][0] > (2 << 30):
            regions.append((src-src%mmap.PAGESIZE, 0))
        start = regions[-1][0]
        regions[-1] = start, src+size-start
        refs[key] = DenseRef(len(regions), src-start)
    return regions, refs


class Model:
    """One private command queue per model instance. Offsets count float words."""

    def __init__(self, pack, runner, scratch, extra=""):
        self.weights = pack.weights
        regions, self.refs = mappings(self.weights)
        shader = BASE+extra
        names = re.findall(r"kernel void (\w+)\(", shader)
        self.words = scratch.words
        self.dev = FlashDevice(pack.sources[0], (4096, 4096, self.words*4), shader,
                               names, regions=regions, runner=runner, prefault=False)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.dev.close()

    def tensor(self, name, shape, allowed=TYPES):
        w = self.weights.get(name)
        if not w or w.shape != tuple(shape) or w.encoding not in allowed:
            raise ValueError(f"expected {name} {shape}, got {w and (w.shape, w.encoding)}")
        return self.refs[name], TYPES.index(w.encoding)

    def put(self, dst, data):
        self.dev.run(upload=array("f", data).tobytes(), at=dst)

    def get(self, src, n):
        return array("f", self.dev.run(out=src, count=n))

    def add(self, name, grid, threads, *args):
        if len(self.dev.ops) >= 400*128:
            self.dev.run()
        self.dev.add(name, grid, threads, *args)

    def op(self, n, mode, x, y, *args):
        self.add("op", ((n+127)//128, 1, 1), 128, n, mode, x, y, *args)

    def bias(self, name, rows, width, x):
        ref, fmt = self.tensor(name, (width,))
        self.op(rows*width, 1, x, x, ref, fmt, width)

    def linear(self, key, rows, n, m, x, y, *, bias=True):
        ref, fmt = self.tensor(key+".weight", (m, n))
        self.matrix(ref, x, y, n, m, fmt, rows)
        if bias:
            self.bias(key+".bias", rows, m, y)

    def matrix(self, ref, x, y, n, m, fmt, rows):
        args = ref, x, y, n, m, fmt, rows
        if rows >= 8 and n%32 == m%32 == 0 and fmt in (1, 4, 5, 6) and x%4 == 0:
            tile = 64 if rows >= 192 else 32
            self.add(f"mm_panel{tile}", (m//32, (rows+tile-1)//tile, 1), 128, *args)
        elif rows >= 8 and n%32 == m%32 == 0:
            self.add("mm", (m//32, (rows+31)//32, 1), 128, *args)
        else:
            self.add("mv", ((m+3)//4, rows, 1), 128, *args)

    def dense_attention(self, q, k, v, out, rows, keys, heads, width):
        if width not in (64, 128):
            raise ValueError("unsupported diffusion attention head size")
        self.add("dense_attention", (heads, (rows+3)//4, 1), 32,
                 q, k, v, out, width, heads, heads, keys, rows)

    def norm(self, x, y, rows, width, name=None, *, center=False, eps=1e-6, mod=None, silu=False):
        ref, fmt = self.tensor(name, (width,)) if name else (0, 0)
        self.add("normalize", (rows, 1, 1), 32, x, y, width, int(center), bits(eps),
                 int(bool(name)), ref, fmt, int(mod is not None), *(mod or (0, 0)), int(silu))

    def rotate(self, x, rows, heads, width, table, *, split=False, rot=None):
        self.add("rotate", (heads, rows, 1), 32, x, heads, width, rot or width, table, int(split))

    def attention(self, q, k, v, out, rows, heads, kv_heads, width, *, causal=False, past=0):
        if width > 512 or heads%kv_heads:
            raise ValueError("unsupported attention shape")
        self.add("attention", (heads, rows, 1), 32, q, k, v, out, width, heads, kv_heads, rows,
                 int(causal), past)
