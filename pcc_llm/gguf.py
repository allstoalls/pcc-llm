"""GGUF v3 little-endian directory reader. No model runtime dependency."""

import math
import struct

from .packs import Pack, Span, Weight, disjoint

# GGML type number -> (storage name, values per block, bytes per block).
# Knowing a storage stride does not imply that a decoder is available.
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4),
    27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36), 41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
}
# DwarfStar uses private IDs in its DeepSeek V4.1 GGUF. Keep them out of
# generic GGML and Metal maps. Flash has dedicated mixed-block kernels.
_DS41_TYPES = {**TYPES, 128: ("TQ2", 256, 66), 129: ("TQ2_5", 256, 84)}
_SCALARS = ("B", "b", "H", "h", "I", "i", "f", "B", None, None, "Q", "q", "d")
_LIMIT = 128 << 20


class _Reader:
    def __init__(self, source):
        self.source = source
        self.pos = self.start = 0
        self.page = b""
        self.items = 2_000_000

    def take(self, size):
        end = self.pos + size
        if end > min(_LIMIT, self.source.size):
            raise ValueError("truncated or oversized GGUF directory")
        if end > self.start + len(self.page):
            self.start = self.pos
            count = min(max(65536, size), self.source.size - self.pos)
            self.page = self.source.read_at(self.pos, count)
            if not size <= len(self.page) <= count:
                raise ValueError("short GGUF read")
        first = self.pos - self.start
        self.pos = end
        return self.page[first:first + size]

    def scalar(self, fmt):
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))[0]

    def string(self):
        return self.take(self.scalar("Q")).decode("utf8")

    def value(self, tag):
        if tag == 8:
            return self.string()
        if tag == 9:
            elem, length = self.scalar("I"), self.scalar("Q")
            if elem >= len(_SCALARS) or elem == 9 or length > self.items:
                raise ValueError("invalid GGUF array")
            self.items -= length
            return [self.value(elem) for _ in range(length)]
        if tag >= len(_SCALARS):
            raise ValueError("invalid GGUF type")
        value = self.scalar(_SCALARS[tag])
        if tag == 7:
            if value > 1:
                raise ValueError("invalid GGUF boolean")
            return bool(value)
        return value


def _directory(source, part, parts):
    reader = _Reader(source)
    magic, version, count, pairs = struct.unpack("<4sIQQ", reader.take(24))
    if magic != b"GGUF" or version != 3 or count > 200_000 or pairs > 65536:
        raise ValueError("invalid GGUF v3 header")
    meta = {}
    for _ in range(pairs):
        key = reader.string()
        if not key or key in meta:
            raise ValueError("invalid or duplicate GGUF key")
        tag = reader.scalar("I")
        if key == "audiocpp.embedded_files.data" and tag == 9:
            # The audio container stores tokenizer files as one byte blob.
            # Preserve the directory byte limit without millions of Python ints.
            if reader.scalar("I") != 0:
                raise ValueError("expected embedded audio file bytes")
            meta[key] = reader.take(reader.scalar("Q"))
        else:
            meta[key] = reader.value(tag)
    for key, default, expected in (("split.no", 0, part), ("split.count", 1, parts)):
        value = meta.get(key, default if parts == 1 else None)
        if type(value) is not int or value != expected:
            raise ValueError("missing or unordered GGUF shard")
    align = meta.get("general.alignment", 32)
    if type(align) is not int or not 8 <= align <= 65536 or align & (align - 1):
        raise ValueError("invalid GGUF alignment")
    storage = _DS41_TYPES if meta.get("general.architecture") == "deepseek41" else TYPES
    tensors = {}
    for _ in range(count):
        name = reader.string()
        ndim = reader.scalar("I")
        if not name or name in tensors or not 1 <= ndim <= 4:
            raise ValueError("invalid or duplicate GGUF tensor")
        dims = tuple(reader.scalar("Q") for _ in range(ndim))
        code, offset = reader.scalar("I"), reader.scalar("Q")
        if code not in storage or not all(dims) or offset % align:
            raise ValueError(f"{name}: invalid GGUF storage {code}")
        encoding, block, stride = storage[code]
        if dims[0] % block:
            raise ValueError(f"{name}: incomplete GGUF row block")
        tensors[name] = (dims[::-1], encoding, offset, math.prod(dims) // block * stride)
    # A metadata-only first shard can end exactly at the final KV pair.
    base = (reader.pos + align - 1) // align * align
    file = Span(part, 0, source.size)
    weights = {name: Weight(shape, encoding, file.slice(base + offset, length))
               for name, (shape, encoding, offset, length) in tensors.items()}
    disjoint(w.span for w in weights.values())
    return meta, weights


def index_gguf(sources):
    weights = {}
    meta = {}
    for i, source in enumerate(sources):
        fields, tensors = _directory(source, i, len(sources))
        if not i:
            meta = fields
        for key in ("general.architecture", "general.name", "split.tensors.count"):
            if key in fields and fields[key] != meta.get(key):
                raise ValueError(f"inconsistent GGUF {key}")
        if weights.keys() & tensors.keys():
            raise ValueError("duplicate GGUF tensor across shards")
        weights.update(tensors)
    total = meta.get("split.tensors.count", len(weights) if len(sources) == 1 else None)
    arch = meta.get("general.architecture")
    if not weights or type(total) is not int or len(weights) != total:
        raise ValueError("incomplete GGUF tensor set")
    if not isinstance(arch, str) or not arch:
        raise ValueError("missing GGUF architecture")
    return Pack("GGUF", arch, meta, weights, sources)
