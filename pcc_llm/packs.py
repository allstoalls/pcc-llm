"""Random access to local GGUF shards and ordered Strata file parts."""

from __future__ import annotations

import math
import os
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Span:
    source: int
    offset: int
    size: int

    def slice(self, offset: int, size: int) -> Span:
        if min(offset, size) < 0 or offset + size > self.size:
            raise ValueError("range outside stored span")
        return Span(self.source, self.offset + offset, size)


def disjoint(spans):
    end = 0
    for span in sorted(spans, key=lambda s: s.offset):
        if span.size <= 0 or span.offset < end:
            raise ValueError("empty or overlapping ranges")
        end = span.offset + span.size


@dataclass(frozen=True)
class Weight:
    shape: tuple[int, ...]  # outermost axis first
    encoding: str
    span: Span
    attributes: dict = field(default_factory=dict)

    def row(self, index):
        rows = math.prod(self.shape[:-1])
        if not 0 <= index < rows or self.span.size % rows or self.encoding == "Q8_ROW":
            raise ValueError("invalid or non-contiguous row")
        width = self.span.size // rows
        return self.span.slice(index * width, width)

    def expert(self, index):
        if len(self.shape) != 3 or not 0 <= index < self.shape[0]:
            raise ValueError("invalid expert")
        width = self.span.size // self.shape[0]
        return Weight(self.shape[1:], self.encoding, self.span.slice(index * width, width))


@dataclass(frozen=True)
class Expert:
    body: Span
    down: int
    gate_type: int
    down_type: int
    cluster: int
    flags: int
    aux: tuple[int, int]


@dataclass
class Pack:
    format: str
    architecture: str
    metadata: dict
    weights: dict[str, Weight]
    sources: tuple
    experts: dict[tuple[int, int], Expert] = field(default_factory=dict)
    priority: tuple[int, ...] = ()

    def read(self, span: Span) -> bytes:
        if not 0 <= span.source < len(self.sources):
            raise ValueError("invalid shard")
        source = self.sources[span.source]
        if min(span.offset, span.size) < 0 or span.offset + span.size > source.size:
            raise ValueError("invalid pack span")
        data = source.read_at(span.offset, span.size)
        if len(data) != span.size:
            raise ValueError("short pack read")
        return data

    def read_row(self, name: str, index: int) -> bytes:
        weight = self.weights[name]
        if weight.encoding == "Q8_ROW":
            rows, cols = weight.shape
            if not 0 <= index < rows:
                raise ValueError("invalid row")
            scale = self.read(weight.span.slice(index * 4, 4))
            return scale + self.read(weight.span.slice(rows * 4 + index * cols, cols))
        return self.read(weight.row(index))


class _File:
    def __init__(self, stream):
        self.stream = stream
        self.size = os.fstat(stream.fileno()).st_size

    def read_at(self, offset, size):
        if min(offset, size) < 0 or offset + size > self.size:
            raise ValueError("range outside file")
        # A native Metal mapping can seek the inherited descriptor to
        # EOF. Buffered seek/read would then trust a stale file position.
        if hasattr(os, "pread"):
            data = os.pread(self.stream.fileno(), size, offset)
        else:
            self.stream.seek(offset)
            data = self.stream.read(size)
        if len(data) != size:
            raise ValueError("short file read")
        return data


class Parts:
    """A raw split has one address space, unlike GGUF shards."""

    def __init__(self, sources):
        self.sources = sources
        self.size = sum(source.size for source in sources)

    def read_at(self, offset, size):
        if min(offset, size) < 0 or offset + size > self.size:
            raise ValueError("range outside parts")
        chunks = []
        for source in self.sources:
            if offset >= source.size:
                offset -= source.size
                continue
            count = min(size, source.size - offset)
            chunks.append(source.read_at(offset, count))
            size -= count
            if not size:
                break
            offset = 0
        return b"".join(chunks)


def index_pack(sources) -> Pack:
    """Index seekable sources with size and read_at. The caller owns them."""
    sources = tuple(sources)
    if not sources or any(s.size <= 0 for s in sources):
        raise ValueError("missing or empty model part")
    magic = sources[0].read_at(0, 4)
    if magic == b"GGUF":
        from .gguf import index_gguf
        return index_gguf(sources)
    if magic == b"STRA":
        from .strata_pack import index_strata
        return index_strata(Parts(sources))
    raise ValueError("unknown model format")


@contextmanager
def open_pack(first, *parts):
    """Keep the exact indexed files open until the end of the block."""
    with ExitStack() as stack:
        sources = [_File(stack.enter_context(open(path, "rb"))) for path in (first, *parts)]
        yield index_pack(sources)
