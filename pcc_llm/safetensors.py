"""Index a single BF16 safetensors checkpoint without reading tensor data.

The supported subset has dense, nonempty BF16 tensors and at most 16 MiB of
header JSON. The wire offsets are relative to the payload. Tensor.offset is
an absolute byte offset for mmap and gpu.map_file. Tensor.count is in elements.
"""

from __future__ import annotations

import json
import struct

MAX_HEADER_BYTES = 16 * 1024 * 1024


class Tensor:
    def __init__(self, shape: list[int], offset: int, count: int) -> None:
        self.shape = shape
        self.offset = offset
        self.count = count


def _unique_object(pairs) -> dict:
    obj = {}
    for name, value in pairs:
        if name in obj:
            raise ValueError(f"duplicate JSON key {name!r}")
        obj[name] = value
    return obj


def _invalid_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def json_object(data: bytes) -> dict:
    """Read a UTF-8 JSON object without silently replacing duplicate fields."""
    try:
        obj = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object,
                         parse_constant=_invalid_constant)
    except RecursionError:
        raise ValueError("excessive JSON nesting") from None
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    return obj


def _tensor(name: str, record, base: int, size: int) -> Tensor:
    if not isinstance(record, dict) or len(record) != 3 or record.get("dtype") != "BF16":
        raise ValueError(f"{name}: expected a BF16 tensor")
    shape = record.get("shape")
    offsets = record.get("data_offsets")
    if not isinstance(shape, list):
        raise ValueError(f"{name}: missing tensor shape")
    if not isinstance(offsets, list) or len(offsets) != 2:
        raise ValueError(f"{name}: expected two data offsets")
    start, end = offsets
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= size - base:
        raise ValueError(f"{name}: invalid data offsets")
    if (base + start) % 2:
        raise ValueError(f"{name}: unaligned BF16 data")
    count = 1
    for dim in shape:
        if type(dim) is not int or dim <= 0:
            raise ValueError(f"{name}: invalid shape")
        if dim > (end - start) // 2 // count:
            raise ValueError(f"{name}: shape exceeds tensor size")
        count *= dim
    if count * 2 != end - start:
        raise ValueError(f"{name}: shape does not match tensor size")
    return Tensor(shape, base + start, count)


def read_index(source, file_size: int) -> dict[str, Tensor]:
    """Read only the prefix and header. Validate against the full file size."""
    prefix = source.read(8)
    if len(prefix) != 8:
        raise ValueError("short safetensors prefix")
    length = struct.unpack("<Q", prefix)[0]
    if length == 0 or length > MAX_HEADER_BYTES or length > file_size - 8:
        raise ValueError("invalid safetensors header length")
    data = source.read(length)
    if len(data) != length or not data.startswith(b"{"):
        raise ValueError("invalid safetensors header")
    header = json_object(data)
    base = 8 + length
    tensors: dict[str, Tensor] = {}
    spans: list[tuple[int, int]] = []
    for name, spec in header.items():
        if name == "__metadata__":
            if not isinstance(spec, dict) or any(not isinstance(v, str) for v in spec.values()):
                raise ValueError("safetensors metadata must map strings to strings")
            continue
        tensor = _tensor(name, spec, base, file_size)
        tensors[name] = tensor
        spans.append((tensor.offset, tensor.count))
    cursor = base
    for offset, count in sorted(spans):
        if offset != cursor:
            raise ValueError("gap or overlap in safetensors data")
        cursor += count * 2
    if cursor != file_size or not tensors:
        raise ValueError("incomplete safetensors data coverage")
    return tensors
