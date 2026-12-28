"""The BF16 subset of safetensors. No tensor bytes are needed to read an index."""

import io
import json
import struct

import pytest

from pcc_llm.safetensors import MAX_HEADER_BYTES, read_index


def header(data):
    if isinstance(data, dict):
        data = json.dumps(data).encode()
    data += b" " * (-len(data) % 8)
    return struct.pack("<Q", len(data)) + data


def tensor(start, end, shape):
    return {"dtype": "BF16", "shape": shape, "data_offsets": [start, end]}


def test_only_the_header_is_read_even_with_offsets_above_two_gib():
    size = 2**31
    raw = header({"last": tensor(size, size + 2, []), "__metadata__": {"format": "pt"},
                  "first": tensor(0, size, [2**20, 1024])})
    stream = io.BytesIO(raw + b"unread")
    index = read_index(stream, len(raw) + size + 2)
    assert stream.read() == b"unread"
    assert index["first"].count == size // 2 and index["first"].offset == len(raw)
    assert index["last"].offset == len(raw) + size and index["last"].count == 1
    assert set(index) == {"first", "last"}


@pytest.mark.parametrize("raw", [
    b"", b"\x04" * 7, struct.pack("<Q", 0), struct.pack("<Q", MAX_HEADER_BYTES + 1),
    struct.pack("<Q", 64) + b"{}", header(b" []"), header(b"{"), header(b"{\xff}"),
    header(b'{"a":{},"a":{}}'), header(b'{"a":{"shape":[],"shape":[]}}'),
    header(b'{"a":NaN}'), header({"__metadata__": {"format": 1}}), header({}),
])
def test_invalid_header(raw):
    with pytest.raises(ValueError):
        read_index(io.BytesIO(raw), MAX_HEADER_BYTES + 100)


@pytest.mark.parametrize(("spec", "byte_count"), [
    (tensor(0, 2, [True]), 2), (tensor(0, 2, [1.0]), 2), (tensor(0, 2, [0]), 2),
    (tensor(0, 2, [-1]), 2), (tensor(0, 2, [2**60, 128]), 2), (tensor(0, 4, [1]), 4),
    (tensor(-2, 2, [2]), 4), (tensor(2, 0, [1]), 2), (tensor(0, 1, [1]), 1),
    (tensor(False, 2, [1]), 2), (tensor(0, 2.0, [1]), 2), (tensor(1, 3, [1]), 3),
    (tensor(0, 4, [2]), 2), (tensor(0, 2, [1]), 4), (tensor(0, 2, "1"), 2),
    (dict(tensor(0, 2, [1]), dtype="F16"), 2), (dict(tensor(0, 2, [1]), data_offsets=[]), 2),
])
def test_invalid_tensor(spec, byte_count):
    data = header({"bad": spec})
    with pytest.raises(ValueError):
        read_index(io.BytesIO(data), len(data) + byte_count)


@pytest.mark.parametrize("start", [0, 2, 6])
def test_spans_must_partition_the_payload(start):
    data = header({"a": tensor(0, 4, [2]), "b": tensor(start, start + 2, [1])})
    with pytest.raises(ValueError, match="gap or overlap"):
        read_index(io.BytesIO(data), len(data) + 8)
