import hashlib
import random
import struct

import pytest

from pcc_llm.gguf import TYPES
from pcc_llm.packs import open_pack
from pcc_llm.quant import decode_row, reference_matvec, row_bytes
from scripts.pack_fixture import gguf, packed_block

# SHA-256 of the little-endian f32 arrays returned by gguf 0.19.0's
# quants.dequantize(frombuffer(data, uint8), GGMLQuantizationType(code)).
_DIGESTS = {
    0: "25dd8a363530f52210fa075e22c96820e6f7cec1884545d1ad31564c81cc8ed5",
    1: "9b248701365028c6cde723986990d3b70d84a47601dcb0b6e87513e426086e32",
    2: "208209fb04cf2e7c84e015ef848d0da18b96ea0f77bd58322b7f3d7c98379841",
    3: "16eb933b22cbd3c79528d9c34fe445ef9e32619e2441aad17943463541165552",
    6: "32ce45f2810b0a48a0ace9353aab63b005020b1cf776fa1c09e0fcfec6e6f467",
    7: "6dbbe0bf5257b1f2d7cb14786bf8ee3edf94c2420753621a406f2ad7af03607f",
    8: "fd128fa0ee04c2c90fc52236310506f13030a393edbe9f45e4640e19ab13bcd0",
    10: "610412f58ea3f139c87c222ad3ba15a61ed9f6969a9d98597193b043dd0f303d",
    11: "7e898158207cbcc48d78c512c86f89e176e7653b30d8022f95e13721b3be42ab",
    12: "98c8ba75b1b4193e4c0c49b606d4e1b043f54d3466c44ec776eb4cc500a26b31",
    13: "ff095ac9af47e13ff3803cf970d53639e84e742f61da8123b81aed243bbad4fb",
    14: "f4eaad709b14cc7fbe866961c528de64cd5a1697b7d34ec117feedde2b21aa00",
    16: "1f570808e5a61a997a5029b51cf6dc8648b11735b3762a4c1e4fe58480943afb",
    17: "0f314da10c65a5c8fc5211304362b388879b35905d72e5fa1cdfabb3c8445e04",
    18: "f6d74966006ad5f8baed5e3e41bcd6cae003c8cb92907d8dd2b87dacd81355f0",
    19: "4a83d757964da03093f74fe752d3cf11dce9b747f65335a92444e9d19c3afb24",
    21: "eeac91056fbcf1fbf9bca1d67cf8c717606726f29a732ec51063222626dc96b7",
    22: "91323587631b136cfefb436b1adf1cf53d3c72d777322c812fd11b2bfb3f3927",
    29: "274541a1859aed537b24aaef508afb9481498350b8aee135fd5866f6059bf291",
    20: "a2af07f362c4282e04a7a824e6bffe0ab70bbcdf67613cf3d61a8a0a187c5a6a",
    23: "4a043175f6e5fec0fddfc85a6e219529d48652d703898d445fe65313d2ed3ed0",
    40: "c37324a8d4077035243b5431a9bdaf5d6ea57f372cadcb11a1288adc37c57295",
    30: "287caa50f8e50e0b9032f62955dc998450a3a7c16643b37d9baace7b0b639dbb",
}


@pytest.mark.parametrize("code", _DIGESTS)
def test_gguf_reference(code):
    data = b"".join(packed_block(random.Random(j), code) for j in range(6))
    encoding = TYPES[code][0]
    row = decode_row(encoding, data, 1536)
    assert hashlib.sha256(struct.pack("<1536f", *row)).hexdigest() == _DIGESTS[code]
    with pytest.raises(ValueError):
        decode_row(encoding, data[:-1], 1536)


@pytest.mark.parametrize("code", _DIGESTS)
def test_gguf_row_addresses(code, tmp_path):
    parts = [packed_block(random.Random(i), code) for i in range(6)]
    model = tmp_path / "rows.gguf"
    model.write_bytes(gguf({"general.architecture": "rows"}, [
        ("a", (2,), 0, bytes(8)),
        ("b", (3, 512), code, b"".join(parts)),
    ]))
    with open_pack(model) as pack:
        for i in (2, 0, 1):
            assert pack.read_row("b", i) == parts[2*i] + parts[2*i+1]


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_strata_planes_and_group_boundaries(bits):
    values = [(i * 73 + i // 7) % (1 << bits) for i in range(256)]
    data = struct.pack("<e4B", 0.5, 0, 85, 170, 255)
    shift = 0
    for n in {2: [2], 3: [2, 1], 4: [4], 5: [4, 1], 6: [4, 2], 8: [8]}[bits]:
        plane = sum(((v >> shift) % (1 << n)) << (i * n) for i, v in enumerate(values))
        data += plane.to_bytes(32 * n, "little")
        shift += n
    actual = decode_row(f"S{bits}_K", data, 256)
    for i, value in enumerate(values):
        if bits == 8:
            q = value if value < 128 else value - 256
        else:
            q = value - (2**bits - 1) / 2
        assert actual[i] == pytest.approx(q * (i // 64) / 6)


def test_strata_trits_and_q2_0():
    data = struct.pack("<e", 1) + bytes([255] * 4 + [0, 121, 242, 255] * 13)
    assert decode_row("S1_5", data, 256) == ([-1]*5 + [0]*5 + [1]*5 + [0]*5) * 12 + [-1]*5 + [0]*5 + [1]*5 + [0]
    data = struct.pack("<e", 2) + bytes([228] * 16)
    assert decode_row("Q2_0", data, 64) == [-2, 0, 2, 4] * 16


def test_scale_plane_and_unsupported():
    data = struct.pack("<2f4b", 0.5, -2, 2, 4, -2, 1)
    assert reference_matvec("Q8_ROW", data, [2, 3], 2) == [8, 2]
    for fmt, width in [("Q4_K", 128), ("TQ1_0", 256), ("S2_K", 0), ("unknown", 32)]:
        with pytest.raises(ValueError):
            row_bytes(fmt, width)
