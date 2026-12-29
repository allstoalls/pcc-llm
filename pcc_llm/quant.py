"""Block formats and a scalar numerical reference for packed projections."""

import math
import struct

from .gguf import _DS41_TYPES
from .trellis import TQ2, TQ25
from .iq_tables import GRIDS

_GGML = {name: (width, size) for name, width, size in _DS41_TYPES.values()}
_SK = {f"S{bits}_K": (256, 6 + bits * 32) for bits in (2, 3, 4, 5, 6, 8)}
_SK["S1_5"] = (256, 58)
_SK["SF4"] = (16, 9)
_FP4 = (0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6)
_NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
_FORMATS = {"TQ2", "TQ2_5", "F32", "F16", "BF16", "Q2_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0",
            "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "NVFP4", "IQ4_NL", "IQ4_XS", "Q8_ROW"} | _SK.keys() | GRIDS.keys()


def row_bytes(encoding, width):
    if width <= 0 or encoding not in _FORMATS:
        raise ValueError(f"unsupported projection {encoding} with width {width}")
    if encoding == "Q8_ROW":
        return width + 4
    block, size = _SK[encoding] if encoding in _SK else _GGML[encoding]
    if width % block:
        raise ValueError(f"incomplete {encoding} block")
    return width // block * size


def _f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _half(b, i=0):
    return struct.unpack_from("<e", b, i)[0]


def _i8(value):
    return value if value < 128 else value - 256


def _bits(data, start, index, bits):
    pos = index * bits
    return (data[start + pos // 8] >> (pos % 8)) & ((1 << bits) - 1)


def _sk(b, fmt):
    d = _half(b)
    bits = int(fmt[1])
    for group in range(4):
        scale = _f32(d * _f32(b[2 + group] / 255))
        for i in range(group * 64, group * 64 + 64):
            if bits == 8:
                q = _i8(b[6 + i])
            elif bits == 1:
                byte = b[6 + i // 5]
                q = byte // (3 ** (i % 5)) % 3 - 1 if byte < 243 else 0
            else:
                low = 2 if bits < 4 else 4
                q = _bits(b, 6, i, low)
                if bits > low:
                    q |= _bits(b, 6 + 32 * low, i, bits - low) << low
                q -= (1 << (bits - 1)) - 0.5
            yield _f32(q * scale)


def _k45(b, five):
    d, minimum = struct.unpack_from("<ee", b)
    for group in range(8):
        if group < 4:
            scale, bias = b[4 + group] & 63, b[8 + group] & 63
        else:
            extra = b[8 + group]
            scale = (extra & 15) | ((b[group] >> 6) << 4)
            bias = (extra >> 4) | ((b[4 + group] >> 6) << 4)
        start = (48 if five else 16) + group // 2 * 32
        for j in range(32):
            value = (b[start + j] >> (4 * (group % 2))) & 15
            if five:
                value |= ((b[16 + j] >> group) & 1) << 4
            yield _f32(d * scale * value - minimum * bias)


def _other_k(b, fmt):
    d = _half(b, 80 if fmt == "Q2_K" else len(b) - 2)
    for i in range(256):
        g, j = i // 16, i % 32
        half, stripe = i // 128, (i // 32) % 4
        if fmt == "Q6_K":
            lo = b[64 * half + (stripe % 2) * 32 + j] >> (4 * (stripe // 2))
            hi = b[128 + 32 * half + j] >> (2 * stripe)
            q = (lo & 15) + ((hi & 3) << 4) - 32
            yield d * _i8(b[192 + g]) * q
        elif fmt == "Q3_K":
            low = _bits(b, 96, g % 8 * 2 + g // 8, 4)
            high = _bits(b, 104, (g % 4) * 4 + g // 4, 2)
            scale = low + (high << 4) - 32
            q = (b[32 + 32 * half + j] >> (2 * stripe)) & 3
            if not (b[j] >> (i // 32)) & 1:
                q -= 4
            yield d * scale * q
        else:
            q = (b[16 + 32 * half + j] >> (2 * stripe)) & 3
            yield _f32(d * (b[g] & 15) * q - _half(b, 82) * (b[g] >> 4))


def _iq(b, fmt):
    grid = GRIDS[fmt]
    if fmt == "IQ1_M":
        scales = struct.unpack_from("<4H", b, 48)
        bits = sum((s >> 12) << (4 * i) for i, s in enumerate(scales))
        d = _half(bits.to_bytes(2, "little"))
    else:
        d = _half(b)
    for group in range(32):
        stripe, pos = divmod(group, 4)
        if fmt in ("IQ1_S", "IQ1_M"):
            if fmt == "IQ1_S":
                header = struct.unpack_from("<H", b, 34 + 2 * stripe)[0]
                scale = (header >> 12) & 7
                hi = (header >> (3 * pos)) & 7
                negative = header >> 15
                lo = b[2 + group]
            else:
                scale = (scales[group // 8] >> ((group // 2 % 4) * 3)) & 7
                header = _bits(b, 32, group, 4)
                hi, negative = header & 7, header >> 3
                lo = b[group]
            base = 8 * (lo + 256 * hi)
            delta = -0.125 if negative else 0.125
            for value in grid[base:base + 8]:
                yield _f32(d * (2 * scale + 1) * (_i8(value) + delta))
            continue
        if fmt.endswith("_XXS"):
            two = fmt == "IQ2_XXS"
            start = 6 + 8 * stripe if two else 66 + 4 * stripe
            header = struct.unpack_from("<I", b, start)[0]
            factor = (0.5 + (header >> 28)) * (0.25 if two else 0.5)
            sign = (header >> (7 * pos)) & 127
            if two:
                base = 8 * b[2 + stripe * 8 + pos]
        elif fmt == "IQ2_XS":
            word = struct.unpack_from("<H", b, 2 + 2 * group)[0]
            base, sign = (word & 511) * 8, word >> 9
            factor = (0.5 + _bits(b, 66, group // 2, 4)) * 0.25
        elif fmt == "IQ2_S":
            base = (b[2 + group] + 256 * _bits(b, 66, group, 2)) * 8
            sign = b[34 + group]
            factor = (0.5 + _bits(b, 74, group // 2, 4)) * 0.25
        else:
            sign = b[74 + group]
            factor = 1 + 2 * _bits(b, 106, stripe, 4)
        if fmt.endswith(("_XXS", "_XS")):
            sign |= (sign.bit_count() % 2) << 7
        for j in range(8):
            if fmt.startswith("IQ3"):
                slot = 2 * group + j // 4
                index = b[2 + slot]
                if fmt == "IQ3_S":
                    index += 256 * _bits(b, 66, slot, 1)
                magnitude = grid[4 * index + j % 4]
            else:
                magnitude = grid[base + j]
            value = -magnitude if (sign >> j) & 1 else magnitude
            yield _f32(d * factor * value)


def _fp4(b, fmt):
    # The Strata adapter interleaves one E4M3 scale and eight packed bytes.
    # GGUF uses four scales followed by four groups with split nibbles.
    for g in range(4 if fmt == "NVFP4" else 1):
        e = b[g]
        power, mantissa = divmod(e & 127, 8)
        d = (1 + mantissa / 8) * 2**(power - 7) if power else mantissa / 512
        if e & 127 == 127:
            d = 0.0
        if fmt == "SF4" and e >= 128:
            d = -d
        for j in range(16):
            if fmt == "NVFP4":
                index = (b[4 + 8 * g + j % 8] >> (4 * (j // 8))) & 15
            else:
                index = _bits(b, 1, j, 4)
            yield d * _FP4[index]


def _trellis(b, down):
    scale = _half(b, 80 if down else 0)
    if scale >= 0:
        yield from _block(b, "Q2_K" if down else "IQ2_XXS")
        return
    stride = 5 if down else 4
    for group in range(16):
        start = stride * group + (0 if down else 2)
        code = int.from_bytes(b[start:start + stride], "little")
        if down and group == 8:
            scale = _half(b, 82)
        history = 0
        for i in range(16):
            bits = 3 if down and i % 2 else 2
            symbol = code & ((1 << bits) - 1)
            code >>= bits
            history = ((symbol << (6 - bits)) | (history >> bits))
            if not i:
                index = symbol
            elif down:
                index = (4 if i % 2 else 36) + (history >> 1)
            else:
                index = 4 + history
            yield -scale * (TQ25 if down else TQ2)[index]


def _block(b, fmt):
    if fmt in ("TQ2", "TQ2_5"):
        return _trellis(b, fmt == "TQ2_5")
    if fmt in ("SF4", "NVFP4"):
        return _fp4(b, fmt)
    if fmt in GRIDS:
        return _iq(b, fmt)
    if fmt in _SK:
        return _sk(b, fmt)
    if fmt in ("Q4_K", "Q5_K"):
        return _k45(b, fmt == "Q5_K")
    if fmt in ("Q2_K", "Q3_K", "Q6_K"):
        return _other_k(b, fmt)
    d = _half(b)
    if fmt == "Q2_0":
        return (d * (_bits(b, 2, i, 2) - 1) for i in range(64))
    if fmt == "Q8_0":
        return (d * _i8(byte) for byte in b[2:])
    if fmt in ("IQ4_NL", "IQ4_XS"):
        result = []
        for g in range(8 if fmt == "IQ4_XS" else 1):
            scale, start = 1, 2
            if fmt == "IQ4_XS":
                scale = _bits(b, 4, g, 4) + (_bits(b, 2, g, 2) << 4) - 32
                start = 8 + g * 16
            for j in range(32):
                q = (b[start + j % 16] >> (4 * (j // 16))) & 15
                result.append(d * scale * _NL[q])
        return result
    five = fmt.startswith("Q5")
    offset = 4 if fmt.endswith("_1") else 2
    bias = _half(b, 2) if offset == 4 else -d * (16 if five else 8)
    values = []
    for j in range(32):
        q = (b[offset + 4 * five + j % 16] >> (4 * (j // 16))) & 15
        if five:
            q |= _bits(b, offset, j, 1) << 4
        values.append(_f32(d * q + bias))
    return values


def decode_row(encoding: str, data: bytes, width: int) -> list[float]:
    """Decode a contiguous row in storage order, before model-specific transforms."""
    if len(data) != row_bytes(encoding, width):
        raise ValueError("wrong packed row length")
    if encoding in ("F16", "F32"):
        kind = "e" if encoding == "F16" else "f"
        return list(struct.unpack(f"<{width}{kind}", data))
    if encoding == "BF16":
        return [struct.unpack("<f", b"\0\0" + data[i:i + 2])[0] for i in range(0, len(data), 2)]
    if encoding == "Q8_ROW":
        scale = struct.unpack_from("<f", data)[0]
        return [_f32(scale * _i8(x)) for x in data[4:]]
    stride = _SK[encoding][1] if encoding in _SK else _GGML[encoding][1]
    return [x for start in range(0, len(data), stride)
            for x in _block(data[start:start + stride], encoding)]


def reference_matvec(encoding, data, vector, rows):
    """Oracle for the Metal projection. Q8_ROW stores its scales separately."""
    width = len(vector)
    stride = row_bytes(encoding, width)
    if rows <= 0 or len(data) != stride * rows:
        raise ValueError("wrong packed matrix length")
    out = []
    for r in range(rows):
        if encoding == "Q8_ROW":
            pos = 4 * rows + width * r
            row = data[4 * r:4 * r + 4] + data[pos:pos + width]
        else:
            row = data[stride * r:stride * (r + 1)]
        values = decode_row(encoding, row, width)
        out.append(math.fsum(x * w for x, w in zip(vector, values, strict=True)))
    return out
