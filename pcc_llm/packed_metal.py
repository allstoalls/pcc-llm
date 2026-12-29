"""Packed GEMV using PCC's native Metal launch packet ABI.

The host sends packed rows and an f32 activation vector. One SIMD group
decodes and reduces each row. No dense copy of the weight matrix is made.
"""

import math
import struct

from .gguf import TYPES
from .iq_tables import GRIDS
from .quant import row_bytes

# GGML type IDs, plus a private range for Strata storage.
_CODES = {v[0]: k for k, v in TYPES.items()}
_CODES.update({f"S{b}_K": 100 + b for b in (2, 3, 4, 5, 6, 8)})
_CODES.update(S1_5=101, Q8_ROW=109, SF4=115)
_CHUNK = 64 << 20

DECODE_SOURCE = """
#include <metal_stdlib>
using namespace metal;

inline ushort word(device const uchar *p) {
    return ushort(p[0]) | (ushort(p[1]) << 8);
}
inline float fp16(device const uchar *p) {
    return float(as_type<half>(word(p)));
}
inline float fp32(device const uchar *p) {
    return as_type<float>(uint(word(p)) | (uint(word(p + 2)) << 16));
}
inline uint bits(device const uchar *p, uint i, uint n) {
    return (p[i*n/8] >> (i*n%8)) & ((1u << n)-1);
}
constant short fp4[16] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
constant short nl[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};

inline float iq(device const uchar *row, uint col, uint type, device const uchar *table) {
    uint stride = type==16 ? 66 : type==17 ? 74 : type==18 ? 98 :
                  type==19 ? 50 : type==21 ? 110 : type==22 ? 82 : 56;
    auto p = row + stride*(col/256);
    uint tile = col%256/8, g = tile/4, k = tile%4, j = col%8;
    if (type == 19 || type == 29) {
        uint hi, lo, scale;
        bool neg;
        float d;
        if (type == 19) {
            uint h = word(p+34+2*g);
            d = fp16(p);
            hi = (h >> (3*k)) & 7;
            lo = p[2+tile];
            scale = (h >> 12) & 7;
            neg = (h & 32768) != 0;
        } else {
            ushort u = 0;
            for (uint i=0; i<4; ++i) u |= (word(p+48+2*i) >> 12) << (4*i);
            d = float(as_type<half>(u));
            uint h = bits(p+32,tile,4);
            hi = h & 7;
            lo = p[tile];
            scale = (word(p+48+2*(tile/8)) >> (3*(tile/2%4))) & 7;
            neg = h >= 8;
        }
        float v = float(as_type<char>(table[(lo+256*hi)*8+j]));
        return d*float(2*scale+1)*(v+(neg ? -0.125f : 0.125f));
    }
    uint signs, index = 0;
    float factor;
    if (type == 16 || type == 18) {
        auto h = p+(type==16 ? 6+8*g : 66+4*g);
        uint meta = uint(word(h)) | (uint(word(h+2)) << 16);
        signs = (meta >> (7*k)) & 127;
        factor = (0.5f + float(meta>>28))*(type==16 ? 0.25f : 0.5f);
        if (type==16) index = p[2+8*g+k];
    } else if (type == 17) {
        uint v = word(p+2+2*tile);
        signs = v >> 9;
        index = v & 511;
        factor = (0.5f + float(bits(p+66,tile/2,4)))*0.25f;
    } else if (type == 22) {
        signs = p[34+tile];
        index = p[2+tile]+256*bits(p+66,tile,2);
        factor = (0.5f + float(bits(p+74,tile/2,4)))*0.25f;
    } else {
        signs = p[74+tile];
        factor = float(1+2*bits(p+106,g,4));
    }
    if (type <= 18) signs |= (popcount(signs)&1u)<<7;
    uint offset = index*8+j;
    if (type == 18 || type == 21) {
        uint slot = 2*tile+j/4;
        index = p[2+slot];
        if (type==21) index += 256*bits(p+66,slot,1);
        offset = 4*index+j%4;
    }
    float v = float(table[offset]);
    return fp16(p)*factor*(((signs>>j)&1) ? -v : v);
}

inline float weight(device const uchar *row, uint col, uint type, device const uchar *table) {
    if ((type >= 16 && type <= 19) || type == 21 || type == 22 || type == 29)
        return iq(row, col, type, table);
    if (type == 0) return fp32(row + 4*col);
    if (type == 1) return fp16(row + 2*col);
    if (type == 30) return as_type<float>(uint(word(row + 2*col)) << 16);
    if (type == 40 || type == 115) {
        auto p = row + 9*(type == 40 ? 4*(col/64) : col/16);
        uint g = (col/16)%4, j = col%16;
        uint s = p[type == 40 ? g : 0];
        uint e = (s&127)>>3, m = s&7;
        float d = e ? ldexp(1.0f + float(m)*0.125f, int(e)-7) : float(m)/512.0f;
        if ((s&127) == 127) d = 0;
        if (type == 115 && s >= 128) d = -d;
        uint index = type==40 ? (p[4+8*g+j%8] >> (4*(j/8))) & 15 : bits(p+1,j,4);
        return d*float(fp4[index])*0.5f;
    }
    if (type == 42) {
        auto p = row + 18*(col/64);
        return fp16(p) * (float(bits(p+2, col%64, 2)) - 1);
    }
    uint i = col % 256, block = col / 256;
    if (type >= 101) {
        uint b = type-100;
        auto p = row + block * (b == 1 ? 58 : 6+32*b);
        float d = fp16(p) * (float(p[2+i/64]) / 255.0f);
        p += 6;
        if (b == 8) return d * float(as_type<char>(p[i]));
        if (b == 1) {
            uint t = p[i/5];
            if (t >= 243) return 0;
            for (uint k=0; k<i%5; ++k) t /= 3;
            return d * (float(t%3)-1);
        }
        uint l = b < 4 ? 2 : 4;
        uint v = bits(p, i, l);
        if (b > l) v |= bits(p+32*l, i, b-l) << l;
        return d * (float(v) - float(1u << (b-1)) + 0.5f);
    }
    uint j = i%32, g = i/32;
    if (type == 12 || type == 13) {
        bool five = type == 13;
        auto p = row + block * (five ? 176 : 144);
        uint s = g<4 ? p[4+g]&63 : (p[8+g]&15) | ((p[g]>>6)<<4);
        uint m = g<4 ? p[8+g]&63 : (p[8+g]>>4) | ((p[g+4]>>6)<<4);
        uint q = (p[(five ? 48 : 16) + 32*(g/2) + j] >> (4*(g%2))) & 15;
        if (five) q |= ((p[16+j] >> g)&1) << 4;
        return fp16(p)*float(s*q) - fp16(p+2)*float(m);
    }
    if (type == 14) {
        auto p = row + 210*block;
        uint lo = (p[64*(g/4)+32*(g%2)+j] >> (4*(g/2%2))) & 15;
        uint hi = (p[128+32*(g/4)+j] >> (2*(g%4))) & 3;
        return fp16(p+208)*float(as_type<char>(p[192+i/16]))*(float(lo+16*hi)-32);
    }
    if (type == 10 || type == 11) {
        auto p = row + block * (type == 10 ? 84 : 110);
        uint q = (p[(type == 10 ? 16 : 32) + (g/4)*32 + j] >> (2*(g%4))) & 3;
        uint a = i/16;
        if (type == 10)
            return fp16(p+80)*float(q*(p[a]&15)) - fp16(p+82)*float(p[a]>>4);
        uint s = ((p[96+a%8] >> (4*(a/8))) & 15) | (((p[104+a%4] >> (2*(a/4))) & 3)<<4);
        return fp16(p+108)*(float(s)-32)*(float(q)-((p[j]>>g)&1 ? 0 : 4));
    }
    if (type == 20 || type == 23) {
        auto p = row + (type == 20 ? 18*(col/32) : 136*block);
        float d = fp16(p);
        if (type == 23) d *= float(bits(p+4,g,4) + 16*bits(p+2,g,2))-32;
        uint v = (p[(type == 20 ? 2 : 8+16*g) + j%16] >> (4*(j/16))) & 15;
        return d * float(nl[v]);
    }
    if (type == 8) {
        auto p = row + 34*(col/32);
        return fp16(p)*float(as_type<char>(p[2+j]));
    }
    bool five = type == 6 || type == 7;
    bool affine = type == 3 || type == 7;
    uint start = affine ? 4 : 2;
    auto p = row + (start + (five ? 20 : 16))*(col/32);
    uint v = (p[start + (five ? 4 : 0) + j%16] >> (4*(j/16))) & 15;
    if (five) v += 16*bits(p+start,j,1);
    return fp16(p)*float(v) + (affine ? fp16(p+2) : -fp16(p)*(five ? 16 : 8));
}

"""

_SOURCE = DECODE_SOURCE + """
kernel void packed_dot(device const uchar *w [[buffer(0)]],
                       device const float *x [[buffer(1)]],
                       device float *out [[buffer(2)]],
                       constant uint4 &layout [[buffer(3)]],
                       device const uchar *table [[buffer(4)]],
                       uint2 pos [[thread_position_in_grid]]) {
    uint r = pos.y, lane = pos.x;
    float acc = 0;
    for (uint col=lane; col<layout.x; col+=32) {
        float a = layout.z == 109
            ? fp32(w + 4*r)*float(as_type<char>(w[4*layout.w + layout.x*r + col]))
            : weight(w + layout.y*r, col, layout.z, table);
        acc += x[col]*a;
    }
    float sum = simd_sum(acc);
    if (!lane) out[r] = sum;
}
"""


class MetalMatvec:
    """Use an explicitly built PCC packet runner. Device faults are fatal."""

    def __init__(self, runner):
        self.runner = runner
        self.launches = 0

    def __call__(self, encoding, data, vector, rows):
        from pcc.gpu_runtime import metal_host as host

        if encoding not in _CODES:
            raise ValueError(f"unsupported packed Metal projection {encoding}")
        width = len(vector)
        stride = row_bytes(encoding, width)
        if rows <= 0 or len(data) != rows * stride or len(data) > _CHUNK:
            raise ValueError("invalid Metal matrix chunk")
        args = struct.pack("<4I", width, stride, _CODES[encoding], rows)
        packet = host.encode_launch_packet(
            _SOURCE, "packed_dot", [
                host.MetalBinding(0, "buffer", data),
                host.MetalBinding(1, "buffer", struct.pack(f"<{width}f", *vector)),
                host.MetalBinding(2, "buffer", bytes(4 * rows), readback=True),
                host.MetalBinding(3, "bytes", args),
                host.MetalBinding(4, "buffer", GRIDS.get(encoding, b"\x00")),
            ], grid=(1, rows, 1), threads=(32, 1, 1),
        )
        result = host.run_launch_packet(self.runner, packet)
        if not result.completed or result.execution_width != 32:
            raise RuntimeError(f"Metal projection failed at {result.stage}: {result.diagnostic}")
        self.launches += 1
        output = struct.unpack(f"<{rows}f", result.readback[2])
        if not all(math.isfinite(x) for x in output):
            raise ArithmeticError("nonfinite Metal projection")
        return list(output)
