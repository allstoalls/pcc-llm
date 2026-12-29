"""Build and run the resident Muse text tower on the PCC Metal device ABI."""

import os
import select
import struct
import subprocess
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from .iq_tables import GRIDS
from .muse import MuseLayout
from .muse_options import DEFAULT_BATCH_SIZE, DEFAULT_COMPILER, DEFAULT_KV_DTYPE
from .packed_metal import _CODES, DECODE_SOURCE
from .quant import row_bytes


def build_muse_runner(directory, *, compiler=(DEFAULT_COMPILER,)):
    """Build the native driver with pcc1 by default. Pass None for the host API.

    The selected frontend emits library IR. The same PCC object emitter
    and Mach-O linker finish both paths. CLI failures are fatal.
    """
    from pcc.backend.macho_exec import link_executable
    from pcc.backend.owned_object_emit import emit_owned_object
    from pcc.frontends.python import pipeline
    from pcc.gpu_runtime import metal_device, metal_host

    root = Path(directory).resolve()
    root.mkdir(exist_ok=True, parents=True)
    source = root / "muse_runner.py"
    ir = root / "muse_runner.ll"
    binary = root / "muse-runner"
    # PCC's raw-pointer runtime functions are local to the freestanding
    # compilation unit. Add a second process entry beside its packet entry.
    runtime = Path(metal_device.__file__).read_text()
    driver = Path(__file__).with_name("muse_device.py").read_text()
    metrics = "from pcc.unsafe import darwin_current_rss_bytes, darwin_peak_rss_bytes\n\n"
    source.write_text(runtime + "\n\n" + metrics + driver[driver.index("@c_abi_export("):])
    if compiler is None:
        pipeline.compile_python(str(source), str(ir), emit_llvm_only=True,
                                python_library=True, backend="self", target_triple=metal_host.TARGET)
    else:
        if not isinstance(compiler, (list, tuple)) or not compiler:
            raise ValueError("expected a PCC command")
        ir.unlink(missing_ok=True)
        subprocess.run([*compiler, "--no-cache", "--backend=self", "--python-library",
                        "--target", metal_host.TARGET, f"--emit-llvm={ir}", str(source)],
                       check=True, timeout=120)
    obj = emit_owned_object(ir.read_text(), metal_host.TARGET)
    binary.write_bytes(link_executable([obj], entry="_muse_main", identifier=b"pcc-muse"))
    binary.chmod(0o755)
    return binary


# Reserved function constants shared with the freestanding device driver.
_ATTENTION_WIDTH = 128
_DECODE_ATTENTION_KEY = 61
_DECODE_ATTENTION_MIN = 512
_ATTENTION_KEY = 62
_NORM_KEY = 63
_MAX_STAGED_WIDTH = 6656

# Arena offsets use 32-bit words. K and V are interleaved per position.
# Vector groups reuse weights across four positions. Matrix groups stage
# a panel for all 64 positions of a full prompt chunk.
_KERNEL = """
#include <metal_simdgroup_matrix>
// One SIMD group consumes a 256-value superblock per iteration. The
// sign mask and scales below are shared by a lane's eight consecutive
// coefficients. Keep the original scalar decoder for other layouts.
struct Eight {
    float4 lo;
    float4 hi;
};

template <typename Codes>
inline Eight group_weights(device const uchar *row, uint col, uint type,
                           device const uchar *table, Codes codes) {
    uint tile = (col%256)/8, stripe = tile/4, k = tile%4;
    uint4 shifts = uint4(0, 1, 2, 3);
    // IQ1 and the two 4-bit formats also serve paired FP16 KV sessions.
    // Their FP32 KV decode keeps the original scalar lane order.
    if (type == 19 || type == 29) {
        auto p = row + (col/256)*(type==19 ? 50 : 56);
        uint high, scale, low;
        float d;
        if (type == 19) {
            uint meta = word(p+34+2*stripe);
            high = ((meta >> (3*k)) & 7) | ((meta >> 12) & 8);
            scale = (meta >> 12) & 7;
            low = p[2+tile];
            d = fp16(p);
        } else {
            auto meta = reinterpret_cast<device const ushort4 *>(p+48)[0];
            ushort bits16 = (meta.x>>12) | ((meta.y>>8)&240) | ((meta.z>>4)&3840) | (meta.w&61440);
            d = float(as_type<half>(bits16));
            high = bits(p+32,tile,4);
            scale = (meta[tile/8]>>(3*(tile/2%4))) & 7;
            low = p[tile];
        }
        float delta = high & 8 ? -0.125f : 0.125f;
        auto codes = reinterpret_cast<device const char4 *>(table) + 2*(low+256*(high&7));
        d *= float(2*scale+1);
        return {d*(float4(codes[0])+delta), d*(float4(codes[1])+delta)};
    }
    if (type == 23 || type == 12) {
        auto p = row + (col/256)*(type==23 ? 136 : 144);
        auto q = p + (type==23 ? 8 + 16*stripe + col%16 : 16 + 32*(stripe/2) + col%32);
        auto bytes = reinterpret_cast<device const uchar4 *>(q);
        uint shift = 4*(type==23 ? (col/16)%2 : stripe%2);
        uint4 a = (uint4(bytes[0]) >> shift) & 15u, b = (uint4(bytes[1]) >> shift) & 15u;
        if (type == 12) {
            uint g = stripe;
            uint s = g<4 ? p[4+g]&63 : (p[8+g]&15) | ((p[g]>>6)<<4);
            uint m = g<4 ? p[8+g]&63 : (p[8+g]>>4) | ((p[g+4]>>6)<<4);
            return {fp16(p)*float4(a*s)-fp16(p+2)*m, fp16(p)*float4(b*s)-fp16(p+2)*m};
        }
        float d = fp16(p)*(float(bits(p+4,stripe,4) + 16*bits(p+2,stripe,2))-32);
        return {d*float4(nl[a.x],nl[a.y],nl[a.z],nl[a.w]),
                d*float4(nl[b.x],nl[b.y],nl[b.z],nl[b.w])};
    }
    if (type == 42) {
        auto p = row + 18*(col/64);
        auto q = p+2+(col%64)/4;
        float d = float(*reinterpret_cast<device const half *>(p));
        uchar2 packed = *reinterpret_cast<device const uchar2 *>(q);
        return {d*(float4((uint4(packed.x) >> (2*shifts)) & 3u)-1.0f),
                d*(float4((uint4(packed.y) >> (2*shifts)) & 3u)-1.0f)};
    }
    if (type == 10 || type == 11) {
        auto p = row + (col/256)*(type == 10 ? 84 : 110);
        uint j = (col%32), g = tile/2;
        auto q = p + (type == 10 ? 16 : 32) + 32*(stripe/4) + j;
        uint shift = 2*(stripe%4);
        auto qp = reinterpret_cast<device const packed_uchar4 *>(q);
        uint4 a = uint4(qp[0]);
        uint4 b = uint4(qp[1]);
        float4 lo = float4((a >> shift)&3u), hi = float4((b >> shift)&3u);
        if (type == 10) {
            half2 scales = *reinterpret_cast<device const half2 *>(p+80);
            float d = float(scales.x)*float(p[g]&15);
            float m = float(scales.y)*float(p[g]>>4);
            return {lo*d-m, hi*d-m};
        }
        uint s = ((p[96+g%8] >> (4*(g/8))) & 15) | (((p[104+g%4] >> (2*(g/4))) & 3)<<4);
        float d = float(*reinterpret_cast<device const half *>(p+108))*(float(s)-32);
        auto h = reinterpret_cast<device const packed_uchar4 *>(p+j);
        a = uint4(h[0]);
        b = uint4(h[1]);
        return {d*(lo-4.0f+4.0f*float4((a>>stripe)&1u)),
                d*(hi-4.0f+4.0f*float4((b>>stripe)&1u))};
    }
    uint stride = type==16 ? 66 : type==17 ? 74 : type==18 ? 98 : type==21 ? 110 : 82;
    auto p = row + stride*(col/256);
    uint sign, index = 0;
    float d = float(*reinterpret_cast<device const half *>(p));
    if (type==16 || type==18) {
        auto meta = p + (type==16 ? 6+8*stripe : 66+4*stripe);
        auto pair = reinterpret_cast<device const ushort *>(meta);
        uint v = uint(pair[0]) | (uint(pair[1])<<16);
        sign = (v>>(7*k))&127;
        d *= (float(v>>28)+0.5f)*(type==16 ? 0.25f : 0.5f);
        if (type==16) index = p[2+8*stripe+k];
    } else if (type==17) {
        uint code = reinterpret_cast<device const ushort *>(p+2)[tile];
        sign = code >> 9;
        index = code & 511;
        d *= (0.5f+float(bits(p+66,tile/2,4)))*0.25f;
    } else if (type==22) {
        sign = p[34+tile];
        index = p[2+tile]+256*bits(p+66,tile,2);
        d *= (0.5f+float(bits(p+74,tile/2,4)))*0.25f;
    } else {
        sign = p[74+tile];
        d *= float(1+2*bits(p+106,stripe,4));
    }
    if (type<=18) sign |= (popcount(sign)&1u)<<7;
    uint left = 2*index, right = left+1;
    if (type==18 || type==21) {
        uchar2 indices = reinterpret_cast<device const uchar2 *>(p+2)[tile];
        left = indices.x;
        right = indices.y;
        if (type==21) {
            left += 256*bits(p+66,2*tile,1);
            right += 256*bits(p+66,2*tile+1,1);
        }
    }
    uint4 mask = uint4(1, 2, 4, 8);
    float4 lo = select(float4(d), float4(-d), (sign & mask) != 0u);
    float4 hi = select(float4(d), float4(-d), (sign & (mask << 4)) != 0u);
    return {lo*float4(codes[left]), hi*float4(codes[right])};
}

inline Eight group_weights(device const uchar *row, uint col, uint type,
                           device const uchar *table) {
    return group_weights(row,col,type,table,reinterpret_cast<device const uchar4 *>(table));
}

inline float dot8(Eight w, device const float *x) {
    auto v = reinterpret_cast<device const float4 *>(x);
    return dot(w.lo, v[0]) + dot(w.hi, v[1]);
}

inline void store_projection(device float *arena, constant uint *p,
                             uint slot, uint pos, uint pitch, uint row, float v) {
    if (p[11]) {
        auto cache = reinterpret_cast<device kv_t *>(arena+p[2]);
        cache[(ulong(pos % p[11])*2+1)*p[9]+row] = kv_t(v);
    } else {
        uint dst = p[2]+slot*pitch+row;
        // Each projected row has one writer. The attention gate consumes
        // the completed attention row, and FFN up consumes its gate row.
        if (p[7] == 1) v = arena[dst]/(1 + exp(-v));
        if (p[7] == 2) {
            float gate = arena[dst];
            v = gate * (v/(1 + exp(-gate)));
        }
        arena[dst] = v;
    }
}

// Four SIMD groups share a 1 to 8 KiB IQ grid. Count uint4 vectors.
inline uint grid_vectors(uint format) {
    return format==16 ? 128 : format==17 ? 256 : format==22 ? 512 :
           format==18 ? 64 : format==21 ? 128 : 0;
}

inline void stage_grid(device const uchar *table, threadgroup float4 *tile,
                       uint3 tid, uint size) {
    // The paired fallback has already doubled the output row index.
    // Use the original thread coordinates for all 128 distinct workers.
    uint worker = 32*(tid.y%4)+tid.x;
    auto src = reinterpret_cast<device const uint4 *>(table);
    auto dst = reinterpret_cast<threadgroup uint4 *>(tile);
    for (uint i=worker; i<size; i+=128) dst[i] = src[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Projection keys use the low six bits for GGUF type + 1. Bit 6 pairs
// rows and bit 7 tiles positions. With bit 8, bit 6 instead selects
// four-row decode (set) or matrix prefill (clear). ATTENTION_KEY and
// NORM_KEY have dedicated layouts. Zero selects the generic path.
constant uint variant [[function_constant(0)]];

kernel void muse(device const uchar *w [[buffer(0)]],
                 device float *arena [[buffer(1)]],
                 device const uchar *grids [[buffer(2)]],
                 constant uint *p [[buffer(3)]],
                 constant uint *step [[buffer(4)]],
                 uint3 tid [[thread_position_in_grid]]) {
    uint lane = tid.x, row = tid.y;
    uint batch = step[0], pitch = step[4];
    uint op = p[0], n = p[3], type = p[4], stride = p[5];
    uint slot = (op == 2 || op == 10) ? 4*tid.z : (op == 3 || op == 13 ? batch-1 : tid.z);
    uint pos = step[2]+slot;
    uint window = p[8], kv = p[9], ring = p[11];
    auto table = grids + p[6];
    auto x = arena + p[1] + slot*pitch;
    auto y = arena + p[2] + ((op == 3 || op == 10 || (ring && (op == 7 || op == 2))) ? 0 : slot*pitch);
    auto extra = arena + p[7];
    float eps = as_type<float>(p[12]), base = as_type<float>(p[13]);
    threadgroup float shared[NORM_WIDTH + 1];
    threadgroup float scores[256];
    threadgroup float4 tile[512];
    if (variant >= 320) {
        // Each lane reuses one activation strip for four adjacent rows.
        // Keep the order of the eight-weight reductions within each row.
        uint format = (variant & 63u) - 1;
        uint size = grid_vectors(format);
        if (size) stage_grid(table,tile,tid,size);
        auto cached = reinterpret_cast<threadgroup const uchar4 *>(tile);
        uint r = row*4;
        auto weights = w + ulong(r)*stride;
        float4 acc = 0;
        #pragma unroll 1
        for (uint j=lane*8; j<n; j+=256) {
            Eight a = group_weights(weights,j,format,table,cached);
            Eight b = group_weights(weights+stride,j,format,table,cached);
            Eight c = group_weights(weights+2*stride,j,format,table,cached);
            Eight d = group_weights(weights+3*stride,j,format,table,cached);
            acc += float4(dot8(a,x+j),dot8(b,x+j),dot8(c,x+j),dot8(d,x+j));
        }
        acc=simd_sum(acc);
        if (lane==0) {
            for (uint t=0; t<4; ++t)
                store_projection(arena,p,slot,pos,pitch,r+t,acc[t]);
        }
        return;
    }
    if (variant >= 256) {
        // Each SIMD group owns 16 positions and all 32 output rows.
        // Unpack eight weights per lane, then transpose the layout of
        // the 8-wide strips so each 8x8 submatrix is contiguous.
        uint sg = row % 4, id = sg*32 + lane;
        uint r0 = (row/4)*32, tt = sg*16;
        auto weights = w + ulong(r0+id/4)*stride;
        auto input = x + tt*pitch;
        auto panel = reinterpret_cast<threadgroup float *>(tile);
        simdgroup_float8x8 acc[8];
        #pragma unroll
        for (uint i=0; i<8; ++i)
            acc[i] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        for (uint j=0; j<n; j+=32) {
            Eight v = group_weights(weights,j+(id%4)*8,(variant&63u)-1,table);
            uint dst = ((id%4)*32 + id/4)*2;
            tile[dst] = v.lo;
            tile[dst+1] = v.hi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint k=0; k<32; k+=8) {
                simdgroup_float8x8 l0, l1;
                simdgroup_load(l0,input+j+k,pitch);
                simdgroup_load(l1,input+8*pitch+j+k,pitch);
                #pragma unroll
                for (uint i=0; i<4; ++i) {
                    simdgroup_float8x8 r;
                    simdgroup_load(r,panel+k*32+i*64,8,ulong2(0),true);
                    simdgroup_multiply_accumulate(acc[i],l0,r,acc[i]);
                    simdgroup_multiply_accumulate(acc[i+4],l1,r,acc[i+4]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Reuse the same threadgroup storage for the fused epilogue.
        #pragma unroll
        for (uint i=0; i<8; ++i)
            simdgroup_store(acc[i],panel+tt*32+(i/4)*256+(i%4)*8,32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=id; i<2048; i+=128) {
            uint t = i/32;
            store_projection(arena,p,t,step[2]+t,pitch,r0+i%32,panel[i]);
        }
        return;
    }
    if (variant == ATTENTION_KEY || variant == DECODE_ATTENTION_KEY) {
        // Each group reads four consecutive components of a packed key.
        // Query components are still in their original channel order.
        uint workers = variant==DECODE_ATTENTION_KEY ? 16 : 4;
        uint sg = row%workers, head = row/workers;
        uint channel = sg*32+lane;
        x += head*128;
        y += head*128;
        auto cache = reinterpret_cast<device kv_t *>(extra) + (head/p[10])*128;
        float4 q = float4(x[lane],x[lane+32],x[lane+64],x[lane+96]);
        uint start = pos+1 > window ? pos+1-window : 0;
        uint length = pos+1-start;
        uint index = start%ring;
        if (variant==DECODE_ATTENTION_KEY) {
            // The long single-position path has one group per history
            // stripe. Keep its unnormalized numerator and mass in FP32.
            // Each stripe has at least 32 entries at the crossover.
            float peak = -INFINITY, mass = 0;
            float4 sum = 0;
            uint physical = index+sg;
            if (physical>=ring) physical -= ring;
            // Fetch four independent K/V pairs before advancing the
            // dependent softmax state. Wrap each fetch, even within a
            // group of four. Every stripe keeps its original sum order.
            uint j=sg;
            while (j+3*workers<length) {
                float partial[4];
                float4 values[4];
                #pragma unroll
                for (uint t=0; t<4; ++t) {
                    auto k = cache + ulong(physical)*2*kv + lane*4;
                    float4 keys = float4(*reinterpret_cast<device const vec<kv_t,4> *>(k));
                    values[t] = float4(*reinterpret_cast<device const vec<kv_t,4> *>(k+kv));
                    partial[t] = simd_sum(dot(q,keys))*rsqrt(float(n));
                    physical += workers;
                    if (physical>=ring) physical -= ring;
                }
                #pragma unroll
                for (uint t=0; t<4; ++t) {
                    float next = max(peak,partial[t]);
                    float keep = exp(peak-next), add = exp(partial[t]-next);
                    sum = sum*keep + values[t]*add;
                    mass = mass*keep + add;
                    peak = next;
                }
                j += 4*workers;
            }
            for (; j<length; j+=workers) {
                auto base_k = cache + ulong(physical)*2*kv + lane*4;
                float4 keys = float4(*reinterpret_cast<device const vec<kv_t,4> *>(base_k));
                float4 values = float4(*reinterpret_cast<device const vec<kv_t,4> *>(base_k+kv));
                float score = simd_sum(dot(q,keys))*rsqrt(float(n));
                float next = max(peak,score);
                float keep = exp(peak-next), add = exp(score-next);
                sum = sum*keep + values*add;
                mass = mass*keep + add;
                peak = next;
                physical += workers;
                if (physical>=ring) physical -= ring;
            }
            // Reuse the matrix scratch. After a single barrier group zero
            // rescales all stripes to a common maximum before dividing.
            tile[sg*32+lane] = sum;
            if (lane==0) {
                scores[sg] = peak;
                scores[workers+sg] = mass;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg==0) {
                float top = -INFINITY;
                #pragma unroll
                for (uint i=0; i<workers; ++i) top = max(top,scores[i]);
                float total = 0;
                float4 result = 0;
                #pragma unroll
                for (uint i=0; i<workers; ++i) {
                    float weight = exp(scores[i]-top);
                    total += weight*scores[workers+i];
                    result += weight*tile[i*32+lane];
                }
                reinterpret_cast<device float4 *>(y)[lane] = result/total;
            }
            return;
        }
        // For prefill, short histories and FP32 KV, four groups produce
        // scores together, then each thread updates one value channel.
        float m = -INFINITY, denom = 0, weighted = 0;
        for (uint offset=0; offset<length; offset+=256) {
            uint live = min(256u,length-offset);
            #pragma unroll 8
            for (uint j=sg; j<live; j+=4) {
                uint r = index+j;
                if (r>=ring) r -= ring;
                auto k = reinterpret_cast<device const vec<kv_t,4> *>(cache + ulong(r)*2*kv);
                float4 keys = float4(k[lane]);
                float dotq = 0;
                dotq += q.x*keys.x;
                dotq += q.y*keys.y;
                dotq += q.z*keys.z;
                dotq += q.w*keys.w;
                float score = simd_sum(dotq)*rsqrt(float(n));
                if (lane==0) scores[j] = score;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint block=0; block<live; block+=32) {
                uint count = min(32u,live-block);
                float score = lane<count ? scores[block+lane] : -INFINITY;
                // Prefix maxima reproduce the serial online softmax's
                // running maximum at each position. Do not regroup the
                // floating-point sums, even for full, contiguous blocks.
                float peak = max(m,score);
                #pragma unroll
                for (uint span=1; span<32; span*=2)
                    peak = max(peak,simd_shuffle(peak,ushort(lane>=span ? lane-span : 0)));
                float prev = simd_shuffle(peak,ushort(lane ? lane-1 : 0));
                float left = exp((lane ? prev : m)-peak), right = exp(score-peak);
                m = simd_shuffle(peak,31);
                if (count == 32 && index+32 <= ring) {
                    auto values = cache + (ulong(index)*2+1)*kv + channel;
                    #pragma unroll
                    for (uint j=0; j<32; ++j) {
                        float value = values[ulong(j)*2*kv];
                        float a = simd_shuffle(left,ushort(j));
                        float b = simd_shuffle(right,ushort(j));
                        denom = denom*a+b;
                        weighted = weighted*a+b*value;
                    }
                } else {
                    for (uint j=0; j<count; ++j) {
                        uint r = index+j;
                        if (r>=ring) r -= ring;
                        float value = cache[ulong(r)*2*kv+kv+channel];
                        float a = simd_shuffle(left,ushort(j));
                        float b = simd_shuffle(right,ushort(j));
                        denom = denom*a+b;
                        weighted = weighted*a+b*value;
                    }
                }
                index += count;
                if (index>=ring) index -= ring;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        y[channel] = weighted/denom;
        return;
    }
    if (variant == NORM_KEY) {
        // Parallelize the memory passes. Only the first SIMD group
        // performs each reduction to retain the original FP32 order.
        uint idx = row*32+lane;
        auto post = reinterpret_cast<device const float *>(w+p[8]);
        auto next = reinterpret_cast<device const float *>(w+p[9]);
        #pragma unroll 4
        for (uint j=idx; j<n; j+=256) shared[j] = x[j];
        for (uint pass=0; pass<2; ++pass) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (row==0) {
                float ss = 0;
                #pragma unroll 8
                for (uint j=lane; j<n; j+=32) ss += shared[j]*shared[j];
                float inv = rsqrt(simd_sum(ss)/float(n)+(pass==0 ? eps : base));
                if (lane==0) shared[n] = inv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = shared[n];
            if (pass==0) {
                #pragma unroll 4
                for (uint j=idx; j<n; j+=256) {
                    float v = shared[j]*inv*post[j];
                    v += y[j];
                    y[j] = v;
                    shared[j] = v;
                }
            } else {
                #pragma unroll 4
                for (uint j=idx; j<n; j+=256) x[j] = shared[j]*inv*next[j];
            }
        }
        return;
    }
    if (variant != 0) {
        uint format = (variant & 63u) - 1;
        bool multi = variant >= 128;
        bool pair = (variant & 64u) != 0;
        if (pair) row *= 2;
        auto weights = w + ulong(row)*stride;
        if (format == 8 && op == 10) {
            // Paired Q8_0 projections share x. Keys still need head
            // normalization and rotation. Values go directly to the ring.
            uint take = multi ? min(batch-slot,4u) : 1;
            float2 sums[4] = {};
            #pragma unroll 4
            for (uint j=lane; j<n; j+=32) {
                float2 coeff = float2(weight(weights+p[8],j,8,table),
                                      weight(weights+p[10],j,8,table));
                sums[0] += coeff*x[j];
                if (take>1) sums[1] += coeff*x[pitch+j];
                if (take>2) sums[2] += coeff*x[2*pitch+j];
                if (take>3) sums[3] += coeff*x[3*pitch+j];
            }
            for (uint t=0; t<take; ++t) {
                float2 v = simd_sum(sums[t]);
                if (lane == 0) {
                    extra[(slot+t)*pitch+row] = v.x;
                    store_projection(arena,p,slot+t,pos+t,pitch,row,v.y);
                }
            }
            return;
        }
        if (pair && multi) {
            // One 2x4 tile per SIMD group. Alias missing positions to
            // the first one, then only publish live columns.
            uint take = min(4u,batch-slot);
            auto x1 = take>1 ? x+pitch : x;
            auto x2 = take>2 ? x+2*pitch : x;
            auto x3 = take>3 ? x+3*pitch : x;
            float4 a = 0, b = 0;
            for (uint j=lane*8; j<n; j+=256) {
                Eight u = group_weights(weights,j,format,table);
                Eight v = group_weights(weights+stride,j,format,table);
                a += float4(dot8(u,x+j),dot8(u,x1+j),dot8(u,x2+j),dot8(u,x3+j));
                b += float4(dot8(v,x+j),dot8(v,x1+j),dot8(v,x2+j),dot8(v,x3+j));
            }
            a = simd_sum(a);
            b = simd_sum(b);
            if (lane == 0) {
                for (uint t=0; t<take; ++t) {
                    store_projection(arena,p,slot+t,pos+t,pitch,row,a[t]);
                    store_projection(arena,p,slot+t,pos+t,pitch,row+1,b[t]);
                }
            }
            return;
        }
        bool grouped = format == 10 || format == 11 || (format >= 16 && format <= 18)
                       || format == 21 || format == 22 || format == 42;
        if (pair || (grouped && n%256 == 0 && pitch%4 == 0 && p[1]%4 == 0)) {
            uint take = multi ? min(batch-slot,4u) : 1;
            float4 acc = 0;
            uint size = grid_vectors(format);
            if (pair && !multi && size) {
                stage_grid(table,tile,tid,size);
                auto cached = reinterpret_cast<threadgroup const uchar4 *>(tile);
                // Issue the four independent grid lookups before either
                // row depends on the dot products. Only a complete second
                // superblock can be read ahead.
                uint j=lane*8;
                while (j+256<n) {
                    Eight a0 = group_weights(weights,j,format,table,cached);
                    Eight b0 = group_weights(weights+stride,j,format,table,cached);
                    Eight a1 = group_weights(weights,j+256,format,table,cached);
                    Eight b1 = group_weights(weights+stride,j+256,format,table,cached);
                    acc.x += dot8(a0,x+j);
                    acc.y += dot8(b0,x+j);
                    acc.x += dot8(a1,x+j+256);
                    acc.y += dot8(b1,x+j+256);
                    j += 512;
                }
                if (j<n) {
                    acc.x += dot8(group_weights(weights,j,format,table,cached),x+j);
                    acc.y += dot8(group_weights(weights+stride,j,format,table,cached),x+j);
                }
            } else {
                #pragma unroll 2
                for (uint j=lane*8; j<n; j+=256) {
                    Eight a = group_weights(weights,j,format,table);
                    acc.x += dot8(a,x+j);
                    if (pair) acc.y += dot8(group_weights(weights+stride,j,format,table),x+j);
                    else if (take>1) acc.y += dot8(a,x+pitch+j);
                    if (take>2) acc.z += dot8(a,x+2*pitch+j);
                    if (take>3) acc.w += dot8(a,x+3*pitch+j);
                }
            }
            float4 v = simd_sum(acc);
            if (lane == 0) {
                if (op == 3) {
                    float cap = as_type<float>(p[15]);
                    for (uint r=0; r<(pair ? 2u : 1u); ++r) {
                        float score = v[r] * as_type<float>(p[14]);
                        y[row+r] = cap > 0 ? cap*tanh(score/cap) : score;
                    }
                } else if (pair) {
                    store_projection(arena,p,slot,pos,pitch,row,v.x);
                    store_projection(arena,p,slot,pos,pitch,row+1,v.y);
                } else {
                    for (uint t=0; t<take; ++t)
                        store_projection(arena,p,slot+t,pos+t,pitch,row,v[t]);
                }
            }
            return;
        }
        if (multi && slot+1 < batch) {
            uint take = min(batch-slot,4u);
            float4 acc = 0;
            for (uint j=lane; j<n; j+=32) {
                float a = weight(weights,j,format,table);
                acc.x += a*x[j];
                acc.y += a*x[pitch+j];
                if (take>2) acc.z += a*x[2*pitch+j];
                if (take>3) acc.w += a*x[3*pitch+j];
            }
            float4 v = simd_sum(acc);
            if (lane == 0)
                for (uint t=0; t<take; ++t)
                    store_projection(arena,p,slot+t,pos+t,pitch,row,v[t]);
            return;
        }
        float a = 0;
        #pragma unroll 8
        for (uint j=lane; j<n; j+=32) a += x[j] * weight(weights,j,format,table);
        float v = simd_sum(a);
        if (op == 3) {
            float cap = as_type<float>(p[15]);
            v *= as_type<float>(p[14]);
            if (cap > 0) v = cap * tanh(v / cap);
        }
        if (lane == 0) {
            if (op == 3) y[row] = v;
            else store_projection(arena,p,slot,pos,pitch,row,v);
        }
    } else if (op == 1) {
        auto emb = w + ulong(step[6+2*slot])*stride;
        for (uint j=lane; j<n; j+=32) y[j] = weight(emb,j,type,table);
    } else if (op == 4 || op == 5 || op == 6 || op == 13) {
        float ss = 0;
        for (uint j=lane; j<n; j+=32) ss += x[j]*x[j];
        float inv = rsqrt(simd_sum(ss)/float(n) + eps);
        for (uint j=lane; j<n; j+=32) {
            float value = x[j]*inv;
            if (op != 4) value *= weight(w,j,type,table);
            if (op == 6) value += y[j];
            y[j] = value;
        }
    } else if (op == 9) {
        // Each lane owns the same columns in all three passes. Keep the
        // residual in y and replace the dead branch result in x.
        auto post = reinterpret_cast<device const float *>(w+p[8]);
        auto next = reinterpret_cast<device const float *>(w+p[9]);
        float ss = 0;
        #pragma unroll 8
        for (uint j=lane; j<n; j+=32) ss += x[j]*x[j];
        float inv = rsqrt(simd_sum(ss)/float(n) + eps);
        ss = 0;
        #pragma unroll 8
        for (uint j=lane; j<n; j+=32) {
            // Round the scaled branch before the residual add, as in op 6.
            float value = x[j]*inv*post[j];
            value += y[j];
            y[j] = value;
            ss += value*value;
        }
        inv = rsqrt(simd_sum(ss)/float(n) + base);
        #pragma unroll 8
        for (uint j=lane; j<n; j+=32) x[j] = y[j]*inv*next[j];
    } else if (op == 7) {
        x += row*n;
        auto keys = reinterpret_cast<device kv_t *>(y);
        if (ring) keys += ulong(pos%ring)*2*kv + row*n;
        else y += row*n;
        float ss = 0;
        for (uint j=lane; j<n; j+=32) ss += x[j]*x[j];
        float inv = rsqrt(simd_sum(ss)/float(n) + eps);
        for (uint j=lane*2; j<n; j+=64) {
            float a = x[j]*inv*weight(w,j,type,table);
            float b = x[j+1]*inv*weight(w,j+1,type,table);
            if (base > 0) {
                float angle = float(pos) * pow(base, -float(j)/float(n));
                float c = cos(angle), s = sin(angle);
                float first = a*c-b*s;
                b = a*s+b*c;
                a = first;
            }
            if (ring) {
                if (p[10] == 4) {
                    // Put the four components consumed by one score lane
                    // in one vector. The values retain their channel order.
                    uint at = (j%32)*4 + j/32;
                    keys[at] = kv_t(a);
                    keys[at+4] = kv_t(b);
                } else {
                    keys[j] = kv_t(a);
                    keys[j+1] = kv_t(b);
                }
            } else {
                y[j] = a;
                y[j+1] = b;
            }
        }
    } else if (op == 8) {
        // Online softmax uses the same bounded storage for local and full attention.
        x += row*n;
        y += row*n;
        auto cache = reinterpret_cast<device kv_t *>(extra) + (row/p[10])*n;
        float m = -INFINITY, denom = 0;
        float4 weighted = 0, q = 0;
        for (uint j=lane; j<n; j+=32) q[j/32] = x[j];
        uint start = pos+1 > window ? pos+1-window : 0;
        uint index = start%ring;
        for (uint t=start; t<=pos; ++t) {
            auto k = cache + ulong(index)*2*kv;
            index = index+1 == ring ? 0 : index+1;
            float qk = 0;
            float4 values = 0;
            #pragma unroll
            for (uint i=0; i<4; ++i) {
                uint j = lane+32*i;
                if (j<n) {
                    qk += q[i]*k[j];
                    values[i] = k[kv+j];
                }
            }
            float score = simd_sum(qk)*rsqrt(float(n));
            float next_m = max(m,score);
            float left = exp(m-next_m), right = exp(score-next_m);
            denom = denom*left + right;
            m = next_m;
            weighted = weighted*left + right*values;
        }
        for (uint j=lane; j<n; j+=32) y[j] = weighted[j/32]/denom;
    } else if (op == 11 || op == 12) {
        // Reduce stripes of a large vocabulary, then their winning indices.
        float best = -INFINITY;
        uint which = ~0u;
        auto winners = reinterpret_cast<device uint *>(extra);
        for (uint i=row*32+lane; i<n; i+=32*p[10]) {
            uint j = op == 11 ? i : winners[i];
            if (j == ~0u || !isfinite(x[j])) {
                best = INFINITY;
            } else if (x[j] > best || (x[j] == best && j < which)) {
                best = x[j];
                which = j;
            }
        }
        float largest = simd_max(best);
        uint result = simd_min(best == largest ? which : ~0u);
        if (lane == 0)
            reinterpret_cast<device uint *>(y)[row] = isfinite(largest) ? result : ~0u;
    }
}
"""


def _codebooks():
    data = bytearray()
    offsets = {}
    for name, grid in GRIDS.items():
        offsets[name] = len(data)
        data.extend(grid)
    return bytes(data), offsets


_TABLES, _OFFSETS = _codebooks()


class MusePlan:
    """Static dispatches over one GGUF mapping and a session-owned arena."""

    group_limit = 128

    def __init__(self, pack, context, *, batch_size=DEFAULT_BATCH_SIZE,
                 kv_dtype=DEFAULT_KV_DTYPE, budget_bytes=None):
        self.layout = c = MuseLayout(pack)
        c.check_encodings()
        if len(pack.sources) != 1 or c.size > 128:
            raise ValueError("resident Muse requires one GGUF file and head size <= 128")
        if type(context) is not int or not 0 < context <= c.context:
            raise ValueError("invalid Muse context")
        if type(batch_size) is not int or not 1 <= batch_size <= 64:
            raise ValueError("Muse batch_size must be in 1..64")
        if kv_dtype not in ("f32", "f16"):
            raise ValueError("Muse kv_dtype must be f32 or f16")
        self.context = context
        self.batch_size = min(batch_size, context)
        self.kv_dtype = kv_dtype
        self.records = bytearray()
        self.matrix_projections = 0
        self.quad_projections = 0
        self.floats = 0
        self.file_bytes = pack.sources[0].size
        # Logical weight traffic for one decode with the vocabulary head.
        # Count each matrix once, excluding gaps in shared Metal bindings.
        self.projection_bytes = sum(w.span.size for name, w in c.tensors.items()
                                    if name != "token_embd" and len(w.shape) == 2)
        self.overlap = 0
        width, ff, q, kv = c.width, c.hidden, c.heads * c.size, c.kv * c.size
        # Q/K projection scratch dies before attention output, and query
        # dies before the MLP. Gated projections consume their destination
        # in place. Residual projections replace the dead normalized input.
        x, z = self.alloc(width), self.alloc(width)
        residual = z
        scratch = attended = self.alloc(max(q, kv))
        query = hidden = self.alloc(max(ff, q))
        self.pitch = self.floats
        self.alloc(self.pitch * (self.batch_size - 1))
        self.scratch_bytes = self.floats * 4
        stripes = min(256, (c.vocab + 1023) // 1024)
        self.output = self.alloc(c.vocab + 1)
        winners = self.alloc(stripes) if stripes > 1 else self.output + c.vocab
        if c.size == _ATTENTION_WIDTH:
            # Align the first KV row to one 32-lane float read. Subsequent
            # rows retain this alignment for both float and half caches.
            self.alloc((-self.floats) % 32)
        cache_start = self.floats
        self.add(1, 0, z, width, "token_embd")
        self.add(4, z, x, width, eps=c.eps)
        for i, local in enumerate(c.local):
            prefix = f"blk.{i}."
            window = min(context, c.window) if local else context
            # The earliest query of a batch still needs old keys while
            # the last position's keys are being written. Extra slots
            # keep them disjoint, even for batches wider than the window.
            ring = min(context, window + self.batch_size - 1)
            cache = self.alloc((2 if kv_dtype == "f32" else 1) * ring * kv)
            base = c.base if local else 0.0
            if i == 0:
                self.add(5, x, z, width, prefix+"attn_norm", eps=c.eps)
            self.add(2, z, scratch, width, prefix+"attn_q", rows=q)
            self.add(7, scratch, query, c.size, prefix+"attn_q_norm", rows=c.heads,
                     eps=c.eps, base=base)
            k, v = prefix+"attn_k", prefix+"attn_v"
            pair = self.paired_span(k, v, "Q8_0")
            if pair:
                span, k_offset, v_offset = pair
                self.add(10, z, cache, width, k, rows=kv, ring=ring, kv=kv, span=span,
                         extra=scratch, window=k_offset, ratio=v_offset)
            else:
                self.add(2, z, scratch, width, k, rows=kv)
                self.add(2, z, cache, width, v, rows=kv, ring=ring, kv=kv)
            self.add(7, scratch, cache, c.size, prefix+"attn_k_norm", rows=c.kv,
                     ring=ring, kv=kv, eps=c.eps, base=base)
            self.add(8, query, attended, c.size, rows=c.heads, extra=cache, window=window,
                     ring=ring, kv=kv, ratio=c.heads//c.kv)
            self.add(2, z, attended, width, prefix+"attn_gate", rows=q, extra=1)
            self.add(2, attended, residual, q, prefix+"attn_output", rows=width)
            self.add_residual(residual, x, prefix+"post_attention_norm", prefix+"ffn_norm")
            self.add(2, z, hidden, width, prefix+"ffn_gate", rows=ff)
            self.add(2, z, hidden, width, prefix+"ffn_up", rows=ff, extra=2)
            self.add(2, hidden, residual, ff, prefix+"ffn_down", rows=width)
            if i+1 < len(c.local):
                self.add_residual(residual, x, prefix+"post_ffw_norm", f"blk.{i+1}.attn_norm")
            else:
                self.add(6, residual, x, width, prefix+"post_ffw_norm", eps=1e-8)
        self.kv_bytes = (self.floats - cache_start) * 4
        self.arena_bytes = self.floats * 4
        self.buffer_bytes = self.arena_bytes + len(_TABLES)
        if budget_bytes is not None:
            if type(budget_bytes) is not int or budget_bytes < 1:
                raise ValueError("invalid Muse buffer budget")
            if self.buffer_bytes > budget_bytes:
                raise MemoryError(f"Muse needs {self.buffer_bytes} buffer bytes, budget {budget_bytes}")
        self.body_count = len(self.records) // 96
        self.add(13, x, z, width, "output_norm", eps=c.eps, final=True)
        self.add(3, z, self.output, width, "output", rows=c.vocab, final=True)
        self.add(11, self.output, winners, c.vocab, rows=stripes, ratio=stripes, final=True)
        if stripes > 1:
            self.add(12, self.output, self.output+c.vocab, stripes, extra=winners, final=True)
        self.op_count = len(self.records) // 96
        if self.op_count > 65536:
            raise ValueError("Muse dispatch plan too long")

    def describe(self):
        return {
            "context": self.context,
            "batch_size": self.batch_size,
            "kv_dtype": self.kv_dtype,
            "kv_bytes": self.kv_bytes,
            "scratch_bytes": self.scratch_bytes,
            "arena_bytes": self.arena_bytes,
            "codebook_bytes": len(_TABLES),
            "buffer_bytes": self.buffer_bytes,
            "mapped_file_bytes": self.file_bytes,
            "decode_projection_bytes": self.projection_bytes,
            "matrix_projections": self.matrix_projections,
            "quad_projections": self.quad_projections,
            "body_dispatches": self.body_count,
            "dispatches_with_head": self.op_count,
            "dispatches_per_command_limit": self.group_limit,
        }

    def alloc(self, count):
        offset = self.floats
        self.floats += count
        if self.floats >= 1 << 32:
            raise ValueError("Muse session exceeds 32-bit arena indexing")
        return offset

    def paired_span(self, first, second, encoding):
        """Share a Metal weight binding only within the existing mapping overlap."""
        a, b = self.layout.tensors[first], self.layout.tensors[second]
        if a.encoding != encoding or b.encoding != encoding:
            return None
        start = min(a.span.offset, b.span.offset)
        end = max(a.span.offset + a.span.size, b.span.offset + b.span.size)
        if end-start > min(self.overlap, 0xffffffff):
            return None
        return (start, end-start), a.span.offset-start, b.span.offset-start

    def add_residual(self, branch, x, post, following):
        """Normalize the branch, add the skip and prepare the next sublayer."""
        c = self.layout
        pair = self.paired_span(post, following, "F32")
        if pair:
            span, post_offset, next_offset = pair
            self.add(9, branch, x, c.width, span=span, window=post_offset, kv=next_offset,
                     eps=1e-8, base=c.eps)
        else:
            self.add(6, branch, x, c.width, post, eps=1e-8)
            self.add(5, x, branch, c.width, following, eps=c.eps)

    def add(self, op, src, dst, width, name=None, *, rows=1, extra=0, window=0,
            kv=0, ratio=1, ring=0, eps=0.0, base=0.0, final=False, span=None):
        offset, size, code, stride, grid = 0, 1, 0, 0, 0
        if name:
            w = self.layout.tensors[name]
            code = _CODES[w.encoding]
            stride = row_bytes(w.encoding, width)
            grid = _OFFSETS.get(w.encoding, 0)
            offset, size = w.span.offset, w.span.size
            self.overlap = max(self.overlap, (size + 16383) // 16384 * 16384)
        # The two fused ops use byte offsets relative to one binding.
        # Op 9 uses slots 8 and 9 for post/next norm weights. Op 10
        # keeps the KV width in slot 9 and uses slots 8 and 10 for K/V.
        if span is not None:
            offset, size = span
        # Base grid covers one row per SIMD group, including odd heads.
        # The driver scales y by the selected projection tile.
        kind = 1 if final else 2 if op in (2, 10) else 0
        key = code + 1 if op in (2, 3, 10) else 0
        if not 0 <= key < _DECODE_ATTENTION_KEY:
            raise ValueError("invalid Muse projection format")
        height = 4 if key and rows % 4 == 0 else 1
        if key and width % 256 == 0 and self.pitch % 4 == src % 4 == 0:
            paired = code in (10, 11, 16, 17, 18, 21, 22, 42)
            # IQ1_M loads an aligned ushort4. The additional formats
            # change the lane reduction order, so keep FP32 KV scalar.
            if op == 2 and self.kv_dtype == "f16" and offset % 8 == 0:
                paired |= code in (12, 19, 23, 29)
            if paired and rows % 8 == 0:
                key |= 64
            if (op == 2 and self.batch_size == 64 and self.kv_dtype == "f16"
                    and rows % 32 == 0 and offset % 8 == 0 and paired):
                kind = 3
                self.matrix_projections += 1
        # The key writer and attention consumer must agree on layout.
        # For op 7 the otherwise unused ratio slot is the key vector width.
        if width == _ATTENTION_WIDTH:
            if op == 7 and ring:
                ratio = 4
            if op == 8:
                key, rows, height = _ATTENTION_KEY, rows*4, 4
                if self.kv_dtype == "f16" and window >= _DECODE_ATTENTION_MIN and dst % 4 == 0:
                    kind = 4
        if op == 9 and 256 <= width <= _MAX_STAGED_WIDTH:
            # Eight SIMD groups in one threadgroup per position.
            key, rows, height = _NORM_KEY, 8, 8
        # Byte 27 only changes single-position projection dispatches.
        # A complete group needs four SIMD groups of four output rows.
        quad = op == 2 and bool(key & 64) and rows % 16 == 0
        if quad:
            self.quad_projections += 1
        self.records.extend(struct.pack("<3q4B4x12I4f", offset, size, rows // height, kind, key, height, int(quad),
                                        op, src, dst, width, code, stride, grid, extra,
                                        window, kv, ratio, ring, eps, base,
                                        self.layout.scale, self.layout.cap))

    def setup(self, fd):
        scalar = "float" if self.kv_dtype == "f32" else "half"
        staged_width = min(self.layout.width, _MAX_STAGED_WIDTH)
        source = (DECODE_SOURCE + f"\nusing kv_t = {scalar};\n"
                  + f"#define ATTENTION_KEY {_ATTENTION_KEY}\n"
                  + f"#define DECODE_ATTENTION_KEY {_DECODE_ATTENTION_KEY}\n"
                  + f"#define NORM_KEY {_NORM_KEY}\n#define NORM_WIDTH {staged_width}\n"
                  + _KERNEL).encode("utf8")
        header = struct.pack("<14q", fd, self.file_bytes, self.overlap, self.arena_bytes,
                             len(_TABLES), len(source), self.op_count, self.output*4,
                             self.layout.vocab, self.context, self.batch_size, self.pitch,
                             self.op_count-self.body_count, self.group_limit)
        return header + source + _TABLES + self.records



class MetalMuse:
    """One resident sequence. Use as a context manager within open_pack()."""

    def __init__(self, pack, runner, context, *, timeout=120, batch_size=DEFAULT_BATCH_SIZE,
                 kv_dtype=DEFAULT_KV_DTYPE, budget_bytes=None):
        self.plan = MusePlan(pack, context, batch_size=batch_size, kv_dtype=kv_dtype,
                             budget_bytes=budget_bytes)
        if timeout <= 0:
            raise ValueError("expected a positive device timeout")
        self.timeout = timeout
        # Opt-in per submission. GPU timestamps use Metal's own epoch.
        self.profile_metal = False
        self.last_gpu_intervals = ()
        self.position = 0
        self._history = []
        self._choice = None
        self.reused = 0
        self.last_generation = None
        self.launches = 0
        self.command_buffers = 0
        self.batches = 0
        self.positions = 0
        self.stops = {pack.metadata.get("tokenizer.ggml." + name + "_token_id")
                      for name in ("eos", "eot")}
        fd = pack.sources[0].stream.fileno()
        if os.fstat(fd).st_size != self.plan.file_bytes:
            raise ValueError("Muse file size changed")
        setup = self.plan.setup(fd)
        self._resources = ExitStack()
        self._errors = self._resources.enter_context(tempfile.TemporaryFile())  # noqa: SIM115 - closed with the session
        self._process = None
        try:
            self._process = subprocess.Popen(
                runner if isinstance(runner, (list, tuple)) else [str(runner)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self._errors, pass_fds=(fd,),
            )
            os.set_blocking(self._process.stdin.fileno(), False)
            ready, = struct.unpack("<q", self._exchange(setup, 8))
            if ready != self.plan.op_count:
                raise RuntimeError("unexpected Muse dispatch count")
        except BaseException:
            self.close()
            raise

    def _exchange(self, data, count, cancel=None):
        process = self._process
        if process is None:
            raise ValueError("closed Muse session")
        end = time.monotonic() + self.timeout
        try:
            incoming = process.stdout.fileno()
            outgoing = process.stdin.fileno()
            result = bytearray()
            data = memoryview(data)
            while len(result) < count:
                if cancel is not None and cancel():
                    raise InterruptedError("Muse inference cancelled")
                remaining = end - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Muse device timed out")
                wait = min(remaining, 0.05) if cancel is not None else remaining
                reads, writes, _ = select.select([incoming], [outgoing] if data else [], [], wait)
                if reads:
                    chunk = os.read(incoming, count - len(result))
                    if not chunk:
                        raise BrokenPipeError
                    result.extend(chunk)
                if writes:
                    try:
                        data = data[os.write(outgoing, data[:4096]):]
                    except BlockingIOError:
                        continue
            return result
        except BrokenPipeError as exc:
            process.stdin.close()
            status = process.wait(timeout=5)
            self._errors.seek(0)
            diag = self._errors.read(4096).split(b"\0")[0].decode(errors="replace")
            self.close()
            raise RuntimeError(f"Muse Metal driver exited {status} {diag}") from exc
        except BaseException:
            self.close()
            raise

    def _submit(self, tokens, mode, cancel):
        n = self.plan.layout.vocab
        count = len(tokens)
        ops = self.plan.op_count if mode else self.plan.body_count
        buffers = (ops + self.plan.group_limit - 1) // self.plan.group_limit
        prefix = 16*buffers if self.profile_metal else 0
        command = struct.pack(f"<{count+3}q", count, self.position, mode + (4 if prefix else 0), *tokens)
        reply = self._exchange(command, prefix + 4 * (n+1 if mode == 2 else 1), cancel)
        self.last_gpu_intervals = ()
        if prefix:
            self.last_gpu_intervals = tuple(struct.iter_unpack("<dd", reply[:prefix]))
            reply = reply[prefix:]
        self.position += count
        self.positions += count
        self.batches += 1
        self.launches += ops
        self.command_buffers += buffers
        self._history.extend(tokens)
        if not mode:
            self._choice = None
            if struct.unpack("<I", reply)[0] != self.position:
                self.close()
                raise RuntimeError("invalid prefill acknowledgement")
            return None
        choice, = struct.unpack_from("<I", reply, len(reply)-4)
        if choice >= n:
            self.close()
            raise ArithmeticError("nonfinite Muse logits")
        self._choice = choice
        if mode == 2:
            return choice, list(struct.unpack_from(f"<{n}f", reply))
        return choice

    def reset(self):
        """Start at position zero. Causal masks exclude all stale ring entries."""
        self.position = 0
        self._history.clear()
        self.last_generation = None
        self._choice = None
        self.reused = 0

    def prefill(self, tokens, *, logits=False, project_last=True, cancel=None):
        """Append tokens in chunks. Intermediate chunks never run the output head."""
        if self._process is None:
            raise ValueError("closed Muse session")
        if not tokens or len(tokens) + self.position > self.plan.context:
            raise ValueError("invalid Muse prefill length")
        if any(type(t) is not int or not 0 <= t < self.plan.layout.vocab for t in tokens):
            raise ValueError("invalid Muse token")
        if logits and not project_last:
            raise ValueError("prefill without a projection cannot return logits")
        limit = self.plan.batch_size
        for start in range(0, len(tokens), limit):
            if cancel is not None and cancel():
                raise InterruptedError("Muse inference cancelled")
            chunk = tokens[start:start+limit]
            if project_last and start + len(chunk) == len(tokens):
                return self._submit(chunk, 2 if logits else 1, cancel)
            self._submit(chunk, 0, cancel)

    def step(self, token, *, logits=False, prefill=False, cancel=None):
        if self._process is None:
            raise ValueError("closed Muse session")
        if type(token) is not int or not 0 <= token < self.plan.layout.vocab:
            raise ValueError("invalid Muse token")
        if self.position >= self.plan.context:
            raise ValueError("Muse context exceeded")
        if prefill and logits:
            raise ValueError("prefill skips logits")
        return self._submit([token], 0 if prefill else 2 if logits else 1, cancel)

    def generate(self, tokens, count, cancel=None):
        if (not tokens or type(count) is not int or count <= 0
                or len(tokens) + count > self.plan.context):
            raise ValueError("invalid Muse generation budget")
        if any(type(t) is not int or not 0 <= t < self.plan.layout.vocab for t in tokens):
            raise ValueError("invalid Muse token")
        if self._process is None:
            raise ValueError("closed Muse session")
        if cancel is not None and cancel():
            raise InterruptedError("Muse inference cancelled")
        # A circular local cache cannot rewind after a divergent turn. Only
        # reuse the complete retained prefix, with its last computed choice.
        if self._choice is None or self._history != list(tokens[:self.position]):
            self.reset()
        self.reused = self.position
        self.last_generation = None
        start = time.perf_counter_ns()
        if self.position < len(tokens):
            self.prefill(tokens[self.position:], cancel=cancel)
        first = time.perf_counter_ns()
        result = [self._choice]
        while len(result) < count and result[-1] not in self.stops:
            result.append(self.step(result[-1], cancel=cancel))
        end = time.perf_counter_ns()
        prompt, decode = len(tokens)-self.reused, len(result)-1
        self.last_generation = {
            "prefill_positions": prompt, "decode_positions": decode,
            "prefill_ms": (first-start)/1e6, "decode_ms": (end-first)/1e6,
            "prefill_tokens_per_second": prompt*1e9/(first-start) if prompt and first > start else None,
            "decode_tokens_per_second": decode*1e9/(end-first) if decode and end > first else None,
        }
        return result

    def memory(self):
        """Driver RSS and outstanding Metal allocations. These can overlap."""
        import resource

        request = struct.pack("<3q", 0, self.position, 3)
        current, peak, allocated, high = struct.unpack("<4q", self._exchange(request, 32))
        if min(current, peak, allocated, high) < 0:
            raise RuntimeError("Muse memory counters unavailable")
        return {"host_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "driver_rss_bytes": current, "driver_peak_rss_bytes": peak,
                "metal_allocated_bytes": allocated,
                "metal_peak_observed_bytes": max(high, allocated)}

    def counters(self):
        return {"metal_launches": self.launches, "command_buffers": self.command_buffers,
                "positions": self.positions, "batches": self.batches, "reused": self.reused}

    def close(self):
        process, self._process = self._process, None
        if process is not None:
            process.stdin.close()
            process.stdout.close()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        self._resources.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
