"""Metal kernels for one causal step of the Qwen4-35B-A3B text trunk."""

import re


SOURCE = r"""
#include <metal_stdlib>
using namespace metal;
#define ARGS device const uchar *d [[buffer(0)]], device const uchar *e [[buffer(1)]], \
             device float *a [[buffer(2)]], \
             constant uint *p [[buffer(3)]], uint3 g [[threadgroup_position_in_grid]], \
             uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
             uint3 tid [[thread_position_in_grid]]

inline float sigmoid(float x) { return 1.f / (1.f + exp(-x)); }
inline float fp16(device const uchar *b) { return float(*reinterpret_cast<device const half *>(b)); }
inline float bfloat(device const uchar *b) {
    return as_type<float>(uint(*reinterpret_cast<device const ushort *>(b)) << 16);
}
inline float q8(device const uchar *b, uint j) {
    b += (j / 32) * 34;
    return fp16(b) * float(as_type<char>(b[2+j%32]));
}
inline float q8_dot(device const uchar *b, device const float *x, uint n, uint lane) {
    float v = 0;
    for (uint j = lane*4; j < n; j += 128) {
        auto block = b + (j/32)*34;
        float4 w = float4(*reinterpret_cast<device const packed_char4 *>(block + 2+j%32));
        v += fp16(block) * dot(w, *reinterpret_cast<device const float4 *>(x+j));
    }
    return simd_sum(v);
}
inline float q6_dot(device const uchar *b, device const float *x, uint n, uint lane) {
    float v = 0;
    for (uint j = 0; j < n; j += 256, b += 210) {
        float s = 0;
        for (uint h = 0; h < 2; ++h) {
            uint high = b[128+h*32+lane];
            for (uint k = 0; k < 4; ++k) {
                uint t = h*128+k*32+lane;
                uint lo = b[h*64+(k%2)*32+lane] >> ((k/2)*4);
                int q = int((lo & 15) | (((high >> (2*k)) & 3) << 4)) - 32;
                s += float(q * int(as_type<char>(b[192+t/16]))) * x[j+t];
            }
        }
        v += fp16(b+208)*s;
    }
    return simd_sum(v);
}

// One SIMD group per row. p[7] selects the quantization independently of
// expert routing. Shared and routed projections have disjoint outputs.
kernel void project(ARGS) {
    uint r = g.x*4+sg, n = p[3], rows = p[4];
    uint bank = p[5] ? uint(a[p[5]+g.y]) : 0;
    auto x = a+p[1]+g.y*p[6];
    auto b = (p[8] ? e : d)+ulong(p[0])*4;
    if (p[8]) bank = g.y;
    uint row = r+bank*rows;
    float sum = 0;
    if (p[7] == 0) {
        sum = q8_dot(b+row*(n/32*34), x, n, lane);
    } else if (p[7] == 1) {
        sum = q6_dot(b+row*(n/256*210), x, n, lane);
    } else {
        auto w = reinterpret_cast<device const float *>(b)+row*n;
        for (uint j = lane; j < n; j += 32) sum += w[j]*x[j];
        sum = simd_sum(sum);
    }
    if (!lane) a[p[2]+g.y*rows+r] = sum;
}

kernel void embedding(ARGS) {
    a[p[1]+tid.x] = q8(d+ulong(p[0])*4+p[2]*2176, tid.x%2048);
}

kernel void unpack_ple(ARGS) {
    a[p[1]+tid.x] = q8(reinterpret_cast<device const uchar *>(a+p[0]), tid.x);
}

inline float norm_scale(device const float *x, uint n, uint lane, bool l2) {
    float s = 0;
    for (uint j = lane; j < n; j += 32) s += x[j]*x[j];
    s = simd_sum(s);
    return rsqrt((l2 ? s : s/float(n)) + 1.e-6f);
}

kernel void group_norm(ARGS) {
    uint n = p[3];
    auto x = a+p[1]+g.x*n;
    auto w = reinterpret_cast<device const float *>(d)+p[0]+g.x*n;
    float s = norm_scale(x,n,lane,false);
    for (uint j = lane; j < n; j += 32) a[p[2]+g.x*n+j] = x[j]*s*w[j];
}

kernel void hc_reduce(ARGS) {
    float x = a[p[0]+tid.x]*0.25f;
    a[p[0]+tid.x] = x*sigmoid(x);
}

kernel void hc_mix(ARGS) {
    float x = 0;
    for (uint j = tid.x; j < 8192; j += 2048) x += a[p[0]+j]*sigmoid(a[p[1]+j]);
    a[p[2]+tid.x] = x*0.25f;
}

kernel void hc_scatter(ARGS) {
    a[p[0]+tid.x] += 2.f*sigmoid(a[p[1]+tid.x/2048]*0.25f)*a[p[2]+tid.x%2048];
}

kernel void ple_gate(ARGS) {
    float s = 0;
    for (uint j = lane; j < 2048; j += 32) {
        uint t = g.x*2048+j;
        s += a[p[0]+t]*a[p[1]+t];
    }
    s = simd_sum(s)*rsqrt(2048.f);
    float gate = sigmoid(sign(s)*sqrt(max(abs(s),1.e-6f)));
    for (uint j = lane; j < 2048; j += 32) a[p[3]+g.x*2048+j] = a[p[2]+j]*gate;
}

// The ordinary causal convolution and the PLE convolution have separate
// ring histories. Read all taps before overwriting the oldest sample.
kernel void temporal(ARGS) {
    uint pos = p[4], dilation = p[5], span = dilation*3;
    float x = a[p[1]+tid.x], v = 0;
    for (uint j = 0; j < 4; ++j) {
        uint age = (3-j)*dilation;
        uint tap = tid.x*4+j;
        float w = dilation==1 ? reinterpret_cast<device const float *>(d)[p[0]+tap]
                               : bfloat(d+ulong(p[0])*4+tap*2);
        if (pos >= age) v += w*(age ? a[p[3]+((pos-age)%span)*8192+tid.x] : x);
    }
    a[p[3]+(pos%span)*8192+tid.x] = x;
    float y = v*sigmoid(v);
    if (dilation==1) a[p[2]+tid.x] = y;
    else a[p[2]+tid.x] += y + a[p[6]+tid.x];
}

kernel void delta_inputs(ARGS) {
    auto w = reinterpret_cast<device const float *>(d);
    uint h = g.x;
    auto x = a+p[0]+h*128;
    float s = norm_scale(x,128,lane,true);
    for (uint j = lane; j < 128; j += 32) x[j] *= s;
    if (!lane) {
        auto ba = a+p[1];
        float u = ba[32+h]+w[p[2]+h];
        ba[32+h] = exp(w[p[3]+h]*(max(u,0.f)+log(1.f+exp(-abs(u)))));
        ba[h] = sigmoid(ba[h]);
    }
}

// Each SIMD group owns one value channel and all its key coefficients.
kernel void delta_step(ARGS) {
    uint row = g.x*4+sg, h = row/128;
    auto q = a+p[0]+(h%16)*128;
    auto k = q+2048;
    auto state = a+p[1]+row*128;
    auto ba = a+p[2]+h;
    float4 old, key, query;
    for (uint j = 0; j < 4; ++j) {
        uint c = j*32+lane;
        old[j] = p[4] ? state[c]*ba[32] : 0.f;
        key[j] = k[c];
        query[j] = q[c];
    }
    float correction = ba[0]*(a[p[0]+4096+row]-simd_sum(dot(old,key)));
    float4 updated = old+correction*key;
    for (uint j = 0; j < 4; ++j) state[j*32+lane] = updated[j];
    float v = simd_sum(dot(updated,query))*rsqrt(128.f);
    if (!lane) a[p[3]+row] = v;
}

kernel void delta_out(ARGS) {
    auto x = a+p[0]+g.x*128;
    auto w = reinterpret_cast<device const float *>(d)+p[1];
    float s = norm_scale(x,128,lane,false);
    for (uint j = lane; j < 128; j += 32) x[j] *= s*w[j]*sigmoid(a[p[2]+g.x*128+j]);
}

kernel void rope(ARGS) {
    auto x = a+p[0]+g.x*p[3];
    auto w = reinterpret_cast<device const float *>(d)+p[1];
    auto y = a+p[2]+g.x*256;
    float s = norm_scale(x,256,lane,false);
    float angle = float(p[4])*pow(1.e7f,-float(lane)/32.f);
    float lo = x[lane]*w[lane]*s, hi = x[lane+32]*w[lane+32]*s;
    y[lane] = lo*cos(angle)-hi*sin(angle);
    y[lane+32] = hi*cos(angle)+lo*sin(angle);
    for (uint j = 64+lane; j < 256; j += 32) y[j] = x[j]*w[j]*s;
}

// Until the 2048-token selection limit every visible block is attended.
// An online softmax needs no score matrix or staging buffer.
kernel void attend(ARGS) {
    auto q = a+p[0]+g.x*256;
    auto kv = a+p[1]+(g.x/8)*256;
    float sum = 0.f, peak = -INFINITY;
    float acc[8] = {};
    for (uint t = 0; t <= p[2]; ++t, kv += 1024) {
        float score = 0;
        for (uint j = lane; j < 256; j += 32) score += q[j]*kv[j];
        score = simd_sum(score)/16.f;
        float next = max(peak,score);
        float old = exp(peak-next), weight = exp(score-next);
        sum = sum*old+weight;
        peak = next;
        for (uint j = 0; j < 8; ++j) acc[j] = acc[j]*old+weight*kv[512+j*32+lane];
    }
    for (uint j = 0; j < 8; ++j) {
        uint c = j*32+lane;
        a[p[3]+g.x*256+c] = (acc[j]/sum)*sigmoid(a[p[4]+g.x*512+256+c]);
    }
}

kernel void choose(ARGS) {
    auto shared = reinterpret_cast<device const float *>(d)+p[3];
    float gate = 0;
    for (uint j = lane; j < 2048; j += 32) gate += shared[j]*a[p[4]+j];
    gate = simd_sum(gate);
    auto scores = a+p[0];
    float best[8];
    uint ids[8];
    for (uint j = 0; j < 8; ++j) {
        best[j] = scores[j*32+lane];
        ids[j] = j*32+lane;
    }
    float first = 0, sum = 0;
    for (uint k = 0; k < 8; ++k) {
        uint index = 0;
        for (uint j = 1; j < 8; ++j) if (best[j] > best[index]) index = j;
        float v = simd_max(best[index]);
        uint id = simd_min(best[index] == v ? ids[index] : 256u);
        if (ids[index] == id) best[index] = -INFINITY;
        if (!k) first = v;
        float weight = exp(v-first);
        sum += weight;
        if (!lane) {
            a[p[1]+k] = float(min(id,255u));
            a[p[2]+k] = weight;
        }
    }
    if (!lane) {
        for (uint k = 0; k < 8; ++k) a[p[2]+k] /= sum;
        a[p[2]+8] = sigmoid(gate);
    }
}

kernel void swiglu(ARGS) {
    float x = a[p[0]+tid.x];
    a[p[0]+tid.x] = x*sigmoid(x)*a[p[1]+tid.x];
}

kernel void merge_experts(ARGS) {
    float x = 0;
    for (uint j = 0; j < 9; ++j) x += a[p[0]+j]*a[p[1]+j*2048+tid.x];
    a[p[2]+tid.x] = x;
}

kernel void greedy(ARGS) {
    float best = -INFINITY;
    uint index = 0;
    bool invalid = false;
    for (uint j = lane; j < p[1]; j += 32) {
        float x = a[p[0]+j];
        invalid |= !isfinite(x);
        if (x > best) { best = x; index = j; }
    }
    float v = simd_max(best);
    uint id = simd_min(best == v ? index : p[1]);
    bool bad = simd_any(invalid);
    if (!lane) a[p[2]] = bad ? -1.f : float(id);
}
"""

NAMES = tuple(re.findall(r"kernel void (\w+)\(", SOURCE))
