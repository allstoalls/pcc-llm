"""Metal kernels for causal tiles of the Qwen4-35B-A3B text trunk."""

import re


SOURCE = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#define ARGS device const uchar *d [[buffer(0)]], device const uchar *e [[buffer(1)]], \
             device float *arena [[buffer(2)]], \
             constant uint *p [[buffer(3)]], uint3 g [[threadgroup_position_in_grid]], \
             uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
             uint3 tid [[thread_position_in_grid]]

// Independent activations are strided by token. Persistent state,
// upload records and selected expert IDs use absolute arena offsets.
#define ROW device float *a = arena + p[18] + g.z*p[19]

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

// Decode dense Q8 rows in pairs. Both dot products reuse each input
// vector, with identical lane assignment and accumulation to project_tile.
kernel void project_pair(ARGS) {
    ROW;
    uint row = (g.x*4+sg)*2, n = p[3];
    if (row >= p[4]) return;
    auto b = d+ulong(p[0])*4+row*(n/32*34);
    auto x = reinterpret_cast<device const float4 *>(a+p[1]);
    float2 sums = 0;
    for (uint j=lane; j<n/4; j+=32) {
        float4 v = x[j];
        #pragma unroll
        for (uint k=0; k<2; ++k) {
            auto block = b+(k*(n/32)+j/8)*34;
            auto w = reinterpret_cast<device const packed_char4 *>(block+2);
            sums[k] += fp16(block)*dot(float4(w[j%8]),v);
        }
    }
    sums = simd_sum(sums);
    if (!lane) {
        a[p[2]+row] = sums.x;
        a[p[2]+row+1] = sums.y;
    }
}

// One SIMD group per row. p[7] selects the quantization independently of
// expert routing. Shared and routed projections have disjoint outputs.
kernel void project(ARGS) {
    ROW;
    uint r = g.x*4+sg, n = p[3], rows = p[4];
    uint bank = p[5] ? uint(arena[p[5]+g.z*8+g.y]) : 0;
    auto x = a+p[1]+g.y*p[6];
    auto b = (p[8] ? e+ulong(bank)*p[8] : d)+ulong(p[0])*4;
    if (p[8]) bank = 0;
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

// Four positions and two rows per SIMD group. Preserve the scalar
// projection's lane assignment and accumulation order, including tails.
kernel void project_tile(ARGS) {
    uint row = (g.x*4+sg)*2, n = p[3], start = g.z*4;
    if (row >= p[5]) return;
    auto b = d+ulong(p[0])*4+row*(n/32*34);
    float sums[4][2] = {};
    for (uint j = lane*4; j < n; j += 128) {
        float4 w[2];
        float scale[2];
        #pragma unroll
        for (uint k=0; k<2; ++k) {
            auto block = b+(k*(n/32)+j/32)*34;
            w[k] = float4(*reinterpret_cast<device const packed_char4 *>(block+2+j%32));
            scale[k] = fp16(block);
        }
        #pragma unroll
        for (uint t=0; t<4; ++t) {
            if (start+t >= p[4]) continue;
            auto x = arena+(start+t)*p[19]+p[1]+j;
            float4 v = *reinterpret_cast<device const float4 *>(x);
            #pragma unroll
            for (uint k=0; k<2; ++k) sums[t][k] += scale[k]*dot(w[k],v);
        }
    }
    #pragma unroll
    for (uint t=0; t<4; ++t) {
        if (start+t >= p[4]) continue;
        #pragma unroll
        for (uint k=0; k<2; ++k) {
            float v = simd_sum(sums[t][k]);
            if (!lane) arena[(start+t)*p[19]+p[2]+row+k] = v;
        }
    }
}

// Decode each 32x32 weight panel once for a block of 32 positions.
// The four SIMD groups cover 16x16 quadrants. Mask only the last
// rows of the prompt. The caller checks the matrix width and height.
kernel void project_matrix(ARGS) {
    uint r = 32*g.x, t = 32*g.z;
    uint id = sg*32+lane, n = p[3];
    auto b = d+ulong(p[0])*4+ulong(r+id/4)*(n/32*34);
    uint base = t+id/4, col = id%4*8;
    threadgroup float4 strip[512];
    auto panel = reinterpret_cast<threadgroup float *>(strip);
    simdgroup_float8x8 sums[4];
    for (uint i=0; i<4; ++i) sums[i] = make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint j=0; j<n; j+=32, b+=34) {
        auto w = reinterpret_cast<device const packed_char4 *>(b+2+col);
        float scale = fp16(b);
        uint u = id*2;
        strip[u] = float4(w[0])*scale;
        strip[u+1] = float4(w[1])*scale;
        auto x = reinterpret_cast<device const float4 *>(arena+p[1]+min(base,p[4]-1)*p[19]+j+col);
        strip[256+u] = x[0];
        strip[257+u] = x[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k=0; k<32; k+=8) {
            simdgroup_float8x8 left[2], right[2];
            #pragma unroll
            for (uint y=0; y<2; ++y) {
                simdgroup_load(left[y],panel+1024+(sg/2*16+y*8)*32+k,32);
                simdgroup_load(right[y],panel+(sg%2*16+y*8)*32+k,32,ulong2(0),true);
            }
            #pragma unroll
            for (uint z=0; z<4; ++z)
                simdgroup_multiply_accumulate(sums[z],left[z/2],right[z%2],sums[z]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint z=0; z<4; ++z)
        simdgroup_store(sums[z],panel+(sg/2*16+z/2*8)*32+sg%2*16+z%2*8,32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (base < p[4]) {
        auto dst = reinterpret_cast<device float4 *>(arena+p[2]+base*p[19]+r+col);
        dst[0] = strip[id*2];
        dst[1] = strip[id*2+1];
    }
}

kernel void embedding(ARGS) {
    ROW;
    uint token = as_type<uint>(arena[p[2]+g.z*545]);
    uint image = p[3]+g.z*2052;
    a[p[1]+tid.x] = p[3] && arena[image+3] ? arena[image+4+tid.x%2048]
                                             : q8(d+ulong(p[0])*4+token*2176, tid.x%2048);
}

kernel void unpack_ple(ARGS) {
    ROW;
    a[p[1]+tid.x] = q8(reinterpret_cast<device const uchar *>(arena+p[0]+g.z*545+1), tid.x);
}

inline float norm_scale(device const float *x, uint n, uint lane, bool l2) {
    float s = 0;
    for (uint j = lane; j < n; j += 32) s += x[j]*x[j];
    s = simd_sum(s);
    return rsqrt((l2 ? s : s/float(n)) + 1.e-6f);
}

kernel void group_norm(ARGS) {
    ROW;
    uint n = p[3];
    auto x = a+p[1]+g.x*n;
    auto w = reinterpret_cast<device const float *>(d)+p[0]+g.x*n;
    float s = norm_scale(x,n,lane,false);
    for (uint j = lane; j < n; j += 32) a[p[2]+g.x*n+j] = x[j]*s*w[j];
}

kernel void hc_reduce(ARGS) {
    ROW;
    float x = a[p[0]+tid.x]*0.25f;
    a[p[0]+tid.x] = x*sigmoid(x);
}

kernel void hc_mix(ARGS) {
    ROW;
    float x = 0;
    for (uint j = tid.x; j < 8192; j += 2048) x += a[p[0]+j]*sigmoid(a[p[1]+j]);
    a[p[2]+tid.x] = x*0.25f;
}

kernel void hc_scatter(ARGS) {
    ROW;
    a[p[0]+tid.x] += 2.f*sigmoid(a[p[1]+tid.x/2048]*0.25f)*a[p[2]+tid.x%2048];
}

kernel void ple_gate(ARGS) {
    ROW;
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
    uint dilation = p[5], span = dilation*3;
    float weights[4];
    for (uint j=0; j<4; ++j) {
        uint tap = tid.x*4+j;
        weights[j] = dilation==1 ? reinterpret_cast<device const float *>(d)[p[0]+tap]
                                  : bfloat(d+ulong(p[0])*4+tap*2);
    }
    for (uint t=0; t<p[7]; ++t) {
        auto a = arena+t*p[19];
        uint pos = uint(arena[p[4]])+t;
        float x = a[p[1]+tid.x], v = 0;
        for (uint j=0; j<4; ++j) {
            uint age = (3-j)*dilation;
            if (pos >= age) v += weights[j]*(age ? arena[p[3]+((pos-age)%span)*8192+tid.x] : x);
        }
        arena[p[3]+(pos%span)*8192+tid.x] = x;
        float y = v*sigmoid(v);
        if (dilation==1) a[p[2]+tid.x] = y;
        else a[p[2]+tid.x] += y + a[p[6]+tid.x];
    }
}

kernel void delta_inputs(ARGS) {
    ROW;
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
    auto state = arena+p[1]+row*128;
    float4 last = 0;
    if (arena[p[4]] > 0.f) {
        for (uint j=0; j<4; ++j) last[j] = state[j*32+lane];
    }
    for (uint t=0; t<p[5]; ++t) {
        auto a = arena+t*p[19];
        auto q = a+p[0]+(p[6] ? h/2 : h%16)*128;
        auto k = q+2048;
        auto ba = a+p[2]+h;
        float4 key, query;
        for (uint j=0; j<4; ++j) {
            key[j] = k[j*32+lane];
            query[j] = q[j*32+lane];
        }
        float4 old = last*ba[32];
        float correction = ba[0]*(a[p[0]+4096+row]-simd_sum(dot(old,key)));
        last = old+correction*key;
        float v = simd_sum(dot(last,query))*rsqrt(128.f);
        if (!lane) a[p[3]+row] = v;
    }
    for (uint j=0; j<4; ++j) state[j*32+lane] = last[j];
}

kernel void delta_out(ARGS) {
    ROW;
    auto x = a+p[0]+g.x*128;
    auto w = reinterpret_cast<device const float *>(d)+p[1];
    float s = norm_scale(x,128,lane,false);
    for (uint j = lane; j < 128; j += 32) x[j] *= s*w[j]*sigmoid(a[p[2]+g.x*128+j]);
}

kernel void rope(ARGS) {
    ROW;
    auto x = a+p[0]+g.x*p[3];
    auto w = reinterpret_cast<device const float *>(d)+p[1];
    uint pos = uint(arena[p[4]])+g.z;
    bool key = p[3]==256;
    auto y = (key ? arena+pos*1024 : a)+p[2]+g.x*256;
    if (key) {
        for (uint j = lane; j < 256; j += 32) y[512+j] = x[512+j];
    }
    float s = norm_scale(x,256,lane,false);
    // The cache uses physical positions. Image RoPE interleaves the
    // temporal, height and width axes for 11, 11 and 10 pairs.
    float coordinate = p[5] ? arena[p[5]+g.z*2052+lane%3] : float(pos);
    float angle = coordinate*pow(1.e7f,-float(lane)/32.f);
    float lo = x[lane]*w[lane]*s, hi = x[lane+32]*w[lane+32]*s;
    y[lane] = lo*cos(angle)-hi*sin(angle);
    y[lane+32] = hi*cos(angle)+lo*sin(angle);
    for (uint j = 64+lane; j < 256; j += 32) y[j] = x[j]*w[j]*s;
}

// The Qwen4 indexer pools four unnormalized keys before RMS and RoPE.
// Keep the first member's multimodal coordinates even across tile boundaries.
kernel void index_project(ARGS) {
    ROW;
    uint pos=uint(arena[p[3]])+g.z, r=g.x*4+sg;
    bool key=p[4]!=0;
    if(!key && pos<2051) return;
    if(key && r==0 && lane<3)
        arena[p[5]+pos*3+lane]=p[6] ? arena[p[6]+g.z*2052+lane] : float(pos);
    auto w=d+4*p[0]+r*4096;
    float s=0;
    for(uint j=lane;j<2048;j+=32) s+=a[p[1]+j]*bfloat(w+j*2);
    s=simd_sum(s);
    if(!lane) {
        if(key) arena[p[2]+pos*128+r]=s;
        else a[p[2]+r]=s;
    }
}

kernel void index_rope(ARGS) {
    ROW;
    uint pos=uint(arena[p[2]])+g.z;
    bool key=p[3]!=0;
    if(key ? pos%4!=3 : pos<2051) return;
    uint first=key ? pos-3 : pos;
    auto x=key ? arena+p[0]+first*128 : a+p[0]+g.x*128;
    auto w=reinterpret_cast<device const float *>(d)+p[1];
    float v[4], sum=0;
    for(uint i=0;i<4;i++) {
        uint j=i*32+lane;
        float value=x[j];
        if(key) value=(value+x[j+128]+x[j+256]+x[j+384])*.25f;
        sum+=value*value;
        v[i]=value*w[j];
    }
    float s=rsqrt(simd_sum(sum)/128.f+1.e-6f);
    float angle=arena[p[4]+first*3+lane%3]*pow(1.e7f,-float(lane)/32.f);
    float lo=v[0]*s, hi=v[1]*s;
    x[lane]=lo*cos(angle)-hi*sin(angle);
    x[lane+32]=hi*cos(angle)+lo*sin(angle);
    x[lane+64]=v[2]*s;
    x[lane+96]=v[3]*s;
}

kernel void index_scores(ARGS) {
    ROW;
    uint blocks=(uint(arena[p[2]])+g.z+1)/4;
    if(blocks<=512 || g.x>=blocks) return;
    auto k=arena+p[1]+g.x*512;
    float score=0;
    for(uint h=0;h<4;h++) {
        float dot=0;
        for(uint j=lane;j<128;j+=32) dot+=a[p[0]+128*h+j]*k[j];
        score+=max(simd_sum(dot),0.f)*rsqrt(128.f);
    }
    if(!lane) arena[p[3]+g.z*p[4]+g.x]=score;
}

// Sort only completed blocks. Use the earlier block to break ties, then
// restore chronological order with an in-place membership mask.
kernel void index_select(ARGS) {
    uint blocks=(uint(arena[p[1]])+g.z+1)/4;
    if(blocks<=512) return;
    threadgroup float scores[2048];
    threadgroup uint ids[2048];
    uint size=blocks<=1024 ? 1024 : 2048, id=sg*32+lane;
    auto mask=arena+p[0]+g.z*p[2];
    for(uint i=id;i<size;i+=256) {
        scores[i]=i<blocks ? mask[i] : -INFINITY;
        ids[i]=i;
    }
    for(uint width=2;width<=size;width*=2) {
        for(uint step=width/2;step;step/=2) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint pair=id;pair<size/2;pair+=256) {
                uint i=pair*2-(pair%step), j=i+step;
                float x=scores[i], y=scores[j];
                uint a=ids[i], b=ids[j];
                if((x<y || (x==y && a>b)) != ((i&width)!=0)) {
                    scores[i]=y; scores[j]=x;
                    ids[i]=b; ids[j]=a;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=id;i<blocks;i+=256) mask[ids[i]]=float(i<512);
}


// Keep the unfinished tail visible. The mask stores complete blocks only.
kernel void attend(ARGS) {
    ROW;
    auto q = a+p[0]+g.x*256;
    uint channels = p[5] ? 1024 : 512;
    auto kv = arena+p[1]+(g.x/(4096/channels))*256;
    float sum = 0.f, peak = -INFINITY;
    float acc[8] = {};
    uint visible=uint(arena[p[2]])+g.z+1;
    auto keep=arena+p[6]+g.z*p[7];
    for (uint t = 0; t < visible; ++t, kv += 2*channels) {
        if(p[6] && visible>=2052 && t/4<visible/4 && !keep[t/4]) continue;
        float score = 0;
        for (uint j = lane; j < 256; j += 32) score += q[j]*kv[j];
        score = simd_sum(score)/16.f;
        float next = max(peak,score);
        float old = exp(peak-next), weight = exp(score-next);
        sum = sum*old+weight;
        peak = next;
        for (uint j = 0; j < 8; ++j) acc[j] = acc[j]*old+weight*kv[channels+j*32+lane];
    }
    for (uint j = 0; j < 8; ++j) {
        uint c = j*32+lane;
        a[p[3]+g.x*256+c] = (acc[j]/sum)*sigmoid(a[p[4]+g.x*512+256+c]);
    }
}

kernel void choose(ARGS) {
    ROW;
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
            arena[p[1]+g.z*8+k] = float(min(id,255u));
            a[p[2]+k] = weight;
        }
    }
    if (!lane) {
        for (uint k = 0; k < 8; ++k) a[p[2]+k] /= sum;
        a[p[2]+8] = sigmoid(gate);
    }
}

kernel void swiglu(ARGS) {
    ROW;
    float x = a[p[0]+tid.x];
    a[p[0]+tid.x] = x*sigmoid(x)*a[p[1]+tid.x];
}

kernel void merge_experts(ARGS) {
    ROW;
    float x = 0;
    for (uint j = 0; j < 9; ++j) x += a[p[0]+j]*a[p[1]+j*2048+tid.x];
    a[p[2]+tid.x] = x;
}

// Reduce 256 logits per group and then the resulting indices. A bad
// value anywhere propagates to the host. Ties keep the lower token ID.
kernel void greedy(ARGS) {
    uint first = g.x*256;
    float best = -INFINITY;
    uint index = 0;
    bool bad = false;
    for (uint j=first+lane; j<min(first+256,p[1]); j+=32) {
        float x = arena[p[0]+j];
        bad |= !isfinite(x);
        if (x > best) { best = x; index = j; }
    }
    float peak = simd_max(best);
    uint id = simd_min(best == peak ? index : p[1]);
    bad = simd_any(bad);
    if (!lane) arena[p[2]+g.x] = bad ? -1.f : float(id);
}

kernel void greedy_final(ARGS) {
    float best = -INFINITY;
    uint index = 0;
    bool bad = false;
    for (uint j=lane; j<p[1]; j+=32) {
        float id = arena[p[2]+j];
        if (id < 0) { bad = true; continue; }
        float x = arena[p[0]+uint(id)];
        if (x > best) { best = x; index = uint(id); }
    }
    float peak = simd_max(best);
    uint id = simd_min(best == peak ? index : ~0u);
    bad = simd_any(bad);
    if (!lane) arena[p[3]] = bad ? -1.f : float(id);
}
"""

NAMES = tuple(re.findall(r"kernel void (\w+)\(", SOURCE))
