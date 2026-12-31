"""Flash 1214 Metal kernels for resident and SSD-backed tensors."""

from .iq_tables import GRIDS
from .trellis import TQ2, TQ25


def source(*, fused_ffn=False):
    def table(name, values):
        return "constant float " + name + "[] = {" + ",".join(f"{x}f" for x in values) + "};\n"

    return (table("up_grid", TQ2) + table("down_grid", TQ25)
            + "constant unsigned char iq[] = {" + ",".join(map(str, GRIDS["IQ2_XXS"])) + "};\n"
            + (FUSED_KERNELS if fused_ffn else KERNELS))


_COMMON = r"""
#include <metal_stdlib>
using namespace metal;
#define ARGS device const uchar *D [[buffer(0)]], device const uchar *E [[buffer(1)]], \
             device float *a [[buffer(2)]], constant uint *p [[buffer(3)]], \
             uint3 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], \
             uint sg [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]]

inline float bf(float x) {
    uint u = as_type<uint>(x);
    return as_type<float>((u+32767u+((u>>16)&1)) & 0xffff0000u);
}
inline float half_at(device const uchar *b) {
    return float(*reinterpret_cast<device const half *>(b));
}
inline uint word(device const uchar *b) {
    auto h = reinterpret_cast<device const ushort *>(b);
    return uint(h[0]) | (uint(h[1])<<16);
}
inline float swiglu(float gate, float up) {
    gate = min(gate,10.0f);
    return (gate/(1+exp(-gate)))*clamp(up,-10.f,10.f);
}

// One lane consumes eight weights. History starts at the 16-symbol boundary,
// including the two symbols before the second lane's first weight.
struct Eight {
    float4 lo, hi;
    float scale;
};
inline float product(Eight w, float4 x, float4 y) {
    return w.scale*(dot(w.lo,x)+dot(w.hi,y));
}
inline Eight up_block(device const uchar *b, uint lane) {
    float d = half_at(b);
    float4 u, v;
    if (d < 0) {
        uint code = word(b+2+4*(lane/2));
        #pragma unroll
        for (uint j=0; j<8; ++j) {
            uint i = (lane%2)*8+j;
            uint k = i==0 ? code & 3u : 4u+(i==1 ? (code&15)<<2 : (code>>(2*i-4))&63);
            if (j<4) u[j] = up_grid[k]; else v[j-4] = up_grid[k];
        }
        d = -d;
    } else {
        auto block = b+2+8*(lane/4);
        uint bits = word(block+4);
        uint sign = (bits>>(7*(lane%4)))&127;
        sign |= (popcount(sign)&1u)<<7;
        d *= (float(bits>>28)+.5f)*.25f;
        uint index = 8*block[lane%4];
        #pragma unroll
        for (uint j=0; j<4; ++j) {
            u[j] = float(iq[index+j])*((sign>>j)&1 ? -1 : 1);
            v[j] = float(iq[index+4+j])*((sign>>(4+j))&1 ? -1 : 1);
        }
    }
    return {u,v,d};
}
inline Eight down_block(device const uchar *b, uint lane) {
    uint group = lane/2;
    float d = half_at(b+80);
    float4 u,v;
    if (d < 0) {
        auto q = b+5*group+2*(lane&1);
        uint code = uint(q[0]) | (uint(q[1])<<8) | (uint(q[2])<<16);
        // Align each lane to the first 5-bit window. Symbol zero has
        // no predecessor, while symbol eight needs three earlier bits.
        uint bits = (lane&1) ? code>>1 : code<<3;
        u=float4(down_grid[(lane&1) ? 36+(bits&31) : code&3],
                 down_grid[4+((bits>>3)&31)],
                 down_grid[36+((bits>>5)&31)],
                 down_grid[4+((bits>>8)&31)]);
        v=float4(down_grid[36+((bits>>10)&31)],
                 down_grid[4+((bits>>13)&31)],
                 down_grid[36+((bits>>15)&31)],
                 down_grid[4+((bits>>18)&31)]);
        return {u,v,-half_at(b+80+2*(group/8))};
    }
    auto q = reinterpret_cast<device const uchar4 *>(b+16+32*(group/8)+8*(lane%4));
    uint shift = 2*((group/2)%4);
    float m = half_at(b+82)*float(b[group]>>4);
    d *= float(b[group]&15);
    u = d*float4((uint4(q[0])>>shift)&3u)-m;
    v = d*float4((uint4(q[1])>>shift)&3u)-m;
    return {u,v,1.f};
}

// Prefill jobs pack up to four routes to the same expert. Padded lanes
// have no destination. Each row is reduced independently in decode order.
template <uint N>
inline void expert_rows(device const uchar *E, device float *a, constant uint *p,
                        uint3 g, uint sg, uint lane, bool down) {
    uint row=4*g.x+sg;
    auto jobs=a+p[down ? 3 : 4]+N*g.y;
    uint first=uint(jobs[0]);
    auto base=E+ulong(a[p[0]+first])*9953280ul;
    auto w=down ? base+6082560+row*756 : base+row*1320;
    float sums[N]={0}, up[N]={0};
    for (uint i=0;i<(down ? 9u : 20u);i++) {
        Eight left=down ? down_block(w+84*i,lane) : up_block(w+66*i,lane);
        Eight right;
        if (!down) right=up_block(w+3041280+66*i,lane);
        #pragma unroll
        for(uint t=0;t<N;t++) {
            if (jobs[t]<0) continue;
            uint slot=uint(jobs[t]);
            auto in=reinterpret_cast<device const float4 *>(a+p[1]+(down ? slot*2304 : (slot/6)*5120));
            float4 x=in[64*i+2*lane], y=in[64*i+2*lane+1];
            sums[t]+=product(left,x,y);
            if (!down) up[t]+=product(right,x,y);
        }
    }
    #pragma unroll
    for (uint t=0;t<N;t++) {
        float value=simd_sum(sums[t]);
        float other=simd_sum(up[t]);
        if (!lane && jobs[t]>=0) {
            uint slot=uint(jobs[t]);
            if (down) a[p[2]+slot*5120+row]=value;
            else a[p[2]+slot*2304+row]=swiglu(value,other)*a[p[3]+slot];
        }
    }
}
"""

_SEPARATE = r"""// Normalization has already rounded every component to BF16. Retain
// the high words in the retired shared gate/up workspace. This is a
// storage change only. Per-lane products still accumulate in float.
kernel void pack_input(ARGS) {
    uint i=g.y*5120+256*g.x+tid;
    reinterpret_cast<device ushort *>(a+p[1])[i]=ushort(as_type<uint>(a[p[0]+i])>>16);
}
template <uint N>
inline void packed_gate_up(device const uchar *E, device float *a, constant uint *p,
                           uint3 g, uint sg, uint lane) {
    uint row=4*g.x+sg;
    auto jobs=a+p[4]+N*g.y;
    auto w=E+ulong(a[p[0]+uint(jobs[0])])*9953280ul+row*1320;
    auto src=reinterpret_cast<device const ushort4 *>(a+p[1]);
    uint offsets[N];
    #pragma unroll
    for(uint t=0;t<N;t++) offsets[t]=(uint(max(jobs[t],0.f))/6)*1280+2*lane;
    float2 pair[N]={};
    for(uint i=0;i<20;i++) {
        Eight l=up_block(w+66*i,lane),r=up_block(w+3041280+66*i,lane);
        #pragma unroll
        for(uint t=0;t<N;t++) {
            uint at=offsets[t]+64*i;
            float4 x=as_type<float4>(uint4(src[at])<<16);
            float4 y=as_type<float4>(uint4(src[at+1])<<16);
            pair[t]+=float2(product(l,x,y),product(r,x,y));
        }
    }
    #pragma unroll
    for(uint t=0;t<N;t++) {
        float2 both=simd_sum(pair[t]);
        if(!lane && jobs[t]>=0) {
            uint slot=uint(jobs[t]);
            a[p[2]+slot*2304+row]=swiglu(both.x,both.y)*a[p[3]+slot];
        }
    }
}
kernel void wide_up(ARGS) { packed_gate_up<16>(E,a,p,g,sg,lane); }
kernel void half_strip_up(ARGS) { packed_gate_up<8>(E,a,p,g,sg,lane); }
// The second half of a padded input strip may have no destinations.
kernel void wide_down(ARGS) {
    uint row=8*g.x+2*sg;
    auto jobs=a+p[3]+8*g.y;
    if(jobs[0]<0) return;
    auto w=E+ulong(a[p[0]+uint(jobs[0])])*9953280ul+6082560+row*756;
    auto src=reinterpret_cast<device const float4 *>(a+p[1]);
    uint offsets[8];
    #pragma unroll
    for(uint t=0;t<8;t++) offsets[t]=uint(max(jobs[t],0.f))*576+2*lane;
    float2 sums[8]={0};
    for (uint i=0;i<9;i++) {
        Eight l=down_block(w+84*i,lane), r=down_block(w+756+84*i,lane);
        #pragma unroll
        for(uint t=0;t<8;t++) {
            if(jobs[t]<0) continue;
            float4 x=src[offsets[t]+64*i], y=src[offsets[t]+64*i+1];
            sums[t]+=float2(product(l,x,y),product(r,x,y));
        }
    }
    #pragma unroll
    for(uint t=0;t<8;t++) {
        float2 v=simd_sum(sums[t]);
        if(!lane && jobs[t]>=0) {
            auto out=a+p[2]+uint(jobs[t])*5120+row;
            out[0]=v.x; out[1]=v.y;
        }
    }
}
"""

_PACKED = r"""// One word per wide job. The high half is the resident weight slot,
// the low half the route in original top-six order. Padding has no slot.
kernel void wide_up(ARGS) {
    uint row=4*g.x+sg;
    auto jobs=reinterpret_cast<device const uint *>(a+p[0])+16*g.y;
    auto w=E+ulong(jobs[0]>>16)*9953280ul+row*1320;
    auto src=reinterpret_cast<device const ushort4 *>(a+p[1]);
    uint offsets[16];
    #pragma unroll
    for(uint t=0;t<16;t++) offsets[t]=((jobs[t]&65535u)/6)*1280+2*lane;
    float2 pair[16]={};
    for(uint i=0;i<20;i++) {
        Eight l=up_block(w+66*i,lane),r=up_block(w+3041280+66*i,lane);
        #pragma unroll
        for(uint t=0;t<16;t++) {
            uint at=offsets[t]+64*i;
            float4 x=as_type<float4>(uint4(src[at])<<16);
            float4 y=as_type<float4>(uint4(src[at+1])<<16);
            pair[t]+=float2(product(l,x,y),product(r,x,y));
        }
    }
    #pragma unroll
    for(uint t=0;t<16;t++) {
        float2 both=simd_sum(pair[t]);
        if(!lane && jobs[t]!=0xffff0000u) {
            uint slot=(jobs[t]&65535u);
            a[p[2]+slot*2304+row]=swiglu(both.x,both.y)*a[p[3]+slot];
        }
    }
}
// The second half of a padded input strip may have no destinations.
kernel void wide_down(ARGS) {
    uint row=8*g.x+2*sg;
    auto jobs=reinterpret_cast<device const uint *>(a+p[0])+8*g.y;
    if(jobs[0]==0xffff0000u) return;
    auto w=E+ulong(jobs[0]>>16)*9953280ul+6082560+row*756;
    auto src=reinterpret_cast<device const float4 *>(a+p[1]);
    uint offsets[8];
    #pragma unroll
    for(uint t=0;t<8;t++) offsets[t]=(jobs[t]&65535u)*576+2*lane;
    float2 sums[8]={0};
    for (uint i=0;i<9;i++) {
        Eight l=down_block(w+84*i,lane), r=down_block(w+756+84*i,lane);
        #pragma unroll
        for(uint t=0;t<8;t++) {
            if(jobs[t]==0xffff0000u) continue;
            float4 x=src[offsets[t]+64*i], y=src[offsets[t]+64*i+1];
            sums[t]+=float2(product(l,x,y),product(r,x,y));
        }
    }
    #pragma unroll
    for(uint t=0;t<8;t++) {
        float2 v=simd_sum(sums[t]);
        if(!lane && jobs[t]!=0xffff0000u) {
            auto out=a+p[2]+(jobs[t]&65535u)*5120+row;
            out[0]=v.x; out[1]=v.y;
        }
    }
}
"""

_Q8 = r"""kernel void routed_up(ARGS) { expert_rows<1>(E,a,p,g,sg,lane,false); }
kernel void routed_down(ARGS) { expert_rows<1>(E,a,p,g,sg,lane,true); }
kernel void tile_up(ARGS) { expert_rows<4>(E,a,p,g,sg,lane,false); }
kernel void tile_down(ARGS) { expert_rows<4>(E,a,p,g,sg,lane,true); }

inline device const float *weights(device const uchar *D, uint at) {
    return reinterpret_cast<device const float *>(D)+at;
}
inline float sigmoid(float x) { return 1.f/(1.f+exp(-x)); }

// Output A is a block-diagonal projection over 8 groups.
kernel void q8_mv(ARGS) {
    // Each lane loads two adjacent float4 inputs once for a pair of rows.
    uint r=8*g.x+2*sg, n=p[3], m=p[4], stride=n/32*34;
    auto w=D+4ul*p[0]+r*stride;
    auto x=reinterpret_cast<device const float4 *>(a+p[1]+(r/(m/p[7]))*n);
    float2 sums=0;
    for(uint j=lane/4;j<n/32;j+=8) {
        uint i=(lane%4)*2;
        float4 lo=x[j*8+i], hi=x[j*8+i+1];
        #pragma unroll
        for(uint k=0;k<2;k++) {
            auto b=w+j*34+k*stride;
            auto v=reinterpret_cast<device const packed_char4 *>(b+2);
            float pair=dot(lo,float4(v[i]))+dot(hi,float4(v[i+1]));
            sums[k]+=pair*half_at(b);
        }
    }
    sums=simd_sum(sums);
    if(!lane) {
        a[p[2]+r]=p[8] ? bf(sums.x) : sums.x;
        a[p[2]+r+1]=p[8] ? bf(sums.y) : sums.y;
    }
}

// Four tokens share each Q8 load in prefill.
kernel void q8(ARGS) {
    uint r=4*g.x+sg, n=p[3], m=p[4], count=p[5], batch=p[6];
    auto w = D + 4ul*p[0] + ulong(r)*(n/32)*34;
    uint base=p[1]+g.y*batch*n*p[7]+(r/(m/p[7]))*n;
    float sums[4]={0};
    for (uint j=lane/8;j<n/32;j+=4) {
        auto b=w+j*34;
        auto q=reinterpret_cast<device const packed_char4 *>(b+2);
        float4 v=float4(q[lane%8])*half_at(b);
        for (uint t=0;t<batch && g.y*batch+t<count;t++) {
            auto x=reinterpret_cast<device const float4 *>(a+base+t*n*p[7]);
            sums[t]+=dot(v,x[j*8+lane%8]);
        }
    }
    for (uint t=0;t<batch && g.y*batch+t<count;t++) {
        float val=simd_sum(sums[t]);
        if (!lane) a[p[2]+(g.y*batch+t)*m+r]=p[8] ? bf(val) : val;
    }
}
// Reuse both input and weight vectors across four rows and positions.
// Lane assignment and reduction order match the single-row path.

kernel void q8_tile(ARGS) {
    constexpr uint R=4, N=4;
    uint r=(4*g.x+sg)*R, n=p[3], m=p[4], pitch=n*p[7];
    uint base=p[1]+g.y*N*pitch+(r/(m/p[7]))*n;
    auto w=D+4ul*p[0]+ulong(r)*(n/32)*34;
    float sums[N*R]={0};
    for(uint j=lane/8;j<n/32;j+=4) {
        float4 v[R];
        #pragma unroll
        for(uint k=0;k<R;k++) {
            auto b=w+(k*(n/32)+j)*34;
            v[k]=float4(reinterpret_cast<device const packed_char4 *>(b+2)[lane%8])*half_at(b);
        }
        #pragma unroll
        for(uint t=0;t<N;t++) {
            float4 x=reinterpret_cast<device const float4 *>(a+base+t*pitch)[j*8+lane%8];
            #pragma unroll
            for(uint k=0;k<R;k++) sums[t*R+k]+=dot(v[k],x);
        }
    }
    #pragma unroll
    for(uint t=0;t<N;t++) {
        #pragma unroll
        for(uint k=0;k<R;k++) {
            float v=simd_sum(sums[t*R+k]);
            uint index=p[2]+(g.y*N+t)*m+r+k;
            if(!lane) a[index]=p[8] ? bf(v) : v;
        }
    }
}
"""

_SWIGLU = r"""
// The shared expert uses separate mappings for gate and up. A SIMD group
// processes two row pairs and four tokens, loading each activation once.
// Preserve q8_tile's lane assignment, F32 reductions and BF16 boundaries.
kernel void q8_swiglu(ARGS, device const uchar *U [[buffer(4)]]) {
    constexpr uint N=4, R=2;
    uint row=(4*g.x+sg)*R, n=p[4], m=p[5], blocks=n/32;
    auto gate=D+4ul*p[0]+ulong(row)*blocks*34;
    auto up=U+4ul*p[1]+ulong(row)*blocks*34;
    auto x=reinterpret_cast<device const ushort4 *>(a+p[2]);
    float2 sums[N*R]={};
    for(uint j=lane/8;j<blocks;j+=4) {
        float4 left[R], right[R];
        #pragma unroll
        for(uint k=0;k<R;k++) {
            uint offset=(k*blocks+j)*34;
            auto l=gate+offset;
            auto r=up+offset;
            left[k]=float4(reinterpret_cast<device const packed_char4 *>(l+2)[lane%8])*half_at(l);
            right[k]=float4(reinterpret_cast<device const packed_char4 *>(r+2)[lane%8])*half_at(r);
        }
        #pragma unroll
        for(uint t=0;t<N;t++) {
            uint token=g.y*N+t;
            if(token>=p[6]) continue;
            float4 v=as_type<float4>(uint4(x[token*(n/4)+j*8+lane%8])<<16);
            #pragma unroll
            for(uint k=0;k<R;k++)
                sums[t*R+k]+=float2(dot(left[k],v),dot(right[k],v));
        }
    }
    #pragma unroll
    for(uint t=0;t<N;t++) {
        #pragma unroll
        for(uint k=0;k<R;k++) {
            float2 v=simd_sum(sums[t*R+k]);
            if(!lane && g.y*N+t<p[6])
                a[p[3]+(g.y*N+t)*m+row+k]=bf(swiglu(bf(v.x),bf(v.y)));
        }
    }
}
"""

_DENSE = r"""template <uint N>
inline void dense_rows(device const uchar *D, device float *a, constant uint *p,
                       uint3 g, uint sg, uint lane) {
    uint r=4*g.x+sg, n=p[3];
    auto x=reinterpret_cast<device const float4 *>(a+p[1]+g.y*N*n);
    auto matrix=D+4ul*p[0];
    float sums[N]={0};
    for (uint j=lane;j<n/4;j+=32) {
        uint i=r*(n/4)+j;
        float4 w=p[5] ? reinterpret_cast<device const float4 *>(matrix)[i]
                      : float4(reinterpret_cast<device const half4 *>(matrix)[i]);
        #pragma unroll
        for(uint t=0;t<N;t++) sums[t]+=dot(w,x[t*(n/4)+j]);
    }
    #pragma unroll
    for(uint t=0;t<N;t++) {
        float v=simd_sum(sums[t]);
        if (!lane) a[p[2]+(g.y*N+t)*p[4]+r]=v;
    }
}
kernel void dense(ARGS) { dense_rows<1>(D,a,p,g,sg,lane); }
kernel void dense_tile(ARGS) { dense_rows<8>(D,a,p,g,sg,lane); }

kernel void embed(ARGS) {
    uint i=g.x*256+tid;
    float v=float(reinterpret_cast<device const half *>(a+p[0])[g.y*5120+i]);
    for (uint j=0;j<4;j++) a[p[1]+g.y*20480+j*5120+i]=bf(v);
    if (i<4) a[p[2]+g.y*24+i]=float(i==0);
}

kernel void engram(ARGS) {
    auto b=reinterpret_cast<device const uchar *>(a+p[0])+(g.y*24+g.x)*264;
    uint code=b[tid], e=(code>>3)&15, m=code&7;
    float x=ldexp(float(e ? m+8 : m),e ? int(e)-10 : -9);
    float v=ldexp(x,int(b[256+tid/32])-127);
    a[p[1]+g.y*6144+g.x*256+tid]=bf(code&128 ? -v : v);
}

kernel void inject(ARGS) {
    auto h=a+p[0]+g.y*20480+g.x*5120;
    auto k=a+p[1]+g.y*25600+g.x*5120;
    auto v=a+p[1]+g.y*25600+20480;
    auto qw=weights(D,p[2])+g.x*5120;
    auto kw=weights(D,p[3])+g.x*5120;
    float q2=0,k2=0,s=0;
    for(uint i=lane;i<5120;i+=32) {
        float x=h[i],y=bf(k[i]);
        q2+=x*x; k2+=y*y; s+=x*(qw[i]*kw[i])*y;
    }
    s=simd_sum(s)*rsqrt(simd_sum(q2)/5120+1e-20f)*rsqrt(simd_sum(k2)/5120+1e-20f)*rsqrt(5120.f);
    float gate=sigmoid(copysign(sqrt(max(abs(s),1e-6f)),s));
    for(uint i=lane;i<5120;i+=32) h[i]=bf(h[i]+gate*bf(v[i]));
}

"""

_NORM = r"""kernel void norm(ARGS) {
    uint n=p[3];
    auto x=a+p[0]+g.y*n;
    auto y=a+p[1]+g.y*n;
    auto w=weights(D,p[2]);
    float sum=0;
    for(uint i=tid;i<n;i+=256) sum+=x[i]*x[i];
    threadgroup float part[8];
    sum=simd_sum(sum);
    if(!lane) part[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale=rsqrt(simd_sum(lane<8 ? part[lane] : 0.f)/float(n)+1e-20f);
    for(uint i=tid;i<n;i+=256) y[i]=bf((x[i]*scale)*w[i]);
}

"""

_NORM_PACKED = r"""kernel void norm(ARGS) {
    uint n=p[3];
    auto x=a+p[0]+g.y*n;
    auto y=a+p[1]+g.y*n;
    auto w=weights(D,p[2]);
    float sum=0;
    for(uint i=tid;i<n;i+=256) sum+=x[i]*x[i];
    threadgroup float part[8];
    sum=simd_sum(sum);
    if(!lane) part[sg]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale=rsqrt(simd_sum(lane<8 ? part[lane] : 0.f)/float(n)+1e-20f);
    for(uint i=tid;i<n;i+=256) {
        float value=bf((x[i]*scale)*w[i]);
        y[i]=value;
        if(p[4]) reinterpret_cast<device ushort *>(a+p[4])[g.y*n+i]=ushort(as_type<uint>(value)>>16);
    }
}

"""

_TAIL = r"""// HC maps four residual streams to the next 4 pre, 4 post and 4x4
// combination coefficients. The current collapse uses the preceding pre.
kernel void mixes(ARGS) {
    auto r=a+p[0]+g.y*20480;
    auto m=a+p[1]+g.y*24;
    auto s=weights(D,p[2]);
    auto b=weights(D,p[3]);
    float sq=0;
    for(uint i=lane;i<20480;i+=32) sq+=r[i]*r[i];
    float scale=rsqrt(simd_sum(sq)/20480+1e-20f);
    float x=0;
    if (lane<24) x=(m[lane]*scale)*s[min(lane/4,2u)]+b[lane];
    float v=lane<8 ? sigmoid(x)*(lane<4 ? 1.f : 2.f)+(lane<4 ? 1e-6f : 0.f) : x;
    // Lanes 8..23 form a 4x4 matrix. Every shuffle runs on all lanes.
    ushort row=lane&28u, col=8+(lane%4);
    float hi=-INFINITY;
    for(ushort i=0;i<4;i++) hi=max(hi,simd_shuffle(v,row+i));
    float c=v;
    v=exp(v-hi);
    for(uint step=0;step<20;step++) {
        float sum=0;
        for(ushort i=0;i<4;i++) sum+=simd_shuffle(v,row+i);
        v=step ? v/(sum+1e-6f) : v/sum+1e-6f;
        sum=0;
        for(ushort i=0;i<4;i++) sum+=simd_shuffle(v,col+i*4);
        v/=sum+1e-6f;
    }
    if(lane<24) m[lane]=lane<8 ? c : v;
}

kernel void collapse(ARGS) {
    auto r=a+p[0]+g.y*20480;
    auto m=a+p[1]+g.y*24;
    uint i=256*g.x+tid;
    float x=0;
    for(uint j=0;j<4;j++) x+=m[j]*r[j*5120+i];
    a[p[2]+g.y*5120+i]=bf(x);
}
kernel void expand(ARGS) {
    auto r=a+p[0]+g.y*20480;
    auto m=a+p[1]+g.y*24;
    uint i=256*g.x+tid;
    float x=a[p[2]+g.y*5120+i];
    if(p[3]) {
        float sum=0;
        for(uint j=0;j<6;j++) sum+=a[p[3]+(g.y*6+j)*5120+i];
        x=bf(x+sum);
    }
    float h[4];
    for(uint j=0;j<4;j++) h[j]=r[j*5120+i];
    for(uint j=0;j<4;j++) {
        float y=m[4+j]*x;
        for(uint k=0;k<4;k++) y+=m[8+k*4+j]*h[k];
        r[j*5120+i]=bf(y);
    }
}

kernel void routes(ARGS) {
    auto logits=a+p[0]+g.y*384;
    auto bias=weights(D,p[1]);
    float scores[12], ranks[12], total=0;
    for(uint i=0;i<12;i++) {
        uint j=i*32+lane;
        float v=logits[j];
        scores[i]=sqrt(v < -9.f ? exp(v) : max(v,0.f)+log(1.f+exp(-abs(v))));
        ranks[i]=scores[i]+bias[j];
    }
    for(uint t=0;t<6;t++) {
        uint i=0;
        for(uint j=1;j<12;j++) if(ranks[j]>ranks[i]) i=j;
        float high=simd_max(ranks[i]);
        uint winner=simd_min(ranks[i]==high ? i*32+lane : 384u);
        float value=simd_shuffle(scores[i],ushort(winner%32));
        if (winner%32==lane) ranks[i]=-INFINITY;
        if(!lane) a[p[2]+6*g.y+t]=float(winner);
        if(lane==t) a[p[3]+6*g.y+t]=value;
        total+=value;
    }
    if(lane<6) a[p[3]+6*g.y+lane]*=1.5f/max(total,1e-20f);
}
kernel void shared_gate(ARGS) {
    uint j=g.y*2304+g.x*256+tid;
    a[p[0]+j]=bf(swiglu(a[p[0]+j],a[p[1]+j]));
}

inline float e4(float x) {
    float step=exp2(max(-9.f,floor(log2(max(x,1e-20f)))-3.f));
    return min(448.f,rint(x/step)*step);
}
inline float e2(float x) {
    if (x<=2.f) return .5f*rint(2*x);
    return x<=2.5f ? 2.f : x<3.5f ? 3.f : x<=5.f ? 4.f : 6.f;
}

// Modes 0,1,2,3 are BF16, FP8, index FP4 and latent FP4 respectively.
// Quantize after rotation, including the rotated tail in the scale groups.
kernel void rotate(ARGS) {
    uint head=g.x, mode=p[7], dim=p[2], heads=p[3], pos=p[4]+g.y*p[5];
    uint j=sg*32+lane;
    uint stride=dim*heads;
    auto x=a+p[0]+(g.y*heads+head)*dim;
    float v=bf(x[j]);
    if (j>=dim-64) {
        float other=simd_shuffle_xor(v,1);
        float angle=a[p[6]+(j%64)/2]*float(pos);
        float s=precise::sin(angle)*(p[8] ? -1.f : 1.f);
        float c=precise::cos(angle);
        v=bf(fma(v,c,(j&1 ? s : -s)*other));
    }
    if (mode) {
        float z=abs(v);
        float mx=simd_max(z);
        if(mode==3) {
            mx=z;
            for(ushort i=8;i;i>>=1) mx=max(mx,simd_shuffle_xor(mx,i));
        }
        float scale=mode==3 ? e4(precise::divide(max(mx,.01171875f),6.f))
                     : exp2(ceil(log2(mode==1 ? max(mx,1e-4f)/448.f : max(mx,7.053e-38f)/6.f)));
        float u=precise::divide(z,scale);
        v=bf(copysign(mode==1 ? e4(u) : e2(u),v)*scale);
    }
    uint row=p[9] ? pos%p[9] : g.y;
    uint offset=row*stride+head*dim+j;
    // Raw and compressed KV are already BF16-rounded. Keep only the
    // upper word, with no further quantization of the rotated tail.
    if(mode==1 || mode==3)
        reinterpret_cast<device ushort *>(a+p[1])[offset]=ushort(as_type<uint>(v)>>16);
    else a[p[1]+offset]=v;
}

kernel void pool_kv(ARGS) {
    uint i=g.x*256+tid, start=g.y*512*p[3]+i;
    float x=a[p[0]+start];
    if (p[3]==2) {
        float u=a[p[1]+start],v=a[p[1]+start+512],m=max(u,v);
        u=exp(u-m); v=exp(v-m);
        x=(x*u+a[p[0]+start+512]*v)/(u+v);
    }
    a[p[2]+512*g.y+i]=bf(x);
}

// One warp scores a compressed position with all 32 index heads.
kernel void index_score(ARGS) {
    uint j=g.x*4+sg;
    if(j>=(p[4]+g.y+1)/p[5]) return;
    auto k=reinterpret_cast<device const float4 *>(a+p[0]+j*128);
    auto q=reinterpret_cast<device const float4 *>(a+p[1]+g.y*4096);
    float sum=0;
    for (uint i=0;i<32;i++) {
        float s=simd_sum(dot(q[i*32+lane],k[lane]));
        sum+=max(s,0.f)*bf(a[p[2]+g.y*32+i]);
    }
    if(!lane) a[p[3]+g.y*p[6]+j]=sum;
}

// Find the 512th score by radix selection, then compact above and at the cutoff.
// Equal scores at the cutoff break toward earlier positions.
kernel void index_top(ARGS) {
    uint n=(p[2]+g.y+1)/p[3];
    if(n<=512) return;
    auto x=a+p[0]+g.y*p[4];
    auto y=a+p[1]+g.y*512;
    // At most 4,608 positions. Load each key once and split the 32
    // threshold votes across eight SIMD groups. Zero sorts below every
    // finite score and cannot contribute to any nonzero candidate.
    uint keys[18];
    #pragma unroll
    for(uint j=0;j<18;j++) {
        uint i=tid+256*j;
        uint u=i<n ? as_type<uint>(x[i]) : 0;
        keys[j]=i<n ? u ^ ((u>>31) ? 0xffffffffu : 0x80000000u) : 0;
    }
    threadgroup uint votes[8];
    uint threshold=0;
    for(uint bit=0x80000000u;bit;bit>>=1) {
        uint candidate=threshold|bit, hits=0;
        #pragma unroll
        for(uint j=0;j<18;j++) hits+=keys[j]>=candidate;
        hits=simd_sum(hits);
        if(!lane) votes[sg]=hits;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(simd_sum(lane<8 ? votes[lane] : 0u)>=512) threshold=candidate;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Retain the exact order of earlier positions within each pass.
    if(sg) return;
    uint offset=0;
    for(uint pass=0;pass<2;pass++) {
        for(uint i=0;i<n;i+=32) {
            uint u=i+lane<n ? as_type<uint>(x[i+lane]) : 0;
            u^=(u>>31) ? 0xffffffffu : 0x80000000u;
            uint yes=(i+lane<n && (pass ? u==threshold : u>threshold));
            uint dest=offset+simd_prefix_exclusive_sum(yes);
            if(yes && dest<512) y[dest]=float(i+lane);
            offset+=simd_sum(yes);
        }
    }
}

inline uint cache_row(constant uint *p,device const float *indices,
                      uint end,uint window,uint extra,uint j) {
    if(j<window) return p[1]+((end-window+j)%p[7])*256;
    uint i=j-window;
    return p[2]+256*(extra>512 ? uint(indices[i]) : i);
}

inline float2 value_at(device const float *row, uint i) {
    ushort2 v=reinterpret_cast<device const ushort2 *>(row)[i];
    return as_type<float2>(uint2(v)<<16);
}

// Share each indirect KV row across four heads for prefill. Keep one
// head per group during decode so the device has enough groups to run.
template<uint H>
inline void attend(device const uchar *D, device float *a, constant uint *p,
                   uint3 g,uint tid,uint sg,uint lane,threadgroup uint *rows,
                   threadgroup float *scores,threadgroup float *peaks,threadgroup float *sums) {
    uint end=p[5]+g.y+1, window=min(end,128u), extra=p[6] ? end/p[6] : 0u;
    uint count=window+min(extra,512u);
    auto indices=a+p[8]+g.y*512;
    uint head=g.x*H, base=(g.y*64+head)*512;
    auto q=reinterpret_cast<device const float4 *>(a+p[0]+base);
    for(uint j=tid;j<count;j+=256) rows[j]=cache_row(p,indices,end,window,extra,j);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float high[H],sink[H];
    #pragma unroll
    for(uint h=0;h<H;h++) high[h]=sink[h]=weights(D,p[4])[head+h];
    for(uint j=sg;j<count;j+=8) {
        auto k=reinterpret_cast<device const ushort4 *>(a+rows[j]);
        float dots[H]={0};
        #pragma unroll
        for(uint i=0;i<4;i++) {
            uint d=lane+32*i;
            float4 v=as_type<float4>(uint4(k[d])<<16);
            #pragma unroll
            for(uint h=0;h<H;h++) dots[h]+=dot(q[h*128+d],v);
        }
        #pragma unroll
        for(uint h=0;h<H;h++) {
            float s=simd_sum(dots[h])*rsqrt(512.f);
            if(!lane) scores[h*640+j]=s;
            high[h]=max(high[h],s);
        }
    }
    if(!lane) {
        #pragma unroll
        for(uint h=0;h<H;h++) peaks[h*8+sg]=high[h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    float total[H];
    #pragma unroll
    for(uint h=0;h<H;h++) {
        high[h]=simd_max(lane<8 ? peaks[h*8+lane] : sink[h]);
        float sum=0;
        for(uint j=tid;j<count;j+=256) {
            float e=exp(scores[h*640+j]-high[h]);
            scores[h*640+j]=e;
            sum+=e;
        }
        sum=simd_sum(sum);
        if(!lane) sums[h*8+sg]=sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for(uint h=0;h<H;h++)
        total[h]=simd_sum(lane<8 ? sums[h*8+lane] : 0.f)+exp(sink[h]-high[h]);
    float2 result[H]={};
    uint j=0;
    for(;j+3<count;j+=4) {
        float2 v0=value_at(a+rows[j],tid), v1=value_at(a+rows[j+1],tid);
        float2 v2=value_at(a+rows[j+2],tid), v3=value_at(a+rows[j+3],tid);
        #pragma unroll
        for(uint h=0;h<H;h++) {
            result[h]+=scores[640*h+j]*v0;
            result[h]+=scores[640*h+j+1]*v1;
            result[h]+=scores[640*h+j+2]*v2;
            result[h]+=scores[640*h+j+3]*v3;
        }
    }
    for(;j<count;j++) {
        float2 v=value_at(a+rows[j],tid);
        #pragma unroll
        for(uint h=0;h<H;h++) result[h]+=scores[640*h+j]*v;
    }
    auto out=reinterpret_cast<device float2 *>(a+p[3]+base);
    #pragma unroll
    for(uint h=0;h<H;h++) out[h*256+tid]=result[h]/total[h];
}

kernel void attention(ARGS) {
    threadgroup uint rows[640];
    threadgroup float scores[640], peaks[8], sums[8];
    attend<1>(D,a,p,g,tid,sg,lane,rows,scores,peaks,sums);
}

kernel void attention_tile(ARGS) {
    threadgroup uint rows[640];
    threadgroup float scores[4*640], peaks[4*8], sums[4*8];
    attend<4>(D,a,p,g,tid,sg,lane,rows,scores,peaks,sums);
}
"""

# Keep separate compiled sources so the default graph pays no branch or
# register cost for the experimental packed route format.
KERNELS = _COMMON + _SEPARATE + _Q8 + _DENSE + _NORM + _TAIL
FUSED_KERNELS = _COMMON + _PACKED + _Q8 + _SWIGLU + _DENSE + _NORM_PACKED + _TAIL
