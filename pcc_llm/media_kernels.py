"""Metal operations shared by the local media models."""

BASE = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#define ARGS device const uchar *d [[buffer(0)]], device float *a [[buffer(2)]], \
    constant uint *p [[buffer(3)]], uint3 g [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint3 tid [[thread_position_in_grid]]
inline float h16(device const uchar *b) { return float(*reinterpret_cast<device const half *>(b)); }
inline float bf(device const uchar *b, uint j) {
    return as_type<float>(uint(reinterpret_cast<device const ushort *>(b)[j])<<16);
}
inline float weight(device const uchar *d, uint fmt, uint j) {
    if (fmt==0) return reinterpret_cast<device const float *>(d)[j];
    if (fmt==1) return bf(d,j);
    if (fmt==2) return float(reinterpret_cast<device const half *>(d)[j]);
    if (fmt==3) {
        auto b=d+j/32*34;
        return h16(b)*float(as_type<char>(b[2+j%32]));
    }
    uint k=j%256, group=k/32, lane=k%32;
    if (fmt==7) {
        const int nl[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        auto b=d+j/256*136;
        uint hi=(b[2+group/4]>>(2*(group%4)))&3;
        uint lo=(b[4+group/2]>>(4*(group%2)))&15;
        uint q=(b[8+group*16+lane%16]>>(4*(lane/16)))&15;
        return h16(b)*float((int(hi*16+lo)-32)*nl[q]);
    }
    if (fmt==6) {
        auto b=d+j/256*210;
        uint hi=(b[128+k/128*32+lane]>>(2*(group%4)))&3;
        uint lo=(b[k/128*64+(group%2)*32+lane]>>(4*((group/2)%2)))&15;
        return h16(b+208)*float(as_type<char>(b[192+k/16]))*float(int(hi*16+lo)-32);
    }
    bool five=fmt==5;
    auto b=d+j/256*(five ? 176 : 144);
    uint scale=group<4 ? b[4+group]&63 : (b[8+group]&15)|((b[group]>>6)<<4);
    uint bias=group<4 ? b[8+group]&63 : (b[8+group]>>4)|((b[4+group]>>6)<<4);
    uint code=(b[(five?48:16)+group/2*32+lane]>>(4*(group%2)))&15;
    if (five) code|=((b[16+lane]>>group)&1)<<4;
    return h16(b)*float(scale*code)-h16(b+2)*float(bias);
}
inline float silu(float v) {return v/(1.f+exp(-v));}
inline float gelu(float x) {
    float u=clamp(.79788456f*x*(1.f+.044715f*x*x),-9.f,9.f);
    return x*.5f*(1.f+tanh(u));
}
inline float gelu_erf(float x) {
    float v=abs(x)*.7071067812f, t=1.f/(1.f+.3275911f*v);
    float z=(((((1.061405429f*t-1.453152027f)*t)+1.421413741f)*t-.284496736f)*t+.254829592f)*t;
    return .5f*x*(1.f+sign(x)*(1.f-z*exp(-v*v)));
}
kernel void mv(ARGS) {
    uint r=g.x*4+sg, n=p[3];
    if (r>=p[4]) return;
    float v=0;
    for(uint j=lane;j<n;j+=32) v+=a[p[1]+g.y*n+j]*weight(d+p[0],p[5],r*n+j);
    v=simd_sum(v);
    if(!lane) a[p[2]+g.y*p[4]+r]=v;
}

// Four SIMD groups cooperate on a 32x32 output. Accumulate in float
// and decode each panel of quantized weights once across 32 positions.
kernel void mm(ARGS) {
    uint r=g.x*32,t=g.y*32,id=sg*32+lane,n=p[3],m=p[4],tokens=p[6];
    uint row=id/4, col=id%4*8;
    threadgroup float panel[2048];
    simdgroup_float8x8 sums[4];
    for (uint j=0;j<4;++j) sums[j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint k=0;k<n;k+=32) {
        uint i=row*32+col;
        uint src=min(t+row,tokens-1)*n+k+col+p[1];
        for(uint j=0;j<8;++j) {
            panel[i+j]=weight(d+p[0],p[5], (r+row)*n+k+col+j);
            panel[1024+i+j]=a[src+j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for(uint j=0;j<32;j+=8) {
            simdgroup_float8x8 x[2],w[2];
            #pragma unroll
            for(uint y=0;y<2;++y) {
                simdgroup_load(x[y],panel+1024+(sg/2*16+y*8)*32+j,32);
                simdgroup_load(w[y],panel+(sg%2*16+y*8)*32+j,32,ulong2(0),true);
            }
            #pragma unroll
            for(uint z=0;z<4;++z) simdgroup_multiply_accumulate(sums[z],x[z/2],w[z%2],sums[z]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint z=0;z<4;++z)
        simdgroup_store(sums[z],panel+(sg/2*16+z/2*8)*32+sg%2*16+z%2*8,32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t+row<tokens) for(uint j=0;j<8;++j) a[p[2]+(t+row)*m+r+col+j]=panel[id*8+j];
}

kernel void op(ARGS) {
    uint j=tid.x;
    if(j>=p[0]) return;
    float x=a[p[2]+j],y=0;
    uint mode=p[1];
    if(mode==1) y=x+weight(d+p[4],p[5],j%p[6]);
    if(mode==2) y=x+a[p[4]+j];
    if(mode==3) y=silu(x);
    if(mode==4) y=gelu(x);
    if(mode==5) y=silu(x)*a[p[4]+j];
    if(mode==6) y=x+a[p[4]+j]*a[p[5]+j%p[6]];
    if(mode==7) y=gelu(x)*a[p[4]+j];
    if(mode==8) y=x*as_type<float>(p[4]);
    if(mode==9) y=x*(1.f+a[p[4]+j%p[6]])+a[p[5]+j%p[6]];
    if(mode==10) y=gelu_erf(x);
    a[p[3]+j]=y;
}

kernel void normalize(ARGS) {
    uint n=p[2],base=g.x*n;
    auto x=a+p[0]+base;
    auto y=a+p[1]+base;
    float mean=0, v=0;
    if(p[3]) {
        for(uint i=lane;i<n;i+=32) mean+=x[i];
        mean=simd_sum(mean)/float(n);
    }
    for(uint i=lane;i<n;i+=32) {float z=x[i]-mean; v+=z*z;}
    float s=rsqrt(simd_sum(v)/float(n)+as_type<float>(p[4]));
    for(uint i=lane;i<n;i+=32) {
        float z=(x[i]-mean)*s;
        if(p[5]) z*=weight(d+p[6],p[7],i);
        if(p[8]) z=z*(1.f+a[p[9]+i])+a[p[10]+i];
        if(p[11]) z=silu(z);
        y[i]=z;
    }
}

// Positions carry precomputed cos/sin pairs, in either NeoX or
// adjacent-pair order. Position tables can be shared across layers.
kernel void rotate(ARGS) {
    uint token=g.y, h=g.x, n=p[2], pairs=p[3]/2;
    auto x=a+p[0]+(token*p[1]+h)*n;
    auto cs=a+p[4]+token*pairs*2;
    for(uint i=lane;i<pairs;i+=32) {
        uint j=p[5]?i:2*i,k=p[5]?i+pairs:2*i+1;
        float u=x[j],v=x[k];
        x[j]=u*cs[i*2]-v*cs[i*2+1];
        x[k]=v*cs[i*2]+u*cs[i*2+1];
    }
}

kernel void attention(ARGS) {
    uint token=g.y, h=g.x, n=p[4], heads=p[5], kv=p[6], stride=n*kv;
    uint base=(token*heads+h)*n, col=h/(heads/kv)*n;
    uint limit=p[8]?p[9]+token+1:p[7];
    float peak=-INFINITY, sum=0, acc[16]={};
    for(uint t=0;t<limit;++t) {
        uint idx=t*stride+col;
        float score=0;
        for(uint i=lane;i<n;i+=32) score+=a[p[0]+base+i]*a[p[1]+idx+i];
        score=simd_sum(score)*rsqrt(float(n));
        float next=max(peak,score),keep=exp(peak-next),w=exp(score-next);
        for(uint i=lane;i<n;i+=32) acc[i/32]=keep*acc[i/32]+w*a[p[2]+idx+i];
        sum=keep*sum+w;
        peak=next;
    }
    for(uint i=lane;i<n;i+=32) a[p[3]+base+i]=acc[i/32]/sum;
}
"""
