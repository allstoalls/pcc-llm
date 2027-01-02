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


// A contiguous vector lies inside one quantization group. Decode scales
// once for the vector and share the weight panel across all query rows.
inline float4 panel_weight(device const uchar *d, uint fmt, uint j) {
    if (fmt==1) {
        ushort4 b=*reinterpret_cast<device const packed_ushort4 *>(d+j*2);
        return as_type<float4>(uint4(b)<<16);
    }
    uint k=j%256, group=k/32, col=k%32;
    if (fmt==6) {
        auto b=d+j/256*210;
        uchar4 hi=*reinterpret_cast<device const packed_uchar4 *>(b+128+k/128*32+col);
        uchar4 lo=*reinterpret_cast<device const packed_uchar4 *>(b+k/128*64+(group%2)*32+col);
        int4 code=int4((hi>>(2*(group%4)))&3)*16+int4((lo>>(4*((group/2)%2)))&15)-32;
        return h16(b+208)*float(as_type<char>(b[192+k/16]))*float4(code);
    }
    bool five=fmt==5;
    auto b=d+j/256*(five ? 176 : 144);
    uint scale=group<4 ? b[4+group]&63 : (b[8+group]&15)|((b[group]>>6)<<4);
    uint bias=group<4 ? b[8+group]&63 : (b[8+group]>>4)|((b[4+group]>>6)<<4);
    uchar4 code=*reinterpret_cast<device const packed_uchar4 *>(b+(five?48:16)+group/2*32+col);
    code=(code>>(4*(group%2)))&15;
    if(five) {
        uchar4 hi=*reinterpret_cast<device const packed_uchar4 *>(b+16+col);
        code|=((hi>>group)&1)<<4;
    }
    return h16(b)*float4(scale*uint4(code))-h16(b+2)*float(bias);
}

// Four SIMD groups cover either 32 or 64 rows by 32 channels.
// Keep the K traversal and the float accumulators identical to mm.
template <uint Rows>
inline void panel_mm(device const uchar *d, device float *a, constant uint *p,
                     uint3 g, uint sg, uint lane, threadgroup float *panel) {
    uint base=g.x*32, t=g.y*Rows, id=sg*32+lane;
    uint n=p[3], m=p[4], rows=p[6];
    simdgroup_float8x8 sums[Rows/8];
    #pragma unroll
    for(uint i=0;i<Rows/8;i++) sums[i]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint k=0;k<n;k+=32) {
        #pragma unroll
        for(uint i=id;i<Rows*8;i+=128) {
            uint row=i/8, col=i%8*4;
            auto src=a+p[1]+min(t+row,rows-1)*n+k+col;
            if(row<32) reinterpret_cast<threadgroup float4 *>(panel)[i]=
                panel_weight(d+p[0],p[5],(base+row)*n+k+col);
            reinterpret_cast<threadgroup float4 *>(panel+1024)[i]=
                *reinterpret_cast<device const float4 *>(src);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for(uint j=0;j<32;j+=8) {
            simdgroup_float8x8 x[Rows/16], w[2];
            #pragma unroll
            for(uint i=0;i<Rows/16;i++) {
                simdgroup_load(x[i],panel+1024+(sg/2*(Rows/2)+i*8)*32+j,32);
                if(i<2) simdgroup_load(w[i],panel+(sg%2*16+i*8)*32+j,32,ulong2(0),true);
            }
            #pragma unroll
            for(uint i=0;i<Rows/8;i++)
                simdgroup_multiply_accumulate(sums[i],x[i/2],w[i%2],sums[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for(uint i=0;i<Rows/8;i++) {
        uint y=t+sg/2*(Rows/2)+i/2*8, x=base+sg%2*16+i%2*8;
        if(y+8<=rows) simdgroup_store(sums[i],a+p[2]+y*m+x,m);
        else if(y<rows) {
            auto tail=panel+sg*128+i%2*64;
            simdgroup_store(sums[i],tail,8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for(uint j=lane;j<(rows-y)*8;j+=32) a[p[2]+(y+j/8)*m+x+j%8]=tail[j];
        }
    }
}

kernel void mm_panel32(ARGS) {
    threadgroup float panel[2048];
    panel_mm<32>(d,a,p,g,sg,lane,panel);
}

kernel void mm_panel64(ARGS) {
    threadgroup float panel[3072];
    panel_mm<64>(d,a,p,g,sg,lane,panel);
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


// Diffusion self- and cross-attention have no causal mask. Four adjacent
// queries share each K/V load, retaining the original per-query reduction
// and online softmax order.
template <uint C>
inline void dense_queries(device float *a, constant uint *p, uint3 g, uint lane) {
    uint stride=p[5]*C*32, first=g.y*4;
    uint base=first*stride+g.x*C*32+lane;
    float4 q[C], acc[C];
    #pragma unroll
    for(uint j=0;j<C;j++) {
        for(uint i=0;i<4;i++) q[j][i]=a[p[0]+base+min(i,p[8]-first-1)*stride+32*j];
        acc[j]=float4(0.f);
    }
    float4 peak=float4(-INFINITY), sum=float4(0.f);
    float scale=rsqrt(float(p[4]));
    for(uint t=0;t<p[7];t++) {
        uint idx=t*stride+g.x*C*32+lane;
        float4 scores=0.f;
        #pragma unroll
        for(uint j=0;j<C;j++) scores+=q[j]*a[p[1]+idx+32*j];
        scores=simd_sum(scores)*scale;
        float4 next=max(peak,scores),keep=exp(peak-next),w=exp(scores-next);
        #pragma unroll
        for(uint j=0;j<C;j++) acc[j]=keep*acc[j]+w*a[p[2]+idx+32*j];
        sum=keep*sum+w;
        peak=next;
    }
    #pragma unroll
    for(uint j=0;j<C;j++) {
        float4 result=acc[j]/sum;
        for(uint i=0;i<4 && first+i<p[8];i++) a[p[3]+base+i*stride+32*j]=result[i];
    }
}
kernel void dense_attention(ARGS) {
    if(p[4]==128) dense_queries<4>(a,p,g,lane);
    else dense_queries<2>(a,p,g,lane);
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
