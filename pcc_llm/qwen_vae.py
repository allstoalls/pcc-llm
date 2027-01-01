"""Decode one Qwen-Image latent frame with the causal Wan autoencoder."""

import math
from array import array

from .media_metal import Scratch, bits


MEAN = (-.7571, -.7089, -.9113, .1075, -.1745, .9653, -.1517, 1.5508,
        .4134, -.0715, .5517, -.3632, -.1922, -.9497, .2503, -.2921)
STD = (2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
       3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160)


def unpack(latents, side):
    """Convert [patch, channel, row, column] to interleaved spatial channels."""
    dst = array("f", [0.])*(side*side*16)
    for y in range(side):
        for x in range(side):
            offset = (y//2*(side//2)+x//2)*64+(y%2)*2+x%2
            for c in range(16):
                dst[(y*side+x)*16+c] = latents[offset+c*4]*STD[c]+MEAN[c]
    return dst


VAE = r"""
// Frame zero has only the latest temporal tap. Nearest-neighbor
// enlargement is folded into spatial input coordinates.
kernel void spatial(ARGS) {
    uint n=p[3],m=p[4],side=p[5],size=p[6],time=p[7],zoom=p[8];
    uint r=g.x*32,t=g.y*32,id=sg*32+lane;
    uint z=t+id/4,c=r+id/4;
    int x=int(z%side), y=int(z/side);
    threadgroup float panel[2048];
    simdgroup_float8x8 acc[4];
    for(uint i=0;i<4;++i) acc[i]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint f=0; f<size*size; ++f) {
        int xx=x+int(f%size)-int(size/2),yy=y+int(f/size)-int(size/2);
        bool valid=xx>=0 && yy>=0 && xx<int(side) && yy<int(side);
        uint input=p[1]+((uint(yy)/zoom)*(side/zoom)+uint(xx)/zoom)*n;
        for(uint k=0;k<n;k+=32) {
            for(uint j=0;j<8;++j) {
                uint i=id*8+j, ch=k+i%32;
                uint idx=((c*n+ch)*time+time-1)*size*size+f;
                panel[i]=c<m && ch<n ? bf(d+p[0],idx) : 0.f;
                panel[1024+i]=valid && ch<n ? a[input+ch] : 0.f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for(uint j=0;j<32;j+=8) {
                simdgroup_float8x8 l[2],b[2];
                for(uint i=0;i<2;++i) {
                    simdgroup_load(l[i],panel+1024+(sg/2*16+i*8)*32+j,32);
                    simdgroup_load(b[i],panel+(sg%2*16+i*8)*32+j,32,ulong2(0),true);
                }
                for(uint i=0;i<4;++i) simdgroup_multiply_accumulate(acc[i],l[i/2],b[i%2],acc[i]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for(uint i=0;i<4;++i)
        simdgroup_store(acc[i],panel+(sg/2*16+i/2*8)*32+sg%2*16+i%2*8,32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(z<side*side) for(uint i=id*8;i<id*8+8;++i) if(r+i%32<m)
        a[p[2]+z*m+r+i%32]=panel[i];
}
kernel void separate(ARGS) {
    uint i=tid.x;
    for(uint j=0;j<3;++j) a[p[1]+j*p[2]+i]=a[p[0]+(i/384)*1152+j*384+i%384];
}
"""


class Decoder(Scratch):
    def __init__(self, pixels):
        super().__init__()
        self.side = pixels//8
        self.width = 16
        self.x, self.y, self.tmp, self.skip = [self.alloc(pixels*pixels*96) for _ in range(4)]

    def conv(self, m, key, src, dst, channels, size=3, time=3, zoom=1):
        n = self.width
        shape = (channels, n, *((time,) if time else ()), size, size)
        ref, _ = m.tensor(key+".weight", shape, ("BF16",))
        side = self.side*zoom
        m.add("spatial", ((channels+31)//32, (side*side+31)//32, 1), 128,
              ref, src, dst, n, channels, side, size, time or 1, zoom)
        m.bias(key+".bias", side*side, channels, dst)

    def norm(self, m, key, src, dst, *, act=True):
        n = self.width
        shape = (n, 1, 1, 1) if act else (n, 1, 1)
        ref, fmt = m.tensor(key+".gamma", shape, ("BF16",))
        m.add("normalize", (self.side**2, 1, 1), 32, src, dst, n, 0, bits(1e-12), 1, ref, fmt,
              0, 0, 0, int(act))

    def residual(self, m, key, out):
        skip = self.x
        if self.width != out:
            self.conv(m, key+".shortcut", self.x, self.skip, out, 1, 1)
            skip = self.skip
        base = key+".residual."
        self.norm(m, base+"0", self.x, self.tmp)
        self.conv(m, base+"2", self.tmp, self.y, out)
        self.width = out
        self.norm(m, base+"3", self.y, self.tmp)
        self.conv(m, base+"6", self.tmp, self.y, out)
        m.op(self.side**2*out, 2, self.y, self.x, skip)

    def decode(self, m, latents):
        m.put(self.x, unpack(latents, self.side))
        self.conv(m, "conv2", self.x, self.y, 16, 1, 1)
        self.conv(m, "decoder.conv1", self.y, self.x, 384)
        self.width = 384
        self.residual(m, "decoder.middle.0", 384)
        key = "decoder.middle.1"
        self.norm(m, key+".norm", self.x, self.tmp, act=False)
        self.conv(m, key+".to_qkv", self.tmp, self.y, 1152, 1, 0)
        words = self.side**2*384
        m.add("separate", (words//128, 1, 1), 128, self.y, self.tmp, words)
        m.attention(self.tmp, self.tmp+words, self.tmp+words*2, self.y, self.side**2, 1, 1, 384)
        self.conv(m, key+".proj", self.y, self.tmp, 384, 1, 0)
        m.op(words, 2, self.x, self.x, self.tmp)
        self.residual(m, "decoder.middle.2", 384)
        for i in range(15):
            key = f"decoder.upsamples.{i}"
            if i in (3, 7, 11):
                self.conv(m, key+".resample.1", self.x, self.y, self.width//2, time=0, zoom=2)
                self.x, self.y = self.y, self.x
                self.side *= 2
                self.width //= 2
            else:
                self.residual(m, key, (384, 384, 192, 96)[i//4])
        self.norm(m, "decoder.head.0", self.x, self.tmp)
        self.conv(m, "decoder.head.2", self.tmp, self.y, 3)
        values = m.get(self.y, self.side**2*3)
        if not all(map(math.isfinite, values)):
            raise ArithmeticError("nonfinite pixels")
        return bytes(max(0, min(255, round((v+1)*127.5))) for v in values)
