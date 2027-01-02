"""Tiled BF16 convolutions for the noncausal LTX 2.3 video decoder."""

import math
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .media_metal import Scratch
from .quant import decode_row


VAE = r"""
// Gather bounded groups of pixels as rows in checkpoint C,T,Y,X order.
// Spatial padding is zero. Temporal padding repeats the two end frames.
kernel void ltx_gather(ARGS) {
    uint i=tid.x;
    if(i>=p[0]) return;
    uint patch=i%27, c=i/27%p[3], pix=p[4]+i/(p[3]*27);
    int w=p[5],h=p[6],x=int(pix%w)+int(patch%3)-1,y=int(pix/w%h)+int(patch/3%3)-1;
    int t=clamp(int(pix/(w*h))+int(patch/9)-1,0,int(p[7])-1);
    float v=0;
    if(x>=0 && x<w && y>=0 && y<h) v=a[p[1]+((t*h+y)*w+x)*p[3]+c];
    a[p[2]+i]=v;
}
kernel void ltx_expand(ARGS) {
    uint i=tid.x;
    if(i>=p[0]) return;
    uint c=i%p[3], pix=i/p[3], w=p[4], h=p[5], s=p[6], f=p[7];
    uint x=pix%w, y=pix/w%h, t=pix/(w*h)+f-1;
    uint src=(t/f*(h/s)+y/s)*(w/s)+x/s;
    uint patch=(t%f*s+y%s)*s+x%s;
    if(s==4) patch=x%4*4+y%4;
    a[p[2]+i]=a[p[1]+(src*p[3]+c)*f*s*s+patch];
}
"""


class Decoder(Scratch):
    def __init__(self, width, height, frames):
        super().__init__()
        self.w, self.h, self.t = width//32, height//32, frames//8+1
        self.channels = 128
        self.capacity = width*height*frames*8
        self.x, self.y, self.work = (self.alloc(self.capacity) for _ in range(3))
        self.panel = self.alloc(27*128*4096)

    def conv(self, m, key, src, dst, out):
        n, c = self.w*self.h*self.t, self.channels
        if n*out > self.capacity:
            raise ValueError("video decoder buffer too small")
        ref, fmt = m.tensor(key+".conv.weight", (out, c, 3, 3, 3), ("BF16",))
        tile = 4096*128//c
        for start in range(0, n, tile):
            rows = min(tile, n-start)
            words = rows*27*c
            m.add("ltx_gather", ((words+127)//128, 1, 1), 128,
                  words, src, self.panel, c, start, self.w, self.h, self.t)
            args = ref, self.panel, dst+start*out, c*27, out, fmt, rows
            if out%32:
                m.add("mv", (out//4, rows, 1), 128, *args)
            else:
                m.add("mm", (out//32, (rows+31)//32, 1), 128, *args)
        m.bias(key+".conv.bias", n, out, dst)

    def expand(self, m, temporal, spatial, channels):
        self.w *= spatial
        self.h *= spatial
        self.t = (self.t-1)*temporal+1
        self.channels = channels
        words = self.w*self.h*self.t*channels
        if words > self.capacity:
            raise ValueError("video expansion too large")
        m.add("ltx_expand", ((words+127)//128, 1, 1), 128, words, self.y, self.x,
              channels, self.w, self.h, spatial, temporal)

    def decode(self, m, pack, latent):
        if len(latent) != self.t*self.w*self.h*128:
            raise ValueError("invalid LTX latent dimensions")
        stats = []
        for name in ("mean", "std"):
            key = "per_channel_statistics."+name+"-of-means"
            m.tensor(key, (128,), ("BF16",))
            stats.append(list(decode_row("BF16", pack.read(pack.weights[key].span), 128)))
        mean, std = stats
        m.put(self.y, (v*std[i%128]+mean[i%128] for i, v in enumerate(latent)))
        self.conv(m, "decoder.conv_in", self.y, self.x, 1024)
        self.channels = 1024
        scales = [(2, 2, 512), (2, 2, 512), (2, 1, 256), (1, 2, 128)]
        for stage, depth in enumerate((2, 2, 4, 6, 4)):
            n, c = self.w*self.h*self.t, self.channels
            for i in range(depth):
                key = f"decoder.up_blocks.{2*stage}.res_blocks.{i}."
                m.norm(self.x, self.work, n, c, silu=True)
                self.conv(m, key+"conv1", self.work, self.y, c)
                m.norm(self.y, self.work, n, c, silu=True)
                self.conv(m, key+"conv2", self.work, self.y, c)
                m.op(n*c, 2, self.x, self.x, self.y)
            if stage < len(scales):
                t, s, out = scales[stage]
                self.conv(m, f"decoder.up_blocks.{2*stage+1}.conv", self.x, self.y, out*t*s*s)
                self.expand(m, t, s, out)
            m.dev.run()
        m.norm(self.x, self.work, n, c, eps=1e-8, silu=True)
        self.conv(m, "decoder.conv_out", self.work, self.y, 48)
        self.expand(m, 1, 4, 3)
        pixels = m.get(self.x, self.w*self.h*self.t*3)
        if not all(map(math.isfinite, pixels)):
            raise ArithmeticError("nonfinite LTX pixel")
        return bytes(max(0, min(255, round(127.5*(p+1)))) for p in pixels)


def encode_video(dest, width, height, pixels, pcm=None, caption=None):
    from .captions import overlay

    frames, extra = divmod(len(pixels), width*height*3)
    if extra or not frames:
        raise ValueError("invalid video dimensions")
    dest = Path(dest).absolute()
    with TemporaryDirectory(dir=dest.parent) as tmp:
        output = Path(tmp)/"video.mp4"
        args = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                "-video_size", f"{width}x{height}", "-framerate", "24", "-i", "-"]
        graph = ["-map", "0:v:0"]
        if caption is not None:
            inputs, graph = overlay([(0, (frames*1000+23)//24, " ".join(caption.split()))],
                                    Path(tmp), width, height)
            args.extend(inputs)
        if pcm is not None:
            # At 24 fps each frame spans 2000 stereo samples. The causal
            # decoder's first latent covers one hop. Pad only its short tail.
            if pcm.typecode != "f" or not len(pcm) or len(pcm)%2:
                raise ValueError("invalid stereo audio dimensions")
            samples = frames*2000
            sound = Path(tmp)/"audio.f32le"
            sound.write_bytes(pcm.tobytes())
            args.extend(["-f", "f32le", "-ar", "48000", "-ac", "2", "-i", str(sound)])
            graph.extend(["-map", "2:a:0" if caption is not None else "1:a:0",
                          "-af", f"apad=whole_len={samples},atrim=end_sample={samples}",
                          "-c:a", "aac", "-b:a", "192k"])
        # A final blank overlay at the end timestamp must not extend the
        # movie by a frame when FFmpeg converts its 1 ms time base to 24 fps.
        subprocess.run([*args, *graph, "-t", f"{frames/24:.9f}",
                        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(output)], input=pixels, check=True)
        os.link(output, dest)
