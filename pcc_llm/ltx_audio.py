"""LTX-2.3 causal audio decoder, stereo vocoder and 16 to 48 kHz extension."""

import math
from array import array

from .media_metal import Scratch, bits
from .quant import decode_row


KERNELS = r"""
// Image rows are mel frames, columns are frequency bands. Time is causal.
// The upsampler doubles both axes before convolution and drops output row 0.
kernel void av_mel_patch(ARGS) {
    uint j=tid.x;
    if (j>=p[0]) return;
    uint c=p[3], bins=p[4], scale=p[5], k=j%9, row=j/(9*c)+p[6];
    int band=int(row%(bins*scale))+int(k%3)-1;
    int t=int(row/(bins*scale))+int(scale)-1+int(k/3)-2;
    float v=0;
    if (band>=0 && band<int(bins*scale) && t>=0)
        v=a[p[1]+((uint(t)/scale*bins+uint(band)/scale)*c+(j/9)%c)];
    a[p[2]+j]=v;
}
kernel void av_channels(ARGS) {
    uint j=tid.x;
    if (j<p[0]) a[p[2]+j]=a[p[1]+(j/128)*128+j%64*2+(j/64)%2];
}
kernel void av_wave_patch(ARGS) {
    uint j=tid.x;
    if (j>=p[0]) return;
    uint c=p[3], k=p[4];
    int t=int(p[6]+j/(k*c))+(int(j%k)-int(k/2))*int(p[5]);
    a[p[2]+j]=t>=0 && t<int(p[7]) ? a[p[1]+uint(t)*c+(j/k)%c] : 0.f;
}
// PyTorch transposed weights are [input, output, tap].
kernel void av_transpose(ARGS) {
    uint j=tid.x;
    if (j>=p[0]) return;
    uint c=p[4], out=p[5], stride=p[6], k=p[7], t=j/out+(k-stride)/2;
    float y=0;
    for(uint tap=t%stride;tap<k && tap<=t;tap+=stride) {
        uint src=(t-tap)/stride;
        if(src>=p[8]) continue;
        for(uint i=0;i<c;i++)
            y+=a[p[1]+src*c+i]*bf(d+p[3],(i*out+j%out)*k+tap);
    }
    a[p[2]+j]=y;
}
// Band-limited SnakeBeta. Replicate edges on both sides of the nonlinearity.
kernel void av_snake(ARGS) {
    uint j=tid.x;
    if(j>=p[0]) return;
    uint c=p[3], ch=j%c;
    int t=int(j/c)+5;
    float sum=0;
    for(int k=t%2;k<12;k+=2) {
        int i=clamp((t-k)/2,0,int(p[0]/c/2)-1);
        sum+=a[p[1]+uint(i)*c+ch]*bf(d+p[4],k);
    }
    float x=2.f*sum,s=sin(x*exp(bf(d+p[5],ch)));
    a[p[2]+j]=x+s*s/(exp(bf(d+p[6],ch))+1.e-9f);
}
kernel void av_down(ARGS) {
    uint j=tid.x;
    if(j>=p[0]) return;
    uint c=p[3];
    float y=0;
    for(int k=0;k<12;k++) {
        int i=clamp(int(2*(j/c))+k-5,0,int(p[0]/c*2)-1);
        y+=a[p[1]+uint(i)*c+j%c]*bf(d+p[4],k);
    }
    a[p[2]+j]=y;
}
kernel void av_spectrum(ARGS) {
    uint bin=g.x, row=g.y, ch=row%2;
    float2 v=0;
    for(uint i=lane;i<512;i+=32) {
        int t=int(row/2*80+i)-432;
        float sample=t<0 ? 0.f : clamp(a[p[0]+uint(t)*2+ch],-1.f,1.f);
        uint j=bin*512+i;
        v+=sample*float2(bf(d+p[2],j),bf(d+p[2],j+257*512));
    }
    v=simd_sum(v);
    if(lane==0) a[p[1]+row*257+bin]=length(v);
}
kernel void av_logmel(ARGS) {
    uint i=tid.x;
    if(i<p[0]) a[p[1]+i]=log(max(1.e-5f,a[p[1]+i]));
}
kernel void av_skip(ARGS) {
    uint j=tid.x;
    if(j>=p[0]) return;
    int t=int(j/2)+21;
    float y=a[p[2]+j];
    for(int k=t%3;k<43;k+=3) {
        int i=clamp((t-k)/3,0,int(p[0]/6)-1);
        y+=clamp(a[p[1]+2*uint(i)+j%2],-1.f,1.f)*a[p[3]+k];
    }
    a[p[2]+j]=clamp(y,-1.f,1.f);
}
"""


def skip_filter():
    """Three polyphase sinc filters with a Hann window and a 0.99 rolloff."""
    for k in range(-21, 22):
        x = math.pi*k*.99/3
        sinc = math.sin(x)/x if k else 1.
        yield .99*sinc*math.cos(x/12)**2 if abs(x) < 6*math.pi else 0.


def _ref(m, key, *shape):
    return m.tensor(key, shape, ("BF16",))[0]


def _flat(m, kernel, n, *args):
    m.add(kernel, ((n+127)//128, 1, 1), 128, n, *args)


class AudioDecoder(Scratch):
    """Use a bounded convolution panel and reuse scratch between the three stages."""

    def __init__(self, tokens):
        super().__init__()
        from .ltx import MAX_FRAMES
        if type(tokens) is not int or not 1 <= tokens <= round(MAX_FRAMES*25/24):
            raise ValueError("invalid LTX audio token count")
        self.tokens = tokens
        self.steps = 4*tokens-3
        self.samples = self.steps*160
        # The largest intermediate is the 256-channel mel grid, or the
        # 16-channel high-rate waveform in the bandwidth extension network.
        size = max(tokens*16*512, self.steps*64*256, self.samples*3*16)
        self.x, self.y, self.z, self.tmp, self.sum = (self.alloc(size) for _ in range(5))
        self.high = self.alloc(2*size)
        self.panel_size = 1024*4096
        self.panel = self.alloc(self.panel_size)
        self.base = self.alloc(self.samples*2)
        self.final = self.alloc(self.samples*6)
        self.filter = self.alloc(43)

    def _conv(self, m, key, src, dst, rows, shape, gather, *, bias=True):
        out, c, *spatial = shape
        weight = _ref(m, key+".weight", *shape)
        width = c*math.prod(spatial)
        tile = self.panel_size//width
        for start in range(0, rows, tile):
            n = min(tile, rows-start)
            if gather is None:
                x = src+start*width
            else:
                kernel, *params = gather
                x = self.panel
                _flat(m, kernel, n*width, src, x, c, *params, start, rows)
            args = weight, x, dst+start*out, width, out, 1, n
            if width%32 == out%32 == 0:
                m.add("mm", (out//32, (n+31)//32, 1), 128, *args)
            else:
                m.add("mv", ((out+3)//4, n, 1), 128, *args)
        if bias:
            m.bias(key+".bias", rows, out, dst)

    def mel(self, m, pack, latent):
        if len(latent) != self.tokens*128:
            raise ValueError("invalid LTX audio latent dimensions")
        def stat(name):
            key = "audio_vae.per_channel_statistics."+name+"-of-means"
            _ref(m, key, 128)
            return list(decode_row("BF16", pack.read(pack.weights[key].span), 128))
        mean, std = stat("mean"), stat("std")
        m.put(self.y, (latent[t*128+i]*std[i]+mean[i] for t in range(self.tokens)
                       for f in range(16) for i in range(f, 128, 16)))
        h, bins, c = self.tokens, 16, 512
        prefix = "audio_vae.decoder."

        def conv(key, src, dst, channels, out, scale=1):
            self._conv(m, prefix+key+".conv", src, dst, (h*scale-scale+1)*bins*scale,
                       (out, channels, 3, 3), ("av_mel_patch", bins, scale))

        conv("conv_in", self.y, self.x, 8, c)
        for level, out in ((3, 512), (2, 512), (1, 256), (0, 128)):
            for j in range(2 if level == 3 else 3):
                key = f"mid.block_{j+1}." if level == 3 else f"up.{level}.block.{j}."
                m.norm(self.x, self.tmp, h*bins, c, silu=True)
                conv(key+"conv1", self.tmp, self.y, c, out)
                m.norm(self.y, self.tmp, h*bins, out, silu=True)
                conv(key+"conv2", self.tmp, self.z, out, out)
                residual = self.x
                if out != c:
                    self._conv(m, prefix+key+"nin_shortcut.conv", self.x, self.y,
                               h*bins, (out, c, 1, 1), None)
                    residual = self.y
                m.op(h*bins*out, 2, residual, self.x, self.z)
                c = out
            if level in (2, 1):
                conv(f"up.{level}.upsample.conv", self.x, self.y, c, c, 2)
                self.x, self.y = self.y, self.x
                h, bins = 2*h-1, 2*bins
        m.norm(self.x, self.tmp, h*bins, c, silu=True)
        conv("conv_out", self.tmp, self.y, c, 2)
        _flat(m, "av_channels", h*128, self.y, self.x)

    def activation(self, m, key, src, dst, n, c):
        up = _ref(m, key+".upsample.filter", 1, 1, 12)
        alpha = _ref(m, key+".act.alpha", c)
        beta = _ref(m, key+".act.beta", c)
        down = _ref(m, key+".downsample.lowpass.filter", 1, 1, 12)
        _flat(m, "av_snake", 2*n*c, src, self.high, c, up, alpha, beta)
        _flat(m, "av_down", n*c, self.high, dst, c, down)

    def vocoder(self, m, *, extend):
        if extend:
            root, n, c, rates = "vocoder.bwe_generator.", self.steps*2, 512, (6, 5, 2, 2, 2)
        else:
            root, n, c, rates = "vocoder.vocoder.", self.steps, 1536, (5, 2, 2, 2, 2, 2)

        def conv(key, src, dst, width, out, k, dilation=1, bias=True):
            self._conv(m, root+key, src, dst, n, (out, width, k),
                       ("av_wave_patch", k, dilation), bias=bias)

        conv("conv_pre", self.x, self.y, 128, c, 7)
        for level, rate in enumerate(rates):
            key = root+f"ups.{level}"
            k = rate+6 if rate >= 5 else 4
            weight = _ref(m, key+".weight", c, c//2, k)
            _flat(m, "av_transpose", n*rate*(c//2), self.y, self.x, weight, c, c//2, rate, k, n)
            n, c = n*rate, c//2
            m.bias(key+".bias", n, c, self.x)
            for j, kernel in enumerate((3, 7, 11)):
                block = f"resblocks.{level*3+j}."
                residual = self.x
                for i, dilation in enumerate((1, 3, 5)):
                    self.activation(m, root+block+f"acts1.{i}", residual, self.tmp, n, c)
                    conv(block+f"convs1.{i}", self.tmp, self.z, c, c, kernel, dilation)
                    self.activation(m, root+block+f"acts2.{i}", self.z, self.tmp, n, c)
                    conv(block+f"convs2.{i}", self.tmp, self.z, c, c, kernel)
                    m.op(n*c, 2, residual, self.y, self.z)
                    residual = self.y
                if not j:
                    m.op(n*c, 8, self.y, self.sum, bits(1.))
                else:
                    m.op(n*c, 2, self.sum, self.sum, self.y)
            m.op(n*c, 8, self.sum, self.y, bits(1/3))
            m.dev.run()
        self.activation(m, root+"act_post", self.y, self.tmp, n, c)
        conv("conv_post", self.tmp, self.final if extend else self.base, c, 2, 7, bias=False)

    def decode(self, m, pack, latent):
        m.put(self.filter, skip_filter())
        self.mel(m, pack, latent)
        self.vocoder(m, extend=False)
        prefix = "vocoder.mel_stft."
        basis = _ref(m, prefix+"stft_fn.forward_basis", 514, 1, 512)
        rows = self.samples//80*2
        m.add("av_spectrum", (257, rows, 1), 32, self.base, self.y, basis)
        mel = _ref(m, prefix+"mel_basis", 64, 257)
        m.add("mv", (16, rows, 1), 128, mel, self.y, self.x, 257, 64, 1, rows)
        _flat(m, "av_logmel", rows*64, self.x)
        self.vocoder(m, extend=True)
        _flat(m, "av_skip", self.samples*6, self.base, self.final, self.filter)
        pcm = m.get(self.final, self.samples*6)
        if not all(map(math.isfinite, pcm)):
            raise ArithmeticError("nonfinite LTX audio")
        return pcm
