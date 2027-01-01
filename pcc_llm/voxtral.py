"""Voxtral Mini 3B 2507 transcription from mono 16 kHz PCM."""

import math
from array import array
from pathlib import Path

from .media_metal import Model, Scratch
from .media_transformer import TextTokens, Transformer, embedding
from .muse_driver import flash_runner
from .packs import open_pack


def default_dir():
    return (Path.home()/"Library/Application Support/Atomic Chat/data/llamacpp/models"
            /"ggml-org/Voxtral-Mini-3B-2507-Q4_K_M")


AUDIO = r"""
kernel void spectrum(ARGS) {
    uint bin=g.x, frame=g.y;
    float2 v=0;
    for(uint i=lane;i<400;i+=32) {
        int pos=int(frame*160+i)-200;
        if (pos<0) pos=-pos;
        if (pos>=480000) pos=959998-pos;
        uint j=p[1]+(bin*400+i)*2;
        v+=a[p[0]+pos]*float2(a[j],a[j+1]);
    }
    v=simd_sum(v);
    if(!lane) a[p[2]+frame*201+bin]=dot(v,v);
}
kernel void mel(ARGS) {
    float s=0;
    for(uint i=lane;i<201;i+=32) s+=a[p[0]+201*g.y+i]*a[p[1]+g.x*201+i];
    s=simd_sum(s);
    if(!lane) a[p[2]+g.y*128+g.x]=log10(max(s,1.e-10f));
}
kernel void logscale(ARGS) {
    float v=-INFINITY;
    for(uint j=lane;j<128*3000;j+=32) v=max(v,a[p[0]+j]);
    v=simd_max(v);
    if(!lane) a[p[1]]=v-8;
}
kernel void scale_mel(ARGS) {
    uint i=p[0]+tid.x;
    a[i]=(max(a[i],a[p[1]])+4)*.25f;
}
kernel void audio_conv(ARGS) {
    uint row=g.x*4+sg, cols=p[3];
    auto b=d+p[0]+row*cols*6;
    float v=0;
    for(uint j=lane;j<cols;j+=32) {
        for(int k=-1;k<=1;k++) {
            int x=int(g.y*p[4])+k;
            if(x>=0 && x<3000) v+=a[p[1]+x*cols+j]*h16(b+2*(3*j+k+1));
        }
    }
    v=simd_sum(v);
    if(!lane) a[p[2]+g.y*1280+row]=v;
}
kernel void add_position(ARGS) {
    a[p[0]+tid.x]+=weight(d+p[1],p[2],tid.x);
}
"""


def mel_filters():
    """Slaney triangular filters on the 201 nonnegative FFT bins."""
    scale = math.log(6.4)/27
    ceiling = 15+math.log(8)/scale
    edges = [x*200/3 if x < 15 else 1000*math.exp((x-15)*scale)
             for x in (i*ceiling/129 for i in range(130))]
    result = array("f")
    for a, b, c in zip(edges, edges[1:], edges[2:]):
        for f in range(0, 8001, 40):
            result.append(2/(c-a)*max(0., min((f-a)/(b-a), (c-f)/(c-b))))
    return result


def window():
    values = array("f")
    for k in range(201):
        for i in range(400):
            phi = math.tau*i/400
            w = 0.5-0.5*math.cos(phi)
            values.extend((w*math.cos(k*phi), w*math.sin(k*phi)))
    return values


class AudioEncoder(Scratch):
    def __init__(self):
        super().__init__()
        self.pcm = self.alloc(480000)
        self.window = self.alloc(201*400*2)
        self.filters = self.alloc(128*201)
        self.fft = self.alloc(3000*201)
        self.mel = self.alloc(3000*128)
        self.floor = self.alloc(1)
        self.conv = self.alloc(3000*1280)
        self.x, self.y, self.q, self.k, self.v, self.o = [self.alloc(1500*1280) for _ in range(6)]
        self.ffn = self.alloc(1500*5120)

    def encode(self, m, pcm):
        if not 0 < len(pcm) <= 480000:
            raise ValueError("expected up to 30 seconds of 16 kHz PCM")
        raw = array("f", (s/32768. for s in pcm))
        raw.extend(array("f", [0.])*(480000-len(pcm)))
        m.put(self.pcm, raw)
        m.put(self.window, window())
        m.put(self.filters, mel_filters())
        m.add("spectrum", (201, 3000, 1), 32, self.pcm, self.window, self.fft)
        m.add("mel", (128, 3000, 1), 32, self.fft, self.filters, self.mel)
        m.add("logscale", (1, 1, 1), 32, self.mel, self.floor)
        m.add("scale_mel", (3000, 1, 1), 128, self.mel, self.floor)
        for stride, width, src, dst in ((1, 128, self.mel, self.conv), (2, 1280, self.conv, self.x)):
            key = f"a.conv1d.{stride}"
            ref, _ = m.tensor(key+".weight", (1280, width, 3), ("F16",))
            rows = 3000//stride
            m.add("audio_conv", (320, rows, 1), 128, ref, src, dst, width, stride)
            bias, fmt = m.tensor(key+".bias", (1280, 1))
            m.op(rows*1280, 1, dst, dst, bias, fmt, 1280)
            m.op(rows*1280, 10, dst, dst)
        ref, fmt = m.tensor("a.position_embd.weight", (1500, 1280))
        m.add("add_position", (15000, 1, 1), 128, self.x, ref, fmt)

        def norm(key):
            m.norm(self.x, self.y, 1500, 1280, key+".weight", center=True, eps=1e-5)
            m.bias(key+".bias", 1500, 1280, self.y)

        for i in range(32):
            name = f"a.blk.{i}."
            norm(name+"ln1")
            for suffix, dst in (("q", self.q), ("k", self.k), ("v", self.v)):
                m.linear(name+"attn_"+suffix, 1500, 1280, 1280, self.y, dst, bias=suffix != "k")
            m.attention(self.q, self.k, self.v, self.o, 1500, 20, 20, 64)
            m.linear(name+"attn_out", 1500, 1280, 1280, self.o, self.y)
            m.op(1500*1280, 2, self.x, self.x, self.y)
            norm(name+"ln2")
            m.linear(name+"ffn_up", 1500, 1280, 5120, self.y, self.ffn)
            m.op(1500*5120, 10, self.ffn, self.ffn)
            m.linear(name+"ffn_down", 1500, 5120, 1280, self.ffn, self.y)
            m.op(1500*1280, 2, self.x, self.x, self.y)
        norm("a.post_ln")
        m.linear("mm.a.mlp.1", 375, 5120, 3072, self.y, self.x, bias=False)
        m.op(375*3072, 10, self.x, self.x)
        m.linear("mm.a.mlp.2", 375, 3072, 3072, self.x, self.y, bias=False)
        return m.get(self.y, 375*3072)


def decode(model, net, pack, tokenizer, features, language, logits, count):
    prefix = embedding(pack, "token_embd.weight", (1, 3, 25))
    prefix.extend(features)
    lang = tokenizer.encode("lang:"+language) if language else []
    prefix.extend(embedding(pack, "token_embd.weight", [4, *lang, 34]))
    pos, result = 0, []
    for _ in range(count):
        n = len(prefix)//3072
        y = net.forward(model, prefix, pos)
        model.linear("output", 1, 3072, 131072, y+(n-1)*3072, logits, bias=False)
        scores = model.get(logits, 131072)
        token = max(range(len(scores)), key=scores.__getitem__)
        if not math.isfinite(scores[token]):
            raise RuntimeError("nonfinite Voxtral logits")
        if token == 2:
            return tokenizer.decode(result).strip()
        if token < 1000:
            raise RuntimeError(f"unexpected Voxtral control token {token}")
        result.append(token)
        prefix = embedding(pack, "token_embd.weight", [token])
        pos += n
    raise RuntimeError("Voxtral transcript exceeded output limit")


def transcribe(chunks, directory=None, *, language=None, count=512):
    """Transcribe successive PCM chunks, reusing weights with fresh state."""
    root = Path(directory) if directory else default_dir()
    if not 1 <= count <= 1024 or (language and (len(language) != 2 or not language.isascii()
                                                or not language.isalpha())):
        raise ValueError("expected two-letter language code and output limit in 1..1024")
    audio = AudioEncoder()
    net = Transformer(400+count, 400, 3072, 32, 8, 8192, 30, 1.e8, split=False)
    logits = net.alloc(131072)
    with open_pack(root/"mmproj.gguf") as encoder, open_pack(root/"model.gguf") as pack:
        if (encoder.metadata.get("clip.projector_type") != "voxtral"
                or pack.metadata.get("tokenizer.ggml.pre") != "tekken"):
            raise ValueError("expected Voxtral Mini 3B 2507 and its audio projector")
        tok = TextTokens(pack.metadata["tokenizer.ggml.tokens"], pack.metadata["tokenizer.ggml.merges"])
        with flash_runner() as (runner, _), Model(encoder, runner, audio, AUDIO) as enc, Model(pack, runner, net) as lm:
            for pcm in chunks:
                yield decode(lm, net, pack, tok, audio.encode(enc, pcm), language, logits, count)
