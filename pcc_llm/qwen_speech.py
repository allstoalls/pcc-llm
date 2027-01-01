"""Native Qwen3-TTS 1.7B CustomVoice synthesis from an audio.cpp GGUF."""

import math
import random
import struct
import wave
from array import array
from pathlib import Path

from .media_metal import Model, Scratch
from .media_transformer import TextTokens, angles, embedding
from .muse_driver import flash_runner
from .packs import open_pack
from .safetensors import json_object


TALKER = "model_weights/talker."
PREDICTOR = TALKER+"code_predictor."
DECODER = "speech_tokenizer_weights/decoder."


def default_path():
    return (Path.home()/"Library/Application Support/Atomic Chat/data/audio/models"
            /"qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf")


def assets(pack):
    meta = pack.metadata
    if (pack.architecture != "audiocpp" or meta.get("audiocpp.model_spec.family") != "qwen3_tts"):
        raise ValueError("expected an audio.cpp Qwen3-TTS GGUF")
    names = meta["audiocpp.tensor_names"]
    if len(names) != len(pack.weights) or len(set(names)) != len(names):
        raise ValueError("invalid audio tensor names")
    tensors = {}
    for i, (short, w) in enumerate(pack.weights.items()):
        if short not in (names[i], f"_audiocpp.{i}"):
            raise ValueError("audio tensor index mismatch")
        tensors[names[i]] = w
    pack.weights = tensors
    blob = meta["audiocpp.embedded_files.data"]
    files = meta["audiocpp.embedded_files.names"]
    starts = meta["audiocpp.embedded_files.offsets"]
    if (len(starts) != len(files)+1 or starts[0] != 0 or starts[-1] != len(blob)
            or starts != sorted(starts) or len(set(files)) != len(files)):
        raise ValueError("invalid audio bundle")
    data = {name: blob[starts[i]:starts[i+1]] for i, name in enumerate(files)}
    config = json_object(data["config.json"])
    if config.get("tts_model_type") != "custom_voice" or config["talker_config"]["hidden_size"] != 2048:
        raise ValueError("expected the 1.7B CustomVoice checkpoint")
    vocab = json_object(data["vocab.json"])
    if sorted(vocab.values()) != list(range(len(vocab))):
        raise ValueError("invalid Qwen3-TTS token indices")
    merges = data["merges.txt"].decode().splitlines()
    return config, TextTokens(sorted(vocab, key=vocab.get), [s for s in merges if s and not s.startswith("#version")])


KERNELS = r"""
kernel void add_scaled(ARGS) {
    uint i=tid.x;
    if (i<p[0]) a[p[1]+i]+=a[p[2]+i]*weight(d+p[3],p[4],i%p[5]);
}
kernel void snake(ARGS) {
    uint i=tid.x;
    if (i>=p[0]) return;
    float x=a[p[1]+i];
    uint j=i%p[3];
    float s=sin(x*exp(weight(d+p[4],0,j)));
    a[p[2]+i]=x+s*s/(exp(weight(d+p[5],0,j))+1.e-9f);
}
kernel void conv_audio(ARGS) {
    uint n=p[3],m=p[4],k=p[5],stride=p[6],dilation=p[7];
    uint t=g.y,c=g.x*4+sg;
    if(c>=m) return;
    auto w=reinterpret_cast<device const float *>(d+p[0]);
    float v=0;
    if(stride>1) {
        for(uint j=t%stride;j<k && j<=t;j+=stride) {
            uint src=p[1]+(t-j)/stride*n;
            for(uint h=lane;h<n;h+=32) v+=a[src+h]*w[(h*m+c)*k+j];
        }
    } else {
        for(uint j=0;j<k;++j) {
            uint age=(k-1-j)*dilation;
            if(t<age) continue;
            uint src=p[1]+(t-age)*n;
            if(p[8]) {
                if (!lane) v+=a[src+c]*w[c*k+j];
            } else {
                for(uint h=lane;h<n;h+=32) v+=a[src+h]*w[(c*n+h)*k+j];
            }
        }
    }
    v=simd_sum(v);
    if(!lane) a[p[2]+t*m+c]=v;
}
"""


class Stack:
    """The talker, residual code predictor and waveform decoder share attention."""

    def __init__(self, arena, name, width, mid, heads, kv, layers, cap, batch, codec=False):
        self.root, self.width, self.mid = name, width, mid
        self.heads, self.kv, self.layers = heads, kv, layers
        self.cap, self.batch = cap, batch
        self.codec = codec
        head = self.head = 64 if codec else 128
        self.x, self.y, self.z = [arena.alloc(width*batch) for _ in range(3)]
        self.q, self.out = [arena.alloc(heads*head*batch) for _ in range(2)]
        self.a, self.b = [arena.alloc(mid*batch) for _ in range(2)]
        self.keys = [arena.alloc(cap*kv*head) for _ in range(layers)]
        self.values = [arena.alloc(cap*kv*head) for _ in range(layers)]
        self.rope = arena.alloc(cap*head)

    def init(self, m):
        m.put(self.rope, angles(self.cap, self.head, 10000 if self.codec else 1.e6))

    def forward(self, m, n, pos):
        if n > self.batch or pos+n > self.cap:
            raise ValueError("speech sequence exceeds context")
        width, head = self.width, self.head
        eps = 1.e-5 if self.codec else 1.e-6

        def residual(key):
            if self.codec:
                ref, fmt = m.tensor(key+".scale", (width,))
                m.add("add_scaled", (n*width//128, 1, 1), 128, n*width, self.x, self.z, ref, fmt, width)
            else:
                m.op(n*width, 2, self.x, self.x, self.z)

        for i in range(self.layers):
            layer = self.root+f"layers.{i}."
            attn = layer+"self_attn."
            m.norm(self.x, self.y, n, width, layer+"input_layernorm.weight", eps=eps)
            off = pos*self.kv*head
            for part, heads, buf in (("q", self.heads, self.q), ("k", self.kv, self.keys[i]+off),
                                     ("v", self.kv, self.values[i]+off)):
                m.linear(attn+part+"_proj", n, width, heads*head, self.y, buf, bias=False)
                if part != "v":
                    if not self.codec:
                        m.norm(buf, buf, n*heads, head, attn+part+"_norm.weight")
                    m.rotate(buf, n, heads, head, self.rope+pos*head, split=True)
            m.attention(self.q, self.keys[i], self.values[i], self.out, n, self.heads, self.kv, head,
                        causal=True, past=pos)
            m.linear(attn+"o_proj", n, head*self.heads, width, self.out, self.z, bias=False)
            residual(layer+"self_attn_layer_scale")
            m.norm(self.x, self.y, n, width, layer+"post_attention_layernorm.weight", eps=eps)
            m.linear(layer+"mlp.gate_proj", n, width, self.mid, self.y, self.a, bias=False)
            m.linear(layer+"mlp.up_proj", n, width, self.mid, self.y, self.b, bias=False)
            m.op(n*self.mid, 5, self.a, self.a, self.b)
            m.linear(layer+"mlp.down_proj", n, self.mid, width, self.a, self.z, bias=False)
            residual(layer+"mlp_layer_scale")
        m.norm(self.x, self.y, n, width, self.root+"norm.weight", eps=eps)
        return self.y


class Talker(Scratch):
    def __init__(self, capacity):
        super().__init__()
        self.input = self.alloc(256*2048)
        self.tmp = self.alloc(256*2048)
        self.logits = self.alloc(3072)
        self.main = Stack(self, TALKER+"model.", 2048, 6144, 16, 8, 28, 256+capacity, 256)
        self.pred = Stack(self, PREDICTOR+"model.", 1024, 3072, 16, 8, 5, 16, 2)

    def prepare(self, m, pack, config, tok, text, speaker, language):
        ids = tok.encode(text)
        if not 1 <= len(ids) <= 230:
            raise ValueError("expected 1..230 speech text tokens")
        settings = config["talker_config"]
        prefix = [2155, 2156, 2157]
        if language != "auto":
            language_id = settings["codec_language_id"].get(language)
            if language_id is None:
                raise ValueError("unsupported speech language")
            prefix = [2154, 2156, language_id, 2157]
        if speaker not in settings["spk_id"]:
            raise ValueError("unknown CustomVoice speaker")
        prefix.append(settings["spk_id"][speaker])
        words = [config["tts_pad_token_id"], config["tts_bos_token_id"], config["tts_eos_token_id"],
                 config["im_start_token_id"], config["assistant_token_id"], *tok.encode("\n"), *ids]
        n = len(words)
        m.put(self.input, embedding(pack, TALKER+"model.text_embedding.weight", words))
        m.linear(TALKER+"text_projection.linear_fc1", n, 2048, 2048, self.input, self.tmp)
        m.op(n*2048, 3, self.tmp, self.tmp)
        m.linear(TALKER+"text_projection.linear_fc2", n, 2048, 2048, self.tmp, self.input)
        vectors = m.get(self.input, n*2048)
        pad, bos, eos = (vectors[i*2048:i*2048+2048] for i in range(3))
        prompt = vectors[3*2048:6*2048]
        speech = pad*len(prefix)+bos+vectors[6*2048:]+eos+pad
        control = prefix+[2148]*(len(ids)+2)+[2149]
        audio = embedding(pack, TALKER+"model.codec_embedding.weight", control)
        prompt.extend(x+y for x, y in zip(speech, audio, strict=True))
        return prompt, pad

    def codes(self, m, pack, prompt, pad, count, rng):
        self.main.init(m)
        self.pred.init(m)
        states = []
        pos = 0

        def sample(scores, first=False):
            if not all(map(math.isfinite, scores)):
                raise ArithmeticError("nonfinite speech scores")
            if first:
                for t in {s[0] for s in states}:
                    scores[t] *= 1.05 if scores[t] < 0 else 1/1.05
            top = sorted(range(2048), key=scores.__getitem__, reverse=True)[:50]
            if first and len(states) >= 2:
                top.append(2150)
            peak = max(scores[t] for t in top)
            return rng.choices(top, [math.exp((scores[t]-peak)/.9) for t in top])[0]

        for _ in range(count):
            n = len(prompt)//2048
            m.put(self.main.x, prompt)
            y = self.main.forward(m, n, pos)+(n-1)*2048
            m.linear(TALKER+"codec_head", 1, 2048, 3072, y, self.logits, bias=False)
            token = sample(m.get(self.logits, 3072), True)
            if token == 2150:
                return states
            pos += n
            frame = [token]
            row = embedding(pack, TALKER+"model.codec_embedding.weight", frame)
            prompt = array("f", (x+y for x, y in zip(row, pad)))
            row = m.get(y, 2048)+row
            for i in range(15):
                n = 1 if i else 2
                m.put(self.input, row)
                m.linear(PREDICTOR+"small_to_mtp_projection", n, 2048, 1024, self.input, self.pred.x)
                y = self.pred.forward(m, n, i+1 if i else 0)+(n-1)*1024
                m.linear(PREDICTOR+f"lm_head.{i}", 1, 1024, 2048, y, self.logits, bias=False)
                frame.append(sample(m.get(self.logits, 2048)))
                row = embedding(pack, PREDICTOR+f"model.codec_embedding.{i}.weight", [frame[-1]])
                for j, value in enumerate(row):
                    prompt[j] += value
            states.append(frame)
        raise RuntimeError("speech exceeded frame limit")


class Waveform(Scratch):
    def __init__(self, frames):
        super().__init__()
        self.frames = frames
        self.stack = Stack(self, DECODER+"pre_transformer.", 512, 1024, 16, 16, 8, frames, frames, codec=True)
        self.x, self.y, self.z = [self.alloc(frames*1920*96) for _ in range(3)]

    def quantized(self, m, pack, codes):
        for first in (True, False):
            prefix = DECODER+"quantizer.rvq_"+("first" if first else "rest")+"."
            rows = array("f", [0.])*(len(codes)*256)
            for i in range(1 if first else 15):
                base = prefix+f"vq.layers.{i}._codebook."
                counts = struct.unpack("<2048e", pack.read(pack.weights[base+"cluster_usage"].span))
                for j, frame in enumerate(codes):
                    index = frame[0 if first else i+1]
                    total = pack.read_row(base+"embedding_sum", index)
                    scale = 1/max(counts[index], 1e-5)
                    for k, value in enumerate(struct.unpack("<256e", total)):
                        rows[j*256+k] += scale*value
            m.put(self.z, rows)
            ref, fmt = m.tensor(prefix+"output_proj.weight", (512, 256, 1))
            m.add("mm", (16, (self.frames+31)//32, 1), 128,
                  ref, self.z, self.x if first else self.y, 256, 512, fmt, self.frames)
        m.op(self.frames*512, 2, self.x, self.x, self.y)

    def conv(self, m, key, src, dst, n, width, out, size, *, stride=1, dilation=1, depthwise=False):
        if stride > 1:
            shape = (width, out, size)
        elif out == 1:
            shape = (width, size)
        else:
            shape = (out, 1 if depthwise else width, size)
        ref, _ = m.tensor(key+".weight", shape, ("F32",))
        m.add("conv_audio", ((out+3)//4, n*stride, 1), 128, ref, src, dst,
              width, out, size, stride, dilation, int(depthwise))
        m.bias(key+".bias", n*stride, out, dst)

    def snake(self, m, name, n, width, src, dst):
        alpha, _ = m.tensor(name+".alpha", (width,), ("F32",))
        beta, _ = m.tensor(name+".beta", (width,), ("F32",))
        m.add("snake", ((n*width+127)//128, 1, 1), 128, n*width, src, dst, width, alpha, beta)

    def decode(self, m, pack, codes):
        self.stack.init(m)
        self.quantized(m, pack, codes)
        n = len(codes)
        self.conv(m, DECODER+"pre_conv.conv", self.x, self.y, n, 512, 1024, 3)
        m.linear(self.stack.root+"input_proj", n, 1024, 512, self.y, self.stack.x)
        h = self.stack.forward(m, n, 0)
        m.linear(self.stack.root+"output_proj", n, 512, 1024, h, self.x)
        for i in range(2):
            key = DECODER+f"upsample.{i}."
            self.conv(m, key+"0.conv", self.x, self.y, n, 1024, 1024, 2, stride=2)
            n *= 2
            key += "1."
            self.conv(m, key+"dwconv.conv", self.y, self.z, n, 1024, 1024, 7, depthwise=True)
            m.norm(self.z, self.z, n, 1024, key+"norm.weight", center=True)
            m.bias(key+"norm.bias", n, 1024, self.z)
            m.linear(key+"pwconv1", n, 1024, 4096, self.z, self.x)
            m.op(n*4096, 10, self.x, self.x)
            m.linear(key+"pwconv2", n, 4096, 1024, self.x, self.z)
            ref, fmt = m.tensor(key+"gamma", (1024,))
            m.add("add_scaled", (n*8, 1, 1), 128, n*1024, self.y, self.z, ref, fmt, 1024)
            self.x, self.y = self.y, self.x
        key = DECODER+"decoder."
        self.conv(m, key+"0.conv", self.x, self.y, n, 1024, 1536, 7)
        self.x, self.y = self.y, self.x
        width = 1536
        for i, stride in enumerate((8, 5, 4, 3), 1):
            base = key+f"{i}.block."
            self.snake(m, base+"0", n, width, self.x, self.y)
            self.conv(m, base+"1.conv", self.y, self.x, n, width, width//2, stride*2, stride=stride)
            n *= stride
            width //= 2
            for j, dilation in enumerate((1, 3, 9), 2):
                layer = base+str(j)+"."
                self.snake(m, layer+"act1", n, width, self.x, self.y)
                self.conv(m, layer+"conv1.conv", self.y, self.z, n, width, width, 7, dilation=dilation)
                self.snake(m, layer+"act2", n, width, self.z, self.y)
                self.conv(m, layer+"conv2.conv", self.y, self.z, n, width, width, 1)
                m.op(n*width, 2, self.x, self.x, self.z)
        self.snake(m, key+"5", n, width, self.x, self.y)
        self.conv(m, key+"6.conv", self.y, self.z, n, width, 1, 7)
        samples = m.get(self.z, n)
        if not all(map(math.isfinite, samples)):
            raise ArithmeticError("nonfinite waveform")
        return array("h", (round(max(-1., min(1., x))*32767) for x in samples))


def synthesize(text, *, path=None, speaker="ryan", language="auto", seed=42, max_frames=128):
    if not 2 <= max_frames <= 256:
        raise ValueError("expected 2..256 frames")
    with open_pack(path or default_path()) as pack, flash_runner() as (runner, _):
        config, tok = assets(pack)
        net = Talker(max_frames)
        with Model(pack, runner, net, KERNELS) as m:
            prompt, pad = net.prepare(m, pack, config, tok, text, speaker, language)
            codes = net.codes(m, pack, prompt, pad, max_frames, random.Random(seed))
        decoder = Waveform(len(codes))
        with Model(pack, runner, decoder, KERNELS) as m:
            return decoder.decode(m, pack, codes)


def write_wave(path, pcm):
    with Path(path).open("xb") as file, wave.open(file, "wb") as output:
        output.setparams((1, 2, 24000, 0, "NONE", ""))
        output.writeframes(pcm.tobytes())
