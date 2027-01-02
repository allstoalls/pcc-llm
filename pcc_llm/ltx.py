"""Joint video and audio latent diffusion for the LTX-2.3 distilled GGUF."""

import math
import random
from array import array
from pathlib import Path

from .ltx_text import project
from .media_metal import Model, Scratch, bf16_pack, bits
from .muse_driver import flash_runner
from .packs import open_pack


MAX_FRAMES = 121
MAX_VIDEO_TOKENS = 2048
SIGMAS = (1., .99375, .9875, .98125, .975, .909375, .725, .421875, 0.)


def model_paths(root=None):
    base = Path(root) if root else Path.home()/"Library/Application Support/Atomic Chat/data/diffusion/models"
    shared = base/"shared"
    prefix = "ltx-2.3-22b-distilled"
    return (shared/"unsloth--gemma-3-12b-it-qat-GGUF/gemma-3-12b-it-qat-UD-Q4_K_XL.gguf",
            shared/"unsloth--LTX-2.3-GGUF"/(prefix+"_embeddings_connectors.safetensors"),
            base/"ltx-2"/(prefix+"-Q4_K_M.gguf"),
            shared/"unsloth--LTX-2.3-GGUF"/(prefix+"_video_vae.safetensors"),
            shared/"unsloth--LTX-2.3-GGUF"/(prefix+"_audio_vae.safetensors"))


KERNELS = r"""
kernel void ltx_gates(ARGS) {
    uint i=tid.x;
    if(i<p[0]) a[p[1]+i]*=2.f/(1.f+exp(-a[p[2]+i/p[3]]));
}
kernel void ltx_registers(ARGS) {
    uint i=tid.x+p[2];
    if(i<p[3]) a[p[1]+i]=reinterpret_cast<device const float *>(d+p[0])[i%p[4]];
}
"""


def frequencies(width, coordinates):
    """Split rotary frequencies across heads. The three spatial axes interleave."""
    axes = len(coordinates[0])
    n, padding = divmod(width//2, axes)
    scales = [math.pi/2*10000**(i/(n-1)) for i in range(n)]
    result = array("f")
    for pos in coordinates:
        result.extend([1., 0.]*padding)
        for scale in scales:
            for x in pos:
                phase = (2*x-1)*scale
                result.extend((math.cos(phase), math.sin(phase)))
    return result


def positions(width, height, frames):
    video = []
    for t in range(frames//8+1):
        center = (max(0, t*8-7)+t*8+1)/(2*24)
        video.extend((center/20, (y+.5)/64, (x+.5)/64)
                     for y in range(height//32) for x in range(width//32))
    audio = [((max(0, t*4-3)+t*4+1)/4000,) for t in range(round(frames*25/24))]
    return video, audio


class Attention:
    """One reusable work area for all 32-head attention and MLP blocks."""

    def __init__(self, net, rows):
        # The text connector has 1024 registers. Video may require more
        # queries and keys, but the text conditioning itself never grows.
        rows = max(1024, rows)
        self.q, self.k, self.v, self.out, self.y = (net.alloc(rows*4096) for _ in range(5))
        self.context = net.alloc(1024*4096)
        self.gates = net.alloc(rows*32)
        self.up = net.alloc(rows*16384)

    def attend(self, m, key, x, n, w, context, rows, dim, qpos=None, kpos=None):
        inner = min(w, dim)
        for name, buf, src, r, d in (("q", self.q, x, n, w), ("k", self.k, context, rows, dim),
                                     ("v", self.v, context, rows, dim)):
            m.linear(key+".to_"+name, r, d, inner, src, buf)
            if name != "v":
                m.norm(buf, buf, r, inner, key+"."+name+"_norm.weight", eps=1e-5)
                pe = qpos if name == "q" else kpos
                if pe is not None:
                    m.rotate(buf, r*32, 1, inner//32, pe, split=True)
        m.dense_attention(self.q, self.k, self.v, self.out, n, rows, 32, inner//32)
        m.linear(key+".to_gate_logits", n, w, 32, x, self.gates)
        m.add("ltx_gates", ((n*inner+127)//128, 1, 1), 128, n*inner, self.out, self.gates, inner//32)
        m.linear(key+".to_out.0", n, inner, w, self.out, self.y)

    def ff(self, m, prefix, x, n, w):
        m.linear(prefix+"ff.net.0.proj", n, w, 4*w, x, self.up)
        m.op(n*w*4, 10, self.up, self.up)
        m.linear(prefix+"ff.net.2", n, 4*w, w, self.up, self.y)

    def connect(self, m, kind, w, features, x, pe):
        key = kind+"_embeddings_connector."
        ref, _ = m.tensor(key+"learnable_registers", (128, w), ("F32",))
        m.put(x, features)
        m.put(pe, frequencies(w, [(t/4096,) for t in range(1024)]))
        m.add("ltx_registers", ((1024*w-len(features))//128, 1, 1), 128, ref, x, len(features), 1024*w, 128*w)
        for i in range(8):
            prefix = key+f"transformer_1d_blocks.{i}."
            m.norm(x, self.context, 1024, w)
            self.attend(m, prefix+"attn1", self.context, 1024, w, self.context, 1024, w, pe, pe)
            m.op(1024*w, 2, x, x, self.y)
            m.norm(x, self.context, 1024, w)
            self.ff(m, prefix, self.context, 1024, w)
            m.op(1024*w, 2, x, x, self.y)
        m.norm(x, x, 1024, w)
        m.dev.run()


class Stream:
    """The two transformer streams have different widths and share a noise level."""

    def __init__(self, net, video, n):
        self.kind, self.prefix, self.w = ("video", "", 4096) if video else ("audio", "audio_", 2048)
        self.gate = "a2v" if video else "v2a"
        w = self.w
        self.n = n
        self.latent = net.alloc(n*128)
        self.x, self.tmp, self.saved = (net.alloc(n*w) for _ in range(3))
        self.context = net.alloc(1024*w)
        self.pe = net.alloc(n*w)
        self.cross = net.alloc(n*2048)
        # The output modulation combines two copies of the same timestep.
        self.embedding = net.alloc(2*w)
        self.hidden, self.work = net.alloc(w), net.alloc(w)
        self.time, self.mods = (net.alloc(16*w) for _ in range(2))

    def start(self, m, t):
        p, w = self.prefix, self.w
        m.linear(p+"patchify_proj", self.n, 128, w, self.latent, self.x)
        for name, cols, index in [(p, 9, 0), (p+"prompt_", 2, 9),
                                  ("av_ca_"+self.kind+"_scale_shift_", 4, 11),
                                  ("av_ca_"+self.gate+"_gate_", 1, 15)]:
            key = name+"adaln_single."
            emb = key+"emb.timestep_embedder."
            m.linear(emb+"linear_1", 1, 256, w, t, self.work)
            m.op(w, 3, self.work, self.work)
            out = self.hidden if index else self.embedding
            m.linear(emb+"linear_2", 1, w, w, self.work, out)
            m.op(w, 3, out, self.work)
            m.linear(key+"linear", 1, w, cols*w, self.work, self.time+index*w)

    def block(self, m, a, key):
        p, n, w = key+self.prefix, self.n, self.w
        for name, cols, index in [(p+"scale_shift_table", 9, 0), (p+"prompt_scale_shift_table", 2, 9),
                                  (key+"scale_shift_table_a2v_ca_"+self.kind, 5, 11)]:
            ref, fmt = m.tensor(name, (cols, w))
            m.op(cols*w, 1, self.time+index*w, self.mods+index*w, ref, fmt, cols*w)
        d = self.mods
        m.norm(self.x, self.tmp, n, w, mod=(d+w, d))
        a.attend(m, p+"attn1", self.tmp, n, w, self.tmp, n, w, self.pe, self.pe)
        m.op(n*w, 6, self.x, self.x, a.y, d+2*w, w)
        m.norm(self.x, self.tmp, n, w, mod=(d+7*w, d+6*w))
        m.op(1024*w, 9, self.context, a.context, d+10*w, d+9*w, w)
        a.attend(m, p+"attn2", self.tmp, n, w, a.context, 1024, w)
        m.op(n*w, 6, self.x, self.x, a.y, d+8*w, w)
        m.norm(self.x, self.saved, n, w)

    def exchange(self, m, a, key, other, index):
        # Both directions must see the same two pre-exchange activations.
        for stream in (self, other):
            d = stream.mods+index*stream.w
            m.op(stream.n*stream.w, 9, stream.saved, stream.tmp, d, d+stream.w, stream.w)
        a.attend(m, key+other.kind+"_to_"+self.kind+"_attn", self.tmp, self.n, self.w,
                 other.tmp, other.n, other.w, self.cross, other.cross)
        m.op(self.n*self.w, 6, self.x, self.x, a.y, self.mods+15*self.w, self.w)

    def finish(self, m, a, key):
        n, w, d = self.n, self.w, self.mods
        m.norm(self.x, self.tmp, n, w, mod=(d+4*w, d+3*w))
        a.ff(m, key+self.prefix, self.tmp, n, w)
        m.op(n*w, 6, self.x, self.x, a.y, d+5*w, w)

    def velocity(self, m):
        w = self.w
        ref, fmt = m.tensor(self.prefix+"scale_shift_table", (2, w))
        m.op(w, 8, self.embedding, self.embedding+w, bits(1.))
        m.op(2*w, 1, self.embedding, self.mods, ref, fmt, 2*w)
        m.norm(self.x, self.tmp, self.n, w, center=True, mod=(self.mods+w, self.mods))
        m.linear(self.prefix+"proj_out", self.n, w, 128, self.tmp, self.latent)
        return m.get(self.latent, self.n*128)


class Denoiser(Scratch):
    def __init__(self, width, height, frames):
        super().__init__()
        dimensions(width, height, frames)
        self.coords = positions(width, height, frames)
        self.streams = [Stream(self, i == 0, len(c)) for i, c in enumerate(self.coords)]
        self.t = self.alloc(256)
        self.pe = self.alloc(1024*4096)
        self.attn = Attention(self, max(map(len, self.coords)))

    def sample(self, m, features, seed, progress=None):
        v, a = self.streams
        rng = random.Random(seed)
        state = []
        for s, coords, text in zip(self.streams, self.coords, features, strict=True):
            self.attn.connect(m, s.kind, s.w, text, s.context, self.pe)
            m.put(s.pe, frequencies(s.w, coords))
            m.put(s.cross, frequencies(2048, [(p[0],) for p in coords]))
            state.append(array("f", (rng.gauss(0, 1) for _ in range(128*s.n))))
        for step, (sigma, following) in enumerate(zip(SIGMAS, SIGMAS[1:])):
            m.put(self.t, (trig(sigma*1000*1e4**(-j/128))
                           for trig in (math.cos, math.sin) for j in range(128)))
            for s, x in zip(self.streams, state):
                m.put(s.latent, x)
                s.start(m, self.t)
            for layer in range(48):
                key = f"transformer_blocks.{layer}."
                for s in self.streams:
                    s.block(m, self.attn, key)
                v.exchange(m, self.attn, key, a, 11)
                a.exchange(m, self.attn, key, v, 13)
                for s in self.streams:
                    s.finish(m, self.attn, key)
            for s, x in zip(self.streams, state):
                velocity = s.velocity(m)
                if not all(map(math.isfinite, velocity)):
                    raise ArithmeticError("nonfinite LTX prediction")
                for i, dx in enumerate(velocity):
                    x[i] += (following-sigma)*dx
            if progress:
                progress(step+1, len(SIGMAS)-1)
        return state


def dimensions(width=256, height=160, frames=17):
    if any(type(v) is not int or not 128 <= v <= 512 or v%32 for v in (width, height)):
        raise ValueError("video dimensions must be multiples of 32 in 128..512")
    if type(frames) is not int or not 9 <= frames <= MAX_FRAMES or (frames-1)%8:
        raise ValueError(f"video frame count must be 8n+1 in 9..{MAX_FRAMES}")
    if (width//32)*(height//32)*(frames//8+1) > MAX_VIDEO_TOKENS:
        raise ValueError(f"reduce the size or frame count to fit {MAX_VIDEO_TOKENS} latent positions")


def generate(prompt, dest, *, width=256, height=160, frames=17, seed=42, audio=True,
             caption=None, folder=None, progress=None):
    """Generate a 24 fps MP4 with joint LTX stereo audio unless explicitly disabled."""
    from .ltx_audio import AudioDecoder, KERNELS as AUDIO
    from .ltx_vae import Decoder, VAE, encode_video

    dimensions(width, height, frames)
    if type(audio) is not bool or (caption is not None and (not isinstance(caption, str) or not caption.strip())):
        raise ValueError("expected boolean audio and nonempty caption text")
    if Path(dest).exists() or Path(dest).is_symlink():
        raise FileExistsError(dest)
    paths = model_paths(folder)
    for path in (paths if audio else paths[:4]):
        if not path.is_file():
            raise FileNotFoundError(path)
    with flash_runner() as (runner, _):
        features = project(paths, runner, prompt)
        net = Denoiser(width, height, frames)
        with open_pack(paths[2]) as pack:
            if pack.architecture != "ltxv":
                raise ValueError("expected an LTX-2.3 distilled checkpoint")
            with Model(pack, runner, net, KERNELS) as m:
                latent, sound = net.sample(m, features, seed, progress)
        decoder = Decoder(width, height, frames)
        with bf16_pack(paths[3]) as pack, Model(pack, runner, decoder, VAE) as m:
            pixels = decoder.decode(m, pack, latent)
        pcm = None
        if audio:
            audio_net = AudioDecoder(len(sound)//128)
            with bf16_pack(paths[4]) as vae, Model(vae, runner, audio_net, AUDIO) as m:
                pcm = audio_net.decode(m, vae, sound)
    encode_video(dest, width, height, pixels, pcm, caption)
