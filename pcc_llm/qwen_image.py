"""Text-to-image inference for the local Qwen-Image Q4_K_M checkpoint."""

import math
import random
import struct
import zlib
from array import array
from pathlib import Path

from .media_metal import Model, Scratch, bf16_pack
from .media_transformer import TextTokens, Transformer, embedding
from .muse_driver import flash_runner
from .packs import open_pack


def model_paths(root=None):
    folder = Path(root) if root else Path.home()/"Library/Application Support/Atomic Chat/data/diffusion/models"
    return (folder/"shared/unsloth--Qwen2.5-VL-7B-Instruct-GGUF/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
            folder/"qwen-image/qwen-image-Q4_K_M.gguf",
            folder/"shared/unsloth--Qwen-Image-ComfyUI/qwen_image_vae.safetensors")


def prompt_ids(tok, prompt):
    start, end = tok.vocab["<|im_start|>"], tok.vocab["<|im_end|>"]
    system = ("system\nDescribe the image by detailing the color, shape, size, texture, quantity, "
              "text, spatial relationships of the objects and background:")
    prefix = [start, *tok.encode(system), end, *tok.encode("\n"), start, *tok.encode("user\n")]
    if len(prefix) != 34:
        raise ValueError("unexpected Qwen2.5-VL prompt encoding")
    return prefix+[*tok.encode(prompt), end, *tok.encode("\n"), start, *tok.encode("assistant\n")]


def position_table(h, w, text):
    table = array("f")
    start = max(h, w)//2
    for i in range(text+h*w):
        axes = (start+i,)*3 if i < text else (0, (i-text)//w-h//2, (i-text)%w-w//2)
        for pos, dim in zip(axes, (16, 56, 56)):
            for j in range(0, dim, 2):
                angle = pos*10000**(-j/dim)
                table.extend((math.cos(angle), math.sin(angle)))
    return table


def timestep(t):
    angles = [t*1000*10000**(-i/128) for i in range(128)]
    return [fn(v) for fn in (math.cos, math.sin) for v in angles]


def schedule(steps, shift):
    if not 1 <= steps <= 100 or not 0 < shift <= 20:
        raise ValueError("expected 1..100 steps and a positive flow shift up to 20")
    return [shift*i/(steps+(shift-1)*i) for i in range(steps, -1, -1)]


class Denoiser(Scratch):
    """Two streams share joint attention but have separate modulation."""

    def __init__(self, patches, text):
        super().__init__()
        self.image = self.alloc(patches*64)
        self.context = self.alloc(text*3584)
        self.t = self.alloc(256)
        self.time = self.alloc(3072)
        self.rope = self.alloc((patches+text)*128)
        # Classifier-free guidance visits the same noise level twice.
        # Keep the 60 pairs of modulation vectors for the second pass.
        self.img_mod, self.txt_mod = self.alloc(60*6*3072), self.alloc(60*6*3072)
        self.step = None
        self.tables = {}
        self.txt = self.alloc(text*3072)
        self.img = self.alloc(patches*3072)
        self.q, self.k, self.v, self.out = [self.alloc((patches+text)*3072) for _ in range(4)]
        n = max(patches, text)
        self.tmp = self.alloc(n*3584)
        self.ff = self.alloc(n*12288)

    def predict(self, m, noise, context, t, h, w):
        text, patches = len(context)//3584, h*w
        total = text+patches
        m.put(self.image, noise)
        m.put(self.context, context)
        if (h, w, text) not in self.tables:
            self.tables[h, w, text] = position_table(h, w, text)
        m.put(self.rope, self.tables[h, w, text])
        reuse = self.step == (m, t)
        self.step = None
        if not reuse:
            m.put(self.t, timestep(t))
            key = "time_text_embed.timestep_embedder."
            m.linear(key+"linear_1", 1, 256, 3072, self.t, self.tmp)
            m.op(3072, 3, self.tmp, self.tmp)
            m.linear(key+"linear_2", 1, 3072, 3072, self.tmp, self.time)
            m.op(3072, 3, self.time, self.time)
        m.linear("img_in", patches, 64, 3072, self.image, self.img)
        m.norm(self.context, self.tmp, text, 3584, "txt_norm.weight")
        m.linear("txt_in", text, 3584, 3072, self.tmp, self.txt)
        streams = (("txt", self.txt, self.txt_mod, text, 0), ("img", self.img, self.img_mod, patches, text*3072))
        for layer in range(60):
            k = f"transformer_blocks.{layer}."
            for kind, x, base, rows, off in streams:
                mods = base+layer*18432
                if not reuse:
                    m.linear(k+kind+"_mod.1", 1, 3072, 18432, self.time, mods)
                m.norm(x, self.tmp, rows, 3072, center=True, mod=(mods+3072, mods))
                for label, dst in (("q", self.q), ("k", self.k), ("v", self.v)):
                    proj = "add_"+label+"_proj" if kind == "txt" else "to_"+label
                    m.linear(k+"attn."+proj, rows, 3072, 3072, self.tmp, dst+off)
                    if label != "v":
                        norm = "norm_added_" if kind == "txt" else "norm_"
                        m.norm(dst+off, dst+off, rows*24, 128, k+"attn."+norm+label+".weight")
            for buf in (self.q, self.k):
                m.rotate(buf, total, 24, 128, self.rope)
            m.dense_attention(self.q, self.k, self.v, self.out, total, total, 24, 128)
            for kind, x, base, rows, off in streams:
                mods = base+layer*18432
                proj = "to_add_out" if kind == "txt" else "to_out.0"
                m.linear(k+"attn."+proj, rows, 3072, 3072, self.out+off, self.tmp)
                m.op(rows*3072, 6, x, x, self.tmp, mods+6144, 3072)
                m.norm(x, self.tmp, rows, 3072, center=True, mod=(mods+4*3072, mods+3*3072))
                m.linear(k+kind+"_mlp.net.0.proj", rows, 3072, 12288, self.tmp, self.ff)
                m.op(rows*12288, 4, self.ff, self.ff)
                m.linear(k+kind+"_mlp.net.2", rows, 12288, 3072, self.ff, self.tmp)
                m.op(rows*3072, 6, x, x, self.tmp, mods+5*3072, 3072)
        m.linear("norm_out.linear", 1, 3072, 6144, self.time, self.ff)
        m.norm(self.img, self.tmp, patches, 3072, center=True, mod=(self.ff, self.ff+3072))
        m.linear("proj_out", patches, 3072, 64, self.tmp, self.image)
        image = m.get(self.image, patches*64)
        self.step = m, t
        return image


def png(rgb, size):
    def chunk(kind, data):
        return struct.pack(">I", len(data))+kind+data+struct.pack(">I", zlib.crc32(kind+data))

    if len(rgb) != size*size*3:
        raise ValueError("invalid RGB byte count")
    scan = b"".join(b"\0"+rgb[i:i+size*3] for i in range(0, len(rgb), size*3))
    header = struct.pack(">2I5B", size, size, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR", header)+chunk(b"IDAT", zlib.compress(scan))+chunk(b"IEND", b"")


def conditioning(pack, runner, prompts):
    if pack.architecture != "qwen2vl":
        raise ValueError("expected Qwen2.5-VL 7B")
    tok = TextTokens(pack.metadata["tokenizer.ggml.tokens"], pack.metadata["tokenizer.ggml.merges"])
    ids = [prompt_ids(tok, prompt) for prompt in prompts]
    length = max(map(len, ids))
    if length > 546:
        raise ValueError("Qwen-Image prompt too long")
    net = Transformer(length, length, 3584, 28, 4, 18944, 28, 1.e6, split=True)
    result = []
    with Model(pack, runner, net) as model:
        for seq in ids:
            output = net.forward(model, embedding(pack, "token_embd.weight", seq))
            result.append(model.get(output+34*3584, (len(seq)-34)*3584))
    return result


def guided(positive, negative, scale):
    """Rescale classifier-free guidance per image patch."""
    result = array("f")
    for i in range(0, len(positive), 64):
        x, y = positive[i:i+64], negative[i:i+64]
        g = [b+scale*(a-b) for a, b in zip(x, y)]
        r = math.sqrt(sum(v*v for v in x)/max(sum(v*v for v in g), 1e-20))
        result.extend(v*r for v in g)
    return result


def generate(prompt, *, folder=None, size=512, steps=20, scale=3., seed=42, negative="", progress=None):
    """Return a square PNG. Weights are released between the three stages."""
    from .qwen_vae import Decoder, VAE

    if not prompt.strip() or size%16 or not 128 <= size <= 1024 or not 1 <= scale <= 12:
        raise ValueError("expected text, size 128..1024 divisible by 16 and guidance 1..12")
    paths = model_paths(folder)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    side = size//16
    rng = random.Random(seed)
    x = array("f", (rng.gauss(0, 1) for _ in range(side*side*64)))
    sigmas = schedule(steps, 3.)
    with flash_runner() as (runner, _):
        with open_pack(paths[0]) as text:
            contexts = conditioning(text, runner, [prompt, negative] if scale > 1 else [prompt])
        net = Denoiser(side**2, max(map(len, contexts))//3584)
        with open_pack(paths[1]) as pack, Model(pack, runner, net) as model:
            if pack.architecture != "qwen_image":
                raise ValueError("expected Qwen-Image")
            for i, (t, following) in enumerate(zip(sigmas, sigmas[1:])):
                velocity = net.predict(model, x, contexts[0], t, side, side)
                if scale > 1:
                    other = net.predict(model, x, contexts[1], t, side, side)
                    velocity = guided(velocity, other, scale)
                if not all(map(math.isfinite, velocity)):
                    raise ArithmeticError("nonfinite Qwen-Image prediction")
                x = array("f", (v+(following-t)*delta for v, delta in zip(x, velocity)))
                if progress:
                    progress(i+1, steps)
        decoder = Decoder(size)
        with bf16_pack(paths[2]) as vae, Model(vae, runner, decoder, VAE) as model:
            return png(decoder.decode(model, x), size)
