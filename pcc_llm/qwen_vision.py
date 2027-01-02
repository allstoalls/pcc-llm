"""Qwen4 still-image encoder, spatial merger and prompt positions."""

from array import array
from contextlib import ExitStack
from math import cos, isqrt, sin
from pathlib import Path

from .media_metal import Model, Scratch
from .muse_driver import flash_runner
from .packs import open_pack
from .qwen4_metal import MAX_CONTEXT


VISION = r"""
kernel void separate_heads(ARGS) {
    uint j=tid.x;
    if (j>=p[2]) return;
    for(uint k=0;k<3;++k) a[p[1]+k*p[2]+j]=a[p[0]+(j/1152)*3456+k*1152+j%1152];
}
kernel void spatial_positions(ARGS) {
    uint j=tid.x, w=p[2], token=j/1152, c=j%1152;
    float y=float(token/4/(w/2)*2+(token/2)%2)*47.f/float(p[3]-1);
    float x=float((token/4%(w/2))*2+token%2)*47.f/float(w-1);
    float value=0;
    for(uint i=0;i<4;++i) {
        uint row=min(uint(y)+i/2,47u), col=min(uint(x)+i%2,47u);
        float v=(i/2==0 ? 1.f-(y-floor(y)) : y-floor(y));
        v*= (i%2==0 ? 1.f-(x-floor(x)) : x-floor(x));
        value+=v*weight(d+p[1],0,(row*48+col)*1152+c);
    }
    a[p[0]+j]+=value;
}
"""


def patches(path, side):
    from PIL import Image, ImageOps

    with Image.open(path) as f:
        src = ImageOps.exif_transpose(f).convert("RGB")
    factor = side/max(src.size)
    w, h = (max(2, round(n*factor/32)*2) for n in src.size)
    src = src.resize((16*w, 16*h), Image.Resampling.BICUBIC)
    data, table = array("f"), array("f")
    for block in range(w*h//4):
        for i in range(4):
            y, x = (block//(w//2))*2+i//2, (block%(w//2))*2+i%2
            tile = src.crop((16*x, 16*y, 16*x+16, 16*y+16))
            for plane in tile.split():
                data.extend(b/127.5-1 for b in plane.tobytes())
            angles = [v*10000**(-i/18) for v in (y, x) for i in range(18)]
            for phi in angles:
                table.extend((cos(phi), sin(phi)))
    return data, table, w, h


class Vision(Scratch):
    def __init__(self, n):
        super().__init__()
        self.x, self.y, self.z = [self.alloc(n*1152) for _ in range(3)]
        self.table = self.alloc(n*72)
        self.qkv = self.alloc(n*3456)
        self.tmp = self.alloc(n*4304)

    def encode(self, m, pixels, angles, width, height):
        n, size = width*height, width*height*1152
        m.put(self.table, angles)
        m.put(self.tmp, pixels)
        for suffix, dst in (("", self.x), (".1", self.y)):
            ref, fmt = m.tensor("v.patch_embd.weight"+suffix, (1152, 3, 16, 16))
            m.add("mm", (36, (n+31)//32, 1), 128, ref, self.tmp, dst, 768, 1152, fmt, n)
        m.op(size, 2, self.x, self.x, self.y)
        m.bias("v.patch_embd.bias", n, 1152, self.x)
        pos, _ = m.tensor("v.position_embd.weight", (2304, 1152), ("F32",))
        m.add("spatial_positions", (size//128, 1, 1), 128, self.x, pos, width, height)

        def norm(key):
            m.norm(self.x, self.y, n, 1152, key+".weight", center=True)
            m.bias(key+".bias", n, 1152, self.y)

        for i in range(27):
            layer = f"v.blk.{i}."
            norm(layer+"ln1")
            m.linear(layer+"attn_qkv", n, 1152, 3456, self.y, self.tmp)
            m.add("separate_heads", (size//128, 1, 1), 128, self.tmp, self.qkv, size)
            for buf in (self.qkv, self.qkv+size):
                m.rotate(buf, n, 16, 72, self.table, split=True)
            m.attention(self.qkv, self.qkv+size, self.qkv+2*size, self.y, n, 16, 16, 72)
            m.linear(layer+"attn_out", n, 1152, 1152, self.y, self.z)
            m.op(size, 2, self.x, self.x, self.z)
            norm(layer+"ln2")
            m.linear(layer+"ffn_up", n, 1152, 4304, self.y, self.tmp)
            m.op(n*4304, 10, self.tmp, self.tmp)
            m.linear(layer+"ffn_down", n, 4304, 1152, self.tmp, self.z)
            m.op(size, 2, self.x, self.x, self.z)
        norm("v.post_ln")
        m.linear("mm.0", n//4, 4608, 4608, self.y, self.x)
        m.op(size, 10, self.x, self.x)
        m.linear("mm.2", n//4, 4608, 2048, self.x, self.y)
        return m.get(self.y, n//4*2048)


def visual_prompt(pack, tok, prompt, paths, *, side=320, cache=True, budget=MAX_CONTEXT):
    if not paths or not 128 <= side <= 768:
        raise ValueError("expected images with a long edge of 128..768 pixels")
    ids = tok.chat([{"role": "user", "content": ""}])
    at = len(ids)-1-ids[::-1].index(tok.controls["<|im_end|>"])
    words = tok.encode(prompt)
    available = budget-len(ids)-len(words)-2*len(paths)
    # Reserve output and text tokens before running the vision projector.
    # A merged patch covers 32x32 pixels. Bound the worst-case square.
    if available < 16*len(paths):
        raise ValueError("too many images or frames for the remaining Qwen4 context")
    side = min(side, 32*isqrt(available//len(paths)))
    marker = tok.controls["<|image_pad|>"]
    tokens, tail = ids[:at], ids[at:]
    positions = [(i, i, i, None) for i in range(at)]
    pos = at
    path = Path(pack.sources[0].stream.name).with_name("mmproj.gguf")
    with open_pack(path) as vision, flash_runner(cache=cache) as (runner, _), ExitStack() as stack:
        if vision.metadata.get("clip.projector_type") != "qwen3vl_merger":
            raise ValueError("expected the Qwen4 vision projector")
        previous = None
        for image in paths:
            data, angles, w, h = patches(image, side)
            if previous != (w, h):
                stack.close()
                net = Vision(w*h)
                m = stack.enter_context(Model(vision, runner, net, VISION))
                previous = w, h
            emb = net.encode(m, data, angles, w, h)
            tokens.append(tok.controls["<|vision_start|>"])
            positions.append((pos, pos, pos, None))
            pos += 1
            for j in range(w*h//4):
                tokens.append(marker)
                positions.append((pos, pos+j//(w//2), pos+j%(w//2), emb[j*2048:(j+1)*2048]))
            pos += max(w, h)//2
            tokens.append(tok.controls["<|vision_end|>"])
            positions.append((pos, pos, pos, None))
            pos += 1
    for token in words+tail:
        tokens.append(token)
        positions.append((pos, pos, pos, None))
        pos += 1
    return tokens, positions
