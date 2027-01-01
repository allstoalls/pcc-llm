"""Direct text inference from the two MLX affine 8-bit Qwen3.5-9B shards."""

import math
import struct
from array import array
from contextlib import ExitStack
from pathlib import Path

from .flash_layout import DenseRef
from .flash_stream import FlashDevice
from .media_transformer import TextTokens
from .muse_driver import flash_runner
from .packs import _File
from .qwen4_kernels import SOURCE, NAMES
from .safetensors import MAX_HEADER_BYTES, json_object


EXTRA = r"""
inline float bfword(device const uchar *b, uint offset, uint j) {
    auto v=b+FILE_SHIFT+4ul*offset+2*j;
    return as_type<float>((uint(v[0])<<16) | (uint(v[1])<<24));
}
kernel void affine(ARGS) {
    uint r=g.x*4+sg,n=p[3];
    auto row=d+FILE_SHIFT+4ul*p[0]+ulong(r)*n;
    auto x=reinterpret_cast<device const float4 *>(arena+p[1]);
    float sum=0;
    for(uint j=lane*4;j<n;j+=128) {
        uint group=r*(n/64)+j/64;
        float4 code=float4(*reinterpret_cast<device const packed_uchar4 *>(row+j));
        sum+=dot(x[j/4],code*bfword(d,p[4],group)+bfword(d,p[5],group));
    }
    sum=simd_sum(sum);
    if(!lane) arena[p[2]+r]=sum;
}
kernel void mlx_norm(ARGS) {
    auto x=arena+p[0]+g.x*p[4];
    auto y=arena+p[1]+g.x*p[3];
    float s=norm_scale(x,p[3],lane,false);
    for(uint j=lane;j<p[3];j+=32) {
        float z=x[j]*bfword(d,p[2],j)*s;
        if(p[5]) {
            float gate=arena[p[5]+g.x*p[3]+j];
            z*=gate*sigmoid(gate);
        }
        y[j]=z;
    }
}
kernel void mlx_conv(ARGS) {
    uint j=tid.x,pos=p[3];
    float x=arena[p[0]+j],s=0;
    for(uint tap=0;tap<4;++tap) {
        uint age=3-tap;
        if(pos>=age) s+=bfword(d,p[2],4*j+tap)*(age ? arena[p[1]+(pos-age)%3*8192+j] : x);
    }
    arena[p[1]+(pos%3)*8192+j]=x;
    arena[p[0]+j]=s*sigmoid(s);
}
kernel void mlx_delta(ARGS) {
    uint h=g.x;
    auto x=arena+p[0]+128*h;
    float s=norm_scale(x,128,lane,false)*rsqrt(128.f);
    for(uint j=lane;j<128;j+=32) x[j]*=s;
    if(!lane) {
        auto ba=arena+p[1];
        float u=ba[h+32]+bfword(d,p[2],h);
        auto w=d+FILE_SHIFT+4ul*(p[3]+h);
        float decay=exp(as_type<float>(uint(w[0])|(uint(w[1])<<8)|(uint(w[2])<<16)|(uint(w[3])<<24)));
        ba[h]=sigmoid(ba[h]);
        ba[h+32]=exp(-decay*(max(u,0.f)+log(1.f+exp(-abs(u)))));
    }
}
kernel void mlx_rope(ARGS) {
    auto x=arena+p[0]+g.x*256;
    float angle=float(p[1])*pow(1.e7f,-float(lane)/32.f);
    float lo=x[lane],hi=x[lane+32];
    x[lane]=lo*cos(angle)-hi*sin(angle);
    x[lane+32]=hi*cos(angle)+lo*sin(angle);
}
kernel void mlx_add(ARGS) {
    arena[p[0]+tid.x]+=arena[p[1]+tid.x];
}
"""


def _index(source):
    n = struct.unpack("<Q", source.read_at(0, 8))[0]
    if n > MAX_HEADER_BYTES:
        raise ValueError("oversized MLX index")
    meta = json_object(source.read_at(8, n))
    meta.pop("__metadata__", None)
    pos = 0
    tensors = {}
    for key, record in sorted(meta.items(), key=lambda pair: pair[1]["data_offsets"][0]):
        start, end = record["data_offsets"]
        dtype, shape = record["dtype"], tuple(record["shape"])
        size = {"BF16": 2, "U32": 4, "F32": 4}.get(dtype)
        if (not size or start != pos or min(shape) < 1 or start%4
                or end-start != size*math.prod(shape) or end > source.size-8-n):
            raise ValueError(f"invalid MLX tensor {key}")
        tensors[key.removeprefix("language_model.")] = (dtype, shape, DenseRef(1, (8+n+start)//4))
        pos = end
    if 8+n+pos != source.size:
        raise ValueError("unexpected MLX file size")
    return tensors, n%4


class Shard:
    def __init__(self, stack, path, runner):
        src = self.source = _File(stack.enter_context(path.open("rb")))
        self.tensors, self.shift = _index(src)
        # Some MLX exporters omit header alignment. Dynamic offsets
        # count words and all payload loads account for the byte tail.
        code = SOURCE+f"\n#define FILE_SHIFT {self.shift}\n"+EXTRA
        names = NAMES+("affine", "mlx_norm", "mlx_conv", "mlx_delta", "mlx_rope", "mlx_add")
        self.dev = FlashDevice(src, (4096, 4096, 128 << 20), code, names,
                               regions=[(0, src.size)], runner=runner, prefault=False)
        stack.callback(self.dev.close)

    def ref(self, name, shape, dtype="BF16"):
        actual, dims, ref = self.tensors[name]
        if (actual, dims) != (dtype, shape):
            raise ValueError(f"invalid MLX weight {name}")
        return ref

    def embed(self, token):
        key = "model.embed_tokens"
        w = self.ref(key+".weight", (248320, 1024), "U32")
        raw = self.source.read_at(self.shift+4*w.word+4096*token, 4096)

        def metadata(name):
            where = self.ref(key+name, (248320, 64))
            row = self.source.read_at(self.shift+4*where.word+128*token, 128)
            return [struct.unpack("<f", b"\0\0"+row[i:i+2])[0] for i in range(0, 128, 2)]

        scale, bias = metadata(".scales"), metadata(".biases")
        return struct.pack("<4096f", *(code*scale[i//64]+bias[i//64] for i, code in enumerate(raw)))

    def linear(self, name, x, y, n, m):
        w = self.ref(name+".weight", (m, n//4), "U32")
        scales = self.ref(name+".scales", (m, n//64))
        biases = self.ref(name+".biases", (m, n//64))
        self.dev.add("affine", (m//4, 1, 1), 128, w, x, y, n, scales, biases)

    def norm(self, name, x, y, width=4096, heads=1, pitch=0, gate=0):
        self.dev.add("mlx_norm", (heads, 1, 1), 32, x, y, self.ref(name+".weight", (width,)),
                     width, pitch or width, gate)


# Disjoint word ranges for the current position, recurrent rows and KV.
X, N, LEFT, RIGHT, Y, BA = 0, 4096, 8192, 20480, 32768, 36864
Q, KV, STATE, RING = 40960, 65536, 9 << 20, 22 << 20
LOGITS = 23 << 20


def layer(shard, i, pos):
    dev = shard.dev
    key = f"model.layers.{i}."
    shard.norm(key+"input_layernorm", X, N)
    if i%4 != 3:
        k = key+"linear_attn."
        shard.linear(k+"in_proj_qkv", N, LEFT, 4096, 8192)
        shard.linear(k+"in_proj_z", N, LEFT+8192, 4096, 4096)
        shard.linear(k+"in_proj_b", N, BA, 4096, 32)
        shard.linear(k+"in_proj_a", N, BA+32, 4096, 32)
        index = i-i//4
        dev.add("mlx_conv", (64, 1, 1), 128, LEFT, RING+index*24576,
                shard.ref(k+"conv1d.weight", (8192, 4, 1)), pos)
        dev.add("mlx_delta", (32, 1, 1), 32, LEFT, BA, shard.ref(k+"dt_bias", (32,)),
                shard.ref(k+"A_log", (32,), "F32"))
        dev.add("delta_step", (1024, 1, 1), 128, LEFT, STATE+index*524288, BA, RIGHT, BA+64, 1, 1)
        shard.norm(k+"norm", RIGHT, RIGHT, 128, 32, gate=LEFT+8192)
        shard.linear(k+"out_proj", RIGHT, Y, 4096, 4096)
    else:
        k = key+"self_attn."
        base = KV+(i//4)*1024*2048
        row = base+pos*2048
        shard.linear(k+"q_proj", N, LEFT, 4096, 8192)
        shard.linear(k+"k_proj", N, RIGHT, 4096, 1024)
        shard.linear(k+"v_proj", N, row+1024, 4096, 1024)
        shard.norm(k+"q_norm", LEFT, Q, 256, 16, 512)
        shard.norm(k+"k_norm", RIGHT, row, 256, 4)
        dev.add("mlx_rope", (16, 1, 1), 32, Q, pos)
        dev.add("mlx_rope", (4, 1, 1), 32, row, pos)
        dev.add("attend", (16, 1, 1), 32, Q, base, BA+64, RIGHT, LEFT, 1)
        shard.linear(k+"o_proj", RIGHT, Y, 4096, 4096)
    dev.add("mlx_add", (32, 1, 1), 128, X, Y)
    shard.norm(key+"post_attention_layernorm", X, N)
    shard.linear(key+"mlp.gate_proj", N, LEFT, 4096, 12288)


def generate(prompt, directory=None, count=64):
    root = Path(directory) if directory else Path.home()/"Models/Qwen3.5-9B-8bit"
    config = json_object((root/"config.json").read_bytes())
    if (config.get("model_type") != "qwen3_5" or config["quantization"] !=
            {"group_size": 64, "bits": 8, "mode": "affine"}):
        raise ValueError("expected MLX Qwen3.5 9B affine 8-bit")
    vocab = json_object((root/"tokenizer.json").read_bytes())["model"]
    tok = TextTokens(sorted(vocab["vocab"], key=vocab["vocab"].get), vocab["merges"])
    ids = [248045, *tok.encode("user\n"+prompt), 248046, *tok.encode("\n"), 248045,
           *tok.encode("assistant\n"), 248068, *tok.encode("\n\n"), 248069, *tok.encode("\n\n")]
    if count < 1 or len(ids)+count > 1024:
        raise ValueError("expected 1..1024 combined tokens")
    with ExitStack() as stack:
        runner, _ = stack.enter_context(flash_runner())
        first, second = (Shard(stack, root/f"model-0000{i}-of-00002.safetensors", runner) for i in (1, 2))
        n = len(ids)
        result = []
        # Appending one predicted ID extends this same causal walk.
        for pos, token in enumerate(ids):
            shard = first
            shard.dev.run(upload=struct.pack("<f", pos), at=BA+64)
            for i in range(32):
                layer(shard, i, pos)
                if i == 14:
                    # The split sits between the gate and up projections.
                    # Keep KV and convolution histories local to their owners.
                    data = first.dev.run(upload=first.embed(token), at=X, out=X, count=RIGHT)
                    shard = second
                    shard.dev.run(upload=struct.pack("<f", pos), at=BA+64)
                    shard.dev.run(upload=data, at=X)
                key = f"model.layers.{i}.mlp."
                shard.linear(key+"up_proj", N, RIGHT, 4096, 12288)
                shard.dev.add("swiglu", (96, 1, 1), 128, LEFT, RIGHT)
                shard.linear(key+"down_proj", LEFT, Y, 12288, 4096)
                shard.dev.add("mlx_add", (32, 1, 1), 128, X, Y)
            if pos+1 < n:
                second.dev.run()
                continue
            second.norm("model.norm", X, N)
            second.linear("lm_head", N, LOGITS, 4096, 248320)
            second.dev.add("greedy", (970, 1, 1), 32, LOGITS, 248320, Q)
            second.dev.add("greedy_final", (1, 1, 1), 32, LOGITS, 970, Q, Q+1024)
            predicted = int(struct.unpack("<f", second.dev.run(out=Q+1024, count=1))[0])
            if predicted in (248044, 248046):
                break
            if not 0 <= predicted < len(tok.tokens):
                raise RuntimeError(f"unexpected Qwen3.5 token {predicted}")
            result.append(predicted)
            if len(result) >= count:
                break
            ids.append(predicted)
    return tok.decode(result)
