"""Single-sequence Qwen4 text generation on the PCC streaming Metal driver."""

import re
import struct
import subprocess
import time
from contextlib import closing

from .flash_layout import DenseRef, map_ranges
from .flash_stream import FlashDevice
from .muse_driver import flash_runner
from .quant import row_bytes
from .qwen4 import describe_qwen4
from .qwen4_kernels import NAMES, SOURCE


# The widest selected tensors use Q8_0. Staging holds eight complete
# experts in gate, up, down order. No unused expert is prefetched.
BANK_BYTES = 8*512*row_bytes("Q8_0", 2048)


def _memory_budget():
    """Space for mapped weights and scratch, excluding other unified-memory users."""
    try:
        pressure = int(subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"], timeout=2))
        pages = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=2)
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0
    size = re.search(r"page size of (\d+) bytes", pages)
    counts = dict(re.findall(r"^Pages (free|inactive|speculative):\s+(\d+)\.", pages, re.M))
    if not size or len(counts) != 3 or pressure != 1:
        return 0
    available = int(size[1])*sum(map(int, counts.values()))
    return max(0, available-(4 << 30))


def ple_rows(meta, token, history):
    """Indices for eight bigram heads followed by eight trigram heads."""
    end = meta["qwen4exp.ple.eos_token_id"]
    factors = meta["qwen4exp.ple.layer_multipliers"]
    offsets = meta["qwen4exp.ple.head_offsets"]
    sizes = meta["qwen4exp.ple.head_vocab_sizes"]
    mixed = token*factors[0]
    for age in (1, 2):
        previous = history[-age] if len(history) >= age and history[-1] != end else end
        mixed ^= previous*factors[age]
        mixed &= (1 << 64)-1
        for h in range((age-1)*8, age*8):
            yield offsets[h]+mixed % sizes[h]


def _check_meta(meta):
    values = {
        "attention.head_count": 16, "attention.head_count_kv": 2,
        "attention.key_length": 256, "attention.value_length": 256,
        "attention.indexer.top_k": 2048, "attention.layer_norm_rms_epsilon": 1.e-6,
        "rope.dimension_count": 64, "rope.freq_base": 1.e7,
        "hyper_connection.count": 4, "hyper_connection.low_rank": 256,
        "ssm.state_size": 128, "ssm.group_count": 16, "ssm.time_step_rank": 32,
        "ssm.conv_kernel": 4, "full_attention_interval": 4,
        "ple.layers": [1], "ple.heads_per_ngram": 8, "ple.ngram_size": 3,
        "ple.conv_kernel": 4, "embedding_length_per_layer_input": 128,
    }
    for key, expected in values.items():
        actual = meta.get("qwen4exp."+key)
        if key.endswith("_epsilon") and isinstance(actual, float):
            actual = round(actual, 12)
        if actual != expected:
            raise ValueError(f"unsupported Qwen4 {key}")
    order = meta.get("qwen4exp.attention.recurrent_layers")
    if not isinstance(order, list) or order[:40] != [True, True, True, False]*10:
        raise ValueError("unsupported Qwen4 layer order")
    for key in ("tokenizer.ggml.eos_token_id", "qwen4exp.ple.eos_token_id"):
        if type(meta.get(key)) is not int or not 0 <= meta[key] < 248320:
            raise ValueError(f"invalid Qwen4 {key}")
    for key, length in (("head_offsets", 16), ("head_vocab_sizes", 16), ("layer_multipliers", 3)):
        items = meta.get("qwen4exp.ple."+key)
        if not isinstance(items, list) or len(items) != length or any(type(i) is not int for i in items):
            raise ValueError(f"invalid Qwen4 PLE {key}")


class Layout:
    """Page-aligned mappings grouped by layer, with 32-bit offsets inside each."""

    def __init__(self, pack, *, stream=False):
        self.stream = stream
        self.vocab = describe_qwen4(pack)["vocab"]
        _check_meta(pack.metadata)
        self.regions, self.refs = [], {}
        self.weights = pack.weights
        if self.vocab != 248320:
            raise ValueError("unsupported Qwen4 vocabulary size")
        self._tensor("per_layer_token_embd.weight", (160003584, 128), "Q8_0", table=True)
        meta = pack.metadata
        for start, rows in zip(meta["qwen4exp.ple.head_offsets"], meta["qwen4exp.ple.head_vocab_sizes"]):
            if start < 0 or rows < 1 or start+rows > 160003584:
                raise ValueError("invalid Qwen4 PLE range")
        self._map({
            "token_embd": (self.vocab, 2048), "output": (self.vocab, 2048),
            "output_hc_down": (256, 8192), "output_hc_up": (8192, 256),
            "output_hc_norm": (8192,),
        })
        for i in range(40):
            shapes = {"ffn_gate_inp": (256, 2048), "ffn_gate_inp_shexp": (2048,)}
            for kind in ("attn", "ffn"):
                shapes.update({f"hc_{kind}_norm": (8192,), f"hc_{kind}_down_inject": (260, 8192),
                               f"hc_{kind}_up": (8192, 256)})
            for kind in ("gate", "up", "down"):
                shape = (2048, 512) if kind == "down" else (512, 2048)
                shapes[f"ffn_{kind}_exps"] = (256, *shape)
                shapes[f"ffn_{kind}_shexp"] = shape
            if i == 1:
                shapes.update(ple_key=(8192, 2048), ple_value=(2048, 2048), ple_norm_query=(8192,),
                              ple_norm_key=(8192,), ple_norm_conv=(8192,), ple_conv1d=(8192, 4))
            if i%4 == 3:
                shapes.update(attn_q=(8192, 2048), attn_k=(512, 2048), attn_v=(512, 2048),
                              attn_q_norm=(256,), attn_k_norm=(256,), attn_output=(2048, 4096))
            else:
                shapes.update(attn_qkv_gate=(12288, 2048), ssm_beta_alpha=(64, 2048),
                              ssm_conv1d=(8192, 4), ssm_norm=(128,), ssm_out=(2048, 4096),
                              ssm_a=(32,), ssm_dt=(32,))
            self._map(shapes, f"blk.{i}.")

    def _tensor(self, name, shape, encoding, *, table=False):
        w = self.weights.get(name)
        if not w or w.shape != shape or w.encoding != encoding or (not table and w.span.source != 0):
            raise ValueError(f"unsupported or missing Qwen4 tensor {name}")
        size = row_bytes(encoding, shape[-1])
        for n in shape[:-1]:
            size *= n
        if size != w.span.size:
            raise ValueError(f"invalid Qwen4 tensor length {name}")
        return w.span

    def _map(self, shapes, prefix=""):
        spans = {}
        for key, shape in shapes.items():
            suffix = {"ssm_a": "", "ssm_dt": ".bias"}.get(key, ".weight")
            name = prefix+key+suffix
            fmt = "Q8_0"
            if len(shape) == 1 or key in ("ssm_conv1d", "ffn_gate_inp"):
                fmt = "F32"
            elif key == "ple_conv1d":
                fmt = "BF16"
            elif len(shape) == 3 and name in self.weights and self.weights[name].encoding == "Q6_K":
                fmt = "Q6_K"
            span = self._tensor(name, shape, fmt)
            if self.stream and len(shape) == 3:
                index = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps").index(key)
                self.refs[prefix+key] = index*BANK_BYTES//4
            else:
                spans[prefix+key] = span
        regions, refs = map_ranges(spans)
        if any(length > 2**31 for _, length in regions):
            raise ValueError("oversized Qwen4 layer mapping")
        for key, (region, word) in refs.items():
            self.refs[key] = DenseRef(len(self.regions)+region, word)
        self.regions.extend(regions)

    def reads(self, prefix, ids):
        if len(ids) != 8 or len(set(ids)) != 8 or any(not 0 <= i < 256 for i in ids):
            raise ValueError("invalid Qwen4 expert selection")
        reads = []
        for op in ("gate", "up", "down"):
            key = prefix+f"ffn_{op}_exps"
            bank = self.weights[key+".weight"]
            base = self.refs[key]*4
            for i, expert in enumerate(ids):
                span = bank.expert(expert).span
                reads.append((span.offset, 1, base+i*span.size, span.size))
        return reads


class Arena:
    """Offsets in float words. Histories belong to this sequence alone."""

    def __init__(self, context, vocab):
        self.words = 0

        def alloc(n):
            start = self.words
            self.words += (n+31)//32*32
            return start

        self.raw = alloc(2176//4)
        self.ple = alloc(2048)
        self.ple_ring = alloc(9*8192)
        self.hidden = alloc(8192)
        self.normal = alloc(8192)
        self.low = alloc(260)
        self.gate = alloc(8192)
        self.x = alloc(2048)
        self.y = alloc(2048)
        self.qkv = alloc(12288)
        self.conv = alloc(8192)
        self.ba = alloc(64)
        self.out = alloc(4096)
        self.scores = alloc(256)
        self.ids = alloc(8)
        self.weights = alloc(9)
        self.left = alloc(9*512)
        self.right = alloc(9*512)
        self.down = alloc(9*2048)
        self.logits = alloc(vocab)
        self.token = alloc(1)
        self.kv = [alloc(context*1024) for _ in range(10)]
        self.delta = [alloc(32*128*128) for _ in range(30)]
        self.ring = [alloc(3*8192) for _ in range(30)]


class _Sequence:
    def __init__(self, pack, layout, arena, device):
        self.pack = pack
        self.layout = layout
        self.a = arena
        self.dev = device
        self.history = []
        self.prefix = ""

    def ref(self, name):
        return self.layout.refs[self.prefix+name]

    def project(self, key, src, dst, *, routed=False, stride=0):
        weight = self.layout.weights[self.prefix+key+".weight"]
        rows, width = weight.shape[-2:]
        fmt = {"Q8_0": 0, "Q6_K": 1, "F32": 2}[weight.encoding]
        self.dev.add("project", (rows//4, 8 if routed else 1, 1), 128,
                     self.ref(key), src, dst, width, rows, self.a.ids if routed else 0, stride, fmt, int(routed and self.layout.stream))

    def pointwise(self, name, n, *params):
        self.dev.add(name, (n//128, 1, 1), 128, *params)

    def simd(self, name, groups, *params):
        self.dev.add(name, (groups, 1, 1), 32, *params)

    def norm(self, name, src, dst):
        self.simd("group_norm", 4, self.ref(name), src, dst, 2048)

    def mix(self, base):
        a = self.a
        self.norm(base+"_norm", a.hidden, a.normal)
        self.project(base+("_down_inject" if self.prefix else "_down"), a.normal, a.low)
        self.pointwise("hc_reduce", 256, a.low)
        self.project(base+"_up", a.low, a.gate)
        self.pointwise("hc_mix", 2048, a.normal, a.gate, a.x)

    def scatter(self):
        a = self.a
        self.pointwise("hc_scatter", 8192, a.hidden, a.low+256, a.y)

    def ple(self, pos):
        a = self.a
        self.pointwise("unpack_ple", 2048, a.raw, a.ple)
        self.project("ple_key", a.ple, a.gate)
        self.project("ple_value", a.ple, a.y)
        self.norm("ple_norm_key", a.gate, a.gate)
        self.norm("ple_norm_query", a.hidden, a.normal)
        self.simd("ple_gate", 4, a.gate, a.normal, a.y, a.conv)
        self.norm("ple_norm_conv", a.conv, a.normal)
        self.pointwise("temporal", 8192, self.ref("ple_conv1d"), a.normal, a.hidden,
                       a.ple_ring, pos, 3, a.conv)

    def recurrent(self, layer, pos):
        a = self.a
        index = layer-layer//4
        self.project("attn_qkv_gate", a.x, a.qkv)
        self.project("ssm_beta_alpha", a.x, a.ba)
        self.pointwise("temporal", 8192, self.ref("ssm_conv1d"), a.qkv, a.conv, a.ring[index], pos, 1)
        self.simd("delta_inputs", 32, a.conv, a.ba, self.ref("ssm_dt"), self.ref("ssm_a"))
        self.dev.add("delta_step", (1024, 1, 1), 128, a.conv, a.delta[index], a.ba, a.out, pos)
        self.simd("delta_out", 32, a.out, self.ref("ssm_norm"), a.qkv+8192)
        self.project("ssm_out", a.out, a.y)

    def attention(self, layer, pos):
        a = self.a
        kv = a.kv[layer//4]
        row = kv+pos*1024
        self.project("attn_q", a.x, a.qkv)
        self.project("attn_k", a.x, a.qkv+8192)
        self.project("attn_v", a.x, row+512)
        self.simd("rope", 16, a.qkv, self.ref("attn_q_norm"), a.conv, 512, pos)
        self.simd("rope", 2, a.qkv+8192, self.ref("attn_k_norm"), row, 256, pos)
        self.simd("attend", 16, a.conv, kv, pos, a.out, a.qkv)
        self.project("attn_output", a.out, a.y)

    def experts(self):
        a = self.a
        self.project("ffn_gate_inp", a.x, a.scores)
        self.simd("choose", 1, a.scores, a.ids, a.weights, self.ref("ffn_gate_inp_shexp"), a.x)
        if self.layout.stream:
            raw = self.dev.run(out=a.ids, count=8)
            ids = [int(x) for x in struct.unpack("<8f", raw)]
            reads = self.layout.reads(self.prefix, ids)
        for key, dst in (("gate", a.left), ("up", a.right)):
            self.project(f"ffn_{key}_exps", a.x, dst, routed=True)
            self.project(f"ffn_{key}_shexp", a.x, dst+4096)
        self.pointwise("swiglu", 9*512, a.left, a.right)
        self.project("ffn_down_exps", a.left, a.down, routed=True, stride=512)
        self.project("ffn_down_shexp", a.left+4096, a.down+8*2048)
        self.pointwise("merge_experts", 2048, a.weights, a.down, a.y)
        if self.layout.stream:
            self.dev.run(reads)

    def step(self, token, predict):
        pos = len(self.history)
        a = self.a
        rows = ple_rows(self.pack.metadata, token, self.history)
        data = b"".join(self.pack.read_row("per_layer_token_embd.weight", r) for r in rows)
        self.prefix = ""
        self.pointwise("embedding", 8192, self.ref("token_embd"), a.hidden, token)
        if self.layout.stream:
            self.dev.run(upload=data, at=a.raw)
        for i in range(40):
            self.prefix = f"blk.{i}."
            if i == 1:
                self.ple(pos)
            self.mix("hc_attn")
            if i%4 == 3:
                self.attention(i, pos)
            else:
                self.recurrent(i, pos)
            self.scatter()
            self.mix("hc_ffn")
            self.experts()
            self.scatter()
            # The PCC command packet admits up to 512 dispatches.
            if not self.layout.stream and i in (9, 19, 29):
                self.dev.run(upload=data if i == 9 else b"", at=a.raw)
        if predict:
            self.prefix = ""
            self.mix("output_hc")
            self.project("output", a.x, a.logits)
            self.simd("greedy", 1, a.logits, self.layout.vocab, a.token)
        result = self.dev.run(out=a.token, count=int(predict))
        self.history.append(token)
        if predict:
            selected, = struct.unpack("<f", result)
            if not 0 <= selected < self.layout.vocab:
                raise RuntimeError("non-finite Qwen4 logits")
            return int(selected)


def generate(pack, ids, count, *, context=2048, cache=True, buffer_mib=None, on_token=None):
    """Run a fresh prompt with greedy decoding, without an external inference engine."""
    if (not ids or type(count) is not int or type(context) is not int
            or count < 1 or not len(ids)+count <= context <= 2048):
        raise ValueError("expected a nonempty prompt and positive count within a 1..2048 token context")
    if any(type(t) is not int or not 0 <= t < 248320 for t in ids):
        raise ValueError("invalid Qwen4 input token")
    layout = Layout(pack)
    a = Arena(context, layout.vocab)
    if buffer_mib is not None and (type(buffer_mib) is not int or buffer_mib <= 0):
        raise ValueError("Qwen4 needs a positive memory limit")
    budget = _memory_budget()
    if buffer_mib is not None:
        budget = min(budget, buffer_mib << 20)
    staging = 4096
    if sum(n for _, n in layout.regions)+a.words*4+staging+4096 > budget:
        layout = Layout(pack, stream=True)
        staging = 3*BANK_BYTES
    mapped = sum(n for _, n in layout.regions)
    planned = mapped+a.words*4+staging+4096
    if planned > budget:
        raise ValueError("insufficient unified memory for Qwen4, unload other models and check --buffer-mib")
    stop = {pack.metadata["tokenizer.ggml.eos_token_id"], pack.metadata["qwen4exp.ple.eos_token_id"]}
    output = []
    started = time.perf_counter()
    with flash_runner(cache=cache) as (runner, stats), closing(FlashDevice(
        pack.sources[0], (4096, staging, a.words*4), SOURCE, NAMES, regions=layout.regions, runner=runner
    )) as dev:
        seq = _Sequence(pack, layout, a, dev)
        ready = time.perf_counter()
        for i, token in enumerate(ids):
            next_id = seq.step(token, i+1 == len(ids))
        first = time.perf_counter()
        steps = 0
        while next_id not in stop:
            output.append(next_id)
            if on_token:
                on_token(next_id)
            if len(output) == count:
                break
            next_id = seq.step(next_id, True)
            steps += 1
        finished = time.perf_counter()
    return output, dict(backend="pcc1-metal", driver=stats, load_seconds=ready-started,
                        mapped_bytes=mapped, planned_bytes=planned, streamed_experts=layout.stream, expert_bytes=dev.expert_bytes,
                        prompt_tokens=len(ids), prefill_seconds=first-ready, decode_steps=steps,
                        decode_seconds=finished-first, output_tokens=len(output))
