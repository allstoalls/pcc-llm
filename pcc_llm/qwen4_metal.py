"""Single-sequence Qwen4 text generation on the PCC streaming Metal driver."""

import mmap
import re
import struct
import subprocess
import time
from contextlib import closing

from .flash_layout import DenseRef, ExpertSlots, map_ranges
from .flash_stream import FlashDevice
from .muse_driver import flash_runner
from .quant import row_bytes
from .qwen4 import describe_qwen4
from .qwen4_kernels import NAMES, SOURCE


DEFAULT_BATCH = 256
# 2048 indexer blocks of four tokens fit a single threadgroup sort.
MAX_CONTEXT = 8192


def _pages(n):
    return (n+mmap.PAGESIZE-1)//mmap.PAGESIZE*mmap.PAGESIZE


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

    def __init__(self, pack, *, stream=False, sparse=False):
        self.stream = stream
        self.slot_bytes = 0
        self.vocab = describe_qwen4(pack)["vocab"]
        _check_meta(pack.metadata)
        self.regions, self.refs = [], {}
        self.weights = pack.weights
        if self.vocab != 248320:
            raise ValueError("unsupported Qwen4 vocabulary size")
        self._tensor("per_layer_token_embd.weight", (160003584, 128), "Q8_0", table=True)
        meta = pack.metadata
        if sparse:
            ratios = meta.get("qwen4exp.attention.compress_ratios")
            if (not isinstance(ratios, list) or ratios[:40] != [0, 0, 0, 4]*10
                    or meta.get("qwen4exp.attention.indexer.head_count") != 4
                    or meta.get("qwen4exp.attention.indexer.key_length") != 128):
                raise ValueError("unsupported Qwen4 sparse attention layout")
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
                if sparse:
                    shapes.update({"indexer.k_proj": (128, 2048), "indexer.q_proj": (512, 2048),
                                   "indexer.k_norm": (128,), "indexer.q_norm": (128,)})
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
        expert_offset = 0
        for key, shape in shapes.items():
            suffix = {"ssm_a": "", "ssm_dt": ".bias"}.get(key, ".weight")
            name = prefix+key+suffix
            fmt = "Q8_0"
            if len(shape) == 1 or key in ("ssm_conv1d", "ffn_gate_inp"):
                fmt = "F32"
            elif key in ("ple_conv1d", "indexer.q_proj", "indexer.k_proj"):
                fmt = "BF16"
            elif len(shape) == 3 and name in self.weights and self.weights[name].encoding == "Q6_K":
                fmt = "Q6_K"
            span = self._tensor(name, shape, fmt)
            if len(shape) == 3:
                # The on-disk quantization can differ by layer and by
                # projection. Within a slot use ExpertCache.spans order.
                if self.stream:
                    self.refs[prefix+key] = expert_offset//4
                expert_offset += span.size//shape[0]
            if not self.stream or len(shape) != 3:
                spans[prefix+key] = span
        self.slot_bytes = max(self.slot_bytes, expert_offset)
        regions, refs = map_ranges(spans)
        if any(length > 2**31 for _, length in regions):
            raise ValueError("oversized Qwen4 layer mapping")
        for key, (region, word) in refs.items():
            self.refs[key] = DenseRef(len(self.regions)+region, word)
        self.regions.extend(regions)

    @property
    def mapped_bytes(self):
        return sum(_pages(n) for _, n in self.regions)


class Arena:
    """Offsets in float words. Histories belong to this sequence alone."""

    def __init__(self, context, vocab, batch, visual=False):
        self.words = 0

        def alloc(n):
            start = self.words
            self.words += (n+31)//32*32
            return start

        # A token ID and 16 packed PLE rows. Route IDs are contiguous
        # for one host round trip per SSD layer, independent of tile size.
        self.position = alloc(1+batch*545)
        self.raw = self.position+1
        self.visual = alloc(batch*2052) if visual else 0
        self.ids = alloc(batch*8)
        self.ple_ring = alloc(9*8192)
        start = self.words
        self.ple = alloc(2048)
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
        self.weights = alloc(9)
        self.left = alloc(9*512)
        self.right = alloc(9*512)
        self.down = alloc(9*2048)
        self.pitch = self.words-start
        alloc((batch-1)*self.pitch)
        self.logits = alloc(vocab)
        self.top = alloc((vocab+255)//256)
        self.token = alloc(1)
        self.kv = [alloc(context*1024) for _ in range(10)]
        self.index_keys = []
        self.mask = self.blocks = 0
        if context > 2048:
            self.blocks = context//4
            self.index_keys = [alloc(context*128) for _ in range(10)]
            self.coordinates = alloc(context*3)
            self.mask = alloc(batch*self.blocks)
            self.query = self.conv+4096  # upper half unused by regular attention
        self.delta = [alloc(32*128*128) for _ in range(30)]
        self.ring = [alloc(3*8192) for _ in range(30)]


class _Graph:
    """Encode a tile once. Its position and routes are supplied at execution."""

    def __init__(self, layout, arena, device):
        self.layout = layout
        self.a = arena
        self.dev = device
        self.packets = []

    def ref(self, name):
        return self.layout.refs[self.prefix+name]

    def add(self, name, groups, threads, *params, routes=1, rows=None):
        grid = groups, routes, self.batch if rows is None else rows
        self.dev.add(name, grid, threads, *params, *([0]*(18-len(params))), self.offset, self.a.pitch)

    def project(self, key, src, dst, *, routed=False, stride=0):
        weight = self.layout.weights[self.prefix+key+".weight"]
        rows, width = weight.shape[-2:]
        fmt = {"Q8_0": 0, "Q6_K": 1, "F32": 2}[weight.encoding]
        if not routed and fmt == 0 and self.batch >= 16 and rows%32 == 0:
            self.add("project_matrix", rows//32, 128, self.ref(key), src, dst, width, self.batch,
                     rows=(self.batch+31)//32)
        elif not routed and fmt == 0 and self.batch >= 4:
            self.add("project_tile", (rows+7)//8, 128, self.ref(key), src, dst, width, self.batch, rows,
                     rows=(self.batch+3)//4)
        elif not routed and fmt == 0:
            self.add("project_pair", (rows+7)//8, 128, self.ref(key), src, dst, width, rows)
        else:
            self.add("project", rows//4, 128, self.ref(key), src, dst, width, rows,
                     self.a.ids if routed else 0, stride, fmt,
                     self.layout.slot_bytes if routed and self.layout.stream else 0, routes=8 if routed else 1)

    def pointwise(self, name, n, *params):
        self.add(name, n//128, 128, *params)

    def simd(self, name, groups, *params):
        self.add(name, groups, 32, *params)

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
        self.add("temporal", 64, 128, self.ref("ple_conv1d"), a.normal, a.hidden,
                 a.ple_ring, pos, 3, a.conv, self.batch, rows=1)

    def recurrent(self, layer, pos):
        a = self.a
        index = layer-layer//4
        self.project("attn_qkv_gate", a.x, a.qkv)
        self.project("ssm_beta_alpha", a.x, a.ba)
        self.add("temporal", 64, 128, self.ref("ssm_conv1d"), a.qkv, a.conv,
                 a.ring[index], pos, 1, 0, self.batch, rows=1)
        self.simd("delta_inputs", 32, a.conv, a.ba, self.ref("ssm_dt"), self.ref("ssm_a"))
        self.add("delta_step", 1024, 128, a.conv, a.delta[index], a.ba, a.out, pos, self.batch, rows=1)
        self.simd("delta_out", 32, a.out, self.ref("ssm_norm"), a.qkv+8192)
        self.project("ssm_out", a.out, a.y)

    def attention(self, layer, pos):
        a = self.a
        kv = a.kv[layer//4]
        self.project("attn_q", a.x, a.qkv)
        self.project("attn_k", a.x, a.qkv+8192)
        self.project("attn_v", a.x, a.qkv+8704)
        self.simd("rope", 16, a.qkv, self.ref("attn_q_norm"), a.conv, 512, pos, a.visual)
        self.simd("rope", 2, a.qkv+8192, self.ref("attn_k_norm"), kv, 256, pos, a.visual)
        if a.index_keys:
            keys = a.index_keys[layer//4]
            # Build keys from the first tile. Selection starts only once
            # more than 512 four-token pools are visible to this query.
            for name, out, heads in (("k", keys, 1), ("q", a.query, 4)):
                prefix = "indexer."+name
                key = int(name == "k")
                self.add("index_project", heads*32, 128, self.ref(prefix+"_proj"), a.x, out,
                         pos, key, a.coordinates, a.visual)
                self.simd("index_rope", heads, out, self.ref(prefix+"_norm"), pos, key, a.coordinates)
            self.simd("index_scores", a.blocks, a.query, keys, pos, a.mask, a.blocks)
            self.add("index_select", 1, 256, a.mask, pos, a.blocks)
        self.simd("attend", 16, a.conv, kv, pos, a.out, a.qkv, 0, a.mask, a.blocks)
        self.project("attn_output", a.out, a.y)

    def cut(self):
        self.packets.append(bytes(self.dev.ops))
        self.dev.ops.clear()

    def experts(self):
        a = self.a
        self.project("ffn_gate_inp", a.x, a.scores)
        self.simd("choose", 1, a.scores, a.ids, a.weights, self.ref("ffn_gate_inp_shexp"), a.x)
        if self.layout.stream:
            self.cut()
        for key, dst in (("gate", a.left), ("up", a.right)):
            self.project(f"ffn_{key}_shexp", a.x, dst+4096)
        for key, dst in (("gate", a.left), ("up", a.right)):
            self.project(f"ffn_{key}_exps", a.x, dst, routed=True)
        self.pointwise("swiglu", 9*512, a.left, a.right)
        self.project("ffn_down_exps", a.left, a.down, routed=True, stride=512)
        self.project("ffn_down_shexp", a.left+4096, a.down+8*2048)
        self.pointwise("merge_experts", 2048, a.weights, a.down, a.y)

    def build(self, batch, predict):
        a = self.a
        pos = a.position
        self.batch = batch
        self.offset = 0
        self.prefix = ""
        self.pointwise("embedding", 8192, self.ref("token_embd"), a.hidden, a.raw, a.visual)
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
            if not self.layout.stream and i in (9, 19, 29):
                self.cut()
        if predict:
            self.prefix = ""
            self.offset = (self.batch-1)*a.pitch
            self.batch = 1
            self.mix("output_hc")
            self.offset = 0
            self.project("output", a.x+(batch-1)*a.pitch, a.logits)
            groups = (self.layout.vocab+255)//256
            self.simd("greedy", groups, a.logits, self.layout.vocab, a.top)
            self.simd("greedy_final", 1, a.logits, groups, a.top, a.token)
        self.cut()
        return self.packets


class _Sequence:
    def __init__(self, pack, layout, arena, device, slots, visual=None):
        self.pack = pack
        self.layout = layout
        self.a = arena
        self.dev = device
        self.slots = slots
        self.history = []
        self.visual = visual
        self.programs = {}

    def tile(self, tokens, predict):
        a = self.a
        key = len(tokens), predict
        if key not in self.programs:
            self.programs[key] = _Graph(self.layout, a, self.dev).build(*key)
        packets = self.programs[key]
        pos = len(self.history)
        upload = bytearray(struct.pack("<f", pos))
        table = self.pack.weights["per_layer_token_embd.weight"].span
        source = self.pack.sources[table.source]
        for token in tokens:
            upload.extend(struct.pack("<I", token))
            for r in ple_rows(self.pack.metadata, token, self.history):
                data = source.read_at(table.offset+136*r, 136)
                if len(data) != 136:
                    raise ValueError("short Qwen4 PLE row")
                upload.extend(data)
            self.history.append(token)
        if self.visual:
            upload.extend(bytes(4*(a.visual-a.position)-len(upload)))
            for index in range(pos, len(self.history)):
                if index < len(self.visual):
                    t, y, x, vector = self.visual[index]
                else:
                    t = y = x = self.visual[-1][0]+1+index-len(self.visual)
                    vector = None
                upload.extend(struct.pack("<4f", t, y, x, vector is not None))
                upload.extend(vector.tobytes() if vector is not None else bytes(8192))
        reads = ()
        at = a.position
        n = len(tokens)*8
        for i, packet in enumerate(packets):
            self.dev.ops.extend(packet)
            # Each SSD packet retires all users of the previous slots.
            # The next packet starts with two independent shared projections.
            route = self.slots is not None and i < 40
            last = i+1 == len(packets)
            result = self.dev.run(reads, upload, at, a.ids if route else a.token,
                                  n if route else int(last and predict), 2 if reads and len(tokens) > 1 else 0)
            if route:
                ids = [int(x) for x in struct.unpack(f"<{n}f", result)]
                slots, reads = self.slots.plan(i, ids, pos)
                upload = struct.pack(f"<{n}f", *slots)
                at = a.ids
            else:
                upload = b""
        if predict:
            selected, = struct.unpack("<f", result)
            if not 0 <= selected < self.layout.vocab:
                raise RuntimeError("non-finite Qwen4 logits")
            return int(selected)


def _plan(pack, context, batch, budget, visual=False):
    """Prefer the largest resident tile that fits. Fall back to exact-route reads."""
    for stream in (False, True):
        layout = Layout(pack, stream=stream, sparse=context > 2048)
        # Arena growth is monotone. An SSD tile needs at most 256 distinct
        # experts, even when the number of routes in the tile is higher.
        lower, upper = 0, batch+1
        fixed = layout.mapped_bytes+_pages(4096)
        while upper-lower > 1:
            mid = (lower+upper)//2
            space = fixed+_pages(Arena(context, layout.vocab, mid, visual).words*4)
            stage = min(256, 8*mid)*layout.slot_bytes if stream else 4096
            if space+_pages(stage) <= budget:
                lower = mid
            else:
                upper = mid
        if not lower:
            continue
        arena = Arena(context, layout.vocab, lower, visual)
        if not stream:
            return layout, arena, lower, None, 4096
        available = budget-fixed-_pages(arena.words*4)
        available -= available % mmap.PAGESIZE
        slots = ExpertSlots(pack, available, lower, slot_bytes=layout.slot_bytes, experts=256, top_k=8)
        return layout, arena, lower, slots, slots.capacity*layout.slot_bytes
    raise ValueError("insufficient unified memory for Qwen4, unload other models or increase --buffer-mib")


def generate(pack, ids, count, *, context=None, cache=True, buffer_mib=None, batch_size=None,
             on_token=None, visual=None):
    """Prefill contiguous causal tiles, then decode greedily on the same device."""
    if context is None and type(count) is int:
        context = max(2048, len(ids)+count)
    if (not ids or type(count) is not int or type(context) is not int
            or count < 1 or not len(ids)+count <= context <= MAX_CONTEXT):
        raise ValueError(f"expected a nonempty prompt and positive count within a 1..{MAX_CONTEXT} token context")
    if any(type(t) is not int or not 0 <= t < 248320 for t in ids):
        raise ValueError("invalid Qwen4 input token")
    if buffer_mib is not None and (type(buffer_mib) is not int or buffer_mib <= 0):
        raise ValueError("Qwen4 needs a positive memory limit")
    if batch_size is not None and (type(batch_size) is not int or not 1 <= batch_size <= 256):
        raise ValueError("Qwen4 batch size must be 1..256")
    if visual is not None:
        if len(visual) != len(ids):
            raise ValueError("expected one position per Qwen4 input")
        for token, (t, y, x, vector) in zip(ids, visual):
            if vector is not None and (token != pack.metadata["qwen4exp.ple.image_token_id"]
                                       or len(vector) != 2048 or vector.typecode != "f"):
                raise ValueError("invalid Qwen4 image embedding")
    batch = min(len(ids), batch_size or DEFAULT_BATCH)
    budget = _memory_budget()
    if buffer_mib is not None:
        budget = min(budget, buffer_mib << 20)
    layout, a, batch, slots, staging = _plan(pack, context, batch, budget, bool(visual))
    mapped = layout.mapped_bytes
    planned = mapped+_pages(a.words*4)+_pages(staging)+_pages(4096)
    stop = {pack.metadata["tokenizer.ggml.eos_token_id"], pack.metadata["qwen4exp.ple.eos_token_id"]}
    output = []
    started = time.perf_counter()
    with flash_runner(cache=cache) as (runner, stats), closing(FlashDevice(
        pack.sources[0], (4096, staging, a.words*4), SOURCE, NAMES, regions=layout.regions, runner=runner, prefault=False
    )) as dev:
        seq = _Sequence(pack, layout, a, dev, slots, visual)
        ready = time.perf_counter()
        for i in range(0, len(ids), batch):
            next_id = seq.tile(ids[i:i+batch], i+batch >= len(ids))
        first = time.perf_counter()
        prefill_bytes = dev.expert_bytes
        hits, misses = (slots.hits, slots.misses) if slots else (0, 0)
        steps = 0
        while next_id not in stop:
            output.append(next_id)
            if on_token:
                on_token(next_id)
            if len(output) == count:
                break
            next_id = seq.tile([next_id], True)
            steps += 1
        finished = time.perf_counter()
    return output, dict(backend="pcc1-metal", driver=stats, load_seconds=ready-started,
                        file_bytes=sum(part.size for part in pack.sources),
                        mapped_bytes=mapped, planned_bytes=planned, budget_bytes=budget,
                        streamed_experts=layout.stream,
                        expert_bytes=dev.expert_bytes, prefill_expert_bytes=prefill_bytes,
                        expert_slots=slots.capacity if slots else 0,
                        prefill_hits=hits, prefill_misses=misses,
                        decode_hits=slots.hits-hits if slots else 0,
                        decode_misses=slots.misses-misses if slots else 0,
                        batch_size=batch, prompt_tokens=len(ids), prefill_seconds=first-ready,
                        prefill_tps=len(ids)/(first-ready), decode_steps=steps,
                        decode_seconds=finished-first, decode_tps=steps/(finished-first) if steps else None,
                        output_tokens=len(output))
