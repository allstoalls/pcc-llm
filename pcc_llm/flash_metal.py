"""Native Metal text inference for DeepSeek V4.1 Flash 1214 TQ2."""

import math
import re
import struct
from itertools import islice
from array import array

from . import flash_kernels
from .flash_layout import (
    ENGRAM, EXPERT_BYTES, INDEX_SOURCES, KV_SOURCES, LAYERS, RATIOS, VOCAB, FlashLayout, SlotCache,
    decode_reads, route_waves,
)
from .flash_stream import FlashDevice


def _frequencies(base):
    def band(beta):
        return 32 * math.log(65536 / (beta*math.tau)) / math.log(base)

    low, high = math.floor(band(32)), math.ceil(band(1))
    for i in range(32):
        ramp = max(0, min(1, (i-low)/(high-low))) if base != 10000 else 0
        yield base**(-i/32) * (1-ramp*15/16)


class Arena:
    """All offsets are float indices. Keep the oldest tile query's full window."""

    def __init__(self, batch, context):
        self.size = 0
        self.ring = 127 + batch

        def alloc(n):
            start = self.size
            self.size += (n+63) & ~63
            return start

        self.freq = alloc(64)
        self.raw = alloc(self.ring*256*LAYERS)
        self.latent = {i: alloc((context//RATIOS[i])*256) for i in KV_SOURCES}
        self.index = {i: alloc(context*128) for i in KV_SOURCES}
        # Retain the even member of an unfinished pair across tile boundaries.
        self.pairs = {i: (alloc(context*512), alloc(context*512)) for i in KV_SOURCES if RATIOS[i] == 2}
        self.logits = alloc(VOCAB)

        def reserve(**widths):
            for name, cols in widths.items():
                setattr(self, name, alloc(batch*cols))

        # The previous layer can still be reading expert activations while
        # the host fills Engram rows. Keep all streamed destinations separate.
        reserve(h=20480, att=24, ffn=24, x=5120, rows=24*66, indices=512,
                chosen=30, gain=6, out=5120)
        # Serial kernels let the three mutually exclusive phases reuse a
        # scratch range. Keep every phase's inputs live until its last read.
        scratch = self.size
        reserve(tokens=2560, features=6144, injection=25600)
        peak = self.size
        self.size = scratch
        reserve(qr=1280, query=32768, kv=512, tmp=512, pooled=512,
                index_k=128, index_q=4096, index_w=32, scores=context)
        self.heads = self.query  # one threadgroup consumes a complete head
        peak = max(peak, self.size)
        self.size = self.kv  # KV and index projections are finished
        reserve(groups=8192)
        peak = max(peak, self.size)
        self.size = scratch
        reserve(routing=384, gate=2304, up=2304, mid=6*2304, down=6*5120)
        self.size = max(peak, self.size)


class FlashSession:
    """One sequence at a time. The caller owns the open GGUF."""

    def __init__(self, pack, *, context=4608, batch=4096, cache_gib=20, runner=None):
        if not (1 <= context <= 4608 and 1 <= batch <= 4096 and 1 <= cache_gib <= 48):
            raise ValueError("invalid Flash context, batch or cache")
        self.context = context
        self.batch = min(context, batch)
        self.tokens = []
        self.layout = FlashLayout(pack)
        self.cache = SlotCache(pack, cache_gib << 30, self.batch)
        self.a = Arena(self.batch, context)
        sizes = 4096, self.cache.capacity * EXPERT_BYTES, self.a.size * 4
        names = re.findall(r"kernel void (\w+)\(", flash_kernels.KERNELS)
        self.device = FlashDevice(pack.sources[0], sizes, flash_kernels.source(), names,
                                  regions=self.layout.regions, runner=runner)
        self.closed = False
        try:
            rotary = struct.pack("<64f", *_frequencies(10000), *_frequencies(160000))
            self.device.run(upload=rotary, at=self.a.freq)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.closed = True
        self.device.close()

    def reset(self):
        """Start a new text sequence while keeping the loaded weights and expert slots.

        A new sequence cannot attend beyond its own causal frontier. It
        overwrites every visible KV row and both members of a completed
        compression pair before reading them.
        """
        if self.closed:
            raise RuntimeError("closed Flash session")
        self.cache.restart(len(self.tokens))
        self.tokens.clear()

    def _tile(self, ids, final):
        a, dev, weights = self.a, self.device, self.layout.dense
        op = dev.add
        n, pos = len(ids), len(self.tokens)
        end = pos+n
        wide = n >= 2048
        pipeline = wide and self.cache.capacity >= 2*384
        dev.begin_tile(n, prefetch=pipeline)
        op("embed", (20, n, 1), 256, a.tokens, a.h, a.ffn)
        # Only the requested 10 KiB rows of the 1.23 GiB table are needed.
        dev.run(sorted((self.layout.embedding+t*10240, 2, a.tokens*4+i*10240, 10240)
                       for i, t in enumerate(ids)))

        def w(name):
            return weights[prefix + name + ".weight"]

        def dense(name, x, y, cols, rows, count=n, f32=False):
            kernel, tile = ("dense_tile", 8) if count % 8 == 0 else ("dense", 1)
            op(kernel, (rows//4, count//tile, 1), 128, w(name), x, y, cols, rows, f32)

        def q8(name, x, y, cols, rows, *, groups=1, rounded=True, count=n):
            if count == 1:
                kernel, lanes, chunk = "q8_mv", 8, 1
            elif count % 8 == 0 and rows % 16 == 0:
                kernel, lanes, chunk = "q8_tile", 16, 4
            else:
                kernel, lanes, chunk = "q8", 4, min(count, 4)
            op(kernel, (rows//lanes, (count+chunk-1)//chunk, 1), 128,
               w(name), x, y, cols, rows, count, chunk, groups, rounded)

        def norm(name, x, cols, count=n):
            op("norm", (1, count, 1), 256, x, x, w(name), cols)

        def collapse(mix):
            op("collapse", (20, n, 1), 256, a.h, mix, a.x)

        def hc(name, previous, mix):
            dense("hc_"+name+"_fn", a.h, mix, 20480, 24)
            op("mixes", (1, n, 1), 32, a.h, mix, w("hc_"+name+"_scale"), w("hc_"+name+"_base"))
            collapse(previous)
            norm(name+"_norm", a.x, 5120)

        def rotate(x, y, heads, mode=0, *, dim=512, count=n, start=pos, step=1, inverse=False, ring=0):
            op("rotate", (heads, count, 1), dim, x, y, dim, heads, start, step,
               a.freq + (32 if ratio else 0), mode, inverse, ring)

        # The second half of layer i can share the next command buffer
        # with the first half of i+1. Only router IDs cross the device boundary.
        pending, slot_ids, early = [], b"", 0
        owner = 0
        slots = ()
        next_rows = None
        for layer, ratio in enumerate(RATIOS):
            prefix = f"blk.{layer}."
            # Large tiles usually select most experts. Reserve the next
            # bank before submitting the previous FFN and current router.
            # Their slots cannot be recycled until this submission retires.
            # Leave the final two four-layer index groups demand-loaded
            # so decode starts with the hot experts rather than guesses.
            # Use the preceding layer's coverage as a bandwidth guard.
            # A sparse tile remains on the selected-expert path.
            ahead = (pipeline and not pending and layer < INDEX_SOURCES[-2]
                     and (not layer or len(set(slots)) >= 192))
            reads = self.cache.prefetch(layer, slots) if ahead else list(pending)
            # Engram layer 1 releases the row buffer before layer 2.
            # Spread the 24 rows per token for layer 14 across layers
            # 2..13 instead of stalling on one large random read burst.
            if pipeline:
                if layer == 0:
                    reads += sorted(self.layout.engram_reads(1, self.tokens, ids, a.rows*4))
                elif 2 <= layer < 14:
                    if layer == 2:
                        next_rows = self.layout.engram_reads(14, self.tokens, ids, a.rows*4)
                    reads += sorted(islice(next_rows, 2*n))
            elif layer in ENGRAM:
                reads = reads + sorted(self.layout.engram_reads(layer, self.tokens, ids, a.rows*4))
            if layer in ENGRAM:
                op("engram", (24, n, 1), 256, a.rows, a.features)
                dense("engram_kv", a.features, a.injection, 6144, 25600)
                op("inject", (4, n, 1), 32, a.h, a.injection, w("engram_q_norm"), w("engram_k_norm"))
            hc("attn", a.ffn, a.att)
            q8("attn_q_a", a.x, a.qr, 5120, 1280)
            q8("attn_kv", a.x, a.kv, 5120, 512)
            norm("attn_q_a_norm", a.qr, 1280)
            norm("attn_kv_a_norm", a.kv, 512)
            q8("attn_q_b", a.qr, a.query, 1280, 32768)
            rotate(a.query, a.query, 64)
            raw = a.raw + layer*a.ring*256
            rotate(a.kv, raw, 1, 1, ring=a.ring)
            if layer in KV_SOURCES:
                owner = layer
                first = pos//ratio
                done = end//ratio-first
                values, gates = a.pairs[layer] if ratio == 2 else (a.tmp, 0)
                offset = pos*512 if ratio == 2 else 0
                dense("attn_compressor_kv", a.x, values+offset, 5120, 512)
                if ratio == 2:
                    dense("attn_compressor_gate", a.x, gates+offset, 5120, 512)
                if done:
                    begin = first*2*512 if ratio == 2 else 0
                    op("pool_kv", (2, done, 1), 256, values+begin, gates+begin, a.pooled, ratio)
                    norm("attn_compressor_norm", a.pooled, 512, done)
                    if self.context//ratio > 512:
                        dense("indexer.attn_k", a.pooled, a.index_k, 512, 128, done)
                        norm("indexer.k_norm", a.index_k, 128, done)
                        rotate(a.index_k, a.index[owner]+128*first, 1, 2, dim=128,
                               count=done, start=first*ratio, step=ratio)
                    rotate(a.pooled, a.latent[owner]+256*first, 1, 3,
                           count=done, start=first*ratio, step=ratio)
            if layer in INDEX_SOURCES and end//ratio > 512:
                dense("indexer.attn_q_b", a.qr, a.index_q, 1280, 4096)
                dense("indexer.proj", a.x, a.index_w, 5120, 32)
                rotate(a.index_q, a.index_q, 32, 2, dim=128)
                op("index_score", ((end//ratio+3)//4, n, 1), 128, a.index[owner],
                   a.index_q, a.index_w, a.scores, pos, ratio, self.context)
                op("index_top", (1, n, 1), 32, a.scores, a.indices, pos, ratio, self.context)
            kind, heads = ("attention_tile", 16) if n >= 8 else ("attention", 64)
            op(kind, (heads, n, 1), 256, a.query, raw, a.latent.get(owner, 0),
               a.heads, w("attn_sinks"), pos, ratio, a.ring, a.indices)
            rotate(a.heads, a.heads, 64, inverse=True)
            q8("attn_output_a", a.heads, a.groups, 4096, 8192, groups=8)
            q8("attn_output_b", a.groups, a.out, 8192, 5120)
            op("expand", (20, n, 1), 256, a.h, a.att, a.out, 0)
            hc("ffn", a.att, a.ffn)
            dense("ffn_gate_inp", a.x, a.routing, 5120, 384, f32=True)
            op("routes", (1, n, 1), 32, a.routing, weights[prefix+"exp_probs_b.bias"], a.chosen, a.gain)
            if pipeline and reads and not pending:
                early = len(dev.ops)//128
            chosen = dev.run(reads, slot_ids, a.chosen, out=a.chosen, count=n*6, early=early)
            experts = [int(x) for x in struct.unpack(f"<{n*6}f", chosen)]
            slots, loads = self.cache.plan(layer, experts, pos)
            if n == 1 and loads:
                loads = decode_reads(loads)
            q8("ffn_gate_shexp", a.x, a.gate, 5120, 2304)
            q8("ffn_up_shexp", a.x, a.up, 5120, 2304)
            op("shared_gate", (9, n, 1), 256, a.gate, a.up)
            q8("ffn_down_shexp", a.gate, a.out, 2304, 5120)
            if wide:
                # The gate and up allocations together hold the packed
                # input, which must survive every expert wave.
                op("pack_input", (20, n, 1), 256, a.x, a.gate)
                width, kernel, source = 16, "wide", a.gate
            else:
                source = a.x
                width, kernel = (4, "tile") if n >= 32 else (1, "routed")
            order, waves = route_waves(slots, loads, width)
            slot_ids = struct.pack(f"<{len(slots)+len(order)}f", *slots, *order)
            early, pending = 0, []
            for first, length, incoming in waves:
                if incoming:
                    early = len(dev.ops)//128
                    if len(waves) > 2:
                        dev.run(incoming, slot_ids, a.chosen, early=early)
                        early, slot_ids = 0, b""
                    else:
                        pending = incoming
                if length:
                    order_at = a.chosen+n*6+first
                    op(kernel+"_up", (576, length//width, 1), 128, a.chosen, source, a.mid, a.gain, order_at)
                    down_grid = (640, length//8, 1) if wide else (1280, length//width, 1)
                    op(kernel+"_down", down_grid, 128, a.chosen, a.mid, a.down, order_at)
            op("expand", (20, n, 1), 256, a.h, a.ffn, a.out, a.down)
        self.tokens.extend(ids)
        if final:
            prefix = ""
            collapse(a.ffn)
            last = a.x + (n-1)*5120
            norm("output_norm", last, 5120, 1)
            q8("output", last, a.logits, 5120, VOCAB, count=1, rounded=False)
            return array("f", dev.run(pending, slot_ids, a.chosen, out=a.logits, count=VOCAB, early=early))
        dev.run(pending, slot_ids, a.chosen, early=early)
        return None

    def append(self, tokens):
        """Append prompt or decode IDs. Return logits for the following token."""
        if self.closed:
            raise RuntimeError("closed Flash session")
        if not tokens or len(self.tokens)+len(tokens) > self.context:
            raise ValueError("empty input or Flash context overflow")
        if any(type(t) is not int or not 0 <= t < VOCAB for t in tokens):
            raise ValueError("invalid Flash token")
        try:
            for start in range(0, len(tokens), self.batch):
                stop = min(len(tokens), start+self.batch)
                result = self._tile(tokens[start:stop], stop == len(tokens))
            return result
        except BaseException:
            self.close()
            raise

    def generate(self, tokens, count, *, on_token=None):
        """Emit each greedy ID immediately, excluding EOS. Keep append's logits API."""
        import time

        if count < 1 or len(self.tokens)+len(tokens)+count > self.context:
            raise ValueError("invalid Flash generation budget")
        hits, misses = self.cache.hits, self.cache.misses
        prefetched = getattr(self.cache, "prefetched", 0)
        useful = getattr(self.cache, "useful", 0)
        start = time.perf_counter()
        scores = self.append(tokens)
        generated = []
        for i in range(count):
            if i:
                scores = self.append([generated[-1]])
            token = max(range(len(scores)), key=scores.__getitem__)
            if not math.isfinite(scores[token]):
                raise ArithmeticError("nonfinite Flash logits")
            if not i:
                first = time.perf_counter()
            if token == 1:
                break
            generated.append(token)
            if on_token is not None:
                on_token(token)
        stop = time.perf_counter()
        steps = min(count-1, len(generated))
        return generated, {
            "prompt_tokens": len(tokens), "prefill_seconds": first-start,
            "prefill_tps": len(tokens)/(first-start), "decode_steps": steps,
            "decode_seconds": stop-first, "decode_tps": steps/(stop-first) if steps else None,
            "expert_hits": self.cache.hits-hits, "expert_misses": self.cache.misses-misses,
            "expert_prefetched": getattr(self.cache, "prefetched", 0)-prefetched,
            "expert_prefetch_used": getattr(self.cache, "useful", 0)-useful,
        }
