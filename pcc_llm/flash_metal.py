"""Native Metal text inference for DeepSeek V4.1 Flash 1214 TQ2."""

import math
import re
import struct
import subprocess
import sys
import threading
from array import array
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import islice

from . import flash_kernels
from .flash_layout import (
    ENGRAM, EXPERT_BYTES, INDEX_SOURCES, KV_SOURCES, LAYERS, RATIOS, VOCAB, FlashLayout, SlotCache,
    decode_reads, expert_waves, wide_jobs,
)
from .flash_stream import FlashDevice


def _cache_budget(physical, pressure, pages, arena_bytes):
    """Grow the standard 20 GiB pool only with measured unified-memory headroom."""
    gib = 1 << 30
    if physical < 96*gib or pressure != 1:
        return 20
    header, _, body = pages.partition("\n")
    size = re.search(r"page size of (\d+) bytes", header)
    counters = dict(re.findall(r"^Pages (free|inactive|speculative):\s+(\d+)\.", body, re.M))
    if not size or len(counters) != 3:
        return 20
    available = int(size[1])*sum(map(int, counters.values()))
    # Keep room for 8.14 GiB dense mappings, the actual session arena,
    # and another 4 GiB for driver, host and unrelated activity.
    remaining = (available-arena_bytes)//gib-13
    return max(20, min(32, remaining//4*4))


def default_cache_gib(arena_bytes):
    if sys.platform != "darwin":
        return 20
    try:
        info = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "hw.memsize", "kern.memorystatus_vm_pressure_level"],
            text=True, stderr=subprocess.DEVNULL, timeout=2)
        physical, pressure = map(int, info.split())
        pages = subprocess.check_output(["/usr/bin/vm_stat"], text=True, stderr=subprocess.DEVNULL, timeout=2)
    except (OSError, ValueError, subprocess.SubprocessError):
        return 20
    return _cache_budget(physical, pressure, pages, arena_bytes)


def _frequencies(base):
    def band(beta):
        return 32 * math.log(65536 / (beta*math.tau)) / math.log(base)

    low, high = math.floor(band(32)), math.ceil(band(1))
    for i in range(32):
        ramp = max(0, min(1, (i-low)/(high-low))) if base != 10000 else 0
        yield base**(-i/32) * (1-ramp*15/16)


class SequenceBuffers:
    """Private device ranges surviving between two appends."""

    def __init__(self, alloc, ring, context):
        self.raw = alloc(ring*256*LAYERS)
        self.latent = {i: alloc((context//RATIOS[i])*256) for i in KV_SOURCES}
        self.index = {i: alloc(context*128) for i in KV_SOURCES}
        # Retain the even member of an unfinished compression pair.
        self.pairs = {i: (alloc(context*512), alloc(context*512)) for i in KV_SOURCES if RATIOS[i] == 2}


class Arena:
    """All offsets are float indices. Keep the oldest tile query's full window."""

    def __init__(self, batch, context, max_sessions=1, *, fused_ffn=False):
        self.size = 0
        self.ring = 127 + batch

        def alloc(n):
            start = self.size
            self.size += (n+63) & ~63
            if self.size >= 1 << 32:
                raise ValueError("Flash arena exceeds Metal word offsets")
            return start

        self.freq = alloc(64)
        self.states = [SequenceBuffers(alloc, self.ring, context) for _ in range(max_sessions)]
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
        # FFN norm overwrites only retired query rows. The packed prefix
        # ends below the first tail query and above the router logits.
        self.fused_ffn = fused_ffn
        peak = max(peak, self.size)
        self.size = self.kv  # KV and index projections are finished
        reserve(groups=8192)
        peak = max(peak, self.size)
        self.size = scratch
        reserve(routing=384)
        if fused_ffn:
            self.packed = self.query
            self.size = self.packed+batch*2560
        else:
            reserve(gate=2304, up=2304)
            self.packed = self.gate
        reserve(mid=6*2304, down=6*5120)
        self.size = max(peak, self.size)


@dataclass
class SessionStats:
    hits: int = 0
    misses: int = 0
    expert_bytes: int = 0
    overlapped_bytes: int = 0
    prefetched: int = 0
    useful: int = 0
    cpu_down: int = 0
    cpu_late: int = 0


class FlashEngine:
    """Own one shared Metal worker. The caller keeps the GGUF open."""

    def __init__(self, pack, *, context=4608, batch=4096, cache_gib=None, max_sessions=1,
                 runner=None, fused_ffn=False, hybrid=False):
        if type(max_sessions) is not int or max_sessions < 1:
            raise ValueError("invalid Flash session capacity")
        if not (1 <= context <= 4608 and 1 <= batch <= 4096
                and (cache_gib is None or 1 <= cache_gib <= 48)):
            raise ValueError("invalid Flash context, batch or cache")
        if hybrid and fused_ffn:
            raise ValueError("hybrid and fused FFN require different route layouts")
        self.context = context
        self.batch = min(context, batch)
        self.hybrid = hybrid
        self._lock = threading.RLock()
        self._clock = 0
        self._decode_shared = [None]*LAYERS
        self.layout = FlashLayout(pack)
        self.a = Arena(self.batch, context, max_sessions, fused_ffn=fused_ffn)
        self.cache_gib = default_cache_gib(self.a.size*4) if cache_gib is None else cache_gib
        self.cache = SlotCache(pack, self.cache_gib << 30, self.batch)
        self._free = list(reversed(self.a.states))
        sizes = 4096, self.cache.capacity * EXPERT_BYTES, self.a.size * 4
        shader = flash_kernels.source(fused_ffn=fused_ffn)
        names = re.findall(r"kernel void (\w+)\(", shader)
        self.device = FlashDevice(pack.sources[0], sizes, shader, names,
                                  regions=self.layout.regions, runner=runner, hybrid=hybrid)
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

    def session(self):
        """Reserve a sequence slot until the returned session is closed."""
        return FlashSession._attach(self)

    def close(self):
        with self._lock:
            if not self.closed:
                self.closed = True
                self.device.close()

    def _forward(self, session, ids, final):
        # A command can span several layers. Protect the entire tile and
        # take its counter deltas before letting another sequence run.
        with self._lock:
            if self.closed:
                raise RuntimeError("closed Flash engine")
            cache, dev = self.cache, self.device
            hits, misses = cache.hits, cache.misses
            prefetched, useful = cache.prefetched, cache.useful
            total, overlap = dev.expert_bytes, dev.overlapped_bytes
            try:
                # Cache heat ages in engine time, independently of RoPE
                # and KV positions in each individual sequence.
                if self._clock >= 8192:
                    cache.restart(self._clock)
                    self._clock = 0
                result = self._tile(session, ids, final)
            except BaseException:
                # A failed read may have left a shared slot incomplete.
                self.close()
                raise
            self._clock += len(ids)
            session.stats.hits += cache.hits-hits
            session.stats.misses += cache.misses-misses
            session.stats.prefetched += cache.prefetched-prefetched
            session.stats.useful += cache.useful-useful
            session.stats.expert_bytes += dev.expert_bytes-total
            session.stats.overlapped_bytes += dev.overlapped_bytes-overlap
            return result

    def _tile(self, session, ids, final):
        kv = session._kv
        a, dev, weights = self.a, self.device, self.layout.dense
        op = dev.add
        n, pos = len(ids), len(session.tokens)
        end = pos+n
        wide = n >= 2048
        fused = wide and a.fused_ffn
        split = 128 if wide and n % 8 == 0 else 0
        parts = ((0, split), (split, n-split)) if split else ((0, n),)
        # Intermediate tiles can reuse filesystem pages across layers
        # and batches. Direct reads keep long and sparse requests bounded.
        dev.set_direct(wide or n <= 64)
        op("embed", (20, n, 1), 256, a.tokens, a.h, a.ffn)
        # Hash and sort Engram addresses on the host while the device
        # processes the preceding command. Reads still wait for the old
        # user of the row buffer, and the plan never outlives this tile.
        ready_rows = []
        if wide:
            rows = self.layout.engram_reads(14, session.tokens, ids, a.rows*4)

            def plan_first():
                ready_rows.extend(sorted(self.layout.engram_reads(1, session.tokens, ids, a.rows*4)))

            def plan_next():
                ready_rows.extend(sorted(islice(rows, 2*n)))

        embeddings = sorted((self.layout.embedding+t*10240, 2, a.tokens*4+i*10240, 10240)
                            for i, t in enumerate(ids))
        dev.run(embeddings, prepare=plan_first if wide else None)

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

        def shared_expert():
            # The fused arena reuses the routed intermediate buffer for
            # the shared expert. The down projection consumes it first.
            if fused:
                gate = a.mid
                op("q8_swiglu", (288, (n+3)//4, 1), 128, w("ffn_gate_shexp"),
                   w("ffn_up_shexp"), a.packed, gate, 5120, 2304, n)
            else:
                # Preserve the original decode reductions and the store
                # boundary between the two projections and SwiGLU.
                gate, up = (a.mid, a.mid+2304*n) if a.fused_ffn else (a.gate, a.up)
                q8("ffn_gate_shexp", a.x, gate, 5120, 2304)
                q8("ffn_up_shexp", a.x, up, 5120, 2304)
                op("shared_gate", (9, n, 1), 256, gate, up)
            q8("ffn_down_shexp", gate, a.out, 2304, 5120)

        def prepare_shared():
            # The router command is in flight and dev.ops now belongs to
            # the following submission. Only static arena offsets and
            # shared weight mappings go into these four dispatch records.
            cached = self._decode_shared[layer]
            if cached is None:
                shared_expert()
                self._decode_shared[layer] = bytes(dev.ops)
            else:
                dev.ops.extend(cached)

        def norm(name, x, cols, count=n, packed=0):
            op("norm", (1, count, 1), 256, x, x, w(name), cols, packed)

        def collapse(mix, first=0, count=n):
            op("collapse", (20, count, 1), 256, a.h+20480*first, mix+24*first, a.x+5120*first)

        def hc(name, previous, mix, first=0, count=n):
            h, dst = a.h+20480*first, mix+24*first
            dense("hc_"+name+"_fn", h, dst, 20480, 24, count)
            op("mixes", (1, count, 1), 32, h, dst, w("hc_"+name+"_scale"), w("hc_"+name+"_base"))
            collapse(previous, first, count)
            packed = a.packed+2560*first if fused and name == "ffn" else 0
            norm(name+"_norm", a.x+5120*first, 5120, count, packed)

        def rotate(x, y, heads, mode=0, *, dim=512, count=n, start=pos, step=1, inverse=False, ring=0):
            op("rotate", (heads, count, 1), dim, x, y, dim, heads, start, step,
               a.freq + (32 if ratio else 0), mode, inverse, ring)

        # The second half of layer i can share the next command buffer
        # with the first half of i+1. Only router IDs cross the device boundary.
        pending, slot_ids, early = [], b"", 0
        owner = 0
        cpu_limit = 24
        for layer, ratio in enumerate(RATIOS):
            prefix = f"blk.{layer}."
            # Layer 0 loads the first table. Layers 2..13 stream the
            # second into the same memory, after layer 1 has consumed it.
            reads = pending + ready_rows
            ready_rows = []
            if not wide and layer in ENGRAM:
                reads += sorted(self.layout.engram_reads(layer, session.tokens, ids, a.rows*4))
            if layer in ENGRAM:
                op("engram", (24, n, 1), 256, a.rows, a.features)
                dense("engram_kv", a.features, a.injection, 6144, 25600)
                op("inject", (4, n, 1), 32, a.h, a.injection, w("engram_q_norm"), w("engram_k_norm"))
            hc("attn", a.ffn, a.att)
            q8("attn_q_a", a.x, a.qr, 5120, 1280)
            q8("attn_kv", a.x, a.kv, 5120, 512)
            norm("attn_q_a_norm", a.qr, 1280)
            norm("attn_kv_a_norm", a.kv, 512)
            if not split:
                q8("attn_q_b", a.qr, a.query, 1280, 32768)
                rotate(a.query, a.query, 64)
            raw = kv.raw + layer*a.ring*256
            rotate(a.kv, raw, 1, 1, ring=a.ring)
            if layer in KV_SOURCES:
                owner = layer
                first = pos//ratio
                done = end//ratio-first
                values, gates = kv.pairs[layer] if ratio == 2 else (a.tmp, 0)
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
                        rotate(a.index_k, kv.index[owner]+128*first, 1, 2, dim=128,
                               count=done, start=first*ratio, step=ratio)
                    rotate(a.pooled, kv.latent[owner]+256*first, 1, 3,
                           count=done, start=first*ratio, step=ratio)
            if layer in INDEX_SOURCES and end//ratio > 512:
                dense("indexer.attn_q_b", a.qr, a.index_q, 1280, 4096)
                dense("indexer.proj", a.x, a.index_w, 5120, 32)
                rotate(a.index_q, a.index_q, 32, 2, dim=128)
                op("index_score", ((end//ratio+3)//4, n, 1), 128, kv.index[owner],
                   a.index_q, a.index_w, a.scores, pos, ratio, self.context)
                op("index_top", (1, n, 1), 256, a.scores, a.indices, pos, ratio, self.context)
            # Finish all KV and index writes before splitting the queries.
            # The prefix router overwrites 384 words per position at the
            # start of qr, safely below the tail's 1,280-word input rows.
            # Keep both pieces aligned to the original dense and Q8 tiles.
            experts = []
            for start, count in parts:
                query = a.query+32768*start
                if split:
                    q8("attn_q_b", a.qr+1280*start, query, 1280, 32768, count=count)
                    rotate(query, query, 64, count=count, start=pos+start)
                kind, heads = ("attention_tile", 16) if n >= 8 else ("attention", 64)
                op(kind, (heads, count, 1), 256, query, raw, kv.latent.get(owner, 0),
                   query, w("attn_sinks"), pos+start, ratio, a.ring, a.indices+512*start)
                rotate(query, query, 64, inverse=True, count=count, start=pos+start)
                q8("attn_output_a", query, a.groups, 4096, 8192, groups=8, count=count)
                q8("attn_output_b", a.groups, a.out, 8192, 5120, count=count)
                op("expand", (20, count, 1), 256, a.h+20480*start, a.att+24*start, a.out, 0)
                hc("ffn", a.att, a.ffn, start, count)
                dense("ffn_gate_inp", a.x+5120*start, a.routing, 5120, 384, count, f32=True)
                op("routes", (1, count, 1), 32, a.routing, weights[prefix+"exp_probs_b.bias"],
                   a.chosen, a.gain+6*start)
                if reads and (start or (wide and not pending)):
                    early = len(dev.ops)//128
                if start and reads:
                    dev.set_direct(False)
                prepare = prepare_shared if n == 1 else None
                if wide and 1 <= layer < 13 and start+count == n:
                    prepare = plan_next
                chosen = dev.run(reads, slot_ids, a.chosen, out=a.chosen, count=count*6,
                                 early=early, prepare=prepare)
                if start and reads:
                    dev.set_direct(True)
                experts.extend(int(x) for x in struct.unpack(f"<{count*6}f", chosen))
                if split and not start:
                    reads = self.cache.stage_prefix(layer, experts)
                    slot_ids, early = b"", 0
            slots, loads = self.cache.plan(layer, experts, self._clock)
            if n == 1 and loads:
                loads = decode_reads(loads)
            if n != 1:
                shared_expert()
            if wide and not fused:
                op("pack_input", (20, n, 1), 256, a.x, a.packed)
            width = 16 if wide else 4 if n >= 32 else 1
            order, waves = expert_waves(slots, loads, width, hybrid=self.hybrid, cpu_limit=cpu_limit)
            if fused:
                slot_ids = struct.pack(f"<{len(order)}I", *wide_jobs(slots, order))
            else:
                slot_ids = struct.pack(f"<{len(slots)+len(order)}f", *slots, *order)
            early, pending = 0, []
            for wave, (first, length, incoming, groups, cpu) in enumerate(waves):
                if incoming:
                    early = len(dev.ops)//128
                    if len(waves) > 2:
                        # Let the filesystem retain the second batch.
                        # The hottest experts usually stay in our slots
                        # and the cold tail sees little reuse in decode.
                        warm = wide and wave == 2
                        if warm:
                            dev.set_direct(False)
                        dev.run(incoming, slot_ids, a.chosen, early=early)
                        if warm:
                            dev.set_direct(True)
                        early, slot_ids = 0, b""
                    else:
                        pending = incoming
                if not length:
                    continue
                if fused:
                    jobs = a.chosen+first
                    op("wide_up", (576, length//16, 1), 128, jobs, a.packed, a.mid, a.gain)
                    op("wide_down", (640, length//8, 1), 128, jobs, a.mid, a.down)
                    continue
                offset = a.chosen+n*6+first
                if cpu:
                    # Retire both slot reads and the CPU inputs before
                    # handing any of the shared buffers to row workers.
                    start = first+length-cpu
                    jobs = wide_jobs(slots, order[start:start+cpu])
                    op("routed_up", (576, cpu, 1), 128, a.chosen, a.x,
                       a.mid, a.gain, offset+length-cpu)
                    dev.run(pending, slot_ids, a.chosen, early=early)
                    early, pending, slot_ids = 0, [], b""
                    dev.cpu_down(jobs, a.mid, a.down)
                if wide:
                    # Both packed widths feed the same eight-route down
                    # kernel. Keep them adjacent and issue it only once.
                    packed = 0
                    for width_up, count_up in groups:
                        if width_up < 8:
                            break
                        if count_up:
                            op("wide_up" if width_up == 16 else "half_strip_up",
                               (576, count_up//width_up, 1), 128, a.chosen, a.packed,
                               a.mid, a.gain, offset+packed)
                            packed += count_up
                    if packed:
                        op("wide_down", (640, packed//8, 1), 128, a.chosen, a.mid, a.down, offset)
                        offset += packed
                for group, size in groups:
                    if size and group < 8:
                        kernel = "tile" if group == 4 else "routed"
                        op(kernel+"_up", (576, size//group, 1), 128, a.chosen,
                           a.x, a.mid, a.gain, offset)
                        op(kernel+"_down", (1280, size//group, 1), 128, a.chosen,
                           a.mid, a.down, offset)
                        offset += size
                if cpu:
                    # Join both sets of writers before the ordered reduction.
                    late, = struct.unpack("<q", dev.run(out=a.mid, count=2))
                    session.stats.cpu_down += cpu
                    session.stats.cpu_late += late
                    # Back off on a CPU overrun and probe one additional
                    # job on success. Feedback never crosses a tile boundary.
                    cpu_limit = max(1, cpu//2) if late else min(24, cpu_limit+1)
            op("expand", (20, n, 1), 256, a.h, a.ffn, a.out, a.down)
        session.tokens.extend(ids)
        if final:
            prefix = ""
            collapse(a.ffn)
            last = a.x + (n-1)*5120
            norm("output_norm", last, 5120, 1)
            q8("output", last, a.logits, 5120, VOCAB, count=1, rounded=False)
            return array("f", dev.run(pending, slot_ids, a.chosen, out=a.logits, count=VOCAB, early=early))
        dev.run(pending, slot_ids, a.chosen, early=early)
        return None


class FlashSession:
    """One conversation. Direct construction creates a private engine."""

    def __init__(self, pack, *, context=4608, batch=4096, cache_gib=None, runner=None, fused_ffn=False, hybrid=False):
        engine = FlashEngine(pack, context=context, batch=batch, cache_gib=cache_gib,
                             runner=runner, fused_ffn=fused_ffn, hybrid=hybrid)
        try:
            self._bind(engine, True)
        except BaseException:
            engine.close()
            raise

    @classmethod
    def _attach(cls, engine):
        session = cls.__new__(cls)
        session._bind(engine, False)
        return session

    def _bind(self, engine, owner):
        self.engine = engine
        self._owner = owner
        self._busy = threading.Lock()
        self.context, self.batch = engine.context, engine.batch
        self.tokens = []
        self.stats = SessionStats()
        with engine._lock:
            if engine.closed:
                raise RuntimeError("closed Flash engine")
            if not engine._free:
                raise RuntimeError("no free Flash session slots")
            self._kv = engine._free.pop()

    @property
    def closed(self):
        return self._kv is None or self.engine.closed

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @contextmanager
    def _use(self, *, closing=False):
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("Flash session is already in use")
        try:
            if self.closed and not closing:
                raise RuntimeError("closed Flash session")
            yield
        finally:
            self._busy.release()

    def close(self):
        with self._use(closing=True), self.engine._lock:
            if self._kv is not None:
                self.tokens.clear()
                self.engine._free.append(self._kv)
                self._kv = None
                if self._owner:
                    self.engine.close()

    def reset(self):
        """Forget the visible sequence without disturbing other sessions."""
        with self._use(), self.engine._lock:
            self.tokens.clear()
            if self._owner:
                self.engine.cache.restart(self.engine._clock)
                self.engine._clock = 0

    def append(self, tokens):
        """Append prompt or decode IDs. Return logits for the following token."""
        with self._use():
            return self._append(tokens)

    def _append(self, tokens):
        if not tokens or len(self.tokens)+len(tokens) > self.context:
            raise ValueError("empty input or Flash context overflow")
        if any(type(t) is not int or not 0 <= t < VOCAB for t in tokens):
            raise ValueError("invalid Flash token")
        batch = self.engine.batch
        for start in range(0, len(tokens), batch):
            stop = min(len(tokens), start+batch)
            result = self.engine._forward(self, tokens[start:stop], stop == len(tokens))
        return result

    def generate(self, tokens, count, *, on_token=None):
        """Keep the conversation exclusive, releasing the engine between steps."""
        with self._use():
            return self._generate(tokens, count, on_token)

    def _generate(self, tokens, count, on_token):
        import time

        if count < 1 or len(self.tokens)+len(tokens)+count > self.context:
            raise ValueError("invalid Flash generation budget")
        hits, misses = self.stats.hits, self.stats.misses
        cpu_down = self.stats.cpu_down
        prefetched, useful = self.stats.prefetched, self.stats.useful
        start = time.perf_counter()
        scores = self._append(tokens)
        generated = []
        for i in range(count):
            if i:
                scores = self._append([generated[-1]])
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
            "cpu_down": self.stats.cpu_down-cpu_down,
            "expert_hits": self.stats.hits-hits, "expert_misses": self.stats.misses-misses,
            "expert_prefetched": self.stats.prefetched-prefetched,
            "expert_prefetch_used": self.stats.useful-useful,
        }
