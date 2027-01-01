"""Checked, single-file DeepSeek V4.1 Flash 1214 TQ2 layout and SSD reads."""

import heapq
import math
import mmap
from collections import Counter
from typing import NamedTuple

from .experts import ExpertCache

VOCAB = 129280
LAYERS = 40
EXPERT_BYTES = 9953280
KV_SOURCES = (2, 8, 14, 20)
INDEX_SOURCES = (*KV_SOURCES, 24, 28, 32, 36)
ENGRAM = (1, 14)
RATIOS = (0,) * 2 + (2,) * 18 + (1,) * 20


def _schema(rows):
    yield "token_embd.weight", "F16", (VOCAB, 5120)
    yield "output.weight", "Q8_0", (VOCAB, 5120)
    yield "output_norm.weight", "F32", (5120,)
    for i in range(LAYERS):
        prefix = f"blk.{i}."
        for op in ("attn", "ffn"):
            yield prefix + f"hc_{op}_fn.weight", "F16", (24, 20480)
            yield prefix + f"hc_{op}_base.weight", "F32", (24,)
            yield prefix + f"hc_{op}_scale.weight", "F32", (3,)
            yield prefix + op + "_norm.weight", "F32", (5120,)
        yield prefix + "attn_sinks.weight", "F32", (64,)
        yield prefix + "attn_q_a_norm.weight", "F32", (1280,)
        yield prefix + "attn_kv_a_norm.weight", "F32", (512,)
        yield prefix + "ffn_gate_inp.weight", "F32", (384, 5120)
        yield prefix + "exp_probs_b.bias", "F32", (384,)
        yield prefix + "exp_probs_b_vl.bias", "F32", (384,)
        for key, shape in (("attn_q_a", (1280, 5120)), ("attn_q_b", (32768, 1280)),
                           ("attn_kv", (512, 5120)), ("attn_output_a", (8192, 4096)),
                           ("attn_output_b", (5120, 8192))):
            yield prefix + key + ".weight", "Q8_0", shape
        for op in ("gate", "up", "down"):
            shape = (5120, 2304) if op == "down" else (2304, 5120)
            yield prefix + f"ffn_{op}_shexp.weight", "Q8_0", shape
            kind = "TQ2_5" if op == "down" else "TQ2"
            yield prefix + f"ffn_{op}_exps.weight", kind, (384, *shape)
        if i in ENGRAM:
            yield prefix + "engram_embd.weight", "I8", (rows[ENGRAM.index(i)], 264)
            yield prefix + "engram_kv.weight", "F16", (25600, 6144)
            for op in ("k", "q"):
                yield prefix + f"engram_{op}_norm.weight", "F32", (4, 5120)
        if i in KV_SOURCES:
            yield prefix + "attn_compressor_kv.weight", "F16", (512, 5120)
            yield prefix + "attn_compressor_norm.weight", "F32", (512,)
            yield prefix + "indexer.attn_k.weight", "F16", (128, 512)
            yield prefix + "indexer.k_norm.weight", "F32", (128,)
            if RATIOS[i] == 2:
                yield prefix + "attn_compressor_gate.weight", "F16", (512, 5120)
        if i in INDEX_SOURCES:
            yield prefix + "indexer.attn_q_b.weight", "F16", (4096, 1280)
            yield prefix + "indexer.proj.weight", "F16", (32, 5120)


class DenseRef(NamedTuple):
    region: int
    word: int


def map_ranges(dense, page=mmap.PAGESIZE):
    """Merge consecutive file pages without wrapping the interleaved MoE banks."""
    regions = []
    refs = {}
    for name, span in sorted(dense.items(), key=lambda item: item[1].offset):
        start = span.offset - span.offset % page
        end = span.offset + span.size
        if span.offset % 4:
            raise ValueError("misaligned Flash tensor")
        if regions and start < regions[-1][0] + regions[-1][1] + page:
            start = regions[-1][0]
            regions[-1] = (start, end - start)
        else:
            regions.append((start, end - start))
        refs[name] = DenseRef(len(regions), (span.offset - start)//4)
    return regions, refs


class FlashLayout:
    def __init__(self, pack):
        if pack.architecture != "deepseek41" or pack.format != "GGUF" or len(pack.sources) != 1:
            raise ValueError("expected one DeepSeek V4.1 Flash 1214 TQ2 GGUF")
        meta = {k.removeprefix("deepseek41."): v for k, v in pack.metadata.items()}
        for k, v in {"compress_ratios": list(RATIOS), "kv_source_layer_ids": list(KV_SOURCES),
                     "index_source_layer_ids": list(INDEX_SOURCES), "index_topk": 512,
                     "sliding_window": 128, "num_hidden_layers": LAYERS, "num_experts_per_tok": 6,
                     "engram.layer_ids": list(ENGRAM), "engram.encoding": "e4m3_e8m0_32_row264",
                     "engram.pad_id": 2, "engram.compressed_vocab_size": 99092,
                     "routed_scaling_factor": 1.5, "swiglu_limit": 10.0,
                     "rope_theta": 10000, "compress_rope_theta": 160000}.items():
            if meta.get(k) != v:
                raise ValueError(f"incompatible Flash metadata {k}")
        self.ids = meta.get("engram.token_map", [])
        self.primes = meta.get("engram.primes", [])
        self.factors = meta.get("engram.multipliers", [])
        if (len(self.ids) != VOCAB or len(self.primes) != 48 or len(self.factors) != 8
                or any(type(i) is not int or not 0 <= i < 99092 for i in self.ids)
                or any(type(i) is not int or i < 2 for i in self.primes)
                or any(type(i) is not int or not i & 1 or not 0 < i <= (2**63-1)//99092
                       for i in self.factors)):
            raise ValueError("invalid Engram hash metadata")
        rows = [sum(self.primes[:24]), sum(self.primes[24:])]
        if rows != meta.get("engram.rows"):
            raise ValueError("invalid Engram row counts")
        self.tables = {}
        dense = {}
        for name, kind, shape in _schema(rows):
            w = pack.weights.get(name)
            if w is None or (w.encoding, w.shape) != (kind, shape):
                raise ValueError(f"missing or incompatible Flash tensor {name}")
            if name == "token_embd.weight":
                self.embedding = w.span.offset
            elif kind == "I8":
                self.tables[int(name.split(".")[1])] = w.span.offset
            elif not kind.startswith("TQ"):
                dense[name] = w.span
        self.regions, self.dense = map_ranges(dense)

    def engram_reads(self, layer, history, tokens, dst):
        which = ENGRAM.index(layer)
        factors = self.factors[4*which:4*which+4]
        primes = self.primes[24*which:24*which+24]
        tail = ([2]*3 + [self.ids[i] for i in history[-3:]])[-3:]
        for token in tokens:
            tail.append(self.ids[token])
            key = tail[-1] * factors[0]
            base = 0
            for j in range(3):
                key ^= tail[-2-j] * factors[j+1]
                for prime in primes[j*8:j*8+8]:
                    yield (self.tables[layer]+(base+key % prime)*264, 2, dst, 264)
                    base += prime
                    dst += 264


class ExpertSlots:
    """Retain popular experts across layers while pinning the current tile.

    Weights of past accesses halve every 32 tokens. A lazy heap lets a cold
    tile use the entire budget without reserving permanent staging slots.
    A failed read invalidates the entire session before slots can be reused.
    """

    def __init__(self, pack, budget, batch, *, slot_bytes, experts, top_k):
        self.slot_bytes = slot_bytes
        self.experts = experts
        self.top_k = top_k
        self.capacity = budget // slot_bytes
        if self.capacity < min(experts, top_k*batch):
            raise ValueError("expert budget cannot pin a full tile")
        self.table = ExpertCache(pack, budget)
        self.live = {}
        self.scores = Counter()
        self.heap = []
        self.hits = self.misses = self.prefetched = self.useful = 0
        self._prefix = set()

    def restart(self, length):
        """Rebase resident popularity before position numbers restart at zero."""
        factor = math.exp2(-length/32)
        # Give a resident slot priority over a single cold use in a new
        # prompt, but let two new uses displace a low-frequency incumbent.
        # Bound prior popularity so the new sequence can change the mix.
        self.scores = Counter({k: min(4.0, max(1.5, self.scores[k]*factor))
                               for k in self.live})
        self.heap = [(self.scores[k], -1, k) for k in self.live]
        heapq.heapify(self.heap)

    def _stage(self, requested):
        """Install missing slots. Submitted reads must finish before use.

        The previous wave has retired. Keep every requested slot pinned
        until the last eviction, including hits later in the iteration.
        """
        reads = []
        for key in requested:
            if key in self.live:
                continue
            if len(self.live) < self.capacity:
                slot = len(self.live)
            else:
                while True:
                    entry = heapq.heappop(self.heap)
                    score, _, victim = entry
                    if victim not in self.live or score != self.scores[victim]:
                        continue
                    if victim in requested:
                        continue
                    slot = self.live.pop(victim)
                    break
            self.live[key] = slot
            dst = slot * self.slot_bytes
            spans = self.table.spans(*key)
            if sum(s.size for s in spans) > self.slot_bytes:
                raise ValueError("expert exceeds slot size")
            for span in spans:
                reads.append((span.offset, 1, dst, span.size))
                dst += span.size
        return reads

    def plan(self, layer, ids, position):
        if any(not 0 <= i < self.experts for i in ids):
            raise ValueError("invalid routed expert")
        # Large tiles repeat the same keys thousands of times. Count
        # integers first and build one cache key per distinct expert.
        counts = {(layer, i): count for i, count in Counter(ids).items()}
        staged = len(self._prefix)
        if staged:
            if not self._prefix.issubset(counts):
                raise RuntimeError("Flash prefix not included in tile")
            self.useful += staged
            self._prefix.clear()
        missed = sum(key not in self.live for key in counts)
        self.hits += len(ids)-missed-staged
        self.misses += missed+staged
        reads = self._stage(counts) if missed else []
        # A large prompt should not drown out the continuation. Mix
        # global frequency with the last 192 positions and cap the total
        # prompt contribution at 64 positions at the current frontier.
        n = len(ids)//self.top_k
        weight = math.exp2(position/32)
        if n > 64:
            weight = math.exp2((position+n)/32)*min(64, n/4)
            window = min(192, n)
            recent = Counter(ids[-self.top_k*window:])
        for key, count in counts.items():
            if n > 64:
                count = 0.125*count/n + 0.875*recent[key[1]]/window
            self.scores[key] += count * weight
            heapq.heappush(self.heap, (self.scores[key], position, key))
        if len(self.heap) > 2*self.capacity:
            self.heap = [e for e in self.heap if e[2] in self.live and e[0] == self.scores[e[2]]]
            heapq.heapify(self.heap)
        if n > 64:
            slots = {key[1]: self.live[key] for key in counts}
            return list(map(slots.__getitem__, ids)), reads
        return [self.live[layer, i] for i in ids], reads


class SlotCache(ExpertSlots):
    """DeepSeek Flash slots with confirmed prefix staging."""

    def __init__(self, pack, budget, batch):
        super().__init__(pack, budget, batch, slot_bytes=EXPERT_BYTES, experts=384, top_k=6)

    def stage_prefix(self, layer, ids):
        """Start reads for confirmed routes while the rest of the tile runs.

        Only split a cold layer. Entries added here are pinned by omission
        from the eviction heap until plan scores the entire tile once.
        """
        if any(not 0 <= i < 384 for i in ids):
            raise ValueError("invalid routed expert")
        if self._prefix:
            raise RuntimeError("unconsumed Flash prefix")
        if self.capacity < 384 or any(k[0] == layer for k in self.live):
            return []
        # Leave alternate high-fanout slots for the second wave. Taking
        # every hot slot up front leaves very little work for that wave.
        ranked = [i for i, _ in Counter(ids).most_common(88)]
        if len(ranked) > 80:
            ranked = ranked[:16:2] + ranked[16:]
        keys = dict.fromkeys((layer, i) for i in ranked)
        self._prefix.update(keys)
        jobs = sorted(self._stage(keys))
        self.prefetched += len(keys)
        return jobs


def decode_reads(loads):
    """Split isolated misses to expose more concurrent reads during decode."""
    stride = 2 << 20
    return [(offset+i, target, dest+i, min(size-i, stride))
            for offset, target, dest, size in loads for i in range(0, size, stride)]


def wide_jobs(slots, order):
    """Pack one slot and route into each GPU job, preserving strip padding.

    A 48 GiB cache holds fewer than 5,200 slots. A 4,096-token tile
    contains at most 24,576 routes. The unused slot 0xffff marks padding.
    """
    return [(slots[i] << 16) | i if i >= 0 else 0xffff0000 for i in order]


def route_waves(slots, loads, width=1):
    """Return a permutation and disjoint waves of (first, length, reads).

    Wave zero uses resident slots only. Each subsequent wave runs while the
    next is read. Repeated uses of one slot stay together for cache locality.
    The final reduction still adds contributions in the original route order.
    """
    groups = {}
    for i, slot in enumerate(slots):
        groups.setdefault(slot, []).append(i)
    cold = {}
    for read in loads:
        cold.setdefault(read[2] // EXPERT_BYTES, []).append(read)
    if width > 1:
        for ids in groups.values():
            ids.extend([-1]*(-len(ids) % width))
    order = [i for slot, ids in groups.items() if slot not in cold for i in ids]
    waves = [(0, len(order), [])]
    count = min(8, (len(cold)+15)//16)
    ranked = sorted(cold, key=lambda slot: -len(groups[slot]))
    # When the ready wave includes at least half a full tile, its GPU
    # work can cover one combined read for the remaining selected slots.
    if width == 16 and len(order) >= 2048*6:
        batches = [ranked]
    elif width == 16 and count > 1:
        # Split the busiest slots between the first two waves so
        # neither exhausts the work that hides the following reads.
        batches = [ranked[:32:2], ranked[1:32:2]+ranked[32:96],
                   ranked[96:224], ranked[224:]]
    else:
        batches = [ranked[j::count] for j in range(count)]
    for group in batches:
        if not group:
            continue
        first = len(order)
        reads = []
        for slot in group:
            order.extend(groups[slot])
            reads.extend(cold[slot])
        waves.append((first, len(order)-first, sorted(reads)))
    return order, waves


class ExpertWave(NamedTuple):
    first: int
    length: int
    incoming: list
    groups: tuple
    cpu: int = 0


def expert_waves(slots, loads, width, *, hybrid=False, cpu_limit=24):
    """Keep the IO boundaries, grouping short tails by their actual size.

    CPU projections use entire single-use experts in the last wave. Only
    lend one for every 512 wide positions left to cover it on Metal.
    """
    if width == 1 and len(slots) == 6 and len(set(slots)) == 6:
        # Top-six decode has no repeated experts or padding. Keep the
        # resident prefix in route order, then follow the SSD read plan.
        if not loads:
            return list(range(6)), [ExpertWave(0, 6, [], ((1, 6),))]
        missing = dict.fromkeys(dst//EXPERT_BYTES for _, _, dst, _ in loads)
        order = [i for i, slot in enumerate(slots) if slot not in missing]
        ready = len(order)
        order.extend(slots.index(slot) for slot in missing)
        return order, [ExpertWave(0, ready, [], ((1, ready),)),
                       ExpertWave(ready, 6-ready, sorted(loads), ((1, 6-ready),))]
    order, waves = route_waves(slots, loads, width)
    if width != 16 or not hybrid:
        return order, [ExpertWave(i, n, reads, ((width, n),)) for i, n, reads in waves]
    jobs, result = [], []
    for wave, (first, length, reads) in enumerate(waves):
        full, half, small, tail, single = [], [], [], [], []
        for start in range(first, first+length, 16):
            if order[start+8] >= 0:
                full.extend(order[start:start+16])
            elif order[start+4] >= 0:
                half.extend(order[start:start+8])
            elif order[start+1] >= 0:
                small.extend(order[start:start+4])
            elif start > first and slots[order[start-16]] == slots[order[start]]:
                tail.append(order[start])
            else:
                single.append(order[start])
        packed = len(full)+len(half)
        cpu = min(len(single), packed//512, cpu_limit, 24) if wave == len(waves)-1 else 0
        groups = ((16, len(full)), (8, len(half)), (4, len(small)), (1, len(tail)+len(single)-cpu))
        begin = len(jobs)
        jobs.extend(full)
        jobs.extend(half)
        jobs.extend(small)
        jobs.extend(tail)
        jobs.extend(single)
        result.append(ExpertWave(begin, len(jobs)-begin, reads, groups, cpu))
    return jobs, result
