"""Checked, single-file DeepSeek V4.1 Flash 1214 TQ2 layout and SSD reads."""

import heapq
import math
from collections import Counter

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
        self.dense = {}
        self.reads = []
        size = 0
        for name, kind, shape in _schema(rows):
            w = pack.weights.get(name)
            if w is None or (w.encoding, w.shape) != (kind, shape):
                raise ValueError(f"missing or incompatible Flash tensor {name}")
            if kind == "I8":
                self.tables[int(name.split(".")[1])] = w.span.offset
            elif not kind.startswith("TQ"):
                size = (size + 255) & ~255
                self.dense[name] = size // 4
                # Keep very large matrices from serializing startup on one worker.
                for j in range(0, w.span.size, 16 << 20):
                    self.reads.append((w.span.offset+j, 0, size+j, min(16 << 20, w.span.size-j)))
                size += w.span.size
        self.size = size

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


class SlotCache:
    """Retain popular experts across layers while pinning the current tile.

    Weights of past accesses halve every 32 tokens. A lazy heap lets a cold
    tile use the entire budget without reserving permanent staging slots.
    A failed read invalidates the entire session before slots can be reused.
    """

    def __init__(self, pack, budget, batch):
        self.capacity = budget // EXPERT_BYTES
        if self.capacity < min(384, 6*batch):
            raise ValueError("expert budget cannot pin a full tile")
        self.table = ExpertCache(pack, budget)
        self.live = {}
        self.scores = Counter()
        self.heap = []
        self.hits = self.misses = 0

    def plan(self, layer, ids, position):
        if any(not 0 <= i < 384 for i in ids):
            raise ValueError("invalid routed expert")
        counts = Counter((layer, i) for i in ids)
        reads = []
        pinned = []
        # A large prefill tile represents recent activity as well as its
        # first position. Cap its effective age at two half-lives.
        weight = math.exp2((position + max(0, len(ids)//6 - 64)) / 32)
        self.hits += len(ids)
        for key, count in counts.items():
            self.scores[key] += count * weight
            if key in self.live:
                slot = self.live[key]
            else:
                self.misses += 1
                self.hits -= 1
                if len(self.live) < self.capacity:
                    slot = len(self.live)
                else:
                    while True:
                        score, _, victim = heapq.heappop(self.heap)
                        if victim not in counts and victim in self.live and score == self.scores[victim]:
                            slot = self.live.pop(victim)
                            break
                self.live[key] = slot
                dst = slot * EXPERT_BYTES
                for span in self.table.spans(*key):
                    reads.append((span.offset, 1, dst, span.size))
                    dst += span.size
            pinned.append((self.scores[key], position, key))
        for entry in pinned:
            heapq.heappush(self.heap, entry)
        if len(self.heap) > 2*self.capacity:
            self.heap = [e for e in self.heap if e[2] in self.live and e[0] == self.scores[e[2]]]
            heapq.heapify(self.heap)
        return [self.live[layer, i] for i in ids], reads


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
    for j in range(count):
        first = len(order)
        reads = []
        for slot in ranked[j::count]:
            order.extend(groups[slot])
            reads.extend(cold[slot])
        waves.append((first, len(order)-first, sorted(reads)))
    return order, waves
