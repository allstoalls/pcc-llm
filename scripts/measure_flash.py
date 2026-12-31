"""Match ds4-bench raw prompt prefill and teacher-forced token steps."""

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

from pcc_llm.flash_layout import EXPERT_BYTES
from pcc_llm.flash_metal import FlashSession
from pcc_llm.flash_tokenizer import FlashTokenizer
from pcc_llm.muse_driver import flash_runner
from pcc_llm.packs import open_pack


def measure(session, ids, count, steps, reference=None, *, trace=None):
    if count < 1 or steps < 1 or count+steps > min(len(ids), session.context):
        raise ValueError("need the complete prompt and continuation within the session")
    def record(scores):
        if trace is not None:
            if not all(map(math.isfinite, scores)):
                raise ArithmeticError("nonfinite continuation logits")
            trace.append({"first": max(range(len(scores)), key=scores.__getitem__),
                          "sha256": hashlib.sha256(scores.tobytes()).hexdigest()})

    stats = session.stats
    transferred, concurrent = stats.expert_bytes, stats.overlapped_bytes
    initial_misses = stats.misses
    cpu_down, cpu_late = stats.cpu_down, stats.cpu_late
    prefetched, useful = stats.prefetched, stats.useful
    start = time.perf_counter()
    logits = session.append(ids[:count])
    prefill = time.perf_counter()-start
    record(logits)
    cold = stats.misses-initial_misses
    cpu_down = stats.cpu_down-cpu_down
    cpu_late = stats.cpu_late-cpu_late
    loaded = stats.expert_bytes-transferred
    overlapping = stats.overlapped_bytes-concurrent
    early_loads = stats.prefetched-prefetched
    early_used = stats.useful-useful
    times = []
    for token in ids[count:count+steps]:
        start = time.perf_counter()
        scores = session.append([token])
        times.append(time.perf_counter()-start)
        record(scores)
    if not all(map(math.isfinite, logits)):
        raise ArithmeticError("nonfinite Flash frontier")
    data = {
        "prefill_cpu_down": cpu_down, "prefill_cpu_late": cpu_late,
        "prefill_tokens": count, "prefill_tps": count/prefill,
        "gen_tokens": steps, "gen_tps": steps/sum(times), "gen_first_ms": times[0]*1000,
        "gen_steady_tps": (steps-1)/sum(times[1:]) if steps > 1 else None,
        "prefill_prefetched": early_loads, "prefill_prefetch_used": early_used,
        "prefill_loads": loaded//EXPERT_BYTES,
        "prefill_expert_bytes": loaded, "prefill_overlapped_bytes": overlapping,
        "gen_expert_bytes": stats.expert_bytes-transferred-loaded,
        "prefill_misses": cold, "gen_misses": stats.misses-initial_misses-cold,
        "argmax_id": max(range(len(logits)), key=logits.__getitem__),
    }
    if reference is not None:
        if reference["frontier_tokens"] != count or len(reference["logits"]) != len(logits):
            raise ValueError("different frontier or vocabulary size")
        data.update(reference_argmax=reference["argmax_id"],
                    logit_correlation=statistics.correlation(logits, reference["logits"]),
                    logit_mae=statistics.mean(abs(x-y) for x, y in zip(logits, reference["logits"])))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("prompt", type=Path)
    parser.add_argument("--prefill", type=int, default=256)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--context", type=int, default=4608)
    parser.add_argument("--cache-gib", type=int, help="pin expert pool size in GiB (default automatic)")
    parser.add_argument("--batch-size", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--hybrid", action="store_true", help="split sparse Flash projections between NEON and Metal")
    mode.add_argument("--fused-ffn", action="store_true",
                        help="measure experimental fused Q8 and compact routes on long tiles")
    parser.add_argument("--trace", type=Path, help="save a top ID and full logit digest per position")
    parser.add_argument("--reference", type=Path, help="ds4-bench frontier logits JSON")
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text()) if args.reference else None
    with open_pack(args.model) as pack:
        ids = FlashTokenizer(pack.metadata).encode(args.prompt.read_bytes().decode())
        batch = min(4096, args.prefill) if args.batch_size is None else args.batch_size
        with (
            flash_runner(hybrid=args.hybrid) as (runner, driver),
            FlashSession(pack, context=args.context, batch=batch,
                         cache_gib=args.cache_gib, runner=runner, fused_ffn=args.fused_ffn, hybrid=args.hybrid) as session,
        ):
            trace = [] if args.trace else None
            data = measure(session, ids, args.prefill, args.steps, reference, trace=trace)
            if trace is not None:
                args.trace.write_text(json.dumps({"prefill": args.prefill, "steps": args.steps,
                                                 "positions": trace}, indent=2) + "\n")
            data.update(driver=driver, cache_gib=session.engine.cache_gib, context=args.context,
                        fused_ffn=args.fused_ffn)
            print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
