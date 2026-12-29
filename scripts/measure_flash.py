"""Match ds4-bench raw prompt prefill and teacher-forced token steps."""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

from pcc_llm.flash_metal import FlashSession
from pcc_llm.flash_tokenizer import FlashTokenizer
from pcc_llm.muse_driver import flash_runner
from pcc_llm.packs import open_pack


def measure(session, ids, count, steps, reference=None):
    if count < 1 or steps < 1 or count+steps > min(len(ids), session.context):
        raise ValueError("need the complete prompt and continuation within the session")
    start = time.perf_counter()
    logits = session.append(ids[:count])
    prefill = time.perf_counter()-start
    cold = session.cache.misses
    times = []
    for token in ids[count:count+steps]:
        start = time.perf_counter()
        session.append([token])
        times.append(time.perf_counter()-start)
    if not all(map(math.isfinite, logits)):
        raise ArithmeticError("nonfinite Flash frontier")
    data = {
        "prefill_tokens": count, "prefill_tps": count/prefill,
        "gen_tokens": steps, "gen_tps": steps/sum(times), "gen_first_ms": times[0]*1000,
        "gen_steady_tps": (steps-1)/sum(times[1:]) if steps > 1 else None,
        "prefill_misses": cold, "gen_misses": session.cache.misses-cold,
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
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--cache-gib", type=int, default=20)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--reference", type=Path, help="ds4-bench frontier logits JSON")
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text()) if args.reference else None
    with open_pack(args.model) as pack:
        ids = FlashTokenizer(pack.metadata).encode(args.prompt.read_bytes().decode())
        batch = min(1024, args.prefill) if args.batch_size is None else args.batch_size
        with (
            flash_runner() as (runner, driver),
            FlashSession(pack, context=args.context, batch=batch,
                         cache_gib=args.cache_gib, runner=runner) as session,
        ):
            data = measure(session, ids, args.prefill, args.steps, reference)
            data.update(driver=driver, cache_gib=args.cache_gib, context=args.context)
            print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
