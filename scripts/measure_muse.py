"""Measure warmed Muse prompt ingestion and fixed-length greedy continuation."""

import argparse
import json
import statistics
import tempfile
import time

from pcc_llm.muse_metal import MetalMuse, build_muse_runner
from pcc_llm.muse_options import add_inference_options, compiler_command
from pcc_llm.packs import open_pack


def measure(engine, prompt, steps, repeats):
    """The continuation makes each following prompt shorter than the retained KV prefix."""
    if not prompt or steps < 1 or repeats < 1:
        raise ValueError("expected a prompt, positive step count and positive repeats")
    samples = []
    expected = None
    for _ in range(repeats + 1):
        start = time.perf_counter_ns()
        ids = engine.generate(prompt, 1)
        first = time.perf_counter_ns()
        for _step in range(steps):
            # Fix the work per repeat, even if the model emits EOT.
            ids.append(engine.step(ids[-1]))
        end = time.perf_counter_ns()
        if engine.reused or first <= start or end <= first:
            raise RuntimeError("invalid or reused measurement")
        if expected is None:
            warmup = first-start, end-first
            expected = ids
            continue
        if ids != expected:
            raise RuntimeError("different token trajectory across trials")
        samples.append((first-start, end-first))
    prompt_ns = statistics.median(t[0] for t in samples)
    decode_ns = statistics.median(t[1] for t in samples)
    return {
        "prompt_positions": len(prompt), "decode_positions": steps,
        "median_prefill_ms": prompt_ns / 1e6, "median_decode_ms_per_token": decode_ns / (steps * 1e6),
        "prefill_tokens_per_second": len(prompt) * 1e9 / prompt_ns,
        "decode_tokens_per_second": steps * 1e9 / decode_ns,
        # One byte/ns is one decimal GB/s. This measures useful packed
        # weight throughput, independent of cache hits and other traffic.
        "effective_projection_gb_per_second": engine.plan.projection_bytes * steps / decode_ns,
        "warmup_ns": warmup, "samples_ns": samples, "generated_ids": expected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--tokens", type=int, nargs="+", required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--context", type=int, help="reserved positions including the prompt")
    parser.add_argument("--repeats", type=int, default=5)
    add_inference_options(parser)
    args = parser.parse_args()
    needed = len(args.tokens) + args.steps
    context = needed if args.context is None else args.context
    if args.steps < 1 or args.repeats < 1 or context < needed:
        parser.error("expected positive steps, repeats and space for the full continuation")
    with open_pack(args.model) as pack, tempfile.TemporaryDirectory() as work:
        runner = build_muse_runner(work, compiler=compiler_command(args.compiler))
        with MetalMuse(pack, runner, context, batch_size=args.batch_size, kv_dtype=args.kv_dtype) as model:
            result = measure(model, args.tokens, args.steps, args.repeats)
            result.update(plan=model.plan.describe(), counters=model.counters(), memory=model.memory())
            print(json.dumps(result))


if __name__ == "__main__":
    main()
