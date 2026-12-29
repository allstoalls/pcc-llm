"""Time natural-stop Muse chat turns and contiguous decode intervals.

Supply one examples.packed_model --chat request on stdin. Run each turn
from position zero. Retain the public answer and a digest of all generated
token IDs so equal answers cannot conceal different amounts of work.
"""

import argparse
import hashlib
import json
import math
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from pcc_llm.muse_chat import MuseChat
from pcc_llm.muse_metal import MetalMuse, build_muse_runner
from pcc_llm.packs import open_pack


def intervals(samples, width):
    """Cover every step. Distinguish a short tail from full intervals."""
    if width < 1 or any(ns <= 0 for ns in samples):
        raise ValueError("expected positive interval width and durations")
    rows = []
    for start in range(0, len(samples), width):
        part = samples[start:start+width]
        rows.append({"first_step": start+1, "steps": len(part),
                     "tokens_per_second": len(part)*1e9/sum(part)})
    return rows


def trajectory(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def gpu_sample(intervals, position, count, start_ns, elapsed_ns):
    """Attribute elapsed time without mixing host and Metal clock epochs."""
    if not intervals or any(not (math.isfinite(a) and math.isfinite(b) and 0 < a < b)
                            for a, b in intervals):
        raise RuntimeError("invalid Metal GPU timestamps")
    busy = sum(b-a for a, b in intervals)
    span = intervals[-1][1]-intervals[0][0]
    return {"position": position, "count": count, "start_ns": start_ns,
            "elapsed_ns": elapsed_ns, "gpu_ns": round(busy*1e9),
            "between_buffers_ns": round((span-busy)*1e9), "buffers": len(intervals)}


class TimedMuse(MetalMuse):
    def _submit(self, tokens, mode, cancel):
        if not self.profile_metal:
            return super()._submit(tokens, mode, cancel)
        pos = self.position
        stamp = time.time_ns()
        start = time.perf_counter_ns()
        result = super()._submit(tokens, mode, cancel)
        elapsed = time.perf_counter_ns()-start
        self.metal_samples.append(gpu_sample(self.last_gpu_intervals, pos, len(tokens), stamp, elapsed))
        return result

    def generate(self, tokens, count, *, cancel=None):
        self.metal_samples = []
        self.step_ns = []
        ids = super().generate(tokens, count, cancel=cancel)
        self.trajectory = trajectory(ids)
        return ids

    def step(self, token, **options):
        start = time.perf_counter_ns()
        choice = super().step(token, **options)
        self.step_ns.append(time.perf_counter_ns()-start)
        return choice


def measure(chat, model, prompt, count, repeats, width):
    if not prompt or min(count, repeats, width) < 1 or len(prompt)+count > model.plan.context:
        raise ValueError("expected a prompt, positive counts and enough context")
    # Touch every layer, prefill and decode pipelines, and the output head.
    model.reset()
    model.generate(prompt[:min(len(prompt), model.plan.batch_size)], min(3, count))
    reference = None
    for _ in range(repeats):
        model.reset()
        result = chat.complete_prompt(model, prompt, count)
        timing = model.last_generation
        if model.reused or len(model.step_ns) != timing["decode_positions"]:
            raise RuntimeError("inconsistent chat measurement")
        if reference is None:
            reference = model.trajectory
        if model.trajectory != reference:
            raise RuntimeError("chat trajectory changed between trials")
        yield {**result, "timing": timing, "memory": model.memory(),
               "trajectory_sha256": model.trajectory, "step_ns": model.step_ns,
               "intervals": intervals(model.step_ns, width)}


def strata_runs(chat, prompt, args, *, prefix=()):
    """Use the upstream binary's own clocks and the same rendered IDs over stdio."""
    if args.kv_dtype != "f16" or not 64 <= args.batch_size <= 2048:
        raise ValueError("Strata Metal comparison needs f16 KV and a prefill chunk in 64..2048")
    if min(args.count, args.repeats) < 1 or len(prompt)+args.count > args.context:
        raise ValueError("invalid Strata measurement budget")
    command = [*prefix, args.strata, "--model", args.model, "--ctx", str(args.context),
               "--kv", "fp16", "--kv-swa", "fp16", "--prefill-chunk", str(args.batch_size),
               "--parallel", "1", "--temp", "0", "--suffix", "0", "--serve-stdio"]

    def turn(ids, count):
        return json.dumps({"ids": ids, "max_tokens": count, "temperature": 0, "reuse": False}) + "\n"

    warmup = turn(prompt[:args.batch_size], min(3, args.count))
    requests = warmup + turn(prompt, args.count)*args.repeats
    run = subprocess.run(command, input=requests, text=True, stdout=subprocess.PIPE, check=True)
    records = [json.loads(line) for line in run.stdout.splitlines()]
    if (len(records) != args.repeats+2 or not records[0].get("ready")
            or not records[1].get("ids")):
        raise RuntimeError("invalid Strata startup or warmup")
    for row in records[2:]:
        ids = row.get("ids")
        if not ids or row["n"] != len(prompt) or row["cached_tokens"] != 0:
            raise RuntimeError("inconsistent or cached Strata turn")
        steps = len(ids)-1
        yield {
            "engine": "strata-glimmer", "message": chat.response(ids),
            "trajectory_sha256": trajectory(ids),
            "timing": {"prefill_positions": len(prompt), "decode_positions": steps,
                       "prefill_ms": row["pp_s"]*1000, "decode_ms": row["seconds"]*1000,
                       "prefill_tokens_per_second": len(prompt)/row["pp_s"],
                       "decode_tokens_per_second": steps/row["seconds"] if steps else None},
        }


def build(directory, compiler):
    if compiler is None:
        command = None
    elif compiler == "pcc0":
        command = [sys.executable, "-m", "pcc"]
    else:
        command = [compiler]
    start = time.perf_counter_ns()
    runner = build_muse_runner(directory, compiler=command)
    elapsed = time.perf_counter_ns()-start
    artifacts = [Path(directory)/"muse_runner.py", Path(directory)/"muse_runner.ll", runner]
    return runner, {"compiler": compiler or "host API", "build_ms": elapsed/1e6,
                    "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts}}


def peak_footprint(path):
    """Darwin time -l reports the engine process high-water mark in bytes."""
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields[1:] == ["peak", "memory", "footprint"] and int(fields[0]) > 0:
            return int(fields[0])
    raise RuntimeError("missing engine peak memory footprint")


def benchmark(pack, work, args, request, prefix):
    chat = MuseChat(pack.metadata)
    prompt = chat.encode_chat(**request)
    if args.strata:
        yield from strata_runs(chat, prompt, args, prefix=prefix)
        return
    runner, receipt = build(work, args.compiler)
    with TimedMuse(pack, [*prefix, runner], args.context, batch_size=args.batch_size, kv_dtype=args.kv_dtype) as model:
        model.profile_metal = args.profile_metal
        for result in measure(chat, model, prompt, args.count, args.repeats, args.interval):
            if args.profile_metal:
                result["metal_samples"] = model.metal_samples
            yield {**result, "plan": model.plan.describe(), "build": receipt}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    engine = parser.add_mutually_exclusive_group()
    engine.add_argument("--compiler", help="pcc0 or path to a native pcc1 (default: host API)")
    engine.add_argument("--strata", help="path to upstream strata-glimmer for an external comparison")
    parser.add_argument("--kv-dtype", choices=("f32", "f16"), default="f32")
    parser.add_argument("--context", type=int, default=4608)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--interval", type=int, default=20)
    parser.add_argument("--peak-memory", action="store_true",
                        help="include macOS engine peak footprint over startup, warmup and all turns")
    parser.add_argument("--profile-metal", action="store_true",
                        help="collect GPU time per PCC submission in a separate diagnostic run")
    args = parser.parse_args()
    if args.profile_metal and args.strata:
        parser.error("--profile-metal requires the native PCC runner")
    if args.peak_memory and sys.platform != "darwin":
        parser.error("--peak-memory requires macOS /usr/bin/time")
    request = json.load(sys.stdin)
    with open_pack(args.model) as pack, tempfile.TemporaryDirectory() as work:
        stats = Path(work)/"engine.time"
        prefix = ["/usr/bin/time", "-l", "-o", str(stats)] if args.peak_memory else []
        rows = benchmark(pack, work, args, request, prefix)
        if args.peak_memory:
            # The meter only publishes its result once the engine exits.
            rows = list(rows)
            peak = peak_footprint(stats)
            for row in rows:
                row.setdefault("memory", {})["engine_peak_footprint_bytes"] = peak
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
