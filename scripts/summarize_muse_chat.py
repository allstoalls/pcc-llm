"""Combine repeated measure_muse_chat JSONL for one engine and one prompt."""

import argparse
import json
import math
from pathlib import Path

from scripts.measure_muse_chat import intervals


def profile_totals(row):
    """Separate prefill and decode using positions, including single-token tails."""
    timing = row["timing"]
    split = timing["prefill_positions"]
    totals = {"prefill": [0, 0, 0], "decode": [0, 0, 0]}
    pos = 0
    for sample in row["metal_samples"]:
        count = sample["count"]
        if (sample["position"] != pos or count <= 0 or pos < split < pos + count
                or (pos >= split and count != 1)):
            raise ValueError("inconsistent Metal profile positions")
        values = totals["prefill" if pos < split else "decode"]
        for i, key in enumerate(("elapsed_ns", "gpu_ns", "between_buffers_ns")):
            values[i] += sample[key]
        pos += count
    if pos != split + timing["decode_positions"]:
        raise ValueError("incomplete Metal profile")
    return totals


def summarize(rows, width=20, target=10.0):
    """Weight rates by time and count only complete, within-turn intervals."""
    if not rows or width < 1 or not math.isfinite(target) or target <= 0:
        raise ValueError("expected trials, a positive interval and a positive finite target")

    def identity(row):
        build = row.get("build", {})
        return (row.get("engine"), row.get("plan"), build.get("compiler"), build.get("sha256"),
                "step_ns" in row, "metal_samples" in row,
                row["timing"]["prefill_positions"], row["timing"]["decode_positions"],
                row["trajectory_sha256"], row["message"])

    first = rows[0]
    rates = []
    for row in rows:
        if identity(row) != identity(first):
            raise ValueError("inconsistent engine, plan, lengths or output")
        if "step_ns" in row:
            if len(row["step_ns"]) != row["timing"]["decode_positions"]:
                raise ValueError("incomplete decode timings")
            rates.extend(part["tokens_per_second"] for part in intervals(row["step_ns"], width)
                         if part["steps"] == width)
        elif row.get("engine") != "strata-glimmer":
            raise ValueError("missing decode timings")

    def rate(stage):
        positions = first["timing"][stage+"_positions"]
        if not positions:
            return None
        elapsed = [row["timing"][stage+"_ms"] for row in rows]
        if not all(math.isfinite(ms) and ms > 0 for ms in elapsed):
            raise ValueError("invalid elapsed time")
        return positions * len(rows) * 1000 / math.fsum(elapsed)

    def peak(name):
        values = [row.get("memory", {}).get(name) for row in rows]
        return max(values) if None not in values else None

    profile = {}
    if "metal_samples" in first:
        totals = [profile_totals(row) for row in rows]
        for stage in ("prefill", "decode"):
            elapsed, gpu, gap = map(sum, zip(*(r[stage] for r in totals), strict=True))
            if elapsed:
                profile[stage + "_gpu_fraction"] = gpu/elapsed
                profile[stage + "_between_buffers_fraction"] = gap/elapsed

    return {
        **profile,
        "trials": len(rows),
        "prefill_positions": first["timing"]["prefill_positions"],
        "decode_positions": first["timing"]["decode_positions"],
        "trajectory_sha256": first["trajectory_sha256"],
        "prefill_tokens_per_second": rate("prefill"),
        "decode_tokens_per_second": rate("decode"),
        "engine_peak_footprint_bytes": peak("engine_peak_footprint_bytes"),
        "metal_peak_observed_bytes": peak("metal_peak_observed_bytes"),
        "interval_steps": width, "target": target,
        "complete_intervals": len(rates), "above_target": sum(v > target for v in rates),
        "slowest_interval_tokens_per_second": min(rates, default=None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--interval", type=int, default=20)
    parser.add_argument("--target", type=float, default=10.0)
    args = parser.parse_args()
    rows = [json.loads(line) for path in args.files for line in path.read_text().splitlines()]
    print(json.dumps(summarize(rows, args.interval, args.target)))


if __name__ == "__main__":
    main()
