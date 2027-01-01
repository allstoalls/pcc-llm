"""Compare launch shapes for the actual edit on the current Metal device."""

import time

from pcc import gpu
from pcc_llm.latent import Region, patch_bytes, patch_tensor


def _median(values: list[int]) -> int:
    return sorted(values)[len(values) // 2]


def select_launch(samples: list):
    """Keep the baseline on ties, large control noise or inconsistent wins.

    Each row holds base, repeated base, and the three alternatives, in ns.
    The caller must check all outputs before submitting a row.
    """
    if len(samples) < 5 or len(samples) % 2 == 0:
        raise ValueError("expected at least five complete pairs and an odd count")
    for sample in samples:
        if len(sample) != 5:
            raise ValueError("incomplete shape comparison")
        for value in sample:
            if type(value) is not int or value <= 0:
                raise ValueError("invalid sample")
    base = _median([row[0] for row in samples])
    noise = 0.0
    for row in samples:
        noise = max(noise, abs(row[1] / row[0] - 1.0))
    best = base
    chosen = 0
    for index in range(2, 5):
        candidate = _median([row[index] for row in samples])
        wins = 0
        for row in samples:
            if row[index] < row[0]:
                wins += 1
        if candidate < best and wins * 5 >= len(samples) * 4:
            if 1.0 - candidate / base > noise:
                chosen = index
                best = candidate
    return chosen


def launch_shape(index: int):
    return [(32, 1), (32, 1), (64, 1), (128, 2), (256, 4)][index]


def tune_patch(data: bytes, patch: bytes, region: Region, repeats: int = 8):
    """Measure synchronous resident launches, excluding setup and readback."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("expected a positive launch count")
    expected = patch_bytes(data, patch, region)
    if expected == data:
        raise ValueError("a no-op cannot verify the launch")
    samples = []
    src = gpu.tensor(gpu.f32, patch)
    try:
        for pair in range(6):
            row = [0, 0, 0, 0, 0]
            for slot in range(5):
                index = (pair + slot) % 5
                group, items = launch_shape(index)
                dst = gpu.tensor(gpu.f32, data)
                try:
                    start = time.perf_counter_ns()
                    for _ in range(repeats):
                        patch_tensor(dst, src, region, group, items)
                    row[index] = time.perf_counter_ns() - start
                    if dst.read() != expected:
                        raise ValueError("Metal patch differs from CPU reference")
                finally:
                    dst.release()
            if pair > 0:
                samples.append(row)
        if src.read() != patch:
            raise ValueError("Metal launch modified the patch")
    finally:
        src.release()
    return launch_shape(select_launch(samples)), samples
