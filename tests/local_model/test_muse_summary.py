"""Repeated single-engine measurements with complete decode intervals."""

import pytest

from scripts.measure_muse_chat import gpu_sample
from scripts.summarize_muse_chat import phase_counters, summarize


def trial(ms):
    return {"message": {"content": "answer"}, "trajectory_sha256": "same",
            "timing": {"prefill_positions": 10, "decode_positions": 3,
                       "prefill_ms": ms, "decode_ms": 3*ms},
            "step_ns": [ms*1_000_000]*3, "memory": {"engine_peak_footprint_bytes": ms}}


def test_weighted_rates_do_not_join_tails():
    summary = summarize([trial(100), trial(50)], width=2)
    assert summary["prefill_tokens_per_second"] == pytest.approx(20000/150)
    assert summary["decode_tokens_per_second"] == pytest.approx(6000/450)
    assert summary["engine_peak_footprint_bytes"] == 100
    assert summary["complete_intervals"] == 2
    assert summary["above_target"] == 1
    assert summary["slowest_interval_tokens_per_second"] == 10


def test_external_totals_without_step_samples():
    row = trial(10)
    row["engine"] = "strata-glimmer"
    del row["step_ns"], row["memory"]
    summary = summarize([row])
    assert summary["complete_intervals"] == 0
    assert summary["slowest_interval_tokens_per_second"] is None
    assert summary["engine_peak_footprint_bytes"] is None
    assert summary["metal_peak_observed_bytes"] is None


@pytest.mark.parametrize("change", [{"trajectory_sha256": "different"}, {"step_ns": [1]},
                                     {"plan": {"kv_dtype": "f32"}}, {"build": {"sha256": {"driver": "a"}}}])
def test_refuse_unmatched_trials(change):
    with pytest.raises(ValueError):
        summarize([trial(50), {**trial(50), **change}])


def test_profile_groups_by_position_and_keeps_clock_epochs_separate():
    row = trial(50)
    row["metal_samples"] = [
        gpu_sample([(1, 1.25), (1.5, 1.75)], 0, 9, 10**18, 10**9),
        gpu_sample([(2, 2.5)], 9, 1, 10**18, 10**9),
        *(gpu_sample([(3, 3.75)], p, 1, 10**18, 10**9) for p in (10, 11, 12)),
    ]
    summary = summarize([row, row])
    assert summary["prefill_gpu_fraction"] == 0.5
    assert summary["prefill_between_buffers_fraction"] == 0.125
    assert summary["decode_gpu_fraction"] == 0.75
    assert summary["decode_between_buffers_fraction"] == 0
    with pytest.raises(ValueError, match="inconsistent"):
        summarize([row, trial(50)])
    row["metal_samples"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        summarize([row])
    row["metal_samples"][0]["count"] = 11
    with pytest.raises(ValueError, match="positions"):
        summarize([row])


@pytest.mark.parametrize("times", [[], [(0, 1)], [(1.1, 1)], [(1, float("nan"))]])
def test_invalid_gpu_timestamps(times):
    with pytest.raises(RuntimeError, match="timestamps"):
        gpu_sample(times, 0, 1, 0, 1)


def test_phase_counters_weight_overlap_and_residency():
    row = trial(100)
    row["metal_samples"] = [
        gpu_sample([(1, 1.5)], 0, 10, 1_000_000_000, 1_000_000_000),
        *(gpu_sample([(2, 2.5)], i + 10, 1, (i + 2)*10**9, 10**9) for i in range(3)),
    ]
    first = {"from_ns": 0, "to_ns": 3*10**9, "GPU Energy": 6*10**9,
             "RD": 90, "WR": 180, "PZRSDNCY": {"NO_ZONE": 30}}
    second = {"from_ns": 3*10**9, "to_ns": 5*10**9, "GPU Energy": 10**9,
              "RD": 42, "WR": 18, "PZRSDNCY": {"SLOWCLTM": 20}}
    report, = phase_counters([row], [first, second])
    assert report["prefill"]["gpu_joules_per_position"] == pytest.approx(0.2)
    assert report["prefill"]["gpu_watts"] == 2
    assert report["decode"]["gpu_joules_per_position"] == 1
    assert report["decode"]["system_read_bytes_per_position"] == 24
    assert report["decode"]["system_write_bytes_per_position"] == 26
    assert report["decode"]["PZRSDNCY"]["SLOWCLTM"] == pytest.approx(2/3)
    assert "PWRCTRL" not in report["decode"]
    with pytest.raises(ValueError, match="profile-metal"):
        phase_counters([trial(100)], [first, second])
    with pytest.raises(ValueError, match="cover"):
        phase_counters([row], [first])
    with pytest.raises(ValueError, match="contiguous"):
        phase_counters([row], [first, first])
    with pytest.raises(ValueError, match="delta"):
        phase_counters([row], [first, dict(second, RD=-1)])
