"""Repeated single-engine measurements with complete decode intervals."""

import pytest

from scripts.summarize_muse_chat import summarize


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
