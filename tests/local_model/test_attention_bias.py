"""An intervention is local to its layer, causal window and engine identity."""
from pathlib import Path

import pytest

from pcc.kernel_ir.entry import prepare_gpu_kernels_for_source
from pcc_llm import llama2c, llama2c_oracle as oracle, trace
from pcc_llm.attention_bias import AttentionBias, bias_revision, bind_bias


@pytest.fixture
def config():
    return llama2c.synthetic_config()


def test_unchanged_prefix_then_changed_rows_and_reproducible_cache(config):
    raw = llama2c.synthetic_checkpoint(config, llama2c.SYNTHETIC_SEED)
    bias = AttentionBias(0, 0, 1, 2, 5.0)
    plain = oracle.Oracle.from_bytes(raw, oracle.LANES)
    edited = oracle.Oracle.from_bytes(raw, oracle.LANES, bias=bias)
    bias.value = -9.0
    repeated = oracle.Oracle.from_bytes(raw, oracle.LANES, bias=AttentionBias(0, 0, 1, 2, 5.0))
    for pos, token in enumerate([1, 17, 42, 5]):
        before = plain.forward(token, pos)
        after = edited.forward(token, pos)
        assert after == repeated.forward(token, pos)
        assert (before == after) is (pos < 2)
    assert plain.w == edited.w
    assert plain.key_cache[0] == edited.key_cache[0]
    assert plain.key_cache[1] != edited.key_cache[1]


def test_known_softmax_and_future_keys_stay_invisible(config):
    q = [0.0] * config.dim
    keys = [0.0] * (config.seq_len * config.kv_dim)
    values = [1.0] * config.kv_dim + [0.0] * config.kv_dim
    assert oracle.attention(q, keys, values, 1, config) == [0.5] * config.dim
    assert oracle.attention(q, keys, values, 1, config, bias=(2, 3, 10.0)) == [0.5] * config.dim
    assert min(oracle.attention(q, keys, values, 1, config, bias=(0, 1, 3.0))) > 0.95


def test_identity_binds_binary32_and_cannot_replay_other_settings(config):
    def revision(value):
        return bias_revision("test", bind_bias(config, AttentionBias(1, 1, 2, 3, value)))
    assert revision(-0.0) == bias_revision("test", bind_bias(config, None)) == "test"
    assert revision(1.0) == revision(1.0 + 1e-10)
    a = trace.Identity("0" * 64, None, revision(1.0))
    b = trace.Identity("0" * 64, None, revision(2.0))
    with pytest.raises(trace.IdentityMismatch):
        trace.identity_check(a, b)


@pytest.mark.parametrize("args", [
    (True, 0, 1, 1, 1.0), (-1, 0, 1, 1, 1.0), (0, 0, 0, 1, 1.0),
    (0, 0, 10000, 1, 1.0), (0, 0, 1, -1, 1.0), (0, 0, 1, 1, float("inf")),
    (0, 0, 1, 1, float("nan")), (0, 0, 1, 1, 1e90),
])
def test_invalid_control(config, args):
    with pytest.raises(ValueError):
        bind_bias(config, AttentionBias(*args))


def test_control_reaches_metal_source(tmp_path):
    file = Path(__file__).resolve().parents[2] / "pcc_llm" / "engine.py"
    _, artifacts = prepare_gpu_kernels_for_source(
        file.read_text(), str(file), backend="metal", artifact_dir=tmp_path)
    assert "_attention" in [a.name for a in artifacts]
    assert "bias_value" in (tmp_path / "_attention.metal").read_text()
