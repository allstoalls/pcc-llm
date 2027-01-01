"""Compare every executed Metal row against the independent CPU calculation."""
import struct

import pytest

from pcc_llm import llama2c, llama2c_oracle as oracle
from pcc_llm.attention_bias import AttentionBias


pytestmark = [pytest.mark.metal, pytest.mark.xdist_group(name="metal")]


def test_attention_bias_on_device(tmp_path, run_on_metal):
    config = llama2c.synthetic_config()
    raw = llama2c.synthetic_checkpoint(config, llama2c.SYNTHETIC_SEED)
    model = tmp_path / "bias.bin"
    model.write_bytes(raw)
    reference = oracle.Oracle.from_bytes(raw, oracle.LANES, bias=AttentionBias(0, 0, 1, 2, 5.0))
    prompt = [1, 17, 42, 5]
    rows = [struct.pack(f"<{config.vocab_size}f", *reference.forward(token, pos)).hex()
            for pos, token in enumerate(prompt)]
    program = f"""
from pcc_llm import engine, trace
from pcc_llm.attention_bias import AttentionBias

bias = AttentionBias(0, 0, 1, 2, 5.0)
e = engine.engine_open({str(model)!r}, record_logits=True, bias=bias)
bias.value = -4.0
record = engine.engine_run(e, {prompt}, 1)
for row in e.rows:
    print(row.hex())
replayed = engine.engine_replay(e, record)
print(trace.trace_text(record) == trace.trace_text(replayed))
print(engine.engine_counters(e).reused_tokens)
engine.engine_close(e)
plain = engine.engine_open({str(model)!r})
try:
    engine.engine_replay(plain, record)
except trace.IdentityMismatch:
    print("different", engine.engine_counters(plain).positions)
engine.engine_close(plain)
"""
    run_on_metal("bias", program, "\n".join(rows + ["True", "3", "different 0"]))
    assert model.read_bytes() == raw
