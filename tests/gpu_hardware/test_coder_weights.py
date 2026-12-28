"""The untied BF16 classifier on a mapped synthetic DeepSeek-Coder checkpoint."""

import struct

import pytest

from pcc_llm import llama2c_oracle
from scripts.coder_fixture import tiny_checkpoint

PROGRAM = """\
from pcc import gpu
from pcc_llm.coder_weights import CoderWeights


def main() -> None:
    weights = CoderWeights({config!r}, {path!r}, 4)
    x = gpu.tensor(gpu.f32, {inputs!r})
    logits = gpu.zeros(gpu.f32, 17)
    try:
        weights.classify(x, logits)
        with open({output!r}, "wb") as stream:
            stream.write(logits.read())
        print("classified", weights.config.geometry.vocab_size)
    finally:
        logits.release()
        x.release()
        weights.close()


main()
"""


@pytest.mark.metal
@pytest.mark.bf16
@pytest.mark.xdist_group(name="metal")
def test_mapped_classifier_matches_lanes(tmp_path, run_on_metal):
    config, path, weights = tiny_checkpoint(tmp_path)
    vector = struct.pack("<8f", *(1 / i for i in range(1, 9)))
    output = tmp_path / "logits.bin"
    program = PROGRAM.format(config=config, path=path, inputs=vector, output=str(output))
    expected = llama2c_oracle.matmul(struct.unpack("<8f", vector), weights["lm_head"],
                                     0, 8, 17, llama2c_oracle.LANES)
    run_on_metal("coder_classifier", program, "classified 17")
    assert output.read_bytes() == struct.pack("<17f", *expected)


FORWARD = """\
from pcc_llm import engine
from pcc_llm.coder_engine import CoderEngine


def check(record: bool) -> None:
    session = CoderEngine({config!r}, {path!r}, 16, record_logits=record)
    try:
        for prompt in [[15, 3, 16, 6], [15, 3, 2]]:
            result = engine.engine_run(session, prompt, 3)
            counters = engine.engine_counters(session)
            print("tokens", " ".join([str(t) for t in result.tokens]))
            print("counts", counters.reused_tokens, counters.positions, counters.logit_rows)
            if record:
                with open({output!r}, "ab") as stream:
                    for row in session.rows:
                        stream.write(row)
    finally:
        engine.engine_close(session)


check(True)
check(False)
"""


@pytest.mark.metal
@pytest.mark.bf16
@pytest.mark.xdist_group(name="metal")
def test_native_coder_prefill_decode_and_branch(tmp_path, run_on_metal):
    from pcc_llm.coder_oracle import open_oracle

    config, path, _ = tiny_checkpoint(tmp_path)
    output = tmp_path / "coder_rows.bin"
    expected_rows = bytearray()
    answers = []
    for prompt, reused in [([15, 3, 16, 6], 0), ([15, 3, 2], 2)]:
        with open_oracle(config, path, 16) as oracle:
            tokens, rows = oracle.generate(prompt, len(prompt) + 2)
            if tokens and tokens[-1] == oracle.stop_token:
                tokens.pop()
        answers.append((tokens, len(rows) - reused, len(prompt) - reused))
        for row in rows[reused:]:
            expected_rows.extend(struct.pack("<17f", *row))
    expected = []
    for record in (True, False):
        positions = heads = 0
        for reused, (tokens, ran, prefill) in zip((0, 2), answers, strict=True):
            positions += ran
            heads += ran if record else ran - prefill + 1
            expected.append("tokens " + " ".join(map(str, tokens)))
            expected.append(f"counts {reused} {positions} {heads}")
    source = FORWARD.format(config=config, path=path, output=str(output))
    run_on_metal("coder_engine_gate", source, "\n".join(expected))
    assert output.read_bytes() == expected_rows
