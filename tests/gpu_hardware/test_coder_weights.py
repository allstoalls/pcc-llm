"""The untied BF16 classifier on a mapped synthetic DeepSeek-Coder checkpoint."""

import struct

import pytest

from pcc_llm import llama2c_oracle
from tests.coder_fixture import tiny_checkpoint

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
