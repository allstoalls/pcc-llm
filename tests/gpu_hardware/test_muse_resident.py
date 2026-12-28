"""One PCC self-backend process executing the entire synthetic text tower."""

import platform

import pytest
from pcc import inspect_artifact

from pcc_llm.muse import Muse
from pcc_llm.muse_metal import MetalMuse, build_muse_runner
from pcc_llm.packs import open_pack
from pcc_llm.quant import reference_matvec
from scripts.pack_fixture import muse_image


@pytest.mark.metal
def test_muse_resident(tmp_path):
    assert platform.system() == "Darwin" and platform.machine() == "arm64"
    runner = build_muse_runner(tmp_path)
    binary = inspect_artifact(runner)
    assert binary["kind"] == "executable" and binary["architecture"] == "aarch64"
    libraries = [item["name"] for item in binary["declared_dependencies"]]
    assert libraries and all("libSystem" in name for name in libraries)
    path = tmp_path / "tiny.gguf"
    path.write_bytes(muse_image(layers=3, head_size=128))
    errors = []
    with open_pack(path) as pack, MetalMuse(pack, runner, 8) as engine:
        reference = Muse(pack, reference_matvec, 8)
        prompt = [2, 7, 4, 8]
        for token in prompt:
            expected = reference.step(token)
            actual_token, actual = engine.step(token, logits=True)
            errors.append(max(abs(a - b) for a, b in zip(expected, actual, strict=True)))
            assert actual == pytest.approx(expected, rel=5e-5, abs=1e-5)
            assert actual_token == expected.index(max(expected))
        first = engine.launches
        assert first == 4 * engine.plan.op_count
        assert engine.generate(prompt, 1) == [actual_token]
        assert engine.launches == first and engine.reused == 4
        # Extending an identical prefix executes only new positions.
        prompt.append(actual_token)
        expected = reference.step(actual_token)
        assert engine.generate(prompt, 1) == [expected.index(max(expected))]
        assert engine.reused == 4 and engine.launches == first + engine.plan.op_count
        # Rewind past an evicted window. Recompute, skipping all intermediate logits.
        before = engine.launches
        assert engine.generate([2, 7, 4], 2) == reference.generate([2, 7, 4], 2)
        assert engine.reused == 0 and engine.launches - before == 4 * engine.plan.op_count - 6
        before = engine.launches
        with pytest.raises(ValueError, match="budget"):
            engine.generate([2] * 8, 1)
        with pytest.raises(InterruptedError):
            engine.generate([2], 1, cancel=lambda: True)
        assert engine.launches == before
        print("PCC Metal", libraries, engine.launches, "launches, max logit error", max(errors))
    with pytest.raises(ValueError, match="closed"):
        engine.step(2)
