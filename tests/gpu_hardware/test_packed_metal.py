"""One standalone native Metal launcher, no runtime archive or model download."""

import platform

import pytest
from pcc.gpu_runtime.metal_host import build_packet_runner

from pcc_llm.muse import Muse
from pcc_llm.packed_metal import MetalMatvec
from pcc_llm.packs import open_pack
from pcc_llm.quant import reference_matvec
from scripts.pack_fixture import muse_image


@pytest.mark.metal
def test_muse_incremental_metal(tmp_path):
    assert platform.system() == "Darwin" and platform.machine() == "arm64"
    path = tmp_path / "tiny.gguf"
    path.write_bytes(muse_image(layers=3))
    runner = build_packet_runner(tmp_path)
    device = MetalMatvec(runner)
    errors = []
    with open_pack(path) as pack:
        reference = Muse(pack, reference_matvec, 4)
        engine = Muse(pack, device, 4)
        token = 2
        for _ in range(2):
            expected = reference.step(token)
            actual = engine.step(token)
            errors.append(max(abs(x - y) for x, y in zip(expected, actual, strict=True)))
            assert actual == pytest.approx(expected, rel=5e-5, abs=5e-6)
            token = max(range(len(actual)), key=actual.__getitem__)
            assert token == max(range(len(expected)), key=expected.__getitem__)
    assert device.launches == 50
    print(runner.image_sha256, device.launches, "Metal launches, max logit error", max(errors))
