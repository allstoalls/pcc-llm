"""Cover still images, temporal patches and the device dispatch boundary."""
from pathlib import Path
import struct

import pytest

from pcc.kernel_ir.entry import prepare_gpu_kernels_for_source
from pcc_llm.latent import Region, patch_bytes, patch_tensor, upload
from pcc_llm.latent_tune import launch_shape, select_launch, tune_patch


@pytest.mark.parametrize("frames", [1, 4])
def test_only_the_named_cells_change(frames):
    depth = 1 if frames == 1 else 2
    start = 0 if frames == 1 else 1
    region = Region((frames, 4, 6, 3), (start, 2, 1), (depth, 2, 3))
    data = struct.pack(f"<{region.total}f", *range(region.total))
    patch = struct.pack(f"<{region.count}f", *range(-region.count, 0))
    output = patch_bytes(data, patch, region)
    selected = []
    for t in range(frames):
        for y in range(4):
            for x in range(6):
                i = ((t * 4 + y) * 6 + x) * 12
                if start <= t < start + depth and y >= 2 and 1 <= x < 4:
                    selected.append(output[i:i+12])
                else:
                    assert output[i:i+12] == data[i:i+12]
    assert b"".join(selected) == patch


@pytest.mark.parametrize("origin,extent", [
    ((0, -1, 0), (1, 1, 1)), ((0, 0, 0), (1, 0, 1)), ((0, 0, 0), (2, 1, 1)),
    ((0, 0, 1), (1, 1, 2)), ((False, 0, 0), (1, 1, 1)),
])
def test_bad_region(origin, extent):
    with pytest.raises(ValueError):
        Region((1, 2, 2, 4), origin, extent)


def test_invalid_inputs_never_launch():
    with pytest.raises(ValueError, match="binary32"):
        upload(b"bad")
    r = Region((1, 2, 2, 1), (0, 0, 0), (1, 1, 1))
    data = bytearray(4)
    with pytest.raises(ValueError, match="separate"):
        patch_tensor(data, data, r)
    with pytest.raises(ValueError, match="length"):
        patch_bytes(bytes(16), bytes(3), r)
    with pytest.raises(ValueError, match="group"):
        patch_tensor(data, [1], r, 100)
    with pytest.raises(ValueError, match="no-op"):
        tune_patch(bytes(16), bytes(4), r)


def test_launch_choice_requires_more_than_noise():
    rows = [[100, 101, 98, 80, 90] for _ in range(5)]
    assert launch_shape(select_launch(rows)) == (128, 2)
    rows[0][3] = rows[1][3] = 110
    assert launch_shape(select_launch(rows)) == (256, 4)
    rows[0][1] = 120
    assert launch_shape(select_launch(rows)) == (32, 1)
    with pytest.raises(ValueError):
        select_launch(rows[:-1])
    with pytest.raises(ValueError):
        select_launch([[100] * 4] * 5)


def test_lower_to_metal(tmp_path):
    file = Path(__file__).resolve().parents[2] / "pcc_llm" / "latent.py"
    _, artifacts = prepare_gpu_kernels_for_source(
        file.read_text(), str(file), backend="metal", artifact_dir=tmp_path)
    assert [item.name for item in artifacts] == ["_patch_cells"]
    assert "threadgroup" in artifacts[0].metal_path.read_text()
