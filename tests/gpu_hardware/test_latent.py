"""Exercise each launch shape on a resident image and a nonaligned video patch."""
import struct

import pytest

from pcc_llm.latent import Region, patch_bytes

pytestmark = [pytest.mark.metal, pytest.mark.xdist_group(name="metal")]


def test_patch_on_metal(run_on_metal):
    program = """
from pcc import gpu
from pcc_llm.latent import Region, patch_tensor
from pcc_llm.latent_tune import launch_shape

def apply(data, patch, region):
    src = gpu.tensor(gpu.f32, patch)
    for index in range(5):
        dst = gpu.tensor(gpu.f32, data)
        group, items = launch_shape(index)
        patch_tensor(dst, src, region, group, items)
        print(dst.read().hex())
        dst.release()
    print(src.read().hex())
    src.release()
"""
    expected = []
    for shape, origin, extent in (
        ((1, 3, 5, 3), (0, 1, 2), (1, 2, 3)),
        ((4, 9, 13, 3), (1, 1, 1), (2, 7, 11)),
    ):
        region = Region(shape, origin, extent)
        data = struct.pack(f"<{region.total}f", *range(region.total))
        patch = struct.pack(f"<{region.count}f", *range(-region.count, 0))
        program += f"apply({data!r}, {patch!r}, Region({shape}, {origin}, {extent}))\n"
        expected.extend([patch_bytes(data, patch, region).hex()] * 5)
        expected.append(patch.hex())
    run_on_metal("latent", program, "\n".join(expected))
