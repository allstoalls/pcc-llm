"""Exercise each launch shape on a resident image and a nonaligned video patch."""
import ast
import struct
import subprocess

import pytest

from pcc_llm.latent import Region, patch_bytes
from pcc_llm.latent_tune import launch_shape, select_launch

pytestmark = [pytest.mark.metal, pytest.mark.xdist_group(name="metal")]


def test_patch_on_metal(run_on_metal):
    program = """
from pcc_llm.latent import Region, patch_tensor, upload
from pcc_llm.latent_tune import launch_shape

def apply(data, patch, region):
    src = upload(patch)
    for index in range(5):
        dst = upload(data)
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


def test_launch_selection_replays_on_host(build_on_metal, tmp_path):
    # Run the public tuner and independently replay its decision. The winning
    # configuration is device dependent. This does not qualify a speedup.
    region = Region((3, 16, 16, 4), (1, 2, 1), (2, 13, 11))
    data = struct.pack(f"<{region.total}f", *range(region.total))
    patch = struct.pack(f"<{region.count}f", *range(-region.count, 0))
    (tmp_path / "input.bin").write_bytes(data)
    (tmp_path / "patch.bin").write_bytes(patch)
    program = """
from pcc_llm.latent import Region, patch_tensor, upload
from pcc_llm.latent_tune import tune_patch

with open("input.bin", "rb") as source:
    data = source.read()
with open("patch.bin", "rb") as source:
    patch = source.read()
region = Region((3, 16, 16, 4), (1, 2, 1), (2, 13, 11))
choice, samples = tune_patch(data, patch, region, repeats=2)
print(choice)
print(samples)
dst = upload(data)
src = upload(patch)
patch_tensor(dst, src, region, choice[0], choice[1])
print(dst.read().hex())
src.release()
dst.release()
"""
    binary, env = build_on_metal("select_patch", program)
    run = subprocess.run([str(binary)], cwd=tmp_path, capture_output=True, text=True,
                         timeout=30, env=env)
    assert run.returncode == 0 and run.stderr == "", run.stderr
    choice, samples, output = run.stdout.splitlines()
    assert ast.literal_eval(choice) == launch_shape(select_launch(ast.literal_eval(samples)))
    assert bytes.fromhex(output) == patch_bytes(data, patch, region)
