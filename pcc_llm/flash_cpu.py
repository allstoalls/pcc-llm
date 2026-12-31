"""Build the optional arm64 projection in the private Flash runner directory."""

import subprocess
from pathlib import Path

from .trellis import TQ25


def build_neon(directory):
    # Use exactly the same decimal float constants as flash_kernels.source.
    grid = ",".join(f"{x}f" for x in TQ25)
    source = Path(__file__).with_name("flash_neon.c")
    output = Path(directory) / "flash-neon.dylib"
    subprocess.run(
        ["/usr/bin/clang", "-arch", "arm64", "-dynamiclib", "-O3", "-ffp-contract=off",
         "-fno-fast-math", "-DTQ25_GRID="+grid, str(source), "-o", str(output)],
        check=True, timeout=60,
    )
    return output
