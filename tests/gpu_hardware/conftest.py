"""Run an external consumer through host PCC, the self backend and Metal."""

import os
import platform
import subprocess
import sys

import pytest

from pcc import inspect_artifact


_GC_REPORT = """
from pcc.extern import c_int64, extern
observed_gc_backend = extern("pcc_gc_backend", (), c_int64)
print("GC", observed_gc_backend())
"""


@pytest.fixture
def build_on_metal(tmp_path, package_site):
    if sys.platform != "darwin" or platform.machine() != "arm64":
        pytest.fail("Metal execution requires macOS on Apple silicon")

    def build(name, program, *, extra_sites=()):
        source = tmp_path / (name + ".py")
        source.write_text(program, encoding="utf-8")
        binary = tmp_path / name
        env = dict(
            os.environ,
            PCC_NO_AUTO_PCC1="1",
            PCC_GPU_HARDWARE_STRICT="1",
            PCC_RUNTIME_BUILD="owned",
            PCC_PACKAGE_SITE=os.pathsep.join([str(package_site), *map(str, extra_sites)]),
        )
        compiled = subprocess.run(
            [sys.executable, "-m", "pcc", "--backend=self", "--gpu-backend=metal",
             str(source), "-o", str(binary)],
            cwd=tmp_path, capture_output=True, text=True, timeout=600, env=env,
        )
        assert compiled.returncode == 0, compiled.stdout + compiled.stderr
        report = inspect_artifact(binary)
        assert report["kind"] == "executable" and report["architecture"] == "aarch64"
        libraries = [item["name"].lower() for item in report["declared_dependencies"]]
        assert libraries and not any("libpython" in lib or "llvm" in lib for lib in libraries)
        assert (tmp_path / (name + ".gpu") / "metal_device.o").is_file()
        return binary, env

    return build


@pytest.fixture
def run_on_metal(tmp_path, build_on_metal):
    def run(name, program, expected):
        binary, env = build_on_metal(name, program + _GC_REPORT)
        result = subprocess.run(
            [str(binary)], cwd=tmp_path, capture_output=True, text=True, timeout=30, env=env,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stderr == ""
        assert result.stdout == expected + "\nGC 0\n"

    return run
