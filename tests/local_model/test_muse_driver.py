"""Cache only the installed compiler's native driver. No model or GPU needed."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from pcc_llm import muse_driver as driver


@pytest.fixture
def installed(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    for variable in ("PCC_SOURCE_ROOT", "PCC_REPO_ROOT", "PCC_RUNTIME_ARCHIVE", "PCC_PACKAGE_SITE"):
        monkeypatch.delenv(variable, raising=False)
    module = tmp_path / "site" / "pcc" / "__init__.py"
    compiler = tmp_path / "bin" / "pcc1"
    for p in (module, compiler):
        p.parent.mkdir(parents=True)
        p.write_bytes(b"v1")
    compiler.chmod(0o700)
    monkeypatch.setenv("PATH", str(compiler.parent))
    dist = SimpleNamespace(locate_file=lambda name: tmp_path / "site" / name, read_text=lambda _: "record")
    entries = [driver.metadata.PackagePath(s) for s in ("pcc/__init__.py", "../bin/pcc1")]
    for item in entries:
        item.dist = dist
    dist.files = entries
    monkeypatch.setattr(driver.metadata, "distribution", lambda _: dist)
    monkeypatch.setattr(driver.util, "find_spec", lambda name: SimpleNamespace(origin=str(module)))
    calls = []

    def build(directory, *, compiler):
        calls.append(compiler)
        exe = Path(directory) / "muse-runner"
        exe.write_bytes(b"driver")
        exe.chmod(0o755)
        return exe

    monkeypatch.setattr(driver.muse_metal, "build_muse_runner", build)
    return calls, module, compiler


pytestmark = pytest.mark.skipif(os.name != "posix", reason="macOS executable file permissions")


def invoke(expected, **args):
    with driver.muse_runner(**args) as (path, stats):
        assert stats["cache"] == expected
        assert stats["prepare_ms"] >= 0
        assert path.read_bytes() == b"driver"
        assert os.access(path, os.X_OK)
    assert not path.exists()


def test_reuse_and_invalidation(installed):
    calls, module, native = installed
    invoke("miss")
    invoke("hit")
    invoke("miss", compiler="pcc0")
    invoke("hit", compiler="pcc0")
    assert calls == [["pcc1"], [sys.executable, "-m", "pcc"]]
    native.write_bytes(b"new native compiler")
    invoke("miss")
    module.write_bytes(b"new package")
    invoke("miss")
    invoke("bypass", cache=False)
    invoke("hit")
    assert len(calls) == 5


def test_reject_bad_images_and_unrelated_compilers(installed, monkeypatch, tmp_path):
    calls, _, _ = installed
    invoke("miss")
    image = driver._cache_file("pcc1")
    image.write_bytes(image.read_bytes()[:-1] + b"x")
    invoke("miss")
    image.chmod(0o644)
    invoke("miss")
    unrelated = tmp_path / "alt"
    unrelated.write_bytes(b"other compiler")
    unrelated.chmod(0o700)
    invoke("bypass", compiler=str(unrelated))
    monkeypatch.setenv("PCC_SOURCE_ROOT", str(tmp_path))
    invoke("bypass")
    assert len(calls) == 5


def test_failed_build_never_publishes(installed, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("compiler failed")

    monkeypatch.setattr(driver.muse_metal, "build_muse_runner", fail)
    with pytest.raises(RuntimeError, match="compiler failed"), driver.muse_runner():
        pytest.fail("unexpected driver")
    assert not driver._cache_file("pcc1").exists()


def test_flash_cache_is_separate(installed, monkeypatch):
    builds = []

    def build(directory, model, command):
        builds.append((model, command))
        output = Path(directory) / (model+"-runner")
        output.write_bytes(b"flash")
        return output

    monkeypatch.setattr(driver.metal_driver, "build_driver", build)
    invoke("miss")
    for expected in ("miss", "hit"):
        with driver.flash_runner() as (path, stats):
            assert stats["cache"] == expected
            assert path.read_bytes() == b"flash"
    assert builds == [("flash", ["pcc1"])]
    invoke("hit")


def test_unactivated_checkout_delegates_only_build(tmp_path, monkeypatch):
    checkout = tmp_path / "project"
    bindir = checkout / ".venv" / "bin"
    bindir.mkdir(parents=True)
    (checkout / "pyproject.toml").touch()
    for name in ("python", "pcc1"):
        (bindir / name).touch(mode=0o755)
    monkeypatch.setattr(driver, "__file__", str(checkout / "pcc_llm" / "muse_driver.py"))
    monkeypatch.setattr(driver.util, "find_spec", lambda name: None)
    monkeypatch.chdir(tmp_path)
    for key in driver._OVERRIDES:
        monkeypatch.delenv(key, raising=False)
    old = dict(os.environ)

    def build(command, *, cwd, env, check, timeout):
        assert command[:6] == [str(bindir / "python"), "-Es", "-m", "pcc_llm.muse_driver", "flash", "0"]
        assert cwd == checkout and check and timeout > 0
        assert env["PATH"].split(os.pathsep)[0] == str(bindir)
        assert env["VIRTUAL_ENV"] == str(bindir.parent)
        out = Path(command[-1])
        (out / "flash-runner").write_bytes(b"flash")
        (out / "cache-status").write_text("bypass")

    monkeypatch.setattr(driver.subprocess, "run", build)
    with driver.flash_runner(cache=False) as (runner, stats):
        assert runner.read_bytes() == b"flash"
        assert stats["compiler_env"] == ".venv" and stats["cache"] == "bypass"
    assert not runner.exists() and dict(os.environ) == old
    with pytest.raises(RuntimeError, match="python-cc"), driver.muse_runner("pcc0"):
        pytest.fail("unexpected compiler substitution")
    monkeypatch.setenv("PCC_SOURCE_ROOT", str(tmp_path))
    with pytest.raises(RuntimeError, match="python-cc"), driver.flash_runner():
        pytest.fail("ignored an explicit toolchain")


def test_missing_python_cc_has_actionable_error(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "__file__", str(tmp_path / "pcc_llm" / "muse_driver.py"))
    monkeypatch.setattr(driver.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match=r"python-cc.*pip install"), driver.flash_runner():
        pytest.fail("unexpected driver")


def test_direct_venv_python_prefers_its_installed_pcc1(installed, tmp_path, monkeypatch):
    _, _, native = installed
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "elsewhere"))
    assert driver._native_name("pcc1") == str(native)
    assert driver._native_name("pcc0") == "pcc0"
    assert driver._native_name("/custom/pcc1") == "/custom/pcc1"
    monkeypatch.setenv("PCC_SOURCE_ROOT", "explicit")
    assert driver._native_name("pcc1") == "pcc1"
