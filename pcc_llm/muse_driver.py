"""Reuse freestanding Metal drivers for an unchanged installed PCC wheel."""

import hashlib
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from importlib import metadata, util
from pathlib import Path

from . import metal_driver, muse_metal
from .muse_options import DEFAULT_COMPILER, compiler_command


_OVERRIDES = ("PCC_SOURCE_ROOT", "PCC_REPO_ROOT", "PCC_RUNTIME_ARCHIVE", "PCC_PACKAGE_SITE")


def _native_name(compiler):
    # Calling .venv/bin/python directly does not put its bin on PATH.
    # Never pair an active wheel with a different shell's default pcc1.
    if compiler == "pcc1" and sys.prefix != sys.base_prefix and not any(os.getenv(k) for k in _OVERRIDES):
        local = Path(sys.prefix) / "bin" / "pcc1"
        module = util.find_spec("pcc")
        if (module and module.origin and Path(module.origin).is_relative_to(sys.prefix)
                and os.access(local, os.X_OK) and shutil.which("pcc1") != str(local)):
            return str(local)
    return compiler


def _wheel_key(compiler, model="muse"):
    # A checkout, editable install or external compiler may have additional
    # untracked inputs. In that case keep the original, uncached build path.
    if os.name != "posix":
        return None
    if any(os.getenv(k) for k in _OVERRIDES):
        return None
    try:
        dist = metadata.distribution("python-cc")
        spec = util.find_spec("pcc")
        if not spec or not spec.origin or not dist.locate_file("pcc/__init__.py").samefile(spec.origin):
            return None
        record = dist.read_text("RECORD")
        if not record:
            return None
        key = hashlib.sha256(record.encode())
        key.update(repr((compiler, sys.executable, sys.version, sys.platform, os.uname().machine)).encode())
        key.update(repr(sorted((k, v) for k, v in os.environ.items() if k.startswith("PCC_"))).encode())
        if model == "muse":
            key.update(Path(muse_metal.__file__).read_bytes())
        for path in (Path(__file__).with_name(f"{model}_device.py"), Path(metal_driver.__file__)):
            key.update(path.read_bytes())
        native = compiler != "pcc0"
        command = shutil.which(compiler) if native else None
        if native and not command:
            return None
        found = False
        for entry in dist.files or ():
            if native and entry.name == "pcc1" and entry.parent.name == "bin":
                if not entry.locate().samefile(command):
                    return None
                found = True
            elif entry.parts[0] != "pcc" or entry.suffix == ".pyc":
                continue
            info = entry.locate().stat()
            key.update(repr((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)).encode())
        if native and not found:
            return None
        return key.hexdigest()
    except (metadata.PackageNotFoundError, OSError):
        return None


def _cache_file(compiler, model="muse"):
    key = _wheel_key(compiler, model)
    if not key:
        return None
    folder = Path.home() / "Library" / "Caches" / "pcc-llm"
    try:
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        info = folder.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            return None
    except OSError:
        return None
    return folder / f"{model}-{key}.image"


def _restore(path, runner):
    # Cache data only. Execute a private copy after validating the complete
    # image. A concurrent publisher can only replace the entire file.
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            return False
        if not 32 < info.st_size <= 16 << 20:
            return False
        data = path.read_bytes()
    except OSError:
        return False
    code = data[32:]
    if hashlib.sha256(path.name.encode() + code).digest() != data[:32]:
        return False
    runner.write_bytes(code)
    runner.chmod(0o700)
    return True


def _publish(path, runner):
    try:
        code = runner.read_bytes()
        with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
            tmp = Path(scratch) / "image"
            tmp.write_bytes(hashlib.sha256(path.name.encode() + code).digest() + code)
            tmp.chmod(0o600)
            tmp.replace(path)
    except OSError:
        return False
    return True


_INSTALL = (
    "The Metal driver needs the python-cc package and its pcc1 compiler. "
    "From the pcc-llm checkout run python -m venv .venv and "
    ".venv/bin/python -m pip install '.[compiler]'."
)


def _prepare(directory, model, compiler, cache):
    runner = Path(directory) / f"{model}-runner"
    path = _cache_file(compiler, model) if cache else None
    if path and _restore(path, runner):
        return "hit"
    command = compiler_command(compiler)
    if model == "muse":
        runner = muse_metal.build_muse_runner(directory, compiler=command)
    else:
        runner = metal_driver.build_driver(directory, model, command)
    if path and _wheel_key(compiler, model) == path.stem.removeprefix(f"{model}-") and _publish(path, runner):
        return "miss"
    return "bypass"


def _project_build(directory, model, cache):
    # Only the checkout owning this module may provide the compiler.
    # Keep its Python dependencies out of the model host and never search
    # an arbitrary working directory or install anything at run time.
    root = Path(__file__).resolve().parent.parent
    bin_dir = root / ".venv" / "bin"
    python = bin_dir / "python"
    if (not (root / "pyproject.toml").is_file() or not os.access(python, os.X_OK)
            or not os.access(bin_dir / "pcc1", os.X_OK)):
        raise RuntimeError(_INSTALL)
    env = dict(os.environ, VIRTUAL_ENV=str(bin_dir.parent),
               PATH=str(bin_dir)+os.pathsep+os.environ.get("PATH", ""))
    subprocess.run([str(python), "-Es", "-m", "pcc_llm.muse_driver", model,
                    str(int(cache)), str(directory)], cwd=root, env=env, check=True, timeout=180)
    return (Path(directory) / "cache-status").read_text()


@contextmanager
def _runner(model, compiler, cache):
    """Yield a temporary executable and preparation stats for one session."""
    start = time.perf_counter_ns()
    with tempfile.TemporaryDirectory() as directory:
        stats = {"compiler": compiler}
        if util.find_spec("pcc") is not None:
            status = _prepare(directory, model, _native_name(compiler), cache)
        elif compiler == "pcc1" and not any(os.getenv(k) for k in _OVERRIDES):
            status = _project_build(directory, model, cache)
            stats["compiler_env"] = ".venv"
        else:
            raise RuntimeError(_INSTALL)
        stats.update(cache=status, prepare_ms=(time.perf_counter_ns()-start)/1e6)
        yield Path(directory) / f"{model}-runner", stats


def muse_runner(compiler=DEFAULT_COMPILER, *, cache=True):
    return _runner("muse", compiler, cache)


@contextmanager
def flash_runner(*, cache=True, hybrid=False):
    with _runner("flash", "pcc1", cache) as (runner, stats):
        if hybrid:
            from .flash_cpu import build_neon

            start = time.perf_counter_ns()
            build_neon(runner.parent)
            stats["prepare_ms"] += (time.perf_counter_ns()-start)/1e6
            stats["cpu"] = "neon"
        yield runner, stats


if __name__ == "__main__":
    # Private subprocess entry. Never recurse into environment discovery.
    if len(sys.argv) != 4 or sys.argv[1] not in ("flash", "muse") or sys.argv[2] not in ("0", "1"):
        raise SystemExit("Expected model, cache flag and output directory")
    if util.find_spec("pcc") is None:
        raise SystemExit(_INSTALL)
    folder = Path(sys.argv[3])
    result = _prepare(folder, sys.argv[1], "pcc1", sys.argv[2] == "1")
    (folder / "cache-status").write_text(result)
