"""Reuse freestanding Metal drivers for an unchanged installed PCC wheel."""

import hashlib
import os
import shutil
import stat
import sys
import tempfile
import time
from contextlib import contextmanager
from importlib import metadata, util
from pathlib import Path

from . import metal_driver, muse_metal
from .muse_options import DEFAULT_COMPILER, compiler_command


def _wheel_key(compiler, model="muse"):
    # A checkout, editable install or external compiler may have additional
    # untracked inputs. In that case keep the original, uncached build path.
    if os.name != "posix":
        return None
    if any(os.getenv(k) for k in ("PCC_SOURCE_ROOT", "PCC_REPO_ROOT", "PCC_RUNTIME_ARCHIVE", "PCC_PACKAGE_SITE")):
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


@contextmanager
def _runner(model, compiler, cache):
    """Yield a temporary executable and preparation stats for one session."""
    start = time.perf_counter_ns()
    with tempfile.TemporaryDirectory() as directory:
        runner = Path(directory) / f"{model}-runner"
        path = _cache_file(compiler, model) if cache else None
        if path and _restore(path, runner):
            status = "hit"
        else:
            command = compiler_command(compiler)
            if model == "muse":
                runner = muse_metal.build_muse_runner(directory, compiler=command)
            else:
                runner = metal_driver.build_driver(directory, model, command)
            status = "bypass"
            if path and _wheel_key(compiler, model) == path.stem.removeprefix(f"{model}-") and _publish(path, runner):
                status = "miss"
        yield runner, {"compiler": compiler, "cache": status, "prepare_ms": (time.perf_counter_ns()-start)/1e6}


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
