"""Fetch the pinned llama2.c model files for the local-model E6 gate.

    uv run --no-project python scripts/llama2c_models.py [--home DIR]

Development-only and outside the repository: DIR (default
$PCC_LLAMA2C_MODELS, else ~/.cache/pcc/models/llama2c) receives llama2.c's
``stories15M.bin`` checkpoint (karpathy/tinyllamas on Hugging Face, MIT) and
its ``tokenizer.bin`` (karpathy/llama2.c on GitHub, MIT), each from a pinned
revision. A file is kept only when its size and SHA-256 equal the pin: the
checkpoint's digest is the one Hugging Face lists for the file (its LFS
object id); the tokenizer's SHA-256 was recorded on 2026-12-07 after its git
blob id matched the one GitHub lists for that commit, which this script also
checks. tests/gpu_hardware/test_local_model_stories15m.py reads the files
through ``model_files``.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
import urllib.request

DEFAULT_HOME = Path(
    os.environ.get("PCC_LLAMA2C_MODELS", "~/.cache/pcc/models/llama2c")
).expanduser()

FILES = {
    "stories15M.bin": {
        "url": "https://huggingface.co/karpathy/tinyllamas/resolve/"
               "0bd21da7698eaf29a0d7de3992de8a46ef624add/stories15M.bin",
        "size": 60816028,
        "sha256": "cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a",
    },
    "tokenizer.bin": {
        "url": "https://raw.githubusercontent.com/karpathy/llama2.c/"
               "350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.bin",
        "size": 433869,
        "git_blob": "e6c1b23ec0c18ebfd7162ef838a77d559b7e3316",
        "sha256": "50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361",
    },
}


def _digest(path: Path, kind: str) -> str:
    digest = hashlib.sha256() if kind == "sha256" else hashlib.sha1()
    if kind == "git_blob":
        digest.update(b"blob %d\0" % path.stat().st_size)
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _mismatch(path: Path, pin: dict) -> str | None:
    """Why ``path`` is not the pinned file, or None when it is."""
    if not path.is_file():
        return f"{path} is missing"
    if path.stat().st_size != pin["size"]:
        return f"{path} has {path.stat().st_size} bytes, not {pin['size']}"
    for kind in ("sha256", "git_blob"):
        expected = pin.get(kind)
        if expected is not None and _digest(path, kind) != expected:
            return f"{path}: {kind} differs from the pin"
    return None


def model_files(home=DEFAULT_HOME) -> tuple[dict[str, Path] | None, str | None]:
    """The pinned files in ``home``, or None and the reason they are not there."""
    paths = {name: Path(home) / name for name in FILES}
    for name, path in paths.items():
        reason = _mismatch(path, FILES[name])
        if reason is not None:
            return None, reason + "; run scripts/llama2c_models.py"
    return paths, None


def fetch(home: Path) -> dict[str, Path]:
    home.mkdir(parents=True, exist_ok=True)
    for name, pin in FILES.items():
        target = home / name
        if _mismatch(target, pin) is None:
            continue
        partial = target.with_suffix(".partial")
        with urllib.request.urlopen(pin["url"], timeout=600) as response, open(partial, "wb") as out:
            for block in iter(lambda: response.read(1 << 20), b""):
                out.write(block)
        reason = _mismatch(partial, pin)
        if reason is not None:
            partial.unlink()
            raise SystemExit(f"{pin['url']}: {reason}")
        partial.replace(target)
    paths, reason = model_files(home)
    if paths is None:
        raise SystemExit(reason)
    return paths


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--home", type=Path, default=DEFAULT_HOME)
    args = parser.parse_args(argv)
    for name, path in fetch(args.home.expanduser()).items():
        print(name, path, _digest(path, "sha256"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
