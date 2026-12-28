"""Stage only the pinned public tokenizer files. Never download weights in a test."""

import hashlib
from pathlib import Path
import sys
import tempfile
import urllib.request

from pcc_llm.coder_tokenizer import FILES, REVISION

BASE = f"https://huggingface.co/deepseek-ai/deepseek-coder-1.3b-instruct/resolve/{REVISION}"


def stage(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        target = directory / name
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise ValueError(f"refusing to overwrite a different {name} in {directory}")
            continue
        with urllib.request.urlopen(f"{BASE}/{name}", timeout=30) as response:
            data = response.read(2 * 1024 * 1024 + 1)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"unexpected SHA-256 for {name}")
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            verified = Path(tmp) / name
            verified.write_bytes(data)
            target.hardlink_to(verified)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise ValueError("expected the destination directory")
    stage(Path(sys.argv[1]).expanduser())
