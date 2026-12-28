"""Explicit, resumable download of the Muse GGUF used for device qualification."""

import argparse
import concurrent.futures
import hashlib
import os
import time
import urllib.request
from pathlib import Path

REPO = "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF"
REVISION = "910b6e20c9764098ef08b708df2e2be98a3c8394"
FILENAME = "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf"
SHA256 = "fe871ecf9420538c62023caaa024f77c023e8df0509a75ae6e57b7282d2281d0"
SIZE = 11805729024
BLOCK = 16 << 20
URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{FILENAME}"
DEFAULT = Path.home() / "Models" / "Muse-Glimmer-1.5-30B"


def verify(path):
    if path.stat().st_size != SIZE:
        raise ValueError(f"unexpected size for {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"SHA-256 mismatch for {path}")


def _range(start, length):
    last = start + length - 1
    request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{last}",
                                                   "Accept-Encoding": "identity"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=70) as response:
                expected = f"bytes {start}-{last}/{SIZE}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError("server did not confirm the exact byte range")
                data = response.read(length+1)
                if len(data) != length:
                    raise OSError("short model range")
                return data
        except OSError:
            if attempt == 5:
                raise
            time.sleep(2**attempt)


def fetch(home=DEFAULT, workers=6):
    if not 1 <= workers <= 16:
        raise ValueError("workers must be between 1 and 16")
    home = Path(home)
    home.mkdir(parents=True, exist_ok=True)
    target = home / FILENAME
    if target.exists():
        verify(target)
        return target
    part = home / (FILENAME + ".part")
    journal = home / (FILENAME + ".ranges")
    if part.is_symlink() or journal.is_symlink():
        raise ValueError("expected local regular files for the partial download")
    if part.exists() and part.stat().st_size > SIZE:
        raise ValueError("oversized partial download")
    done = {}
    if part.is_file() and journal.is_file():
        for line in journal.read_text().splitlines():
            fields = line.split()
            if len(fields) == 2 and fields[0].isdigit():
                done[int(fields[0])] = fields[1]

    def transfer(start):
        length = min(BLOCK, SIZE-start)
        if start in done:
            with part.open("rb") as source:
                source.seek(start)
                if hashlib.sha256(source.read(length)).hexdigest() == done[start]:
                    return start, done[start]
        data = _range(start, length)
        with part.open("r+b") as out:
            out.seek(start)
            out.write(data)
        return start, hashlib.sha256(data).hexdigest()

    part.touch(exist_ok=True)
    with journal.open("a") as log, concurrent.futures.ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(transfer, pos) for pos in range(0, SIZE, BLOCK)]
        try:
            for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
                pos, digest = future.result()
                print(pos, digest, file=log, flush=True)
                if i % 32 == 0 or i == len(futures):
                    print(f"{i}/{len(futures)} ranges", flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    try:
        verify(part)
    except ValueError:
        # Even individually intact ranges must not be trusted after a
        # whole-file mismatch. Re-fetch them all on the next attempt.
        journal.write_text("")
        raise
    os.link(part, target)
    part.unlink()
    journal.unlink()
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=DEFAULT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        verify(args.home / FILENAME)
    else:
        fetch(args.home)
    print(SHA256, args.home / FILENAME)
