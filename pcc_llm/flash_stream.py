"""Bounded resident buffers and binary protocol for the Flash Metal process."""

import os
import select
import struct
import subprocess
from contextlib import ExitStack

from .flash_layout import DenseRef
from .muse_driver import flash_runner


class FlashDevice:
    def __init__(self, source, sizes, shader, names, *, regions=(), runner=None, timeout=180, hybrid=False,
                 prefault=True):
        import fcntl

        self.timeout = timeout
        if len(regions) > 1024:
            raise ValueError("too many Metal mapping regions")
        self.region_count = len(regions)
        self.keys = {name: i for i, name in enumerate(names)}
        self.ops = bytearray()
        self.expert_bytes = self.overlapped_bytes = 0
        self.stack = ExitStack()
        with ExitStack() as guard:
            guard.callback(self.stack.close)
            if runner is None:
                runner, _ = self.stack.enter_context(flash_runner(hybrid=hybrid))
            # Use a private descriptor so the caller keeps its cache policy.
            model = self.stack.enter_context(open(source.stream.name, "rb"))
            fd = model.fileno()
            if not os.path.samestat(os.fstat(fd), os.fstat(source.stream.fileno())):
                raise ValueError("GGUF changed after indexing")
            self.fd = fd
            self.direct = False
            self.proc = subprocess.Popen([runner], pass_fds=(fd,), stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, bufsize=0)
            self.stack.callback(self._stop)
            code = shader.encode()
            # Bit 16 requests pageable mappings without an mlock pass.
            region_flags = len(regions) | (0 if prefault else 1 << 16)
            header = struct.pack("<8q", fd, source.size, *sizes, len(code), len(names), region_flags)
            self.ack = header[:8]
            table = b"".join(struct.pack("<2q", start, length) for start, length in regions)
            self._write(header + code + table + b"".join(struct.pack("32s", k.encode()) for k in names))
            self._read(0)
            fcntl.fcntl(fd, fcntl.F_RDAHEAD, 0)
            guard.pop_all()

    def set_direct(self, direct):
        """Switch the private shared descriptor only between commands."""
        if direct != self.direct:
            import fcntl
            fcntl.fcntl(self.fd, fcntl.F_NOCACHE, int(direct))
            self.direct = direct

    def _stop(self):
        self.proc.stdin.close()
        self.proc.stdout.close()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()

    def close(self):
        self.stack.close()

    def _write(self, data):
        view = memoryview(data)
        while view:
            written = self.proc.stdin.write(view)
            if not written:
                raise BrokenPipeError("Flash device input closed")
            view = view[written:]

    def _read(self, length):
        pipe = self.proc.stdout
        result = bytearray()
        while len(result) < length + 8:
            if not select.select([pipe], [], [], self.timeout)[0]:
                raise TimeoutError("Flash device response")
            part = pipe.read(length + 8 - len(result))
            if not part:
                raise RuntimeError(f"Flash device exited with status {self.proc.wait()}")
            result.extend(part)
        if result[length:] != self.ack:
            raise RuntimeError("Flash device protocol mismatch")
        return result[:length]

    def cpu_down(self, jobs, mid, down):
        """Begin a region whose Metal commands touch other routes only."""
        if self.ops or not 1 <= len(jobs) <= 24:
            raise ValueError("invalid Flash CPU projection region")
        self.ops.extend(struct.pack("<4q24I", -1, len(jobs), mid, down, *jobs, *([0]*(24-len(jobs)))))

    def add(self, name, grid, threads, *params):
        values = list(params)
        region = 0
        second = 0
        # Shared gate and up can be separated by a multi-GiB expert bank.
        # Buffer 4 holds up, even if both references share one mapping.
        if name == "q8_swiglu":
            gate, up = params[:2]
            if not isinstance(gate, DenseRef) or not isinstance(up, DenseRef):
                raise ValueError("missing Flash gate or up mapping")
            if not 1 <= up.region <= self.region_count:
                raise ValueError("invalid Flash projection region")
            second, values[1] = up
        for i, value in enumerate(values):
            if isinstance(value, DenseRef):
                if not 1 <= value.region <= self.region_count:
                    raise ValueError("unmapped Flash weight")
                if region and region != value.region:
                    raise ValueError(f"split Flash weight pair for {name}")
                region, values[i] = value
        self.ops.extend(struct.pack("<5q20Iq", self.keys[name], *grid, threads,
                                    *values, *([0] * (20 - len(values))), region | (second << 16)))

    def run(self, reads=(), upload=b"", at=0, out=0, count=0, early=0, *, prepare=None):
        # File and buffer ranges are in bytes. Arena offsets are in words.
        if len(reads) > 100000 or len(self.ops) > 512 * 128:
            raise ValueError("oversized Flash command")
        data = bytearray(struct.pack("<7q", len(reads), len(self.ops) // 128,
                                     at * 4, len(upload), out * 4, count * 4, early))
        expert_bytes = 0
        for item in reads:
            data.extend(struct.pack("<4q", *item))
            if item[1] == 1:
                expert_bytes += item[3]
        data.extend(self.ops)
        data.extend(upload)
        self.ops.clear()
        self._write(data)
        # Only CPU planning is allowed here. Always drain the submitted
        # command before releasing the scratch buffers, including on error.
        try:
            if prepare is not None:
                prepare()
        finally:
            result = self._read(count * 4)
        # Count completed commands only. An independent prefix permits
        # overlap but does not imply that all I/O latency was hidden.
        self.expert_bytes += expert_bytes
        if early:
            self.overlapped_bytes += expert_bytes
        return result
