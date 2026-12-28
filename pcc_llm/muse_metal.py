"""Build and run the resident Muse text tower on the PCC Metal device ABI."""

import os
import select
import struct
import subprocess
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from .iq_tables import GRIDS
from .muse import MuseLayout
from .packed_metal import _CODES, DECODE_SOURCE
from .quant import row_bytes


def build_muse_runner(directory):
    """Build a single verified freestanding image, including the actual PCC runtime."""
    from pcc.backend.macho_exec import link_executable
    from pcc.backend.owned_object_emit import emit_owned_object
    from pcc.frontends.python import pipeline
    from pcc.gpu_runtime import metal_device, metal_host

    root = Path(directory).resolve()
    root.mkdir(exist_ok=True, parents=True)
    source = root / "muse_runner.py"
    ir = root / "muse_runner.ll"
    binary = root / "muse-runner"
    # PCC's raw-pointer runtime functions are local to the freestanding
    # compilation unit. Add a second process entry beside its packet entry.
    runtime = Path(metal_device.__file__).read_text()
    driver = Path(__file__).with_name("muse_device.py").read_text()
    source.write_text(runtime + "\n\n" + driver[driver.index("@c_abi_export("):])
    pipeline.compile_python(str(source), str(ir), emit_llvm_only=True,
                            python_library=True, backend="self", target_triple=metal_host.TARGET)
    obj = emit_owned_object(ir.read_text(), metal_host.TARGET)
    binary.write_bytes(link_executable([obj], entry="_muse_main", identifier=b"pcc-muse"))
    binary.chmod(0o755)
    return binary


# All offsets in the arena are f32 indices. Each dispatch uses exactly
# one SIMD group per output row, head, or vector.
_SOURCE = DECODE_SOURCE + """
kernel void muse(device const uchar *w [[buffer(0)]],
                 device float *arena [[buffer(1)]],
                 device const uchar *grids [[buffer(2)]],
                 constant uint *p [[buffer(3)]],
                 constant uint4 &step [[buffer(4)]],
                 uint2 tid [[thread_position_in_grid]]) {
    uint lane = tid.x, row = tid.y, token = step.x, pos = step.z;
    uint op = p[0], n = p[3], type = p[4], stride = p[5];
    auto table = grids + p[6];
    auto x = arena + p[1];
    auto y = arena + p[2];
    auto extra = arena + p[7];
    uint window = p[8], kv = p[9];
    float eps = as_type<float>(p[12]), base = as_type<float>(p[13]);
    if (op == 1) {
        auto emb = w + ulong(token)*stride;
        for (uint j=lane; j<n; j+=32) y[j] = weight(emb,j,type,table);
    } else if (op == 2 || op == 3) {
        auto weights = w + ulong(row)*stride;
        float a = 0;
        for (uint j=lane; j<n; j+=32) a += x[j] * weight(weights,j,type,table);
        float v = simd_sum(a);
        if (op == 3) {
            float cap = as_type<float>(p[15]);
            v *= as_type<float>(p[14]);
            if (cap > 0) v = cap * tanh(v / cap);
        }
        if (window != 0) y += (pos%window)*2*kv;
        if (lane == 0) y[row] = v;
    } else if (op == 4 || op == 5 || op == 6) {
        float ss = 0;
        for (uint j=lane; j<n; j+=32) ss += x[j]*x[j];
        float inv = rsqrt(simd_sum(ss)/float(n) + eps);
        for (uint j=lane; j<n; j+=32) {
            float value = x[j]*inv;
            if (op != 4) value *= weight(w,j,type,table);
            if (op == 6) value += y[j];
            y[j] = value;
        }
    } else if (op == 7) {
        x += row*n;
        y += row*n;
        if (window != 0) y += (pos%window)*2*kv;
        float ss = 0;
        for (uint j=lane; j<n; j+=32) ss += x[j]*x[j];
        float inv = rsqrt(simd_sum(ss)/float(n) + eps);
        for (uint j=lane*2; j<n; j+=64) {
            float a = x[j]*inv*weight(w,j,type,table);
            float b = x[j+1]*inv*weight(w,j+1,type,table);
            if (base > 0) {
                float angle = float(pos) * pow(base, -float(j)/float(n));
                float c = cos(angle), s = sin(angle);
                y[j] = a*c-b*s;
                y[j+1] = a*s+b*c;
            } else {
                y[j] = a;
                y[j+1] = b;
            }
        }
    } else if (op == 8) {
        // Online softmax uses the same bounded storage for local and full attention.
        x += row*n;
        y += row*n;
        extra += (row/p[10])*n;
        float m = -INFINITY, denom = 0;
        float4 weighted = 0;
        uint start = pos+1 > window ? pos+1-window : 0;
        for (uint t=start; t<=pos; ++t) {
            auto k = extra + (t%window)*2*kv;
            float qk = 0;
            for (uint j=lane; j<n; j+=32) qk += x[j]*k[j];
            float score = simd_sum(qk)*rsqrt(float(n));
            float next_m = max(m,score);
            float left = exp(m-next_m), right = exp(score-next_m);
            denom = denom*left + right;
            m = next_m;
            for (uint j=lane; j<n; j+=32)
                weighted[j/32] = weighted[j/32]*left + right*k[kv+j];
        }
        for (uint j=lane; j<n; j+=32) y[j] = weighted[j/32]/denom;
    } else if (op == 9 || op == 10) {
        for (uint j=lane; j<n; j+=32) {
            float g = extra[j];
            float a = x[j]/(1 + exp(-g));
            y[j] = op == 10 ? g*a : a;
        }
    } else if (op == 11) {
        float best = -INFINITY;
        uint which = ~0u;
        for (uint j=lane; j<n; j+=32) {
            if (x[j] > best) { best = x[j]; which = j; }
            if (!isfinite(x[j])) best = INFINITY;
        }
        float largest = simd_max(best);
        uint result = simd_min(best == largest ? which : ~0u);
        if (lane == 0) y[0] = as_type<float>(isfinite(largest) ? result : ~0u);
    }
}
"""


def _codebooks():
    data = bytearray()
    offsets = {}
    for name, grid in GRIDS.items():
        offsets[name] = len(data)
        data.extend(grid)
    return bytes(data), offsets


_TABLES, _OFFSETS = _codebooks()


class MusePlan:
    """Static dispatches over one GGUF mapping and a session-owned arena."""

    def __init__(self, pack, context):
        self.layout = c = MuseLayout(pack)
        c.check_encodings()
        if len(pack.sources) != 1 or c.size > 128:
            raise ValueError("resident Muse requires one GGUF file and head size <= 128")
        if type(context) is not int or not 0 < context <= c.context:
            raise ValueError("invalid Muse context")
        self.context = context
        self.records = bytearray()
        self.floats = 0
        self.file_bytes = pack.sources[0].size
        self.overlap = 0
        width, ff, q, kv = c.width, c.hidden, c.heads * c.size, c.kv * c.size
        x, z, residual = (self.alloc(width) for _ in range(3))
        query, attended, gate = (self.alloc(q) for _ in range(3))
        scratch = self.alloc(max(q, kv))
        up, hidden = self.alloc(ff), self.alloc(ff)
        self.output = self.alloc(c.vocab + 1)
        self.add(1, 0, z, width, "token_embd")
        self.add(4, z, x, width, eps=c.eps)
        for i, local in enumerate(c.local):
            prefix = f"blk.{i}."
            window = min(context, c.window) if local else context
            cache = self.alloc(2 * window * kv)
            base = c.base if local else 0.0
            self.add(5, x, z, width, prefix+"attn_norm", eps=c.eps)
            self.add(2, z, scratch, width, prefix+"attn_q", rows=q)
            self.add(7, scratch, query, c.size, prefix+"attn_q_norm", rows=c.heads,
                     eps=c.eps, base=base)
            self.add(2, z, scratch, width, prefix+"attn_k", rows=kv)
            self.add(7, scratch, cache, c.size, prefix+"attn_k_norm", rows=c.kv,
                     window=window, kv=kv, eps=c.eps, base=base)
            self.add(2, z, cache+kv, width, prefix+"attn_v", rows=kv, window=window, kv=kv)
            self.add(8, query, attended, c.size, rows=c.heads, extra=cache, window=window,
                     kv=kv, ratio=c.heads//c.kv)
            self.add(2, z, gate, width, prefix+"attn_gate", rows=q)
            self.add(9, attended, attended, q, extra=gate)
            self.add(2, attended, residual, q, prefix+"attn_output", rows=width)
            self.add(6, residual, x, width, prefix+"post_attention_norm", eps=1e-8)
            self.add(5, x, z, width, prefix+"ffn_norm", eps=c.eps)
            self.add(2, z, hidden, width, prefix+"ffn_gate", rows=ff)
            self.add(2, z, up, width, prefix+"ffn_up", rows=ff)
            self.add(10, up, hidden, ff, extra=hidden)
            self.add(2, hidden, residual, ff, prefix+"ffn_down", rows=width)
            self.add(6, residual, x, width, prefix+"post_ffw_norm", eps=1e-8)
        self.add(5, x, z, width, "output_norm", eps=c.eps, final=True)
        self.add(3, z, self.output, width, "output", rows=c.vocab, final=True)
        self.add(11, self.output, self.output+c.vocab, c.vocab, final=True)
        self.op_count = len(self.records) // 96

    def alloc(self, count):
        offset = self.floats
        self.floats += count
        if self.floats >= 1 << 32:
            raise ValueError("Muse session exceeds 32-bit arena indexing")
        return offset

    def add(self, op, src, dst, width, name=None, *, rows=1, extra=0, window=0,
            kv=0, ratio=1, eps=0.0, base=0.0, final=False):
        offset, size, code, stride, grid = 0, 1, 0, 0, 0
        if name:
            w = self.layout.tensors[name]
            code = _CODES[w.encoding]
            stride = row_bytes(w.encoding, width)
            grid = _OFFSETS.get(w.encoding, 0)
            offset, size = w.span.offset, w.span.size
            self.overlap = max(self.overlap, (size + 16383) // 16384 * 16384)
        self.records.extend(struct.pack("<4q12I4f", offset, size, rows, final,
                                        op, src, dst, width, code, stride, grid, extra,
                                        window, kv, ratio, 0, eps, base,
                                        self.layout.scale, self.layout.cap))

    def setup(self, fd):
        source = _SOURCE.encode("utf8")
        header = struct.pack("<10q", fd, self.file_bytes, self.overlap, self.floats*4,
                             len(_TABLES), len(source), self.op_count, self.output*4,
                             self.layout.vocab, self.context)
        return header + source + _TABLES + self.records



class MetalMuse:
    """One resident sequence. Use as a context manager within open_pack()."""

    def __init__(self, pack, runner, context, *, timeout=120):
        self.plan = MusePlan(pack, context)
        if timeout <= 0:
            raise ValueError("expected a positive device timeout")
        self.timeout = timeout
        self.position = 0
        self._history = []
        self._choice = None
        self.reused = 0
        self.launches = 0
        self.stops = {pack.metadata.get("tokenizer.ggml." + name + "_token_id")
                      for name in ("eos", "eot")}
        fd = pack.sources[0].stream.fileno()
        if os.fstat(fd).st_size != self.plan.file_bytes:
            raise ValueError("Muse file size changed")
        setup = self.plan.setup(fd)
        self._resources = ExitStack()
        self._errors = self._resources.enter_context(tempfile.TemporaryFile())  # noqa: SIM115 - closed with the session
        self._process = None
        try:
            self._process = subprocess.Popen(
                [str(runner)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self._errors, pass_fds=(fd,),
            )
            os.set_blocking(self._process.stdin.fileno(), False)
            ready, = struct.unpack("<q", self._exchange(setup, 8))
            if ready != self.plan.op_count:
                raise RuntimeError("unexpected Muse dispatch count")
        except BaseException:
            self.close()
            raise

    def _exchange(self, data, count, cancel=None):
        process = self._process
        if process is None:
            raise ValueError("closed Muse session")
        end = time.monotonic() + self.timeout
        try:
            incoming = process.stdout.fileno()
            outgoing = process.stdin.fileno()
            result = bytearray()
            data = memoryview(data)
            while len(result) < count:
                if cancel is not None and cancel():
                    raise InterruptedError("Muse inference cancelled")
                remaining = end - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Muse device timed out")
                wait = min(remaining, 0.05) if cancel is not None else remaining
                reads, writes, _ = select.select([incoming], [outgoing] if data else [], [], wait)
                if reads:
                    chunk = os.read(incoming, count - len(result))
                    if not chunk:
                        raise BrokenPipeError
                    result.extend(chunk)
                if writes:
                    try:
                        data = data[os.write(outgoing, data[:4096]):]
                    except BlockingIOError:
                        continue
            return result
        except BrokenPipeError as exc:
            process.stdin.close()
            status = process.wait(timeout=5)
            self._errors.seek(0)
            diag = self._errors.read(4096).split(b"\0")[0].decode(errors="replace")
            self.close()
            raise RuntimeError(f"Muse Metal driver exited {status} {diag}") from exc
        except BaseException:
            self.close()
            raise

    def step(self, token, *, logits=False, prefill=False, cancel=None):
        if self._process is None:
            raise ValueError("closed Muse session")
        n = self.plan.layout.vocab
        if type(token) is not int or not 0 <= token < n:
            raise ValueError("invalid Muse token")
        if self.position >= self.plan.context:
            raise ValueError("Muse context exceeded")
        if prefill and logits:
            raise ValueError("prefill skips logits")
        mode = 0 if prefill else 2 if logits else 1
        command = struct.pack("<3q", token, self.position, mode)
        reply = self._exchange(command, 4 * (n+1 if logits else 1), cancel)
        self.position += 1
        self.launches += self.plan.op_count - (3 if prefill else 0)
        self._history.append(token)
        if prefill:
            if struct.unpack("<I", reply)[0] != self.position - 1:
                self.close()
                raise RuntimeError("invalid prefill acknowledgement")
            self._choice = None
            return None
        choice, = struct.unpack_from("<I", reply, len(reply)-4)
        if choice >= n:
            self.close()
            raise ArithmeticError("nonfinite Muse logits")
        self._choice = choice
        if logits:
            return choice, list(struct.unpack_from(f"<{n}f", reply))
        return choice

    def generate(self, tokens, count, cancel=None):
        if (not tokens or type(count) is not int or count <= 0
                or len(tokens) + count > self.plan.context):
            raise ValueError("invalid Muse generation budget")
        if any(type(t) is not int or not 0 <= t < self.plan.layout.vocab for t in tokens):
            raise ValueError("invalid Muse token")
        if self._process is None:
            raise ValueError("closed Muse session")
        if cancel is not None and cancel():
            raise InterruptedError("Muse inference cancelled")
        # A circular local cache cannot rewind after a divergent turn. Only
        # reuse the complete retained prefix, with its last computed choice.
        if self._choice is None or self._history != list(tokens[:self.position]):
            self.position = 0
            self._history.clear()
            self._choice = None
        self.reused = self.position
        if self.position < len(tokens):
            for token in tokens[self.position:-1]:
                self.step(token, prefill=True, cancel=cancel)
            self.step(tokens[-1], cancel=cancel)
        result = [self._choice]
        while len(result) < count and result[-1] not in self.stops:
            result.append(self.step(result[-1], cancel=cancel))
        return result

    def close(self):
        process, self._process = self._process, None
        if process is not None:
            process.stdin.close()
            process.stdout.close()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        self._resources.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
