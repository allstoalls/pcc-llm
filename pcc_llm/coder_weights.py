"""Read-only BF16 weights for PCC device kernels.

One mapping owns all weight views. Only the generated binary32 rotary
tables require separate device storage. The files must stay unchanged
while mapped. Close after the last launch, including on a failed launch.
"""

from __future__ import annotations

from typing import Optional

from pcc import gpu
from pcc_llm import deepseek_coder


@gpu.kernel
def _project(x: gpu.ptr_f32, w: gpu.ptr_bf16, out: gpu.ptr_f32, width: gpu.u32, at: gpu.u32):
    # Match the LANES oracle, with the BF16 widening at the weight load.
    row = gpu.thread_id_y()
    lane = gpu.lane_id()
    total = 0.0
    for col in range(lane, width, 32):
        total = total + w[row * width + col] * x[col]
    other = gpu.shuffle_xor(total, 16)
    total = total + other
    other = gpu.shuffle_xor(total, 8)
    total = total + other
    other = gpu.shuffle_xor(total, 4)
    total = total + other
    other = gpu.shuffle_xor(total, 2)
    total = total + other
    other = gpu.shuffle_xor(total, 1)
    total = total + other
    if lane == 0:
        out[at + row] = total


class CoderWeights:
    """Each group has one tensor per layer or a single global tensor."""

    def __init__(
        self, config_path: str, model_path: str, window: int, budget_bytes: Optional[int] = None,
    ) -> None:
        layout, plan = deepseek_coder.plan_checkpoint(config_path, model_path, window)
        plan.check(budget_bytes)
        self.plan = plan
        self.config = layout.config
        self._owned: list = []
        self.groups: dict[str, list] = {}
        self.closed = False
        self._mapping = gpu.map_file(model_path)
        try:
            if len(self._mapping) != plan.file_bytes:
                raise ValueError("checkpoint size changed before mapping")
            for name, group in layout.groups.items():
                views = []
                for entry in group:
                    tensor = self._mapping.tensor(gpu.bf16, entry.offset, entry.count)
                    self._owned.append(tensor)
                    views.append(tensor)
                self.groups[name] = views
            cosines, sines = deepseek_coder.rope_tables(self.config)
            self.cosines = gpu.tensor(gpu.f32, cosines)
            self._owned.append(self.cosines)
            self.sines = gpu.tensor(gpu.f32, sines)
            self._owned.append(self.sines)
        except Exception:
            self.close()
            raise

    def classify(self, normalized, logits) -> None:
        """Project one normalized hidden state into caller-owned f32 logits."""
        if self.closed:
            raise ValueError("the weights are closed")
        c = self.config.geometry
        self.project(normalized, self.groups["wcls"][0], logits, c.dim, c.vocab_size, 0)

    def project(self, x, weights, out, width: int, rows: int, at: int) -> None:
        """One row per group. Keys and values go directly into the current KV slot."""
        gpu.launch(_project, x, weights, out, width, at, count=(32, rows), group=(32, 1))

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for tensor in self._owned:
            tensor.release()
        self._owned = []
        self.groups.clear()
        self._mapping.release()
