"""CPython reference for the dense DeepSeek-Coder checkpoint.

Weights stay in a read-only file mapping. A logical projection spans its
layers in numeric order, even when they are scattered throughout the file.
Only the elements used by a forward step are widened to binary32. This is
a numerical test oracle, never a fallback for the device path.
"""

from __future__ import annotations

from contextlib import contextmanager
import mmap
import os
import struct

from pcc_llm import deepseek_coder, llama2c_oracle
from pcc_llm.safetensors import Tensor


class _Projection:
    def __init__(self, mapping: mmap.mmap, group: list[Tensor]) -> None:
        self.mapping = mapping
        self.group = group
        self.stride = group[0].count

    def __len__(self):
        return self.stride * len(self.group)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        layer, item = divmod(index, self.stride)
        offset = self.group[layer].offset + item * 2
        bits = struct.unpack_from("<H", self.mapping, offset)[0]
        return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


@contextmanager
def open_oracle(config_path: str, model_path: str, window: int):
    """Scope the file mapping and the KV cache to an explicit test window."""
    config = deepseek_coder.load_config(config_path, window)
    with open(model_path, "rb") as src:
        size = os.fstat(src.fileno()).st_size
        layout = deepseek_coder.read_layout(src, size, config)
        with mmap.mmap(src.fileno(), size, access=mmap.ACCESS_READ) as mapping:
            weights = {name: _Projection(mapping, group) for name, group in layout.groups.items()}
            cosines, sines = deepseek_coder.rope_tables(config)
            count = len(cosines) // 4
            weights["freq_cis_real"] = struct.unpack(f"<{count}f", cosines)
            weights["freq_cis_imag"] = struct.unpack(f"<{count}f", sines)
            yield llama2c_oracle.Oracle(
                config.geometry, weights, llama2c_oracle.LANES,
                epsilon=config.epsilon, split_half=True, stop_token=config.eos,
            )
