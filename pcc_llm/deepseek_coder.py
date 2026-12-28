"""DeepSeek-Coder's dense LlamaForCausalLM checkpoint and rotary tables.

The target is deepseek-ai/deepseek-coder-1.3b-instruct. Smaller checkpoints
with the same architecture exercise the identical reader and numerical
reference. Tensor groups use the names of the llama2.c projections. Their
entries are in layer order even when the file orders names lexicographically.
"""

from __future__ import annotations

import math
import struct
from typing import Optional

from pcc_llm import llama2c
from pcc_llm.safetensors import Tensor, json_object, read_index


class CoderConfig:
    def __init__(self, record: dict, window: Optional[int] = None) -> None:
        if record.get("architectures") != ["LlamaForCausalLM"] or record.get("model_type") != "llama":
            raise ValueError("expected the dense LlamaForCausalLM architecture")
        if record.get("torch_dtype") != "bfloat16" or record.get("tie_word_embeddings") is not False:
            raise ValueError("expected BF16 weights with an untied classifier")
        partitions = record.get("pretraining_tp", 1)
        if record.get("hidden_act") != "silu" or type(partitions) is not int or partitions != 1:
            raise ValueError("expected SiLU and pretraining_tp=1")
        if record.get("attention_bias", False) is not False or record.get("mlp_bias", False) is not False:
            raise ValueError("bias weights are not supported")
        self.max_positions = _positive_int(record, "max_position_embeddings")
        if window is None:
            window = self.max_positions
        if type(window) is not int or not 1 <= window <= self.max_positions:
            raise ValueError("window must fit max_position_embeddings")
        self.geometry = llama2c.Config(
            _positive_int(record, "hidden_size"), _positive_int(record, "intermediate_size"),
            _positive_int(record, "num_hidden_layers"), _positive_int(record, "num_attention_heads"),
            _positive_int(record, "num_key_value_heads"), _positive_int(record, "vocab_size"),
            window, False,
        )
        c = self.geometry
        width = record.get("head_dim", c.head_size)
        if c.n_heads != c.n_kv_heads or type(width) is not int or width != c.head_size:
            raise ValueError("expected full-width, ungrouped key and value heads")
        scaling = record.get("rope_scaling")
        if not isinstance(scaling, dict) or scaling.get("type") != "linear" or len(scaling) != 2:
            raise ValueError("expected linear rope_scaling")
        self.factor = _positive_number(scaling, "factor")
        self.theta = _positive_number(record, "rope_theta")
        self.epsilon = _positive_number(record, "rms_norm_eps")
        if struct.unpack("<f", struct.pack("<f", self.epsilon))[0] == 0:
            raise ValueError("rms_norm_eps underflows binary32")
        if self.factor < 1.0 or self.theta < 1.0:
            raise ValueError("rope_scaling factor and rope_theta must be at least one")
        self.bos = _special_token(record, "bos_token_id", c.vocab_size)
        self.eos = _special_token(record, "eos_token_id", c.vocab_size)
        if self.bos == self.eos:
            raise ValueError("expected distinct BOS and EOS tokens")


def _positive_int(record: dict, name: str) -> int:
    value = record.get(name)
    if type(value) is not int or not 1 <= value <= 2147483647:
        raise ValueError(f"expected a positive integer for {name}")
    return value


def _positive_number(record: dict, name: str) -> float:
    value = record.get(name)
    if type(value) not in (int, float) or not 0 < value <= 3.4028234663852886e38:
        raise ValueError(f"expected a finite positive number for {name}")
    return float(value)


def _special_token(record: dict, name: str, vocab: int) -> int:
    token = record.get(name)
    if type(token) is not int or not 0 <= token < vocab:
        raise ValueError(f"{name} must be in the vocabulary")
    return token


def load_config(path: str, window: Optional[int] = None) -> CoderConfig:
    with open(path, "rb") as src:
        data = src.read(1048577)
    if len(data) > 1048576:
        raise ValueError("config.json exceeds 1 MiB")
    return CoderConfig(json_object(data), window)


class Layout:
    """Validated views of the weight file. A global weight has one entry."""

    def __init__(self, config: CoderConfig, tensors: dict[str, Tensor]) -> None:
        self.config = config
        self.groups: dict[str, list[Tensor]] = {}
        c = config.geometry
        if len(tensors) != 3 + 9 * c.n_layers:
            raise ValueError(f"expected {3 + 9 * c.n_layers} weight tensors, found {len(tensors)}")
        dim = c.dim
        hidden = c.hidden_dim
        self._add(tensors, "token_embedding_table", "model.embed_tokens.weight", [c.vocab_size, dim])
        self._add(tensors, "rms_final_weight", "model.norm.weight", [dim])
        self._add(tensors, "wcls", "lm_head.weight", [c.vocab_size, dim])
        for layer in range(c.n_layers):
            prefix = f"model.layers.{layer}."
            self._add(tensors, "rms_att_weight", prefix + "input_layernorm.weight", [dim])
            self._add(tensors, "rms_ffn_weight", prefix + "post_attention_layernorm.weight", [dim])
            for projection in ("q", "k", "v", "o"):
                self._add(tensors, "w" + projection,
                          prefix + f"self_attn.{projection}_proj.weight", [dim, dim])
            self._add(tensors, "w1", prefix + "mlp.gate_proj.weight", [hidden, dim])
            self._add(tensors, "w2", prefix + "mlp.down_proj.weight", [dim, hidden])
            self._add(tensors, "w3", prefix + "mlp.up_proj.weight", [hidden, dim])

    def _add(self, tensors: dict[str, Tensor], group: str, name: str, shape: list[int]) -> None:
        if name not in tensors:
            raise ValueError(f"missing tensor {name}")
        tensor = tensors[name]
        if tensor.shape != shape:
            raise ValueError(f"{name}: expected shape {shape}, found {tensor.shape}")
        if group not in self.groups:
            self.groups[group] = []
        self.groups[group].append(tensor)


def read_layout(source, file_size: int, config: CoderConfig) -> Layout:
    return Layout(config, read_index(source, file_size))


def rope_tables(config: CoderConfig) -> tuple[bytes, bytes]:
    """Little-endian binary32 rows for split-half rotation with linear scaling."""
    c = config.geometry
    half = c.head_size // 2
    inv = [config.theta ** (-j / half) for j in range(half)]
    cosines = bytearray()
    sines = bytearray()
    for pos in range(c.seq_len):
        time = pos / config.factor
        for freq in inv:
            angle = time * freq
            cosines.extend(struct.pack("<f", math.cos(angle)))
            sines.extend(struct.pack("<f", math.sin(angle)))
    return bytes(cosines), bytes(sines)


class MemoryPlan:
    """The mapped file and device tensor payloads for one dense session.

    This is a count of logical bytes. It excludes driver overhead, the host
    allocator, recorded logit rows and any other processes on the device.
    """

    def __init__(self, config: CoderConfig, file_bytes: int) -> None:
        c = config.geometry
        self.file_bytes = file_bytes
        self.kv_per_position = 2 * c.n_layers * c.kv_dim * 4
        self.kv_bytes = self.kv_per_position * c.seq_len
        self.rope_bytes = 2 * (c.head_size // 2) * c.seq_len * 4
        # Residual, two work vectors, query, two FFN vectors, attention and logits.
        self.scratch_bytes = 4 * (4 * c.dim + 2 * c.hidden_dim + c.n_heads * c.seq_len + c.vocab_size)
        self.total_bytes = file_bytes + self.kv_bytes + self.rope_bytes + self.scratch_bytes

    def check(self, budget_bytes: Optional[int]) -> None:
        if budget_bytes is None:
            return
        if type(budget_bytes) is not int or budget_bytes <= 0:
            raise ValueError("budget_bytes must be a positive integer")
        if self.total_bytes > budget_bytes:
            raise MemoryError(
                f"model and tensors need {self.total_bytes} bytes, budget is {budget_bytes}"
            )


def plan_checkpoint(config_path: str, model_path: str, window: Optional[int] = None) -> tuple[Layout, MemoryPlan]:
    """Inspect and price a complete checkpoint before mapping or allocating."""
    config = load_config(config_path, window)
    with open(model_path, "rb") as src:
        src.seek(0, 2)
        size = src.tell()
        src.seek(0)
        layout = read_layout(src, size, config)
    return layout, MemoryPlan(config, size)
