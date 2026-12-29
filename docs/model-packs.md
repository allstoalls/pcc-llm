# Local GGUF and Strata packs

This experimental path opens local files directly. Inference never fetches
weights, starts a server or falls back to the CPU. Run the examples from
a source checkout. Supply GGUF shards or raw Strata parts in order.

```sh
python -m examples.packed_model model.gguf
python -m examples.packed_model model-00001-of-00002.gguf model-00002-of-00002.gguf
python -m examples.packed_model model.strata.part-aa model.strata.part-ab
```

The default command reports storage and geometry without evaluating a
token. Python 3.14+ includes Zstandard. For Strata on Python 3.13 install
`pcc-llm[strata]`. The index reads GGUF v3 metadata and tensor directories,
or the Strata section table, compressed manifest and expert directory.
It checks offsets, lengths, overlap, split order and tensor geometry.
Strata verifies SHA-256 for the two index sections. Weight checksums and
whole-file integrity are outside this check. Keep the files unchanged
while open.

| Model | Real directory checked | Indexed tensors | Local execution implemented |
| --- | --- | ---: | --- |
| Meta Muse Glimmer 1.5 30B | GSQ-RCO IQ2_S GGUF | 731 | Byte BPE, text chat, resident Metal prefill and greedy decoding |
| DeepSeek-V4.1-Flash-1214 | GSQ-RCO IQ1_M, five GGUF shards | 1,042 | Expert matrix access, including the metadata-only first shard |
| DeepSeek-V4.1-Flash-1214 | ds4 TQ2 / TQ2_5 GGUF | 1,046 | Directory and expert spans only |
| Qwen3.8-Flash-Next | GSQ-RCO IQ2_XS, two GGUF shards | 1,224 | Expert matrix access |
| Qwen3.6-35B-A3B | Q8_0 GGUF | 733 | Routed and gated shared MLP |
| Ornith-1.5-35B-A3B | Q4_K_M GGUF | 753 | Routed and gated shared MLP |
| Inkling 2 Mini | SQ-10 Strata | 646 | Individual S_K and SF4 experts with SITU activation |
| Tencent Hy4-Flash | SQ-64 Strata | 1,433 | Trunk access and raw expert cache |
| Ling 3.2 Air | Split Strata | 873 | Trunk access and raw expert cache |
| Qwen4-35B-A3B | Compact and Compact-v3 Strata | 894 each | Trunk access and raw expert cache |
| Mistral 5 NemoChonk Nano | Compact Strata | 805 | Trunk access and raw expert cache |

Muse was checked with the complete text checkpoint. Other directory counts
come from metadata ranges. Strata counts cover trunk tensors only.
Expert keys use the MoE directory ordinal and expert ID. Model-specific
transforms, routing and attention must be implemented separately for each
family. Only Muse has a token loop here. See the [Strata client](strata.md) for
a model that requires the complete Strata runtime.

## DeepSeek V4.1 Flash 1214 storage

For [ds4's 1214 TQ2 file](https://github.com/antirez/ds4/blob/f2593ef876c0bdbd4456b4fcf98004f261edec6b/docs/MODELS.md#deepseek-v41-flash),
`examples.packed_model` separates 188.83 GiB of disk-backed Engram
embeddings, 142.38 GiB of routed experts and 9.37 GiB of other tensors.
These are indexed byte counts. Actual RAM use also depends on context,
graph buffers and the chosen expert cache. The storage reader recognizes
ds4 types 128 and 129 only for `deepseek41`. It can locate the packed
expert matrices without decoding them.

For text generation on a single Mac with less RAM than the main weights,
the separate upstream engine supports [SSD streaming](https://github.com/antirez/ds4/blob/f2593ef876c0bdbd4456b4fcf98004f261edec6b/docs/SSD_STREAMING.md#v41-flash-on-metal).
The smaller `ds4f-q2` download targets V4 Flash 0731. For V4.1 Flash 1214
the two-bit targets are `ds41f-tq2` and `ds41f-q2`.

To inspect an existing 1214 file from the repository root, pass its path to
the directory reader. It reads the tensor index without loading the full model.

```sh
python -m examples.packed_model /path/to/DeepSeek-V4.1-Flash-1214-TQ2-TQ2_5-layer.gguf
```

For generation, build [ds4](https://github.com/antirez/ds4) separately.
Run this command from the ds4 checkout on Apple silicon. The cache target
covers streamed experts and prefill staging. Allow additional memory for
other weights, the graph and the operating system.

```sh
./ds4 --metal -m /path/to/DeepSeek-V4.1-Flash-1214-TQ2-TQ2_5-layer.gguf \
  --ssd-streaming --ssd-streaming-cache-experts 16GB --ctx 4096 \
  --think-level 0 --temp 0 -n 96 -p "What is the capital of Japan?"
```

## Packed operations

`pcc_llm.packs.open_pack` owns the file handles for the context lifetime.
`read_row` returns one compressed row, including its scale for Q8_ROW.
`pcc_llm.quant.decode_row` decodes storage values before any model-specific
rotation. GGUF storage support includes F32, F16, BF16, Q2_0, Q4_0/1,
Q5_0/1, Q8_0, Q2_K through Q6_K, IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S,
IQ4_NL/XS and NVFP4. Strata has Q8_ROW, S1_5, S2_K through S6_K, S8_K
and an SF4 adapter. An indexed encoding without a decoder fails explicitly.
The IQ lookup data and upstream MIT notice live in `pcc_llm/iq_tables.py`.

`pcc_llm.experts.ExpertCache(pack, budget_bytes)` keeps host-side packed
expert bodies for a single sequence. Use `with cache.acquire(layer, expert)`
to pin a body or the three GGUF matrices. The resident byte budget excludes
one staged incoming expert, caller-held references and launch scratch.
A failed read leaves previous entries intact. The cache reports `used`,
`hits`, `misses` and `evictions`. Use `qwen_moe` for a normalized Qwen35MoE
MLP input, `routed_ffn` for GGUF SwiGLU with explicit expert coefficients,
or `inkling_expert` for a physical Inkling expert with unquantized activations.
Each call requires an explicit projection backend.

```sh
python -m pytest -n 0 -x tests/local_model/test_packs.py tests/local_model/test_quant.py tests/local_model/test_muse_text.py
python -m pytest -n 0 -x -m metal tests/gpu_hardware/test_packed_metal.py tests/gpu_hardware/test_muse_resident.py
```

Format and execution references include Strata's
[GGUF geometry](https://github.com/Niko1221/Strata/blob/73d4f4196c25a65e02f6b9ef25d354826ce55105/engine/include/strata/artifact/gguf_reader.hpp),
[expert cache](https://github.com/Niko1221/Strata/blob/73d4f4196c25a65e02f6b9ef25d354826ce55105/engine/include/strata/core/expert_cache.hpp),
[Inkling loop](https://github.com/Niko1221/Strata/blob/73d4f4196c25a65e02f6b9ef25d354826ce55105/engine/src/inkling2/inkling2_loop.cpp),
PMetal's [GGUF reader](https://github.com/Epistates/pmetal/blob/f89d86fea3bd60e18c9f0a1ff3b949c5342ddbb3/crates/pmetal-gguf/src/reader.rs)
and [K-quant decoder](https://github.com/Epistates/pmetal/blob/f89d86fea3bd60e18c9f0a1ff3b949c5342ddbb3/crates/pmetal-gguf/src/k_quant_dequant.rs),
and the [Muse graph in llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/models/muse-glimmer.cpp).
