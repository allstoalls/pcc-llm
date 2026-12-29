# DeepSeek V4.1 Flash 1214 on Metal

## Checkpoint

Use the complete single-file [ds41f-tq2 release](https://github.com/antirez/ds4/blob/f2593ef876c0bdbd4456b4fcf98004f261edec6b/docs/MODELS.md#deepseek-v41-flash)
on a local SSD. The tested file is `DeepSeek-V4.1-Flash-1214-TQ2-TQ2_5-layer.gguf`
(365,713,686,528 bytes, SHA-256
`a8ce7e7d6ab056009e96484cee428f2c68c8d871e47a31b7bbba447aff1947b4`).
The installer does not fetch weights. The older `ds4f-q2` download contains
a different model. Other V4.1 quantizations need their own kernels.

Follow the [installation instructions](../README.md#install) on an Apple
silicon Mac. The tested machine has 96 GiB of unified memory. Leave space for
the OS, applications, model buffers and filesystem cache. The 20 GiB expert
budget covers staging and resident expert slots. The dense weights alone use
another 9.37 GiB.

```sh
model="$HOME/Models/DeepSeek-V4.1-Flash-1214/DeepSeek-V4.1-Flash-1214-TQ2-TQ2_5-layer.gguf"
python -m examples.packed_model "$model" --prompt "What is 17 times 23?" --stats
```

Read `message.content` in the JSON output. The first call compiles a small
standalone driver with the installed `pcc1`. Subsequent calls reuse the driver
when the wheel, compiler and driver sources match. There is no dependency on
a ds4 or Strata installation for inference.

| Option | Behavior |
| --- | --- |
| `--prompt` | One user message with the non-thinking template. Greedy decoding stops at EOS or 256 new tokens. |
| `--tokens` | Raw IDs with no chat template. Defaults to one new token. |
| `--encode-only` | Return input IDs without starting Metal. |
| `--count` | Override the output limit. Input and output must fit the context. |
| `--context` | Maximum 4,096 tokens including output, also the default. |
| `--batch-size` | Prefill up to 1,024 positions at a time. The default is capped at the prompt length. |
| `--cache-gib` | Integer GiB for expert slots, from 1 to 48. The budget must fit every distinct expert in one layer of a batch. At the default batch limit this requires at least 4 GiB. |
| `--stats` | Report driver preparation, inference timings and expert hits and misses. Decode time excludes the first token's forward pass, which belongs to prefill. |

Support is experimental and limited to the 40-layer text model. Multimodal
input, speculative decoding, tool messages, thinking modes and longer
contexts are outside this path. A read failure invalidates the session.
The Python API accepts successive ID batches in one append-only session.

```python
from pathlib import Path

from pcc_llm.flash_metal import FlashSession
from pcc_llm.flash_tokenizer import FlashTokenizer
from pcc_llm.packs import open_pack

directory = Path.home() / "Models" / "DeepSeek-V4.1-Flash-1214"
model = directory / "DeepSeek-V4.1-Flash-1214-TQ2-TQ2_5-layer.gguf"
with open_pack(model) as pack, FlashSession(pack) as session:
    tokenizer = FlashTokenizer(pack.metadata)
    ids, timing = session.generate(tokenizer.chat("What is 17 times 23?"), 32)
    print(tokenizer.decode(ids))
```

## Execution

The Python host checks tensor geometry, applies JoyAI byte BPE, hashes Engram
rows, manages the expert cache and queues the Metal graph. A freestanding
PCC process owns Metal resources and issues concurrent SSD reads into shared
buffers. Like Muse it retains the buffers and pipelines between steps. Only
route IDs, slot assignments and final logits cross the pipe during decode.

The two Engram tables occupy 188.83 GiB on disk. Each input position reads
24 rows of 264 bytes from each table. Six experts per layer use mixed
TQ2/IQ2_XXS gate and up projections and TQ2_5/Q2_K down projections.
Each slot occupies 9,953,280 bytes. Routes to the same expert share a
weight decode across up to four positions. The GPU consumes one group
of slots while SSD reads fill disjoint slots for the next group. Results
are reduced in the original routing order.

The four residual streams use the previous sublayer's pre-mix. Attention
combines a causal 128-position window with shared compressed KV. An index
selects 512 compressed positions once the visible prefix exceeds that size.
The window includes extra rows for in-flight prefill queries. The first
member of an incomplete compression pair survives a batch boundary.

Implementation references include [ds4's trellis codebooks](https://github.com/antirez/ds4/blob/f2593ef876c0bdbd4456b4fcf98004f261edec6b/metal/trellis.h),
[Strata's expert cache](https://github.com/niko1221/strata/blob/233fe3b3d56092434d36943ce7128b102cda3534/engine/src/core/expert_cache.cpp)
and the [DeepSeek model definition](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/inference/model.py).
The trellis tables include the upstream notice in `pcc_llm/trellis.py`.

## Reproduce the comparison

Use an unmodified [ds4 checkout](https://github.com/antirez/ds4/tree/f2593ef876c0bdbd4456b4fcf98004f261edec6b)
with its own `ds4-bench` built for Metal. Run both commands from pcc-llm.
Use the same local checkpoint and text file. Each process starts with
an empty logical expert cache. Filesystem cache state can vary.

```sh
ds4="$HOME/ds4"
text="$ds4/speed-bench/promessi_sposi.txt"
results="$(mktemp -d)"
"$ds4/ds4-bench" --metal -m "$model" --ssd-streaming \
  --ssd-streaming-cache-experts 20GB --prompt-file "$text" \
  --ctx-start 256 --ctx-max 256 --ctx-alloc 4096 --gen-tokens 100 \
  --teacher-forced-decode --dump-frontier-logits-dir "$results" --show-output
python -m scripts.measure_flash "$model" "$text" \
  --reference "$results/frontier_000256.logits.json"
```

The benchmark consumes the first 256 raw IDs and feeds the next 100 IDs one
at a time. It times forward passes, including routing and SSD waits, separately
from driver preparation, model loading and tokenization. Both engines see
identical input even if their predictions differ. Use normal generation for
answer checks. A matching top token alone does not establish numerical parity.

## Local measurements

Apple M2 Max, 96 GiB, macOS 27.2.1 arm64, installed `python-cc` 0.1.8
wheel and its `pcc1`. Both engines used the same SSD and the full file above,
a 4,096-token session and a 20 GiB expert budget. Throughput is the median
of three fresh processes per engine, with all observations shown in order.
Memory is the largest `/usr/bin/time -l` reading for the native inference
process across those runs. These numbers exclude the pcc-llm Python
host and the compiler.

| Engine | Prefill tokens/s | Decode tokens/s | Peak footprint | Maximum RSS |
| --- | --- | --- | --- | --- |
| pcc-llm | **11.43** (11.27, 11.43, 11.61) | **5.11** (5.11, 4.39, 5.12) | 29.70 GiB | 29.28 GiB |
| ds4 f2593ef | **10.48** (11.58, 10.48, 9.47) | **4.07** (4.07, 3.89, 4.33) | 21.82 GiB | 29.91 GiB |

The native driver copies dense weights into shared Metal buffers. ds4
maps static weights from the file. Footprint and RSS account for file-backed
pages differently. The higher pcc-llm footprint matters even when its RSS
is lower. The original engine's initial baseline before the repeat series
was 8.49 and 3.70 tokens/s. Cache state was not reset between invocations.
The prefill ranges overlap.

At 256 positions both engines ranked token 13983 first. Across the full
129,280 logits, Pearson correlation was 0.99673 and mean absolute error
was 0.23768. These checks exercise reduced precision and sparse routing,
so bitwise agreement with the upstream engine is not expected.

A second check used 1,026 input positions to exercise both compression
ratios past the 512-entry index threshold. The first choice was 48120
in both engines and logit correlation was 0.99818. The 256- and 1,024-row
pcc-llm prefill schedules produced byte-identical frontier logits. This
single boundary check followed earlier reads of the same file and only
ran four continuation steps. It is excluded from the throughput medians.

Three short greedy, non-thinking prompts produced the same text as ds4.
They covered multiplication and the capital of Japan in Chinese, a Python
list comprehension and a division word problem. This small check does
not establish general answer quality.
