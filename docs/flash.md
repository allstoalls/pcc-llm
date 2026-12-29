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
about 8.14 GiB of file-backed mappings plus the input embedding rows
read for the current batch.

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
| `--context` | Maximum 4,608 tokens including output, also the default. |
| `--stream` | Write the answer to stdout as tokens arrive. With `--stats`, write the timings to stderr. |
| `--batch-size` | Prefill up to 4,096 positions at a time. The default is capped at the prompt length. |
| `--cache-gib` | Integer GiB for expert slots, from 1 to 48. The budget must fit every distinct expert in one layer of a batch. At the default batch limit this requires at least 4 GiB. |
| `--stats` | Report driver preparation, inference timings and expert hits and misses. Decode time excludes the first token's forward pass, which belongs to prefill. |

Support is experimental and limited to the 40-layer text model. Multimodal
input, speculative decoding, tool messages, thinking modes and longer
contexts are outside this path. A read failure invalidates the session.
The Python API accepts successive ID batches in one session. Call
`session.reset()` between independent requests to clear text history and
reuse warm expert slots. This resets the visible context without erasing
the underlying buffers. Close the session to release the buffers.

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
24 rows of 264 bytes from each table and a single 10 KiB input embedding.
The device maps the other dense tensors read-only, warming their pages
asynchronously and waiting at first use. Each Metal buffer borrows a
contiguous run of file pages. If page locking is unavailable, the mapping
remains pageable. Six experts per layer use mixed
TQ2/IQ2_XXS gate and up projections and TQ2_5/Q2_K down projections.
Each slot occupies 9,953,280 bytes. A large tile groups up to 16 routes
to the same expert for gate and up and eight routes for paired down rows.
After shared expert evaluation, the gate and up buffers hold the high
words of the BF16-rounded input. The kernels expand these values back
to float32 and retain the original accumulation and routing order.

### SSD scheduling

Each layer returns six expert IDs per token before the host requests
any expert weights. The cache pins every selected slot until the GPU
finishes that layer. For large tiles, the host groups routes by slot
and ranks missing slots by the number of 16-route strips they serve.

At 2,048 positions or more, the shared FFN and resident experts can run
while the first group loads. The first two groups split the busiest 32
slots between them. The second also includes the next 64. Subsequent
groups cover the next 128 and the remainder. Each group reads into slots
disjoint from the work already submitted. A barrier protects each first
use. The GPU reduces contributions in the original top-six order.

The host bypasses the filesystem cache for these long tiles except for
the second group. Frequently reused weights can stay in the expert
cache. The second group includes weights that may be evicted before
decode but can still benefit from filesystem reuse. The OS controls how
long these pages stay cached. Tiles of at most 64 positions use direct
reads. Single-token decode splits each missing matrix into requests of
at most 2 MiB.

Engram rows are known from the input IDs alone. For long tiles, layer 0
reads the rows for layer 1. Layers 2 through 13 share the work of reading
rows for layer 14. Both tables use the same destination buffer.

In a large prompt, expert popularity combines the last
192 tokens with the full history of that tile. The prompt vote is capped
at the equivalent of 64 recent tokens. This lets the continuation change
which experts remain resident.

The four residual streams use the previous sublayer's pre-mix. Attention
combines a causal 128-position window with shared compressed KV. An index
selects 512 compressed positions once the visible prefix exceeds that size.
Eight SIMD groups share the radix search for the cutoff. A single group
then writes the selected positions in the original order, including ties.
The window includes extra rows for in-flight prefill queries. The first
member of an incomplete compression pair survives a batch boundary.
KV values are already BF16-rounded. Storing their high words halves
the space for the raw window and compressed cache. Disjoint phases reuse
activation storage, including in-place attention output per head.
At eight or more positions, four heads share each KV row. A single
decode step keeps separate groups per head for greater parallelism.

Implementation references include [ds4's trellis codebooks](https://github.com/antirez/ds4/blob/f2593ef876c0bdbd4456b4fcf98004f261edec6b/metal/trellis.h),
[ds4's Metal streaming implementation](https://github.com/antirez/ds4/blob/f2593ef876c0bdbd4456b4fcf98004f261edec6b/ds4_metal.m),
[Strata's prefetch scheduler](https://github.com/niko1221/strata/blob/233fe3b3d56092434d36943ce7128b102cda3534/engine/src/core/expert_source.cpp)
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
  --ctx-start 4096 --ctx-max 4096 --ctx-alloc 4608 --gen-tokens 100 \
  --teacher-forced-decode --dump-frontier-logits-dir "$results" --show-output
python -m scripts.measure_flash "$model" "$text" \
  --prefill 4096 --steps 100 --context 4608 --reference "$results/frontier_004096.logits.json"
```

The benchmark consumes the first 4,096 raw IDs and feeds the next 100 IDs one
at a time. It times forward passes, including routing and SSD waits, separately
from driver preparation, model loading and tokenization. Both engines see
identical input even if their predictions differ. Use normal generation for
answer checks. A matching top token alone does not establish numerical parity.

Add `--trace "$results/trace.json"` to the Python command to save each
top token ID and the SHA-256 of the corresponding float32 logits. This
records the prompt frontier and all 100 continuation positions. Compare
traces only for identical inputs. Digest calculation is outside the timed
intervals and can affect the pauses between steps.

The benchmark counts expert bytes in completed device commands. Divide
`prefill_expert_bytes` or `gen_expert_bytes` by 9,953,280 for complete slot
transfers. `prefill_loads` already reports this count for the prompt.
`prefill_overlapped_bytes` counts bytes submitted with independent GPU
work. It cannot tell how much read latency was hidden. The older speculative
counters `prefill_prefetched` and `prefill_prefetch_used` stay at zero when
every read follows the actual route. Filesystem caching affects physical
disk traffic.

## Local measurements

Apple M2 Max, 96 GiB, macOS 27.2.1 arm64, installed `python-cc` 0.1.8
candidate wheel and its `pcc1`. Each engine consumed the same 4,096 input
tokens and 100 forced continuation tokens with 4,608 positions allocated,
a 20 GiB expert budget and a fresh process per run. The prior version used
its original settings and code. The two runs per engine were interleaved
with development checks. File caches were not flushed. Rates use total
tokens divided by total phase time. Memory columns show the higher of
two readings from macOS `/usr/bin/time -l` for the native process. They
exclude the Python host and compiler. File-backed pages contribute
differently to footprint and RSS.

| Engine | Prefill tokens/s | Decode tokens/s | Peak footprint | Maximum RSS | Both runs, prefill / decode |
| --- | ---: | ---: | ---: | ---: | --- |
| pcc-llm 416eede | 44.44 | 4.38 | 21.52 GiB | 28.22 GiB | 43.82 / 4.25 and 45.07 / 4.52 |
| pcc-llm routed reads | 40.31 | 4.68 | 21.52 GiB | 28.22 GiB | 42.31 / 4.64 and 38.50 / 4.72 |
| ds4 f2593ef | 59.43 | 3.72 | 22.09 GiB | 29.91 GiB | 62.66 / 3.70 and 56.51 / 3.74 |

Decode improved 6.8% over 416eede and ran 25.8% faster than ds4. Prefill
slowed by 9.3% versus 416eede and trailed ds4 by 32.2%. For this prompt
and 100 steps, the two phases together took 123.0 seconds on average,
up from 115.0 seconds. The previous version could start reading entire
expert banks before the router finished. Waiting for confirmed routes
reduces unnecessary reads at the cost of that head start.

The new schedule transferred 12,052 experts during prefill, exactly the
number of distinct layer and expert pairs selected. The previous version
transferred 14,792, including 2,740 unused predictions. Requested expert
data fell from 137.12 to 111.72 GiB. Decode needed 3,178 loads in both
versions. A replay of the same routes with 100 variations of recent
access bonuses and history weights found no improvement in miss count
over the existing retention rule.

The pcc-llm versions produced identical float32 logit digests over
129,280 entries at all 101 positions. At the prompt frontier both
pcc-llm and ds4 ranked token 80846 first, with a logit correlation
of 0.99802. Only the pcc-llm versions were compared for bitwise
identity across the continuation.

A separate 4,096-token chat prompt asked for the remaining inventory
after selling 99 items from 43 boxes of 17 items each. Both pcc-llm versions
returned 632 and included the calculation despite a digits-only request.
All 15 logit digests matched. Greedy decode took 14 steps at 2.33 and
2.37 tokens/s respectively. Generation rates vary with the routed workload.

Three short greedy chat answers also matched ds4.
The questions covered multiplication and geography in Chinese, a Python
list comprehension and a division word problem. These regression checks
do not establish general quality. For the prior release's separate
short-request measurements see [the 7e8eefd measurements](https://github.com/allstoalls/pcc-llm/blob/7e8eefd6f932a0bcecea22ce3299b3ba13cac6f5/docs/flash.md#short-requests).
