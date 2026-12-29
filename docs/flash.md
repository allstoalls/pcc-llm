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
contexts are outside this path. The Python API accepts successive ID
batches in one session. Direct construction creates a private engine.
Use `session.reset()` to start a new sequence with warm expert slots.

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

## Share one engine across conversations

`FlashEngine` loads the model once. Choose `max_sessions` when opening the
engine. Hold one session per active conversation and close it to release
its slot. The service must associate each handle with its authorized
caller. The Python API does not manage accounts or HTTP routing.

```python
from pcc_llm.flash_metal import FlashEngine

# Use model, open_pack and FlashTokenizer from the example above.
with open_pack(model) as pack, FlashEngine(pack, max_sessions=2) as engine:
    tok = FlashTokenizer(pack.metadata)
    with engine.session() as alice, engine.session() as bob:
        a = alice.append(tok.chat("What is 17 times 23?"))
        b = bob.append(tok.chat("Name the capital of Japan."))
        first = max(range(len(a)), key=a.__getitem__)
        if first != 1:  # EOS
            a = alice.append([first])
        bob.reset()  # Alice can continue from her own last position.
```

Each session has private token history, raw and compressed KV, index keys,
unfinished compression pairs and cumulative `session.stats`. The engine
shares the mapped weights, expert slots, Metal worker and scratch buffers.
At the default batch and context sizes, each additional session reserves
about 239 MiB of device storage. With `batch=64` this falls to about 82 MiB.
Smaller batches may require more expert reads for long prompts.

Different sessions can call `append` or `generate` from different threads.
The engine serializes one tile at a time. It releases the lock between
decode steps and before calling `on_token`. Simultaneous operations on the
same session and requests for a slot beyond capacity raise `RuntimeError`.
A callback exception releases the session lock. A device failure invalidates
all sessions because the shared weights may be partially loaded.

Reset and close discard the visible history. New sequences overwrite
rows before reading them. The underlying storage is reused without secure
erasure. Only share an engine within a trusted process. Close the engine
before closing its pack.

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

Only confirmed expert IDs trigger reads. For tiles of at least 2,048
positions divisible by eight, the host finishes KV and index updates,
then runs the first 128 queries through the router. On a cold layer it
stages up to 80 experts selected by this prefix while Metal processes
the remaining queries. When more than 80 experts appear, it leaves
alternate members of the busiest 16 for the following wave. Both parts
see the same causal positions as a single pass. Prefix slots remain
pinned until the full route is known.
The cache scores each position once, including repeated prefix hits.

The host groups routes by slot. With at least 12,288 ready routes after
padding, it can run the shared FFN and ready experts while loading all
remaining selected weights in one group. For less work, it distributes
the busiest slots across smaller groups. Each group writes disjoint
slots. A barrier protects each first use. The GPU reduces contributions
in the original top-six order. Within each large group, the gate and up
projections accumulate together as FP32 pairs. The down projection computes
its input offsets once and reuses them across nine weight blocks.

The host allows filesystem caching for prefix reads and for the second
group of the smaller waves in long tiles. The OS controls how long these
pages remain cached. Other long-tile transfers and tiles of at most 64
positions use direct reads. Single-token decode splits each missing
matrix into requests of at most 2 MiB.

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
work. It cannot tell how much read latency was hidden. The counter
`prefill_prefetched` includes experts requested from the confirmed prefix
before the rest of the route was available. `prefill_prefetch_used`
counts those verified against the full tile. Both are included in
`prefill_loads`. Filesystem caching affects physical disk traffic.

## Local measurements

Apple M2 Max, 96 GiB, macOS 27.2.1 arm64, installed `python-cc` 0.1.8
candidate wheel and its `pcc1`. Each engine consumed the same 4,096 input
tokens and 100 forced continuation tokens with 4,608 positions allocated,
a 20 GiB expert budget and a fresh process per run. The first pass ran
the new version, the previous version and ds4. The second reversed that
order. Background CPU load varied and file caches were not flushed.
Rates use total tokens divided by total phase time. The memory columns
show the larger of the two macOS `/usr/bin/time -l` readings for the
native process, excluding the Python host and compiler. File-backed
pages contribute differently to footprint and RSS.

| Engine | Prefill tokens/s | Decode tokens/s | Peak footprint | Maximum RSS | Both runs, prefill / decode |
| --- | ---: | ---: | ---: | ---: | --- |
| pcc-llm b3905fb | 29.72 | 4.45 | 21.52 GiB | 28.22 GiB | 30.29 / 4.30 and 29.17 / 4.60 |
| pcc-llm prefix routing | 29.62 | 4.43 | 21.52 GiB | 28.22 GiB | 29.89 / 4.64 and 29.36 / 4.25 |
| ds4 f2593ef | 52.41 | 3.30 | 22.09 GiB | 29.96 GiB | 50.92 / 3.14 and 54.00 / 3.48 |

Prefill and decode both changed by less than 0.4% from b3905fb. The
two runs do not establish a speedup. Combined phase time averaged
160.83 seconds versus 160.32 previously. Decode ran 34.3% faster than
ds4 and prefill ran 43.5% slower.

The number of host-to-device command round trips during prefill fell
from 202 to 82, excluding driver initialization. Of the 12,052 experts
read in prefill, 3,192 were read during the remaining queries. All 3,192
were used. Both pcc-llm versions requested 111.72 GiB of expert data for
prefill and loaded 3,178 experts in decode. The early reads moved work
off the wait for the complete route but left the projection arithmetic
and total transfer size largely unchanged.

The pcc-llm versions produced identical float32 logit digests over
129,280 entries at all 101 positions. At the prompt frontier both
pcc-llm and ds4 ranked token 80846 first, with a logit correlation
of 0.99802. Only the pcc-llm versions were compared for bitwise
identity across the continuation.

Two 4,096-token sessions shared one engine in a separate check. One
answered an inventory question and the other continued the benchmark
text. The two streams matched their independent runs at all 15 and 16
checked positions, including a continuation after resetting the other
session and starting a new prompt. The inventory answer was 632. As in
the independent run, the model included the calculation despite a
digits-only instruction. These checks cover specific prompts and do
not establish general answer quality.

See [the earlier single-session measurements](https://github.com/allstoalls/pcc-llm/blob/b3905fb802f1d519b3ddc13c2e1f352d4845af6c/docs/flash.md#local-measurements)
for results under different background load.
