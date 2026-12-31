# DeepSeek V4.1 Flash 1214 on Metal

## Checkpoint

Use the complete single-file [ds41f-tq2 release](https://github.com/antirez/ds4/blob/18495dccf94a1f15c5e3442437dcfc01f1649859/docs/MODELS.md#deepseek-v41-flash)
on a local SSD. The tested file is `DeepSeek-V4.1-Flash-1214-TQ2-TQ2_5-layer.gguf`
(365,713,686,528 bytes, SHA-256
`a8ce7e7d6ab056009e96484cee428f2c68c8d871e47a31b7bbba447aff1947b4`).
The installer does not fetch weights. The older `ds4f-q2` download contains
a different model. Other V4.1 quantizations need their own kernels.

Follow the [installation instructions](../README.md#install) on an Apple
silicon Mac. The tested machine has 96 GiB of unified memory. Leave space for
the OS, applications, model buffers and filesystem cache. The expert budget
covers staging and resident expert slots. The dense weights alone use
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
| `--cache-gib` | Override automatic sizing with 1 to 48 GiB for expert slots. The budget must fit every distinct expert in one layer of a batch. At the default batch limit this requires at least 4 GiB. |
| `--hybrid` | Try NEON down projections alongside Metal on long prompts. Requires the Apple command line tools. |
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
The default path rounds FFN inputs to BF16 and stores their high words
in the shared gate and up workspace after the shared down projection.

### CPU and Metal cooperation

| Stage | CPU and SSD | Metal |
| --- | --- | --- |
| Embedding | Prepare the first Engram addresses while the worker processes the embedding command. | Expand the selected input embeddings. |
| Layers 1 through 12 | Hash and sort the next batch of Engram rows while the current command is in flight. | Finish routing the current batch. |
| Split prefill | Read only experts selected by the prefix. | Compute attention and routing for the remaining positions. |
| Single-token routing | Prepare or reuse four shared-expert dispatch records for this layer. | Finish the router before submitting the shared and selected projections. |
| Expert evaluation | Fill missing slots while the ready slots are in use. | Compute shared and routed projections and reduce in the original route order. |

The host prepares addresses without writing into buffers that Metal can
still read. A separate read phase fills those buffers after the previous
consumer finishes. A failed host plan drains the submitted command before
releasing its resources. The overlap windows depend on the route and tile
size. Short requests keep demand reads.

### Experimental hybrid prefill

Use `--hybrid` with `examples.packed_model` or `scripts.measure_flash`, or
pass `hybrid=True` to `FlashEngine` or `FlashSession`. If you supply a
runner, create it with `flash_runner(hybrid=True)`. The installed pcc1
builds the same freestanding driver. Apple Clang builds a small arm64
NEON library in the private runner directory for this mode. It uses the
same TQ2_5 centroids as Metal. The library is removed with the runner.
This mode and `fused_ffn` use different route formats and cannot be combined.

For tiles of at least 2,048 tokens, split each wave into strips of 16,
eight, four and one. Gate and up use eight positions for tails of five
to eight routes. Both packed widths feed one down projection dispatch.
The four- and one-route strips consume the normalized float32 values,
which already contain the same BF16 rounding as the packed input.
Only the final wave can assign work to the CPU. An expert used once
can send its entire 2,304 by 5,120 down projection to NEON. Metal still
computes gate, up and SwiGLU. It also handles every other expert.
Both devices use the same slots and write disjoint route outputs.
The original top-six reduction waits for both devices.

The scheduler initially allows one CPU job per 512 wide positions,
up to 24 per layer. It halves the assigned count for the next layer
if Metal was already done when the CPU returned, then increases the
limit one at a time. That hint is local to the current tile. The
benchmark reports completed CPU projections in `prefill_cpu_down` and
the number of late completion observations in `prefill_cpu_late`.
The latter includes scheduling overhead and does not measure GPU idle
time. Short tiles and single-token decode use the existing Metal graph.

### Experimental fused FFN

Set `fused_ffn=True` on `FlashEngine` or `FlashSession` to try the fused
feed-forward path. The default remains separate projections. Fusion
reduced dispatches and scratch space but did not improve full-model
throughput on the test machine.

For tiles of at least 2,048 tokens, FFN normalization writes BF16 high
words into retired query rows while keeping the float32 result for
routing. Even during split prefill the packed prefix ends before the
first unprocessed query. The shared expert and wide routed kernels
expand these high words to float32 without a second rounding step.

In this mode the CPU sends one 32-bit word per padded route. The upper
16 bits identify the resident expert slot, and the lower 16 bits identify
the route in the original top-six order. The unused slot 65,535 marks
padding. This removes a second slot lookup in both routed kernels.

The shared expert uses two mapped Q8 matrices, which can lie on opposite
sides of a large expert bank. On long tiles one dispatch binds both mappings,
reuses each input for the gate and up projections, rounds each reduction
to BF16 and applies SwiGLU. The down projection consumes this result
before the routed experts reuse its space. Short requests and decode keep
the separate gate and up projections with their original store boundaries.
At the default 4,096-token batch size, reusing these buffers saves 18 MiB
of reserved arena space.

### Unified memory budget

The automatic budget starts at 20 GiB. On a Mac with at least 96 GiB
of physical memory and normal memory pressure, the engine counts free,
inactive and speculative pages at startup. It reserves the session arena
and another 13 GiB for mapped weights, the host and system activity.
It can spend remaining space on the expert pool in 4 GiB increments,
up to 32 GiB. If the OS counters are unavailable, the default stays at
20 GiB. These counters are estimates. Check available memory before
launching multiple engines. Sessions within one engine share this pool.

Use `--stats` to see the selected `cache_gib`. Set `--cache-gib` to keep
the same budget across benchmark runs or to reserve more memory for other
programs. The pool size stays fixed for the lifetime of the engine.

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

Implementation references include [Apple's CPU and GPU synchronization example](https://developer.apple.com/documentation/metal/synchronizing-cpu-and-gpu-work),
[Strata's grouped expert kernels](https://github.com/niko1221/strata/blob/03bfd7fa6b43cb5cde8f060b01ffb526eda0d7b3/engine/metal/kernels/moe_mm.metal),
[AmaFloat's memory checks](https://github.com/AmaLS367/AmaFloat/blob/ad6324f32aac407c636982240b42fb7e19333e56/scripts/run_qwen4.py),
[ds4's cache planner](https://github.com/antirez/ds4/blob/18495dccf94a1f15c5e3442437dcfc01f1649859/ds4_ssd.c),
[vLLM Ascend's shared-expert scheduling](https://github.com/vllm-project/vllm-ascend/blob/89f84c60a38c940337f97bfd5e710e923476e3df/vllm_ascend/ops/fused_moe/fused_moe.py#L836-L857),
[ds4's trellis codebooks](https://github.com/antirez/ds4/blob/18495dccf94a1f15c5e3442437dcfc01f1649859/metal/trellis.h),
[ds4's Metal streaming implementation](https://github.com/antirez/ds4/blob/18495dccf94a1f15c5e3442437dcfc01f1649859/ds4_metal.m),
[Strata's prefetch scheduler](https://github.com/niko1221/strata/blob/03bfd7fa6b43cb5cde8f060b01ffb526eda0d7b3/engine/src/core/expert_source.cpp)
and the [DeepSeek model definition](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/inference/model.py).
The trellis tables include the upstream notice in `pcc_llm/trellis.py`.

## Reproduce the comparison

Use an unmodified [ds4 checkout](https://github.com/antirez/ds4/tree/18495dccf94a1f15c5e3442437dcfc01f1649859)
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
  --prefill 4096 --steps 100 --context 4608 --cache-gib 20 --reference "$results/frontier_004096.logits.json"
```

Repeat the Python command with `--hybrid` for CPU and Metal scheduling.
Use a separate run with `--fused-ffn` for fused projections. The JSON
field `fused_ffn` reports the fusion setting and `driver.cpu` identifies
the optional NEON library. Tiles below 2,048 tokens use the original
Metal projections in all three modes.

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

### Earlier hybrid validation on M2 Max

The 1462091 run on a 96 GiB M2 Max used the installed python-cc 0.1.8 pcc1 on macOS
27.2.1. The reference driver came from pcc-llm 12f913d. The hybrid
driver used the same GPU kernels and slot budget. The inputs were
4,096 prompt tokens and 100 teacher-forced steps, with 4,608 positions
allocated. Each run started a fresh process.

On this input the scheduler reduced the padded route count from
1,095,264 to 1,030,173. It assigned 830 down projections to NEON.
The GPU still computed the projections for every other route.
All 3,192 prefix reads were used. Both versions loaded 12,052 expert
slots in prefill and 3,178 in decode. CPU and GPU arithmetic matched
on 100 pairs of real experts sampled across the 40 layers.

All 101 full-vocabulary float32 digests matched the previous revision.
The ds4 18495dc prompt frontier ranked the same token first (80846),
with a logit correlation of 0.99802. Two interleaved 4,096-token
sessions matched isolated references for 15 and 16 positions, including
a step after resetting the other session. Short chat checks included
arithmetic, a capital city and a Python list comprehension. These checks
cover this checkpoint and device. Floating-point contraction and SIMD
reduction order can vary by GPU and compiler.

Concurrent CPU jobs interrupted the performance comparison. Hybrid mode
remains opt-in pending repeatable speed measurements. The earlier table
below covers a separate experiment.

### Earlier fused FFN measurements

Apple M2 Max, 96 GiB, macOS 27.2.1 arm64, installed `python-cc` 0.1.8
candidate wheel and its `pcc1`. Each engine consumed the same 4,096 input
tokens and 100 forced continuation tokens with 4,608 positions allocated,
a 20 GiB expert budget and a fresh process per run. The table aggregates
three measurements per engine. Rates use total tokens divided by total
phase time. Memory is the maximum of the three macOS `/usr/bin/time -l`
readings for the native process, excluding the Python host and compiler.

| Engine | Prefill tokens/s | Decode tokens/s | Peak footprint | Maximum RSS | Individual runs, prefill / decode |
| --- | ---: | ---: | ---: | ---: | --- |
| pcc-llm 640a44b | 27.72 | 3.12 | 21.52 GiB | 28.22 GiB | 25.05 / 3.40, 26.36 / 2.34, 32.93 / 4.15 |
| pcc-llm fused FFN | 27.01 | 2.02 | 21.50 GiB | 28.22 GiB | 25.57 / 1.54, 26.72 / 2.14, 28.97 / 2.72 |
| ds4 f2593ef | 52.71 | 3.07 | 22.09 GiB | 29.90 GiB | 52.33 / 2.71, 48.92 / 3.28, 57.60 / 3.30 |

Background load varied, and file caches were not flushed. A failed
decode experiment interrupted the first comparison. The last trial ran
ds4, 640a44b and the corrected candidate consecutively. The candidate
was slower in both phases in that trial too. The measurements do not
isolate the cause of the decode slowdown. The final choice of default
was made after these runs. Offline replay verified that the default and
opt-in modes emit the corresponding tested shaders and command bytes.

With fusion, Metal dispatches during prefill fell from 1,881 to 1,761 and route
uploads fell from 8,313,216 to 4,381,056 bytes. Both versions made
82 command round trips, excluding initialization. All 3,192 experts
loaded from prefix routes were used. Each version requested 12,052
expert slots (111.72 GiB) for prefill and 3,178 slots for decode.
The smaller uploads carry route metadata. SSD request sizes stayed the same.

A trial also fused single-token gate and up projections. Its prompt
frontier matched, but the highest-ranked token changed at two of the
100 forced continuation positions. The shipped implementation keeps
these projections separate during decode.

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

See [the earlier single-session measurements](https://github.com/allstoalls/pcc-llm/blob/640a44ba76b68628c150d9739776150778a95935/docs/flash.md#local-measurements)
for results under different background load.
