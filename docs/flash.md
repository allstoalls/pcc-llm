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
Each slot occupies 9,953,280 bytes. Routes to the same expert share a
weight decode across up to four positions. The GPU consumes one group
of slots while SSD reads fill disjoint slots for the next group. Results
are reduced in the original routing order.

The host bypasses filesystem caching for tiles of at most 64 tokens.
During single-token decode it splits each missing matrix into reads of
at most 2 MiB. In a large prompt, expert popularity combines the last
192 tokens with the full history of that tile. The prompt vote is capped
at the equivalent of 64 recent tokens. This lets the continuation change
which experts remain resident.

The four residual streams use the previous sublayer's pre-mix. Attention
combines a causal 128-position window with shared compressed KV. An index
selects 512 compressed positions once the visible prefix exceeds that size.
The window includes extra rows for in-flight prefill queries. The first
member of an incomplete compression pair survives a batch boundary.
KV values are already BF16-rounded. Storing their high words halves
the space for the raw window and compressed cache. Disjoint phases reuse
activation storage, including in-place attention output per head.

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

## Local measurements

Apple M2 Max, 96 GiB, macOS 27.2.1 arm64, installed `python-cc` 0.1.8
candidate wheel and its `pcc1`. The table uses 4,096 raw prompt tokens,
100 teacher-forced steps, a 4,608-position allocation and 20 GiB of expert
slots. Both engines used the same full checkpoint on the internal SSD.
The prior version ran once in isolation with only its Python admission
limit raised from 4,096 to 4,608 to allow the continuation. Its kernels
and 1,024-token prefill batch were unchanged.

| Engine | Prefill tokens/s | Decode tokens/s | Peak footprint | Maximum RSS |
| --- | ---: | ---: | ---: | ---: |
| pcc-llm a046d53, capacity check adjusted | 18.29 | 4.38 | 30.34 GiB | 27.39 GiB |
| pcc-llm with mapped weights | 37.62 | 4.54 | 21.51 GiB | 28.22 GiB |
| ds4 f2593ef | 55.82 | 3.44 | 22.09 GiB | 29.92 GiB |

The new driver and ds4 each ran twice in fresh processes. Rates use total
tokens divided by total phase time. Individual prefill and decode rates
were 37.52 / 4.51 and 37.72 / 4.57 for pcc-llm, 57.47 / 3.38 and
54.26 / 3.51 for ds4. The two pcc-llm runs include a profiling run and
a separate validation with per-position digests. OS file caches were
not flushed. Decode improved, while ds4 still leads on long prefill.

Memory columns use the largest native process readings from macOS
`/usr/bin/time -l`. They exclude the Python controller and compiler.
File-backed pages are accounted for differently by the two metrics.
The lower footprint came with a 0.83 GiB increase in RSS over a046d53.
Expert misses fell from 35,023 to 12,052 in prefill and from 3,287
to 3,178 in decode. Cache parameters were tuned on these routing traces,
so results on other prompts can vary.

Both pcc-llm runs matched a046d53 across all 129,280 float32 logits
at the prompt frontier and after each of the 100 steps. At the prompt
frontier ds4 and pcc-llm ranked token 80846 first. Pearson correlation
between the two engines' logits was 0.99802. Only the pcc-llm versions
were compared for bitwise identity over the continuation.

### Short requests

A 36-token Chinese chat prompt asked for the product of 17 and 23 and
the capital of Japan. With one output token, the median elapsed time
from process launch to first output was 9.59 s for pcc-llm, 11.88 s for
a046d53 and 12.61 s for ds4. Each ran three times in rotating order,
using a 4,096-token allocation and the same 20 GiB budget. The pcc-llm
drivers were already compiled. All produced `17`. This includes startup
and JSON output for pcc-llm. A fresh driver build took about 30 s extra.

Full greedy answers to three short prompts matched ds4, covering the
Chinese question above, a Python list comprehension and a division word
problem. These are regression checks on specific prompts.

In a separate run with one loaded session, `reset()` between requests
and a 64-position prefill cap, the time from calling `generate` to the
first token callback was 9.84 s for that Chinese prompt, 3.26 s on
immediate repetition and 4.79 s when repeated after two other prompts.
All three answers matched. Those times exclude initial session setup.
A new process streaming the complete answer with `--stream` produced
its first byte at 11.66 s and finished at 16.10 s in one trial.
