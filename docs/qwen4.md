# Qwen4-35B-A3B text generation

Use the two **AD-Q6_K** shards from
[AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF).
Run from a [pcc-llm checkout with the compiler installed](../README.md#install)
on an Apple silicon Mac. The only model inputs are the two GGUF files.
The files stay in place. You can quit the app that downloaded them.

## Run

With a single matching download in the default macOS Atomic Chat directory,
use the shortcut below. To use a different directory, replace `qwen4` with its
path, the first numbered shard or both shards in order. A directory with
multiple models requires an explicit first shard. A separate `mmproj.gguf`
belongs to vision and is skipped.

```sh
python -m examples.packed_model qwen4
python -m examples.packed_model qwen4 --prompt "What is 17 times 23? Reply with just the number." --stream --stats
```

The first command reads the directory and model metadata. The second
streams the answer on stdout and writes diagnostics to stderr. Omit
`--stream` to receive one JSON object with tokens and `message.content`.
Use `--encode-only` with a prompt or chat to inspect input tokens without
starting Metal. For a conversation supply all turns on stdin.

```sh
python -m examples.packed_model qwen4 --chat --count 64 <<'JSON'
{"messages":[{"role":"user","content":"What is 17 times 23?"},{"role":"assistant","content":"391"},{"role":"user","content":"Now subtract 91. Answer with digits only."}]}
JSON
```

- The text template accepts system, developer, user and assistant turns.
  Assistant history may include `reasoning_content`. The default reasoning
  effort is `off`. Set `--reasoning-effort low`, `high` or `xhigh` for a prompt,
  or use `reasoning_effort` in the chat object. Unknown templates are rejected.
- The limit is 8,192 tokens including the requested output. With no
  `--context` the cache starts at 2,048 positions and grows at planning
  time to fit the prompt and output budget. An explicit `--context` is a
  hard limit. `--count` defaults to 256 for text or 1 for raw `--tokens`.
  Decoding is greedy.
  Prompt tiles cover up to 256 positions by default. Use `--batch-size`
  to set a lower limit. Decoding advances one position per step.
  Use [media requests](media.md) for images with a matching vision
  projector. Tools and speculative decoding are unsupported.
- The command uses the installed `pcc1` driver. `--stats` reports
  `backend`, `driver`, separate load and execution times, `mapped_bytes`,
  `streamed_experts` and `expert_bytes`. Mapped size covers page-rounded
  file spans. `expert_bytes` counts completed expert read requests, including
  repeat reads satisfied by the OS cache. It excludes demand paging.
  `prefill_hits` includes repeated uses in one tile. `decode_hits` measures
  reuse between positions. A resident run bypasses the slot cache.

## Execution and memory

Python renders the chat template, encodes byte BPE, selects PLE rows and
schedules a local arm64 worker over a pipe. The worker executes pcc-llm
Metal kernels. There is no server, external inference library or CPU
fallback. The implementation uses the 40 main layers of `qwen4exp`.
Each sequence has its own convolution histories, Gated DeltaNet state,
KV cache and previous tokens for PLE hashing.

The first shard holds embeddings, four residual streams, 30 recurrent
layers, 10 attention layers, routed and shared experts and the output
head. For long requests the ten attention layers also map the indexer
weights. Each layer averages four consecutive raw keys, normalizes the
result and applies the first position's rotary embedding. Four query heads
score the completed blocks. The 512 highest scoring blocks participate in
attention along with any incomplete tail. Ties prefer earlier blocks.
Requests fitting 2,048 positions skip the indexer. The next-token predictor
in the checkpoint is optional and unused. The second shard is a 20.27 GiB PLE
table. Only 16 rows (2,176 bytes) are read per input position.

At startup the planner estimates available unified memory from macOS
page counters and reserves 4 GiB for other activity. It measures the actual
tensor spans, context state, per-position scratch and page alignment.
It chooses the largest tile that keeps the trunk mapped. The example
checkpoint maps 29.27 GiB even though the two files total 50.42 GiB.
The driver lets Metal access file-backed pages without locking them all
on the CPU. Resident here means that every expert has a persistent mapping.

If even one position would exceed the budget, the planner maps only the
dense weights (about 2.85 GiB) and uses the remaining space for expert
slots. Each slot fits the largest gate, up and down triple in this checkpoint.
The cache retains popular (layer, expert) pairs across tiles and decode
steps. It pins the selected experts until their projections finish.
Only misses issue reads. The planner reduces the tile size when necessary
to fit all distinct routes. Under memory pressure it stops before launch.

`--buffer-mib 4096` caps planned mappings and device buffers at 4 GiB.
It does not cap the Python process, Metal overhead or OS file cache.
Use `--stats` to check for `"streamed_experts": true`. The separate `--stream`
option only controls when text is displayed.

```sh
python -m examples.packed_model qwen4 --buffer-mib 4096 --prompt "What is 12 plus 5?" --stream --stats
```

## Local comparison

On a 96 GiB Apple silicon Mac, a fresh process per run used the same
AD-Q6_K shards, 141 prompt tokens, context 2,048 and greedy decoding.
The task extracted a warehouse record into JSON and calculated the stock.
All five runs returned the same 54-token answer including a stock of 400.
The original llama.cpp b13742 executable (52fa5cbd2) was a separate
comparison process. Its verbose prompt IDs matched PCC's input.
The installed python-cc 0.1.8 supplied pcc1. Token rates exclude driver
compilation and model setup. First-use mapping costs can fall inside
prefill. These are single runs under variable system load.

| Path | Prefill tokens/s | Decode tokens/s | Sampled peak tree RSS | Expert read requests |
| --- | ---: | ---: | ---: | ---: |
| d634e1e resident | 14.32 | 27.32 | 29.49 GiB | None |
| d634e1e SSD, 4 GiB limit | 8.33 | 7.12 | 3.09 GiB | 161.03 GiB |
| PCC resident | 89.29 | 33.00 | 0.31 GiB | None |
| PCC SSD, 4 GiB limit | 83.05 | 7.71 | 1.18 GiB | 48.65 GiB |
| llama.cpp | 494.92 | 49.15 | 30.32 GiB | Unmeasured |

**RSS misses Metal shared mappings.** With pageable mappings the resident
process still planned 29.46 GiB. Peak system wired memory above the starting
sample was 29.45 GiB for resident, 4.21 GiB for SSD and 30.03 GiB for
llama.cpp. That includes unrelated system activity. The SSD run used
310 slots and served 4,707 of 17,280 decode routes from cache.
The answer check covers this prompt only.

## Checks

The small Metal test compares routed Q6_K and shared Q8_0 projections
with scalar decoders. The optional full test needs space for the larger
memory plan and compares the two token sequences on a multi-turn prompt.
The long retrieval case uses a 253-token tile so four-token blocks cross
tile boundaries.

```sh
PCC_QWEN4_GGUF=qwen4 python -m pytest -o addopts= -q tests/local_model/test_qwen4_metal.py
```
