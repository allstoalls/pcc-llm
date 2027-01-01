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
- The limit is 2,048 tokens including the requested output. `--count`
  defaults to 256 for text or 1 for raw `--tokens`. Decoding is greedy.
  Inputs are evaluated one token at a time. Images, tools, speculative
  decoding and sparse selection beyond 2,048 positions are unsupported.
- The command uses the installed `pcc1` driver. `--stats` reports
  `backend`, `driver`, separate load and execution times, `mapped_bytes`,
  `streamed_experts` and `expert_bytes`. Mapped size measures file spans.
  Process RSS also includes the working buffers and runtime.

## Execution and memory

Python renders the chat template, encodes byte BPE, selects PLE rows and
schedules a local arm64 worker over a pipe. The worker executes pcc-llm
Metal kernels. There is no server, external inference library or CPU
fallback. The implementation uses the 40 main layers of `qwen4exp`.
Each sequence has its own convolution histories, Gated DeltaNet state,
KV cache and previous tokens for PLE hashing.

The first shard holds embeddings, four residual streams, 30 recurrent
layers, 10 attention layers, routed and shared experts and the output
head. Up to the supported context limit, all causal attention blocks
fit in the model's selection budget. The next-token predictor in the
checkpoint is optional and unused. The second shard is a 20.27 GiB PLE
table. Only 16 rows (2,176 bytes) are read per input position.

At startup the planner estimates available unified memory from the macOS
page counters and reserves 4 GiB for other activity. With enough space it
maps about 29.27 GiB, including the expert matrices. With less space it
maps about 2.85 GiB of dense weights and stages only the eight experts
selected in each layer. The staging buffer is reused after each layer.
A repeated expert is read again on the next token. Under active memory
pressure the command asks
you to free memory before starting. `--buffer-mib 4096` sets a cap on planned
weight mappings and device buffers and selects the SSD path on this model.
It does not cap the RSS of the Python process or the operating system cache.
Use `--stats` to check for `"streamed_experts": true`. The separate `--stream`
option only controls when text is displayed.

```sh
python -m examples.packed_model qwen4 --buffer-mib 4096 --prompt "What is 12 plus 5?" --stream --stats
```

## Checks

The small Metal test compares routed Q6_K and shared Q8_0 projections
with scalar decoders. The optional full test needs space for the larger
memory plan and compares the two token sequences on a multi-turn prompt.

```sh
PCC_QWEN4_GGUF=qwen4 python -m pytest -o addopts= -q tests/local_model/test_qwen4_metal.py
```
