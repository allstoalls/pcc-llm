# pcc-llm

Local inference for llama2.c, dense DeepSeek-Coder and Muse Glimmer 1.5 30B
with PCC Metal on Apple silicon. Use the [DeepSeek-Coder tokenizer](#deepseek-coder-text-and-chat)
offline, [inspect local packs and chat with Muse](#local-gguf-and-strata-packs)
or [connect to an external Strata engine](#use-an-external-strata-engine).

The in-process engine maps weights read-only, keeps the KV cache and
activations on the device, and reads back logits for greedy decoding. It
supports one sequence at a time. A prompt and output budget that exceed
the checkpoint's context window are refused before any position runs.

A new prompt runs only the positions whose keys and values the cache does not
already hold. A conversation turn that resends the earlier turns therefore
runs only its new tokens, and the logits equal those of a run from the first
position. `engine_counters` reports the sequences, prompt tokens, reused
tokens, generated tokens, device positions, logit rows and context refusals.
During prefill the engine computes the final normalization and vocabulary
projection only for the last prompt position. With `record_logits=True`
it reads back every executed row instead. The optional `cancel` callback
on `engine_prefill` is checked before each new position. Cancellation raises
`PrefillCancelled`. A retry can reuse positions that finished before the
interruption. The chat worker uses this check on client disconnect.

Decoding can be limited to a set of allowed tokens. `engine_grammar` compiles
a JSON schema for the engine's tokenizer, and `engine_decode_value` decodes
one value that the schema accepts and then ends the sequence. The supported
subset is listed in `pcc_llm/grammar.py`:

- objects whose properties are all required and appear in order;
- arrays;
- strings with an optional `maxLength`;
- integers with an optional range;
- booleans;
- string enums.

A schema outside the subset raises `ValueError`.

Every call can be replayed. For llama2.c, `engine_identity` reports the SHA-256 of the
checkpoint and tokenizer files and the engine revision, which changes
whenever a returned token could change. `engine_run` runs one greedy call,
optionally constrained by a schema, and returns a trace with the identity,
prompt, output budget, schema and returned tokens. `pcc_llm/trace.py` writes
a trace as one canonical line of JSON, and the trace id is the SHA-256 of
that line. `engine_replay` runs a trace again and returns the new trace. On
an engine with the same identity, the new trace equals the recorded one. An
engine with another identity raises `IdentityMismatch` before running
anything.

`pcc_llm/chat.py` holds the OpenAI-compatible chat completions protocol that
an engine process serves, without the HTTP server. It covers the
`/v1/models` body, with the window, output budget and identity, and the
request checks. A field or value that the engine cannot honor is refused,
never ignored. It also writes the streamed server-sent events, sending text
once its UTF-8 is complete, and the error bodies; a prompt and budget that do
not fit the window are `context_length_exceeded`. `pcc_llm/chat_engine.py`
runs a request on an engine: it refuses before sending anything, streams
token by token and stops when the caller cancels.

For structured output, set `response_format` in the streamed chat request.
For example, this field asks for one of two JSON strings.

```json
{"type":"json_schema","json_schema":{"name":"decision","strict":true,"schema":{"enum":["yes","no"]}}}
```

The schema always constrains the tokens. The chat endpoint accepts the
subset above with at most 8192 automaton states. An unsupported schema gives
HTTP 400 before prefill. A complete value ends with `stop`, including on
the last budgeted token. Treat `length` as an incomplete value. Explicit
`{"type":"text"}` and an omitted format both select ordinary greedy decoding.

The plan for later engine work is the
[engine plan](https://github.com/allstoalls/pcc/blob/main/docs/design/pcc-local-model-architecture.md#engine-plan)
in PCC's local-model design.

PCC owns the GPU compiler, device runtime, tensor storage and resource lifetime.
This package owns the model kernels, checkpoint layout, tokenizer, inference
state and numerical reference. The CPython reference is a test oracle. There
is no CPU fallback for a Metal launch.

## Inspect a checkpoint

Install with `python -m pip install pcc-llm` on Python 3.13 or later.
The checkpoint reader and tokenizer use the Python standard library.
This example reads a synthetic model without downloading weights.

```python
from pcc_llm.llama2c import Config, read_checkpoint, synthetic_checkpoint

data = synthetic_checkpoint(Config(8, 16, 1, 2, 1, 32, 8), seed=42)
config, weights = read_checkpoint(data)
print(config.dim, config.vocab_size)
```

## Inspect DeepSeek-Coder weights

The dense [DeepSeek-Coder 1.3B Instruct checkpoint](https://huggingface.co/deepseek-ai/deepseek-coder-1.3b-instruct/tree/e063262dac8366fc1f28a4da0ff3c50ea66259ca)
has a separate classifier and a single BF16 safetensors file. With the two
files staged locally, run this from the repository root. It needs only
Python's standard library and reads the header without reading any weights.

```sh
python -m examples.inspect_coder /path/to/config.json /path/to/model.safetensors 4096
```

For that revision the expected result is 24 layers, width 2048, 16 heads,
16384 positions and 219 tensors with 1,346,471,936 parameters. The reader
checks shapes, layer names and exact payload coverage against the file size.
It accepts nonempty BF16 tensors and a header up to 16 MiB. This structural
check does not authenticate the file contents. The optional last argument
sets the session window. Omit it to price the full context.

The estimate includes the mapped file, binary32 KV cache, rotary tables
and reusable work buffers. It excludes driver and host overhead, diagnostic
logit storage and other processes. These are calculated bytes for the
pinned config and file size, not measured residency.

| Positions | KV bytes | Total bytes |
| ---: | ---: | ---: |
| 4096 | 1,610,612,736 | 4,306,146,984 |
| 16384 | 6,442,450,944 | 9,145,063,080 |

`pcc_llm.coder_oracle.open_oracle(config_path, model_path, window)` is a
CPython context manager for numerical tests. It maps the weights read-only,
widens individual BF16 values on access and limits the cache and rotary
tables to the requested window. It uses split-half RoPE, linear position
scaling, the configured RMSNorm epsilon and the model's EOS token. Use
small checkpoints for the reference forward pass.

## DeepSeek-Coder text and chat

The supported tokenizer and template are the pinned
[DeepSeek-Coder 1.3B Instruct files](https://huggingface.co/deepseek-ai/deepseek-coder-1.3b-instruct/tree/e063262dac8366fc1f28a4da0ff3c50ea66259ca).
The first command below downloads and checks only `tokenizer.json` and
`tokenizer_config.json`. Existing files with a different hash cause an
error. The prompt inspector runs offline with the standard library.

```sh
export PCC_CODER_TOKENIZER="$HOME/.cache/pcc/models/deepseek-coder-1.3b-instruct"
python -m scripts.coder_tokenizer_files "$PCC_CODER_TOKENIZER"
echo '[{"role":"user","content":"Write a Python generator."}]' | \
  python -m examples.coder_prompt "$PCC_CODER_TOKENIZER"
```

`pcc_llm.coder_tokenizer.load_tokenizer(directory)` returns a byte-level
BPE tokenizer. `encode(text)` adds BOS, and `decode_text(ids)` combines
raw bytes before decoding UTF-8. The thirteen single-byte additions follow
the model's byte decoder even if a byte in isolation becomes U+FFFD.

`render_chat(messages)` and `encode_chat(messages)` follow the reference
template. Pass `add_generation_prompt=False` to omit the final response
header. System text replaces the default instruction. Assistant history
carries EOT. The package reads the default instruction from the pinned
file and never executes arbitrary template code.

The server and prompt inspector treat control markers quoted inside a
message as ordinary text. Only the template inserts control IDs. Accepted
turns can reuse tokenized spans through completed EOT boundaries. Cache
updates happen after prefill. Unsupported roles, named messages and tool
definitions are refused. Structured JSON output remains available.

Pass `tokenizer_dir=directory` to `CoderEngine` to enable `engine_tokenize`,
`engine_detokenize` and `chat_open`. The trace identity includes both
tokenizer files. In text mode the last projection computes 32,022 rows,
excluding the 234 unused checkpoint rows. Grammar masks use DeepSeek's
actual bytes. IDs 0, 1 and 2 are punctuation, including the JSON quote.

[The server entry point](examples/serve_coder.py) expects a directory with
both tokenizer files, `config.json` and `model.safetensors`, followed by the
window, memory limit in bytes and loopback port. Its model ID is
`deepseek-coder-1.3b-instruct`. It shares the [native gateway qualification
limits](#loopback-server) of the llama2.c server. The host test covers
gateway dispatch and the PCC lane simulator with synthetic weights.
Full-model Metal inference is pending.

### Tokenizer verification

The external reference is Hugging Face Transformers 4.57.3 with tokenizers
0.22.2. The comparison reads local files, requires no model weights and
uses no remote code. It checks 70 raw-text and marker cases, 20 dialogs
with and without a generation header, and 10 randomized batches of 100
texts each.

```sh
HF_HUB_OFFLINE=1 uv run --no-project --python 3.14 --with transformers==4.57.3 \
  --with tokenizers==0.22.2 --with jinja2 python -m scripts.verify_coder_tokenizer "$PCC_CODER_TOKENIZER"
```

For the following checks, put the PCC 13d74280 and gateway d817383 source
checkouts on `PYTHONPATH` and keep `PCC_CODER_TOKENIZER` set. The last command needs
the shared performance lock and a real Metal device.

```sh
uv run --no-project --with pytest --with pytest-xdist python -m pytest -x -m 'coder_files and not metal' tests/local_model
uv run --no-project --with pytest --with pytest-xdist python -m pytest -x -m 'metal and coder_files' tests/gpu_hardware/test_coder_chat.py
```

The code follows Strata's distinction between [literal text and control
boundaries](https://github.com/Niko1221/Strata/blob/73d4f4196c25a65e02f6b9ef25d354826ce55105/terminal/tools/strata_tokenizer.py#L387-L575)
and PMetal's [byte vocabulary for constrained decoding](https://github.com/Epistates/pmetal/blob/f89d86fea3bd60e18c9f0a1ff3b949c5342ddbb3/crates/pmetal-serve/src/vocab.rs).
[PMetal's final-position checks](https://github.com/Epistates/pmetal/blob/f89d86fea3bd60e18c9f0a1ff3b949c5342ddbb3/crates/pmetal-models/tests/last_position_logits.rs)
also exercise the distinction between a complete diagnostic output and
only the row needed by the sampler.

## DeepSeek-Coder token inference

`pcc_llm.coder_engine.CoderEngine(config_path, model_path, window, budget_bytes=...)`
checks the requested window and optional memory limit before mapping weights.
An insufficient budget raises `MemoryError`. Keep the files unchanged while
mapped and close the session when finished. Opening hashes both files for
replay identity. Changing the config, weights or window invalidates the trace.

Supply exact prompt IDs to `engine_run`, including the model's BOS if needed.
An EOS in an earlier turn stays in the prompt. Generated EOS stops decoding
and is excluded from returned tokens. Without a tokenizer directory the
engine accepts IDs directly and retains the full checkpoint vocabulary.

The [token example](examples/generate_coder.py) accepts a config path, weight
path, window, byte budget, maximum output tokens and one or more prompt IDs.
It prints a replayable JSON trace. For example, the following inputs start at
BOS and request up to eight generated tokens. Native qualification is pending.
For the example and BF16 checks, set `PYTHONPATH` to a source checkout of
[PCC 13d74280](https://github.com/allstoalls/pcc/tree/13d7428043c4f1911ad058b083fe659b940bf300).

```sh
out="$(mktemp -d)"
PCC_PACKAGE_SITE="$PWD" PCC_NO_AUTO_PCC1=1 uv run --no-project python -m pcc \
  --backend=self --gpu-backend=metal examples/generate_coder.py -o "$out/coder"
"$out/coder" /path/to/config.json /path/to/model.safetensors 4096 5000000000 8 32013
```

The first test command uses PCC's Python lane simulator from its test tree and
checks Metal source generation. It compares the actual kernel sequence on
a small checkpoint to the independent LANES oracle. The second requires
Apple silicon, Metal and the shared performance lock. It verifies native
prefill, decoding, a changed prompt suffix and every recorded logit byte.

```sh
uv run --no-project --with pytest --with pytest-xdist python -m pytest -x -m 'not metal and not coder_files' tests/local_model/test_safetensors.py tests/local_model/test_deepseek_coder.py tests/local_model/test_coder_engine.py
uv run --no-project --with pytest --with pytest-xdist python -m pytest -x -m 'metal and bf16' tests/gpu_hardware/test_coder_weights.py
```

### Architecture references

The prompt and decode paths share KV state, following Strata's
[Metal prompt chain](https://github.com/Niko1221/Strata/blob/73d4f4196c25a65e02f6b9ef25d354826ce55105/engine/metal/src/engine/prompt_chain.inc)
and [window execution](https://github.com/Niko1221/Strata/blob/73d4f4196c25a65e02f6b9ef25d354826ce55105/engine/metal/src/engine/window.cpp#L3731-L3776).
Here each position commits separately. The memory check follows the
[resident pack calculation](https://github.com/Niko1221/Strata/blob/73d4f4196c25a65e02f6b9ef25d354826ce55105/engine/metal/src/engine/arena_budget.h#L135-L142)
with an explicit byte cap. These choices do not imply Strata pack support,
expert streaming or speculative decoding.

## Run a llama2.c model

The engine and numerical oracle require PCC with GPU support. Use
[PCC revision 0dba50e0f](https://github.com/allstoalls/pcc/tree/0dba50e0f9b7f049c4be80819af1400023f48285)
for this release. The optional `compiler` extra requires `python-cc>=0.1.8`.
While PyPI only provides 0.1.7, use the source checkout below.

```sh
git clone https://github.com/allstoalls/pcc.git
git -C pcc checkout 0dba50e0f9b7f049c4be80819af1400023f48285
git clone https://github.com/allstoalls/pcc-llm.git
cd pcc-llm
```


Run the following commands on Apple silicon
with uv and a Metal device. The fetch step verifies the two pinned files and
stores them outside the repository.

```sh
export PYTHONPATH="$(cd ../pcc && pwd)"
export PCC_LLAMA2C_MODELS="${PCC_LLAMA2C_MODELS:-$HOME/.cache/pcc/models/llama2c}"
uv run --no-project python scripts/llama2c_models.py
out="$(mktemp -d)"
PCC_NO_AUTO_PCC1=1 uv run --no-project python -m pcc --backend=self \
  --gpu-backend=metal examples/generate.py -o "$out/generate"
"$out/generate" "$PCC_LLAMA2C_MODELS/stories15M.bin" \
  "$PCC_LLAMA2C_MODELS/tokenizer.bin" "Once upon a time"
```

For a consumer outside this checkout, install the package into a PCC package
site or set `PCC_PACKAGE_SITE` to the directory containing `pcc_llm/` at compile
time. Import the engine with `from pcc_llm import engine`. The old
`pcc.local_model` import has been retired. The [example](examples/generate.py)
uses the in-process API. No HTTP server or GUI is required.

## Loopback server

`examples/serve.py` is the engine process entry point. It takes a model id,
checkpoint path, tokenizer path and port, and binds only to `127.0.0.1`.
The optional `pcc_llm.chat_server` module imports
[pcc-gateway](https://github.com/allstoalls/pcc-gateway). The reader,
tokenizer and in-process engine have no gateway dependency.

One OS thread opens, uses and closes the engine. `GET /v1/models` reads its
startup snapshot. `POST /v1/chat/completions` waits for acceptance before
sending HTTP 200. The producer waits for the reader after each SSE chunk.
A concurrent completion gets HTTP 503 with `engine_busy`, and a disconnect
cancels the sequence. A failed device leaves the service unavailable.

The host loopback test uses CPython sockets, the gateway's HTTP/1 connection
and a test engine with fixed logits. Run it with the PCC sources above and
a gateway checkout on the Python path. The host tests used gateway
[d817383](https://github.com/allstoalls/pcc-gateway/tree/d8173835af73815549343497a9e3000e329672fb).

```sh
export PYTHONPATH="$PYTHONPATH:$(cd ../pcc-gateway && pwd)"
uv run --no-project --with pytest --with pytest-xdist python -m pytest -x -m gateway tests/local_model
```

**Native server qualification is pending.** The in-process compiler pin
predates [PCC's support for waiting inside a generator](https://github.com/allstoalls/pcc/commit/f32f8d904).
The gateway at d817383 also uses plain `next()` on a dynamic response
iterator. Its consumer needs the resumable `virtual_thread.call(next, iterator)`
boundary for a generator that waits. Keep these dependencies separate from
the in-process gate until a pair passes the following test.

Run the native test under the shared PCC performance lock on an Apple
silicon host with Metal. It compiles the external entry point with host
pcc0, serves a synthetic checkpoint on one carrier, checks an overflow,
a second client during a stream, cancellation and retry, compares the
response with the LANES oracle, and requires a clean stop on SIGTERM.

```sh
uv run --no-project --with pytest --with pytest-xdist python -m pytest -x -m 'metal and gateway' tests/gpu_hardware/test_local_model_server.py
```

## Local GGUF and Strata packs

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
family. Only Muse has a token loop here. Use the external route below for
a model that requires the complete Strata runtime.

### Muse Glimmer 1.5 30B text chat

The explicit download command below fetches the complete 52-layer text
checkpoint used for the local checks, including the tokenizer and template.
It does not fetch a vision adapter or speculative drafter. The 11,805,729,024
byte file comes from [ISTA-DASLab revision 910b6e20](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/tree/910b6e20c9764098ef08b708df2e2be98a3c8394).
The downloader resumes verified ranges and checks the full SHA-256 before
publishing a local file. It refuses to replace a mismatched existing file.

```sh
python -m scripts.muse_model
python -m scripts.muse_model --verify-only
model="$HOME/Models/Muse-Glimmer-1.5-30B/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf"
python -m examples.packed_model "$model" --prompt "What is the capital of Japan?" --count 256 --stats
python -m scripts.check_muse_answers "$model"
```

The pinned SHA-256 is `fe871ecf9420538c62023caaa024f77c023e8df0509a75ae6e57b7282d2281d0`.
For another local Muse GGUF, chat requires the embedded Llama 4 byte
vocabulary, merges and [Meta's 1.5 chat template](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/chat_template.jinja).
The source checkout provides these commands.

```sh
python -m examples.packed_model model.gguf --prompt "Explain a circular buffer" --encode-only
python -m examples.packed_model model.gguf --prompt "Explain a circular buffer" --count 512
echo '{"messages":[{"role":"system","content":"Be concise."},{"role":"user","content":"Hello"}],"reasoning_effort":"low"}' | python -m examples.packed_model model.gguf --chat --count 256
python -m examples.packed_model model.gguf --tokens 200000 42 --count 1
```

`--encode-only` works without Metal. The chat JSON accepts `messages`,
`tools`, `reasoning_effort`, `current_date`, `cutoff_date`,
`deferred_render_mode` and `response_format`. The date defaults to the local
date. Set it explicitly to reproduce a prompt. The effort options are
`low`, `medium`, `high` and the template default `xhigh`. Tool descriptions,
namespace deferral, calls, results and JSON schema instructions are rendered
into the prompt. The command never executes a tool. Schema guidance here
does not constrain individual token choices. Media inputs are refused.

The response separates user-visible text, commentary and completed tool
calls. A budget that expires before the public answer can return empty
content with `finish_reason` set to `length`. Increase `--count` in that case.
Chat defaults to 256 new tokens. The raw token mode defaults to one.
Decoding is greedy. EOM separates messages, while EOT and EOS end a turn.

### Resident Metal execution

For generation, put a PCC checkout with the freestanding Metal device
runtime on `PYTHONPATH`. The full checkpoint used PCC `65eb6c959`, CPython
3.15.3 and Apple silicon. The Python host indexes the file, handles text
and controls the session. The PCC self backend builds one arm64 executable
with a private command pipe and the native Metal runtime. The executable
maps the open GGUF file and keeps packed weights, activations and KV
state accessible to the device throughout the session. It builds a
shared pipeline for general operations and a dedicated pipeline for
eligible fused residuals. For each projection format in the pack,
Metal function constants select the decoder at setup. Only body
projections with a batch limit above one
also need a multi-position pipeline. The output head always uses the
single-position pipeline. Pipeline compilation adds startup work.
Embedding lookup, RMS norms, Q/K rotation on local layers, global attention
without rotation, grouped-query attention, gating, residuals, SwiGLU, logit
softcap and greedy selection all execute in Metal. Prefill skips the output
head except at the last prompt position. The host can request logits for
tests. Each command buffer holds up to 128 dispatches. The driver
commits up to eight buffers in order on one Metal queue before waiting
for completion. Encoding can proceed while earlier GPU work runs. The
driver drains every committed buffer, including on a later encoding
failure. A failed command closes the session without returning the
chunk's result.

#### Prompt batches and session memory

The default prefill chunk covers up to eight consecutive positions of
one sequence. Set `--batch-size` from 1 to 64. The vector path reuses
a decoded weight across up to four positions. For aligned Q2_0, Q2_K,
Q3_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S projections, each lane
unpacks eight adjacent coefficients at a time. FP16 KV sessions also
use this layout for aligned IQ1_S, IQ1_M, Q4_K and IQ4_XS body projections.
For a multiple of eight rows, each 32-lane SIMD group processes two
adjacent output rows. During vector prefill the group applies both rows
to four positions. This reuses each activation across rows and each
unpacked weight across positions.
A partial tile points unused columns at a valid input and stores only
live outputs. Decode keeps two rows and one position. Other shapes use
one row per SIMD group. Other supported formats use the scalar decoder.

For paired single-position IQ2 and IQ3 projections, 128 threads load a
1 to 8 KiB codebook in aligned 16-byte vectors. All eight output rows
in the threadgroup use the same copy. Each lane looks up two adjacent
256-value blocks for both rows before consuming their dot products.
An odd last block is decoded alone. This reuses the matrix scratch
without growing the session arena. FP32 KV retains the original reduction
order, including scalar IQ1 and 4-bit projections.

With `--kv-dtype f16 --batch-size 64`, a full chunk uses Metal SIMD-group
matrix multiplication for eligible body projections. This covers the
eight formats above plus IQ1_S, IQ1_M, Q4_K and IQ4_XS. Each threadgroup
unpacks a 32 by 32 weight panel into contiguous 8 by 8 tiles. Four SIMD
groups reuse the panel for 16 positions each, accumulating in float32.
The same 8 KiB of threadgroup memory stages the result for gate, SwiGLU
or cache writes. The mapped GGUF remains unchanged. No second set of
resident weights is needed.

The matrix path requires aligned input and weight addresses, a multiple
of 256 input columns and a multiple of 32 output rows. The plan reports
the count as `matrix_projections`. Shorter batches, the vocabulary head,
single-token decode and FP32 KV use the vector or scalar path. Matrix
multiplication changes the order of additions. Use FP32 KV when
comparing against the original reduction order.

For FP16 KV decode on 128-channel heads with at least 512 visible keys
and an aligned destination, 16 SIMD groups split a head's history.
Each group walks every sixteenth position in the ring. Each lane reads
four contiguous key and value components. The kernel prepares four
positions at a time, wrapping each address independently. It then
updates the running softmax in the original stripe order. A scalar loop
handles the last one to three positions. The groups keep separate
float32 running maxima, softmax masses and weighted sums. After one
threadgroup barrier, the first group rescales the partial results to the
same maximum, adds them and normalizes once. This uses one dispatch per
head grid with no separate merge buffer. The order of additions changes.

Batched prefill, shorter histories and FP32 KV use the original attention
kernel for a 128-channel head. Four SIMD groups cooperate. Each group
computes scores for every fourth visible key, storing up to 256 scores
in threadgroup memory. A 32-lane prefix maximum reproduces the running
maximum for each position. The value and denominator updates still run
in time order. Each lane reads its four key components in a single
vector. Values keep their channel order. Other head sizes keep the
serial implementation. Attention sees only positions up to the current
query. A local ring retains up to the window length plus
the batch size minus one, capped by the context. This protects old keys
during a wrap even if the batch exceeds the window.

Paired Q8_0 key and value projections share the input activation. The
key still goes through head normalization and optional rotation. The
value goes directly into its cache slot. One fused pass applies the
post-branch RMS norm, adds the residual and prepares the next sublayer's
normalized input when both norm weights are float32. These fusions use
two file offsets in an existing mapping window. Separate passes handle
other formats or a span larger than the existing overlap.

For fused residual widths from 256 through 6,656, eight SIMD groups
stage the row in threadgroup memory and share the elementwise work.
The first group performs both reductions in the same order as the
single-group path. The full model uses 26,628 bytes of threadgroup
storage per such group of 256 threads. Other widths retain the original
single-group implementation.

The attention output gate and SwiGLU consume prior results in place. A
large vocabulary uses a striped maximum followed by a reduction of the
winners. Equal logits select the smallest token ID. In the pinned 52-layer
pack, 103 norm pairs and 52 key/value pairs reduce each decode step from
786 dispatches in seven command buffers to 631 in five. A prefill chunk
without the output head uses 627 dispatches.

```sh
python -m examples.packed_model model.gguf --context 4096 --batch-size 8 --kv-dtype f16
python -m examples.packed_model model.gguf --prompt "Hello" --count 64 --batch-size 8 --buffer-mib 512 --stats
```

A context with no prompt prints the plan without opening Metal. `--stats`
adds the plan, dispatch counters, last request times and memory readings.
Prefill counts new prompt positions through the first choice. Decode counts
subsequent positions, including control tokens. A fully reused prefix or
a single choice has no rate for the skipped phase. Timing excludes model
setup and tokenization. The native process samples Metal
`currentAllocatedSize` after setup and each completed command buffer.
The observed maximum includes the file-backed weight buffers. Host and
driver peak RSS come from Darwin getrusage. The readings overlap and
must not be added. Neither process RSS alone represents unified GPU
memory. The buffer budget
covers the GPU arena and IQ codebooks. It excludes the file mapping, host
tokenizer, compiler, pipeline and driver memory. Check `mapped_file_bytes`
separately. A budget refusal happens before the device session starts.
`--kv-dtype f32` is the default. The opt-in `f16` cache halves KV storage
and retains float32 accumulation. It can change generated tokens.

For the indexed GSQ-RCO IQ2_S 30B file, these are planned allocations at
4,096 positions, in bytes. The arena includes 100 bytes of padding to
align the KV cache to 128 bytes. Larger batches use more transient storage.

| Batch | KV precision | Scratch | KV | Arena and codebooks |
| ---: | --- | ---: | ---: | ---: |
| 1 | f32 | 149,504 | 272,629,760 | 273,638,528 |
| 8 | f32 | 1,196,032 | 273,188,864 | 275,244,160 |
| 8 | f16 | 1,196,032 | 136,594,432 | 138,649,728 |

Use the installed package from Python to reuse a conversation prefix.

```python
from tempfile import TemporaryDirectory

from pcc_llm.muse_chat import MuseChat
from pcc_llm.muse_metal import MetalMuse, build_muse_runner
from pcc_llm.packs import open_pack

with open_pack("model.gguf") as pack, TemporaryDirectory() as work:
    chat = MuseChat(pack.metadata)
    runner = build_muse_runner(work)
    with MetalMuse(pack, runner, context=4096) as model:
        messages = [{"role": "user", "content": "Explain a circular buffer."}]
        reply = chat.complete(model, messages, 512, reasoning_effort="low")
        print(reply["message"])
```

`model.generate` reuses an exact retained token prefix. Divergence starts
at position zero so an overwritten local window is never read as history.
Budget and token validation precede dispatch. Cancelling an in-flight device
request closes the session. A device failure raises an error.

The 52-layer GSQ-RCO IQ2_S directory passed shape, encoding and dispatch
planning checks, including all 731 tensors. Its tokenizer matched the
official 200,000 base and 2,048 special tokens and 439,802 ordered merges.
The 100 offline comparisons below cover raw text and chat. The device tests
use a random mixed-quantization model for numerical checks and a separate
fixed transition model for two turns with real text metadata. They do not
establish full-weight 30B quality, speed or memory use. Supply the local
`tokenizer.json` and `chat_template.jinja` from Meta revision `4bc2b405`
for the first command. Neither command fetches a checkpoint.

```sh
uv run --no-project --python 3.14 --with transformers==5.27.1 --with tokenizers==0.23.3 --with jinja2 python -m scripts.verify_muse model.gguf /path/to/meta-files
python -m scripts.verify_muse_metal model.gguf
```

#### Complete checkpoint validation

On an M2 Max with 96 GiB of unified memory, the full IQ2_S checkpoint
passed the four strict text checks in `scripts.check_muse_answers` with
greedy decoding and low reasoning effort. They cover multiplication, a
factual answer, extraction into a JSON object and a Python expression.
The checker compares syntax trees without executing generated code. This
is a small smoke test. It does not estimate performance on a broad task set.

For a separate 100-position teacher-forced passage with English, Chinese
and Python, all 100 Metal greedy choices matched the independent NumPy
reference. Maximum absolute error across 20,204,800 logits was 0.000156
rounded up. Model agreement with the actual next passage token was 63/100
at rank one and 86/100 in the top five. Reference agreement measures the
implementation. Next-token prediction depends on the selected passage.

The following commands reproduce the numerical check with the pinned
model. `scripts.verify_muse_sequence` streams one reference row at a time.
It checks the entire vocabulary, the GPU choice against the returned
logits and the GPU choice against the reference. Each row also reports
`logits_sha256` over the device scores in vocabulary order as little-endian
float32. Compare these digests on the same device and input sequence to
detect even changes that leave the greedy choice unchanged.

```sh
uv run --no-project --python 3.14 --with gguf==0.19.0 --with numpy python -m scripts.muse_reference "$model" muse.bin --passage
python -m scripts.verify_muse_sequence "$model" muse.bin --last-target 1289 --atol 0.001
```

#### Earlier 32-token baseline at 91a0161

On the same M2 Max, three revisions ran a 32-token prompt with PCC
`65eb6c959`, context 512, batch size 16, float32 KV and greedy decoding.
Each process warmed up once. The first three ran in table order with two
timed trials each. Three fresh processes ran in reverse order with three
trials each. Rates use the median of five durations per phase and revision.
The first choice and all 20 following choices matched across trials.

| Version | Prefill (tokens/s) | Decode (tokens/s) | Effective projection GB/s | Peak observed Metal (GiB) | Driver peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [adbf6fc](https://github.com/allstoalls/pcc-llm/commit/adbf6fc7efa92a1951fcfb59e981d50a63367a8a) | 19.15 | 6.27 | 57.02 | 11.0494 | 19.59 |
| [eaed5ff](https://github.com/allstoalls/pcc-llm/commit/eaed5ff42f61959f328453d2c839ae8ea5478971) | 20.16 | 9.87 | 89.82 | 11.0494 | 19.33 |
| [91a0161](https://github.com/allstoalls/pcc-llm/commit/91a01619b998128b1fdc1b66ccf5dd2f266b163c) | 29.91 | 11.37 | 103.46 | 11.0494 | 19.64 |

The plan's `decode_projection_bytes` counts the packed matrices read for
one decode including the output head. It excludes embedding lookup, norms,
KV traffic and gaps between tensors. The benchmark reports
`effective_projection_gb_per_second` as 9,097,324,288 bytes times
decode tokens/s divided by 1e9 for this checkpoint. This is a measure of
useful work per second. Actual DRAM bandwidth depends on caching and
other traffic and requires hardware counters.

Use the first 32 IDs from the passage. Change `--repeats` to 3 for the
last three processes. These are local warmed rates for one sequence.

```sh
python -m scripts.measure_muse "$model" --context 512 --batch-size 16 --kv-dtype f32 \
  --steps 20 --repeats 2 --tokens 200000 954 7963 323 11698 373 13796 26 589 1660 5305 55390 583 220 30 24 \
  220 31 24 220 33 24 220 35 341 220 825 335 29933 32057 13940 89380
```

All 100 sequential vocabulary digests matched `eaed5ff`. The following
100 short prefix cases also matched that revision's sequential digests
both at the prompt boundary and after the next forced token.

For short prompts, keep the full reference passage and limit the
prefix length. Each case includes the first decode after the split
prompt when the reference has another row. Compare the two row digests
to positions `length - 1` and `length` in the sequential report. The limit
does not truncate the reference or remove the next decode target.

```sh
python -m scripts.verify_muse_batch "$model" muse.bin --batch-size 16 --max-prefix 32 --cases 100 --atol 0.001
```

#### Metal attention and chat throughput

The complete 52-layer IQ2_S model ran on the same M2 Max with float32
KV, batch size 16 and greedy decoding. Each chat started at position
zero after a separate warmup. The 203-token Python repair question ran
three times per revision. A 4,096-token lookup and code generation
question crossed the 2,048-token sliding window and ran once per
revision. Counts include control tokens. The rates use total positions
divided by total phase time. A passing interval has 20 consecutive
decode steps above 10 tokens/s on average.

| Prompt tokens | Engine | Prefill tokens/s | Decode tokens/s | Passing intervals | Peak observed Metal GiB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 203 | 91a0161 | 22.62 | 8.44 | 0/15 | 11.0494 |
| 203 | Tiled attention | 22.40 | 8.81 | 0/15 | 11.0494 |
| 4096 | 91a0161 | 21.72 | 3.60 | 0/5 | 11.2663 |
| 4096 | Tiled attention | 22.16 | 8.07 | 0/5 | 11.2663 |

Both revision pairs produced identical token sequences. These are local
measurements. Compare revisions within the same run since machine load
and power conditions can move the absolute rates.

#### Comparing real chat turns

Supply a chat request with an explicit date, a fixed reasoning effort and
the same messages to every run. The benchmark warms a short prefix, resets
state, measures through natural stop or the generation limit and disables
prefix reuse. It returns the public answer, a digest of all generated IDs
and separate prefill and decode rates. For PCC, it also reports per-step
durations and contiguous intervals. A short trailing interval is labeled
by its actual step count. Model setup, compilation and tokenization are
outside the inference times.

Use a PCC source tree matching the native compiler on PYTHONPATH. The
default build uses the host API. Selecting pcc0 invokes the current Python
interpreter with the PCC module. An explicit pcc1 path uses that binary.
Both CLI paths emit freestanding library IR with the self backend and
caching disabled. The same PCC object emitter and Mach-O linker then
build the driver. The chat host and compilation harness run on CPython.
The reported build time includes driver generation and linking.

```sh
python -m scripts.measure_muse_chat "$model" --context 4608 --batch-size 16 --repeats 3 < request.json
python -m scripts.measure_muse_chat "$model" --compiler pcc0 --kv-dtype f16 --batch-size 64 < request.json
python -m scripts.measure_muse_chat "$model" --compiler "$pcc1" --kv-dtype f16 --batch-size 64 < request.json
python -m scripts.measure_muse_chat "$model" --strata "$glimmer" --kv-dtype f16 --batch-size 64 < request.json
```

The optional external comparison sends the same rendered prompt IDs to
the official strata-glimmer binary over stdio with one slot, greedy
selection, no draft model and suffix speculation disabled. It uses the
engine's own prefill and decode clocks. The upstream Metal engine uses
a minimum prefill chunk of 64 and supports FP16 KV. Confirm both the
generated lengths and the answers when comparing different engines.

Add `--peak-memory` on macOS to run either native engine under
`/usr/bin/time -l`. Each turn reports the same process lifetime maximum
in `memory.engine_peak_footprint_bytes` after the engine exits. This
includes setup and warmup but excludes the Python host and compiler.
Clean file mappings can be absent from the footprint. Report mapped
model size and Metal allocations separately. Do not add these counters.

To combine repeated trials, pass JSONL from one engine, build and
prompt at a time. Check that the prompt IDs and settings match before
combining files. Equal lengths alone cannot verify matching inputs.
The summary divides total positions by total time, checks output digests
and counts complete intervals within each turn. Short tails still count
toward total throughput. Missing memory counters remain unavailable.

```sh
python -m scripts.summarize_muse_chat first.jsonl second.jsonl --interval 20 --target 10
```

#### Diagnosing sustained inference

Run the same prompt repeatedly in one process without reusing prefixes.
Collect extra GPU timings in a separate diagnostic pass.

```sh
python -m scripts.measure_muse_chat "$model" --compiler "$pcc1" --context 4608 --batch-size 64 --kv-dtype f16 --repeats 3 --profile-metal < request.json > trace.jsonl
python -m scripts.summarize_muse_chat trace.jsonl --interval 20
```

For PCC, `--profile-metal` requests the GPU start and end timestamps of
each completed command buffer. The optional `metal_samples` array has
one record per prefill chunk or decode step. Its position and count are
in tokens. Only `start_ns` is a Unix timestamp for alignment with
external samples. Elapsed time uses a steady host clock. GPU duration
and gaps between buffers use differences on the Metal clock. These
timings cover command execution, including any GPU scheduling stalls.
They do not measure dedicated shader occupancy. The summary reports
execution and gap fractions of measured submission time separately for
each phase. It rejects mixed profiled and unprofiled trials.

On an M2 Max with 96 GiB of unified memory, a diagnostic run on the
52-layer Muse IQ2_S model repeated the 4096-token turn three times.
Each request reset the prefix. Decode measured 11.28, 9.15 and 6.99
tokens/s. The five complete 20-step intervals in each turn averaged
1222, 1051 and 799 MHz on the GPU respectively, with near-full device
utilization. GPU command execution accounted for 99.13% of decode
submission time, with 0.0022% between buffers. These observations
associate slower decode with lower device frequency. They do not identify
what caused the frequency changes.

The following independent runs disabled profiling and machine sampling.
Both PCC frontends used c8bfcece5 and produced identical IR and arm64
drivers. The reference was the unmodified Strata Glimmer 0.1.94 Metal
binary selected by v0.2.44. The OS was macOS 27.2.1. All runs used the
same rendered IDs, greedy sampling, one sequence, FP16 KV, 64-token
chunks, no speculation and no prefix reuse. Each engine warmed up once
per process and ran two short or three long turns in that process.
The context limits were 512 and 4608. Rates divide total positions by
total phase time. The Metal column shows PCC observed peak allocation
and Strata startup allocation. The footprint excludes most of PCC's
read-only GGUF mapping and includes in-flight command buffer overhead.

| Prompt | Engine | Prefill tokens/s | Decode tokens/s | Process peak MiB | Metal GiB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 203 | pcc0 | 61.78 | 7.53 | 157.22 | 11.03 |
| 203 | pcc1 | 68.69 | 7.66 | 157.11 | 11.03 |
| 203 | Strata | 61.38 | 5.72 | 14416.90 | 13.88 |
| 4096 | pcc0 | 61.38 | 8.10 | 270.53 | 11.14 |
| 4096 | pcc1 | 63.10 | 8.23 | 270.56 | 11.14 |
| 4096 | Strata | 63.39 | 6.42 | 14422.80 | 13.93 |

The pcc1 long-turn rates were 8.03, 8.22 and 8.45 tokens/s. Neither
PCC build exceeded 10 tokens/s over a complete 20-step interval in
these long-turn measurements. The reference CLI supplied whole-turn
timings only. Performance differences between separate processes
include changing system conditions.

A separate run alternated the previous and new pcc1 drivers in chunks
of 64 prompt tokens and 20 decode steps, reversing the order each time.
At 4096 tokens prefill went from 61.45 to 62.25 tokens/s and decode
from 8.12 to 8.37 tokens/s. Across 100 teacher-forced steps after the
same long input, the two drivers returned identical float32 vocabulary
rows. Both PCC builds generated the same IDs as the baseline on both
chat turns. This checks these specific inputs. The long-turn process
footprint was about 90 MiB higher than in the previous comparison while
observed Metal allocation stayed at 11.14 GiB.

#### Single-token weight loads and long-context decode at 2ee126f

The full 52-layer Muse IQ2_S model ran on a 96 GiB M2 Max with macOS
27.2.1. The pcc0 and native pcc1 frontends at c8bfcece5 produced
identical IR and arm64 binaries. Strata used the official Glimmer
0.1.94 engine selected by the v0.2.44 release manifest. Each engine
received identical rendered prompt IDs, one sequence, FP16 KV and
64-token chunks. Generation was greedy to natural stop with no prefix
reuse, draft model or suffix speculation.

Both turns used two separate processes per engine with the order
reversed on the second pass. The context limits were 512 and 4608.
The last column counts complete non-overlapping 20-step intervals
above 10 tokens/s. Strata reports only whole-turn timings. Peak MiB
uses the macOS process footprint described above. Metal GiB uses the
observed PCC high-water mark and the Strata startup allocation.

| Prompt | Engine | Prefill tokens/s | Decode tokens/s | Peak MiB | Metal GiB | Above target |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 203 | pcc0 | 88.64 | 11.07 | 67.58 | 11.03 | 10/10 |
| 203 | pcc1 | 89.86 | 11.43 | 67.45 | 11.03 | 10/10 |
| 203 | Strata | 92.46 | 11.67 | 14416.72 | 13.88 | n/a |
| 4096 | pcc0 | 69.30 | 8.68 | 180.08 | 11.14 | 2/10 |
| 4096 | pcc1 | 51.02 | 6.63 | 180.00 | 11.14 | 0/10 |
| 4096 | Strata | 68.15 | 7.30 | 14422.35 | 13.93 | n/a |

The long turn did not sustain the target. Run-to-run variation was
large even with the same executable. For example, pcc0 prefilled at
84.40 and 58.79 tokens/s. The unchanged Strata engine measured 76.81
and 61.23. These figures do not establish a compiler speed difference.

A separate comparison alternated which pcc1 driver went first after
every 64 input tokens and every 20 decode steps. Both drivers stayed
resident and ran serially. The table shows rates in tokens/s for the
same generated sequences. This comparison controls for changing machine
load more closely than comparing separate processes several minutes apart.

| Input | dffc73d prefill | New prefill | dffc73d decode | New decode | Decode change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 203 | 53.41 | 55.91 | 7.81 | 8.42 | +7.8% |
| 4096 | 67.96 | 68.50 | 6.87 | 8.62 | +25.5% |

Both drivers generated identical token IDs on both turns. The public
answers matched Strata, whose long generation took 117 tokens versus
111 for PCC. A separate pass fed back the same 100 tokens after the
4096-token input. All 100 next-token choices agreed across the two PCC
drivers. Across 20,204,800 logits, the largest absolute difference was
0.03966 and the mean absolute difference was 0.00051. This numerical
comparison covers one input. Broader quality remains unmeasured.

#### Full-panel matrix prefill at dffc73d

The complete 52-layer IQ2_S checkpoint ran on a 96 GiB M2 Max under
macOS 27.2.1. Both PCC frontends used revision c8bfcece5 and emitted
identical IR and arm64 driver bytes. The host used CPython 3.15.3.
The [Strata v0.2.44](https://github.com/Niko1221/Strata/releases/tag/v0.2.44)
release manifest selected Glimmer 0.1.94 (20026432573c). All three
received the same prompt IDs, FP16 KV, 64-token chunks, one sequence,
greedy selection and no prefix reuse. Context limits were 512 and 4608.
The 203-token turn asked for a Python list repair. The 4096-token turn
required looking up dimensions near the start of a 430-row table.

Each engine ran twice per prompt in separate processes, with the order
reversed on the second pass. Rates divide total tokens by total stage
time. Peak footprint is the larger process measurement. The Metal column
uses PCC's observed allocation high-water mark and Strata's reported
device allocation at startup. The latter is not a Metal peak.

| Prompt | Engine | Prefill tokens/s | Decode tokens/s | Engine peak MiB | Metal GiB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 203 | pcc0 | 83.76 | 9.52 | 66.61 | 11.03 |
| 203 | pcc1 | 92.05 | 9.71 | 66.38 | 11.03 |
| 203 | Strata | 95.26 | 10.23 | 14414.47 | 13.88 |
| 4096 | pcc0 | 72.81 | 7.13 | 179.30 | 11.14 |
| 4096 | pcc1 | 64.64 | 6.50 | 179.36 | 11.14 |
| 4096 | Strata | 72.57 | 7.24 | 14420.91 | 13.93 |

The PCC engines mapped the full 11,805,729,024-byte file. Their small
process footprints exclude most of that mapping. All 312 eligible body
projections used matrix tiles on full chunks. In a fresh f0d7f72
baseline on the same toolchain, pcc1 prefilled at 30.58 and 26.92
tokens/s respectively. Performance varied during sustained runs, including
on the unchanged Strata binary. Neither PCC frontend sustained 10 decode
tokens/s across the complete 20-step intervals.

To isolate decode, a separate run kept old and new pcc1 drivers resident
and alternated which went first every 20 steps. The short turn measured
7.31 versus 7.33 tokens/s and the long turn 6.48 versus 6.52. The
difference was below 1% in both cases. The clear improvement was in
prefill.

Both PCC builds reproduced the baseline generation IDs on both turns.
All three engines returned the same public answers. Generation lengths
were 105 tokens on the short turn, 111 for PCC and 117 for Strata on
the long turn. Four additional text checks passed. In the FP32 KV path,
all 100 vocabulary row hashes matched the previous driver. For FP16 KV,
25 distinct offsets each exercised a 64-token panel and three subsequent
decode steps. All 100 choices matched the previous FP16 path and the
independent NumPy reference. The maximum absolute logit difference from
the previous FP16 path was 0.01257 or less. These checks cover specific
inputs and do not measure general model quality.

#### Earlier comparison at f0d7f72

On the same M2 Max, the following comparison used matching PCC frontend
revisions, the same full IQ2_S file, FP16 KV, chunk size 64, one sequence
and identical prompt IDs. The official [Strata Glimmer 0.1.94 Metal build](https://github.com/Niko1221/Strata/releases/tag/v0.2.42)
ran without a draft model. The shorter question ran twice per engine,
the longer one once. Rates exclude engine startup and weight repacking.

| Input tokens | Engine | Prefill tokens/s | Decode tokens/s | Output tokens |
| ---: | --- | ---: | ---: | ---: |
| 203 | PCC host compiler | 24.56 | 8.65 | 105 |
| 203 | Native pcc1 | 26.27 | 9.01 | 105 |
| 203 | Strata | 85.49 | 8.27 | 105 |
| 4096 | PCC host compiler | 24.04 | 8.32 | 111 |
| 4096 | Native pcc1 | 23.29 | 8.32 | 111 |
| 4096 | Strata | 88.24 | 8.92 | 117 |

The two compilers emitted identical IR and the same arm64 driver.
Their measured variation cannot be attributed to different machine
code. All engines returned the same public answers. The full sequences
matched for the shorter turn but differed across engines for the longer
turn. These are text-only checks on two inputs.

#### Checking a local checkpoint

To compare a model against an independent reference, give both commands
the same local GGUF and use token IDs from its vocabulary. The NumPy
reference runs the full tower in bounded weight tiles for up to 128 input
positions. It writes a new file containing prompt IDs and float32 logits.
Keep it local if the input is private. The Metal comparison checks every
logit and the greedy choice at the selected boundaries. With multiple
cases it splits prefill at distinct offsets, then checks the next forced
token where available. There are at most `N * (N + 1) / 2` splits.

```sh
uv run --no-project --python 3.14 --with gguf==0.19.0 --with numpy python -m scripts.muse_reference model.gguf prompt.bin --tokens 200000 5098 4219 586 60 3892 7346
python -m scripts.verify_muse_batch model.gguf prompt.bin --batch-size 8 --cases 1 --atol 0.0001
python -m scripts.measure_muse model.gguf --tokens 200000 5098 4219 586 60 3892 7346 --steps 8 --repeats 5
```

The last command measures warmed prompt processing including the first
choice, then fixed-length greedy decoding even across stop tokens. It
excludes runner compilation, initial mapping and tokenization. Use an
idle device. Report the checkpoint, context, batch and precision alongside
any timings. The 100 split checks during development used a local slice
of [the GSQ-RCO IQ2_S checkpoint](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/tree/910b6e20c9764098ef08b708df2e2be98a3c8394).
It contained all of block zero, the final normalization, and 128 matching
embedding and output rows. Its restricted vocabulary and single block
test only those computations. No full-model throughput or quality follows
from the slice.

Attention references include [Strata's split attention](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/src/glimmer/metal/shaders/glimmer_ops.metal),
[Strata's cooperative score groups](https://github.com/Niko1221/Strata/blob/73d4f4196c25a65e02f6b9ef25d354826ce55105/engine/metal/kernels/qsa2.metal)
and [PMetal's Muse grouped-query attention](https://github.com/Epistates/pmetal/blob/42a2463fd286a01ea8f3780bb67e4ebd68af6316/crates/pmetal-models/src/architectures/muse_glimmer.rs).

For matrix prefill see [Strata's Glimmer quantization kernels](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/src/glimmer/metal/shaders/glimmer_quant.metal),
[its weight repacking policy](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/src/glimmer/metal/glimmer_metal_engine.mm)
and [PMetal's aligned quantized loads](https://github.com/Epistates/pmetal/blob/42a2463fd286a01ea8f3780bb67e4ebd68af6316/crates/pmetal-metal/src/kernels/metal4/quant_gemv_metal4.metal).

Projection and batching references include [Strata's fused normalization](https://github.com/Niko1221/Strata/blob/73d4f4196c25a65e02f6b9ef25d354826ce55105/engine/metal/kernels/gr.metal),
[Strata's specialized GEMV](https://github.com/Niko1221/Strata/blob/73d4f4196c25a65e02f6b9ef25d354826ce55105/engine/metal/kernels/gemv.metal),
[Strata's Metal prompt scheduling](https://github.com/Niko1221/Strata/blob/73d4f4196c25a65e02f6b9ef25d354826ce55105/engine/metal/src/engine/prompt_chain.inc),
[PMetal's batched command buffer](https://github.com/Epistates/pmetal/blob/f89d86fea3bd60e18c9f0a1ff3b949c5342ddbb3/crates/pmetal-metal/src/kernels/batched_command_buffer.rs)
and [PMetal's tiled quantized projections](https://github.com/Epistates/pmetal/blob/f89d86fea3bd60e18c9f0a1ff3b949c5342ddbb3/crates/pmetal-metal/src/kernels/metal4/quant_gemv_metal4.metal).

Architecture references include the [Strata vendored Muse graph](https://github.com/Niko1221/Strata/blob/73d4f4196c25a65e02f6b9ef25d354826ce55105/engine/third_party/strata-llama/src/models/muse-glimmer.cpp)
and [PMetal's Muse attention and cache layout](https://github.com/Epistates/pmetal/blob/f89d86fea3bd60e18c9f0a1ff3b949c5342ddbb3/crates/pmetal-models/src/architectures/muse_glimmer.rs).

### Packed operations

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

## Use an external Strata engine

Start Strata separately with the desired local pack. Use the port and the
exact model ID it advertises. The client connects only to IPv4 loopback,
does not follow redirects and never selects another service. It preserves
the model's native tools, reasoning and usage fields. The external engine
owns template rendering, inference, memory placement and pack support.

```sh
python -m examples.strata_chat 8080 models
echo '{"model":"MODEL_ID","messages":[{"role":"user","content":"Hi"}],"stream":true}' | \
  python -m examples.strata_chat 8080 chat
echo '{"model":"MODEL_ID","prompt":"hello"}' | python -m examples.strata_chat 8080 tokenize
echo '{"model":"MODEL_ID","tokens":[1,2]}' | python -m examples.strata_chat 8080 detokenize
```

The chat command writes one JSON record per event when streaming. Otherwise
it returns one JSON response. `tokenize` also accepts a chat request with
`messages` in place of `prompt`. The Python API is
`pcc_llm.strata.StrataClient(port)`. Its optional transport accepts a
`pcc_gateway.client_http1.Http1Client` bound to the same loopback address.
The CPython adapter checks cancellation between reads. A missing token
endpoint returns `unsupported`. It never estimates the count with another
model's tokenizer.

### Model coverage

The names below are from the [Strata model list at 464a7bde](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/README.md#models).
Use discovery at runtime because a pack's advertised ID can differ from
its display name. Both streamed and ordinary responses were checked using
these names as aliases on Strata's scripted engine. The template column
identifies additional upstream fixtures exercised over HTTP with Strata's
test byte tokenizer. None of these rows qualifies real weights or a native
pcc-llm implementation of the corresponding architecture.

| Strata model | Route | Template checked |
| --- | --- | --- |
| DeepSeek-V4.1-Flash-1214 | External Strata | DeepSeek 4.1 |
| Meta Muse-Glimmer 1.5 30B | External Strata | Pending |
| Mistral 5 NemoChonk Nano | External Strata | NemoChonk |
| Qwen4-35B-A3B | External Strata | Qwen4 |
| Qwen3.8-Flash-Next | External Strata | Default Qwen |
| Tencent Hy4-Flash | External Strata | Hy4 |
| Ling 3.2 Air | External Strata | Ling 3.2 |
| Qwen3.6-35B-A3B | External Strata | Pending |
| Ornith-1.5-35B-A3B | External Strata | Pending |
| Inkling 2 Mini | External Strata | Inkling |

Run the following from this checkout in an environment with Strata's
terminal dependencies. The test opens only ephemeral loopback ports,
uses the upstream HTTP server and stops its own listeners. The older
73d4f41 revision lacks the token endpoints. Use `--legacy` to check its
explicit refusal instead.

```sh
python -m scripts.verify_strata /path/to/Strata
```

## Validation

Use the same `PYTHONPATH` as above. The default host checks install the source
package into a temporary PCC site, resolve an external consumer, lower all
seven kernels to Metal source and compare the reference implementation
against independent calculations. The schema automaton is checked against
`json.loads` and an independent schema check, and the trace text against a
line written by hand. The second command checks the
real tokenizer and random walks over its allowed tokens. The last two commands
require actual device execution.

```sh
uv run --no-project --with pytest --with pytest-xdist python -m pytest -x -v tests/local_model
uv run --no-project --with pytest --with pytest-xdist python -m pytest -x -v -m models tests/local_model
uv run --no-project --with pytest --with pytest-xdist python -m pytest -x -v -m 'metal and not models and not gateway and not bf16' tests/gpu_hardware
uv run --no-project --with pytest --with pytest-xdist python -m pytest -x -v -m 'metal and models' tests/gpu_hardware
```

The Metal tests compile with host pcc0 and the self backend. They inspect
declared Mach-O dependencies, execute the program and compare every token
and every logit byte with the binary32 `LANES` oracle. The synthetic model
needs no download. Its test also checks decoding with allowed tokens, a
trace and its replay, and refused replays.

The chat test answers eight requests on stories15M. A streamed answer equals
the oracle's tokens byte for byte. A cancelled answer stops after two tokens.
An agent request and a message that fill the window are refused by the
engine. Sampling other than greedy and an unsupported response schema are
refused before prefill. A boolean response must match the masked oracle up
to and including a stop on the last budgeted token.

The stories15M test requires both pinned files and checks 20 generated tokens
and 24 logit rows. It then continues the story with a JSON value of a schema:
the value tokens must be the oracle's masked choices, and every value row is
compared. The same call is then recorded as a trace, and a new engine
replays it from an empty cache. A missing requested prerequisite fails the
test. Native pcc1 and
Harness integration have separate acceptance criteria.

## Origin

The engine was extracted from PCC. The
[device and engine design](https://github.com/allstoalls/pcc/blob/0dba50e0f9b7f049c4be80819af1400023f48285/docs/design/pcc-local-model-architecture.md)
describes the division between compiler, runtime and inference code.
