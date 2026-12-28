# pcc-llm

Local inference for llama2.c checkpoints and a token-ID path for dense
DeepSeek-Coder, written for PCC Metal on Apple silicon. The engine maps
weights read-only, keeps the KV cache and activations on the device, and
reads back logits for greedy decoding. It supports one sequence at a time.
It rejects a prompt and output budget that
exceed the checkpoint's context window. The refusal runs nothing.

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

## DeepSeek-Coder token inference

`pcc_llm.coder_engine.CoderEngine(config_path, model_path, window, budget_bytes=...)`
checks the requested window and optional memory limit before mapping weights.
An insufficient budget raises `MemoryError`. Keep the files unchanged while
mapped and close the session when finished. Opening hashes both files for
replay identity. Changing the config, weights or window invalidates the trace.

Supply exact prompt IDs to `engine_run`, including the model's BOS if needed.
An EOS in an earlier turn stays in the prompt. Generated EOS stops decoding
and is excluded from returned tokens. The DeepSeek tokenizer, chat template
and text serving are still pending. The llama2.c tokenizer is incompatible.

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
uv run --no-project --with pytest --with pytest-xdist python -m pytest -x -m 'not metal' tests/local_model/test_safetensors.py tests/local_model/test_deepseek_coder.py tests/local_model/test_coder_engine.py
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
