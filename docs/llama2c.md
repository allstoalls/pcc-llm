# llama2.c

## Inspect a checkpoint

Use Python 3.13 or later from the repository root or install the package with `python -m pip install .`.
The checkpoint reader and tokenizer use the Python standard library.
This example reads a synthetic model without downloading weights.

```python
from pcc_llm.llama2c import Config, read_checkpoint, synthetic_checkpoint

data = synthetic_checkpoint(Config(8, 16, 1, 2, 1, 32, 8), seed=42)
config, weights = read_checkpoint(data)
print(config.dim, config.vocab_size)
```

## Run a llama2.c model

The engine and numerical oracle require PCC with GPU support. Use
[PCC revision 0dba50e0f](https://github.com/allstoalls/pcc/tree/0dba50e0f9b7f049c4be80819af1400023f48285)
for this release. The optional `compiler` extra requires `python-cc>=0.1.8`.
Use the pinned source checkout below to reproduce this llama2.c example.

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
`pcc.local_model` import has been retired. The [example](../examples/generate.py)
uses the in-process API. No HTTP server or GUI is required.

## In-process engine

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

### Steering attention

An optional fixed bias changes scores after scaling and before softmax.
For example, to favor keys 0 and 1 on layer 0 from query 3 onward, use

```python
from pcc_llm.attention_bias import AttentionBias
from pcc_llm.engine import engine_open, engine_run, engine_close

e = engine_open(path, bias=AttentionBias(0, 0, 2, 3, 1.5))
try:
    trace = engine_run(e, [1, 17, 42, 5], 3)
finally:
    engine_close(e)
```

Positions are zero-based. The end of the key interval is exclusive.
Only already visible keys participate. The loader checks the bounds and
snapshots the binary32 value before mapping the weights. Each engine has
its own KV cache. Changing the policy requires a new engine. The replay
revision includes the effective intervention, so a different policy fails
the identity check before prefill. Zero preserves the unmodified revision.
The CPU reference accepts the same `bias` in `Oracle.from_bytes`. Check
numerical agreement separately from the effect on a particular task.

### Constrained decoding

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
