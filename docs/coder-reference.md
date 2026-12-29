# Dense checkpoint reference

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

## Tokenizer and prompt format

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

[The server entry point](../examples/serve_coder.py) expects a directory with
both tokenizer files, `config.json` and `model.safetensors`, followed by the
window, memory limit in bytes and loopback port. Its model ID is
`deepseek-coder-1.3b-instruct`. It shares the [native gateway qualification
limits](llama2c.md#loopback-server) of the llama2.c server. The host test covers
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

The [token example](../examples/generate_coder.py) accepts a config path, weight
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
