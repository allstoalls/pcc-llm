# Use an external Strata engine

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

## Model coverage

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
