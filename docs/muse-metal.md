# Muse on Metal

Use the checkpoint and `model` variable from [Run Muse](muse.md).

## Session memory

```sh
python -m examples.packed_model "$model" --context 4096 --batch-size 8 --kv-dtype f16
python -m examples.packed_model "$model" --prompt "Hello" --count 64 --batch-size 8 --buffer-mib 512 --stats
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
The default `f16` cache halves KV storage relative to `--kv-dtype f32`
and retains float32 accumulation. It can change generated tokens.
The numerical verification scripts keep FP32 as their reference default.

For the indexed GSQ-RCO IQ2_S 30B file, these are planned allocations at
4,096 positions, in bytes. The arena includes 100 bytes of padding to
align the KV cache to 128 bytes. Larger batches use more transient storage.

| Batch | KV precision | Scratch | KV | Arena and codebooks |
| ---: | --- | ---: | ---: | ---: |
| 1 | f32 | 149,504 | 272,629,760 | 273,638,528 |
| 8 | f32 | 1,196,032 | 273,188,864 | 275,244,160 |
| 8 | f16 | 1,196,032 | 136,594,432 | 138,649,728 |

## Resident Metal execution

The generation examples build a driver on each invocation. Put a compatible
PCC checkout with the freestanding Metal runtime on `PYTHONPATH` for these
commands. The [current comparison](muse-validation.md#muse-metal-results) used [PCC c8bfcece5](https://github.com/allstoalls/pcc/tree/c8bfcece5601b0d908747e6e6917b439f39ce545)
with CPython 3.15.3 on Apple silicon. The Python host indexes the file,
handles text and controls the session. The PCC self backend builds one arm64 executable
with a private command pipe and the native Metal runtime. The executable
maps the open GGUF file and keeps packed weights, activations and KV
state accessible to the device throughout the session. It builds a
shared pipeline for general operations and a dedicated pipeline for
eligible fused residuals. For each projection format in the pack,
Metal function constants select the decoder at setup. Only body
projections with a batch limit above one also need a multi-position pipeline. The output head always uses the
single-position pipeline. Pipeline compilation adds startup work.
Embedding lookup, RMS norms, Q/K rotation on local layers, global attention
without rotation, grouped-query attention, gating, residuals, SwiGLU, logit
softcap and greedy selection all execute in Metal. Prefill skips the output
head except at the last prompt position. The host can request logits for
tests. Each command buffer holds up to 128 dispatches in one serial
compute encoder. The arena, codebooks and step parameters stay bound
while the driver switches the pipeline, mapped weight span and operator
parameters for each dispatch. The driver commits up to eight buffers in
order on one Metal queue before waiting for completion. Encoding can proceed while earlier GPU work runs. The
driver drains every committed buffer, including on a later encoding
failure. A failed command closes the session without returning the
chunk's result.

## Vector projections

The default prefill chunk covers up to 64 consecutive positions of
one sequence. Set `--batch-size` from 1 to 64. The vector path reuses
a decoded weight across up to four positions. For aligned Q2_0, Q2_K,
Q3_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S projections, each lane
unpacks eight adjacent coefficients at a time. FP16 KV sessions also
use this layout for aligned IQ1_S, IQ1_M, Q4_K and IQ4_XS body projections.
For a multiple of eight rows, each 32-lane SIMD group applies two
adjacent output rows to four positions during vector prefill. A partial
tile points unused columns at a valid input and stores only live outputs.

For a single position and a multiple of 16 rows, each SIMD group in an
eligible body projection reuses one activation strip across four rows.
The plan reports these projections as `quad_projections`. Each lane loads
four independent strips before consuming their dot products. The 312
eligible projections of the 52-layer IQ2_S pack use this path. The
vocabulary head and smaller groups retain two rows when eligible.
Other shapes use one row per SIMD group. Other supported formats use
the scalar decoder.

For both single-position layouts, 128 threads stage a shared IQ2 or
IQ3 codebook of 1 to 8 KiB in aligned 16-byte vectors. The two-row
path reads two adjacent 256-value blocks ahead, handling an odd last
block separately. Both layouts reuse the matrix scratch without growing
the session arena. FP32 KV retains the original reduction order,
including scalar IQ1 and 4-bit projections.

## Matrix prefill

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

## Attention and fused operations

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

## Implementation references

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
