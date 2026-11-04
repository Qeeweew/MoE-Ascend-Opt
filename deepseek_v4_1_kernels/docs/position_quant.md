# 910B position transforms and Indexer quantization

`ops.position_quant.py::PositionQuant` loads the standalone
`libdsv41_kernels.so`. It implements BF16 tail64 RoPE/inverse RoPE,
Indexer Q/K INT8 quantization, BF16 main-KV cache scatter and INT8 Indexer cache
scatter. It does not modify SGLang, vLLM, the compiler or operator registration.
No implicit compilation occurs during inference.

## Model audit and ABI

The checkpoint text config specifies main attention H64/D512, one KV head,
RoPE64, Indexer H32/D128. The implementation directly covers:

- Main query/output `[M,64,512]`, main/compressed K `[M,512]` or `[M,1,512]`.
- Indexer query `[M,32,128]`, Indexer K `[M,128]` or `[M,1,128]`.
- Inputs and RoPE outputs BF16, contiguous. Cos/sin are compact FP32 `[M,32]`,
  one value for each adjacent pair in the final64 dimensions. Prefix dimensions
  stay untouched in-place and are copied bit-for-bit out-of-place.
  Supplied cos/sin already include the caller's theta, position and
  YaRN amplitude multiplier. The operator does not generate positions/tables.
- All public tensors must have physical ND/NCHW format0/2 in addition to
  logical contiguity. FRACTAL_NZ/format29 is rejected explicitly.
- Inverse RoPE negates sin. If YaRN scales both cos and sin by `a`, this is
  conjugation and preserves that amplitude; it does not divide by `a²`.
- Every function accepts caller-owned output tensors. Empty M launches no kernel;
  there is no fixed batch-size upper bound.

For a tail pair `(real,imag)`, forward computes in FP32:
`(real*cos - imag*sin, imag*cos + real*sin)`, followed by BF16 rounding.
Optional fused RoPE+quantization performs the same BF16 handoff before finding
amax or producing INT8 codes; it does not quantize unrounded FP32 RoPE output.

Sources audited read-only:

- `reference/vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py`:
  `apply_query_rope`, `update_keys`, `quantize_query`.
- `reference/vllm-ascend/vllm_ascend/ops/triton/quantize_indexer_query.py`.
- `reference/vllm-ascend/vllm_ascend/device/device_op.py`:
  `apply_partial_rotary_inplace`.
- `/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v4_dspark.py`:
  `apply_rotary_emb`; `hardware_backend/npu/dsv4/dsv4_rope.py` for the duplicated
  `[c0,c0,c1,c1,...]` upstream cache ABI. An adapter must select one value per
  pair before passing compact tables; arbitrary repeated/permuted64-D tables
  must not be interpreted as32 independent complex frequencies.
- `reference/ops-nn/quant/dynamic_quant/op_kernel/dynamic_quant_multi_row.h`:
  vector127/amax, multiply, RNE integer conversion, FP32 scale output.

The Ascend C implementation uses the local asc-devkit9.1 contracts for Gather
(byte offsets), Cast/RoundMode, ReduceMax, TPipe buffer lifetime, DataCopyPad and
hard-event synchronization. It is handwritten; no additional vendor source is
copied. The existing QLI vendored code is untouched.

## Tiled RoPE implementation

Standalone RoPE (`mode=0`) now launches `native/rope.h::rope_tail_kernel` through
the existing C ABI. Fused Indexer RoPE+quantization retains its existing kernel
and BF16 handoff. No SGLang or vendor source is modified.

The implementation was compared with local vllm-ascend revision
`2581a69bcc16ee6af56e72985a15799bb5f61808`, specifically
`csrc/attention/inplace_partial_rotary_mul/op_kernel/inplace_partial_rotary_mul.h`
and its host tiling/dispatch. On910B, BF16 input with FP32 trig uses the mixed
`InplacePartialRotaryMulABA<...,float>` implementation. Its useful contracts are
strided partial-span DMA, token/head tiles and vector-repeat trig broadcasting.
The code here is independently implemented for the V4.1 tail64/compact-trig ABI.

The old standalone path iterated one head at a time, moved all128/512 dimensions
and cast the whole row, including during in-place rotation. The new path:

- Uses strided `DataCopyPad` to pack only tail64 from several heads/tokens.
- Keeps one FP32 trig row per token; vector repeats broadcast it across heads.
- Uses double-buffered input/output queues to overlap DMA and vector work.
- Chooses a tile of at most64 head rows from the actual work/core count; small
  batches retain parallelism. This is a UB tile size, not a batch-size limit.
- Copies only the prefix for a distinct output; in-place calls leave its GM
  storage untouched. No hidden-state workspace or persistent shape cache is added.

All arithmetic remains FP32, followed by BF16 rounding. Inverse rotation changes
the sine signs and retains the caller's YaRN amplitude. External outputs and
Graph input addresses retain the existing ownership contract.

## Q and K intentionally use different scale semantics

**Q:** per head128 values, `s = FP16(amax / 127)`, then
`s = max(float32(s), 2^-24)`. Codes use **this rounded FP16 scale**:
`RNE(x / s)` clipped to `[-127,127]`. Output scale is FP16 `[M,32]`.
Zero heads use scale2^-24 and zero codes. This follows the V4.1 QLI query kernel.

**K:** per128-value key, output scale is
`float32(amax * float32(1/127))`. Codes follow `npu_dynamic_quant`: vector
`Div(127,amax)`, multiply x, then RNE and INT8 conversion. A zero row produces
scale0 and zero codes. The cache scatter converts the already-computed FP32
scale to FP16; **INT8 codes must not be recomputed with that FP16 cache scale**.

The vector divider's final-bit error affects mathematical half-integer ties.
An observed native example is x=1.4296875, amax=2.859375: mathematical63.5,
scalar correctly-rounded division gives code64, but native dynamic quant gives
code63. This implementation uses the native vector operation sequence. Tests
require exact native code/scale equality, and the independent CPU oracle only
allows a one-code difference when the mathematical result is within2e-5 of a
half-integer. Nonboundary disagreements fail. Q is checked exactly against its
independent CPU oracle. BF16-subnormal K values avoid reciprocal overflow by
normalizing x/amax before multiplying127; the tested native outputs agree.

Extremely small/large K scales can underflow/overflow when publishing FP16
cache scales, as in the reference implementation. Input NaN/Inf behavior is not
part of the validated model-domain contract.

## Calls

```python
ops = PositionQuant(library_dir=".../build/native")
rotated = ops.rope(bf16_q, cos32, sin32, out=bf16_output)
ops.rope(attention_output, cos32, sin32, inverse=True, out=attention_output)
q8, qs16 = ops.quantize_query(index_q, cos=cos32, sin=sin32)
k8, ks32 = ops.quantize_key(index_k, cos=cos32, sin=sin32)
ops.scatter_bf16(rotated_k, slots, bf16_cache)
ops.scatter_index(k8, ks32, slots, int8_cache, fp16_scale_cache)
```

Caller-generated FP32 full caches `[L,32]` can be gathered directly using device
INT64 positions `[T]`, without host readback or dtype conversions:

```python
tables = ops.gather_cos_sin(
    cos_cache,
    sin_cache,
    rope_positions,
    slots=physical_slots,
    out=preallocated_rope_tables,
)
rotated = ops.rope(x, tables.cos, tables.sin)
ops.scatter_bf16(rotated, tables.slots, cache)
```

The result is `RopeTables(cos,sin,valid,slots)`. Invalid positions (`<0` or `>=L`)
produce identity cos1/sin0 and INT32 validity0. With optional slots input, their
output slot is forced to-1. Valid positions copy input slots unchanged, including
negative slots; physical cache bounds are still checked by the scatter kernel.
Without slots input the output slots field is None. **Identity RoPE alone does
not authorize a state write**: use the returned safe slots or combine validity
with the writer's existing mask. The validity vector is per row; it is not the
scalar live-count API used by Router/CED. A caller controls C1/C2 rope positions,
including the compressor's pair-anchor convention.

The gather entry is loaded lazily. Existing libraries still support their
original entry ABIs; requesting gather with an older library gives an explicit
rebuild message. No compilation occurs in that path. `RopeTables` output
buffers can be preallocated for Graph replay. Groups of8 rows own validity/slot
cache lines so neighboring partial metadata writes do not race.

`out=` and `scale_out=` are optional preallocations on quantization calls.
RoPE supports exact in-place `out=x`; partial aliasing is rejected. Quantized
outputs cannot alias inputs or each other.

Cache tensors are contiguous `[physical_pages,page_size,D]` or `[capacity,D]`;
scale caches have the corresponding leading shape. `slots` is contiguous
INT64 `[M]` containing **flat physical row IDs**, unrelated to RoPE positions.
Negative/out-of-capacity slots are skipped. Repeated slots use the last source
row, deterministically. INT8 scale writes assign each32-byte destination scale
cache line to one worker, preventing neighboring FP16 writes from racing.
BF16 main-KV writes assign complete destination rows to workers. Workers scan
source slots to find their owned destinations; that scan can become expensive
for large/random updates and is an explicit tuning target.

The implementation keeps UB local, with no global workspace. Operations launch
on the current stream and record tensor streams for allocator safety. Eager
calls do not retain the last activation; capture-time references remain owned
by the Graph caller. The caller establishes cross-stream ordering.
Keep the `PositionQuant` object and all captured tensor storage alive while a
Graph exists. Update contents in place before replay; pointer arguments remain
fixed. No device-wide synchronization is inserted in operator calls.

## Build and verification

The component is `position_quant`, source `native/position_quant/position_quant.asc`, output
`libdsv41_kernels.so`. Each compiler invocation has a300-second ceiling.
After adding the component to the explicit builder:

```bash
python -m deepseek_v4_1_kernels.build --components position_quant
ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH=. \
  deepseek_v4_1_kernels/.venv/bin/python \
  deepseek_v4_1_kernels/tests/operators/test_position_quant.py \
  --library-dir deepseek_v4_1_kernels/build/native
```

NPU0,910B3/40 Vector cores, CANN9.1, Torch2.10:

-132 numerical groups cover M0/1..8/33/257, four real model shapes, forward and
  inverse RoPE, exact in-place results, standalone/fused Q and K quantization.
- Independent FP32/BF16 reference, exact native dynamic-quant K comparison,
  zero rows, half-integer ties, BF16 subnormals, large finite values.
- Output/code/scale/cache canaries; scatter M0/1/6/8/33/257 with negative,
  out-of-range, repeated and adjacent slots; unchanged rows/scales checked.
- One nondefault-stream Graph chain includes RoPE, fused Q/K quantization and
  both cache writes. Replays change inputs, trig values and slots in place.
- Compact-cache gather covers T0/1..8/33/257, empty/nonempty caches, invalid
  identity/mask/slot behavior and canaries. A second Graph connects device
  positions→cache gather→fused K quantization→safe-slot publication, verifying
  invalid positions cannot change Indexer cache. Format29 is rejected.
- The tiled RoPE adds56 eager/Graph checks: H3/5/65, token tiles2049/4097,
  main Q8K/32K/32769, exact prefixes, canaries and updated-trig replay on a
  nondefault stream. Large matrix tails are checked at129 token positions;
  every prefix is compared, including storage crossing the2GiB boundary.
- The actual SGLang QKV→RoPE and inverse RoPE→wo_a checkpoint-layer tests pass
  eager and updated-input Graph replay (two integration tests).

No device faults occurred. This validates independent operators and their
local Graph chain, not complete-model inference or model quality.

## RoPE performance (2026-10-28)

Physical NPU0/910B3, CANN9.1, Torch2.10. Preallocated BF16 input/output and FP32
trig, same-process baseline/current interleaving, three warmup Graph replays,
nine measured rounds of three replays, median per call. Small shapes put16
RoPE calls in each Graph to reduce host replay gaps; large shapes use one.
The timings exclude allocation, trig generation/gather and adapter conversion.

| Main H64/D512 | Old ms | New ms | Speedup |
|---|---:|---:|---:|
| 8192, in-place forward | 6.964 | 0.438 | 15.9× |
| 32768, in-place forward | 27.793 | 1.735 | 16.0× |
| 32768, in-place inverse | 28.613 | 1.711 | 16.7× |
| 32768, out-of-place forward | 28.524 | 5.282 | 5.4× |

Main M1 is5.42→4.53µs; M6 is13.26→5.08µs. The measured M1/6/8/8K/32K,
H64D512/H32D128/H1D512/H1D128, in/out-of-place cases all improve. This does not
establish a performance bound for untested shapes. Indexer fused quantization
is unchanged and must not be assigned the standalone D128 RoPE speedup.

Separate msprof task-time collection confirms the32K main in-place forward
kernel at27.780→1.707ms, median of27 device tasks after three warmup tasks.
In-place activation payload drops from2GiB read+2GiB write to256MiB+256MiB;
the prefix is untouched. The per-head trig reload and scalar DMA/event loop
also disappear. These are comparisons against this repository's old operator,
not measurements of the vllm-ascend binary.

```bash
ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH=.:"${PYTHONPATH:-}" \
  deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.benchmarks.rope \
  --physical 0 --baseline-dir /path/to/old/library-directory
```

Add `--out-of-place` or `--inverse` for those contracts. All raw measurements,
task traces and source/library identities stay in ignored `runs/rope_20261028/`.
This round did not start a server. The old full32K profile's1.177s RoPE total
predates this change; the new model TTFT and full-prefill breakdown are unmeasured.

## Quantization/cache baseline measurement

Per-operation event measurements are retained locally under `runs/`.
Five rounds of50 Graph replays, median per-replay event time. Timings include
Graph replay scheduling gaps; a roughly12us floor is visible for tiny kernels,
so these are not isolated device-task timings or an optimization claim. Inputs,
outputs and cache storage are preallocated; no quantization reference, copy,
allocation or RoPE-table generation is included in timed graphs.

Q quantization still serializes groups of16 head rows per worker to avoid partial
scale-cache-line output races. Small K quantization has fewer row groups than
Vector cores. Vectorizing multiple rows per UB tile, overlapping DMA, improving
scatter ownership lookup, and measuring with task profiling remain tuning work.
