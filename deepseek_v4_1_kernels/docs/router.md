# DeepSeek V4.1 routing on910B

`ops.router.py::Router` provides the text-model384-expert/top6 router and the DSpark
128-expert/top3 router as independent Ascend C kernels. Inputs are already
projected FP32 logits; this operator does not compute the gate linear layer,
CPU MoE, shared experts or model-parallel communication.

## Semantics and source audit

For each expert e:

1. Compute FP32 `score[e] = sqrt(softplus(logit[e]))` with stable log1p numerics.
2. Select the top6/top3 by `score + correction_bias`, using **bias only for
   membership/ranking**, not the returned weight.
3. For selected experts, compute `score / (sum(selected score) + 1e-20)`.
4. Multiply weights by explicit `factor` (default1.5).

SGLang's actual V4.1 path is
`/sgl-workspace/sglang/python/sglang/kernels/ops/moe/moe_fused_gate.py`,
`_router_triton_kernel`, with `SQRTSOFTPLUS_LOG1P=True`. It explicitly ranks NaN
biased values above finite values and chooses the lowest expert ID on ties.
Source SHA256:
`a68a8d193a3ee78b9beb745379d23ec80c25be8181803c2dd747c8b30074eab8`.
The epsilon is `_RENORMALIZE_SUM_EPSILON=1e-20` in `srt/layers/moe/topk.py`.
The checkpoint specifies sqrtsoftplus, normalized top-k weights, routed factor
1.5,384/top6 and DSpark128/top3; no expert grouping is configured.

NaN logits can produce selected NaN scores and NaN normalized weights; the
kernel preserves that behavior. NaN correction bias ranks first but the weight
still comes from the original score. Selected infinite scores normalize using
ordinary FP32 Inf/NaN arithmetic. An all-zero/underflowed score row yields zero
weights with valid selected IDs; the epsilon must not be removed.

The Ascend C implementation uses `z=exp(-abs(x))` and a compensated log1p:
`log1p(z) = z` when `1+z==1`, otherwise `z*ln(1+z)/((1+z)-1)`, then adds
`max(x,0)` and takes sqrt. This avoids losing small positive scores and avoids
positive-logit exponential overflow. It is mathematically equivalent to the
V4.1 log1p formula, with normal FP32 implementation differences checked against
the independent reference. No compiler extension or vendor source copy is used.

The independent oracle computes exp/log1p/sqrt in FP64 with explicit rounding
to FP32 after each stage. This matters at the underflow boundary: CPU Torch's
FP32 `log1p` maps exp(-100),27 units of2^-149, to28 units on this machine;
high-precision log1p rounded back to FP32 remains27. The oracle does not treat
that CPU-library last-bit error as desired model semantics. Zero and subnormal
routing weights remain explicitly tested; tolerances are not relaxed there.

## API

```python
from deepseek_v4_1_kernels.ops.router import Router
router = Router(library_dir=".../build/native")
ids, weights = router(logits_fp32, correction_bias_fp32,
                      factor=1.5, valid_rows=live_rows_int32,
                      ids_out=ids_buffer, weights_out=weights_buffer)
```

- `logits`: contiguous FP32 `[M,384]` or `[M,128]`.
- Optional correction bias: contiguous FP32 `[experts]`.
- Optional `alternate_bias` (FP32 `[experts]`) and `image_mask` (INT32 `[M]`)
  must be supplied together. Nonzero mask rows select with the visual bias;
  other rows select with the ordinary bias. Both paths normalize the same
  bias-free scores and apply `factor` once. Mixed image/text rows and updated
  masks/bias/valid-row counts are qualified in eager and Graph replay.
- Returns contiguous INT32 IDs and FP32 weights `[M,6]` or `[M,3]`, ordered by
  descending selection rank, with lowest ID resolving ties.
- Optional `valid_rows`: device INT32 `[1]`. Padding IDs=-1 and weights=0;
  no padded row contributes to CPU MoE. Negative live counts mask every row.
- Optional outputs allow fixed Graph storage. No input/output aliases.
- `factor=1.0` leaves routed scaling to the caller. The adapter must apply1.5
  exactly once. Applying it to weights versus the final routed FP32 output can
  differ in rounding, so integration must choose the intended operation order.
- Shared experts remain a separate NPU BF16 path and are not synthesized here.

The operator has no global workspace and imposes no fixed M upper bound.
Four full-model rows or eight draft rows share an ownership group, aligning
both contiguous output tensors to32-byte boundaries and avoiding partial-row
write races. Top-k uses repeated vector max/min reductions with an explicit
remaining-ID mask, so an all-negative-infinity ranking row cannot pick the
same expert twice. Group ownership reduces active cores for very small M;
vectorizing more rows or using a dedicated sorting path is future tuning work.

Launches use the current stream, record allocator streams and insert no global
synchronization. Keep the Router object and captured input/output storage alive
for Graph replay. The object retains only its most recent call's tensors;
Graph owners must retain all captured tensors themselves.

## Build and validation

Component `router` builds `native/router.asc` to `libdsv41_router.so`; compiler
invocations have a300-second timeout.

```bash
python -m deepseek_v4_1_kernels.build --components router
ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH=. \
  deepseek_v4_1_kernels/.venv/bin/python \
  deepseek_v4_1_kernels/tests/operators/test_router.py \
  --library-dir deepseek_v4_1_kernels/build/native
```

Validation covers M0/1..8/33/257/2049, both384/6 and128/3, correction/no correction,
exact ties, NaN/Inf, negative/underflowed logits, epsilon, output canaries and
nondefault-stream Graph replay changing logits, bias and live-row counts.
Membership must match the independent oracle exactly for the tested cases;
weights use `rtol=2e-6`, `atol=2e-7`, with matching NaNs.

Event baselines are retained locally under `runs/`: five rounds,
30 Graph replays each, median per replay. They include Graph scheduling gaps,
not isolated device-task time. These establish functionality and a baseline;
they do not establish full-model support, quality, or a speedup versus native.
