# Native MXFP4 MoE for 910B

Independent Ascend C implementation using public Catlass Cube components.
It does not replace the production AscendFlow/SGLang path or invoke CANN/Torch
grouped matmul. The default uses the generic Catlass pipeline; build features
are empty. Weights stay compressed permanently, with bounded per-core decoded
panels in GM.

## Build and use

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
PYTHONPATH=.:moe_ascend_npu deepseek_v4_1_kernels/.venv/bin/python \
  -m deepseek_v4_1_kernels.builders.mxfp4_moe_native \
  --output runs/native_mxfp4_build
```

The manifest names an immutable content-addressed library. Source-keyed build
directories and published libraries are separate. `--catlass` selects another
Catlass checkout. `NativeMXFP4(library).bind(X,P,S2,routing,out=Y)` returns a
prepared callable retaining all buffers. It launches on the current stream
without allocation, packing, dtype conversion, communication or routing readback.
Bind and reserve workspace before Graph capture; addresses remain stable on replay.

## Tensor and execution contract

- X[capacity,K] and Y[capacity,N] are contiguous ND FP16, with FP32 GEMM
  accumulation. K is positive and divisible by 32; N is positive and divisible
  by 64. There is no fixed token-count limit beyond indexing/allocation limits.
- Startup packing converts checkpoint E2M1 bytes and E8M0 scales without
  expanding permanent weights. E8M0 exponents 104..143 are accepted.
- Format 1 packed ranks are [E,N/PN,K/16,PN/16,16N,16K], with PN128 when
  N%128==0 and PN64 otherwise. Physical storage is int32[E,K*N/8]. Scales
  are exact FP16 S/2 in [E,N/PN,K/32,PN], physically FP16[E,K*N/32]. This
  format is distinct from AscendFlow v2.
- Device int64 metadata contains [active,total_rows,status,1], then active
  [expert,begin,rows,0] entries. Ranges are valid, contiguous, non-overlapping
  and sorted by row. Empty experts are omitted. Nonzero status is a no-op.
  GroupList cumulative exclusive ends without a leading zero are also supported.
- Every routed row is computed; unused output capacity is untouched. Default
  BM is selected from actual device total/active counts, clamped to 16..256.
  Explicit BM16/32/64/128/256 is supported. BM1 is an explicit experimental
  vector reference path and is excluded from automatic selection.
- Default BN is 128 when N%128==0, otherwise 64. Explicit BN256 requires
  BM<=128. BN64 uses K512 for BM<=128 and K256 for BM256; BN128 uses K256.
  K288 stays in one panel for BN64/128. Default BN256 uses K128.
- SwiGLU is SiLU(min(gate,10))*clamp(up,-10,10), computed in FP32 with an
  FP16 handoff. Model BF16 conversion, routing and combination belong to the caller.

Two non-default options remain: `--features wide_panel` uses K256 for explicit
BN256 with a 4096-element decode micro-panel; `--features wide_panel auto_bn256`
also selects BN256/K256 for actual BM16/32/64 when K and N are divisible by 256.
BM128/256 and K288 keep their default paths. Explicit BN always overrides auto.
The interface checks library capability bits before submitting automatic mode
and reserves the largest possible mailbox before capture (256 KiB/Cube core).
These options do not add synchronization resources or cache aliases. They
have numerical/Graph evidence from the earlier candidate
combination; the cleaned generic-pipeline combination has offline build/CPU
checks only and needs its own device acceptance.

## Acceptance and limits

CPU format, independent numerical broadcast/reduction and FFI/workspace checks:

```bash
PYTHONPATH=. deepseek_v4_1_kernels/.venv/bin/python \
  -m deepseek_v4_1_kernels.tests.operators.test_mxfp4_moe_native
```

For a library on an explicitly assigned physical NPU, set `physical` first:

```bash
ASCEND_RT_VISIBLE_DEVICES="$physical" ASCEND_DEVICE_ID=0 PYTHONPATH=.:moe_ascend_npu \
  deepseek_v4_1_kernels/.venv/bin/python \
  -m deepseek_v4_1_kernels.tests.operators.test_mxfp4_moe_native \
  --library runs/native_mxfp4_build --full-suite --topologies 8 1 \
  --output runs/native_mxfp4_correctness/result.json
```

The full suite covers independent FP64 references, capacity canaries, real
TP8/EP8 shapes, explicit tiles, GroupList, activation widths/tails and changing
inputs/metadata in Graph. Eligible optional libraries also cross automatic BN
thresholds without replacing workspace. `--quick` restricts small-shape checks;
`--large-only` and `--activation-only` run individual groups.

The generic baseline has independent numerical/Graph acceptance. Its measured
synthetic balanced B32768/A384 local up/activation/down totals are 16.53 ms
versus AF 20.85 ms at TP8, and 7.80 ms versus AF 7.37 ms at EP8. Small decode
and other route distributions can regress. These results exclude routing,
gather/combine, HCCL, packing and production serving. The cleaned rebuild is
source-equivalent in baseline computation, but has not been rerun on NPU.

Performance uses `benchmarks.mxfp4_moe_native` under msprof kernel replay with
BasicInfo, warm-up=0 and kernel-name=*mxfp4*. `--points BATCH:ACTIVE ...`
specifies an exact finite list; each point invokes each implementation once.
`--match-af-geometry` matches per-projection BM/BN to the unchanged AF policy;
`--native-auto` uses actual native defaults and reports geometry differences.
K-step matching is reported separately. Raw measurements, frozen comparisons
and profiler output belong under ignored runs/. Serving integration and a
general performance advantage remain unqualified.
