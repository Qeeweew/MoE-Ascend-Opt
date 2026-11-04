# Independent CED tail maps and row movement on910B

`ops.ced.py::CED` provides per-request tail metadata plus byte-exact row gather and
scatter for BF16 residuals, FP32 mHC state, INT32 route/candidate metadata and
INT64 positions. This is an operator library; it does not switch decoder layers
or claim that full CED inference has been connected.

The audited checkpoint's last KV source is layer20, so the proposed model
adapter will switch after21 complete layers. These primitives implement only
the per-request row selection needed at that boundary. Source KV/index caches
and their full lengths must remain intact; cutting query rows does not truncate
those caches. Runtime integration must also handle pending mHC values, SWA
visibility, candidate rows, positions, DSpark state and logprob restrictions.

## Metadata contract

```python
from deepseek_v4_1_kernels.ops.ced import CED, TailMetadata, tail_capacity

ops = CED(library_dir=".../build/native")
# CPU scheduler already knows cu; this helper never reads a device tensor.
capacity = tail_capacity(cu_cpu, window=128)
metadata = ops.metadata(cu_device, window=128, capacity=capacity)
rows, tail_cu, request_ids, live_count = metadata
```

Input `cu_device` is contiguous INT32 `[requests+1]`, monotonic, starting at0,
and describes packed extending query rows. For each request b, retain the final
`min(cu[b+1]-cu[b],window)` input rows, in increasing request/row order.

`TailMetadata` contains:

- `row_map`: INT32 `[capacity]`, original packed row indices; spare capacity=-1.
- `tail_cu`: INT32 `[requests+1]`, compact per-request tail prefix counts.
- `request_ids`: INT32 `[capacity]`, request IDs; spare capacity=-1.
- `live_count`: device INT32 `[1]`, count of valid prefix rows.

`metadata(...,out=existing_metadata)` reuses every output address. Capacity
defaults to `requests*window`, suitable for fixed Graph buffers. Eager prefill
can pass the compact capacity known by the CPU scheduler, avoiding128 fabricated
rows for a short prompt. No `.item()` or device-to-host read is used in the
operator path. Request count, capacity and window are captured launch constants;
cu contents can change before replay.

If capacity is insufficient, no partial tail is published: row_map/request_ids
remain entirely -1, tail_cu is zero and live_count is **negative required count**.
This is an explicit invalid-capacity result. The CPU scheduler should prevent
it by supplying sufficient capacity; Graph consumers must treat live_count<0 as
an error/dummy state. Counts and row indices follow an INT32 contract. There is
no fixed request/token batch-size cap.

Metadata generation currently uses one Vector core, which gives deterministic
prefix construction and avoids partial32-byte metadata write races. This is
small in the intended low-request-count case; parallel metadata generation is
an explicit large-request-count tuning opportunity.

## Data movement

```python
tail_residual = ops.gather(residual_bf16, rows)
tail_pending = ops.gather(pending_mhc_fp32, rows)
tail_positions = ops.gather(original_positions_int64, rows, fill=-1)
ops.scatter(updated_tail, rows, original_storage)
```

The row axis is the first axis; arbitrary contiguous trailing shape is copied
without conversion. Out-of-range/negative gather indices produce zero rows,
or integer -1 when `fill=-1`. Scatter skips invalid indices and **preserves all
unselected destination rows**. Repeated destinations use the last update row.
The input and destination must not alias. Explicit `out=` gather buffers are
supported for Graph.

In particular, Graph padding row_map=-1 cannot write request state. A zeroed
padded gather row is only a placeholder; adapters must still pass valid-row
metadata to attention, routing, history and other stateful consumers.

Copies use4096-byte UB tiles and DataCopyPad tails. Worker ownership groups
rows until the output byte boundary aligns to32 bytes; this prevents partial
row stores from racing for small fields such as topk6 INT32 IDs. Scatter owns
destination row groups and scans updates in source order. That scan is linear
per worker; replacing it with a precomputed ownership schedule can improve
large random-update workloads.

Calls enqueue on the current stream, record allocator streams and use no
implicit device synchronization. All captured storage and the CED object must
outlive its Graph. Caller code establishes ordering across streams and retains
all captured inputs/outputs; the object itself retains only the last call's
references.

## Audit and verification

Semantic references read without modification:

- `/sgl-workspace/sglang/python/sglang/srt/models/deepseek_common/decoder_swa_bounded_replay.py`
  for compact per-rank late rows and eager/Graph boundaries; source SHA256
  `657ca70c98d010275dccb144674b69d6456c1b37da50af4d221db63a5ef54d49`.
- The detailed CED state contract is in `FULL_CHAIN_DESIGN.md`, section7.
- Ascend C API contracts are read from the local asc-devkit9.1 GlobalTensor,
  TPipe/event, ArithProgression, Duplicate and DataCopyPad implementation.

Component `ced` builds `native/ced/ced.asc` into `libdsv41_kernels.so`. Every compiler
invocation has a300-second timeout.

```bash
python -m deepseek_v4_1_kernels.build --components ced
ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH=. \
  deepseek_v4_1_kernels/.venv/bin/python \
  deepseek_v4_1_kernels/tests/operators/test_ced.py \
  --library-dir deepseek_v4_1_kernels/build/native
```

On NPU0/910B3,142 cases passed: empty requests/batches, M1..8, window1/128/257,
127/128/129 boundaries, long requests and variable multi-request tails, compact
and Graph capacities, capacity errors, four dtypes, partial cache-line rows,
large `[4,5120]` mHC rows, duplicates/OOB indices, preserved unselected rows and
canaries. A nondefault-stream Graph replays metadata→BF16/mHC/position gather→
scatter while changing cu and input contents, including all-empty query tails.
Dummy rows leave the destination state unchanged. No device faults occurred.

Event baselines are retained locally under `runs/`: five rounds of30 Graph
replays, median per replay. For one8192-row request retaining128 BF16 `[4,5120]`
rows, metadata/gather/scatter measured15.11/24.43/26.43us respectively. These
include Graph scheduling gaps and are not isolated device-task measurements.
