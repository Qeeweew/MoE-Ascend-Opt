# DeepSeek V4.1 INT8 QLI on 910B

`ops.qli.py` provides a standalone INT8 Lightning Indexer, copied from the
vllm-ascend arch22 implementation at commit
`2581a69bcc16ee6af56e72985a15799bb5f61808`. The arithmetic headers are unchanged;
`native/qli/vendor/qli/SOURCE.json` records source paths and SHA256 hashes, and
original copyright/license notices are retained. SDK programming references are
`reference/cann-source/asc-devkit-public-v9.1.0/include` and `impl`.

The local wrapper derives query-tile ranges from `blockIdx` and live device
Cu/length/residual tensors. It does not generate or upload a CPU scheduling
table. An arithmetic estimate of causal K work balances contiguous tile ranges
without scanning every query tile. Empty-K requests are indivisible clear
tasks and use their actual TND row range, including candidate output, instead
of the upstream all-empty `B*maxQ` fallback. These decisions run during replay.

The port is independently callable. It does not modify SGLang, register ACLNN
operators, import a vLLM extension, or compile during inference.

## Deliberately narrow ABI

- Ascend 910B, INT8 queries/keys, 32 query heads, one KV head, head dimension128.
- Query TND `[M,32,128]`; paged key `[physical_pages,page_size,128]`.
  Physical page strides may contain padding; inner two key dimensions are dense.
- FP16 head weights/query scales `[M,32]`, key scales `[physical_pages,page_size]`.
  This is the upstream INT8 operator ABI; FP8 is not used. Callers converting
  BF16 projections/scales must do that explicitly. FP16 scale under/overflow
  outside the intended Indexer range is not silently handled by this port.
- Compressed K lengths on CPU, ratio1/2, residual in `[0,ratio)`.
- Causal, right-aligned query suffix; topk512. Output is `[M,512]` INT32 local
  compressed-K positions, with unreachable/padded positions equal to `-1`.
- Candidate source/consumer use 2048 candidate block IDs per query, blocksize8.
  Source always pins the newest reachable block first. Candidate IDs are local
  block positions and do not include an attention cache address offset.
- A plan has fixed request count and total query rows. Its `update()` method can
  change per-request row partitions, lengths, residual and page IDs without
  changing any NPU tensor address. No fixed batch-size upper bound is imposed.

Query row `j` of a request with `m` query rows can see
`max(0, floor((compressed_length * ratio + residual - m + j + 1) / ratio))`
compressed keys. This assumes the rows are a contiguous suffix of the original
sequence. Earlier/missing rows need a separate plan or adapter.

The arithmetic preserves the upstream numerical steps: integer128-element QK
dot; ReLU and `1/1024` conversion to FP16; FP16 multiplication of head weight
and Q scale; FP32 head reduction and multiplication by K scale; topk sorting.
The global factor `1/1024` preserves ranking. This is not an exact INT32-to-FP32
QK score path. Candidate consumer demotes reachable noncandidate scores to
`-1e30`, so they can fill the result when fewer than512 candidate keys are
reachable; it does not convert those positions to `-1`.

## Usage

Build explicitly, then load the resulting directory:

```bash
python -m deepseek_v4_1_kernels.build --components qli \
  --output deepseek_v4_1_kernels/build/native
```

```python
from deepseek_v4_1_kernels.ops.qli import QLIPlan

# CPU metadata. The page table maps request-local pages to physical K pages.
plan = QLIPlan(
    [0, 6],
    [16384],
    pages_cpu,
    ratio=2,
    residual=[0],
    candidate_mode="off",
    library_dir=".../build/native",
)
indices, _ = plan.run(
    q_int8, paged_k_int8, weights_fp16, q_scale_fp16, paged_k_scale_fp16
)
```

`run(..., out=indices_out, candidate_out=candidates_out)` accepts contiguous
external outputs. Inputs, output, candidate output and workspace must not
alias. By default the plan owns output and scratch. It also retains the last
input references and records the current stream for allocator safety.

One plan cannot execute concurrently in independent streams because its
workspace and outputs are shared. The caller must establish ordering when
moving a plan across streams. `update()` runs only outside Graph capture and
performs one packed blocking CPU-to-NPU copy; all previous readers must have completed
before metadata is overwritten. It adds no implicit all-device synchronization.
The plan owns pinned upload storage. Unchanged pages are not recopied.

Serving backends can call `bind_metadata(cu, lengths, pages, residual=...,
page_count=...)` before capture to borrow stable INT32 device views instead.
The owner guarantees valid Cu, causal lengths, compression residuals and page
IDs, and updates them in stream order. `page_count` is the allocator's physical
K page capacity; `run()` still checks the K/scale storage capacity. Bound plans
do not call `update()` and do not read device values on the host. SGLang uses
this interface with its existing bucket buffers; serial Indexer layers reuse
three plans keyed by ratio/candidate mode, including their scratch and outputs.

For Graph, warm the custom launch before capture, call only `run()` inside
capture, and keep the plan plus all captured input/output tensors alive until
the Graph is destroyed. Host tiling is copied by value to the kernel launch;
the extension accepts integer tiling fields, with no host pointer crossing Python. Captured tensor arguments
stay fixed: update tensor contents in place. Later eager calls that overwrite
the plan's last-input references do not extend the lifetime of earlier Graph
inputs; the Graph owner must retain those inputs itself.

## Validation

On this machine: 910B3,20 Cube cores/40 Vector cores, CANN9.1, Torch2.10.
NPU0 used in isolation. There were no device faults during verification.

```bash
ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH=. \
  deepseek_v4_1_kernels/.venv/bin/python \
  deepseek_v4_1_kernels/tests/operators/test_qli.py \
  --library-dir deepseek_v4_1_kernels/build/native
```

The test uses a separate CPU oracle with INT64 dots, explicit FP16 rounding
and FP64 head summation. Every selected score/rank is checked, allowing only
FP32 reduction error (`rtol=2e-5`, `atol=2e-7`), not an arbitrary index hit rate.
Coverage includes M1..8 (including6), M33/M129, ratio1/2, variable/empty requests,
empty K/query rows, padded page strides, 20K compressed context, source and
consumer modes, output/workspace canaries, three Graph modes, changed inputs
and length/residual/candidate replay, a source-to-consumer Graph chain, and
all-empty/nonempty K transitions with poisoned outputs and canaries. Additional
checks cover signed head weights, full INT8 range, page sizes16/64/256,
empty request batches, invalid CPU metadata and output alias rejection.

This establishes an independent operator, not full-model SGLang compatibility
or model quality. CPU metadata generation/copy and INT8 activation quantization
are outside the device-kernel timing.

## Current performance and limitations

2026-10-28, physical NPU6 (910B3), one request, candidate off, H32/D128,
page128 and20 Cube cores. Five timing rounds,30 Graph replays per round
(five for8192 rows), median event time. Excludes INT8 quantization and metadata
updates; includes QK, ReLU, head reduction, key-scale application and topk.

| Query rows | Compressed K | Previous host-table kernel, ms | Direct device ranges, ms |
|---:|---:|---:|---:|
|1|16384|0.05893|0.05713|
|6|16384|0.09871|0.09901|
|128|16384|0.19469|0.18561|
|8192|8192|3.01887|2.63798|

The arithmetic keeps the 910B `supportFd=false` contract: each four-query row group
is assigned to one Cube. Small decode therefore uses only one/two active Cubes
for1/6 rows despite launching20 blocks. Candidate consumer also computes full
QK before masking candidates, so it is not sparse QK acceleration. Enabling
split-K/flash-decode without adapting candidate reductions is unsafe and is
not part of this port. These measurements qualify the scheduling change;
they do not establish competitive attention performance or end-to-end gains.
