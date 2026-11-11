# DeepSeek V4.1 INT8 QLI on 910B

`ops.qli.py` provides a project-owned Ascend C C++ lightning indexer through
DeepJIT. Production code includes no vllm-ascend kernel, metadata, inheritance
or vendor runtime. SDK references are the local CANN9.1 headers and
`reference/cann-source/asc-devkit-public-v9.1.0`. The previous pinned arch22
implementation is retained only as an ignored numerical/performance baseline.

Live device Cu/length/residual/page metadata determines query/K tasks during
replay. The implementation does not upload a host scheduling table. Empty
requests clear their actual output rows and own no synchronization tokens.
The operator is independently callable; SGLang source remains unchanged.

## Runtime ABI

- Ascend 910B, INT8 queries/keys and one KV head. Heads are a multiple of16,
  at most128; depth is a multiple of32, at most512. Geometry admission derives
  from L0 resource budgets. Heads/depth bind the actual DeepJIT configuration;
  these limits do not pre-expand a matrix of compiled variants.
- Query TND `[M,heads,depth]`; paged key `[physical_pages,page_size,depth]`.
  Physical page strides may contain padding; inner two key dimensions are dense.
- FP16 head weights/query scales `[M,heads]`, key scales `[physical_pages,page_size]`.
  This is the INT8 operator ABI; FP8 is not used. Callers converting
  BF16 projections/scales must do that explicitly. FP16 scale under/overflow
  outside the intended Indexer range is not silently handled by this operator.
- Compressed K lengths on CPU, ratio1/2, residual in `[0,ratio)`.
- Causal, right-aligned query suffix; top-k is a multiple of8, at most2048
  (default512). Output is `[M,topk]` INT32 local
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

The arithmetic preserves the documented numerical steps: integer depth-element QK
dot; ReLU and `1/1024` conversion to FP16; FP16 multiplication of head weight
and Q scale; FP32 head reduction and multiplication by K scale; topk sorting.
The global factor `1/1024` preserves ranking. This is not an exact INT32-to-FP32
QK score path. Candidate consumer demotes reachable noncandidate scores to
`-1e30`, so they can fill the result when fewer than top-k candidate keys are
reachable; it does not convert those positions to `-1`.

## Usage

Build the host dispatcher explicitly, then create plans before capture.
Each plan prepares only its actual heads/depth/query-tile/top-k/mode entries;
its first construction may compile those entries. Warm the launch before Graph
capture. No compilation or configuration-map construction belongs in replay:

```bash
python -m deepseek_v4_1_kernels.builders.native --components qli \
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
    heads=32, depth=128, topk=512,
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

## Pipeline and qualification

Rows/batch capacity, heads, depth, top-k, candidate mode, physical page strides
and the selected worker budget enter the bind-time DeepJIT key. Query tile
rows and K partitions are derived at compile time from that plan. Cu, valid
lengths, page IDs, compression residual and candidate contents remain runtime.
The device receives thirteen addresses; the 56-byte Config is host-only.
The current unified host extension requires ABI19, including batched preparation;
older host libraries must be rebuilt. QLI's device packet is unchanged from ABI18.

Resource formulas derive the actual Cube key tile. When both task-invariant
left operands fit, Q and diagonal head weights remain in disjoint A0 spans;
QK/head right operands also use disjoint B0 spans. Two L1 key buffers prefetch
one tile ahead, and two ReLU buffers permit QK(i) before head(i-1). Complete
QK tiles have constant instruction fields while tail extents stay dynamic.
The largest legal A0 geometry uses the shared-operand schedule. All required
short-MMAD fences remain. See `../native/qli/README.md` for exact budgets,
event producers/consumers and buffer lifetimes.

The score ring spans task boundaries so one-chunk prefill tasks overlap Cube
work with the preceding task's Vector ranking. A weight-import credit allows
the vector lookahead to prepare the next nonempty task in one fixed GM span;
MTE3→V separately retires its UB scratch reader. K partitions fill one core
wave using floor(cores/query_groups), bounded by available2048-token chunks.
A separate AIV merge launch establishes global K-partition publication.
Consumer mode computes full QK before candidate filtering.

The independent reference uses INT64 dots, explicit FP16 rounding and FP64
head sums. Checks cover selected score/rank validity, signed weights/ReLU,
INT8 extrema, top-k8/520/2048, noncontiguous physical page strides, page
sizes16/48/80, candidate duplicates/unordered/invalid IDs, source ties and
ordered truncation beyond2048 blocks, changing Cu/length/residual/pages,
empty/nonempty Graph replay, poisoned outputs, canaries and stable addresses.
Resource cases include H80/D160, H128/D480 exactly filling A0, H128/D512
shared-operand fallback, N336's32-key chunk tail and K2049/4097 boundaries.
They qualify this independent operator, not full-model quality or encoder replay.

2026-11-08 performance qualification used physical NPU7 (910B3,20 Cube/
40 Vector cores), H32/D128, page128, top-k512. The baseline was the optimized
pinned vendor ELF SHA256 `c30b2fe9…`, with its original84-byte packet and
adaptive query tile; it was not the earlier slower fixed-tile build.
Both versions used matched inputs, metadata and stream, sharing one guarded
workspace base sized to max(old_required,new_required). They used their own
ABI layouts serially; required sizes and addresses remain in the reports. Numerical checks and complete before/after Graph-to-eager
output comparisons preceded and followed measurement. For1024 rows, the
independent score oracle checked67 predeclared rows; every output row also
passed range/uniqueness checks and full Graph-to-own-eager comparison.

Each of12 resident workloads ran eager and Graph in four predeclared contexts
(AB/BA/BA/AB),61 paired samples per context,20 calls per sample. Each context
uses the median paired relative delta; the reported delta is the equally
weighted median of the four context medians. All24 cases improved and all
hierarchical95% intervals lie below zero, satisfying the per-workload1%
regression threshold. Side medians below are medians of context medians;
their ratio is not substituted for the paired estimator.

| Rows per request | Requests | K | Mode | Graph old→new µs | Paired change |
|---:|---:|---:|:---|---:|---:|
|1|1|16384|off|44.21→22.94|-48.14%|
|1|1|16384|source|56.22→36.21|-35.70%|
|1|1|16384|consumer|211.51→27.28|-87.09%|
|6|1|16384|off|45.48→29.46|-35.11%|
|6|1|16384|source|57.27→38.27|-33.58%|
|6|1|16384|consumer|212.17→42.39|-80.01%|
|128|1|16384|off|171.84→158.98|-7.34%|
|128|1|16384|source|189.63→179.05|-5.59%|
|128|1|16384|consumer|799.39→280.45|-64.92%|
|6|3|16384|off|47.18→45.62|-3.14%|
|1024|1|2048|off|130.16→125.23|-3.35%|
|6|1|131072|off|241.67→97.17|-59.81%|

The measured scope includes FP16 weight×Qscale, INT8 QK, conversion/ReLU,
head reduction, FP32 Kscale, candidate handling and token/block ranking,
including the merge launch when partitioned. Metadata construction/copy,
activation quantization, compilation and input transfers are excluded.
Eager samples retain host submission gaps. These operator results do not
establish task quality, general serving gains or model-wide speedups.
Raw pairs, all contexts, absolute medians, intervals and immutable identities
remain in ignored `runs/native_refactor_v17/qli-qualified-floor/` artifacts.

PMU on physical NPU4 isolated the one-chunk prefill regression: before
cross-task overlap,1024/K2048 took about207µs despite less per-pipe work than
the124µs baseline. Cross-task scheduling reduced the measured PMU task to
about122µs. Pipe durations overlap and must not be added. Decode K partitioning
uses8 active Cubes for T1 and18 for T6 (split3), versus1 and6 in the baseline;
T128 uses20. Precision-specific useful/issued work ledgers remain separate:
for T6/K16384, INT8 QK useful805.183M/issued805.306M operations and FP16 head
useful6.290M/issued100.663M FLOPs. FP16 head computation includes padded16-row
outputs. FP32 Kscale is a separate stage. There is no calibrated18-/8-Cube
roof claim; GM-front counters include L2 hits and do not measure physical HBM
traffic. The restored overlap is supported by source dependencies and matched
PMU, rather than attributed to constexpr binding alone.
