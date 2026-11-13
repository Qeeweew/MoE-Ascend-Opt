# W8A8 / arch2201

## Persistent blockDim 合同

quant 按 ceil(M/QROWS)×(K/G)×weight_batches；GEMM 按原 blocked/split/rolling/macro 的任务数，保留 tail-wave 计划。
最大 worker 预算保持 constexpr，实际 blockDim 不进入 JIT key。通用规则见
[发射合同](../JIT_HOST_API.md#persistent-blockdim-合同)，本轮资格见
[验收记录](../../docs/native_refactor_validation.md#persistent-blockdim)。

W8A8 uses bare Ascend C APIs and DeepJIT on Ascend 910B. `launch.cpp` prepares
only actual configurations. The stable key contains K/N, independent weight
batches, group size, ND/NZ layout, the selected physical tile/pack/dataflow and
persistent workers. Quantization keys contain K/weight batches/group size,
its finite tile row capacity and queried Vector worker budget. Request M and
activation/scale GM pitch remain runtime. The blocked path computes its 8-row broadcast extent at runtime;
M42/M48 share the same BM48 kernel. A runtime branch inside the BM128 binary
selects full tiles or row subtiles; full tiles use constant instruction extents
without adding a macro, JIT key, or request-size specialization. Worker
budgets come from the queried device. The maximum budget determines the cyclic job stride and bridge layout.
Host task counts bound blockDim; no idle-worker return is needed for those entries.

`W8A8Group.bind()` prepares the selected quantizer/GEMM before Graph capture.
Only the returned `PreparedW8A8` owns the bound input/output and quantization
tensors. The layer's `W8A8Group` must not retain its last eager binding: doing
so pins every layer's prefill activations until its next call. Stream workspace
remains shared independently of those tensors. A weak-reference regression
covers both decode and prefill lifetimes; retained bindings keep their tensors
alive for the caller's Graph lifetime.
Explicit `precompile_w8a8` requires rows, K, N, weight_batches, group_size, nz, bm, bn,
pack, dataflow, quant_rows and gemm_workers; the quantizer queries the same Vector budget as bind(). The public Python
precompiler accepts actual kwargs objects per component; it has no model-shape
defaults. No shape/core Cartesian product or Geometry ID catalogue is compiled.
A thread-local host registry caches observed tuples and their prepared handles;
repeated hot calls construct no strings and perform no compilation or disk work.

BF16 inputs are `[M,K]` or token-major `[M,B,K]`. Quantization produces INT8
`[M,K]` / `[B,M,K]` and raw FP16 scales `[K/G,M]` / `[B,K/G,M]`. FP32 absmax/127
is clamped to 2^-24 and rounded to FP16 before division. INT16 RNE, exact FP16
integer cast and saturated INT8 narrowing preserve ties and endpoints. Inputs
must be finite with representable FP16 scales.

Weights are logical INT8 `[B*N,K]`, ND or C0=32 NZ. FP16 weight scales
`[K/G,B*N]` include startup G/2. Cube computes INT32 group sums; FIX applies
2/G and rounds each group to FP16. Vector multiplies the FP16 scales, accumulates
FP16 partial × FP16 coefficient in FP32, then rounds the final result to BF16.
The private `group_export.h` initializes shared FIX state: the CANN9.1 C++
Fixpipe wrapper inserts a PIPE_FIX barrier per export, serializing independent
C0 slots. The reviewed adapter configures state once and exports with unitFlag3.

| Dataflow | Physical plan and ownership |
| --- | --- |
| blocked | Two B panels and one/two A panels; column or row-split AIV accumulation |
| split | Two K128 INT32 dots per G256 group; fixed two-group UB storage |
| single_a | One A panel when two A/B panels exceed private physical L1 |
| blocked BM128 | Runtime partial final wave split into equal row pieces; capacity strides retained |
| macro | 2×2 product reuse; GM bridge `[AIC,4,4,BM,BN]` |
| rolling | BM16/BN256/P2, complete groups, one output tile per worker; general fallback otherwise |

Rolling is a resource/dataflow predicate, not a B4/model whitelist: K is a
representable ND2NZ stride, K is P2-group aligned and output tiles fit the selected
grid. Other sizes use the existing general paths. Its double A/B L1 panels occupy
278528 bytes; two L0A slots occupy 8192 bytes, one L0B 65536 bytes, two L0C 32768
bytes and each AIV's UB 34688 bytes. It computes 16 padded Vector rows and stores
only live M. This preserves the archived rolling schedule, rather than the
resident-A/K128 split schedule that regressed B4 decode. There is no batch limit.

| Storage | Producer → consumer | Reuse / first-use rule |
| --- | --- | --- |
| Quant raw slots[2] | MTE2 → V | Cast completed; initial slots need no credit |
| Quant output slots[2] | V → MTE3 | Output DMA completed |
| L1 A/B panels | MTE2 → MTE1 | Last L0 import completed |
| L0 A/B | MTE1 → Cube | Consuming MMAD completed |
| GM FP16 bridge | FIX → paired AIV MTE2 | Both readers returned credits |
| UB partial/scales[2] | MTE2 → V | Last FMA completed |
| BF16 output scratch | V → MTE3 | Output credit seeded once, retired at exit |

Each private pipeline names its event/flag IDs and owns initial credits, slot
reuse and final drains. No TPipe/TBuf exists here; `InitSocState()` resets SDK
register defaults without seeding TPipe events. Rolling owns M→MTE1 ID2 for single B0; its preceding wait
also retires the alternating A0 slot before reuse. Ordinary/macro paths retain their own named IDs. Equal
IDs on different pipe pairs are separate resources. Direct set_flag/wait_flag
handles legal pairs absent from HardEvent; no queue-sync object is constructed. Every entry explicitly selects IEEE FLOAT mode and
initializes its matrix state. Compiler auto-sync is disabled only for these
fully explicit entries. Quantizer's local Tile[2] schedule stores live metadata;
stable geometry never writes/copies the incoming readonly packet.

`arena.h` documents the private full-512KiB L1 contract, with SDK/platform
assertions and no KFC/local-scratch services. UB uses the SDK 192KiB−256 budget.
Host/device share legality and workspace formulas. Addresses remain stable for
Graph; payloads update in place. Tail rows/groups and custom legal tiles retain independent-reference tests.
ND2NZ K must fit uint16; padded byte strides must fit uint32.

历史Event/Graph区间不作为本轮性能验收；当前资格见末节。

## 本轮实际几何 / 裸指针迁移方案

保留全部有限数据流的tile、lookahead、unitFlag3、INT32→FP16 group边界、FP16系数与FP32 FMA。
移除Tensor view、BoundArguments重建packet、ND2NZ宽stride逐行兜底与重复配置宏。
ND2NZ源K受uint16约束，由host检查；输出/quant输入的byte stride须适配uint32。
实际M、activation/scale GM pitch及广播extent使用runtime值；物理tile编译，Graph原地更新payload。

| 参数 | 分类/原因 |
|---|---|
| K,N,weight batches,G,BM/BN,pack,ND/NZ,dataflow,QROWS,worker budget | JIT输入；实际绑定shape与选定物理流水 |
| group/panel数、布局offset、slot footprint | 编译期派生；只依赖实际配置 |
| rows、六个GEMM地址/三个quant地址、input/weight/scales内容 | runtime输入；Graph稳定地址与可变内容 |
| 任务总数、tail-wave计划、worker当前tile/group、有效Copy/MMAD extent | runtime派生；保留尾工作与不等长worker任务 |

请求 M、activation/scale GM pitch、8行广播 extent、尾波分片数和完整波边界均为 runtime。
JIT 只绑定 K/N、固定权重组、布局、BM/BN/pack 和 worker 预算；不为请求规模或尾波
增加宏、key 字段或模板。M42/M48 的真实 bind 必须复用同一产物。

| 内存 | offset bytes / 容量 / 生命周期 |
|---|---|
| blocked L1 | A[slot]在slot*BM*pack*G；B从A尾/完整resident-A尾开始，B槽跨度BN*pack*G；MTE1退休才覆写 |
| blocked L0A/B/C | OperandStorage原32KiB/32KiB/64KiB槽跨度；B可整64KiB单槽；unitFlag3管理C槽 |
| blocked UB | BlockedVectorLayout原parts→activation→weight→coefficient→accumulator/output/broadcast；原bank phase与overlays |
| macro L1/L0 | 原双2*BM activation、双2*BN weight，L0两个operand/C槽；四product复用 |
| macro UB/GM | MacroVectorLayout原公式；GM[AIC,4,4,BM,BN] FP16四环 |
| rolling L1/L0/UB | Geometry原公式；L1双A/B、L0A/C双槽、L0B整64KiB单槽、UB双parts/scales |
| quant UB | QuantizeLayout原raw[2]→FP32 value/max/tmp→FP16 rounded→FP32 scales→INT8[2]/FP16 scale[2]→INT16/reduction/broadcast；32B对齐 |
| blocked/rolling GM | [selected worker,2,pack,BM,BN]FP16；FIX发布、两个AIV读后回credit |

| actor/pipe | ID | 首次/复用/退出 |
|---|---|---|
| blocked AIC MTE1→MTE2 / MTE2→MTE1 | A0/1,B2/3 / 0/1 | ordinary seed；split首两次无需credit；最后reader返回，退出按实际token退休 |
| blocked AIC M→MTE1 / MTE1→M | operands3..6 / A-slot0/1 | unitFlag3保C；short-MMAD barrier不变 |
| blocked mode2 | free0/1,ready2/3 | FIX发布GM；两AIV MTE2均退休后回收 |
| macro AIC local / mode2 | MTE1↔MTE2 0/1，M→MTE1 3..6，ready0..3 / free0..3,ready4..7 | 双槽operand、四环GM，原seed/drain |
| rolling AIC local | A0/1,B2 M→MTE1；A0/1,B2/3 MTE1→MTE2 | 首次无需credit，仅后继发token，原尾部drain |
| AIV MTE2↔V | blocked0/1；macro AS0/1、WS2/3、parts4/5 | AS末BRCB、WS末系数mul、parts末FMA后归还；退出消费 |
| AIV V↔MTE3 | 输出0，half1；quant slots0/1 | 单/双输出slot原协议；不隐藏同步 |
| quant MTE2↔V | slots0/1，padding2 | Cast/FMA后回收；新分配无token |
| actor最终producer→S | blocked0、rolling/quant7 | 原actor实际依赖逐pipe退休 |

验证顺序：当前源码自查→独立数值/改变输入权重scale的Graph/canary→普通msprof匹配产物A/B。
历史性能记录不能赋予本轮代码资格。

## HEAD 流水恢复与验证

保持 O2 和 auto-sync off；优化等级不参与本轮修复。恢复 HEAD 的 macro 左右B panel
分别双槽、product3→0、末K group逐product Cast/Store、L1末operand import后归还，
bridge credit在首MMAD后/首FIX前等待。删除多余A0[1]回收、末product无新operand的
MTE1→M，以及新增的partial lookahead和无条件FMA后barrier；末组Cast前保留PIPE_V。

AS/WS/partial分别持有独立双槽ready/credit，避免合并scale等待拖延BRCB或提前阻塞复用。
AS按HEAD使用byte-length的`asc_copy_gm2ub_align`，其余完整块导入保留原copy指令；
不将两种SDK DMA入口仅凭对齐相同就视为同一条指令；当前align版本已完成独立A/B。
BF16 output scratch的MTE3→V ID1延迟至下次Cast前消费，退出退休；FP32 total跨tile
复用由Vector barrier保护。macro入口使用裸C API、逻辑AIC/AIV索引、公开跨核flag、
asc_init与IEEE bit48，AIC显式关闭atomic并清Load3D padding/boundary。

Rolling的单B0等待已退休交替A0，不再重复发A0回收。单batch且占满worker预算的decode
恢复HEAD ordinary blocked入口，其他rolling选择保留。未修改分块、数值边界或编译等级。

真实七投影M6/M2048的独立整数分组参考、精确Q/scale及两组改变激活的Graph均通过。
性能仍逐项报告：原完整跨进程ABBA及共享地址HEAD AF/native交替AB/BA互相补充，
不跨上下文平均掩盖回退。共享地址adapter仅加载固定AF二进制，双方共用输入/输出/
量化scratch/GM bridge，按当前collector stream发射，不引入生产AF依赖。
结果、固定产物身份与测量误差判断见[验收说明](../../docs/native_refactor_validation.md)。

最终共享地址结果：decode七项GEMM基本无回退；prefill wo_a快约17.2%，wo_b持平，
wq_a约+1.98%（+1.38μs）、shared down约+2.13%（+2.85μs），其他项持平或更快。
按用户允许测量误差的标准接受这两项小残差，不宣称所有阶段严格≤1%。
align版本正确性/固定输入Graph通过，变更激活的prefill Graph由相同最终产物验证。
原始记录在 `runs/perf_fix_20261109/perf/r12_shared/w8a8_prefill/`；所有阶段和顺序均保留。

固定worker预算后，rolling/blocked选择按实际N tile数是否占满预算判断，不能继续比较恒等的workers与Arguments.cores。保持已有两条流水与constexpr最大worker预算，实际blockDim按任务槽数裁剪；对应数值/Graph和性能已复验，原始正差及范围见[最终验收](../../docs/native_refactor_validation.md)。
