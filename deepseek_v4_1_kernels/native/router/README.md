# Router

`Router(logits, bias)` 只做全局 TopK；`Router.route(...)` 为 **TopK + 一个
`route_bucket`**，全局规划、CPU offload prefill 和 resident EP 共用六字段
`RoutingPlan`。没有额外 plan kernel。完整 Python 合同见 [router.md](../../docs/router.md)。

每行 `sqrt(softplus(logits))`，bias 只影响选集，原始 score 归一化后乘 factor。
EP 只在全局 TopK 之后过滤，不重新归一化。本地 ID 无效为 -1，weight 保持全局值。
专家内 slot 顺序稳定，重复 slot 保留；order/metadata 未使用后缀不写。

## 同一条数据流

所有 M 使用相同代码、同一 UB 布局和以下步骤，不按大小输入切换算法：

1. 每核处理连续 slot shard，在 UB 统计直方图并写本地 IDs。
2. 发布 per-worker histogram，经一次公开 FFTS 核间同步；Vector 归约 counts、
   整数 prefix，得到全局 offsets 和各核目的位置。Vector 压缩非空专家，核0发布 metadata。
3. 每核负责连续专家区间，Vector比较并稳定压缩slot；INT32索引在私有UB内按专家
   拼接为INT32有界输出流，满tile/尾tile精确DMA。所有M使用同一逻辑，避免逐专家碎片DMA。
   没有Scalar GM scatter、原子或软件忙等。

实际 blockDim 为 `min(worker_budget,max(1,ceil(slots/8)))`；8 是一个 INT32 DMA block。只有发射核数、循环次数、尾部 extent 变化，M 不进入 JIT key。Graph 用捕获容量
确定发射核数，replay 只原地改 live、路由等设备内容。空输入仍发布合法空表。

TopK使用`asc_bitsort`一次处理多行32元素段、`asc_mrgsort4`归并；K<=64，
每行选中分数和IDs各256B。不反复求最大值，不由Scalar取winner。
TopK 的 softplus/sqrt、选中分数 gather、reduce sum、epsilon、div、factor 和无效行清零
全部使用 Vector。Scalar 仅负责整数索引、控制及常量写入，没有逐元素浮点累加或归一化。

## 参数

| 字段 | 分类 | 原因 |
|---|---|---|
| TopK E/K、DP presence/dtype、最大 workers | JIT | 稳定几何与指令/资源 |
| bucket E、最大 workers | JIT | 专家表和资源预算 |
| tile/表 pitch、UB offsets | 编译期派生 | 从几何和 arch2201 对齐合同派生 |
| M、DP stride、first、地址、实际 workers | runtime | JIT 跨请求复用；一次 Graph 绑定后固定 |
| live、logits、bias、IDs、weights 内容 | runtime | 固定地址原地更新后 replay |
| counts/offsets/order/metadata | runtime 派生 | 全局/EP 相同合同 |

## 内存

GM workspace 为 INT32 `[worker_budget,align16(E)]` histogram，以及 route 调用时的
临时全局 TopK IDs `[M,K]`；只读取本次实际发射的 histogram 行。bind/capture 前分配，
Graph 生命周期内不变址。无 fragments/local ranks。

bucket：`C=8192`，`P=align64(E)`，`B=4P`；无 L1/L0。各阶段在完整退休后复用UB。

| 阶段 / span | byte offset | bytes / 生命周期 |
|---|---|---|
| 统计 IDs / histogram | 0 / 4C | 4C / B；导入→Scalar整数计数/本地化→DMA |
| 归约 input / counts / starts | 0 / 4B / 5B | 4B / B / B；四行histogram→Vector Add→exclusive prefix |
| prefix A/B | 6B / 8B | 各2B；零head+prefix tail，退休head复用active专家表 |
| 专家indices / byte indices / gather地址或mask | 10B / 11B / 12B | 各B；Vector索引/scan/active压缩 |
| offsets / metadata | 13B / offsets span末尾 | align32(4(E+1)) / 16(E+1)；核0发布后退休 |
| order IDs / indices / compact | 0 / 4C / 8C | 各4C；Vector compare→stable compact |
| INT32输出流 / mask | 12C / 16C | 4C / C/8；对齐head的Scalar整数拷贝、Vector gather拼接→精确DMA及回收 |
| 自有非空专家表 | max(16C+C/8,metadata末尾) | 实际专家记录；归约后一直存活到order结束 |

host/device 共用 `bucket_layout.h` 的资源公式，prepare 检查 UB 预算。TopK 的
`ArenaLayout` 保留双输入槽；选中分数按DMA block补齐，整数gather地址负责收集/打包，避免
Scalar浮点。权重reduce只读有效top-k，打包后精确写回 `[M,K]`。

## 事件与退休

所有事件使用静态 ID0，同一 pipe 对顺序复用；TopK 原双输入槽仍各自拥有 ready/reuse。

| actor / pipe | 保护的生命周期 |
|---|---|
| MTE2→S、S→MTE3、MTE3→MTE2 | IDs导入、整数本地化、导出及下tile覆盖 |
| FFTS `asc_sync_inter_arrive(PIPE_MTE3,0)` / `wait(PIPE_S,0)` | histogram DMA发布后，全核归约读取前；恰好一对 |
| MTE2→V、V→MTE2 | 四行histogram流式导入与槽回收 |
| S→V、V→S | 整数histogram/索引种子、scan、active压缩、整数表的交接 |
| S→MTE3、MTE3→S | 核0紧凑表发布及退出退休 |
| S→MTE3、MTE3→S | Vector compare/compact→Scalar整数拼接；满tile/尾tile精确DMA→输出span回收 |
| V→MTE2、V→S | tile结束，IDs和Scalar表复用 |

## 验收

ABI21 已通过：1,830 项分桶 eager/改变路由 Graph 检查（含空输入、重复 slot、
非本地 ID、canary、M=131073）、130 项完整 Router、96 项运行时几何/Graph
（含 TOP_K=64）、240 项有限值边界、46 项 INT32 AICPU metadata 检查。
真实 resident MoE 的32项改变路由 Graph 检查、CPU offload prefill 的
M=1/6/33/129/1025 串联与 SGLang adapter 检查通过；默认完整库另通过 resident Graph 复验。

普通 msprof 对照已提交实现，33项面板、物理NPU7、seed6241、warmup16、samples32，
两轮AB/BA均保留。遵循用户最新要求，低于10us的任务不追优化；其余调用的设备任务和
均未回退，含EP8 decode/prefill、global和96/192个本地专家。原始小任务正差仍保留，
不以面板均值掩盖。单次调用始终只有TopK + bucket两个任务，没有plan任务。
全模型16K新采集见根目录profiling文档，不以历史结果替代。

原始数据与不可覆盖的构建身份位于忽略目录 `runs/moe-fused-bucket-20261114/`，
最终两轮为 `perf-int32-v2-b1/b2` 对 `perf-int32-a1/perf-int32-v2-a2`；
通用比较保留所有差值，`acceptance-int32.json` 单独应用10us验收范围。
