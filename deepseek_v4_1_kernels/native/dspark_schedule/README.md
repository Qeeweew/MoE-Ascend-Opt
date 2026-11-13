# DSpark verification schedule

## Persistent blockDim 合同

按 ceil(rows/kRequestGroup)，仍覆盖 padding 行。
最大 worker 预算保持 constexpr，实际 blockDim 不进入 JIT key。通用规则见
[发射合同](../JIT_HOST_API.md#persistent-blockdim-合同)，本轮资格见
[验收记录](../../docs/native_refactor_validation.md#persistent-blockdim)。

两个 AIV DeepJIT entry：逐 request FP32 sequential survival 与全局稳定 rank/length。
gamma/workspace columns/worker budget 编译，rows 和按 DMA group 对齐的 GM stride 使用 runtime。confidence、budget、minimum/maximum 和 epsilon 保留调用期值；prefix 乘法
顺序和 column-major ties 不变。构造函数不预枚举；`bind` 或显式实际配置在捕获前准备。

## 本轮整理范围与验证顺序

保留顺序 FP32 prefix 乘法、预算排名和 tie-break；统一 DSPARK_SCHEDULE 宏并保留两任务独立归属。

先核对 `ops/` 与 binding 的调用合同，代码自查后再构建、独立数值、非默认 stream/Graph，最后普通 msprof 设备任务 A/B。旧报告不赋予本轮产物资格；本轮状态在完成实际验证后记录。

## 裸 API 迁移的内存与事件合同

本轮保留 FP32 乘法顺序、256-candidate rank scan、column-major ties 和原先的
双 task 顺序。先把 metadata 指针和 Vector 指令改为直接地址；Scalar Select 原有的
SDK 隐式 scratch 改为组件内显式地址，沿用 SDK arch2201 `TMP_UB_OFFSET` 的位置，
不重排已有 buffer、不改变 mask/repeat/同步顺序。

| 参数 | 分类 | 原因 |
|---|---|---|
| prepare/rank 流水选择 | JIT 输入 | 不同设备任务 |
| gamma、workspace columns、worker budget | JIT 输入 | 固定 proposal 几何和查询预算 |
| rows、workspace stride | runtime 输入/派生 | rows 按 request DMA group 对齐 |
| confidence/survival/output 地址 | runtime 输入 | Graph 生命周期内稳定 |
| confidence 内容、budget、min/max、epsilon | runtime 输入 | 调度政策允许每次调用改变；confidence 在 replay 原地更新 |
| rank、tail、valid requests | runtime 派生 | 数据和候选位置决定 |

| buffer | offset bytes / capacity bytes | 生命周期 |
|---|---|---|
| prepare input/output / UB | `0` / `REQUEST_GROUP*PREP_COLUMNS*4`，output 紧接同容量 | MTE2→S prefix→MTE3 |
| rank values/flags/equal/prefix/ones / UB | 连续五个 `RANK_TILE*4` span | MTE2 rank import / Vector 比较与计数 |
| mask / UB | 前五 span 结尾 / `RANK_TILE/8` | compare→select |
| reduction / UB | mask 结尾 / 256 | vcadd→Scalar |
| scratch / UB | reduction 结尾 / `RANK_TILE*4` | 沿用既有地址，后接 output result |
| result / UB | scratch 结尾 / 32 | Scalar lengths→MTE3 |
| Select scalar / UB | SDK arch2201 `TMP_UB_OFFSET` / 128 | 复现 SDK 原先隐式的 zero packet→CMPMASK→vsel；现在显式拥有 |
| survival / GM | `[columns,stride]` FP32 | prepare 写后由 rank task 在同 stream 读 |

所有本地 ID=0，但各自 pipe pair 独立。prepare 的 MTE2→S、S→MTE2、S→MTE3、
MTE3→S 在每个 prefix chunk 发布/消费；尾部 MTE2→S 退休最后 consumer。
rank 的 MTE2→V、V→MTE2 保护单个 values tile；V→S 交付 vcadd 统计；S→MTE3、
MTE3→S 保护 result；尾部 MTE2→S 退休最终 consumer。首次 import 无 reuse credit，
每次通知都有对应等待，不预发不存在的 slot。

独立验证使用 sequential FP32 prefix 与整数 rank oracle，覆盖 6 requests、大 request
容量、gamma/tail、tie、零预算、变更 confidence 的 Graph 与固定输出地址。
此段记录方案和待验证项，不宣称当前源码已全部完成规范整改或性能验收。
