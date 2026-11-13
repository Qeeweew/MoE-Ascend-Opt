# BF16 projection / arch2201

## Persistent blockDim 合同

按 ceil(M/TM)×ceil(N/TN)×groups。
最大 worker 预算保持 constexpr，实际 blockDim 不进入 JIT key。通用规则见
[发射合同](../JIT_HOST_API.md#persistent-blockdim-合同)，本轮资格见
[验收记录](../../docs/native_refactor_validation.md#persistent-blockdim)。

ND FIX 状态在入口配置一次，按 output tile 组织外层循环，K panel 只做当前 tile 内的
一步 lookahead。tile 坐标每 tile 计算一次；L1 credit 在最后 L0A/B import 后、最后
MMAD 前归还。这些边界恢复 HEAD AF 流水，保留 M→FIX / FIX→M accumulator
所有权、tile、MMAD、布局及 O2 编译选项。

`DenseProjection` / `WoAProjection.bind` → checked `prepare_projection` → native launch。
连续 dense `[M,K] × [1,K,N]` 或 grouped `[M,G,K] × [G,N,K]`，BF16 输入/权重，
FP32 MMAD 累加；dense 输出 BF16/FP32，grouped 输出 BF16。
K/N 是 16 的正倍数。ND2NZ source stride 为 16-bit：`G*K<=UINT16_MAX`，
dense 还要求 `N<=UINT16_MAX`。FIX output stride `G*N` 必须可表达为 UINT32。
GM 仅访问有效 extent，M/N/K 尾块在本地 padding；空 M 不发射。

## 本轮方案与参数

保留原 host tile planner、row swizzle、双 L1/L0、Load(s)→Compute(s−1)、MMAD 累加顺序、
短矩阵 barrier 与 FIX 复用协议。改为直接地址、公开 C API；删除 Tensor views、
readonly aggregate 模拟常量与宽 stride 逐行 fallback。宽 stride 在 host 明确拒绝。

| 参数 | 分类 | 原因 |
|---|---|---|
| K/N/groups、tile/panel/dot、grouped/output dtype、worker budget、short_rows | JIT 输入 | 真实 bind 的物理 shape、固定 stride 和准备选定的 grid |
| L1/L0 offsets、panels | 编译期派生 | 从这些常量直接计算，不再传重复 packet |
| M、input/weight/output 三个地址 | runtime 输入 | Graph 中固定；内容可原地更新 |
| tasks、valid M/N/K、generation、tile 坐标 | runtime 派生 | 当前尾块位置，不另编译入口 |

`precompile_projection` 必须提供实际 rows 和选定计划；只编译观察到的配置。
不扩展 tile 集合，不改变 lookup/lookahead，不预枚举 shape×worker。

## 内存表

`A1=TM*PANEL*2`，`B1=TN*PANEL*2`，`A0=TM*DOT*2`，`B0=TN*DOT*2`，均为 bytes。

| buffer | 空间 / byte offset | capacity bytes | 对齐 / 复用 |
|---|---|---|---|
| A panel[2] | L1 / `slot*A1` | 各 A1 | 32；最后 L0 import 后 MTE1 归还 |
| B panel[2] | L1 / `2*A1+slot*B1` | 各 B1 | 32；与 A 属同一 L1 ready/credit |
| A operand[2] | L0A / `slot*A0` | 各 A0 | 512；MMAD 后 M 归还 |
| B operand[2] | L0B / `slot*B0` | 各 B0 | 512；MMAD 后 M 归还 |
| accumulator | L0C / 0 | `TM*TN*4` | 512；FIX 写完后允许下一 tile 覆盖 |

保留原最大 arena 的 static_assert：L1 双 panel、L0A/B 双 operand、L0C≤32768 FP32。
UB/GM workspace 不使用。short M 且整 K panel 时首次清两块 A panel；其他真实 tail
按原条件初始化，不以全 arena 清零替代 padding 合同。

## 事件与主流水

| actor | producer→consumer | ID | 生命周期 |
|---|---|---|---|
| AIC | MTE1→MTE2 | slot 0/1 | 入口 seed 两个空 L1 credit；load 前消费，末 L0 import 后归还；退出消费 |
| AIC | MTE2→MTE1 | slot 0/1 | A/B load 后发布，compute 前等待 |
| AIC | M→MTE1 | 3+slot | 入口 seed 两个 L0 credit；import 前消费，MMAD 后归还；退出消费 |
| AIC | MTE1→M | slot 0/1 | operand ready 即发即等 |
| AIC | M→FIX / FIX→M | 0，各 pipe pair | 最后 MMAD 后交付输出；下一 tile 首次 MMAD 前消费 FIX credit；退出消费尾 credit |
| AIC | S→MTE1 | 0 | 初始化 matrix register 后发布/消费 |
| AIC | MTE2/MTE1/M/FIX→S | 0，各 pipe pair | 所有 ring credit 消费后逐 pipe 退休 |

首次初始化 SDK 默认状态、IEEE FLOAT、matrix/repeat，并 seed 空槽。
稳态保留 load-next/compute-previous；N/K/row tail 只改变有效 Copy/MMAD/FIX extent。
ND register 在入口发布一次；每次 FIX 由显式 accumulator 交接保护。
退出只消费实际协议中的 token；auto-sync 关闭，无队列或动态事件。

## 验证范围

独立 FP64 dot、BF16/FP32、dense/grouped、6 token 和较大 M、尾块、非默认 stream、
changed-input Graph 与 canary；域外 stride 测 host 拒绝。上述范围已通过独立验证。
2026-11-09 原 prefill 15 项面板与 HEAD 的普通 msprof ABBA 通过；grouped wo_a
M2048/B8/K4096/N1024 两组为 1070.230→1070.932μs、1087.334→1088.122μs，
配对中位变化 −0.154%/−0.277%，基本持平。最终代码与该产物 device 源一致，
记录见 `runs/perf_fix_20261109/perf/r6_npu5/af_prefill_fixed/`。
这是独立算子资格，不是全模型验收；完整身份见[验收说明](../../docs/native_refactor_validation.md)。
