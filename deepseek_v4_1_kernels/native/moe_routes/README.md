# MoE activation boundaries

路由选择和全局/EP分桶统一在 [Router](../router/README.md)。本组件只保留 gather/combine，
删除 EP partition host/device、重复的局部路由输出分配和其 JIT 入口。

BF16 gather 经 FP32 转 FP16，按 INT32 plan.order 搬运 expert-major rows，并用精确 4B DMA
写 inverse。live 总行数由 metadata[1] 提供，不回读 host。combine 按原 TopK slot 顺序
在 UB 内 FP32 加权求和，最后 RNE 写 BF16；负本地 ID 跳过，所有有效 slot 必须有 inverse。
不创建 FP32 GM 激活中间量。gather/GMM/SwiGLU/GMM/combine 的数值顺序与容量策略不变。

| 参数 | 分类 | 说明 |
|---|---|---|
| hidden、topk、worker budget、capacity | JIT 输入 | 物理几何、原转换资源计划 |
| tile/repeat/UB offsets | 编译期派生 | rows>=4*workers 保留 2048/8192 容量策略；不限制 M |
| rows、output_rows、地址、plan/inverse/weights | runtime | Graph稳定地址、内容可变化 |
| live total、route position、tail | runtime 派生 | metadata与实际循环坐标 |

令 E=align16(capacity)。各 UB span 均32B对齐，无 L1/L0 或 GM workspace。

| span | byte offset | bytes / 生命周期 |
|---|---|---|
| raw / FP32 | 0 / 2E | 2E / 4E；MTE2→Vector cast |
| combine accumulator / gather output | 6E | 4E / 2E；两个入口互斥 |
| gather inverse packet | 8E | 32；Scalar→精确 DMA |
| combine output | 10E | 2E；Vector→MTE3 |

| actor / pipe | ID | 发布、复用与退出 |
|---|---|---|
| gather MTE2→V / V→MTE3 / MTE3→MTE2 | 0 | 每 tile import→cast→export；退出 MTE2→S 退休 |
| gather S→MTE3 / MTE3→S | 0 | inverse packet 每次当场退休 |
| combine MTE2→V / V→MTE2 | 0 | 每有效 slot import与源复用；退出仅退休实际pending输入 |
| combine V→MTE3 / MTE3→V | 0 | 输出发布/回收；最后 V→S 退休 |

persistent 发射：gather 按 output_rows×ceil(hidden/capacity)，combine 按 rows×列tile；
不能用输入 token 行数代替 gather 容量。constexpr 最大预算与 runtime blockDim 分离，
调用者在 capture 前预热，live 路由和长度在 replay 原地变化，完整 inverse 始终覆盖原slot容量。
原 gather/combine 代码和事件未改；新的全局/EP plan 串联资格与验收结果记录在 Router README。
