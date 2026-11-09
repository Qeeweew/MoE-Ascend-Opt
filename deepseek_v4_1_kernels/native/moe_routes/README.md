# MoE route boundaries

本轮按真实调用保留 gather/combine/EP partition，删除仅供已弃用 AF GMM 使用的
`RouteTilePlans` host/device 接口及 descriptor 头；native GMM 直接消费 grouped metadata。
不迁移或重新接回 AF 路径。

BF16 gather 经 FP32 转 FP16，输出 expert-major rows，并用精确 8-byte DMA 写 inverse。
Combine 按原 top-k slot 顺序在 FP32 加权相加，最后 RNE 写 BF16；负 expert ID 跳过，
全部有效路由必须有有效 inverse。gather 的 live 总行数来自 metadata[1]，不读回 host。
EP partition 按连续 expert 范围平移 ID、offset/order，并发布本地 counts/grouped metadata。
路由内容、空专家、无效 ID 在 Graph replay 中变化，全部缓冲地址由调用者保持稳定。

| 字段 | 分类 | 原因 |
|---|---|---|
| hidden,topk,worker budget,capacity计划（conversion） | JIT 输入 | 实际绑定物理 shape、stride 和 worker 计划 |
| experts,worker budget（partition） | JIT 输入 | 固定 EP 范围与容量 |
| tiling,row/column step,layout offsets | 编译期派生 | 保留原 rows>=4*workers 的 2048/8192 容量选择；不单独形成轴 |
| rows/slots/first、GM 地址、order/inverse/ids/weights/metadata 内容 | runtime 输入 | 地址稳定、内容可变 |
| live total、路由位置、实际 tile tail | runtime 派生 | 有效 metadata 与循环坐标决定 |

令 E=align16(capacity)。下表保留原 UB 布局，均 32B 对齐，无 L1/L0 或 GM workspace。

| span | offset bytes | capacity bytes | 所有权/别名 |
|---|---|---|---|
| raw | 0 | 2E | MTE2→V |
| fp | 2E | 4E | V conversion |
| combine accumulator / gather output | 6E | 4E / 2E | 入口互斥 |
| gather inverse packet | 8E | 32 | S→MTE3，与 output 同时存活 |
| combine output | 10E | 2E | V→MTE3 |
| partition IDs / order | 0 / 1024 | 1024 / 2048 | 不同入口；两个顺序阶段 |

Gather 首次 Load→Cast→Store，退休 MTE3→MTE2 后复用输入；inverse packet 当场退休。
Combine 每 tile 清 FP32 sum，逐 slot Load→Cast→Scale/Add，然后 BF16 Store；保持原提前
输入回收，最后无后续覆盖时不发布多余 credit，末 slot 无效仍退休此前 MTE2 等待。
Partition 的 Scalar metadata 和两段 chunk copy 由 kernel 边界向后续消费者发布。

| actor / pipe 对 | ID | 生命周期 |
|---|---|---|
| gather AIV MTE2→V / V→MTE3 / MTE3→MTE2 | 0 | 每 tile 当场交接；退出 MTE2→S 退休最终消费者 |
| gather AIV S→MTE3 / MTE3→S | 0 | inverse 8B packet，每次发布/消费 |
| combine AIV MTE2→V / V→MTE2 | 0 | 每有效 slot load 与输入复用；首次无 seed |
| combine AIV V→MTE3 / MTE3→V | 0 | 输出发布与回收；退出 V→S；有 pending 输入时 MTE2→S |
| partition AIV MTE2→S / S→MTE3 | 0 | IDs import 后 Scalar 平移再 export |
| partition AIV MTE2→MTE3 / MTE3→MTE2 | 0 | order copy、槽复用；最后 MTE2→S 退休 |

迁移使用裸 C API、直接地址与实际配置的 DeepJIT，删除无参数六入口预展开、Tensor view
和共享算术对象；保留容量策略、累加顺序和事件次序。独立参考、changed-route Graph、
空路由与数值边界/尾块按新产物验收，性能只用普通 msprof 任务耗时。
