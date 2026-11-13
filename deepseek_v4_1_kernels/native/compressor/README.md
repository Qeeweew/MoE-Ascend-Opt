# Projected C1/C2 compressor / arch2201

## Persistent blockDim 合同

prepare 按 max(tokens,batches)，commit 按 batches。
最大 worker 预算保持 constexpr，实际 blockDim 不进入 JIT key。通用规则见
[发射合同](../JIT_HOST_API.md#persistent-blockdim-合同)，本轮资格见
[验收记录](../../docs/native_refactor_validation.md#persistent-blockdim)。

两个 DeepJIT 入口：prepare 与 commit。C1/C2 的 BF16/FP32 输入及 pooling 数据流不同，
ratio、width、固定 state slots 与实际 worker 计划进入 key，device 选择对应 constexpr
数据流。请求/token数量和设备状态保持运行时，不构成key。
每个 artifact 一个逻辑入口；host 由 CMake 构建，device 为 裸Ascend C API，
显式关闭 auto-sync。实际输入在捕获前通过 checked prepare-only 路径准备；Graph 热路径复用 handle。

width 为 16 的正倍数、容量 4096，由 FP32 pooling scratch 的 UB 预算决定。
C1 输入 BF16 `[T,width]`；C2 KV/score 为 FP32 `[T,width]`；gamma 为 FP32 `[width]`。
输出 latent 为 BF16，pooled/state 为 FP32，lengths 为 INT64。所有 width 相关 tensor
使用同一 constexpr width，payload scratch 以 constexpr 最大容量分配，C1 不分配只属于 C2 pooling 的临时区。
`params.h` 静态验证 C2 上界 131680 B 小于 arch2201 usable UB。FP32 inverse_width 由实际 constexpr width 推导，保持原 host FP32 舍入；
device接收地址与 runtime tokens/batches；CU和有效工作在设备读取。
只准备实际配置，不预枚举请求尺寸组合；device不重复执行宽度相关Scalar除法。

prepare 只读 persistent state，产生 token-aligned provisional latent/pooled、completion
position、RoPE pair-start position 与 starts snapshot。commit 接受每请求前缀长度，
只发布被接受前缀；stale start、非法接受数或 request ID 留下原状态并输出 status。
C2 奇数 committed length 下保留上一偶数 token 的 KV/score，完整 pair 才发布。
RMSNorm、加权 pooling、FP32 统计与 BF16 舍入保持原合同。C1 从原始 BF16 row
直接生成统计输入，省去 FP32→BF16→FP32 中冗余的前一次转换；C2 仍显式执行该舍入。
prepare/commit 均使用私有固定地址，不构造 TPipe/TBuf。prepare 的地址表由
`PrepareArena<RATIO>` 给出，保持此前各 span 的顺序、容量与条件分配。
commit 的 payload 后跟独立 metadata staging。SDK count-mode ReduceSum 隐式申请
Scalar 事件；这里保留同一 accumulator-mode vcadd 和 FP32 结果回写，使用明确的
V→S、S→V、S→MTE3 ID1，metadata writer 在自己的 pipe 对使用 ID0。
主循环 MTE2↔V、V↔MTE3 和统计 V→S 使用 ID0；每次 handoff 当场消费。
退出时以 MTE2→S 排空最后的输入复用消费者，不依赖析构 PIPE_ALL。

prepare 按 token 做 grid-stride 分工，starts snapshot 按请求分工；commit 按请求
做 persistent 分工。prepare/commit 均保留准备阶段查询的最大 Vector 预算，blockDim 按任务数裁剪；
tokens/batches 只决定各 worker 的循环任务数，不裁剪发射核数。
scratch 单槽，MTE2→V 发布输入，V→MTE2 保护复用，
V→MTE3 发布结果，MTE3→V 保护输出暂存。Scalar metadata writer 的 S→MTE3 /
MTE3→S 单槽协议负责边界和 status；代码明确最终消费者完成后再复用。
Persistent state 由调用者按 stream 序列化；Graph replay 更新设备元数据且保持地址。

验收：`tests.operators.test_compressor` 包含独立参考、拆分不变性、部分接受、stale
事务与 Graph 更新；`test_attention_family_geometry --components compressor` 覆盖
width 16/144/768/4096、C1/C2 与三代 Graph replay。性能按最终 source/binary identity
单独验收；prepare+commit 是两个 kernel，必须说明计时是否包含两者。

`tests.operators.test_compressor_initialization --physical <NPU> --library <DSO>` 在三个
fresh 进程中先执行 RoPE / 量化 / gather，再检查 C1 初始化和 Graph 更新的独立参考；
覆盖 width 512/144/4096 与 TaskQueue 0/1，避免初始化依赖先前 kernel 或栈内容。

## 参数、内存与事件

本轮保留 C1/C2 prepare/commit 算法、容量和同步，替换 Tensor view 与共享算术包装。
tokens/batches 保留 runtime；ratio/width/slots/worker budget 进入 JIT。CU/request/accepted/状态内容
决定 live 工作，不把它们读取到 host。device 传地址及请求 extent，inverse_width 编译期派生。

| 参数 | 分类 | 原因 |
|---|---|---|
| ratio,width,slots,worker budget | JIT 输入 | 实际绑定 shape、数据流和 worker 计划；commit 无 token 循环 |
| inverse_width、PrepareArena offsets、pending_bytes | 编译期派生 | 来自宽度/ratio 及原有 4096 元素容量 |
| 12 个 prepare / 11 个 commit 地址 | runtime 输入 | Graph 地址稳定 |
| CU、request、accepted、pending、lengths、starts 内容 | runtime 输入/派生 | 事务有效性与 pair 完整性由设备数据决定 |

令 F=4096*4=16384，B=4096*2=8192，r=(ratio==2)。UB 布局按下表累加，无别名；
单行 payload 退休后复用，metadata writer 与 payload 同时存活并完全分离。

| prepare span | offset bytes | capacity bytes |
|---|---|---|
| raw / packed | 0 / B | B / B |
| first / second | 2B / 2B+F | F / rF |
| score0 / score1 | 2B+(1+r)F / 2B+(2+r)F | F / F |
| work / weight | 2B+(3+r)F / 2B+(3+2r)F | rF / F |
| stats / refinement | 2B+(4+2r)F / 上一+32 | 32 / 64 |
| reciprocal / metadata | 上一+64 / 上一+rF | rF / 512 |
| commit pending / metadata | 0 / 2F | 2F / 512 |

全部 32B 对齐；无 L1/L0 或额外 GM workspace。prepare 先快照 starts，再按 token 做
Load→pool→BF16 round→RMS→BF16 store；commit 按 request 验证 accepted/stale，写 pending
后发布 length/status。首轮单槽无需 seed，稳态每次 handoff 当场消费，尾轮退休 MTE2。

| actor / pipe 对 | ID | 所有权与生命周期 |
|---|---|---|
| AIV MTE2→V / V→MTE2 | 0 | raw/pool 输入 load 发布、Vector 读完后回收 |
| AIV V→MTE3 / MTE3→V | 0 | pooled/latent/pending 写出发布与退休 |
| AIV V→S | 0 | RMS inverse Scalar 读取 |
| metadata AIV S→MTE3 / MTE3→S | 0 | 每次 Scalar packet 写出并退休后再覆盖 |
| RMS AIV V→S / S→V / S→MTE3 | 1 | accumulator vcadd 结果 Scalar 回写，保留 SDK 原精度/发布顺序 |
| AIV MTE2→S | 0 | 退出时退休输入 reuse 的最终消费者 |

删除 PrepareParameters、重复稳定维度、Tensor reinterpret 和 Fp32Span 对象；本轮完整
数值/changed-state Graph 与普通 msprof 性能资格按新的不可覆盖产物记录。

prepare的actor同时拥有request初始化与token计算；只有block同时超出runtime batches与tokens才可提前退出。commit仅拥有request，超出batches时在InitSocState和尾部同步之前退出；persistent预算与活动actor的事件次序不变。对应数值/Graph和性能已复验，原始正差及范围见[最终验收](../../docs/native_refactor_validation.md)。
