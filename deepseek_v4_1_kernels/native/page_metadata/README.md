# DSpark device page metadata / arch2201

## Persistent blockDim 合同

按 ceil(batch/kRequestsPerGroup)，零 batch 仍保留 metadata writer。
最大 worker 预算保持 constexpr，实际 blockDim 不进入 JIT key。通用规则见
[发射合同](../JIT_HOST_API.md#persistent-blockdim-合同)，本轮资格见
[验收记录](../../docs/native_refactor_validation.md#persistent-blockdim)。

一个 DeepJIT 入口 `draft_page_metadata`，使用直接 UB/GM 指针和裸 C API，显式管理同步。
固定 allocator 的 request rows、context 物理 stride、mapping 容量、page/window 政策与
实际 worker 计划进入 key；page shift 与 columns 由固定布局推导。固定 draft proposal block 进入 key，请求 batch 保持 runtime；prefix/length、active request、页和 slot 内容保持 runtime。
`ops/page_metadata.py` 在实际 tensor 可见后，通过 checked prepare-only 路径提前准备。
Host C ABI 接收实际布局；device 只传十个地址，不再重复传入任何几何字段。
page shift 与 columns 从编译常量推导，非幂次 page_rows 保留对 live 位置的整除语义。

调用者保留完整 context table，只翻译 `[max(prefix-window_rows,0),prefix+block)`
覆盖的页；其他 table 项保持不变。Cu 使用固定 block 边界，inactive request 的长度为
0、slot 为 -1。页/slot 映射保持 INT64，page ID 输出 INT32。逻辑窗口和物理页可以
不同，支持非幂次 page_rows。输入映射与输出 table 的生命周期由调用者负责。

编译查询得到的 Vector worker budget，persistent 发射核数固定为该预算，不随 batch 裁剪。每 8 请求归一 actor，使 Cu/length 输出共享的 32B cache line 有唯一 owner；Scalar
映射按 32-element 有界 chunk 处理。736 B 的 constexpr typed-pointer 子 arena 不使用
TPipe。单槽 metadata/input/output arena 的 S→MTE3、
MTE3→S、MTE2→S、S→MTE2 事件分别表达发布与复用；尾部完成最终 DMA。
不读 host length，不在 Graph 热路径分配或编译，replay 可原地更新 request、prefix、
full-slot 和 mapping。

验收：`test_page_metadata` 包含独立 CPU oracle、输出 canary、长 context1048832、
eager/Graph，以及实际 draft consumer；`test_attention_family_geometry --components
page_metadata` 覆盖 page48/64/256、window32/80/192 和变更 request 的 Graph replay。
性能对最终不可覆盖的 source/binary identity 单独验收。

## 本轮整理范围与验证顺序

保留 CU/length/page/slot 更新范围和 live request 语义；统一 PAGE_METADATA 宏，删除已编译布局的重复 runtime 参数。

先核对 `ops/` 与 binding 的调用合同，代码自查后再构建、独立数值、非默认 stream/Graph，最后普通 msprof 设备任务 A/B。旧报告不赋予本轮产物资格；本轮状态在完成实际验证后记录。


| 参数 | 分类 | 原因 |
|---|---|---|
| request rows/context/mapping capacity/page/window/worker budget/block | JIT 输入 | 实际固定布局、分配容量与 worker 计划 |
| page_shift/columns、group/chunk、UB offsets | 编译期派生 | 从布局与格式直接计算 |
| batch、十个 GM 地址 | runtime 输入 | Graph 生命周期内固定 |
| request IDs/prefix/full slots/mapping 内容、live rows、页位置 | runtime 输入/派生 | replay 原地更新 |

| UB span | offset bytes | capacity bytes | 对齐 / 生命周期 |
|---|---|---|---|
| page | 0 | 128 | 32；Scalar→MTE3 |
| slot | 128 | 256 | 32；Scalar→MTE3 |
| input | 384 | 256 | 32；MTE2→Scalar |
| CU boundary | 640 | 64 | 32；Scalar→MTE3 |
| lengths / final live | 704 | 32 | 32；每组 lengths 写完后别名 final live |

事件表：AIV S→MTE3 ID0 发布 page/slot/CU/length，MTE3→S ID0 退休后 Scalar
才覆盖同一 span；MTE2→S ID0 交付 input，S→MTE2 ID0 在下一 import 前退休读取。
首次无需 reuse seed，每个 chunk 当场发布/消费；尾部 MTE2/MTE3→S ID0 退休消费者。
所有事件均属于独立 pipe pair，未使用 UB/L1 allocator、L0 或额外 GM workspace。
本轮资格以新产物实际测试为准，旧 124-byte packet 记录不适用。
