# DP8 / EP8 grouped GEMM 激活显存优化

2026-11-06。已实现阶段生命周期复用与 eager prefill 本地路由缩容；
下文保留固定版本 CUDA 源码调研，并区分容量估算与 910B3 实测。

## 当前实现

优化前，EP partition 已经压紧有效行，专家激活仍按全局 `kB` 槽数分配。
当前使用 Python 编排原有算子，保留现有通信与设备数学，提供四项独立控制：

| 环境变量 | 默认值 | 合同 |
|---|---:|---|
| `MOE_DSV41_MOE_SCRATCH_REUSE` | 1 | 按阶段生命周期复用同一个 flat arena |
| `MOE_DSV41_MOE_COMPACT_PREFILL` | 1 | eager EP prefill 按本地有效路由行数准备大激活；inverse 保留全局槽数 |
| `MOE_DSV41_MOE_NO_SYNC_TOKENS` | 4096 | 每步全局 B 在预算内，或现有容量足够容纳最坏 kB 时，跳过计数读回；0 恢复逐层准确计数 |
| `MOE_DSV41_MOE_STABLE_ARENA` | 1 | 按全局槽预算缩小四倍决定 eager 缩容，保留同预算下的跨层路由高水位 |

默认 attention DP8 / MoE EP8 的全局 prefill chunk 为32768，每卡4096。
小全局 batch 的安全容量策略以更多 arena 换去同步；大 batch 仍读取准确本地计数。
单纯将 item 改成 C++ 仍要等待设备，实验性的 C++ 整链路提交已移除。

阶段复用在全局 B=16384 时节省432 MiB/卡；叠加准确本地容量后，历史同 KV 对照的
32K×8 allocated 峰值降低1.680 GiB/卡。当前 Python 安全容量组合通过专家数值与 Graph
资格，完整模型性能尚未重测；历史数据和范围见后文。

## 优化前的真实分配

符号：`b_r` 为 attention rank 的本地 token 数；`B=sum(b_r)` 为 SUM_LEN prefill
gather 后的全局 token 数；MAX_LEN 批次则还要区分真实行与 padding 行。
下文的 `B` 均指进入当前 MoE 的全局行数，不能与单卡本地 chunk 混用。

主模型 checkpoint 为 `H=5120, I=2304, E=384, k=6`；EP8 每卡 48 个专家、MoE TP1。
此处的 top-6 是路由专家数，与 DSpark 每次 verify 六个 token 是两个参数；draft 需按
自己的尺寸与 top-k 另算。

调用链：

```text
DP gather → global gate/router → partition(local experts)
  → gather BF16 input to FP16 expert rows
  → gate/up GEMM → clipped SwiGLU → down GEMM
  → weighted local expert combine → global expert sum / local slice
```

代码位置：

- [`ResidentMXFP4Method.routed`](../../moe_ascend_npu/moe_ascend_npu/patches/dsv41_npu_moe.py)
  优化前使用 `rows=routing.ids.numel()`，也就是 `R=kB`；现在 eager EP prefill 按
  准确本地行数或有保证的最坏上界准备激活，`ExpertScratch.get(rows, slots=kB)`
  分开管理激活与 inverse 两类容量。
- [`route_partition`](../../deepseek_v4_1_kernels/native/moe_routes/moe_routes.asc)
  保留 `[B,k]` 的 ids/weights，将非本地 ids 标为 -1；本地 `order` 前缀与 metadata
  已经紧凑，`metadata[1]` 保存真实本地专家行数 `L_r`。
- [`MoERoutes`](../../deepseek_v4_1_kernels/ops/moe_routes.py) 和
  [native binding](../../deepseek_v4_1_kernels/native/moe_routes/binding.cpp)
  允许 gather/value Tensor 按有效前缀缩容；inverse 仍为完整 `kB`。

优化前 `ExpertScratch` 的不同存储为：

| 缓冲 | dtype | 优化前容量 | B=16384 时 |
|---|---|---|---:|
| sorted input / down values，二者已复用 | FP16 | `[kB,H]` | 960 MiB |
| gate/up | FP16 | `[kB,2I]` | 864 MiB |
| activated | FP16 | `[kB,I]` | 432 MiB |
| inverse，以原始 route slot 索引 | INT64 | `[kB]` | 0.75 MiB |
| **合计** | | `2kB(H+3I)+8kB` bytes | **2256.75 MiB** |

原默认全局 prefill chunk16384 对应 DP8 每卡本地 chunk2048。这里计算的是该组专家
arena 的独立存储，不包含权重、native panel workspace、路由 metadata、Graph 保留的旧
generation、attention、KV、通信及 allocator 碎片。全局 BF16 gather 和 combine
`[B,H]` 各为 160 MiB，也不会因为专家 arena 缩容自动消失。

优化前已经跨串行层复用 arena，且 gather 输入与 down 输出已经共享；不能再次将这些
作为新增节省。Graph generation 继续保留；eager arena 只在全局槽预算缩小四倍时释放。
跨层路由高水位使物理占用不一定等于当前层的逻辑行数。

### 为什么不能直接除以 EP8

```text
L_r = sum over tokens/slots of [expert_id belongs to rank r]
sum_r L_r = k * B                         # 无无效行时
balanced L_r = k * B / 8
worst L_r <= B * min(k, E_local) = 6 * B
```

本模型每卡 48 个专家，同一 token 的六个不同专家完全可能都属于一个 rank。
因此 `kB/8` 只是均衡时的容量，乘一个经验安全系数也没有正确性保证。
本地有效行数很少时，`inverse` 依然可能被最后一个原始 slot 访问，不能跟大激活一起缩成
`L_r`。缩容需要精确计数，或者能够保全全部贡献的分块/溢出处理。

## CUDA 框架与 DeepEP 的处理

本轮读取以下固定源码版本；当前部署的 SGLang 包版本为 0.5.22，本地源码目录没有
Git 元数据，不能将它与下列上游 commit 视为完全相同。

| 对象 | 固定版本 | 关键机制 |
|---|---|---|
| SGLang | `732cd768c695b42dfd79f902e58d679ad2728820` | 普通 Triton 仍有 top-k 展开；DeepEP normal + DeepGEMM 使用本地接收计数 |
| vLLM 当前上游 | `2feae41cd6f73887b7fe9610984e3459660e2450` | indexed input load、阶段 workspace 复用、进程 workspace manager |
| vLLM v0.11.0 | `b8b302cde434df8c9289a2b465406b47ebab1c2d` | 显式的 MoE activation chunking，作为可复核的分块范例 |
| DeepEP v1.2.1 | `9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee` | normal 紧凑接收 / 主机计数；LL 按专家保守预留 |
| DeepEP 当前上游 | `f6aa38fe06cd4a0489e7730365d4e0114970a2f3` | 统一 EPBuffer，支持 dispatch 直接展开为本地 expert-major 布局 |

### SGLang：区分普通 Triton 与 DeepEP 高吞吐路径

普通 [Triton runner](https://github.com/sgl-project/sglang/blob/732cd768c695b42dfd79f902e58d679ad2728820/python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py#L613)
仍使用 `num_tokens*topk`，TMA 路径还会增加 padding；down 中间结果仍可为 `[B,k,H]`。
不能笼统地说 GPU fused MoE 已经消除 top-k 激活。

[DeepEP normal → DeepGEMM](https://github.com/sgl-project/sglang/blob/732cd768c695b42dfd79f902e58d679ad2728820/python/sglang/srt/layers/moe/moe_runner/deep_gemm.py#L1371)
先获取 `num_recv_tokens_per_expert`，以其总和分配本地 expert-major 输入，之后各阶段
沿同一个本地行数计算。该总和可包含 expert alignment padding；它不是全局 `kB`。
scatter 后释放 dispatch 输入，gate/up 用完后也释放，从而减少同时存活的缓冲。

CUDA 某些路径还融合激活量化、SwiGLU 或 down 的加权规约。这些优化有 dtype、布局及
clamp 等限制，不能将开关直接套用到本项目 FP16 routed intermediate / FP32 clipped
SwiGLU 合同。尤其不能用 FP8 激活替换来解释符合当前政策的显存节省。

### vLLM：indexed load、存储复用与有版本边界的分块

[CUDA Triton GEMM](https://github.com/vllm-project/vllm/blob/2feae41cd6f73887b7fe9610984e3459660e2450/vllm/model_executor/layers/fused_moe/fused_moe.py#L160)
通过 `sorted_token_ids // top_k` 直接索引原始输入，普通路径不先物化一个独立的
`[kB,H]` sorted input。gate/up、activation、down 输出仍可有 top-k 维度。

[functional fused_experts](https://github.com/vllm-project/vllm/blob/2feae41cd6f73887b7fe9610984e3459660e2450/vllm/model_executor/layers/fused_moe/fused_moe.py#L1863)
用 `cache13` 复用 gate/up 与 down 输出；
[modular buffer allocator](https://github.com/vllm-project/vllm/blob/2feae41cd6f73887b7fe9610984e3459660e2450/vllm/model_executor/layers/fused_moe/modular_kernel.py#L1208)
与进程 workspace manager 进一步复用串行算子的存储。各 backend 的具体 workspace shape
不同，不能由“有 expert map”推断容量已经按 EP 缩小。

v0.11.0 的 [functional 分块](https://github.com/vllm-project/vllm/blob/b8b302cde434df8c9289a2b465406b47ebab1c2d/vllm/model_executor/layers/fused_moe/fused_moe.py#L1538)
和 [modular 分块](https://github.com/vllm-project/vllm/blob/b8b302cde434df8c9289a2b465406b47ebab1c2d/vllm/model_executor/layers/fused_moe/modular_kernel.py#L742)
按 `VLLM_FUSED_MOE_CHUNK_SIZE` 复用中间激活，只保留完整输出；modular 路径还会检查
backend 是否支持分块，必要时重算每块专家计数。该版本环境变量实现的默认块为32768，
并另有 activation chunking 开关及 compile 限制，不能照搬其默认尺寸或兼容性声明。

**本轮当前上游的对应 functional 路径是 `M=num_tokens`，modular 调用也传入完整 M；
没有执行上述旧版 chunk loop。** 分块是经过实现的参考方案，不是所有 vLLM 版本和
backend 都会自动启用的通用保证。

### DeepEP：紧凑 dispatch 有帮助，异步本身不缩容

v1 [layout kernel](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/csrc/kernels/layout.cu#L73)
对同一 token 的目标 rank 去重：若多个选中专家在同一 rank，激活只向该 rank 发送一次，
随后本地再按专家展开。必须区分：

- `U_r`：本 rank 接收的不同 token 数，用于 dispatch 缓冲；
- `L_r`：本 rank 专家 assignment 行数，用于 grouped GEMM，通常 `U_r <= L_r`。

该去重减少通信复制，不会省掉任意一个被选中专家的计算。同一 rank 上多个专家的
输出先本地加权归并，再由 combine 送回 token owner，也有助于降低回传量。

v1 [normal dispatch](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/csrc/deep_ep.cpp#L403)
默认等待主机映射计数就绪，然后按真实接收量分配。源码同时提供 `num_worst_tokens`
分支：跳过 CPU 计数同步，改按最坏容量分配。`async_finish=True` 控制返回后的 stream
完成关系，不代表动态分配不需要计数同步。

v1 [low_latency_dispatch](https://github.com/deepseek-ai/DeepEP/blob/9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee/deep_ep/buffer.py#L531)
的接收布局为 `[E_local,P*max_local_tokens,H]`。若用本例 48 个本地专家、每 rank
2048 token、BF16，仅接收激活就有 **7.5 GiB/卡**，还没算 gate/up 与其他缓冲。
这个小 batch / Graph 取向的布局不适合直接拿来解决大 prefill 显存。

当前上游 [EPBuffer](https://github.com/deepseek-ai/DeepEP/blob/f6aa38fe06cd4a0489e7730365d4e0114970a2f3/deep_ep/buffers/ep.py#L562)
可令 `do_expand=True`，dispatch epilogue 直接产生本地 expert-major 激活，避免框架再
维护一套完整的“接收 → scatter”激活副本。`do_cpu_sync=True` 获取准确尺寸，常用于
prefill；无主机同步时，[C++ 实现](https://github.com/deepseek-ai/DeepEP/blob/f6aa38fe06cd4a0489e7730365d4e0114970a2f3/csrc/buffers/ep.hpp#L610)
的展开容量仍为：

```text
P * max_local_tokens * min(k,E_local) + expert-alignment padding
```

代入本例仍接近 `6B`，**开启 v2 / 异步展开不会自动获得八倍激活缩容**。
SGLang 的 [v2 dispatcher](https://github.com/sgl-project/sglang/blob/732cd768c695b42dfd79f902e58d679ad2728820/python/sglang/srt/layers/moe/token_dispatcher/deepep_v2.py#L378)
也区分同步计数与支持 Graph 的异步 masked 路径。

## 针对当前 910B 路径的方案细节

### 1. 用生命周期降低同时存活量

以 FP16 元素偏移表示，当前主模型满足 `H>=I`，可分配 `R*(H+2I)` 的 flat storage：

| 视图 | flat 元素区间 | 有效形状 |
|---|---|---|
| sorted input | `[0,RH)` | `[R,H]` |
| gate/up | `[RH,RH+2RI)` | `[R,2I]` |
| activated | `[0,RI)` | `[R,I]` |
| down values | `[RI,RI+RH)` | `[R,H]` |

GEMM1 的读写区间不重叠；激活只在 GEMM1 完成后覆盖旧输入；GEMM2 只在激活完成后
覆盖旧 gate/up 和旧输入的其他区间。每个算子自身的输入与输出仍互不重叠，无需让
GEMM 支持原地计算，也不改变算术次序。应按 flat 区间重新 `view` 为连续 Tensor，
不能直接拿 `[R,H][:,:I]` 作为要求连续的激活。

一般尺寸可预留 `R*(max(H,I)+2I)`；当前尺寸节省约19.1%的 arena，未消除 top-k 因子。
上述区间已经用 CPU 模型检查单算子读写不重叠，并通过 NPU 串联与 Graph replay。
若只做两个独立大 buffer 的简单交替复用，本例只节省约14.9%。

### 2. 保留现有通信，prefill 使用准确的 L_r

已有全局 offsets 可以直接求 `offsets[first+E_local]-offsets[first]`，也可读 partition
后的 `metadata[1]`。仅 eager prefill 使用该计数；decode / verify Graph 继续用稳定地址
和原来的保守容量，不在捕获或 replay 中读回设备标量。

实现边界：

- 将大激活容量与 `inverse` 的原始槽容量分开；原始 ids、weights、order 可先保留现状。
- 调整 gather / combine 的 Python 与 C++ shape 合同，允许 values/sorted 为 `[L_r,H]`。
  现有设备 gather 已以 metadata 的有效行数为循环界，combine 已跳过非本地 ids；
  仍需验证 `0<=L_r<=capacity`、inverse 合法性与所有读写边界。
- grouped GEMM 的 `max_expert_rows` 不得大于分配行数；采用已知上界
  `min(B,L_r)`。容量和选块预算分离：`tiling_rows` 保留全局 `kB`，平均值保留
  `kB/E_global`，准确本地计数只控制激活容量，避免缩容同时改变既有选块策略。
- 覆盖 `L_r=0`，输出仍必须是正确的零贡献；不改变 shared expert 的加法位置。
- 用 arena 高水位减少分配抖动，不通过容量不足丢弃路由。增长时继续
  避免新旧大 eager arena 同时驻留，Graph 旧 generation 仍需保留。

优势是一次处理完整本地专家行，保持较好的专家内行复用。主机取计数会打断跨层排队；
拷贝只有几个字节，并不意味着同步代价可以忽略。每个 eager prefill chunk 的每个 MoE
层分别取计数，并非整个请求只同步一次；decode / verify Graph 不增加该同步。

默认开启 `MOE_DSV41_MOE_SCRATCH_REUSE=1` 与 `MOE_DSV41_MOE_COMPACT_PREFILL=1`。
分别设 `0` 可恢复原布局或关闭本地缩容，用于独立 A/B。统一库为ABI15，
更新需要构建native `moe_routes`组件并重启。
在当前DP8默认部署上关闭本地缩容做对照时，同时显式设置
`DSV41_PREFILL_CHUNK_SIZE=16384`，恢复本轮对照使用的容量预算。

### 后续方案

MoE 内部 token 分块、BF16 A2A、indexed input GEMM 与融合 epilogue 均未实现或取得910B资格。
内部 token 分块可在完整 attention chunk 内复用有上界的专家缓冲：例如全局 B=16384、
内部块4096，阶段复用后的最坏专家 arena 约456.19 MiB/卡，包含该块完整 inverse。
这会增加路由组织与 kernel 启动，并降低专家权重复用。分块需要重建每块 metadata/order，
不能直接截取 expert-major order；所有路由贡献、DP padding、shared expert 和规约次序
都必须保留。参考上文有固定版本边界的 vLLM 实现。

A2A 可减少全局激活复制，但必须在910B验证不等长/空rank、stream、Graph及HCCL能力。
indexed load、SwiGLU或加权规约融合需要单独验收布局、clamp和累加合同，不能用FP8激活
替换当前FP16 routed intermediate来解释显存节省。

## 910B3 完整模型显存与吞吐对照

本节为阶段复用与准确本地容量的Python实现实测（ABI13）。为复现逐层计数和旧缩容策略，另设
`MOE_DSV41_MOE_NO_SYNC_TOKENS=0 MOE_DSV41_MOE_STABLE_ARENA=0`，
关闭后续计数跳过与稳定arena。当前ABI15默认策略未重新做完整模型计时。

物理 NPU0..7，DP8/TP1 + EP8，固定 seed171164994、64请求预算、DSpark、CED、
Radix、双向 bounded replay 与 target/draft Graph batch1..8。前三组均固定每DP
KV2326784 token、`mem_fraction_static=0.88`，全局 chunk16384 / 本地2048。

| 分配策略 | 全局chunk | 单卡最大arena/MiB | 32K×8窗口 allocated峰值/GiB | 正常prefill HBM采样最大/GiB |
|---|---:|---:|---:|---:|
| 原分配 | 16384 | 2256.75 | 56.2065 | 62.019 |
| 仅阶段复用 | 16384 | 1824.75 | 55.7747 | 61.841 |
| 阶段复用 + 准确本地路由 | 16384 | 554.72 | 54.5268 | 60.292 |
| 阶段复用 + 准确本地路由 | 32768 | 1102.37 | 55.8908 | 62.004 |

最后一组验证实际部署预算：不设置KV容量上限，自动规划为每DP2326912 token，
与前三组的2326784略有差异，不能当成严格固定KV的单变量对照。
chunk扩大一倍后，arena仍较原分配减少51.2%，prefill窗口allocated峰值低0.316 GiB/卡。

arena 为两个冷请求组（4K×8、32K×8）所有层/卡的实际独立存储高水位，包含完整 inverse。
准确本地路由组的32K×8单独arena高水位为549.49 MiB；路由不均衡与跨层高水位使实测
大于均衡估算228.75 MiB，不能宣称固定八倍缩容。相对原分配，arena 最大减少75.4%，
32K×8 的 allocated 峰值减少1.680 GiB/卡。

allocated 峰值由独立显存请求在每次 model forward 前同步并重置统计，结束时同步记录，
再取所有 forward/rank 的最大值。它只表示该 prefill 测量窗口，不是进程启动/全生命周期
峰值；也不包括 CANN/HCCL 的框架外分配。正常计时请求关闭该 instrumentation。
HBM列为五组正常prefill计时期间约2秒一次的`npu-smi`采样，包含allocator保留容量及
框架外分配；采样最大值不能当精确瞬时峰值。扩大chunk后，本轮物理HBM高水位接近原配置。

下表为一次预热后，三次冷请求的端到端秒数中位数，输出1 token；批总输入不超过262144。

| 输入×并发 | 原分配16384 | 仅复用16384 | 复用+本地路由16384 | 复用+本地路由32768 |
|---|---:|---:|---:|---:|
| 4K×1 | 0.8721 | 0.8909 | 0.9172 | 0.6952 |
| 4K×8 | 1.5615 | 1.5309 | 1.8422 | 1.3269 |
| 4K×64 | 8.7735 | 8.7085 | 12.3521 | 9.2303 |
| 32K×1 | 5.2861 | 5.2634 | 5.4320 | 3.8226 |
| 32K×8 | 8.4492 | 8.4144 | 9.0315 | 8.9586 |

阶段复用没有明显吞吐变化。准确计数以同步换容量，在全局chunk16384下，4K×64耗时
增加40.8%，32K×8增加6.9%。4K×8的原分配样本为1.1220–1.5859秒，存在明显波动，
不能将这一个中位数差值外推为稳定收益或损失。本轮按配置顺序启动，未做交替重启统计。

扩大到32768后，相对原分配16384，4K/32K单请求耗时分别减少20.3%/27.7%；
4K×64与32K×8仍分别增加5.2%/6.0%。该轮选择扩大chunk来兼顾显存与长请求延迟，
不是所有并发场景都获得吞吐提升。4K×8新配置样本为1.2838–1.7492秒，也有波动。

### 同步为何有代价

`metadata[1].item()` 等待当前流执行到计数可读，包含前序 attention、通信、router 与
partition 的依赖。CPU在读到计数后才能准备后续 arena / binding / GEMM，因此破坏了
CPU提交与NPU执行的重叠；EP通信又会传播rank间进度差。代价不是传输8字节的带宽。
等待前序工作本来就要执行，不能把 `.item()` 的CPU总时长当成优化新增耗时。

先用带调用栈的32K×8 profile确认读取来自`routed`：两个调度步，每卡42次读取与84个
专家GEMM；该长prefill的CED早期chunk各计算前21层。随后关闭调用栈，单独抓4K×64，
两个调度步每卡80次读取与160个专家GEMM，此时请求尾chunk计算完整40层。

轻量trace中rank0的80次`aten::item`合计1176.58 ms；其中
`aclrtSynchronizeStreamWithTimeout`为1172.31 ms，`aclrtMemcpy`为3.164 ms。
流等待中位数16.068 ms，标量拷贝中位数0.03762 ms；各rank等待中位数为6.956–17.267 ms，
拷贝为0.035–0.043 ms。这里直接区分了流等待与标量拷贝，不能把毫秒级等待称为8字节传输成本。
同一trace各卡160个专家GEMM device task合计230.34–297.76 ms。

CPU等待包含前序设备任务，与device task时长重叠，各rank也不能相加。
采集及同步导出会干扰请求：带栈32K×8 profile总耗时33.67秒，轻量4K×64为21.80秒，
均不作为正常吞吐；这些trace只用于定位机制，不能据此定量归因正常运行中的3.58秒回退。

容量与选块预算已分离，最终实现保留全局 `tiling_rows=kB` 与 `mean=kB/E_global`。
若改用本地均值，会连带改变BM选择和权重解码次数，不能将这种变化归因于同步。
未来若要消除精确计数同步，可继续评估上文的保守内部MoE分块；单纯异步拷贝计数，
仍不能让依赖该数值的主机分配提前执行。

## 当前Python路径：减少计数同步与arena抖动

MoE统一由Python提交gather、预绑定的两次GEMM与AscendFlow JIT SwiGLU、combine。
实验性的C++整链路提交与专用JIT桥接已移除，统一库升级为ABI15，拒绝混用旧库。
设备GEMM与激活数学不变，target/draft Graph保持开启。

`MOE_DSV41_MOE_NO_SYNC_TOKENS=4096`设置每步MoE的全局token预算，独立于attention的
chunk32768及prompt总长。当`B<=4096`，或现有arena已覆盖最坏`kB`时，使用有保证的保守
容量，省去本地计数读回；其他eager prefill仍准确读取`L`。设0恢复逐层计数。
不能用平均`kB/EP`或上一层的`L`判断容量安全，也不能仅把item改写为C++就消除设备等待。

`MOE_DSV41_MOE_STABLE_ARENA=1`修正跨层高水位生命周期：原来按本地`L`四倍下降缩容，
同一全局预算下的路由不均衡也会触发释放，导致下一层重新扩容。现在同一全局route-slot
预算保留高水位，只在该全局预算缩小四倍时释放eager arena。该标志设0恢复旧策略。
Graph旧arena generation与预绑定调用仍保留，arena增长/缩小不要求重新捕获。

小请求以保守容量换去同步：本模型全局B4096时arena约456 MiB，准确本地计数的均衡
估算更小。实际容量由各层路由高水位决定；显存紧张时将同步跳过预算设0。
接口与构建合同见[原生GEMM](../../deepseek_v4_1_kernels/docs/quant_grouped_gemm.md)。

### C++主机编排的取舍

此前以相同设备kernel、保守容量对照，C++令本地CPU提交墙钟约1.08→0.38 ms，
Python函数调用279→62；该计时包含运行时提交/排队，不含attention/HCCL/global router。
但同进程全模型、稳定arena与准确计数下，4K单请求0.6995→0.7044秒，32K单请求
3.8147→3.7693秒；高并发还有调度双峰与基线漂移，未确认稳定收益。因此最终保留Python。

C++安全容量组合的历史结果不作为当前Python默认的验收；该组合的端到端代价仍需单独测量。

## 数值、Graph 与验收范围

- 当前ABI15共569项CPU单元与arena/策略检查通过，其中32项覆盖连续视图、阶段读写
  不重叠、inverse独立容量、零行、Graph世代保留、eager增长/缩小释放、稳定arena、
  安全计数跳过。
- 此前48组NPU EP路由检查，包含紧凑buffer前后canary、原始高slot inverse、热点/零本地专家、
  不等长DP与padding，覆盖eager及更新输入的Graph。
- 当前ABI15由Python提交的八卡EP8真实六个checkpoint专家，对独立FP64参考、HCCL和动态DP Graph验收；
  prefill为6/2048/8192/16384/32768行，包含零本地路由rank及arena增长/缩小后旧Graph replay。
- ABI13完整模型前三组通过两组显存请求、五组冷prefill计时，以及prefill后1/8/64并发、
  各64输出token的decode。全局chunk32768组的验收如下；均不作为当前ABI15的重复验收。
- 全局chunk32768、自动KV组通过相同显存/prefill/decode检查，以及32路decode与4路
  prefill重叠、57项文本/冷热缓存bounded replay、26项图像replay；target/draft Graph保持开启。
- 同一服务另通过8路接近1M冷prefill：每请求1048449输入token、输出1 token、缓存命中为0，
  八路均返回42，总耗时405.40秒。长输入阶段单卡HBM采样最高62.117 GiB、最少物理余量
  1.883 GiB；该单次冒烟验证显存与执行，不代表长上下文decode或任务质量。测试服务已关闭。

原始数据均保留在本地忽略的`runs/`，不提交：

| 目录 | 用途 |
|---|---|
| `grouped-gemm-memory-research/` | 固定CUDA源码快照与容量模型 |
| `moe-memory-opt/` | ABI13构建、资格、完整模型对照与同步trace；最终组为`compact-final/`、`chunk32768-final/` |
| `moe-host-opt/model-final/` | 已移除C++主机编排的历史消融 |
| `moe-host-python-only/` | 当前ABI15构建、569项CPU检查与Python eager/Graph八卡资格 |
