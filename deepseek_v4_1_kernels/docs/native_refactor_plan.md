# Native 全组件重构方案

目标是可读、可维护、便于调优且性能不回退的代码。实现与命名以
[Ascend C 标准](../native/CONVENTIONS.md) 为准；构建以 [build.md](build.md) 为准。
现有代码仍需逐项整改，不能将“已接入 DeepJIT”视为完成。

## 执行顺序

1. 按 `native/components.json` 审查全部 20 个组件，核对实际调用和数值合同；
   在组件 README 写清 JIT/runtime 参数、内存布局、事件表、主流水及待删项。
2. 使用现有 DeepJIT/CMake：稳定参数直接编译，device 改为清楚的裸 C API 流水。
   删除无意义包装、重复初始化、动态事件获取、模型前缀宏和不存在场景的 fallback。
3. 分开可读性迁移、正确性修复和优化。保留现有有效分块、地址、数值顺序及同步；
   调度/布局优化有实际瓶颈与收益证据才采用。
4. 代码审查后执行相应构建、独立数值和更新输入的 Graph 检查；不在代码未整理完时
   自动开全量 benchmark。各任务独立物理卡、构建/cache/结果目录，不固定分配卡号。
5. 最终产物用普通 msprof 的 kernel time 做 A/B，必要的任务 PMU 解释实际瓶颈。
   超过 1% 的差异核对产物与任务归属后定位；不追 1% 以内波动，不以 host 发射时间归因。
6. 更新组件合同和逐项资格，原始数据放 `runs/`。是否使用代理或并行由用户当轮安排，
   本计划不预设代理分组，不冻结旧实现，也不授权额外扩项。

## 全组件重点

| 组件 | 重点 |
|---|---|
| attention | 固定 heads/depth/物理 stride 与 live 页表/窗口分离；QK、softmax、PV handoff |
| qli | 自有 DeepJIT 实现；INT8 dot、FP16 舍入、FP32 规约和候选/top-k 合同 |
| compressor | ratio/width、pending/accepted-prefix 状态、prepare/commit、初始化所有权 |
| position_quant | RoPE/量化/cache 布局；真实 slot/位置、mask 和尾块 |
| page_metadata | 固定物理容量/stride 与 live 请求分离，分页稀疏写入 |
| elementwise | width/dtype 编译化，RMS/分离或打包 SwiGLU，设备有效前缀 |
| mhc | 分支数/width、IEEE FP32、投影/Sinkhorn/state 流水，去掉跨算子私有头依赖 |
| engram | 实际注册 host 读取、压缩 FP8/E8M0、稳定地址和命中行解码 |
| engram_ops | 整数 hash、history commit、gate 的几何与状态，避免隐藏同步 |
| w8a8 | group/layout/worker 常量、INT32→FP16→FP32 数值边界、量化与 GEMM |
| projection | 稳定 K/N/groups/stride、动态有效 extent、矩阵状态和 FIX 导出 |
| mxfp4_prefill | 压缩格式、真实 panel/ring 合同，激活与路由流转 |
| router | experts/top-k 编译化，top-k/histogram/fragments/compact 的发布与退休 |
| moe_routes | gather/combine/partition/tile plans；metadata、逆映射与有效前缀 |
| ced | metadata 与行搬运，固定行布局、live tail map、host 排除不支持范围 |
| dspark_schedule | gamma/稳定配置与 live 预算分离，FP32 survival、排名和 Scalar handoff |
| fp8_weight | 32×32 scale group、转换与尾 tile，固定地址和初始化 |
| mxfp4_weight | panel/layout/compact 编译化，打包表与 scale 编码，去动态布局重复计算 |
| quant_grouped_gemm | 通用命名、稳定参数和原有高效流水；去薄包装及宽 stride 兜底 |
| grouped_gemm_metadata | AICPU 暂留 AOT，保持 metadata ABI 与消费者顺序 |

benchmark 同步整理输入、状态恢复、阶段声明、采集和解析；正式代码不从 `runs/`
导入临时驱动，不用 monkey patch。每个算子复用统一的普通 msprof 口径，不维护私有
Event/Graph 计时循环。实际迁移范围见 [benchmark 清单](../benchmarks/cases/README.md)。

## 验收边界

每个组件分别记录代码审查、编译/准备、数值、Graph、性能/PMU；证据绑定实际源快照、
host 库和 device 产物。编译数量按真实使用配置统计，不能沿用历史 18/43/85 等总数。
不得扩大到 SGLang 源码修改或完整模型验收。已弃用 AF grouped GEMM/单专家不恢复，
QLI 不依赖 vendor；公共层只做必要集成，不另建框架。

旧分组、固定卡号和中间版实施流水账保存在仓库根
`runs/native_docs_archive_20261108/native_refactor_plan.md`，不作为本轮执行指令。
