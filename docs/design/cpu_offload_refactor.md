# CPU offload 重构

分支`refactor/cpu-offload`，基于`f0a07d8`；SGLang环境替换为邻接checkout的
`1c653e07`。本轮用户授权删除旧模型与W4A16 MoE，不再保留其兼容路径。

## 当前边界

| 位置 | 职责 |
|---|---|
| SGLang分支 | NPU模型、attention/KV、Engram、CED/replay、DSpark、Router、W8A16 dense/shared与通用NPU kernels |
| `cpu_moe/` | 压缩MXFP4 CPU core、NUMA worker、Torch binding、callback report和NPU stream bridge |
| `moe_ascend_npu/src/moe_ascend_npu/integrations/` | 原生plugin entry point、CPU method/checkpoint、shared/routed调度 |
| `offload/` | 固定地址Graph/eager context、pinned NUMA memory、streaming prefill供给与选择 |
| `native/mxfp4_prefill/` | offload独有的压缩解码/gather/activation/scatter与融合提交 |

删除了旧Qwen/Minimax、Q4_0/Q8_0、动态expert cache、W4A16 MoE，以及本地通用V4.1
patch/kernel/test副本。旧源码、构建与原始实验仍可由Git历史和本地忽略目录恢复。
旧kernel工作区的本地构建、日志、环境与缓存已归档至`runs/archive/deepseek_v4_1_kernels/`，
根目录不再保留该工作区；当前构建与启动不依赖此归档。
保留的CPU GEMM、完整MoE算法和NUMA线程池源码未改动。

CPU工程由原`Int8-gemm/`整理为`cpu_moe/`，计算核心、Torch绑定和NPU桥接分别位于
`src/core/`、`src/bindings/`和`src/bridge/`，独立测试与微基准分开放置。
构建publication保持在`cpu_moe/build/`，扩展名`nanovllm_ext`不变。
服务启动/检查/冒烟位于`scripts/`；基准、profile和离线测试按用途分目录，
Python客户端从仓库根目录以模块运行，入口见[工具说明](../../scripts/README.md)。

## 接入与构建

SGLang的`sglang.srt.plugins`在launcher和scheduler worker加载`moe_cpu_offload`。
仅`MOE_CPU_OFFLOAD=1`启用，不使用`.pth`自动补丁、import hook或自建插件框架。
显式服务入口为`python -m moe_ascend_npu.serve`。

adapter只包装CLI、FusedMoE构造、CPU专家加载所有权和DeepseekV2MoE调度。
checkpoint reader、Router、shared linear均调用SGLang版本；同步支持新版
`leave_output_sum`与`return_moe_output`。不承担任意历史SGLang接口兼容。

CPU权重按expert-major流式加载，最多暂存当前专家的六个原始tensor；完成后交给
NUMA worker repack，删除了整层原始参数staging分支。callback manager已从旧混合
Q4/Q8模块抽出。Python method的权重/策略与Graph bridge分离。

CPU提供CPU-only/NPU两种构建，各有独立workspace。CPU与prefill产物按不可覆盖
version路径原子发布。prefill注册为`moe_offload`，SGLang保持`dsv41`，避免重复注册。
prefill的host helpers/DeepJIT来自已安装SGLang；仅将所需helpers快照到构建产物，
不在仓库保留第二份builder、DeepJIT vendor或通用NPU源码。

streaming调度仍留在offload包，大eager prefill保留压缩传输；decode/verify保持
CPU callback Graph与独立NPU shared重叠。权重ABI4、分块、预取、事件和数值顺序
没有随结构迁移更改。CPU激活group32 INT8，NPU streaming BF16，不要求两者逐位相同。

## Engram修复与环境

SGLang当前版本包含`214043b4`：prefill replay重建Engram history统一调用
`hasher.history_row(preceding)`，将可能超INT32的多模态padding token归一化再写入
INT32 history。本仓库已删除旧的手动补零实现，不通过补丁覆盖新路径。

原环境的SGLang来自`/sgl-workspace/sglang/python`，现已替换为
`/root/workspace/dsv4.1-npu-opt/sglang/python`。原native产物ABI19不适用于新源码，
已在独立`sglang/build/cpu-offload-native`重建ABI22。
系统Python中offload包为0.2.0，CPU扩展为0.1.0；旧自动注入hook已移除。
SGLang的editable发行版本显示0.0.0，身份以源码路径和Git commit为准。
SGLang及sgl-kernel-npu源码未修改。

## 验证

本轮绑定物理NPU7，logical0；数值测试CPU worker可显式限制到每节点2个。
标准服务默认仍为CPU NUMA TP4、每节点20worker。

已通过：

- GEMM独立参考、64组逐字节parallel repack、worker first-touch与异常恢复。
- 94个完整CPU MoE用例；真实checkpoint的M1/5/6/7/8/33、CPU TP1/2/4/8。
- CPU-only扩展独立构建；关闭Torch设备后端自动导入时，无需导入Torch-NPU即可加载。
- 单NPU FP16/BF16/FP32 bridge，M1/5/6/7/8/33，更新输入/路由的Graph replay。
- SGLang实际FusedMoE构造、dispatcher/combine、eager context退休与保留Graph。
- shared/routed重叠、padding、一次路由缩放、`leave_output_sum`、变更输入Graph。
- inert package import、显式plugin、spawn子进程和CLI。
- prefill的全部有限E8M0、signed zero/overflow、紧凑K tail、CPU TP1/2/4/8、
  M0/1/6/8/33/129/1025、跨tile重复路由、非默认stream、跨engine共享workspace。
- decoder/完整原语的更改权重Graph；独立构造ABI4 payload的JIT/Graph验证。
- 真实checkpoint prefill M1/6/33、SGLang最新INT32 Router plan的M6/33与padding。
- 注册pinned ring经过H2D与NPU解码验证，NUMA2页面在CPU worker重排后仍保持归属。
- 默认启动脚本`--check-only`，SGLang/offload包与native ABI身份检查。

真实模型已通过单NPU完整加载、target/draft Graph batch1/2捕获与HTTP冒烟。
配置为物理NPU7、CPU TP4×20、4K context、8192 KV、最多2个并发请求、1024 prefill
chunk，保留DSpark、CED、Radix和encoder replay。四个短请求（并发2）、两个512-token
prefill、256-token前缀命中（128 encoder replay token）及Chat Completions均通过。
原生generate请求的selected logprob有限。decode/prefill及两轮对话客户端已适配
当前SGLang recipe API，并完成最小调用检查；对话检查不含judge评分。测试服务已停止，
物理NPU7无本任务残留进程。
未做性能A/B，不宣称新的加速或完整性能无回退。任务质量、一般跨batch一致性与
长上下文仍需独立验收。原始日志放忽略的`runs/cpu-offload-refactor/`。
复现入口为`bash moe_ascend_npu/tests/run_all.sh PHYSICAL_NPU`。

目录整理后，CPU core逐字节核对未变；在新路径重建CPU-only/NPU扩展，并通过
GEMM/repack、94个CPU MoE用例、单NPU eager/Graph桥接、SGLang adapter和插件spawn
检查。streaming prefill开启/关闭两种启动前检查均通过；8个工具CLI、6个离线分析
测试及本地文档链接检查通过。日志位于忽略的`runs/layout-cleanup/`。

## 后续优化

先固定新版本的CPU offload基准，再按真实target/draft路由分布优化。
优先考察route/workspace分配、最慢worker与barrier、NUMA权重落点、压缩读取和
MR1/2混合微核；大prefill单独分析producer/H2D/decode/Cube流水线。
CPU core、bridge、完整step分别计时；DSpark同时报告接受长度和最终吞吐。
不将EVENT_WAIT当作PCIe拷贝时间，不把有效权重字节当作物理DRAM流量。
