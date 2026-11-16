# MoE-Ascend-Opt

当前范围为 DeepSeek V4.1 / Ascend 910B3 + Kunpeng 的 CPU MoE offload。
优先模型 `/mnt/models/DeepSeek-V4.1-Flash-1017`。

## 代码边界

- NPU 模型适配与通用算子统一来自 `../dsv4.1-npu-opt/sglang/`，当前环境应安装该
  checkout。不要重新复制 attention、Engram、KV、CED/replay、DSpark、Router 或
  dense/shared 实现；不修改 SGLang 或 sgl-kernel-npu 源码来绕过接入问题。
- `cpu_moe/` 保有 MXFP4 CPU core、NUMA worker、Torch binding 与 NPU callback。
  `src/core/` 为独立计算核心，`src/bindings/` 为 Torch 绑定，`src/bridge/` 为 NPU 桥接；
  `tests/` 与 `benchmarks/` 分开，构建入口为 `python cpu_moe/build.py`。
  `nanovllm_ext` 名称保留；`NANOVLLM_BUILD_NPU=0` 支持 CPU-only 构建。
- `moe_ascend_npu/src/moe_ascend_npu/integrations/` 仅接入参数、CPU method、
  checkpoint 所有权和 shared/routed 重叠。通过 SGLang 原生插件加载；不恢复 `.pth`
  自动补丁或 Python import 拦截。
- `offload/` 管理 pinned/context 生命周期和 streaming prefill 供给。
  `native/mxfp4_prefill/` 是唯一保留的 NPU 补充组件，Torch namespace 为
  `moe_offload`，不与 SGLang 的 `dsv41` 重复注册。
- 补充组件沿用 DeepJIT、裸 Ascend C API、静态资源/事件和 persistent launch。
  host helpers 与 DeepJIT 从安装的 SGLang 取用，构建产物快照，不维护源码副本。
  重构不随意改变 tile、同步、lookahead 或数值顺序。
- 用户已授权删除旧模型、Q4_0/Q8_0、动态缓存和 W4A16 MoE；已移除的实现可从 Git
  历史恢复，不再承担其兼容或回归。
- subagent 仅按当轮用户的明确授权启动。

## 数值与资源合同

- CPU 权重始终保持4 bit压缩存储和每32元素一个字节 scale。FP4→INT8 只在寄存器
  解码，不预展开 INT8 权重，也不写 INT8 权重暂存区。
- CPU 激活每32元素使用 INT8 + FP32 scale；gate/up 的 BF16 handoff、gate 上限
  clamp、up 对称 clamp、SwiGLU、down 路由加权和 CPU FP32 规约保持既有语义。
- 模型 MoE TP/EP=1；CPU TP 指单进程 NUMA 张量并行，不走 HCCL。默认4 NUMA、
  各20 worker，总80个。大小 batch使用相同预算，不写 kernel batch 上限。
- repack 使用既有 worker first-touch，异常在线程池 join 后传播，全部分片完成
  才发布专家。checkpoint 按 expert-major 流式加载，不保留整层原始副本。
- 同 token 重复专家 slot 仍逐项计算与累加；跨 token 聚合不等于消除所有重复计算。
- 大 prefill 的专家经压缩 pinned/device ring 供给 NPU，host 不增加完整权重副本；
  NPU 使用 BF16，与 CPU INT8 激活路径不逐位相同。
- NPU 模型/draft dense 与 shared 使用 SGLang 的 W8A16 G256，forward BF16 输入输出。
  attention/SWA/C1/C2 KV 为 BF16，Indexer K 为 INT8，Engram host 表保持 FP8+E8M0。
- 保持 NPU Graph，不能随意传 `--disable-cuda-graph`。Graph buffer地址固定，
  capture前预热，replay/热路径不编译。eager pinned context按完成事件退休。

## 构建与验证

- 产物按不可覆盖路径原子发布，构建 workspace与测试产物分目录，不覆盖加载中的库。
  NPU测试显式绑定物理卡。不得 reset NPU 或干扰其他进程。
- CPU GEMM/repack：`bash cpu_moe/tests/run_mxfp4.sh`。
  CPU MoE与真实权重：`test_mxfp4_moe.py`、`test_mxfp4_moe_checkpoint.py`。
  bridge/adapter：`test_mxfp4_moe_npu.py`、`test_mxfp4_sglang.py`、
  `test_dsv41_shared_overlap.py`。
- prefill数值与Graph：`moe_ascend_npu/tests/test_mxfp4_prefill*.py`，保留独立参考。
  Engram等通用NPU算子的回归归SGLang维护，接入需实际走包含修复的路径。
- 注册host memory必须验证真实设备读取，不能凭注册API成功认定可用。
- 报告性能需说明NUMA/worker、CPU TP、token/路由分布、计时范围、Graph、DSpark
  接受率和精度政策；区分有效权重字节、DDRC实测流量与NPU物理HBM。
- 原始JSON/CSV/trace放忽略的`runs/`，文档只保留用法、合同和验收结论。
  不将短HTTP冒烟描述为完整任务质量、跨batch一致性或长上下文验收。
- 脚本的基准、profile 和离线测试分别在 `scripts/benchmarks/`、`profiling/`、`tests/`；
  Python 工具从仓库根目录用 `python -m scripts.<目录>.<模块>` 运行，入口见 `scripts/README.md`。

文档入口 `docs/README.md`，部署 `docs/deepseek_v41.md`。
`AscendFlow/`为忽略的独立worktree，不属于当前重构；不改动其源码或环境。
