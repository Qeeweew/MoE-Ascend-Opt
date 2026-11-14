# MoE-Ascend-Opt

面向 Ascend NPU + Kunpeng CPU 的 MoE 推理优化工程。核心交付是独立包
`moe_ascend_npu/`：它以 monkey patch 和 `.pth` 自动注入的方式扩展官方
SGLang，而不维护 SGLang 或 `sgl-kernel-npu` 的源码分叉。

## 当前重点：DeepSeek V4.1 / Ascend 910B

- 优先支持 `/mnt/models/DeepSeek-V4.1-Flash-1017`，目标平台为
  **Ascend 910B（当前机器为 910B3）+ Kunpeng CPU**。工作范围包括模型加载、
  NPU 算子适配、CPU MoE 卸载，以及 prefill / decode / NPU Graph 的完整推理链路。
- 本轮固定政策：主 attention / SWA / C1/C2 KV 为 BF16，Indexer K cache 保留
  INT8；Engram 表在主机保留 FP8 + E8M0 压缩存储，命中行解码为 BF16；shared
  experts 独立放 NPU；主模型/draft dense 与 shared experts 使用 W8A16 G256、
  BF16 输入/输出（INT8 权重与 raw FP16 scale 启动时 N16 repack，forward 不量化激活）；其他 FP8 计算改用 BF16，必要的 FP32 统计和状态保留。
  需要支持 CED，按最后 KV source 确定切点，后半段 prefill 只计算请求窗口尾部。
  详细实施方案与当前缺口见 `deepseek_v4_1_kernels/IMPLEMENTATION_PLAN.md`。
- 当前先交付独立算子并测试，再考虑全链路替换：INT8 QLI 使用项目自有Ascend C实现，
  固定版本vllm-ascend arch22只作为独立语义/性能基线，不进入生产编译依赖；Engram FP8 解码 / host gather 使用 Ascend C
  （重点参考 asc-devkit）。当前统一重构全部 native 算子，默认使用 Ascend C C++ API，
  Cube 可使用 CATLASS。CMake 构建 host 扩展，AICore 采用 DeepJIT；AICPU metadata 暂留 AOT。
  既有原生 quant_grouped_gemm 也审查参数、布局和同步组织，不无故改算法；
  已弃用的 AF grouped GEMM / 单专家验收接口不迁移、不接回生产。
  新算子接口只服务 V4.1 / 910B，不承担旧 V4 或其他芯片的兼容工作。
- 后续独立算子使用 Ascend C，沿用 asc-devkit API 合同、独立数值参考和 Graph 验收。
  迁移不得导致性能回退；结合 msprof op PMU 做 roofline 分析，针对实际瓶颈继续优化。
  区分有效/补齐计算、L2 前端 GM 流量与物理 HBM 流量，不伪造不可观测的屋顶。
- subagent 使用遵循当轮用户授权；本轮明确要求前置基础通过后并行迁移与优化，主代理负责公共层、集成、复核和自测。测试显式绑定物理NPU，
  构建与测试产物分目录，避免重编译覆盖已加载的库。
  Engram 优先验证注册 host memory 的实际设备读取和性能，不能只凭 API 成功推断可用。
- 新镜像中的 SGLang 算子兼容性需要逐项确认。先沿实际模型调用路径定位缺失算子、
  不支持的 dtype / layout 和硬件限制，再实现或替换；不能由上游存在接口或其他
  Ascend 型号支持该算子，就推断 910B 可用。
- DeepSeek V4.1 新增的 910B kernel 先独立存放在仓库根目录
  `deepseek_v4_1_kernels/`，包括按需添加的 Ascend C、Python / Triton 和
  host launch / tiling 代码。host 显式按组件增量构建；device 使用 DeepJIT 按需准备或显式预编译，
  bind 时已知且影响代码生成的稳定几何（如 heads/head_dim、层 K/N、tile 配置）可纳入
  DeepJIT key，用模板/constexpr 消除运行时工作，只编译实际使用的配置，不预展开维度
  的笛卡尔积。live 长度、路由和 page 内容保留运行时；persistent worker 数在 prepare
  查询并确定后进入 JIT 计划、device 使用 constexpr，launch grid 必须匹配，不写死核数。
  Cube 边界 extent 可动态。
  热循环预绑定、Graph 捕获前预热，热路径与 replay 不编译。
  统一规范见 `deepseek_v4_1_kernels/native/CONVENTIONS.md`、`native/JIT_HOST_API.md`，
  全组件方案和构建设计见 `docs/native_refactor_plan.md`、`docs/deepjit_integration.md`。
  QLI 重写需与原先已优化的上游基线比较，结合 910B PMU/roofline 审查并验证实际优化。
  产物以不可覆盖路径原子发布；wheel与SGLang接入方式待定，
  不预先并入 `moe_ascend_npu/`。算子资格见该目录 `OPERATOR_STATUS.md`。
  调用接口统一在 `ops/`，共享运行逻辑在 `runtime/`，离线构建在 `builders/`；
  测试组与运行入口见 `deepseek_v4_1_kernels/tests/README.md`。
- 当前已完成 MXFP4 × INT8 CPU MoE、单 NPU 桥接，以及 SGLang + DSpark 的
  短 prompt HTTP 冒烟验证（单请求、6/8 并发、17 请求、串行重复；target/draft
  Graph 捕获 batch 1..8），以及 Radix 128/256-token 前缀命中的 10 请求回归：
  冷/热与共享前缀输出 token 和 selected logprob 一致。当前启动脚本默认开启
  CED、Radix 与 NPU Graph；CED同进程固定prompt、零缓存命中的TTFT实测加速1.81348倍。
  128-token页对齐保证C2 pair完整，原生请求状态在slot释放时原地清理。
  **任务质量、跨 batch 数值一致性与encoder replay仍未验收**；
  不能将这些短请求回归描述为完整模型适配完成。
- 既有 Qwen3 W4A16 / 动态专家缓存路径继续保留；它们的已验证边界不能直接
  套用到 DeepSeek V4.1，MXFP4 路径也不能直接复用 Q4_0 的权重语义。

## 架构边界

- **不得修改** `sglang` 或 `sgl-kernel-npu` 源码。现有 `moe_ascend_npu` 的集成逻辑放在
  `moe_ascend_npu/moe_ascend_npu/patches/`；通过 `.pth` 的延迟 bootstrap
  在 NPU 进程导入 SGLang 后生效。
- `moe_ascend_npu/` 提供 Ascend C W4A16 MoE kernel、Triton Int4 repack 和
  SGLang 补丁（含现有 MXFP4 CPU 卸载接入）；`Int8-gemm/` 独立构建为
  `nanovllm_ext`，提供 ARM NEON / NUMA 感知的 CPU MoE 后备（含 MXFP4 × INT8）。
- 保持 NPU Graph 开启，新增 kernel 和桥接必须支持稳定地址与 replay；
  **不要随意传 `--disable-cuda-graph`**。
- kernel 不得硬编码 batch-size 上限。“小 batch”描述的是私有化 decode 场景，
  不是接口限制。
- 动态专家缓存由 `cache.py`、`expert_cache_method.py` 和 `cache_graph.py`
  实现。它是**固定显存预算的跨层 expert-instance 缓存**，不是 KV Cache
  动态扩容，也不是按层整体换入换出。

## AscendFlow 编译器 worktree

- `AscendFlow/` 是从 `/root/workspace/xdsl-910b/AscendFlow` 创建的独立 Git
  worktree，分支为 `feat/deepseek-v4-1-910b`，初始提交为 `7b3d079`。
  编译器改动在该 worktree 内进行，原工作区继续独立开发。
- 该目录由外层仓库忽略，源码与提交归属 AscendFlow 自身仓库；不将编译器源码
  复制进 `deepseek_v4_1_kernels/` 或 `moe_ascend_npu/`。
  新 kernel 已使用独立离线构建；创建 worktree 不代表已完成模型集成。
- 开发编译器前阅读 `/root/workspace/xdsl-910b/AGENTS.md`，以及当前 worktree
  `docs/development/` 中的 `README.md`、`compilation-invariants.md`、
  `source-layout.md` 和相关合同。原说明中的工作区路径按本地实际位置解析。
  保持唯一 DSL 编译路径与通用编译能力，遵守真实访问、生命周期和有限同步资源合同。
- 编译器使用独立 Python 环境；参考材料、已有 `.venv` 和实验产物不随 worktree
  复制，不改动原开发环境或当前 SGLang 环境。

## DeepSeek V4.1 CPU MoE 约束

- 权重在内存中始终保持 **4 bit 压缩存储**，允许启动时 repack；FP4 → INT8
  查表解码只在寄存器内进行，**不得预展开为 INT8 权重或写入 INT8 权重暂存区**。
- 激活使用 **每 32 个元素一个 FP32 scale** 的 INT8 量化。
- 本路径中的 **TP 指 CPU 内部 NUMA 张量并行**：gate/up 按中间维分片，down
  计算各分片 partial，最终在 CPU 内完成 FP32 规约并返回完整结果。
  不走 HCCL，也不把它解释为多 NPU TP；它与 SGLang `--tp-size` 独立。
  当前 SGLang 接入要求模型 MoE TP/EP=1。
- 默认 **4 个 NUMA 节点，每节点 20 个计算 worker，共 80 个**，大小 batch
  使用相同预算；显式配置可以覆盖。
- 启动时 repack 也复用这些 NUMA worker，按不重叠 panel 并行写入压缩权重和
  scale；输出由 worker first-touch，不在 launcher 上预先清零。所有分片成功后
  才发布专家，异常必须在线程池 join 后传播。首次加载与重复加载应分别计时。
- 小 batch 优先提高压缩权重读取带宽利用率，大 batch 优先提高计算利用率。
  DSpark 默认一次 6 个 token、每 token top-k=6，按专家聚合跨 token 路由，
  复用权重加载与解码；底层 MR=1..8 均有模板特化，更多行继续分块计算。
- 同一 token 的重复专家 slot 当前仍逐项计算并正确累加，尚未合并路由系数；
  不得把跨 token 的专家聚合描述成已消除所有重复计算。

## 动态专家缓存规则

- NPU cache、备用 slot 和 `slot_table` 在启动时一次性分配；之后仅原地更新
  内容与表项，不能因缓存替换改变 tensor 地址或触发 graph recapture。
- 活动 slot 在 KV Cache 规划前按层均匀填满；Prefill 可以读取现有缓存，命中走
  NPU、未命中走 CPU，但不参与路由热度统计或替换，动态更新仅由 decode 驱动。
- 命中路由走 `fused_moe_w4a16_cached`；未命中路由走 CPU Q4_0 partial MoE；
  两路加权结果相加。所有被路由专家必须计算，不能以命中率为由丢弃贡献。
- 路由热度统计须排除 NPU Graph padding。替换在 graph replay 之前的图外边界
  发布，遵循“写备用 slot → 发布 slot table → 下一次 replay”的顺序。
- 缓存评分使用 decode route 频率；不能用 gate score 代替计算成本，所有被路由
  专家仍必须完整计算。缓存满载后每个更新窗口最多替换 8 个，避免大批量抖动。
- 保持 CUDA/NPU Graph 开启；**不要随意传 `--disable-cuda-graph`**。动态缓存
  与 `--enable-moe-offload`（全层 CPU 卸载）互斥。
- 当前已验证边界：Qwen3 compressed-tensors 对称 Int4、模型 TP=1。模型 TP>1
  需要 rank-0 决策与 slot delta 广播后才可宣称支持；此处与 CPU 内部 NUMA TP 区分。

## 常用命令

```bash
# Python 补丁包与 CPU 后备（后者仅全层卸载/动态缓存需要）
pip install -e moe_ascend_npu/
pip install -e Int8-gemm/ --no-build-isolation

# 构建 Ascend C kernel；构建脚本会安装 .pth 自动注入钩子
cd moe_ascend_npu && bash build_kernels.sh

# 若需要手动重装/移除自动注入钩子
python -m moe_ascend_npu._install_pth install
python -m moe_ascend_npu._install_pth remove

# NPU 正确性与缓存策略测试
cd moe_ascend_npu && bash tests/run_all.sh
```

## 验证与文档

- 文档入口为`docs/README.md`，当前部署见`docs/deepseek_v41.md`。文档只保留用法、
  合同和验收结论；原始JSON/JSONL/CSV、trace及调试流水账放本地忽略的`runs/`，不提交。
- DeepSeek V4.1 新增 / 修改算子时，先核对真实调用的 shape、dtype、layout、
  scale 和 clamp 语义，再与独立参考验证；覆盖 prefill、decode、小 batch
  （含 6 token）和较大 batch，NPU 路径还需验证 eager 与 Graph replay。
  分别记录待排查、已实现、单算子验证和端到端验证状态。
- CPU MXFP4 修改按涉及范围运行 `bash Int8-gemm/test/run_mxfp4.sh`（GEMM）、
  `Int8-gemm/test/test_mxfp4_moe.py`、`test_mxfp4_moe_checkpoint.py`；涉及 NPU 桥接或 SGLang
  接入时再运行 `test_mxfp4_moe_npu.py`、`test_mxfp4_sglang.py`。
  具体命令与独立参考语义见 `docs/mxfp4_cpu_moe.md`。
- 报告 CPU MoE 性能须说明 NUMA / worker 数、CPU TP、token 数、路由专家重合度，
  以及计时是否包含量化、路由、CPU 规约、repack 和 NPU 传输；区分带宽与计算瓶颈。
- 修改 cache policy、slot 发布或双路径计算后，至少运行
  `moe_ascend_npu/tests/test_cache_policy.py`；涉及 kernel / repack 时运行
  `bash moe_ascend_npu/tests/run_all.sh`。
- 端到端缓存实验使用
  `moe_ascend_npu/tests/benchmark_expert_cache_prompt.py`；报告性能时区分固定
  prompt 稳态结果与 matched ShareGPT A/B，不能将前者外推为通用收益。
- 包架构和完整参数：`moe_ascend_npu/docs/architecture.md`
- DeepSeek V4.1 CPU MoE：`docs/mxfp4_cpu_moe.md`
- MXFP4 GEMM：`docs/mxfp4_cpu_gemm.md`；NUMA 读取带宽：`docs/numa_read_bandwidth.md`
- 专家缓存设计：`docs/design/dynamic_offload.md`
- 不要对未阅读全文的论文作实现、对比或“首次”断言。
