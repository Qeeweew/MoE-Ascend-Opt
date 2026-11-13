# Native 算子重构与迁移：临时执行指令

本文件适用于 `deepseek_v4_1_kernels/` 全目录。
这是本轮重构的执行约束，不是现有代码已符合规范或已经验收的声明。
详细 `.asc` 标准见 [native/CONVENTIONS.md](native/CONVENTIONS.md)，开始修改前必须阅读。
以下要求记录了用户最新决定：**DeepJIT + 裸 Ascend C API + 静态资源与事件 + 简单实现**。
旧文档中的“默认使用 Ascend C C++ API”“按 shape 全部动态传参”或
“用 msprof op/Event/Graph 区间验收性能”等安排已被本轮要求替代。

## 1. 工作范围与目标

- 目标平台仅 DeepSeek V4.1 / Ascend 910B，当前设备为 910B3。不要增加其他芯片、
  旧 V4、任意 stride/layout 的兼容路径。
- 对照真实调用方确定 shape、dtype、布局、scale、舍入、clamp、状态写入和 Graph 合同。
  从 `ops/<op>.py`、`native/<op>/binding.cpp` 和实际模型调用路径开始，不根据测试输入猜接口。
- 重构目标是代码可读、流水可分析、方便继续优化；不能只将原实现搬进更多类和头文件。
  删除多余封装和已排除的分支，不新增同义词 API。
- 重构不能造成性能回退。既有 native `quant_grouped_gemm` 审查并简化，
  不无故改变其分块、解码、布局、lookahead 和调度。已弃用 AF grouped GEMM / 单专家
  入口不迁移、不接回生产；QLI 使用项目自有实现，不依赖旧 vendor QLI。
- 任务分配到哪个组件，就完成该组件的 host、device、接口与对应验证；不要擅自扩大到
  其他算子、公共 runtime、整个 benchmark 框架或全模型集成。必要的跨层改动明确列出。
- 不修改 SGLang / sgl-kernel-npu 源码；不 reset NPU，不关闭 NPU Graph，不查询 UB 容量。
  UB/L1/L0 预算从目标 SDK 和架构合同取得，实际可用核数仍须在准备阶段查询。
- 工作树已有大量修改，不 reset、清理或覆盖他人工作，不擅自提交。保留对照产物身份
  不等于冻结旧源码，也不是再复制一份旧 kernel 包装成“新实现”。
- 本文件不授权启动 subagent。单个接手 agent 自行完成分配范围，除非用户另有明确安排。

## 2. 必须遵守的实现选择

1. **AICore 使用现有 DeepJIT 集成。** CMake 只统一构建 host 扩展及暂留的 AICPU metadata。
   复用 `native/common/jit.h` 和既有准备/发布机制，不另起编译、缓存或 launcher 框架。
2. **prepare/bind 已知、参与代码生成的参数直接编译进去。** 包括实际 K/N、
   heads/depth、top-k、固定物理 stride、dtype/layout、tile/slot 配置和 persistent worker 计划。
   请求 batch/M/T 及其 GM pitch 使用 runtime 值，不能直接加入模板或 JIT key，固定 Graph
   行容量也不例外。允许按 batch/M 选择真正不同的有限 tile、指令或资源计划；同计划
   必须复用产物，不把精确 M 藏进 padded M 或编译期 worker 数。所有 AICore 入口为 persistent，
   最大 worker 预算保持 constexpr；实际 blockDim 按任务槽数裁剪且不进入 JIT key，
   保持任务覆盖、mixed配对及跨kernel槽有效性；host排除空闲核，删除冗余device return。
   不依赖 device 参数包中重复传入的同值字段。
3. **只编译实际使用的配置。** 不预枚举 shape、核数或布尔开关的笛卡尔积。
   派生量从编译常量计算；模板只表达真正不同的指令/流水，不能使编译组合爆炸。
   Cube 的有效 Copy/MMAD extent 可以动态，不为每个尾块编译新入口。
4. **device 优先裸 C API / 指令接口。** C++ 是组织代码的语言，可以使用模板、
   `constexpr`、结构体和有职责的私有阶段函数；不要为了“C++ API 化”引入
   `LocalTensor`、参数对象、`ReinterpretCast` 或重复类型转换。确实缺少合适裸接口时，
   才局部使用经过核对的 SDK C++ API，不强制把整条流水改成同一种包装。
5. **固定地址、静态事件。** 不实例化 `TPipe`、`TBuf`、`TQue`、`TQueSync`；
   不调用 `FetchEventID`、`AllocEventID`、`ReleaseEventID` 或隐式事件池。
   event 0..7 按 pipe 对和生命周期提前分配，无框架保留区。
6. **同步在调用处看得见。** 直接写明 `set_flag` / `wait_flag` 的生产者、消费者和命名 ID。
   不写只改名字的 `Await`、`Signal`、`fence`、泛化 `Dependency` 等薄包装。
   私有头可以实现完整 `load_panel` / `compute_tile` / `store_tile` 阶段，阶段内拥有的
   同步必须有事件表和生命周期说明；公共头不承载同步策略、跨核协议或隐藏 scratch。
7. **不做防御性扩展。** 声明真实支持域，在 host prepare/bind 检查必要的硬件限制、
   dtype/layout 和对齐，然后让 device 按该合同直接执行。不存在的情况不要加 fallback。
   例如 ND2NZ 源 stride 超过字段范围，在 host 拒绝；删除 `CopyWideActivation` 和 device 分支。
   真实尾块、live 长度、空路由和接口明确要求的无效 slot 仍按语义处理。
8. **不允许 magic number。** 模型尺寸来自调用方/JIT；格式和指令约束有来源的命名常量；
   地址来自布局公式；调优阈值有依据。不要只把裸数字换成 `kMagic...`。
9. **通用算子按操作命名。** 如 quantized grouped GEMM 的宏使用 `QUANT_GMM_K`、
   `QUANT_GMM_BM`、`QUANT_GMM_WORKERS`，不加 `DSV41` / `DEEPSEEK` 模型前缀。
   模板、内部 namespace、类型和 device 入口同样表达职责；SDK 原名不改。
   宏更名同步 host flags、key/tag、device 使用点、测试和文档，不保留新旧两套兼容别名。
   完整命名表见 [代码标准第 3 节](native/CONVENTIONS.md#3-命名标准)。

## 3. 接手时先写清什么

在组件 README 内给出简短、可审查的方案，再实现；不另建一堆重复计划文件：

| 必需内容 | 具体说明 |
|---|---|
| 调用与数值合同 | 输入/输出、实际 shape 范围、dtype/layout、scale、舍入、状态和 Graph |
| 参数表 | 每个字段是 JIT 输入、编译期派生、运行时输入还是运行时派生；说明原因 |
| 内存表 | UB/L1/L0/GM workspace 的 byte offset、容量、对齐、别名和存活范围 |
| 事件表 | actor、pipe 对、ID、保护的 buffer、首次状态、发布/消费、复用和退出 |
| 主流水 | 谁加载、谁计算、谁写回；首轮、稳态、尾轮和跨 AIC/AIV 的发布/回收 |
| 删除项 | 无意义包装、重复初始化、不可达兜底、重复字段及已废弃实现 |
| 验证范围 | 对应的独立参考、数值/Graph 用例与已有性能对照身份；缺项明确标出 |

先读懂原流水再改。可读性迁移与分块/调度优化分开；必要正确性修复说明触发条件和依赖。
未经证明收益，不顺便改 tile、缓冲地址、事件次序、并行度或算法。

## 4. 参考材料与查找方法

`reference/` 路径相对仓库根目录；简写的 `native/`、`ops/`、`runtime/`、`docs/` 和
`tests/` 路径相对 `deepseek_v4_1_kernels/`。绝对 SDK 路径按实际构建选择核对。

| 目的 | 位置 |
|---|---|
| 实际安装的 SDK 头和实现，最终 API 依据 | `/usr/local/Ascend/cann-9.1.0/aarch64-linux/asc/include/`、同级 `impl/`；实际选择以构建使用的 SDK 为准 |
| 可读 SDK 源码副本 | `reference/cann-source/asc-devkit-public-v9.1.0/` |
| 裸 C API 总入口 / 分类声明 | 上述 SDK 的 `include/c_api/asc_simd.h`、`include/c_api/{cube_compute,cube_datamove,vector_compute,vector_datamove,sync}/` |
| 910B 指令实现与额外同步 | 上述 SDK 的 `impl/c_api/instr_impl/npu_arch_2201/`；C++ 对照看 `impl/basic_api/`，并跟到目标架构分支 |
| 架构资源定义 | SDK `include/utils/base/sys_constants.h` 与项目 `native/common/arch2201.h` |
| DeepJIT 固定版本与本地补丁 | `deepseek_v4_1_kernels/third_party/deepjit/SOURCE.json`、`include/deep_jit/backend/ascend/`；上游 https://github.com/deepseek-ai/DeepJIT |
| 项目 JIT/构建接入 | `native/common/jit.h`、`jit.cpp`、`native/JIT_HOST_API.md`、`docs/build.md`、`runtime/precompile.py` |
| 可选 Cube 参考 | `reference/catlass/include/` 和 `reference/catlass/docs/`；只参考确认支持 arch2201 的实现，不能直接套 Ascend 950 示例 |
| 独立数值参考 / fixture | `tests/references/`、`tests/support/`，不能调用待测 kernel 生成 expected |
| 既有流水参考 | `native/<op>/` 与 `ascendflow_ops/`；当前 native 也有待修问题，不是标准答案 |

查接口先 `rg` 声明，再跟实现、架构条件和调用链；不能只看签名、API 名称或最新上游网页。

```bash
# 从仓库根目录执行；先定位名字，再打开匹配文件。
rg -n 'asc_mmad|asc_copy_l0c2gm|asc_sync_notify' \
  reference/cann-source/asc-devkit-public-v9.1.0/include/c_api
rg -n 'InitSocState|SetSaturationFlag|GetTPipePtr' \
  reference/cann-source/asc-devkit-public-v9.1.0/impl
rg -n 'SetFlag|WaitFlag|set_flag|wait_flag|CrossCore' \
  deepseek_v4_1_kernels/native/<op>
```

如需分析旧 AF 的调度，可以读其既有生成产物或独立离线编译；不能为此给生产路径加回
AF 依赖。只有确需修改编译器时才进入 AscendFlow worktree，并先读其独立 AGENTS.md。
许可证、来源和第三方本地补丁必须保留。

## 5. 构建、正确性与性能的执行顺序

**先代码审查，再编译、数值、Graph，最后性能。** 编写此文件不会自动发起作业。
接手 agent 承担重构任务时，先完成分配组件的代码整理和自查，再执行该任务所需的构建、
正确性验证和性能验收；不在代码未整理完时自动开全量 benchmark。
实际测量范围遵循当轮任务，用户明确暂停测量时继续先做代码工作。

### 构建与提前编译

从仓库根目录执行；命令中的 `<task>`、`<N>`、`<release>` 等须先替换成实际值。
使用独立 `runs/<task>/build` 和 `runs/<task>/jit`，不要覆盖已加载库。
环境和当前 CLI 见 [构建说明](docs/build.md)。本地 Python 为 `.venv/bin/python`：

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.build \
  --components quant_grouped_gemm --output runs/<task>/build --jobs 2
```

换成自己被分配的组件。构建器使用 `g++-13`，不切系统默认 GCC。需要离线提前编译时添加
`--precompile-device --physical <N> --precompile-config runs/<task>/config.json`。
配置字段必须核对当前 `precompile_<component>` Torch schema，不照抄旧文档缺字段的例子。
例如当前 GMM schema 的一组实际配置：

```json
{"quant_grouped_gemm":[{"k":5120,"n":576,"experts":384,"block_m":16,"encoding":"mxfp4","workers":0}]}
```

这里 `workers=0` 只表示 host 在 prepare 查询和选择实际 worker 数，device 仍是该计划的
编译常量。也可以用真实输入调用算子的 `bind/prepare` 提前准备。两种方式共用一个入口定义。
提前准备及加载可能需要 NPU context，不能把它描述成不需要设备的纯离线编译。

测试固定 `manifest.json` 所指向的 `versions/<release>/libdsv41_kernels.so`，
并将 `DSV41_NATIVE_DIR` 指向其目录、`DSV41_JIT_CACHE_DIR` 指向该任务的 cache。
Torch 注册是进程全局：切换 host 库版本使用新进程；旧 Graph 继续持有旧 handle。

### 正确性检查

- 先 `git diff --check`，按修改范围运行相关 CPU 单测；不为改名、薄包装或低影响整理
  新写一批镜像实现的测试，也不因测试会跑就把无关全套反复跑完。
- 列出设备用例：`python -m deepseek_v4_1_kernels.tests --suite operators --list`。
  单项脚本参数以 `--help` 和源码为准，不能假设所有脚本都接受 `--physical`、`--library-dir`
  或同一种 `--output`。分组入口和范围见 [tests/README.md](tests/README.md)。
- 导入 Torch 前绑定 `ASCEND_RT_VISIBLE_DEVICES=<物理卡>`、`ASCEND_DEVICE_ID=0`；
  需要同步 host dispatch 的采集使用 `TASK_QUEUE_ENABLE=0`。不与其他任务共享同一物理卡。
- 独立参考验证数值；覆盖实际 decode/prefill、6 token、较大 M、允许的尾块/空工作，
  以及合同内少量不同几何。拒绝的范围测 host 拒绝，不为旧的越界测试加回 device fallback。
- Graph 必须验证稳定地址、改变输入/路由/长度后 replay 和 stateful 状态复用；
  workspace/canary 检查针对实际改动。Graph 是正确性验收，不是一种独立性能口径。
- 明确区分“代码检查”“编译”“独立数值”“Graph”“性能”“全模型”状态。

设备检查示例，需先准备对应算子入口：

```bash
export ASCEND_RT_VISIBLE_DEVICES=7
export ASCEND_DEVICE_ID=0
export DSV41_NATIVE_DIR=/abs/path/to/runs/<task>/build/versions/<release>
export DSV41_JIT_CACHE_DIR=/abs/path/to/runs/<task>/jit
deepseek_v4_1_kernels/.venv/bin/python -m \
  deepseek_v4_1_kernels.tests.operators.test_quant_grouped_gemm_small_tiles \
  --physical 7 --output runs/<task>/checks/small_tiles
```

### 性能与 PMU / roofline

- 性能统一普通 `msprof --task-time=on` 的设备 `Task Duration(us)`；不使用 `msprof op`，
  不用 host 发射时间、Event 区间或 Graph replay 区间代替 kernel time。
- 比较重构前后实际代码对应的产物；记录 host 库、device 源/产物、编译选项与配置身份。
  同设备、输入、布局、workspace、预热和缓存策略，按事先确定的范围做 A/B。
  1% 以内按用户要求忽略小差，不追微小波动；不挑轮次，不用平均值掩盖单项回退。
- 多 kernel 调用报告逐任务耗时和设备任务之和，明确排除间隙；任务归属须核实
  device/stream/task/name/type，不能靠倒数若干行或所有同名 kernel 的平均值猜测。
- 普通 msprof 可附带任务 PMU，例如 `--aic-metrics=PipeUtilization`；只针对实际瓶颈
  补必要指标，不自动开启多轮大扫描。有效/补齐 FLOP、GM 前端字节、HBM 字节分开。
  PMU 不可观测值不填 0，含 L2 命中的 GM 流量不冒充物理 HBM 带宽。
- 基础设施见 [benchmarks/README.md](benchmarks/README.md)。新采集层和算子 adapter
  仍在重构，先检查 [迁移范围](benchmarks/cases/README.md)，不能称其全组件已验收。
  `runs/` 是原始数据存放处，不是正式 fixture/运行器的导入依赖。

## 6. 交付给用户/集成者

提交可审查的 diff、组件内参数/内存/事件表、实际删减项、构建/变体数量与冷准备时间，
以及已运行验证和未完成项。数值或性能失败直接报告，不隐藏在“已迁移”之后。
文档保留合同、用法和结论；原始 JSON/CSV/trace/反汇编放忽略的 `runs/<task>/`。
不要因文档里存在历史通过记录，就给当前尚未检查的代码标“通过”。
