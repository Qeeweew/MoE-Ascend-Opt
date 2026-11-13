# Native 重构验收

## Persistent blockDim

2026-11-13：19 个 AICore 组件改用[统一发射合同](../native/JIT_HOST_API.md#persistent-blockdim-合同)。
prepare 选定的最大 worker 预算继续作为 constexpr；实际 blockDim 按运行时任务槽数裁剪，
不进入 JIT key。删除 21 处 host 可排除的空闲核 return，保留设备 live prefix、空路由及无效 slot 的必要判断。
mHC mixed 压紧发射索引后恢复原逻辑 group/ring 地址，保持 AIC+2AIV 配对；router 只读取本次生产的 histogram 槽。
数值顺序、调度步长、workspace pitch/容量与静态事件生命周期不变。

本轮不可覆盖产物位于仓库根 `runs/persistent_blockdim_20261113/build/versions/`，
release 为 `f891a6a2564693945e2e2f095cbfaa51c1aa01262f25291fdf06bd976fec0a9b`，
host SHA256 为 `334acdd73cd17fd4c3937d882745cfc285cd683ac97dd88773a2e0b75c523c96`。
该版本与已验候选 `e091a932…` 的 host 库及全部 137 个 native 代码文件相同；后续整理仅改文档。
旧候选的 gather 发射曾误用输入 token 行数；最终按输出路由容量计算，162 项复验通过。

| 范围 | 本轮结果 |
|---|---|
| 构建 / CPU | 20 组件 host 构建、462 项相关 CPU 检查通过；含真实 launcher 模板的 ABI、零任务和分片覆盖检查 |
| 数值 / Graph | 独占物理 NPU7，25 个设备测试模块通过；覆盖 router、W8A8、mHC、elementwise、position、attention、MoE routes、CED、Engram、compressor、DSpark、metadata、projection、QLI 与权重/格式转换 |
| 重点覆盖 | router plan 130、grouped 68、W8A8 GEMM 72、mHC 476（含 144 项 state Graph）、attention state 114、partition 480、gather/combine 162、projection 582；Engram 包含实际注册 host memory 读取 |
| QLI 补验 | 完整 31 个数值案例、3 种 Graph 模式、device metadata 更新、空/非空 K、6-token 几何和多种 worker 预算通过 |
| JIT 复用 | 空 cache 下 27 组 extent 变化，共 30 个实际入口；改变 extent 及 W8A8 M40/42/48 bind 无新增产物；已初始化 NPU context 后准备/加载累计 33.45 秒 |
| 验收边界 | GMM device 流水及完整预算未改，未重复其数值/性能全套；AICPU metadata 未改；未重测全模型、质量或端到端性能 |

旧 `test_attention_elementwise` CLI 的参数签名错误仍未修复，由 family geometry/native state 测试覆盖。
测试环境首次丢失 TBE 搜索路径导致的 W8A8 失败已修正环境后重跑，原始失败记录保留。

性能基线从任务开始时的 HEAD 快照构建，51 个相关 native 文件逐项匹配；基线 release 为
`1a57f0573921f4b2b1a264106b6c27ed4e7ec3e662ce6394fc8a1b15530a7a29`。
物理 NPU7、CANN 9.1.0，普通 `msprof --task-time=on`，按 device/stream/task/name/type 关联设备任务。
首次 A1/B1/B2/A2 跨进程对照各项 32 样本，逐轮比较，不跨入口或跨轮平均。

| 入口 | Block Num 旧→新 | 两轮 Task Duration 变化% |
|---|---|---|
| M6 K5120 量化 | 40→20 | -20.21 / -23.49 |
| M6 mHC stats | 40→6 | -22.02 / -23.45 |
| M6 mHC combine | 40→6 | -25.46 / -27.78 |
| M48 mHC project | 20→10 | -4.70 / -1.43 |
| B1 target histogram/top-k | 40→12 | -48.84 / -40.97 |
| B1 target compact | 40→40，减少 histogram 读取 | -29.83 / -24.48 |
| B1 target partition | 40→3 | -68.75 / -64.47 |
| B64 target partition | 40→10 | -62.25 / -55.50 |

首次跨进程对照也出现正差。对连续变慢的 5 个满核入口复核，旧/新设备指令、常量和元数据段完全相同，
实际均为 40 核。同进程、同 stream、同输入/输出/workspace 地址交替 A/B，预热 20 次，
3 轮各 128 样本，按 AB/BA 配对并反转中间一轮用例顺序，得到以下变化：

| 入口 | 第 1 / 2 / 3 轮 Task Duration 变化% |
|---|---|
| M40 mHC combine | -0.18 / -0.18 / 0.00 |
| M48 mHC post_combine | -0.06 / +0.13 / +0.15 |
| B64 target gather | +0.25 / -0.18 / -0.19 |
| B64 target combine | -0.43 / -0.67 / +0.47 |
| B64 draft prefix SwiGLU | +0.32 / +0.04 / -0.20 |

同 handle 的 mHC A/A 与未修改的官方 shared M6 控制均在 ±1% 内；M6 combine 仍改善约 26%。
另测完整路由流水，显式关闭 PMU 并让相同设备段复用同一个加载 handle 后，大差异消失；
完整流水 A/A 各项各轮均在 ±1% 内。注意此 SDK 的 `msprof` 默认开启 PipeUtilization，
省略 `--aic-metrics` 不会关闭 PMU；无 PMU 对照显式使用 `--task-time=on --ai-core=off`。

上述结果支持将原来明显的满核正差归为测量上下文偏差，未确认对应的 device 实现回退。
代码加载/缓存与 PMU 的各自影响尚未单独量化。完整流水的 draft prefix SwiGLU 仍保留
`+1.24 / -0.36 / +1.26%`（正差约 0.12µs），不宣称全入口统一 ≤1% 或全模型性能通过。

原始命令、逐次产物身份、样本、全部正差和失败记录在仓库根
`runs/persistent_blockdim_20261113/` 的 `checks/`、`perf-matched/` 与 `noise-check/`；
测试与生产代码均不导入这些本地记录。以下为旧重构的验收，不能直接覆盖本轮修改。

## 先前 Native 重构

本轮交付为20组件的 DeepJIT / 裸 Ascend C 迁移、统一 benchmark 和框架接入。
请求 batch/M/T 已恢复为运行时参数；性能复测和八卡启动的最终状态见下文。
独立算子资格不代表任务质量、跨 batch 数值一致性或完整 encoder replay 验收。

## 实现与对照身份

性能基线固定为提交 `d65d613664b9953546598dc415381defd88d3d94` 的实际实现：
W8A8、attention、elementwise、projection、mHC 使用该提交的 AscendFlow，其余保持
原 native/AICPU。基线 host SHA256 为
`22ec799e7a259007f521052a8eb58ea127faca88920fd9a2af07c1f58fbbf79f`；
AF compiler 为干净的 `3c70b8b9a5addd4c7db2fe02f6aaace51c35897f`，双方 O2。
基线归档与原始身份位于 `runs/head_ab_20261109/`。

最终候选20组件release：
`fb9ddcccc09d62a1f3b83b0d27537889df873208b59a5abc4b71a9f6737e5ddd`；
host SHA256：`efbf9faf414a4d625af8819497cbd81b7b36df5790cf927bca66e435311d02b8`；
源bundle：`cc85c6e4ca68e306796f153e4268dd33c0f9c51d5af71102bc8b2f8bc51929a7`。
对应产物位于`runs/native_idle_fix_20261109/build/versions/`。此前候选
`aa55f8d1bb70a0ec1da9c96a17cd8e08d6a025e87bd42f0eadeb0866286a7470`（host SHA256
`cc0a14f041f0faa091d919ea56666fa78e4d4d7b399163cb2e8ad673dda424a9`）通过34个设备程序；
最终版本仅改动六个代码文件：五个Vector组件的空worker退出，以及W8A8 host数据流选择。
受影响六组件的8个复验程序全部通过，另通过14组预热后运行/Graph与0编译跟踪。
其他167个native/DeepJIT代码与配置文件与此前候选相同；保留每份证据实际身份，
不把旧R12资格直接赋予最终源码。

## 代码变化

| 范围 | 最终行为 |
|---|---|
| 全部请求 extent | batch/M/T、请求决定的 GM pitch、padded rows与行循环使用运行时值；同一物理计划复用入口；全部 AICore 固定 persistent 发射，grid 与 prepare 选定的 worker 预算一致 |
| JIT 配置 | 仅稳定 K/N、heads、权重组/格式、cache/state 总容量、有限 tile/资源计划和查询的 worker 预算编译；不枚举维度组合 |
| W8A8 | 删除请求 M、广播 extent 和尾波分片宏/key；blocked BM128 在运行时调度尾波，保留 activation-scale align DMA、O2、原舍入与流水 |
| 公共 JIT | 项目冷 prepare 按完整 digest 加跨进程 flock，锁内由 DeepJIT 重查共享磁盘缓存；热调用/Graph 不编译、不加锁 |
| 空worker / W8A8选择 | Engram ops、compressor、CED、elementwise与position quant/gather在无任务时提前退出；固定grid和有效任务事件不变。W8A8按实际N tile数是否占满预算选择blocked/rolling，修正固定预算后恒真的旧比较 |
| position scatter | writer 按固定 worker 预算归属，删除 runtime active-worker 字段，保持 slot 完整覆盖与常量除数优化 |
| 内部命名 | 通用 namespace 按操作职责命名，保留既有 Python/Torch 注册接口边界 |
| native 流水 | 裸指针/C API、固定 UB/L1/L0 地址和静态事件，直接显示 set_flag/wait_flag；删除薄同步包装和无调用 fallback |
| quant_grouped_gemm | 保留既有解码、分块、布局和 lookahead，统一命名并删除 ND2NZ 宽 stride 兜底；越界由 host 拒绝 |
| 框架 | attention/draft/mHC/W8A8/NPU MoE 接 native；生产 AF 算子、构建器、runtime 和废弃 grouped/single-expert 接口删除 |
| benchmark | workload/capture/msprof/compare 分工，独立参考先验数值和 Graph，再采集逐任务耗时；历史 AF 仅作固定基线 |

没有修改 SGLang / sgl-kernel-npu 源码、关闭 Graph、reset NPU 或查询 UB 容量。
本轮未新增 DeepJIT vendor 改动；保留既有禁用 arch2201 无用 UB 查询的唯一补丁。
各组件参数、内存、事件和同步合同见 `native/<component>/README.md` 与
[参数索引](../native/PARAMETERS.md)。

## 正确性与编译复用

此前完整候选的原始证据位于 `runs/native_acceptance_20261109/`，`final_result.json`
记录34个设备程序全部通过。首次启动错误覆盖SDK的PYTHONPATH，导致W8A8在
`torch_npu.npu_format_cast` 初始化时报缺少tbe；修正环境后补跑，保留原失败记录，
没有据此修改kernel。此前证据位于 `runs/batch_jit_fix_20261109/`。
本轮CPU全套650项通过；空worker/W8A8选择补修后相关409项复验通过，两组有重叠。最终六组件8个设备程序通过，见`runs/native_idle_fix_20261109/result.json`。
`git diff --check` 通过。

| 范围 | 已运行验证 |
|---|---|
| Engram | 全65536编码、HBM及实际注册 host memory 读取、M0至24576、Graph与生命周期 |
| Engram ops | 36项 hash/history/gate；30项 commit 流水、变更 metadata Graph 和双槽尾轮 |
| Projection | 582次独立比较，dense FP32/BF16、wo_a/shared MLP、变更 Graph 和 canary |
| QLI | 31数值案例、三种候选模式 Graph、空K与运行时几何；M2048、B1/B8、C1/C2 source/consumer/off |
| Routing / metadata | router_plan、MoE widths、DSpark大小B/gamma、CED、page metadata 的数值与 Graph |
| Attention / compressor | 不同合法几何、dynamic B1..8/T193/257、draft、114项attention状态检查及272项compressor检查全部通过 |
| mHC | M0至1281、8192/32768、独立参考与Graph，额外144项state Graph；另补框架二维flat head的M0/M1/M6、输出canary及8组几何/交错Graph复验 |
| Elementwise | 小/大M、clamp、独立参考及变更输入 Graph |
| Position | 132数值用例、量化边界、scatter/gather/canary与串联Graph通过；RoPE额外56项检查覆盖M33..32769、H1/3/5/64/65 |
| W8A8 | 最终候选72项tails/Graph、量化边界全部通过，覆盖M32769及合法不同K/N与布局 |
| JIT extent 复用 | aa55f8d1候选空缓存27组配置共28个入口，改变请求extent无新增产物，冷prepare合计200.83秒；最终候选补验W8A8首次2入口/14.54秒，M42→M96同BM48及真实bind M40/42/48复用且数值通过 |
| 预热后运行 | 最终候选14组实际调用、每组两次改输入replay与稳定地址检查通过；禁止导入AF/xdsl/z3；strace证实0次编译/链接 |
| 八卡共享编译 | 空缓存、同步 barrier 后8进程/8卡 prepare；strace 证实仅1次 bisheng 编译、1个产物；8卡 eager及改变gamma的Graph均通过，aa55f8d1候选复验总51.96秒（含进程/设备启动与跟踪）；最终候选的公共冷锁机制未变 |

## RoPE 定点复验与调试清理

固定 persistent 发射后，空闲 RoPE worker 在预取前漏判任务数的越界已修复并保留。
另一间歇错误曾在物理 NPU4 的 HEAD 与候选上同时复现；用户重置设备后，使用
相同既有产物、相同输入和同一物理卡复测：

- HEAD 与候选各8000次 eager/Graph，width128/512、rotary64，均零错误。
- 候选 `[6,3,80]`、rotary16/64，共12000次 eager/Graph/原地检查，均零错误。
- 另通过32次改输入 Graph，以及五种几何的15次改输入 Graph，地址保持稳定。

上述复验未再出现间歇错误，未据此确认源码根因。排查时额外插入的 cast 后 barrier
已撤除，该轮173个代码与配置文件和当次复验产物逐字节一致；最终候选另外六处修改及复验身份见上文。
临时探针、直接 ACL 调用脚本和试验 device 入口归档在忽略的 `runs/` 中，
生产代码与正式测试不依赖这些文件。原始日志、产物身份和结果保留于
`runs/batch_jit_fix_20261109/after_reset_20261109/`；该结果不代替八卡端到端验收。

## 性能方法与状态

普通 `msprof --task-time=on` 的设备 `Task Duration(us)` 为唯一性能口径。
同卡、相同输入/布局/workspace、预热16、通常每侧64样本（完整repack32）；跨进程ABBA，W8A8采用
同进程共享全部地址的 AB/BA。多任务报告逐项与设备任务之和，排除间隙。
1%以内忽略；其他小正差结合绝对值、重复性与顺序效应判断，不用总加速掩盖单项回退。

与真实HEAD的AF/native/W8A8及完整weight bank面板均完成采集，补修组件以最终产物
另做A/B。按用户最新要求，不继续围绕小于10 μs的任务波动调参；优先判断真实M2048、
32K KV、完整专家bank结果。大规模范围基本满足无明显回退；W8A8 prefill wq_a GEMM
+1.52%（约1.6 μs）、BF16 wo_a prefill一对+2.20%等原始小正差单列。
未将所有任务宣称为严格≤1%；decode wq_a GEMM的+6.25%（约1.2 μs）也保留。
补测EP8全宽48专家/24576行，BM128/BM256的gate/up与down耗时2.6–5.2ms，
两轮ABBA八个单项对照均在1%以内；独立FP64抽样、完整finite与固定输入Graph通过。
完整逐项结果见[性能汇总](native_performance_summary.md)。
参数预取的单变量实验未建立主要回退归因，未采用实验编译选项；当前native/DeepJIT的173个代码与配置文件与上述最终
候选逐字节匹配，DeepJIT vendor未修改。

真实weight repack覆盖单专家及完整48/384专家bank，计时排除CPU loader、H2D和
编译。完整面板64样本超过7万个设备任务，触发16位task ID回绕；该次解析失败
原样保留。补采保持全部原始规模、预热16，改用每侧32样本，确保设备/stream/task
归属唯一；没有缩小矩阵或专家bank。
PMU 的 GM/L2 前端请求不冒充物理 HBM 流量；无可核验 roof 的指标保持未知。

## 八卡框架启动

使用 `scripts/serve_dsv41_8npu.sh` 的默认 Graph1..8、DSpark、CED和encoder配置，
固定上述不可覆盖native release与共享JIT cache；物理NPU0..7独占。
`mem_fraction_static=0.88`、allocator进程预算0.94、本地prefill4096均保持默认。
最终HTTP冒烟通过，证据为`runs/native_idle_fix_20261109/server_retry_lifetime/`：

| 范围 | 最终结果 |
|---|---|
| target / draft Graph | 两者均完成batch1..8；缓存复用时rank0分别47.35 / 11.30秒 |
| 短请求 | 16请求覆盖八个DP rank，各生成16 token，输出logprob全部有限 |
| 大prefill | 八路4096输入token，各生成16 token，无OOM，输出logprob全部有限 |
| 前缀重放 | rank0重复prompt命中3840 token，生成16 token且logprob有限 |
| 进程与产物 | 整轮639.48秒，含权重加载、实际计划准备、HTTP与退出；测试结束八卡无残留进程 |

框架验证修复两处Python生命周期/shape问题，device与编译选项不变：

- idle DP rank的二维空行collapse不能使用`view(0,4,-1)`；显式从物理宽度推导H。
  M0/M1/M6 flat head、调用方输出/canary与八组几何、交错Graph复验通过。
- W8A8绑定不能将捕获输入/输出的闭包保存到每层长寿命算子上；HEAD只保存编译入口。
  删除该额外持有，返回的绑定调用仍自行拥有张量。弱引用回归修复前失败、修复后通过，
  六项相关CPU检查及B8/M6独立数值、改变输入Graph/canary通过；原预算的大prefill不再OOM。

首次冷启动增加127个实际JIT产物，target/draft冷捕获591.40 / 142.02秒。
最终服务在已有缓存上新增27个此前未使用的实际几何/有限tile计划，累计467个产物；
该cache包含独立算子测试与benchmark，不能当作单一模型必需的入口数。
请求M/batch仍为runtime，不按每个请求规模编译。已准备调用的0编译证据见上文。
先前空行失败与OOM证据分别保留于`server/`、`server_retry_idle0/`。
本次只验收启动、有限生成与一次前缀命中，不代表任务质量、跨batch一致性或完整encoder replay验收。
