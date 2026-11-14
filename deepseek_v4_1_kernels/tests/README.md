# 测试入口与分工

从仓库根目录使用独立 venv。CPU 测试使用 pytest；设备资格使用独立进程执行，
每组固定映射同一物理卡到逻辑 0，失败立即停止。

```bash
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests --suite unit

# 列出全部设备用例；case 可写成 suite:case 消除同名歧义
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests \
  --list --suite operators integration upstream checkpoint

# 使用已构建的库，在物理 NPU6 上依次执行；每项独立 log，summary.json 保存结果
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests \
  --suite operators --case router ced position_quant --physical 6

# 特定 shape 的显式构建参数传给对应单个用例
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests \
  --suite operators --case attention_elementwise --physical 6 -- --build --only attention
```

| 目录 | 职责 |
|---|---|
| `unit/` | CPU pytest：CMake增量构建/失败保留/固定版本、导入与层次隔离 |
| `operators/` | 单算子数值、边界、canary、非默认 stream、更新输入 Graph；不计时 |
| `integration/` | compressor→Indexer→attention、mHC/Engram、QLI→attention 等串联 |
| `upstream/` | 官方 SGLang/Torch-NPU DSpark、sampler 与映射原语的独立资格 |
| `checkpoint/` | 读取真实模型投影/Norm 权重的验证，显式依赖模型目录 |
| `references/` | 独立公式、误差预算与上游数值参考，共享时不导入其他 test 脚本 |
| `support/` | 输入fixture、canary、压缩MoE与独立CPU参考支持 |

pytest 默认只收集 `unit/`，避免把设备资格脚本的参数误认成 fixture。
`operators:test_w8a16` 使用 `--physical N --output NEW_DIR` 验证独立 G256 W8A16 的
完整数值、非默认 stream、输入/权重/scale 更新 Graph 和 canary；加 `--exhaustive`
枚举24,576个允许的FP16 scale位型×256个INT8值，比较identity dot的全部非零BF16位型。
它不将BF16激活降为FP16，不采集性能。性能配对见 `benchmarks/cases/w8a16.py`。
设备脚本仍可通过完整模块名独立运行，参数见各模块 `--help`。
`--` 后的参数原样传入选中脚本，只有单个用例接受的参数不要用于整组。

生产 Torch-NPU 扩展默认位于 `build/native/`；device 由 DeepJIT 提前准备或在构造/bind时准备，
Graph捕获与热路径不编译。显式准备使用build的`--precompile-device --physical <卡号>`；
需要实际几何/worker计划的组件同时传`--precompile-config <JSON>`，字段遵循该版本
Torch schema，不能调用无参入口猜测模型尺寸。参见[构建合同](../docs/build.md)。
旧AF设备测试/DSL probe已移除；冻结历史实现仅由显式benchmark adapter加载。
额外 shape fixture 位于 `build/tests/<功能>/`；测试的 `--build` 仅在显式传入时构建。
性能脚本位于 `benchmarks/`。本轮按 [Ascend C 标准](../native/CONVENTIONS.md) 执行：
性能统一普通 msprof 的设备
`Task Duration(us)`，Graph 仅做正确性/稳定地址验证。下文旧 `msprof op`、Event/Graph
计时用法保留为历史线索，不作为本轮性能入口；benchmark 重构范围见
[采集合同](../benchmarks/README.md)。


`operators:mhc_state_tiles` 验证 mean/post 的 M1/6/33/128/257/2048/8192/32768，
包含独立 FP64/FP32 参考、非默认 stream、改变幅度后的 Graph、完整零输出覆盖、
未写 packed 列与 canary、地址稳定；大 M 数值参考抽样 129 行。
使用已发布的库，并传 `--report runs/<独立目录>/state_tiles.json`；不在测试中重新编译。

`operators:attention_native_state` 验证每个 AIC 的 full/narrow 窗口交替，及
Graph replay 中请求边界、长度、sink、压缩页表和索引的原地变更；覆盖空请求、
INT32 极值索引和列数 1/8/257/513/1024/1025 的快路径/通用路径边界。
90 个案例使用明确记录的查询行做独立 FP64 参考，并检查全输出有限和 NaN 写覆盖、
canary、输入/输出及 workspace 地址稳定。传 `--physical` 与唯一 `--report` 路径，
使用预编译的不可覆盖库，不在测试中编译。

`operators:page_metadata` 检查纯 Ascend C draft 页表融合的独立CPU参考、
未访问表项保持原值、dummy/负slot、跨页/近1M和更新映射的Graph；需要 native
`page_metadata` 组件并显式传 `--library` 与 `--report`。加 `--attention-only`
检查实际DraftAttention使用稀疏更新页表与原完整表的输出逐位一致。

`operators:mxfp4_prefill` 需要显式使用新 CPU 扩展目录：

```bash
PYTHONPATH=Int8-gemm/build/lib:.:"${PYTHONPATH:-}" \
  deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests \
  --suite operators --case mxfp4_prefill --physical 5 -- \
  --model /mnt/models/DeepSeek-V4.1-Flash-1017
```

仅读取3个真实专家，不启动server；省略`--model`只测合成权重。
需要先构建统一的 `build/native/libdsv41_kernels.so`。

融合路由资格与真实MoE/SGLang adapter串联可使用同一入口（不启动server）：

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
PYTHONPATH=Int8-gemm/build/lib:moe_ascend_npu:.:"${PYTHONPATH:-}" \
  deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests \
  --suite operators --case router router_plan router_moe --physical 0 -- \
  --library-dir deepseek_v4_1_kernels/build/native
```

需要预先构建router与mxfp4_prefill；`router_plan`覆盖counts/紧凑分桶、8K/32K、canary和Graph，
`router_moe`在真实streamed MoE及SGLang `_forward`中禁止Torch sort，核对旧入口和独立参考。

`operators:position_quant`覆盖原RoPE/量化/cache合同；新增 `operators:rope_tiles`
覆盖非标准head数、8K/32K/32769、全部前缀、输出canary与更新trig的Graph replay。
后者对大矩阵的旋转区间抽样129个token，单卡临时使用约4GiB输入/输出，不加载模型。
两项都使用已构建的 `position_quant` 组件，

`operators:grouped_gemm_metadata` 检查真实 AICPU 的 GroupList 读取、AICore 消费、64位行数、
非法边界、非默认 stream 和更新路由的 Graph replay，需要 native `grouped_gemm_metadata` 组件。
`operators:mxfp4_grouped_gemm` 验证原生Ascend C grouped GEMM，始终使用紧凑metadata，
覆盖空专家、尾行、canary、非默认stream及改变输入/权重/scale/路由后的Graph。
`--weight-format mxfp4/int4`选择压缩格式；`--block-m 16/128/256`可固定计算块；
`--gemv`覆盖每专家0–16行，`--model`可读取真实checkpoint。
MXFP4 用例通过 `MXFP4WeightPacker.load_cpu` 直接生成 GEMM 权重，并逐字节对照独立参考；
需同时构建 `mxfp4_weight` 与 `quant_grouped_gemm`。权重在图外原地重新 repack 后复用旧 Graph。
默认MXFP4为UINT8高字节scale，`--fp16-scales`仅用于显式启用该参考格式的库。
旧AF grouped/plain入口和对应集成测试已删除，不再接收旧backend/metadata开关。

`operators:quant_grouped_gemm_small_tiles` 检查八组几何、BM、格式和尾块；
`operators:quant_grouped_gemm_scales`检查40个合法scale指数与变更路由Graph。
K/N和worker计划按实际准备配置进入DeepJIT；live路由/行数保留设备数据，
不预枚举尺寸组合。预编译配置与构建合同见[build](../docs/build.md)。

`operators:mhc`覆盖小M向量投影与较大M的Cube/AIV路径，包括M8/9策略边界、
向量kernel跨128行tile、每个K分片的独立参考、全部padding/canary、8K/32K采样、
更新Fn/输入/scale/base的Graph，以及真实层0/20/39权重。另检查融合post→combine/norm
的两处BF16边界、输出canary、非默认stream和更新输入Graph。
统计归并与Sinkhorn全部为Ascend C；`stats_post`额外验证分块重算系数、唯一triplet
writer、饱和输入、BF16 post、无batch上限的行循环与改输入Graph，需要 native `mhc` 组件。

`operators:mhc_geometry` 验证可选 BM64 几何的 workspace 校验、M6/9/48/64/65/96/128/257
及同一非默认 stream 上 BM64/BM128 Graph 交替 replay，覆盖变更输入与 ring 地址稳定。
测试内部在构造前设置 `MHC_PROJECT_BM64=1`，需要 native `mhc` 组件。
CPU `unit/test_mhc_geometry.py` 另检查默认策略与全部 K split 转折保持原值。

`integration:native_jit_reuse` 使用独立空 JIT cache，逐项改变请求 batch/M/T，断言同一物理
计划不增加产物。W8A8 另核对 M40/42/48 的真实 bind 和独立常量矩阵结果；可用
`--components w8a8` 只复验改动组件。测试要求 `DSV41_NATIVE_DIR` 固定不可覆盖发布，
`DSV41_JIT_CACHE_DIR` 指向新的任务目录。`unit/test_native_jit_process_lock.py` 在 CPU
验证共享编译锁的去重、异 key 并行、失败重试与进程退出后的锁释放。

`operators:w8a8_tails`使用预编译扩展验证G128/G256、ND/NZ、1/3/5/9组K、M尾行、
M32769及B1/3/8/21，包含非默认stream和更新输入/权重/scale后的Graph。
精确fixture另检查FP32跨组小量累加与INT8 -128极值；性能对照单独保存在`runs/`。

`operators:router_grouped` 验证top-k直接输出GMM metadata、稳定分桶、主/draft形状与Graph；
`operators:swiglu` 验证独立FP16输入输出、FP32核内计算，含真实TP维度和32K；
直接模块入口的`--dims`检查原生FP16输入/输出尺寸，并同时验证metadata指定有效
前缀与未使用尾部canary。EP/TP

`operators.test_native_pipeline_retirement --physical N --library-dir VERSION --output RUN`
验证 CED、路由转换、FP8 解码的私有缓冲退出合同：20 代独立输入/输出连续发射，
再做20次包含整个调用批次的 Graph replay；检查每一代结果和输出两侧 canary。
用于捕获单次同步数值测试看不到的尾部消费者未退休问题。


八卡启动链路另有独立入口（先绑定对应物理设备，设置 `DSV41_NATIVE_DIR`，
完整构建需要 `moe_routes` 和 `mxfp4_weight` 组件）：

- `operators.test_mxfp4_weight`：向量 NPU 压缩权重 repack，覆盖全部 nibble、
  有效 E8M0、非模型 shape 及真实专家 0/383、TP rank 0/7 的逐字节对照。
- `integration.test_moe_routes`：BF16→FP16 路由 gather、FP32 UB combine，
  包含 DP 空洞、NaN 无效行、Graph 更新计数与非零逻辑设备。
- `integration.test_engram_shared_host`：两进程共享实际模型 host-table 加载入口，
  各卡读取远端 shard，更新主机行后同一 Graph replay。
- `integration.test_resident_tp8`：八物理卡，真实 layer 0 前六专家的 TP8
  checkpoint 分片、NPU repack、GMM、HCCL 和更新 DP 计数的 Graph。
- `integration.test_dsv41_moe_sp`：八物理卡，Attention DP4/TP2 + MoE EP8 的
  独立数值参考、shared expert 单次累加、紧凑 prefill 和动态有效行 Graph replay；
  encoder replay / CED的TP8计数收集、TP2副本折叠、idle DP、提前上传计数/标量与切点几何恢复；
  全局空chunk跳过，以及verify/真实尾窗peer的阻止条件。
  等长140行尾部保留MAX_LEN / MoE-SP，并检查退出后恢复原始通信几何。

多卡入口直接以完整模块名执行，参数见 `--help`；通用单卡 runner 不负责多卡映射。
部署与范围见[八卡指南](../../docs/deepseek_v41_dp8_tp8.md)。

普通 decode 的设备元数据与共享 RoPE 回归位于补丁包测试中，需显式绑定单张物理卡：

```bash
ASCEND_RT_VISIBLE_DEVICES=0 ASCEND_DEVICE_ID=0 MOE_DSV41_910B=1 \
  python moe_ascend_npu/tests/test_dsv41_decode_metadata.py
ASCEND_RT_VISIBLE_DEVICES=0 ASCEND_DEVICE_ID=0 MOE_DSV41_910B=1 MOE_DSV41_TEST_NPU=1 \
  python moe_ascend_npu/tests/test_dsv41_projection.py
```

元数据回归不需要 CPU 长度镜像，覆盖 B1/6/8/33/70、DP 空洞、全空闲、
重新激活、页表变化和稳定地址 Graph。真实 C0/C1/C2 状态与 attention 数值
仍通过 `test_dsv41_attention.py --actual-mqa` 的独立参考检查。
`integration.test_resident_tp8` 同时验证 all-reduce 与 reduce-scatter 的 eager、
更新 DP 有效行 Graph，以及暂存扩容后的旧Graph replay和未捕获旧代际释放；
它只加载真实 layer 0 中分布在全局专家编号范围内的六个专家。
`--ep 8` 另覆盖准确本地行数的紧凑 eager prefill，行数6/2048/8192/16384/32768，
含零本地路由 rank；`test_moe_ep_routes --hidden 5120` 检查紧凑 gather/combine 与
完整 inverse 的 canary，覆盖全路由集中到一个 rank、DP 空洞与更新路由 Graph。

W8A8 group128/256独立资格（先用`builders.w8a8 --group-size 128/256`
显式选择分组并构建对应shape与ND/NZ布局）：

```bash
ASCEND_RT_VISIBLE_DEVICES=5 ASCEND_DEVICE_ID=0 python -m \
  deepseek_v4_1_kernels.tests.operators.test_w8a8 --physical 5 \
  --directory deepseek_v4_1_kernels/build/w8a8/my-immutable-version
```

覆盖直接INT8 RNE、FP16最小scale与unit scale、非默认stream、更新输入Graph、
输出canary、完整signed INT8负极值；K8192额外检查对应分组的精确FP32累加反例。
group256使用FIX 2^-7，补偿scale乘128。FP16 coefficient的合法范围、
舍入与下溢合同见[W8A8](../docs/w8a8.md)。

原生算子预编译与运行时无代码编译的接入验收（先显式构建包含
`elementwise mhc projection w8a8 attention` 的扩展，并提前准备所有有限入口；
`--trace-commands` 需要 strace）：

```bash
ASCEND_RT_VISIBLE_DEVICES=3 ASCEND_DEVICE_ID=0 DSV41_NATIVE_DIR=/path/to/native \
  python -m deepseek_v4_1_kernels.tests.integration.test_native_precompiled \
  --physical 3 --output runs/native-precompiled --trace-commands
```

独立进程禁止导入 AF/xDSL/Z3；Python audit 拒绝 Python 发起的编译，
`strace -f execve` 另核验包括 DeepJIT C++ 在内的进程创建，没有编译或链接。
冷进程的 Bisheng/linker 版本探测单独记录，允许 `--version`；这不意味着
部署可以移除 CANN 编译工具。覆盖当前实际使用的
RMSNorm、SwiGLU、dense projection、W8A8、mHC 与 SWA/C1/C2/draft attention，
包括小 batch 6、较大 M、非默认 stream、改输入 Graph 和稳定地址。
历史 AF grouped GEMM / 单专家验收入口已弃用，不属于本次迁移或生产资格。

8-bit MXFP4 scale 和 DP8 bounded replay 验收：

```bash
# 主模型与 draft 共用预处理 FP16 高字节布局，次正规数用符号标记。
# FP16/byte 对照须先显式构建参考库，并设置 DSV41_NATIVE_DIR。
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TASK_QUEUE_ENABLE=0 OPENBLAS_NUM_THREADS=1 \
  deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests.integration.test_dsv41_moe_sp \
  --dp 8 --output runs/dp8_bounded/collectives
# 对已启动的默认八卡服务，检查全部DP、冷热缓存、batch6、跨chunk和ring回绕。
deepseek_v4_1_kernels/.venv/bin/python scripts/check_dsv41_bounded_replay.py \
  --dp 8 --output runs/dp8_bounded/http.json
```

`operators/test_moe_routes_widths.py`独立验证任意向量尾宽的BF16→FP16 gather与FP32逐slot累加，
覆盖1/6/33行、H1/17/63/64/65/127/129/513/2049、top-k2/7及三代eager/Graph更新与canary。
`operators/test_moe_routes_partition.py --physical N --output FILE.json` 用独立 CPU 稳定排序与
prefix 参考检查 EP partition，覆盖 0/1/6/43/48/1024/4096/32768 token、48/96/192 本地专家、
首尾 rank、全本地/全非本地/空路由/DP 空洞；eager 和改变路由后的 Graph replay 同时核对
metadata/order 未使用后缀、所有输出 canary 和地址稳定性。

性能采集与逐组件 fixture 使用[统一 benchmark 合同](../benchmarks/README.md)；旧计时驱动不再提供。

`operators:route_bucket` 统一验证全局128/384与EP16/48/96/192专家分桶，含workspace/输出
canary、稳定slot顺序、重复slot、空路由、32K行与changed-route Graph。传`--physical`及
`--output NEW_JSON`。`integration:local_bucket_moe` 串联Router.route、实际resident MoE
两次MXFP4 GMM、激活与combine，验证变路由、变DP live及NaN padding的Graph。
