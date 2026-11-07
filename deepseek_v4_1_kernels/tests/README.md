# 测试入口与分工

从仓库根目录使用独立 venv。CPU 测试使用 pytest；设备资格使用独立进程执行，
每组固定映射同一物理卡到逻辑 0，失败立即停止。

```bash
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests --suite unit

# 列出全部设备用例；case 可写成 suite:case 消除同名歧义
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests \
  --list --suite operators integration compiler upstream checkpoint

# 使用已构建的库，在物理 NPU6 上依次执行；每项独立 log，summary.json 保存结果
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests \
  --suite operators --case router ced position_quant --physical 6

# 特定 shape 的显式构建参数传给对应单个用例
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests \
  --suite operators --case attention_elementwise --physical 6 -- --build --only attention
```

| 目录 | 职责 |
|---|---|
| `unit/` | CPU pytest：CMake增量构建/失败保留/固定版本、DSL传递依赖、导入与层次隔离 |
| `operators/` | 单算子数值、边界、canary、非默认 stream、更新输入 Graph；不计时 |
| `integration/` | compressor→Indexer→attention、mHC/Engram、QLI→attention 等串联 |
| `compiler/` | 通用 DMA 和嵌套 UB 生命周期的 NPU 回归 |
| `upstream/` | 官方 SGLang/Torch-NPU DSpark、sampler 与映射原语的独立资格 |
| `checkpoint/` | 读取真实模型投影/Norm 权重的验证，显式依赖模型目录 |
| `references/` | 独立公式、误差预算与上游数值参考，共享时不导入其他 test 脚本 |
| `support/` | 输入fixture、canary、压缩MoE与独立CPU参考支持 |
| `probes/` | 编译器回归所需 DSL，不能作为生产算子调用 |

pytest 默认只收集 `unit/`，避免把设备资格脚本的参数误认成 fixture。
设备脚本仍可通过完整模块名独立运行，参数见各模块 `--help`。
`--` 后的参数原样传入选中脚本，只有单个用例接受的参数不要用于整组。

Torch-NPU 扩展默认位于 `build/native/`，默认 AF 算子位于 `build/af/`。
额外 shape fixture 位于 `build/tests/<功能>/`；测试的 `--build` 仅在显式传入时构建。
性能脚本全部位于 `benchmarks/`，Graph event 区间与 msprof device task 分别记录。

`operators:w8a8_quantize`验证统一AF量化的普通/batched输入、G128/G256、
短行和大M、subnormal/RNE ties、B3/41/65、完整Q/scale、双端canary及非默认stream
更新Graph；`--full`加入M2048/4096/8192。`--prepared-only`检查量化→GEMM与独立参考，
覆盖实际−128输入、更新激活/weight scale后的Graph和稳定地址。仅需`--physical`和`--output`。
饱和边界采用`[-128,127]`，变更输入必须重新求参考，不能将旧INT8输出取负当作参考。
`benchmarks.w8a8_quantize`对冻结AF库和当前AF做同卡交错AB/BA；`--cold`每次512MiB驱逐后
仅测一个Graph节点，事件不含驱逐；默认resident多节点Graph可能复用L2。
`--baseline-map`提供不可变基线库及SHA256，`--profile baseline|optimized`供msprof op使用。
原生G256量化试验已从生产API、构建组件与测试入口撤回，原始代码和结果保留于忽略的runs。
合同见[W8A8](../docs/w8a8.md)。

`operators:page_metadata` 检查纯 Ascend C draft 页表融合的独立CPU参考、
未访问表项保持原值、dummy/负slot、跨页/近1M和更新映射的Graph；需要 native
`page_metadata` 组件并显式传 `--library` 与 `--report`。加 `--attention-only`
检查实际DraftAttention使用稀疏更新页表与原完整表的输出逐位一致。
性能和 msprof op 入口为 `benchmarks.page_metadata`，见[合同与PMU](../docs/page_metadata.md)。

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
两项都使用已构建的 `position_quant` 组件，性能对照单独运行 `benchmarks.rope`。

`operators:grouped_gemm_metadata` 检查真实 AICPU 的 GroupList 读取、AICore 消费、64位行数、
非法边界、非默认 stream 和更新路由的 Graph replay，需要 native `grouped_gemm_metadata` 组件。
`operators:mxfp4_grouped_gemm` 使用工具链 JIT 准备 FP16 GMM，检查独立 E2M1
参考、空组/尾部、输出canary、非默认stream和更新输入/权重/分组的Graph。
`integration:mxfp4_grouped_parallel` 检查本地EP/TP1/2/4/8组合及实际SGLang runner输入；
后者需要 `PYTHONPATH=moe_ascend_npu:.`。单算子 `--metadata` 使用独立 host fixture，
在捕获前上传，核对 GEMM 对表的消费及未使用容量保持不变；串联测试的 AICPU
路径需要对应 native 组件。生产路径由 Router 直接输出 metadata，不提交 AICPU。
参数、真实checkpoint开关、性能边界与多卡
未部署范围见[Grouped GEMM](../docs/mxfp4_grouped_gemm.md)。

`operators:int4_gemm` 使用独立 signed INT4/group32 参考，覆盖 −8…7、零/次正规/
非二次幂scale、M0/1/6/17/129/513、输出canary、非默认stream与更新A/P/scale的Graph。
需要传入唯一 `--output` 目录；`--shapes 5120:576 288:5120` 选择TP8原生尺寸。
`--decode-slots 1 --micro-k 64` 选择实测小batch配置，`--weight-format mxfp4`
对同一plain流水做独立E2M1回归。大问题数值检查最多抽17行，小问题检查完整输出；
canary始终完整检查。性能入口为 `benchmarks.int4_gemm`，见[INT4合同与PMU](../docs/int4_gemm.md)。

`operators:mxfp4_grouped_gemm --weight-format int4` 验证独立INT4 grouped入口，
默认仍为MXFP4。两格式共用空专家/尾行/canary、非默认stream及更新A/P/scale/路由的
Graph资格；INT4使用独立signed −8…7及FP16 group32参考。`--metadata`选择紧凑表，
省略则检查GroupList。性能入口`benchmarks.int4_grouped_gemm`分别记录唯一权重量与
M tile重读量，并用Default PMU逐次核对AIV实际GM→UB字节；见[权重带宽](../docs/int4_grouped_gemm.md)。

同一资格入口加 `--native` 可验收 Ascend C grouped GEMM，始终使用紧凑 metadata，
不接受 GroupList，也无需 `--metadata`；检查 Python 与 C++ 入口拒绝旧格式。
`--weight-format` 选择 MXFP4 或 INT4，`--block-m 16/128/256` 可固定计算块。
native MXFP4 使用统一的 UINT8 高字节布局，符号标记与精确缩放覆盖全部次正规 scale。
`--fp16-scales` 仅用于显式启用 `--enable-mxfp4-fp16-scales` 的参考库，
默认库在绑定时拒绝该组合。INT4 始终用 FP16 scale。
默认覆盖 decode、medium、prefill；添加 `--gemv` 验收每专家 0–16 行的批量 GEMV：
空组、稀疏/密集/共享/混合专家、完整输出与 canary，以及更新 A/P/scale/路由的 7 次 Graph replay。
先显式运行 `build --components quant_grouped_gemm`；统一扩展按 BM/BN 编译9个单元，包含 BM16/128/256；
每个单元仅按 WeightEncoding 实例化两种默认格式，共18个 mixed kernel。
K/N、存储/发布 K步长是运行时参数，Cube/解码块容量由 BM/BN 推导，
新增尺寸无需编译。step和调度下标用32位普通除法/取余，GM地址偏移使用64位。
`operators.test_quant_grouped_gemm_small_tiles`
覆盖八组尺寸（含 K288/320 的分块输出和 K 尾块）、全部 BM、两格式及动态 Graph；测试不隐式编译。
`operators.test_quant_grouped_gemm_scales` 独立检查全部40个合法scale指数、
混合正规/次正规数、三种BM/紧凑路由、输入符号与scale原地更新、eager/Graph及canary。
性能脚本 `benchmarks.quant_grouped_gemm --shapes KxN ...`
分别支持 msprof 主 kernel 与 `--graph` 完整调用计时，详见[原生合同](../docs/quant_grouped_gemm.md)。
默认路由为 6:1、36:6、36:36、96:6；`--cases` 指定其他行数/活跃专家数，
`--mean global --row-bound capacity` 验证生产调用方的保守提示，
`--distribution hot --placement tail` 检查热点与稀疏专家编号。

原 `repros/mhc_nested_raw.py` 已纳入 `probes/mhc_nested_raw.py` 和
`compiler/test_nested_raw.py`。CPU 反例与同步回归属于 AscendFlow 自身的
`tests/sync/test_nested_cell_channels.py`；不再保留一个无验收入口的悬置复现。

`operators:mhc`覆盖小M向量投影与较大M的Cube/AIV路径，包括M8/9策略边界、
向量kernel跨128行tile、每个K分片的独立参考、全部padding/canary、8K/32K采样、
更新Fn/输入/scale/base的Graph，以及真实层0/20/39权重。另检查融合post→combine/norm
的两处BF16边界、输出canary、非默认stream和更新输入Graph。
统计归并与Sinkhorn全部为AscendFlow；`stats_post`额外验证分块重算系数、唯一triplet
writer、饱和输入、BF16 post、无batch上限的行循环与改输入Graph，不依赖native库。
性能入口`benchmarks.mhc`支持`--weight-copies 80 --calls 80`，循环独立Fn地址，
结果记录实际JIT库身份。

`operators:mhc_geometry` 验证可选 BM64 几何的 workspace 校验、M6/9/48/64/65/96/128/257
及同一非默认 stream 上 BM64/BM128 Graph 交替 replay，覆盖变更输入与 ring 地址稳定。
测试内部在构造前设置 `DSV41_MHC_PROJECT_BM64=1`，无需 native mHC 组件。
CPU `unit/test_mhc_geometry.py` 另检查默认策略与全部 K split 转折保持原值。

`operators:w8a8_tails`使用JIT验证G128/G256、ND/NZ、1/3/5/9组K、M尾行、
M32769及B1/3/8/21，包含非默认stream和更新输入/权重/scale后的Graph。
精确fixture另检查FP32跨组小量累加与INT8 -128极值；性能对照单独保存在`runs/`。

`operators:router_grouped` 验证top-k直接输出GMM metadata、稳定分桶、主/draft形状与Graph；
`operators:swiglu` 验证独立FP16输入输出、FP32核内计算，含真实TP维度和32K；
直接模块入口的`--dims`检查原生FP16输入/输出尺寸，并同时验证metadata指定有效
前缀与未使用尾部canary。EP/TP性能统一使用`benchmarks.mxfp4_decode_sweep`，
以`msprof op --replay-mode=kernel`采集一次eager调用，扫描batch和激活专家数；
Graph正确性由独立operator与integration测试验证。
`integration:router_grouped_moe` 串联router、GMM1、融合激活、GMM2和SGLang BF16边界，
覆盖TP1/2/4/8本地分片；trace断言零AICPU、两次dtype转换、两阶段GEMM及一次融合激活。
相应性能入口是 `benchmarks.router_grouped` 和 `benchmarks.swiglu_torch`；
原始数据保存在本地忽略的 `runs/mxfp4_grouped/`。

`operators:attention_elementwise --only elementwise` 另覆盖BF16分离/打包SwiGLU的
32K行、极端负gate、更新输入Graph和打包输出canary；原有数值容差保持不变。
`benchmarks.swiglu` 对比独立旧/新库的Graph设备task，或作为`msprof op` eager负载，
记录库/ASC/编译身份、有效GM带宽及PMU读写量与L2命中率，见[算子合同](../docs/ascendflow_ops.md)。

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
性能入口单独为`benchmarks.w8a8`，不在该数值资格中计时。
构建器自动选择通用、完整tile或四槽macro路径，已删除实验调参开关。
跨方法扫描使用`benchmarks.torch_npu_dense_int8 --group-builds ...`，
统一`--weight-copies`、`--calls`和`--samples`，命令见[W8A8](../docs/w8a8.md)。
`benchmarks.w8a8 --profile`同时记录单权重eager与八权重
Graph内task；普通event区间与profiling内的event/wall/task必须分别报告。

AscendFlow公共JIT接入验收（同一cache第二次禁止任何编译）：

```bash
ASCEND_RT_VISIBLE_DEVICES=5 ASCEND_DEVICE_ID=0 python -m \
  deepseek_v4_1_kernels.tests.integration.test_ascendflow_jit --physical 5 \
  --cache runs/jit/cache --output runs/jit/cold.json
ASCEND_RT_VISIBLE_DEVICES=5 ASCEND_DEVICE_ID=0 python -m \
  deepseek_v4_1_kernels.tests.integration.test_ascendflow_jit --physical 5 \
  --cache runs/jit/cache --cache-only --output runs/jit/cached.json
```

覆盖构造/绑定时JIT、真实磁盘缓存复用、预绑定调用、非默认stream、更新输入Graph、
捕获时拒绝新特化，以及prepared MoE的两次GEMM和一次FP32计算SwiGLU。
Profiler从设备kernel详情检查launch数，不依赖已删除的`dsv41::af_run`封装。

8-bit MXFP4 scale 和 DP8 bounded replay 验收：

```bash
# 主模型与 draft 共用预处理 FP16 高字节布局，次正规数用符号标记。
# FP16/byte 对照须先显式构建参考库，并设置 DSV41_NATIVE_DIR。
ASCEND_RT_VISIBLE_DEVICES=5 ASCEND_DEVICE_ID=0 TASK_QUEUE_ENABLE=0 OPENBLAS_NUM_THREADS=1 \
  deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.benchmarks.mxfp4_scales \
  --physical 5 --output runs/mxfp4_scales/check
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TASK_QUEUE_ENABLE=0 OPENBLAS_NUM_THREADS=1 \
  deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests.integration.test_dsv41_moe_sp \
  --dp 8 --output runs/dp8_bounded/collectives
# 对已启动的默认八卡服务，检查全部DP、冷热缓存、batch6、跨chunk和ring回绕。
deepseek_v4_1_kernels/.venv/bin/python scripts/check_dsv41_bounded_replay.py \
  --dp 8 --output runs/dp8_bounded/http.json
```
