# DeepSeek V4.1：Attention DP8/TP1 + MoE EP8 + DSpark

八张 Ascend 910B3，共八个 rank。启动参数为 `--tp-size 8 --attn-dp-size 8
--dp-size 1 --ep-size 8`；路由专家按 EP8 分布，MoE TP1。入口为 `scripts/serve_dsv41_8npu.sh`。

2026-11-11重新启动两种拓扑、统一全局chunk32768并开启MoE-SP的对照见
[当前性能报告](deepseek_v41_dp4_dp8_retest.md)：DP4在64并发下的单轮draft+target延迟
比DP8高8.5%–9.5%，高并发prefill差距更大；模型注册存储较少，但自动KV下实测HBM占用更高。
长文本输出跨拓扑数值一致性尚未验收。

```bash
# 首次启动/更新 native 源码后显式构建 native 组件。
deepseek_v4_1_kernels/.venv/bin/python -m \
  deepseek_v4_1_kernels.build --components mxfp4_weight quant_grouped_gemm moe_routes
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/serve_dsv41_8npu.sh --check-only
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/serve_dsv41_8npu.sh
```

模型默认为 `/mnt/models/DeepSeek-V4.1-Flash-1017`，监听 `127.0.0.1:31088`。
物理 NPU 通过 `ASCEND_RT_VISIBLE_DEVICES` 显式指定，必须包含八张不同的卡。

## 默认部署参数

| 环境变量 | 默认值与语义 |
|---|---|
| `DSV41_ATTN_DP_SIZE` | `8`，对应 attention TP1；设 `4` 保留旧 TP2 配置 |
| `DSV41_MOE_EP_SIZE` | `8`，对应 MoE TP1 |
| `DSV41_ENABLE_DSPARK` | `1`，每次五个 draft token，加一个 target anchor |
| `DSV41_CONTEXT_LENGTH` | `1048576` |
| `DSV41_MAX_TOTAL_TOKENS` | 默认不设置，由 `mem_fraction_static` 自动规划 KV；可显式设置容量上限 |
| `DSV41_MAX_RUNNING_REQUESTS` | `64` |
| `DSV41_PREFILL_CHUNK_SIZE` | `32768`，上游除以 attention DP8，得到本地 chunk4096 |
| `DSV41_MEM_FRACTION_STATIC` | `0.88`，配合本地路由缩容、64并发与自动KV规划 |
| `PYTORCH_NPU_ALLOC_CONF` | `expandable_segments:True,per_process_memory_fraction:0.94`，为 CANN 独立分配保留空间 |
| `DSV41_NATIVE_DIR` | `deepseek_v4_1_kernels/build/native`，包含运行时维度 MoE GEMM 的统一扩展 |
| `TASK_QUEUE_ENABLE` | `0`，Torch 与 ACL 直接提交 |
| `MOE_DSV41_W8A16` | `1`，主模型/draft dense、shared experts 均使用 G256 |
| `MOE_DSV41_DRAFT_W8A16` / `MOE_DSV41_SHARED_W8A16` | `1` / `1`；分别设 `0` 恢复原 BF16 对照 |
| `MOE_DSV41_MOE_SP` | `1`，在符合条件的 MoE 边界启用本地 token 分片 |
| `MOE_DSV41_MOE_SCRATCH_REUSE` | `1`，串行阶段复用同一专家激活存储 |
| `MOE_DSV41_MOE_COMPACT_PREFILL` | `1`，eager EP prefill 按本地容量缩容，满足安全上界时可跳过计数；decode/verify Graph 保留保守容量 |
| `MOE_DSV41_MOE_NO_SYNC_TOKENS` | `4096`，全局token预算；预算内或现有arena可覆盖最坏`kB`时省去计数读回，设0恢复逐层准确计数 |
| `MOE_DSV41_MOE_STABLE_ARENA` | `1`，按全局route-slot预算缩容，跨层保留本地路由高水位；设0恢复按本地行数缩容 |
| `DSV41_ENABLE_CED` | DP8/TP1 与 DP4/TP2 + EP8 默认 `1`，晚层 prefill 仅保留每请求 prompt 尾140行 |
| `DSV41_ENABLE_ENCODER_REPLAY` | DP8/TP1 与 DP4/TP2 + EP8 默认 `1`，target 使用请求私有 BF16 SWA ring与合并replay |

DSpark + EP8 默认全局chunk均为32768：DP8每个DP为4096行，DP4每个DP为8192行。
可显式设置 `DSV41_PREFILL_CHUNK_SIZE` 覆盖部署预算。
可用 `DSV41_ENABLE_DSPARK=0` 切换普通 decode。Radix 和 NPU Graph 保持开启；
默认 target/draft 捕获本地 batch1..8；DP4 + MoE-SP 为batch1..16，
关闭MoE-SP时DP4保留2、4、6、8、10、12、14、16。覆盖均衡的全局64并发。
这些是服务部署预算，kernel 接口没有 batch 上限。

### 自动 KV 与显存预算

ABI15阶段由Python提交MoE算子，使用阶段复用、本地路由容量、稳定arena和小全局batch
计数跳过。全局chunk32768 / 每卡4096，target/draft Graph保持开启。更新需要增量构建
native `moe_routes`组件并重启。569项CPU检查、八卡真实专家数值/HCCL/eager/Graph replay
通过；当前构建DP4/DP8的完整模型性能重测见[新报告](deepseek_v41_dp4_dp8_retest.md)。

`MOE_DSV41_MOE_NO_SYNC_TOKENS=4096`指每步MoE的全局token数，独立于prompt总长。
预算内使用最坏路由容量，其他大batch按准确本地行数缩容。该策略可能为小请求多保留
数百MiB的专家arena；设0恢复逐层计数，稳定arena与阶段复用继续生效。

KV由每个DP上的所有请求共享，单请求context上限为1048576。自动容量随可用显存变化；
`mem_fraction_static=0.88`控制KV规划，allocator中的0.94是独立的进程分配上限。
下表为相同模型、DP8/EP8、DSpark、64请求预算、CED/Radix/encoder replay与Graph
开启时的历史自动KV验收，不能视为当前默认组合的重复验收：

| 分配与全局chunk | mem fraction | 每DP KV/token | 结果 |
|---|---:|---:|---|
| 原分配，16384 | 0.90 | 2760832 | 首组4K×8申请434 MiB专家激活时OOM |
| 原分配，16384 | 0.88 | 2326784 | 299项HTTP回归与接近1M×8 prefill冒烟通过 |
| 阶段复用+准确本地容量，32768（ABI13） | 0.88 | 2326912 | 32K×8 allocated窗口峰值55.8908 GiB，专家arena高水位1102.37 MiB；decode、混合请求与文本/图像replay通过 |

allocated窗口不含启动峰值及CANN/HCCL框架外分配。ABI13 chunk32768组另通过8路冷请求，
每请求1048449输入token、输出1 token，总耗时405.40秒；HBM采样最高62.117 GiB、
最少物理余量1.883 GiB。这是执行与显存冒烟，不代表长上下文decode、任务质量或跨batch
数值一致性。完整分项对照、同步代价和固定版本CUDA调研见
[MoE显存优化报告](design/deepseek_v41_ep8_moe_memory.md)。原始数据在本地忽略的
`runs/moe-memory-opt/`与`runs/dp8-auto-kv-chunk2048/`；上述近1M×8结果仅在DP8验收。
DP4当前chunk32768的prefill、decode与显存边界见[2026-11-11重测](deepseek_v41_dp4_dp8_retest.md)。

CED 与 encoder replay 可分别设 `0` 关闭，便于四组合对照；其他可选拓扑默认使用
原分页路径。两项采用近似 bounded replay 语义。主 KV / Indexer 缓存命中后，
encoder 只重算前缀末尾128个token的SWA，并与未命中后缀合并执行；不会覆写命中主KV。
target 不再为40层保留用于历史/前缀复用的分页SWA，但仍有固定请求ring、attention scratch，
DSpark三层draft仍使用分页SWA。实施合同、参考实现与验收入口见
[多卡bounded replay方案](design/deepseek_v41_dp4_bounded_replay.md)。

## 数据与通信合同

主 attention、SWA、C1/C2 KV 保留 BF16；Indexer K cache 为 INT8。
主模型/draft 的 dense 投影和 shared experts 使用 G256 W8A16，输入/输出为 BF16，
forward不量化激活。加载后INT8权重repack为N16布局，FP16权重scale保持raw值，
不再预折叠`G/2`；普通投影和batched `wo_a`均使用该布局。
shared experts 独立复制到每张 NPU。

路由专家保留 MXFP4 压缩权重与 8-bit 分组 scale（主模型/draft 统一为交错 FP16 高字节，符号标记与精确缩放覆盖次正规数），decode/medium/prefill 均使用 Ascend C grouped GEMM；
模型边界为 BF16，专家中间张量为 FP16，统计与累加按算子合同使用 FP32。
EP8每卡常驻 scale 从4.054 GiB降至2.027 GiB，节省约2.027 GiB；
主模型117..127和draft111..127的指数范围已全量扫描，draft subnormal精确保留。
无效 Graph padding 不进入专家 counts 或有效 GEMM 行，所有有效路由均参与计算。

DP8/TP1 无 attention 副本，直接沿现有 HCCL gather / expert sum / scatter 路径执行；
MAX_LEN decode/verify 完成一次 reduce-scatter，SUM_LEN prefill 规约后按本地真实长度切片。

MoE-local SP 适用于 Attention DP4/TP2、MoE EP8、CP1、无 A2A 后端的
`MAX_LEN` 批次：本地切分复制的 attention 行，EP8 all-gather，专家计算，
EP8 reduce-scatter，再以 TP2 all-gather 恢复 attention 行。shared expert
仅计算本地分片，在专家规约完成后累加一次。复用现有通信组。
奇数行采用ceil/floor分片，只给HCCL短分片补一行；进入routed MoE前去除通信补齐行，
返回时只保留原本地行数。attention与DSpark请求不因MoE通信增加dummy请求，
Graph batch1的draft/target分别保留5/6行。真实DP路由计数与input ID顺序保持原合同。
非均匀 `SUM_LEN` prefill 保留紧凑 gather、专家求和与本地切片，避免额外 padding。
设置 `MOE_DSV41_MOE_SP=0` 使用原通信路径，Graph 仍开启。

Engram 在主机保留共享的 FP8 codes 和 E8M0 scales，通过注册 host memory
读取命中行并解码为 BF16。各 rank 映射同一 backing，以 inode/PSS 核对共享存储，
不能相加 RSS 推断物理内存复制。

Ascend C 算子通过 DeepJIT 按实际绑定几何准备，在 Graph 捕获前预热。native 组件按需增量构建，
启动脚本将 `DSV41_NATIVE_DIR` 解析为不可变版本目录，后续构建发布不覆盖已加载的库。
`--check-only` 检查 native 入口和 JIT 依赖，允许放在参数任意位置。
GEMM 的 K/N、专家数和资源计划进入 DeepJIT key，实际行数和路由保留运行时；
加载和预热准备实际入口，热循环与 Graph replay 不编译。
当前统一扩展要求 ABI18，旧库必须重建，并在启动时重新 repack 权重。
接口与性能口径见[原生 grouped GEMM](../deepseek_v4_1_kernels/docs/quant_grouped_gemm.md)。
公共环境与 native 构建命令见[部署指南](deepseek_v41.md)。
通过 `--max-running-requests` 覆盖并发时，默认 Graph 桶也会相应扩展。
默认开启 cache report；Radix 缓存按 attention DP rank 独立管理，前缀复用需要命中
同一 DP rank。

默认 `load_balance_method=round_robin`，同一长prompt连续发送时，DP8前八次分别落到
八个冷缓存；回到已处理该前缀的rank才会命中。需要立即复用时，可在原生请求或
OpenAI请求中提供 `routed_dp_rank`，并让同一会话保持在同一rank；这不会跨rank共享KV。
CED/encoder replay还会为请求保留140-token未缓存尾窗，128-token页向下对齐，
因此很短的prompt即使固定rank重复也可能始终显示 `cached_tokens=0`。
回归脚本同时检查固定rank冷热请求和默认round-robin经过一轮后的命中，
不以开关为开启状态推断实际命中。

2026-11-05实测4097-token相同请求：默认路由前八次在DP0..7各自冷启动，
第九次回到DP0时命中3840 token；固定DP0的第二次、共享前缀分支均命中3840 token。
不同`cache_salt`先冷后热，隔离正常。原始记录保存在本地
`runs/prefix-cache-audit/`。这是缓存与路由行为验收，未修改默认round-robin策略。
同次新增的默认路由检查与原有bounded replay共57项通过；OpenAI入口另7项通过，
1706-token请求重复和1725-token第二轮对话在同一DP均命中1536 token，
切换DP先冷后热、cache salt隔离也通过。

replay后的早层query计数和CED切点后的晚层计数均通过现有TP8 CPU group收集，
DP8每卡直接对应一个计数；DP4检查TP2副本一致后折叠为DP4计数；不等长晚层采用紧凑SUM_LEN通信，等长且TP2对齐时
保留MAX_LEN / MoE-SP。未修改scheduler的缓存
所有权、输出计数或DSpark coordination计数，idle/verify peer参与相同通信边界。
所有DP均无晚层工作时跳过后19层；有真实尾窗或verify/decode工作时所有EP rank继续参与。
计数与标量提前上传，尾窗RoPE只选择一次；prefill保持eager。

```bash
# 在已启动的DP8/TP1 + EP8服务上验证冷/热、空闲DP、跨chunk和batch6。
deepseek_v4_1_kernels/.venv/bin/python scripts/check_dsv41_bounded_replay.py \
  --dp 8 --output runs/dsv41_bounded/http.json

# 图像窗口重放、双图、跨chunk、更换图片缓存隔离及OpenAI图像入口。
deepseek_v4_1_kernels/.venv/bin/python scripts/check_dsv41_multimodal_replay.py \
  --output runs/dsv41_bounded/http_images.json

# 四组合对照示例：关闭两项；其余组合分别设置0/1。
DSV41_ENABLE_CED=0 DSV41_ENABLE_ENCODER_REPLAY=0 \
  bash scripts/serve_dsv41_8npu.sh
```

多卡独立验收入口见 [测试说明](../deepseek_v4_1_kernels/tests/README.md)。
此前8-bit scale接入后的 **DP8/TP1 + EP8** 已在物理NPU0..7通过完整模型加载、内置预热、
CED与encoder replay组合、Radix、DSpark、target/draft batch1..8 NPU Graph。
48项文本与26项图像HTTP回归通过；另64并发（每DP8请求、513-token输入）全部返回42，共138个HTTP请求：覆盖全部8个DP rank、单DP六并发、冷热前缀、
513/769/4097/8193/32769-token输入、不等长/空闲peer，以及320-token连续生成与
另一DP长prefill重叠。32769-token热请求命中32512个主KV token并重放128个encoder token。
图像replay包括单图/双图、跨2048-token chunk、更换图片缓存隔离和八DP混合并发。
独立DP8通信检查包含晚层计数、空chunk全局跳过、verify/真实tail peer阻止跳过、
SUM_LEN/MAX_LEN、shared expert单次累加、动态有效行与稳定地址Graph；DP4回归保留。
原始记录在本地忽略的 `runs/mxfp4-scale-dp8/`。该历史阶段为有限功能验收，未完成完整任务
质量、跨batch数值一致性或真实1M输入请求验收；后续接近1M冷prefill冒烟见上文显存预算。

以下为此前 **DP4/TP2** 的有限结论：
四组合各32项HTTP回归已通过，覆盖热前缀、32769-token跨chunk及320-token连续生成。
最终补丁七轮固定冷缓存中位数：32K单请求6.244→3.401秒（1.836倍），
4K四并发1.670→1.188秒；本轮4K/8K单请求及四并发、32K单请求五组均未回退。
并发结果同时核对每次forward的DP行数；不代表任意负载下都能获得相同收益。
encoder replay使target KV池每rank从4.402降至2.999 GiB，draft分页SWA仍保留。
计时口径、完整对照与范围见[验收结论](design/deepseek_v41_dp4_bounded_replay.md#910b3有限验收结论)。
完整 1M 请求、完整任务质量和跨 batch 数值一致性需要分别验收；
分配 1M KV 容量和捕获 Graph 本身不等于完成这些验收。原始测试数据保存在忽略的 `runs/`。
