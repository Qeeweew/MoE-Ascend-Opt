# DeepSeek V4.1 / Ascend 910B 部署

目标模型为 `/mnt/models/DeepSeek-V4.1-Flash-1017`。独立补丁包接入官方
SGLang，不修改 SGLang 或 sgl-kernel-npu 源码。

| 入口 | 部署配置 | 默认端口 |
|---|---|---|
| `scripts/serve_dsv41_cpu_offload.sh` | 单 NPU，模型 TP/EP=1，CPU NUMA TP4×20 | 31086 |
| `scripts/serve_dsv41_8npu.sh` | Attention DP8/TP1，MoE EP8，DSpark，1M KV 容量 | 31088 |

八卡参数及通信合同见[八卡部署](deepseek_v41_dp8_tp8.md)。八卡入口显式使用
`--min-free-slots-delay 1`，关闭 DSpark 默认的 refill 合批等待，避免本地8槽时
第八个请求等待其他请求完成；仍可在命令末尾覆盖该选项。
以下为单卡 CPU 卸载配置。

## 精度与计算路径

- 主模型和 draft 的原 FP8 dense 投影、shared experts 默认使用 INT8 W8A16 G256。
  启动时由BF16加载矩阵量化INT8权重，保留raw FP16 scale，不乘旧W8A8的128倍。
  普通投影和batched `wo_a`均repack成ND存储的`[N/16,K,16]`及
  scale `[N/16,K/256,16]`；Parameter保留上游NK形状，不能再按原始NK读取其内容。
  激活和输出保持BF16，prefill/decode、eager/Graph直接调用W8A16，forward不量化激活。
  权重量化使用FP16 scale、FP32 RNE与INT8硬件饱和`[-128,127]`。
- 主 attention、SWA、C1/C2 KV 为 BF16；Indexer K cache 为 INT8。
- Engram 主机表保持 FP8/E8M0 压缩，命中行解码为 BF16。
- routed experts 在主机保持压缩 MXFP4。decode/verify 与小行数 prefill 使用
  CPU × group-32 INT8 激活，CPU 内部完成 FP32 规约；大行数 prefill 使用 NPU
  流式 MXFP4 → BF16。shared experts 独立放 NPU。
- CPU NUMA TP 与模型 TP 独立：默认四个 NUMA 节点，每节点20个计算 worker。
- 两个入口共享 mHC 融合、W8A16、原生 Torch-NPU 扩展和 allocator 设置。
  `TASK_QUEUE_ENABLE=0` 保持现有 Torch 与 ACL 提交顺序。
  旧`MOE_DSV41_W8A8`系列开关已替换为下表的`MOE_DSV41_W8A16`系列。
- 单卡默认开启 CED、encoder SWA bounded replay、Radix、DSpark 和 target/draft
  NPU Graph。CED 按最后 KV source 确定切点，晚层仅保留 prompt 尾部140个 query；
  更早的 chunk 只留一个占位 query，不写 target SWA ring。
- Target SWA 使用请求私有的 BF16 ring。命中主 KV 后，将前缀末尾128个 token 与未命中
  后缀合并 prefill；replay 部分只恢复 SWA，不投影或覆盖已缓存的主 KV / Indexer。
  Decoder SWA 不参与前缀缓存准入；DSpark 按接受的输入 token 发布可见前缀。
  默认 staged 路径只将接受行写入 ring。实验开关 `DSV41_DIRECT_REQUEST_WINDOW=1`
  允许固定宽度 decode/verify 直接读写 ring，未接受的未来行保持不可见，下一轮先覆盖
  当前查询行；长 prefill 和显式 floor 仍使用 staged 路径。该开关默认关闭。
- Bounded replay 采用官方的近似恢复语义，不要求与全长 prefill 逐位一致。前缀命中为
  decoder/draft 留出140个 token，再按128-token页对齐。图像请求支持主 KV 前缀复用，
  replay 窗口可以穿过部分或多个图像区间；图像内容变化仍按上游媒体 hash 隔离缓存。
  自定义 dense embedding / 位置替换沿绝对请求坐标重建，保留上游缓存隔离规则：
  dense embedding 要求关闭 Radix，位置替换不匹配或插入前缀缓存。

本轮Ascend C/DeepJIT重构的独立数值、Graph与真实HEAD性能A/B见
[重构验收](../deepseek_v4_1_kernels/docs/native_refactor_validation.md)。八卡默认脚本已通过
target/draft Graph1..8、16个短请求、八路4096-token prefill及3840-token缓存前缀重放，
输出logprob均有限；任务质量、跨batch一致性与完整encoder replay仍未验收。
此前AF版本的服务性能和接受率不能替代当前版本的对应验收。

2026-11-14的W8A16接入已完成INT8/raw-scale repack及12项独立接入数值/改变输入Graph
检查，并重新通过上述DP8/EP8短请求、4096-token prefill、前缀重放和Graph1..8冒烟。
该回归检查有限生成与接入正确性，不构成质量或端到端性能提升结论。
16K输入、DP8/EP8、batch1–64的forward延迟、算子占比和物理HBM重测见
[当前decode profiling](deepseek_v41_decode16k_profile_20261113.md)。

## 安装与构建

服务 Python 环境需要 Torch-NPU、SGLang、CANN 9.1、G++13与已构建的 native host 扩展。
生产调用不需要 AscendFlow、xDSL 或 Z3。
下例使用脚本默认的虚拟环境；显式覆盖 `DSV41_PYTHON` 时须在对应环境安装。

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
DSV41_PYTHON=deepseek_v4_1_kernels/.venv/bin/python
"$DSV41_PYTHON" -m pip install -e moe_ascend_npu/
"$DSV41_PYTHON" -m moe_ascend_npu._install_pth install

# CPU 扩展：服务停止时构建，避免覆盖已加载的库。
(cd Int8-gemm && MAX_JOBS=2 ../deepseek_v4_1_kernels/.venv/bin/python setup.py build \
  --build-base build/extension --build-lib build/lib)

# 两种部署统一使用此 native 目录，构建器原子发布不可变版本。
"$DSV41_PYTHON" -m deepseek_v4_1_kernels.build --backend native \
  --output deepseek_v4_1_kernels/build/native --jobs 2
```

Host与暂留AICPU在启动前显式构建；AICore通过DeepJIT按实际绑定几何准备，首次
加载权重或warmup可以产生缓存miss。Graph捕获前完成准备和预热，捕获与replay不编译。
`DSV41_JIT_CACHE_DIR`固定device缓存位置并在八个rank间共享；冷准备仍需要CANN编译器。
native源码或ABI变化后重建并发布新的不可覆盖源快照，不能沿用缺少组件的旧二进制。
当前扩展为 ABI18，包含原生 NZ GEMM 与对应的 MXFP4 启动 repack；旧 ABI17 库会在
启动检查时拒绝加载。更新后重启服务，让 loader 将 checkpoint 重新 repack 到新布局。

八卡默认入口的HTTP冒烟可重复执行如下，服务另开终端启动，保持Graph、CED与DSpark：

```bash
deepseek_v4_1_kernels/.venv/bin/python scripts/smoke_dsv41_8npu.py \
  --startup-timeout 7200 \
  --output runs/dsv41_8npu/http_smoke.json
```

用例检查八个DP rank的短请求、4096-token prefill、缓存前缀replay和有限logprob；
仅用于独立测试服务，会显式flush该服务的缓存，不代表任务质量或跨batch一致性验收。
首次冷缓存启动会准备 target/draft 各 Graph 的绑定几何，可能超过默认30分钟等待；
上面的等待上限为2小时，同配置已有缓存时直接加载。编译边界见
[请求 batch 与 JIT](../deepseek_v4_1_kernels/docs/deepjit_integration.md#请求-batch-与当前编译边界)。

## 启动与配置

```bash
ASCEND_RT_VISIBLE_DEVICES=0 bash scripts/serve_dsv41_cpu_offload.sh --check-only
ASCEND_RT_VISIBLE_DEVICES=0 bash scripts/serve_dsv41_cpu_offload.sh

# 普通 decode，保留 NPU Graph。
DSV41_ENABLE_DSPARK=0 ASCEND_RT_VISIBLE_DEVICES=0 \
  bash scripts/serve_dsv41_cpu_offload.sh

# 完全使用 CPU routed experts，包括大行数 prefill。
MOE_DSV41_NPU_PREFILL=0 ASCEND_RT_VISIBLE_DEVICES=0 \
  bash scripts/serve_dsv41_cpu_offload.sh
```

`--check-only` 检查实际使用的库、ABI、原生算子注册、CPU packed export 与 pinned memory，
不加载模型。`ASCEND_RT_VISIBLE_DEVICES` 必须显式包含一张物理卡；逻辑 `npu:0`
指这张卡。脚本强制 CPU 专家模式，避免继承八卡配置的 resident experts 开关。

| 配置 | 默认值 / 语义 |
|---|---|
| `MOE_DSV41_W8A16` | `1`；设 `0` 使用原 dense BF16 路径 |
| `DSV41_ENABLE_CED` | `1`；设 `0` 关闭脚本默认 CED |
| `DSV41_ENABLE_ENCODER_REPLAY` | `1`；单卡请求私有 SWA 与合并 replay，设 `0` 使用分页 target SWA |
| `DSV41_ENABLE_DSPARK` | `1`；每次五个 draft token 加一个 target anchor |
| `DSV41_PREFILL_CHUNK_SIZE` | `32768` |
| `DSV41_MEM_FRACTION_STATIC` | `0.75`；按 910B3 64GB、默认 32K chunk、DSpark 与 Graph 预留临时空间；增大 chunk 或并发后需重新验证 |
| `DSV41_MAX_RUNNING_REQUESTS` | `8`；默认 Graph 桶覆盖 1 到此值 |
| `NANOVLLM_TP_SIZE` / `NANOVLLM_TP_THREADS_PER_NODE` | `4` / `20`，CPU 内部资源预算 |
| `NANOVLLM_LIBRARY_DIR` | `Int8-gemm/build/lib`；拒绝回退到其他位置的 CPU 扩展 |
| `DSV41_PROFILE_DIR` | 默认不设置；开启CPU callback CSV与DSpark event诊断，配合decode benchmark的`--dspark-profile`；额外日志与同步会影响墙钟 |
| `MOE_DSV41_NPU_PREFILL` | `1`；仅大行数 prefill 使用流式 NPU 专家 |
| `DSV41_NPU_PREFILL_MIN_TOKENS` / `DSV41_NPU_PREFILL_TILE_ROWS` | `8192` / `1024`，按实际进入 MoE 的行数选择 |
| `DSV41_NPU_PREFILL_TRANSFER_SLOTS` | `8`，全模型共享的压缩权重传输 ring |
| `DSV41_NPU_PREFILL_NUMA_NODE` | `auto`，按物理 NPU 拓扑放置 pinned 页 |
| `DSV41_NATIVE_DIR` | `deepseek_v4_1_kernels/build/native`；启动时固定到不可变版本 |
| `DSV41_JIT_CACHE_DIR` | 发布目录外的 `jit-cache`；实际几何按需准备，八rank共享缓存 |
| `DSV41_PYTHON` | `deepseek_v4_1_kernels/.venv/bin/python` |
| `DSV41_MODEL_PATH` | `/mnt/models/DeepSeek-V4.1-Flash-1017` |
| `DSV41_PORT` | `31086` |
| `TASK_QUEUE_ENABLE` | `0` |
| `MOE_DSV41_W8A16` | `1`；主模型、draft dense 与 shared experts 使用 G256；设 `0` 全部使用 BF16 |
| `MOE_DSV41_DRAFT_W8A16` / `MOE_DSV41_SHARED_W8A16` | `1` / `1`；分别设 `0` 可恢复 draft dense / shared 的 BF16 对照，主模型 dense 保持原设置 |
| `DSV41_WATCHDOG_TIMEOUT` / `SGLANG_WARMUP_TIMEOUT` | `1800` / `1800` 秒，供权重加载、预热和 Graph 捕获使用 |
| `PYTORCH_NPU_ALLOC_CONF` | `expandable_segments:True,per_process_memory_fraction:0.94` |

额外 SGLang 参数放在脚本末尾，覆盖标量默认值；`--max-running-requests` 覆盖也会
调整默认 Graph 桶。显式传 `--cuda-graph-bs-decode` 可自行设置桶。kernel 接口没有
batch 上限。启动脚本默认启用 cache report，OpenAI usage 可报告 cached tokens。

服务日志统一使用 Python 按模块命名的 logger，继承 SGLang 的 `--log-level`、时间格式、
worker/rank 前缀和 `SGLANG_LOGGING_CONFIG_PATH`；补丁包不自行安装 handler 或修改全局级别。
默认 INFO 保留 SGLang 的加载、KV 规划和 Graph 捕获信息，以及 rank 0 的 Engram 主机表、
NPU 权重内存摘要。补丁安装、逐层 repack、checkpoint 读取耗时、内存分类和缓存更新窗口
细节使用 DEBUG；异常与回退原因保留 WARNING/ERROR。排查时在启动命令末尾加
`--log-level debug`。自定义 logging 配置须包含 `moe_ascend_npu` logger，或设置
`disable_existing_loggers: false`，以保留补丁日志。

流式 checkpoint 加载沿用 SGLang 的进度条格式，在全局 rank 0 分别显示
`Loading V4.1 target weights` / `Loading V4.1 draft weights`。计数单位为 checkpoint tensor，
包含权重和 scale，在消费方处理后推进，常规刷新间隔至少1秒；后台重定向时也保留加载进度。
它表示输入遍历进度，Engram 异步复制收尾、post-load 和 Graph 捕获仍以上游阶段日志为准。

脚本以前台进程运行；后台运行时自行指定日志位置，例如：

```bash
mkdir -p runs/dsv41_cpu
ASCEND_RT_VISIBLE_DEVICES=0 bash scripts/serve_dsv41_cpu_offload.sh \
  > runs/dsv41_cpu/server.log 2>&1
```

Chat API 使用 V4.1 模板以及 `deepseekv41` 工具、`deepseek-v41` 推理解析器。
工具调用仍需客户端传入 `tools` 并回传执行结果。

## 验证边界

CPU 压缩权重、NUMA TP、NPU eager/Graph 桥接、流式 prefill 选择与 Graph 回退
有独立数值验收入口。单卡私有 SWA / encoder replay 已通过局部数值、更新输入的 Graph、
实际 eager batch / Radix 驱逐，以及32K重复请求和32769-token跨chunk的有限HTTP回归。
这些检查不能代表完整任务质量、跨 batch 数值一致性或最长上下文验收。八卡
Attention DP8/TP1 与 DP4/TP2 + MoE EP8已接入CED与encoder replay，部署、独立开关和有限验收
见[八卡指南](deepseek_v41_dp8_tp8.md)及[实施方案](design/deepseek_v41_dp4_bounded_replay.md)。

- [CPU MoE 合同与测试](mxfp4_cpu_moe.md)
- [流式 NPU prefill](../deepseek_v4_1_kernels/docs/mxfp4_prefill.md)
- [独立算子与集成测试](../deepseek_v4_1_kernels/tests/README.md)

性能测试使用 SGLang 自带 `sglang.benchmark.one_batch_server` 或
`sglang.benchmark.serving`，指定真实固定 prompt / 数据集；原始日志和 JSON 放在
忽略的 `runs/`，不提交优化流水账。
