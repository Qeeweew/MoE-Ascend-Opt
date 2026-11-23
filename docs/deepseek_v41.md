# DeepSeek V4.1 CPU offload 部署

环境为 CANN 9.1、匹配的 Torch/Torch-NPU 和 910B3 算子 wheel。
SGLang 源码使用 `../dsv4.1-npu-opt/sglang/`；已安装版本必须来自该 checkout。
不要通过安装CUDA默认依赖替换现有NPU wheels。

## 安装与构建

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
python -m pip install -e ../dsv4.1-npu-opt/sglang/python --no-deps --no-build-isolation
python -m pip install -e moe_ascend_npu --no-deps --no-build-isolation
python -m pip install blake3 deepseek-recipe==0.2.0
python -m pip install --no-deps openai==2.8.0
python cpu_moe/build.py --jobs 2
python -m sglang.srt.hardware_backend.npu.dsv41.kernels.build \
  --output ../dsv4.1-npu-opt/sglang/build/dsv41 --jobs 2
python -m moe_ascend_npu.build --jobs 2
```

CPU和补充native组件均在独立workspace构建，按内容身份发布至`versions/`，
启动时固定到不可覆盖路径。SGLang native ABI31、CPU packed export MXFP4 ABI4 / G32 ABI1、
补充组件ABI1。补充组件使用独立`moe_offload`注册，并复用SGLang的host helpers
和DeepJIT headers。修改或切换publication后重启进程。

CPU-only离线构建可用`python cpu_moe/build.py --cpu-only --output cpu_moe/build/cpu-only`。
它不提供NPU callback或服务入口，适合独立CPU验证。
旧安装若仍有自动补丁`moe_ascend_npu.pth`，升级时移除该hook；当前机器已移除。

`--no-deps` 安装 SGLang 后需显式同步其 HTTP 依赖。当前 checkout 要求
`openai==2.8.0`；旧环境的 2.6.1 缺少 `ResponseFunctionShellToolCall`，会使
Responses handler 在启动时导入失败，随后 `/v1/responses` 因 state 缺失返回 500。
启动前检查会直接导入该 handler，缺依赖时在加载模型前退出。
升级依赖后需重启已运行的服务，重新初始化 handler。

## 启动

```bash
ASCEND_RT_VISIBLE_DEVICES=7 bash scripts/serve_dsv41_cpu_offload.sh --check-only
ASCEND_RT_VISIBLE_DEVICES=7 bash scripts/serve_dsv41_cpu_offload.sh

# 普通decode，保留NPU Graph。
DSV41_ENABLE_DSPARK=0 bash scripts/serve_dsv41_cpu_offload.sh
# 全部routed experts在CPU计算，包括prefill。
MOE_CPU_OFFLOAD_NPU_PREFILL=0 bash scripts/serve_dsv41_cpu_offload.sh
```

服务为`127.0.0.1:31086`，模型TP/EP/attention DP=1，CPU内部NUMA TP默认4×20。
默认开启NPU Graph、DSpark block5、Radix、CED与encoder replay。Graph默认覆盖
batch1..8，计算接口没有batch上限。大eager prefill默认8192行起使用NPU streaming；
capture/verify/decode沿用CPU callback Graph路径。

| 环境变量 | 默认/用途 |
|---|---|
| `DSV41_PYTHON` | `python`，已安装新SGLang和offload包的解释器 |
| `DSV41_SGLANG_ROOT` | 邻接的SGLang checkout，启动检查实际导入来源 |
| `DSV41_MODEL_PATH` | `/mnt/models/DeepSeek-V4.1-Flash-1017` |
| `DSV41_NATIVE_DIR` | SGLang的`build/dsv41` |
| `MOE_OFFLOAD_NATIVE_DIR` | 本仓库`moe_ascend_npu/build/prefill` |
| `NANOVLLM_LIBRARY_DIR` | `cpu_moe/build/cpu/current` |
| `NANOVLLM_TP_SIZE` / `NANOVLLM_TP_THREADS_PER_NODE` | CPU NUMA TP=4 / 每节点20 worker |
| `DSV41_MAX_RUNNING_REQUESTS` | 8，同时生成默认Graph batch列表 |
| `DSV41_PREFILL_CHUNK_SIZE` | 32768 |
| `DSV41_MEM_FRACTION_STATIC` | 0.60，为大eager prefill保留工作空间 |
| `DSV41_NPU_PREFILL_MIN_TOKENS` / `TILE_ROWS` / `TRANSFER_SLOTS` | 8192 / 1024 / 8（后两项也带`DSV41_NPU_PREFILL_`前缀） |
| `DSV41_NPU_PREFILL_NUMA_NODE` | auto，查询实际物理NPU近端NUMA |
| `DSV41_ENABLE_CED` / `ENCODER_REPLAY` / `DSPARK` | 1（后三项均带`DSV41_ENABLE_`前缀） |
| `DSV41_PROFILE_DIR` | 可选CPU callback CSV目录；诊断会影响墙钟 |

## 接入和数值

SGLang原生插件entry point在launcher及scheduler worker中加载。只有
`MOE_CPU_OFFLOAD=1`时启用。显式`python -m moe_ascend_npu.serve`会设置该开关和
`SGLANG_DSV41_910B=1`。导入包不会修改SGLang；不再有`.pth`自动补丁。
插件只适配CPU权重、dispatcher、参数和shared/routed调度。

服务从 SGLang quant config 自动选择 routed 格式。默认模型使用 MXFP4；设置
`DSV41_MODEL_PATH=/mnt/models/DeepSeek-V4.1-Flash-1017-quarot-int4-g32` 时，target 使用
G32，内置 DSpark draft 仍用 MXFP4。`--moe-offload-quant-type auto|mxfp4|quarot_g32`
可显式校验 target。两者共用 Graph callback、CPU NUMA worker 和大 prefill 的传输调度。
调用线程沿用进程已有的 CPU 亲和性。

NPU dense 和 draft shared 使用 SGLang W8A16 G256。MXFP4 target 的 shared 同样为 W8A16，
routed CPU 使用 group32 INT8 激活，streaming prefill 在设备上解码到 BF16。G32 target
的 shared 使用导出模型的 W8A8。G32 routed 进行 H32 与整行 A8 量化，设备上的整数积
等价于 INT8 quant GEMM，两次输出和 SwiGLU handoff 均为 BF16。attention/KV 保持 BF16，Indexer K 为 INT8，Engram host 为 FP8+E8M0。
多模态replay的Engram history归一化由包含`214043b4`修复的SGLang实现负责。

算子、Graph、局部接入验证与完整模型质量分开记录。当前验证状态见
[重构记录](design/cpu_offload_refactor.md)。历史短请求/固定prompt结果不代表
完整任务质量、跨batch一致性或长上下文验收。
