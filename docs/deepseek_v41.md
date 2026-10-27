# DeepSeek V4.1 / Ascend 910B 部署

目标模型为 `/mnt/models/DeepSeek-V4.1-Flash-1017`。当前使用单张 910B3，
模型 TP/EP=1，CPU 内部 NUMA TP=4、每节点20个计算worker，共80个。
通过独立补丁包接入官方 SGLang，不修改 SGLang 或 sgl-kernel-npu 源码。

## 精度与资源

- 主 attention、SWA、C1/C2 KV 为 BF16；Indexer K cache 保留 INT8。
- Engram 主机表保持 FP8/E8M0 压缩，命中行解码为 BF16。
- routed experts 在主机保持压缩 MXFP4，默认 CPU × group-32 INT8；可选 NPU 流式 BF16 prefill。shared expert 独立在 NPU 使用 BF16。
- 默认 prefill chunk=8192，Radix 开启；DSpark target/draft NPU Graph 捕获 batch 1..8。
- CED 默认在启动脚本中开启；encoder replay 尚未实现，显式请求会在加载前拒绝。

## 安装与离线准备

Python 环境需要已有 Torch-NPU、SGLang、CANN 9.1，以及本地 AscendFlow worktree。
AscendFlow runtime 必须包含`a57ff1f`的Torch producer → raw kernel host task queue提交顺序修复。

```bash
pip install -e moe_ascend_npu/
python -m moe_ascend_npu._install_pth install

# 在服务停止后构建 CPU 扩展；运行中的库不要覆盖。
cd Int8-gemm
MAX_JOBS=2 ../deepseek_v4_1_kernels/.venv/bin/python setup.py build \
  --build-base build/mxfp4_prefill_submit --build-lib build/mxfp4_prefill_submit/lib
cd ..

# 独立算子组件先按构建指南准备，再生成部署桶。
deepseek_v4_1_kernels/.venv/bin/python scripts/prepare_dsv41.py \
  --output deepseek_v4_1_kernels/build/sglang_dynamic_attention \
  --batch 8 --chunked-prefill-size 8192 --enable-decoder-swa-bounded-replay
```

详细组件构建见 [构建指南](../deepseek_v4_1_kernels/docs/build.md)。
模型 forward 不在线编译；产物通过不可覆盖路径和原子 symlink 发布。

## 启动

```bash
ASCEND_RT_VISIBLE_DEVICES=0 bash scripts/serve_dsv41.sh
```

脚本默认开启 CED、Radix、DSpark 和 target/draft Graph。逻辑上下文取 checkpoint
的1048576上限，实际 KV 容量按 HBM 规划；8并发不代表可同时容纳8条最长请求。
图文预处理使用 PIL，视觉 attention 使用已验证的 `ascend_attn` 路径。

需要全量 prefill、prompt logprob 或完整 prompt hidden 时：

```bash
DSV41_ENABLE_CED=0 ASCEND_RT_VISIBLE_DEVICES=0 bash scripts/serve_dsv41.sh
```

`DSV41_ENABLE_CED` 只接受0或1；命令行显式传入
`--enable-decoder-swa-bounded-replay` 会开启CED。直接运行 SGLang 时仍需显式传此开关。

| 配置 | 默认值 / 用法 |
|---|---|
| `DSV41_ENABLE_CED` | `1`；设`0`关闭脚本默认CED |
| `DSV41_PREFILL_CHUNK_SIZE` | `8192`；也可传`--chunked-prefill-size`，启动预检使用实际覆盖值 |
| `PYTORCH_NPU_ALLOC_CONF` | `expandable_segments:True`；减少32K投影2 GiB临时块的分配碎片；保留显式覆盖 |
| `DSV41_MEM_FRACTION_STATIC` | `0.65`；为32K eager attention及Graph预留临时显存；原0.8在wo_a发生OOM |
| `NANOVLLM_TP_SIZE` / `NANOVLLM_TP_THREADS_PER_NODE` | `4` / `20`，CPU内部资源预算 |
| `NANOVLLM_LIBRARY_DIR` | `Int8-gemm/build/mxfp4_prefill_submit/lib`，预检单字节scale及packed export接口，拒绝误加载旧库 |
| `MOE_DSV41_NPU_PREFILL` | `0`；设`1`使用NPU流式prefill，小行数和decode/verify继续CPU |
| `DSV41_NPU_PREFILL_MIN_TOKENS` / `DSV41_NPU_PREFILL_TILE_ROWS` | `8192` / `1024`；按实际进入MoE的行数切换 |
| `DSV41_NPU_PREFILL_NUMA_NODE` | `auto`；按物理卡拓扑放置pinned页，可显式指定NUMA节点；不改变CPU计算worker预算 |
| `DSV41_PREFILL_DIR` | `deepseek_v4_1_kernels/build/mxfp4-prefill-repack`，只加载离线产物并核对ABI |
| `DSV41_PYTHON` | `deepseek_v4_1_kernels/.venv/bin/python` |
| `DSV41_MODEL_PATH` | 默认目标checkpoint目录 |
| `DSV41_ATTENTION_DIR` / `DSV41_DRAFT_DIR` | 已离线构建的target/draft产物目录 |

改变部署容量或chunk前先离线补齐对应桶。启动脚本在加载权重前检查产物和CPU库。

NPU 流式 prefill 的独立数值、真实专家和原语 Graph 已验证；新路径未运行 server 验收，
因此默认关闭。长请求可准备32K桶后显式开启，CED晚层尾部仍走CPU：

```bash
python -m deepseek_v4_1_kernels.build --components mxfp4_prefill \
  --output deepseek_v4_1_kernels/build/mxfp4-prefill-repack --jobs 1
deepseek_v4_1_kernels/.venv/bin/python scripts/prepare_dsv41.py \
  --output deepseek_v4_1_kernels/build/sglang_dynamic_attention \
  --batch 8 --chunked-prefill-size 32768 --enable-decoder-swa-bounded-replay --jobs 2
MOE_DSV41_NPU_PREFILL=1 DSV41_PREFILL_CHUNK_SIZE=32768 \
  ASCEND_RT_VISIBLE_DEVICES=0 bash scripts/serve_dsv41.sh
```

独立 routed MoE 的8K/32K实测加速约2.55×/9.17×，不代表全模型TTFT收益。
内存、数值和计时合同见[NPU prefill](../deepseek_v4_1_kernels/docs/mxfp4_prefill.md)。
本机物理NPU0的近端NUMA为6，NPU5为0，不能把逻辑`npu:0`当成NUMA0。
流式ring使用显式NUMA分配后注册，并抽样验证页归属；CPU预取用等大小NEON重排减少NPU转换。
重排在worker普通内存按panel完成，再连续memcpy到pinned ring，避免分散的小写入。
所有进入NPU的prefill采用同一重排布局；没有按token数量切换权重布局的策略。
独立对照见[NUMA/H2D](numa_read_bandwidth.md)。

Chat API按模型类型使用上游V4.1编码，启动参数包含`deepseekv41`工具解析器和
`deepseek-v41`推理解析器。调用工具时客户端仍需传入`tools`，执行返回的工具调用并回传结果。

## 当前验收

已完成默认冷启动首次图像warmup、文本/图像短请求、6/8并发提交、8193-token跨chunk、
Radix页面命中/内部分裂/slot复用，以及target/draft Graph 1..8的回归。
CED后半段的真实attention和MoE输入为每请求尾部≤128行。
完整任务质量、跨batch数值一致性、最长上下文与复杂多模态质量仍未验收。

同一服务进程、同prompt、8193输入token、2输出token，每次清缓存并确认命中0。
两臂分别预热后执行两轮full/CED/CED/full，每臂4个无profiler样本：

| 模式 | TTFT中位数 | 输入token / TTFT |
|---|---:|---:|
| 全量prefill | 47.4789 s | 172.56 token/s |
| CED | 26.1812 s | 312.93 token/s |

实测加速比为1.81348×。资源固定为单张910B3和4×20 CPU worker；计时包含调度、
8192+1两块计算和传输，不含模型加载/repack。两臂保留CED metadata和保守Radix覆盖，
full臂含未使用tail metadata的准备成本。这是固定prompt结果，不外推通用质量或吞吐。
临时同进程切换、路由回读、profiling hook和失败转储已从正式代码移除。

## 验证入口

局部测试不加载整模型：

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
ASCEND_RT_VISIBLE_DEVICES=5 MOE_DSV41_910B=1 MOE_DSV41_TEST_NPU=1 \
  deepseek_v4_1_kernels/.venv/bin/python moe_ascend_npu/tests/test_dsv41_prefill.py
```

对已经运行的服务做HTTP回归：

```bash
deepseek_v4_1_kernels/.venv/bin/python moe_ascend_npu/tests/test_dsv41_prefill.py \
  --server-url http://127.0.0.1:31086 \
  --report deepseek_v4_1_kernels/runs/ced-http.json
```

检查关闭CED的服务时加`--server-policy baseline`。HTTP入口自身不启动或重启server。
算法与缓存限制见 [Prefill设计](design/deepseek_v41_prefill_optimizations.md)。
