# DeepSeek V4.1 / Ascend 910B 部署

目标模型为 `/mnt/models/DeepSeek-V4.1-Flash-1017`。当前使用单张 910B3，
模型 TP/EP=1，CPU 内部 NUMA TP=4、每节点20个计算worker，共80个。
通过独立补丁包接入官方 SGLang，不修改 SGLang 或 sgl-kernel-npu 源码。

## 精度与资源

- 主 attention、SWA、C1/C2 KV 为 BF16；Indexer K cache 保留 INT8。
- Engram 主机表保持 FP8/E8M0 压缩，命中行解码为 BF16。
- routed experts 在主机保持压缩 MXFP4，大行数 prefill 使用 NPU 流式 BF16；小行数和 decode/verify 使用 CPU × group-32 INT8。shared expert 独立在 NPU 使用 BF16。
- 默认 prefill chunk=32768，Radix 开启；DSpark target/draft NPU Graph 捕获 batch 1..8。
- CED 默认在启动脚本中开启；encoder replay 尚未实现，显式请求会在加载前拒绝。

DSpark 的 QLI 按 `blockIdx` 和设备上的实时 Cu/长度划分 query 块，不再生成或上传
CPU 分核表。串行 Indexer 层按压缩比例/candidate 模式复用3个计划，并直接绑定
backend 的稳定设备元数据。Target/draft 的固定形状元数据在 Graph 内生成，
图外仅更新设备输入；页表直接收集所需 request/page，避免整表跨步切片拷贝。
两个 backend 均声明无需 decode 的 CPU 长度镜像，复用上游 FutureMap 的设备中继；
CPU 保留的预留长度只用作 KV 分配上界，不作为实际 attention 长度。
静态 greedy verify 复用上游 epilogue，将接受判断、C1/C2 accepted-prefix 提交及
draft KV 注入捕获进 target Graph。采样或 grammar 不符合折叠条件时保留上游语义，
C1/C2 提交使用设备接受长度和独立小 Graph，不阻塞回读 CPU。
Padding 不提交，bonus 不计入已验证前缀；设备输入的提交错误由 compressor status 返回。
启动脚本和独立补丁均开启上游 `SGLANG_ENABLE_WAR_BARRIER`，使 schedule stream 上的
请求释放/状态清理等待 forward stream 的共享状态读取；该等待不阻塞主机线程。
上述元数据、C1/C2 与三层 draft KV 写入已通过独立更新输入 Graph 验证。
CED 入场匹配不再保留 FULL-only 命中的旧 SWA 分支边界：私有窗口在请求结束时
按完整前缀插入，避免截到已经没有 SWA 窗口的内部节点。

2026-10-28，单 NPU0、CPU NUMA TP4×20、DSpark block=5、32K chunk、Graph/CED/Radix
开启，固定短文本、greedy、`ignore_eos=true`、生成64 token，三次中值与当天已有基线对照：

| 客户端指标 | 已有基线 | 本轮 |
|---|---:|---:|
| TTFT | 648.44 ms | 519.47 ms |
| 完整请求耗时 | 3.17864 s | 2.87173 s |
| Decode 吞吐 | 24.8863 token/s | 26.6206 token/s（+6.97%） |

三次输出 token ID、16次 verify、平均接受长度4.0均与基线一致；没有重启基线服务做A/B。
40个HTTP请求通过，包括6/8并发、16个交错完成/slot复用请求、正常EOS、采样、
2048-token重复prompt，以及2176-token请求命中2048-token前缀。
缓存冷/热输出token一致，selected logprob差值小于0.02。
这仍是有限请求回归，不代表任务质量或一般跨batch数值一致性验收；本轮未重新采集完整profiling，
不能将旧trace的耗时占比当作当前版本数据。原始日志与结果保存在忽略的
`deepseek_v4_1_kernels/runs/decode_overlap_20261028/`。

同日另做128-token的DSpark关闭/开启重启对照与真实CPU MoE带宽测量，
见[decode对照](deepseek_v41_decode_performance.md)。该组4/8并发关闭DSpark约快18%/17%；
单请求两个chat的收益分别约1.02×/1.75×，不能用短重复文本的高接受率代表普通chat。

## 安装与构建

Python 环境需要已有 Torch-NPU、SGLang、CANN 9.1，以及本地 AscendFlow worktree。
Ascend C调用通过CMake构建的Torch-NPU扩展；AscendFlow算子直接使用工具链JIT和预绑定launch。
服务环境安装editable AscendFlow、xDSL和Z3，首次使用在Graph捕获外编译并缓存。

```bash
pip install -e moe_ascend_npu/
python -m moe_ascend_npu._install_pth install

# 在服务停止后构建 CPU 扩展；运行中的库不要覆盖。
cd Int8-gemm
MAX_JOBS=2 ../deepseek_v4_1_kernels/.venv/bin/python setup.py build \
  --build-base build/extension --build-lib build/lib
cd ..

# Ascend C组件离线构建；AscendFlow使用内容缓存。
python -m deepseek_v4_1_kernels.build --jobs 2
pip install --no-deps -e ./AscendFlow
pip install xdsl==0.73.0 z3-solver==4.15.4.0
```

详细组件构建见 [构建指南](../deepseek_v4_1_kernels/docs/build.md)。
AscendFlow首次准备特化时编译，随后复用内容缓存；Graph捕获前完成准备与预热。
Ascend C仍离线构建，所有动态库以不可覆盖路径发布。

## 启动

`bash scripts/serve_dsv41.sh --check-only` 可先检查库、ABI、JIT依赖与pinned memory，不加载模型。

```bash
ASCEND_RT_VISIBLE_DEVICES=0 bash scripts/serve_dsv41.sh
```

关闭 DSpark、保留普通自回归 decode 与 NPU Graph：

```bash
DSV41_ENABLE_DSPARK=0 ASCEND_RT_VISIBLE_DEVICES=0 bash scripts/serve_dsv41.sh
```

脚本默认开启32K NPU prefill、CED、Radix、DSpark 和 target/draft Graph。逻辑上下文取 checkpoint
的1048576上限，实际 KV 容量按 HBM 规划；8并发不代表可同时容纳8条最长请求。
图文预处理使用 PIL，视觉 attention 使用已验证的 `ascend_attn` 路径。

需要全量 prefill、prompt logprob 或完整 prompt hidden 时：

```bash
MOE_DSV41_NPU_PREFILL=0 DSV41_PREFILL_CHUNK_SIZE=8192 DSV41_ENABLE_CED=0 \
  ASCEND_RT_VISIBLE_DEVICES=0 bash scripts/serve_dsv41.sh
```

`DSV41_ENABLE_CED` 只接受0或1；命令行显式传入
`--enable-decoder-swa-bounded-replay` 会开启CED。直接运行 SGLang 时仍需显式传此开关。

| 配置 | 默认值 / 用法 |
|---|---|
| `DSV41_ENABLE_CED` | `1`；设`0`关闭脚本默认CED |
| `DSV41_ENABLE_DSPARK` | `1`；设`0`不传投机解码参数，使用普通decode；保留Graph |
| `DSV41_PREFILL_CHUNK_SIZE` | `32768`；也可传`--chunked-prefill-size`，启动预检使用实际覆盖值 |
| `PYTORCH_NPU_ALLOC_CONF` | `expandable_segments:True`；保留缓存分配器及显式覆盖；wo_a已消除2 GiB布局副本 |
| `DSV41_MEM_FRACTION_STATIC` | `0.60`；32K连续/跨块实测无分配重试；0.65仍有回收停顿；实际KV总容量约428万token |
| `NANOVLLM_TP_SIZE` / `NANOVLLM_TP_THREADS_PER_NODE` | `4` / `20`，CPU内部资源预算 |
| `NANOVLLM_LIBRARY_DIR` | `Int8-gemm/build/lib`，预检单字节scale及packed export接口，拒绝误加载旧库 |
| `MOE_DSV41_NPU_PREFILL` | `1`；使用NPU流式prefill，小行数和decode/verify继续CPU；设`0`回到CPU |
| `DSV41_NPU_PREFILL_MIN_TOKENS` / `DSV41_NPU_PREFILL_TILE_ROWS` | `8192` / `1024`；按实际进入MoE的行数切换 |
| `DSV41_NPU_PREFILL_TRANSFER_SLOTS` | `8`；全模型共享的压缩host/device传输槽位，最少2；两组BF16展开权重保持不变 |
| `DSV41_NPU_PREFILL_NUMA_NODE` | `auto`；按物理卡拓扑放置pinned页，可显式指定NUMA节点；不改变CPU计算worker预算 |
| `DSV41_NATIVE_DIR` | `deepseek_v4_1_kernels/build/native`，所有Ascend C算子统一加载其中的 `libdsv41_kernels.so` |
| `DSV41_PYTHON` | `deepseek_v4_1_kernels/.venv/bin/python` |
| `DSV41_MODEL_PATH` | 默认目标checkpoint目录 |
| `ASCENDFLOW_CACHE_DIR` | AscendFlow内容缓存目录，默认`~/.cache/ascendflow` |

attention 使用运行时 request/query 维度，直接读取真实 Q，不再生成 token 桶或 Q staging。
启动脚本检查Ascend C/CPU库与JIT依赖。

NPU 流式 prefill 已通过32K chunk、32769-token跨块、冷/热前缀缓存、文本/图像和
6/8并发提交的23项HTTP回归。当前32K验收使用CED；encoder replay仍未实现。
CPU prefill的参考启动配置为：

```bash
MOE_DSV41_NPU_PREFILL=0 ASCEND_RT_VISIBLE_DEVICES=0 bash scripts/serve_dsv41.sh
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

已完成默认冷启动首次图像warmup、文本/图像短请求、6/8并发提交、32769-token跨chunk、
Radix页面命中/内部分裂/slot复用，以及target/draft Graph 1..8的回归。
CED后半段的真实attention和MoE输入为每请求尾部≤128行。
完整任务质量、跨batch数值一致性、最长上下文与复杂多模态质量仍未验收。

2026-10-27，同一服务进程、同一份32768-token技术文本，chunk=32768、CED开启，
单张物理NPU0（910B3）、pinned NUMA6、CPU NUMA TP4×20共80计算worker。
两臂分别预热一次后，按CPU/NPU/NPU/CPU/CPU/NPU顺序各测3次，无profiler；
每次清缓存并确认命中0。只有routed MoE执行位置变化，KV和Graph配置一致。

| routed MoE路径 | TTFT中位数 | 输入token / TTFT |
|---|---:|---:|
| CPU MXFP4 × INT8 | 102.6138 s | 319.33 token/s |
| NPU流式MXFP4 → BF16 | 38.8543 s | 843.36 token/s |

实测加速2.64099×，TTFT降低62.14%。CPU三个样本为103.29/102.44/102.61 s，
NPU为37.20/38.85/39.95 s。每次完整prefill的前21个MoE层实际进入32768行计算，
CED晚层仍计算≤128行。所有性能请求均正确回答固定算术问题，selected logprob有限。
该结果仅代表这份固定prompt，不外推完整任务质量或其他路由分布。
计时包含调度、attention、CPU逐专家压缩重排、H2D、FP4解码、GEMM、规约及首token生成，
不含启动时模型加载/首次权重repack。CPU激活INT8与NPU BF16路径不要求逐位等价。

2026-10-28，新统一Cube/AIV mHC及裁剪后的CED metadata接入后，同进程仅切换wo_a做A/B，
32K TTFT中位数17.731→16.174 s，吞吐提升9.6%，allocated峰值减少2 GiB。
0.65配置的纯优化路径连续请求仍各有1次allocator重试，TTFT中位数16.020 s。
随后另启动一次0.60配置复测：连续三次TTFT为14.182/14.270/14.359 s，
中位数约2296 token/s；相对0.65稳态吞吐提升12.3%，该比较来自两个进程。
warmup、连续请求、32769-token跨块及跨块后32K共6次均无allocator重试或OOM，输出token一致。

启动脚本因此默认使用静态比例0.60和expandable segments，保留target/draft Graph。
本机实际KV总容量从5378816降到4279808（约20.4%），chunk32768和context上限1048576保持不变。
测试条件、数值边界和原始记录见[NPU prefill](../deepseek_v4_1_kernels/docs/mxfp4_prefill.md)。
临时同进程A/B hook与原始报告仅存于忽略的`runs/`，不进入正式forward。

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
  --server-url http://127.0.0.1:31086 --chunked-prefill-size 32768 \
  --report deepseek_v4_1_kernels/runs/ced-http.json
```

检查关闭CED的服务时加`--server-policy baseline`。HTTP入口自身不启动或重启server。
算法与缓存限制见 [Prefill设计](design/deepseek_v41_prefill_optimizations.md)。
