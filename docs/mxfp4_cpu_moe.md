# MXFP4 × INT8 CPU MoE

实现位于 `Int8-gemm/mxfp4_moe*`，集成入口为
`moe_ascend_npu/moe_ascend_npu/patches/mxfp4_offload.py`。
目标为 DeepSeek V4.1 的 E2M1/E8M0 routed experts，包含三个投影、
SwiGLU、路由 gather/scatter、NUMA 切分、CPU 内部 NUMA TP 和 NPU Graph 异步桥接。
SGLang 与 sgl-kernel-npu 源码保持原样。

## 计算与存储

1. 对输入 token 的每 32 项做对称 INT8 量化，scale 为 FP32 `amax / 127`。
   同一输入只量化一次，再按专家收集已经量化的数据。
2. 按专家计算 gate/up 两个 GEMM。权重始终以压缩 4 bit 存储；
   NEON TBL 只在寄存器中将 nibble 解码为 INT8，再执行 SDOT。
3. BF16 模式下对 gate/up 结果做 BF16 舍入。gate 只设上限 10，
   up 限制为 `[-10,10]`，计算 `SiLU(gate) * up`，再做 BF16 舍入。
   clamp 值可配置；非正值关闭 clamp。
4. 激活函数的结果直接按组 32 量化并写入下一次 GEMM 的布局，
   省去完整的 FP32 中间激活和额外打包过程。
5. 计算 down GEMM，乘最终路由系数，累加至 FP32 输出。
   输出列由独立任务持有，无浮点原子、无 `[M,topk,H]` 输出暂存。

FP4 查表使用放大两倍的精确编码
`[0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12]`，
scale 补偿为 `2^(raw_E8M0-128)`。加载时将 E8M0 无损重编码为单字节
`ROR8((E+22) mod 256, 1)`。优化路径以 `TBL` + `BIF` 直接构造 FP32 累加器
偏置，普通路径在寄存器中逆变换后构造 FP32 scale；不保存 BF16 scale 副本。
每个权重元素占 `0.5 + 1/32 = 0.53125` 字节；没有 INT8 权重副本。
原始 checkpoint 参数在完成 repack 后释放。当前支持启动加载，不支持在线热重载。

GEMM 使用带偏置的整数累加器：令 `e = raw_E8M0-128`，
`T = 1.5 * 2^(e+23)`，以 T 的 FP32 位模式初始化 SDOT 的 INT32 累加器。
每组整数点积 D 满足 `abs(D) <= 48768`，所以
`bitcast_float(bitcast_int(T) + D) - T = D * 2^e` 精确成立。
随后只需用激活 scale 做 FMA，减少分组整数转浮点与乘法的指令。
raw E8M0 在 `[2,232]` 之外自动使用普通 kernel；255 拒绝加载。
当前 checkpoint 全部 47,232 个专家矩阵的 raw scale 为 111..127，均走优化路径。
不同浮点累加顺序可能改变最后几位，并影响 BF16 舍入临界点。

这是 group-32 INT8 激活的 CPU 数值路径，并非原生 FP8 激活路径的逐位仿真。
BF16 handoff 可关闭，此时中间结果保留 FP32 后量化。
CPU 先完成全部 NUMA 分片的规约，SGLang 再转换为输入 dtype；shared expert 保持原生独立计算。

## 大小 batch 调度

调度依据每个专家实际收到的路由行数，不给 batch 设置上限：

- 每个专家不超过 4 行时，gate/up 按 32 输出列分任务，分散到 NUMA 本地 worker，
  流式读取压缩权重。MR=1/2 的激活布局不存空 lane。
- 行数较多时按 32 行、64 列分任务。底层将 MR=1..8 全部编译为模板特化，
  每次选用最多 8 行，尾部 5/6/7 行直接使用对应 kernel。
  MR=1..4 使用 NR=8，MR=5..8 使用 NR=4，以适应 32 个 NEON 寄存器；
  同一组权重在寄存器中解码一次供当前 tile 的全部行使用。
- gate/up 的 tile 行数或列宽不一致时，任务交错分给 worker，避免高复用专家集中在
  少数 worker 上；均匀 tile 保持连续分配与流式读取。
- 不超过 8 行的输入量化直接在调用线程完成，避免为少量行唤醒和等待 NUMA worker；
  更多行的输入量化、专家 gather 和较大输出的跨 NUMA 归并仍并行进行。
  每个节点持有自己的中间维切片与输出 partial，归并顺序固定。
- 默认整机预算为 4 个 NUMA 节点、每节点 20 个计算 worker，大小 batch 相同；
  显式 `nodes` / `threads_per_node` 可覆盖默认设置。
  `NANOVLLM_TP_THREADS_PER_NODE` 可进一步限制共享线程池大小。

scratch 按调用线程复用，多个模型层共享线程池；权重在目标 NUMA 节点 first-touch。
内存复杂度包含量化输入、路由后的 INT8 激活及每节点 `[M,H]` FP32 输出，
没有逐层长期保留的大型临时激活。

## DSpark 的 6 token 与专家重合

按一次 6 个 token、每 token top-k=6 考虑，一共 36 条 token-expert 路由。
实现先按 expert ID 聚合路由，为每个专家收集所有相关 token 行，再执行该专家的 GEMM。
因此跨 token 的重复专家可以复用权重加载和寄存器解码；每行激活与路由系数仍分别计算，
输出按原 token/slot scatter。若同一 token 的多个 slot 重复同一专家，当前保证所有贡献
正确累加，但不合并这些 slot 的系数以减少重复计算。

MR=1..8 模板覆盖专家实际收到的 1..8 行。6 行直接使用 MR=6，
不再经过 `4+2` 两个 tile；超过 8 行时继续按 8 行迭代。
MR=5/6 的第二块激活只读取 1/2 行的紧凑存储，MR=7 的存储有一个 padding lane，
该 lane 不参与计算或输出。权重始终为 4 bit，输入存储格式保持不变。
反汇编确认 MR=5..8 的快速/回退版本均无 K 循环栈读写，
每组 NR=4 权重的 8 条 TBL 供当前全部 MR 行共享。

NR=4/8 的压缩权重预取距离为 2 KiB。NR=4 虽然只使用每个 32-byte step 的一半，
但仍访问每个 128-byte group 的两条 cache line，两条均提前预取。
这不改变压缩权重格式、解码、量化或累加顺序，也没有增加权重暂存区。

单进程 CPU、内部 TP=4、4 NUMA × 20 worker，H=5120、I=2304、384 专家、top-k=6。
用可控合成路由让所有 token 共享同一组 6 个专家，并逐次轮转到全部 384 个专家，
避免把整个测试变成仅有 6 个专家的热数据基准。它不代表真实 DSpark 路由分布。
改动前后按 A-B-B-A 顺序执行；每次取 7 轮中位数，下表为两个同版本运行结果的均值：

| token 行数 / 专家行数 | 改动前 ms | MR=1..8 模板版 ms | 比值 |
|---:|---:|---:|---:|
| 5 | 1.208 | 1.158 | 1.044× |
| 6 | 1.332 | 1.263 | 1.054× |
| 7 | 1.429 | 1.347 | 1.061× |
| 8 | 1.467 | 1.450 | 1.011× |

这是完整 CPU MoE 时间，包含量化、路由与 NUMA 归并；排除一次性 repack、
NPU 传输。M=1..4 也有约 2%..6% 的变化，
因此以上完整实现的差异不能全部归因于新增 MR 特化。

基准新增 `--route-pool` 控制跨 token 专家重合，且每个 token 内的 top-k 保持互异；
`--split-tokens 1` 将同一批输入逐 token 分别调用 CPU MoE，便于比较聚合收益：

```bash
/tmp/benchmark_mxfp4_moe --experts 384 --batches 6 --route-pool 6
/tmp/benchmark_mxfp4_moe --experts 384 --batches 6 --route-pool 6 --split-tokens 1
```

M=6 时 route-pool 36/18/12/9/6 分别产生每专家 1/2/3/4/6 行。
正确性测试用不同 token 输入和不同路由系数，对照独立 FP64 参考，同时验证逐 token 计算。
原始数据含新增模板前的重合度对照，以及 MR=1..8 的 A/B：
本地实验记录（保存在`runs/`，不随文档提交）。

## CPU 内部 TP 与 NUMA

这里的 TP 是一个进程内的 CPU 张量并行。一个 handle 持有完整专家，
按 intermediate 维将 w1/w3 分行、w2 分 K，分派到多个 NUMA 节点。
所有分片的 `[M,H]` FP32 partial 在 CPU 内按固定节点顺序求和，
返回完整结果，不使用进程组、NPU all-reduce 或 HCCL。

默认 CPU TP=4，节点为 0、1、2、3，每节点 20 个计算 worker，共 80 个。
CPU TP=1/2/8 时分别使用 1/2/8 个 NUMA 节点，每节点仍默认 20 worker。
这不是按模型 rank 分配节点；整个 CPU TP 由同一个调用完成。
节点不足时使用实际数量；显式 `nodes` 定义实际分片节点，
显式 `threads_per_node` 定义每节点线程数。

checkpoint loader 加载完整 w1/w3/w2 与原始 E8M0 字节，
CPU engine 内部一次性 repack 成 NUMA 分片。分片按 32 项 group 对齐，
group 数可不均匀，无需 intermediate 能整除 CPU TP，只需其能被 32 整除。

SGLang 集成要求层的模型 MoE TP/EP=1，以避免上游把完整 CPU 输出当成模型 rank partial
再次归并。CPU TP 的设置独立于 SGLang 的模型多卡参数。
A2A backend 使用 `none`，shared experts 保持原生独立计算。
此功能是全层 CPU 卸载，不扩展动态 expert cache 的支持范围。

## 启动时权重 repack

每个专家的 gate/up/down 在 4 个 NUMA launcher 上分配压缩目标缓冲，然后各自
复用已有的 20 个 worker 按 panel 并行重排。三个矩阵分别均分 panel，避免 gate/up
的 K 较大、down 的 K 较小造成任务失衡；不增加线程池，也不展开 INT8 权重。
只有 packed weight 的 byte/scale vector 使用不清零的分配器；worker 完整覆盖
所有 panel（包括尾部 padding），并直接完成页面 first-touch。激活 vector 仍正常初始化。
各 worker 单独返回 scale 合法性与异常，全部 join 成功后才一起发布全部 NUMA 分片。
加载失败不会替换任何旧分片，也不会让异常逃出持久 worker。

真实checkpoint的16个expert、CPU TP4、每节点20个worker对照：首次load从原串行
211.32 ms降到worker first-touch版72.13 ms；重复load分别为20.68/15.06 ms。
计时包含分配、重排、scale转换、NUMA发布和旧buffer释放，排除磁盘读取、线程池创建、
推理及NPU传输。文件缓存未清空，该局部结果不能外推整模型冷启动。

常规 GEMM 回归入口同时执行 repack 的独立逐字节参考、poison 尾部覆盖和异常恢复测试：

```bash
bash Int8-gemm/test/run_mxfp4.sh

# 选择一个已完成离线构建、未被覆盖的库，输入 I/O 单独计时。
python Int8-gemm/test/benchmark_mxfp4_repack.py \
  --library Int8-gemm/build/repack_parallel2/lib/nanovllm_ext*.so \
  --experts 16 --repeats 3 --workers 20 \
  --dump-first-expert /tmp/mxfp4-real-expert0.bin \
  --report /tmp/mxfp4-repack.json

# 对完整真实 expert 的 12 个 NUMA projection shard 验证 packed bytes。
/tmp/moe-mxfp4-gemm/test_mxfp4_repack /tmp/mxfp4-real-expert0.bin

g++ -O3 -std=c++17 -march=armv8.2-a+dotprod -pthread -I Int8-gemm \
  Int8-gemm/mxfp4_gemm.cpp Int8-gemm/test/benchmark_mxfp4_repack_phases.cpp \
  -lnuma -o /tmp/benchmark_mxfp4_repack_phases
NANOVLLM_TP_THREADS_PER_NODE=20 /tmp/benchmark_mxfp4_repack_phases \
  /tmp/mxfp4-real-expert0.bin 24 20
```

## NPU Graph

`MXFP4MoEContext` 持有固定地址的 pinned 输入、路由、输出缓冲及 CPU handle。
算子依次入队 D2H、CANN 阻塞 host callback、H2D，正常执行无需 device synchronize。
Graph context 按 device/stream/shape/top-k/dtype 保留固定地址。
eager 每个 device/stream/top-k/dtype 只保留最新行数的 context；替换前等待上次
H2D 后记录的完成事件，保证原始 CANN 回调和异步拷贝不再使用旧 pinned 地址。
不在 Graph capture/replay 中回收或替换其 context。避免按每种历史 prefill 行数
永久持有 pinned 输入/输出和 FP32 激活缓冲。
callback 完成全部 CPU 计算后，设备流才消费输出。

CPU kernel 内没有 Graph padding 上限；`expert_id=-1` 屏蔽 padding，
其他专家路由全部计算，包括系数为零的路由；允许重复专家。
有效路由的非法专家 ID、未加载专家和非有限路由系数会报错。

新版 SGLang 的 Ascend TP dispatcher 会先展开和排列 token。
本路径安装无排列的 dispatcher，把原始 token/top-k 交给 CPU kernel，
防止重复排列、路由加权和 finalize。整个补丁入口同时适配新版 runtime context、
memory-pool/Graph runner 方法名。新版拆分的 WNA16 接口保留官方实现，
旧版整体 WNA16 补丁仅在旧接口存在时启用。

## 构建与调用

```bash
pip install -e moe_ascend_npu/
pip install -e Int8-gemm/ --no-build-isolation
python -m moe_ascend_npu._install_pth install
```

在已有的 DeepSeek V4.1 SGLang 启动命令中加入
`--enable-moe-offload --moe-offload-quant-type mxfp4`。CPU 内部 TP 默认是 4，
不通过 SGLang 的多卡 `--tp-size` 设置。保留 NPU Graph 开启；checkpoint 的 FP4 expert 配置也会被自动识别。
与 `--enable-moe-expert-cache` 互斥。

独立 CPU 调用：

```python
import torch
import torch_npu
import nanovllm_ext

# 加载完整矩阵：w1/w3[I,H/2]、w2[H,I/2]；CPU engine 内部分片。
moe = torch.classes.nanovllm.MXFP4MoE(
    384, 5120, 2304, 4, [], 20, 10.0, True)
for e in range(384):
    moe.load_expert(e, w1[e], s1[e], w3[e], s3[e], w2[e], s2[e])
output = moe.forward(x_cpu, ids_int32_cpu, routing_fp32_cpu)
# output 已在 CPU 内规约完成，为完整 FP32 结果。
```

权重与 scale 接受连续 CPU uint8/int8 原始字节矩阵。
CPU 激活接受 FP32/BF16/FP16；NPU 桥接同样支持这三种输入 dtype。
路由系数应已完成 top-k 归一化及 routed_scaling_factor，kernel 不重复缩放。

## 验证

```bash
# 无 NPU 依赖的独立扩展：参考、NUMA、CPU 内部 TP。
MAX_JOBS=2 NANOVLLM_TP_THREADS_PER_NODE=2 \
  python Int8-gemm/test/test_mxfp4_moe.py

# 完整扩展可通过 --library /path/to/nanovllm_ext.so 选择。
# 已安装时，可传入 Python 中 nanovllm_ext.__file__ 对应的路径。
PYTHONPATH="$PWD/moe_ascend_npu:$PWD/Int8-gemm/test" \
  NANOVLLM_TP_THREADS_PER_NODE=2 python Int8-gemm/test/test_mxfp4_sglang.py --library "$LIBRARY"
NANOVLLM_TP_THREADS_PER_NODE=2 python \
  Int8-gemm/test/test_mxfp4_moe_npu.py --library "$LIBRARY" --cpu-tp 4
NANOVLLM_TP_THREADS_PER_NODE=2 python Int8-gemm/test/test_mxfp4_moe_checkpoint.py \
  /mnt/models/DeepSeek-V4.1-Flash-1017 --library "$LIBRARY"
bash Int8-gemm/test/run_mxfp4.sh
PYTHONPATH="$PWD/moe_ascend_npu" bash moe_ascend_npu/tests/run_all.sh
```

独立参考使用 FP64 解码/矩阵乘法，明确模拟 INT8 group-32、BF16 handoff、
clamp 和路由加权。覆盖空 M、1..17/64/257/2051 行、CPU TP=1/2/4/8、
跨 3 NUMA 节点、CPU 内规约，以及非法和重复路由。
真实权重测试使用 layer 0 的三个完整专家、M=1/5/6/7/8/33、CPU TP=1/2/4/8，
相对量化参考的 relative L2 约 0.32%..0.38%。这不等于原生 FP8 路径的模型精度评估。
单 NPU 桥接测试覆盖 FP16/BF16/FP32、M=1/5/6/7/8/33，CPU TP 在回调内规约完成；
每次 Graph replay 都更新输入与路由，设备侧不执行 TP collective。
完整模型的加载、生成与任务精度评测需要另行验证。

## 性能复现

真实服务的 CPU callback 可用 `NANOVLLM_MXFP4_PROFILE=/absolute/path/prefix`
显式开启测量，输出 `prefix.<pid>.csv`；默认关闭。每行记录实际活跃专家、有效路由、
压缩权重字节数、CPU MoE 时间、NUMA/worker 数及主机单调时钟，Graph replay 同样记录。
`experts_m1`到`experts_m8`记录恰有对应路由行数的专家数量，`experts_m9plus`记录9行及以上；
屏蔽路由不计入，重复专家 slot 仍逐项计数。直方图与CSV写入均在CPU计时之外。
字节数为每次调用中每个活跃专家的三个压缩投影各计一次，包含单字节scale；
不代表重复读取、cache miss 或实际DRAM流量。
CPU时间包含INT8量化、路由整理、专家计算、SwiGLU和CPU规约，
不含启动repack、NPU top-k、BF16输入转FP32、共享专家或D2H/H2D。
CSV写入位于CPU计时之外，仍会影响端到端墙钟；精确性能对照应说明是否开启。

使用同机流式客户端排除首token和并发请求的收尾阶段：

```bash
python scripts/benchmark_dsv41_decode.py --tokens 128 --rounds 3 \
  --concurrency 1 2 4 8 --profile-prefix /absolute/path/prefix \
  --output deepseek_v4_1_kernels/runs/decode/http.json
```

每个并发配置先预热一轮；所有请求greedy、`ignore_eos=true`，固定prompt组合。
`--chat`使用官方V4.1编码器包装用户消息，`--prompt-offset 1`从解释类prompt开始，
`--prompt-offset 2`从代码类prompt开始；裸文本短prompt与chat结果分开报告。
CPU有效权重带宽按总权重字节数除以总CPU时间计算，另报告除以decode墙钟的值。
CPU统计仅选择“最后一个请求收到首token”到“第一个请求生成结束”之间的完整callback；
profile与客户端需位于同机，使用相同单调时钟。DSpark target和draft分别统计。

```bash
g++ -O3 -std=c++17 -march=armv8.2-a+dotprod+fp16 -pthread -I Int8-gemm \
  Int8-gemm/mxfp4_gemm.cpp Int8-gemm/mxfp4_moe.cpp \
  Int8-gemm/test/benchmark_mxfp4_moe.cpp -lnuma -o /tmp/benchmark_mxfp4_moe
/tmp/benchmark_mxfp4_moe --experts 384 --batches 1,4,128,512,2048
```

`--topk`默认6，draft可显式传3。`--route-counts`指定每个活跃专家的路由行数，
总和须为`M×topk`，每行仍构造互异的top-k，并逐调用轮转到全部存储专家。
例如draft可用`--experts 128 --topk 3 --batches 5 --route-counts 5,3,2,1,1,1,1,1`。
setup中的`rss_kib`和`anon_huge_kib`在计时开始前读取，用于区分内存占用与大页实验。
当前DSpark的混合路由、预取与端到端对照见
[decode性能报告](deepseek_v41_decode_performance.md)。

Kunpeng 920，物理 8 NUMA × 24 核，H=5120、I=2304、top-k=6。
使用合成压缩权重、均匀轮转路由和合成输入；以下 2026-10-26 历史测试采用
BF16 scale，384 专家共 7,644,119,040 字节；单字节 scale 后为 7,219,445,760 字节。
每节点权重远大于 L3。历史测试记录 7 轮中位数，包含量化、三个投影、SwiGLU、
scatter 和节点归并，排除一次性 repack、D2H/H2D。
GOPS 计数为 `6*M*topk*H*I/seconds/1e9`（CPU 内部 TP 不改变完整算量）。

小 batch 的有效带宽按“本次活跃专家的 packed 权重字节数 / 时间”计算；
它不是 DRAM 硬件计数器。大 batch 可能重复访问权重，不用此数推算实际内存流量。
24 专家的基准另行保留，不能将较高的专家复用率外推为 384 专家的结果。

2026-10-27 单字节 scale 回归：保持 **4 NUMA × 20 worker、CPU TP=4**，
NUMA 节点 0..3，主线程绑 CPU 20；384 专家轮转、每 token top-k=6。
按旧/新/新/旧顺序各测 5 轮取中位数，下表再合并同版本两次中位数。
计时包含路由整理、量化、全部专家投影、激活与 CPU 规约，排除 repack 和 NPU 传输；
不是 server 端到端测试。

| token 数 | 活跃专家 | BF16 scale ms | 单字节 scale ms |
|---:|---:|---:|---:|
| 1 | 6 | 0.685 | 0.644 |
| 6 | 36 | 3.326 | 3.208 |
| 128 | 384 | 32.529 | 29.909 |
| 2048 | 384 | 209.325 | 207.269 |
| 8192 | 384 | 836.491 | 829.581 |

另测 6 token 全部共享同一组 6 专家，反序 A/B 为 1.210 → 1.217 ms，
差异约 0.6%，两版本计时区间重叠，视为基本持平。

以下是相同默认预算 **4 NUMA × 20 worker，CPU 内部 TP=4** 的历史 BF16 scale
实测结果（2026-10-26）：

| M | 活跃专家 | 完整 CPU MoE ms | TOPS |
|---:|---:|---:|---:|
| 1 | 6 | 0.672 | 0.632 |
| 2 | 12 | 1.264 | 0.672 |
| 4 | 24 | 2.339 | 0.726 |
| 8 | 48 | 4.300 | 0.790 |
| 16 | 96 | 8.051 | 0.844 |
| 32 | 192 | 16.196 | 0.839 |
| 64 | 384 | 29.219 | 0.930 |
| 128 | 384 | 31.240 | 1.740 |
| 512 | 384 | 57.869 | 3.757 |
| 2048 | 384 | 210.462 | 4.132 |

所有 batch 都确认使用 4 节点、80 个计算 worker，未设置线程池环境变量覆盖。
M=1/4 的有效权重带宽分别为 177.8/204.3 GB/s。
独立纯读取测试在同样 4 × 20 配置下测得 311.0 GB/s，二者分别约为其 57.2%/65.7%；
工作集、绑核、页面放置验证与线程数对比见
[NUMA 本地读取带宽](numa_read_bandwidth.md)。
M=2048 吞吐对应 80 核纯 SDOT 实测峰值
`80 * 166 GOPS = 13.28 TOPS` 的约 31.1%；此比值包含完整 CPU MoE 开销，
不是模型端到端 MFU。

以下为默认配置调整前的 **8 NUMA 节点**实测结果（2026-10-26），
小 batch 每节点 16 worker，大 batch 每节点 24 worker；当前默认是 4 × 20，
不能将下表作为当前默认配置的性能：

| M | 活跃专家 | 计算 worker | 完整 CPU MoE ms | TOPS |
|---:|---:|---:|---:|---:|
| 1 | 6 | 128 | 0.525 | 0.809 |
| 4 | 24 | 128 | 1.739 | 0.977 |
| 128 | 384 | 192 | 25.642 | 2.120 |
| 512 | 384 | 192 | 48.197 | 4.511 |
| 2048 | 384 | 192 | 146.408 | 5.940 |

M=1/4 对应有效权重带宽 227.6/274.8 GB/s。
M=2048 的完整 kernel 操作吞吐为 192 核纯 SDOT 实测峰值
`192 * 166 GOPS = 31.872 TOPS` 的约 18.6%；此比值包含量化与路由等开销，
不是模型端到端 MFU。单核峰值的 160 量级应使用 GOPS，约 0.16 TOPS。

另在 E=24、固定每节点 8 worker 的 A/B 中，并行化激活整理和结果归并后，
M=128 从 26.512 ms 降至 16.937 ms，M=512 从 99.728 ms 降至 65.361 ms；
小 batch 的 M=1 从 0.655 ms 至 0.647 ms。
原始各配置计时保存在
本地实验记录（保存在`runs/`，不随文档提交）。

## V4.1 有界流式加载

`MOE_DSV41_910B=1` 时默认 `MOE_DSV41_STREAM_EXPERTS=1`。正式 reader 位于
`patches/dsv41_checkpoint.py`：先读取 safetensors index，过滤 target / native MTP，
检查每个 expert 的 w1/w3/w2 weight+scale 六件完整，再按 expert 顺序使用有界
pread 输入。即使 weights/scales 分属不同 shard，也不缓存整层或整个模型的 tensor。
普通 dense/shared/vision 和 Engram 继续使用 safetensors mmap 与既有 BF16/注册内存路径。
reader 只预读下一个 expert，与当前 expert 的 NUMA repack 重叠；最多同时保留两个
expert 输入。两张 Engram 表使用有所有权的 mmap tensor，允许上游异步复制并在结束时
join，避免把约188.8 GiB表复制也强制串行化。提前关闭或读取异常均等待预读线程退出。

`MXFP4OffloadMethod.create_weights` 仅创建保留 parameter 名称与 loader 属性的空 CPU
参数。六件输入凑齐后同步调用现有 native `load_expert`，全部 NUMA worker join、成功
发布后立即释放输入；不同 expert 交错输入会报错，禁止 pending 队列无界增长。
沿用 SGLang 的 borrowed-buffer 标记强制内联消费，防止其 async loader 提交队列再次
持有整模型输入。输出仍由 4 NUMA × 20 worker first-touch，FP4 不展开为 INT8。
packed vector 使用页对齐、页独占分配，并在 worker 写入前对自己的匿名 payload 做
`MADV_DONTNEED`。这防止 malloc 复用已经由读取线程触页的输入内存；不清零输出、
不丢弃其他分配或文件缓存。既有 repack 测试用 mincore 检查分配在写入前确实未驻留。
`MOE_DSV41_STREAM_EXPERTS=0` 保留原始流程供对照；不在运行中切换。

真实 H5120/I2304 每 expert 原始输入 18,800,640 bytes（17.93 MiB），加一个预读 expert
后的总输入上界为37,601,280 bytes（35.86 MiB），不随层数或专家数增长。
已有 checkpoint 验证入口增加 `--stream`：比较 reader 原始字节、最终
packed byte 数以及 M=1/6/33 输出逐位一致，随后仍运行独立数值参考与 CPU TP=1/2/4/8。
进程 file RSS 和 cgroup page cache 应与匿名 packed/Engram 存储分别计量，不能将 mmap
源文件页称为额外 raw 匿名权重。全模型部署和当前验收见[部署指南](deepseek_v41.md)；冷文件缓存A/B尚未执行。
