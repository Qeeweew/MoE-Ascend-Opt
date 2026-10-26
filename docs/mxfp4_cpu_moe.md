# MXFP4 × INT8 CPU MoE

实现位于 `Int8-gemm/mxfp4_moe*`，集成入口为
`moe_ascend_npu/moe_ascend_npu/patches/mxfp4_offload.py`。
目标为 DeepSeek V4.1 的 E2M1/E8M0 routed experts，包含三个投影、
SwiGLU、路由 gather/scatter、NUMA 切分、模型 TP 和 NPU Graph 异步桥接。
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
scale 补偿为 `2^(raw_E8M0-128)`。加载时将此二次幂精确存成 BF16 位模式，
每个权重元素占 `0.5 + 2/32 = 0.5625` 字节；没有 INT8 权重副本。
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
SGLang 返回原输入 dtype 的 rank partial，沿用模型的归并与 shared expert 路径。

## 大小 batch 调度

调度依据每个专家实际收到的路由行数，不给 batch 设置上限：

- 每个专家不超过 4 行时，gate/up 按 32 输出列分任务，分散到 NUMA 本地 worker，
  流式读取压缩权重。MR=1/2 的激活布局不存空 lane。
- 行数较多时按 32 行、64 列分任务；底层使用 MR=8 的 GEMM tile，
  同一组权重在寄存器中解码一次供多行使用。
- 输入量化、专家 gather 和较大输出的跨 NUMA 归并均并行进行。
  每个节点持有自己的中间维切片与输出 partial，归并顺序固定。
- 默认整机预算为 4 个 NUMA 节点、每节点 20 个计算 worker，大小 batch 相同；
  显式 `nodes` / `threads_per_node` 可覆盖默认设置。
  `NANOVLLM_TP_THREADS_PER_NODE` 可进一步限制共享线程池大小。

scratch 按调用线程复用，多个模型层共享线程池；权重在目标 NUMA 节点 first-touch。
内存复杂度包含量化输入、路由后的 INT8 激活及每节点 `[M,H]` FP32 输出，
没有逐层长期保留的大型临时激活。

## 模型 TP 与 NUMA

模型 TP 沿 intermediate 维切分：w1/w3 分行、w2 分 K。
每个 rank 的 intermediate 必须能被 32 整除。
checkpoint loader 接受完整矩阵或已分片矩阵，scale 始终按原始字节处理。
模型 TP 与内部 NUMA 切分是两层不同的划分；NUMA 切片也保持 32 对齐。

默认从节点 0..3 中分配资源（机器节点不足时使用实际数量），rank r 使用其中的
`r, r+TP, ...`。TP=1 使用 4 节点 × 20 worker；TP=2 每 rank 使用
2 节点 × 20 worker；TP=4 每 rank 使用 1 节点 × 20 worker。
TP=8 时每节点容纳两个 rank，每 rank 使用 10 worker，维持总计 80 个计算线程。
显式指定 `nodes` 时由调用方管理各 rank 的节点放置，默认每个所选节点 20 worker；
显式 `threads_per_node` 则直接指定每 rank、每节点的计算线程数。
多主机部署由调用方传入符合本地拓扑的节点列表。

CPU kernel 返回 FP32 rank partial，不包含 collective。
SGLang 层沿用原来的 TP collective，避免重复 all-reduce。
目前为 EP=1、A2A backend `none`；shared experts 保持原生独立计算，
禁止将其他精度的 shared 权重拼进此 MXFP4 kernel。
此功能是全层 CPU 卸载，不扩展动态 expert cache 的 TP 支持范围。

## NPU Graph

`MXFP4MoEContext` 持有固定地址的 pinned 输入、路由、输出缓冲及 CPU handle。
算子依次入队 D2H、CANN 阻塞 host callback、H2D，正常执行无需 device synchronize。
每个 device/stream/shape/dtype 复用 context，Graph replay 复用地址。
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
`--enable-moe-offload --moe-offload-quant-type mxfp4`；TP 仍使用 SGLang 的
`--tp-size`。保留 NPU Graph 开启。checkpoint 的 FP4 expert 配置也会被自动识别。
与 `--enable-moe-expert-cache` 互斥。

独立 CPU 调用：

```python
import torch
import torch_npu
import nanovllm_ext

# global I=2304；rank-local 矩阵形状为 w1/w3[I/TP,H/2]、w2[H,I/TP/2]。
moe = torch.classes.nanovllm.MXFP4MoE(
    384, 5120, 2304, tp_rank, tp_size, [], 0, 10.0, True)
for e in range(384):
    moe.load_expert(e, w1[e], s1[e], w3[e], s3[e], w2[e], s2[e])
partial = moe.forward(x_cpu, ids_int32_cpu, routing_fp32_cpu)
# 调用方对 partial 做模型 TP sum，之后按需要转换输出 dtype。
```

权重与 scale 接受连续 CPU uint8/int8 原始字节矩阵。
CPU 激活接受 FP32/BF16/FP16；NPU 桥接同样支持这三种输入 dtype。
路由系数应已完成 top-k 归一化及 routed_scaling_factor，kernel 不重复缩放。

## 验证

```bash
# 无 NPU 依赖的独立扩展：参考、NUMA、进程 TP。
MAX_JOBS=2 NANOVLLM_TP_THREADS_PER_NODE=2 \
  python Int8-gemm/test/test_mxfp4_moe.py --distributed

# 完整扩展可通过 --library /path/to/nanovllm_ext.so 选择。
# 已安装时，可传入 Python 中 nanovllm_ext.__file__ 对应的路径。
PYTHONPATH="$PWD/moe_ascend_npu:$PWD/Int8-gemm/test" \
  NANOVLLM_TP_THREADS_PER_NODE=2 python Int8-gemm/test/test_mxfp4_sglang.py --library "$LIBRARY"
NANOVLLM_TP_THREADS_PER_NODE=2 torchrun --standalone --nproc-per-node=2 \
  Int8-gemm/test/test_mxfp4_moe_npu.py --library "$LIBRARY"
NANOVLLM_TP_THREADS_PER_NODE=2 python Int8-gemm/test/test_mxfp4_moe_checkpoint.py \
  /mnt/models/DeepSeek-V4.1-Flash-1017 --library "$LIBRARY"
bash Int8-gemm/test/run_mxfp4.sh
PYTHONPATH="$PWD/moe_ascend_npu" bash moe_ascend_npu/tests/run_all.sh
```

独立参考使用 FP64 解码/矩阵乘法，明确模拟 INT8 group-32、BF16 handoff、
clamp 和路由加权。覆盖空 M、1/2/4/7/8/17/64/257/2051 行、TP=1/2/4/8、
跨 3 NUMA 节点、Gloo 双进程 TP，以及非法和重复路由。
真实权重测试使用 layer 0 的三个完整专家、M=1/8/33、TP=1/2/4/8，
相对量化参考的 relative L2 约 0.35%..0.37%。这不等于原生 FP8 路径的模型精度评估。
真实双 NPU HCCL 测试覆盖 FP16/BF16/FP32、M=1/8/33，
all-reduce 位于捕获图中，每次 replay 都更新输入与路由。
完整模型的加载、生成与任务精度评测需要另行验证。

## 性能复现

```bash
g++ -O3 -std=c++17 -march=armv8.2-a+dotprod+fp16 -pthread -I Int8-gemm \
  Int8-gemm/mxfp4_gemm.cpp Int8-gemm/mxfp4_moe.cpp \
  Int8-gemm/test/benchmark_mxfp4_moe.cpp -lnuma -o /tmp/benchmark_mxfp4_moe
/tmp/benchmark_mxfp4_moe --experts 384 --batches 1,4,128,512,2048
```

Kunpeng 920，物理 8 NUMA × 24 核，H=5120、I=2304、top-k=6。
使用合成压缩权重、均匀轮转路由和合成输入；384 专家共 7,644,119,040 字节，
每节点权重远大于 L3。记录 7 轮中位数，包含量化、三个投影、SwiGLU、
scatter 和节点归并，排除一次性 repack、D2H/H2D 与模型 TP collective。
GOPS 计数为 `6*M*topk*H*(I/TP)/seconds/1e9`。

小 batch 的有效带宽按“本次活跃专家的 packed 权重字节数 / 时间”计算；
它不是 DRAM 硬件计数器。大 batch 可能重复访问权重，不用此数推算实际内存流量。
24 专家的基准另行保留，不能将较高的专家复用率外推为 384 专家的结果。

当前默认 **4 NUMA × 20 worker，TP=1** 的实测结果（2026-10-26）：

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
[mxfp4_moe_kunpeng920.jsonl](benchmarks/mxfp4_moe_kunpeng920.jsonl)。
