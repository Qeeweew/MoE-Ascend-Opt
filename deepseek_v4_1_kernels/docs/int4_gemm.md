# INT4 group32 × FP16 GEMM

独立 AscendFlow 算子，面向 910B；尚未接入 INT4 模型。
调用入口为 `ops.int4.Int4Gemm`，DSL 在 `ascendflow_ops/int4.py`。
复用 `ascendflow_ops/mxfp4.py` 的 panel、双 AIV、workspace 和 Cube 流水。
对应 grouped 算子和权重读取带宽见 [INT4 grouped GEMM](int4_grouped_gemm.md)。

## 数值和存储合同

`C[M,N] = A[M,K] @ half(q[N,K] * S[N,K/32]).T`。
A/C 为 FP16；q 是二补码 signed INT4，范围 −8…7，无 zero point；每 32 个 K
元素共用一个 FP16 scale。反量化先舍入到 FP16，Cube 以 FP32 累加，最终输出 FP16。
scale 必须有限、非负且不超过 8188，保证 −8×S 不溢出；允许零和次正规 scale。

启动输入 `codes` 为 uint8 `[N,K/2]`，同一字节低 nibble 对应较小的 K；
`scales` 为 FP16 `[N,K/32]`。`pack_int4_group32` 只使用 panel 大小的解包临时量，
最终权重持续以 4 bit 保存。运行时不做权重 repack、dtype 转换或完整权重展开。

输出 P 为一维 INT32 words；S 为一维 FP16，物理布局与 MXFP4 v2 的 P/S2 一致。
令 PK 为 panel K、b 为 N block 起点、w 为 block 宽度、k 为 panel 内 K、n 为块内 N：

```text
P word = (panel*N+b)*(PK/8) + k*(w/8) + n//8; nibble shift = 4*(n%8)
S      = (panel*N+b)*(PK/32) + (k//32)*w + n
```

INT4 的 P 存实际整数，S 存实际 scale；MXFP4 的 P 存非线性 E2M1 rank，S2 存 S/2。
布局一致不代表相同字节解码出的权重相同。INT4 仅执行 `cast_packed → mul`，省去
MXFP4 的 FP16/I16 bitcast、And/SubRelu/Add 和对应的 UB scratch、mask、threshold。
从真实 MXFP4 checkpoint 转成 INT4 需要重新量化并另行验收模型质量。

K 必须包含完整 group32 panel，PK 为 32…512 的 32 倍数；N 必须包含完整
64/128 列打包块和选定 BN。BM、BN、CK 和 MICRO_K 服从 Cube/UB 的真实容量约束。
M 动态，包括零，无硬编码 batch 上限。当前不支持 K/N padding 或 affine zero point。

## 调用

```python
from deepseek_v4_1_kernels.ops import Int4Gemm, pack_int4_group32

op = Int4Gemm(k=5120, n=4608, block_m=16, decode_slots=1, micro_k=64)
p_cpu, s_cpu = pack_int4_group32(
    codes, scales,
    panel_k=op.params["PANEL_K"],
    block_n=min(op.params["BN"], 128),
)
p, s = torch.from_numpy(p_cpu).npu(), torch.from_numpy(s_cpu).npu()
invoke = op.bind(x, p, s, out=out)
invoke()  # 同一 stream 预热 workspace 后再捕获 Graph
```

JIT 通过 `ASCENDFLOW_CACHE_DIR` 指定独立构建目录，使用内容身份和不可覆盖库路径。
热循环预绑定，Graph 捕获前预热；Graph 调用方持有 tensor、runtime 和 workspace 生命周期。
大 M 可选择 `block_m=128/256`，不会改变接口的 M 范围。离线验收可使用
`builders.ascendflow.build_operator("int4_gemm", output, **params)`，模型路径仍使用 JIT。

## 独立验证与 profiling

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=7 ASCEND_DEVICE_ID=0
export ASCENDFLOW_CACHE_DIR="$PWD/deepseek_v4_1_kernels/build/af/int4-g32"
export OPENBLAS_NUM_THREADS=4
PY=deepseek_v4_1_kernels/.venv/bin/python

$PY -m deepseek_v4_1_kernels.tests.operators.test_int4_gemm \
  --physical 7 --output runs/int4-g32/qualification

msprof op --application="$PY -m deepseek_v4_1_kernels.benchmarks.int4_gemm \
  --physical 7 --k 5120 --n 4608 --samples 5 --output runs/int4-g32/workload" \
  --output=runs/int4-g32/profile --aic-metrics=BasicInfo \
  --kernel-name='*4_gemm*' --launch-count=50 --warm-up=0 --replay-mode=kernel

$PY -m deepseek_v4_1_kernels.benchmarks.int4_gemm \
  --output runs/int4-g32/workload --profile runs/int4-g32/profile
```

进一步对 M6 使用 `--rows 6 --samples 3`，并将 `--aic-metrics=Default`、
`--launch-count=6`，采集 Vector、MTE、Cube、L2 和 UB 冲突计数。原始表、
库 hash、JIT 编译身份和分析 JSON 保留在本地忽略的 `runs/int4-g32/`。

对照使用相同 P/S 字节、相同设备地址和相同分块，两种数学结果分别对独立
FP64 参考检查；只衡量格式解码成本，不衡量重新量化的误差或任务质量。
每个应用调用前写入并同步 512 MiB eviction buffer；msprof 的 replay/snapshot
仍可能影响 cache。使用 device task 时长，不使用 event/stream 区间。
`payload_bytes / task_us` 是有效压缩参数吞吐，不能称为实际 HBM 带宽；
workspace、A/C、重复 M tile 读取和 L2 命中须结合 PMU 单独分析。

## 910B3 实测（2026-11-02）

物理 NPU7，20 AIC/40 AIV，CANN 9.1.0，AscendFlow `3c70b8b`，未改编译器。
BasicInfo 每个点/格式 5 次调用，交替顺序，表中为设备 task 中位数；
全量 130 次 BasicInfo 调用均通过各自的数值参考。小 M 使用 PK256/BN256/CK64、
MICRO_K64/单解码槽，前两组 BM16，8192² 为 BM32。M128/512 使用
BM128/BN128/CK128、MICRO_K128/单解码槽。两格式所有参数一致。
每次性能调用最多抽3行作数值检查；完整资格由独立operator测试承担。

| K / N | M | MXFP4 μs | INT4 μs | 加速比 | INT4 有效参数 GB/s |
|---|---:|---:|---:|---:|---:|
| 5120 / 4608 | 1 | 43.04 | 33.82 | 1.273× | 392.4 |
| 5120 / 4608 | 6 | 43.90 | 34.60 | 1.269× | 383.6 |
| 5120 / 4608 | 32 | 75.66 | 56.40 | 1.341× | 235.3 |
| 5120 / 4608 | 128 | 51.68 | 52.06 | 0.993× | 254.9 |
| 5120 / 4608 | 512 | 192.24 | 190.78 | 1.008× | 69.6 |
| 2304 / 5120 | 1 | 23.50 | 19.74 | 1.190× | 336.1 |
| 2304 / 5120 | 6 | 23.38 | 20.14 | 1.161× | 329.5 |
| 2304 / 5120 | 32 | 38.66 | 30.70 | 1.259× | 216.1 |
| 2304 / 5120 | 128 | 29.82 | 29.52 | 1.010× | 224.8 |
| 2304 / 5120 | 512 | 94.38 | 93.60 | 1.008× | 70.9 |
| 8192 / 8192 | 1 | 114.18 | 93.32 | 1.224× | 404.5 |
| 8192 / 8192 | 6 | 114.74 | 92.70 | 1.238× | 407.2 |
| 8192 / 8192 | 32 | 114.34 | 92.58 | 1.235× | 407.7 |

M32/BM16 重读两次压缩权重；有效参数吞吐仍按唯一权重量计，因此不能直接
用这一列比较不同 BM 的真实流量。大 M 这组相同分块下差异约 1%，不支持
“全 batch 都有明显收益”的结论。以上是独立 GEMM，不包括完整 MoE 或模型链路。

M6/K5120/N4608 另采集 Default PMU，每格式 3 次。以下为每次取最忙 core 的值，
再对 3 次取中位数；不同流水计数重叠，不相加作总时长：

| PMU | MXFP4 | INT4 |
|---|---:|---:|
| AIV Vector 活跃时间 | 21.362 μs | 10.704 μs |
| AIC Cube 活跃时间 | 4.756 μs | 4.756 μs |
| AIC MTE2 活跃时间 | 23.713 μs | 23.273 μs |
| AIV MTE3 活跃时间 | 12.591 μs | 15.116 μs |

两者 AIV 读取的加权 L2 命中率约 0.077%，AIC 约 99.872%（按 hit/miss
计数汇总，避免空闲 core 的 100% 比率污染均值）。解码简化使 Vector 时间约减半，
总 task 只加速约 1.27×：FP16 workspace 写回、Cube 导入和等待仍在关键路径。
每次读取 13.27 MB 压缩参数，另发布约 47.19 MB FP16 panel；后者主要由 L2
服务。Memory 表的 `main_memory` 指标包含 GM/L2 流量，不能全部认作 HBM 流量。
这些计数尚不能证明 HBM 已饱和；进一步优化应检查 panel 传递/导入与流水重叠。

原始证据：`runs/int4-g32/{up-basic-v5,down-basic,square-basic}-workload/profile.json`、
对应的 `*-profile/` CSV，以及 `up-default-workload/profile.json`。每次调用记录
实际参数、`.so` 路径和 SHA256，JIT 目录保留 DSL/IR/ASC 与 CANN 编译选项。

## 原 plain MXFP4 的编译限制

未修改的当前 plain 入口在 K5120/N4608/BM16/BN256 下也会失败，报
`new notification arithmetic may overflow int64`。诊断表达式为
`ceildiv(max(0,16*(M//16)),16)*18`，即有效域中的 `(M//16)*18`。
kernel 入口的常量初始化跨越 full/tail 分支使用，生成同步 guard 时需要重建
此表达式；当前作用域无法证明它对动态 int64 M 都不溢出。它不是某个小 M
输入的运行时溢出，也不说明之前的 grouped 入口不可用。

同一份未修改源文件、同一编译器，以旧的 K8192/N8192/BM32/BN256/
CK64/MICRO_K64/单槽配置重新编译通过。该配置的 N tile 数为32，
对应 `(M//32)*32 <= M`，与本轮 BM16/N tile18 的范围不同。
所以已确认这是入口/配置触发的通知范围限制，不能归因于编译器版本回退。
构建记录为 `build/tests/int4-mxfp4-original-old-config/build-result.json`。

当前修正将 plain mask/threshold 初始化移到每个有工作 tile 的路径内，
保留原来的 decode、分块、同步生成规则和 compiler 检查。没有增加 batch 上限，
没有改编译器；grouped 默认初始化位置保持原有行为。
最小复现保留在 `runs/int4-g32/mxfp4_original.py`，固定参数为
`K=5120,N=4608,BM=16,BN=256,CK=64,MICRO_K=32,DECODE_SLOTS=2`，
通过通用 `python -m ascendflow --input ... --entry mxfp4_gemm` 编译即可复现。
原始报错与失败表达式分别见 `mxfp4-original-repro.log` 和
`build/tests/int4-mxfp4-diagnostic-v2/build.log`。

本轮资格：INT4 单槽配置 54 项、TP8原生尺寸 36 项；MXFP4 plain 54 项、
grouped small/large 各15项，均包含 eager 和更新输入的 Graph，全部通过。
INT4 相对 L2 误差最大约 `2.36e-5`；大问题最多抽17行、小问题检查完整输出，
所有输出canary均完整检查。相关CPU/包边界49项及Ruff检查通过。
原始记录为 `runs/int4-g32/qualification-{final,tp8,mxfp4-plain,grouped-small,grouped-large}/`。
