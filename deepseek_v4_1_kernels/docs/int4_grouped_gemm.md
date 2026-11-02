# INT4 / MXFP4 grouped GEMM 权重读取带宽

独立单卡 AscendFlow GMM，FP16 A/C、FP32 Cube 累加；INT4 为 signed −8…7、
FP16 group32 scale。INT4 与 MXFP4 共用 grouped 调度、路由计划和 panel 流水，
仅选择对应解码与 UB 临时区。尚未接入 INT4 模型，也未验收重新量化的任务质量。

## 接口

```python
from deepseek_v4_1_kernels.ops import Int4GroupedGemm

op = Int4GroupedGemm(
    logical_k=5120, logical_n=4608, experts=384, metadata=True,
)
invoke = op.bind(
    x, packed, scales, metadata, out=out,
    max_expert_rows=batch,
    mean_expert_rows=x.shape[0] / 384,
)
invoke()  # 在捕获 Graph 的同一 stream 上预热，再捕获 invoke
```

`x` 是按专家分组的 FP16 routed rows。P 为 INT32 `[E,K*N/8]`，scale 为
FP16 `[E,K*N/32]`：将 `pack_int4_group32` 的单专家 P/S 沿专家轴堆叠即可。
P/S 的 panel 布局与 MXFP4 v2 一致，INT4 scale 存实际 S；DSL 的兼容参数名
`S2` 不表示 INT4 scale 除以二。存储与数值合同见[plain INT4](int4_gemm.md)。

metadata 为 int64：头部 `[active_experts, valid_rows, 0, 1]`，每个有效专家后接
`[expert, begin, rows, 0]`，输出的未使用容量保持不变。`metadata=False` 时支持
device GroupList（每专家累计结束行，不含开头的0）。BM 选择使用 host 已知的
平均行数，不读取设备路由直方图。Graph 前准备好 JIT、路由计划和 workspace；
热循环预绑定，持有输入/输出、runtime 与 workspace 的生命周期。

## 带宽口径

每专家、单投影的持久权重量：

```text
code_bytes  = K*N/2
scale_bytes = (K*N/32)*2
weight_bytes = 9*K*N/16
```

同时记录两种带宽，均用十进制 GB/s 和设备 task 时长：

- 唯一权重量 `W_unique = active_experts * weight_bytes`。
- kernel 实际发出的权重读取量 `W_read = sum(ceil(rows[e]/BM)) * weight_bytes`。
- 对应带宽为 `W / task_us / 1000`。不把反量化后的 FP16 panel、A/C 或 metadata
  算成权重字节。scale 按 kernel 实际读取的 FP16 计，不按 checkpoint 的 E8M0 计。

冷读且每专家仅一个 M tile 时，两者相同。多 M tile 会重读相同权重，其中一部分
由 L2 服务，`W_read/time` 此时是含 L2 的 GM 权重读取吞吐，不能全部称为 HBM
带宽。Default PMU 的 AIV `GM_to_UB_datas(KB)` 汇总后乘1024，逐次核对
`W_read`；L2 命中率按 read hit/miss 计数加权，排除空闲 core 百分比的干扰。

## 采集条件

2026-11-02，物理 NPU7，910B3，20 AIC/40 AIV，CANN 9.1.0、AscendFlow
`3c70b8b`，未改编译器。每投影独立分配384个专家地址；值为相同的合成权重，
两格式使用同一 P/S 字节与设备地址，分别检查对应的独立 FP64 GEMM 参考。
这是格式/解码对照，不是同一模型重量化的质量对照。

每 token top-k=6，每 token 的六个专家互异；活跃专家数精确匹配，路由行数尽量
均衡。6个活跃专家表示不同 token 共享相同专家，B6/36个活跃专家表示跨 token
没有专家重合。routed 激活使用合成随机值，不包含 router/gather 的执行。
两个格式轮换调用顺序；每次应用调用前写入并同步512 MiB eviction buffer。
msprof 的 snapshot/replay 仍可能影响 cache，PMU 单独确认实际读取行为。

BasicInfo 覆盖 B1/6/32/128/512，每 B 的6个/最多活跃专家边界，每点/格式5次，
四个投影共360个数值检查通过的 task。时长取 task 中位数，不使用 event/stream
区间。每次性能调用抽最多7行作参考检查；完整资格由独立 operator 测试承担。
计时包含权重读取、反量化、workspace、Cube 与输出，排除 JIT、packing、传输、
eviction、路由计划、SwiGLU、通信。TP8 仅测单卡本地分片尺寸，没有 HCCL。

沿用 MXFP4 的 BM 策略：估计均值 `B*6/384`，不是实际热专家行数。因此本轮
所有点均为 BM16；两格式分块完全相同。

| 投影 K/N | BN | PK / STEP_K | CK | MICRO_K | 解码槽 |
|---|---:|---:|---:|---:|---:|
| 5120/4608 | 256 | 256/256 | 64 | 32 | 2 |
| 2304/5120 | 256 | 256/256 | 64 | 32 | 2 |
| TP8 5120/576 | 64 | 512/512 | 256 | 256 | 2 |
| TP8 288/5120 | 256 | 288/288 | 48 | 96 | 1 |

这与 plain 小 batch 的单解码槽配置不同，不能把 plain 的加速比例直接外推到 GMM。

## B6 冷权重读取

每专家最多6行，小于 BM16，因此每份压缩权重恰好读取一次。表中带宽包含
FP16 scale；MB 为十进制，不包含 FP16 workspace。

| K/N | 活跃专家 | 权重读取 MB | MXFP4 GB/s | INT4 GB/s |
|---|---:|---:|---:|---:|
| 5120/4608 | 6 | 79.63 | 511.0 | 535.5 |
| 2304/5120 | 6 | 39.81 | 527.2 | 534.7 |
| 5120/4608 | 36 | 477.76 | 592.9 | 596.2 |
| 2304/5120 | 36 | 238.88 | 594.1 | 589.7 |
| TP8 5120/576 | 6 | 9.95 | 239.8 | 245.2 |
| TP8 288/5120 | 6 | 4.98 | 217.7 | 229.1 |
| TP8 5120/576 | 36 | 59.72 | 286.9 | 289.0 |
| TP8 288/5120 | 36 | 29.86 | 389.9 | 461.2 |

全宽 GMM 的收益小于 plain，36个活跃专家时基本没有改善。TP8 down 在36个活跃
专家时约1.18×，192个活跃专家时约1.20×；TP8 up 的变化约1%。

## 两次 GMM 的权重带宽

以下将 up/down 的权重量相加，除以两个独立 task 的中位时长之和；不包含激活，
也不是完整 MoE 或模型延迟。唯一 MB 是持久权重大小，读取 MB 包含 M tile 重读。
表中 GB/s 对应读取 MB，含 L2 服务的重读。

TP1：每专家 up+down 共19.90656 MB。

| B | 活跃专家 | 唯一 MB | 读取 MB | MXFP4 GB/s | INT4 GB/s | 加速比 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 6 | 119.44 | 119.44 | 515.3 | 535.0 | 1.038× |
| 6 | 6 | 119.44 | 119.44 | 516.3 | 535.2 | 1.037× |
| 6 | 36 | 716.64 | 716.64 | 593.3 | 594.0 | 1.001× |
| 32 | 6 | 119.44 | 238.88 | 571.5 | 585.2 | 1.024× |
| 32 | 192 | 3822.06 | 3822.06 | 607.3 | 604.8 | 0.996× |
| 128 | 6 | 119.44 | 955.51 | 596.0 | 620.2 | 1.041× |
| 128 | 384 | 7644.12 | 7644.12 | 606.3 | 603.3 | 0.995× |
| 512 | 6 | 119.44 | 3822.06 | 608.8 | 627.5 | 1.031× |
| 512 | 384 | 7644.12 | 7644.12 | 606.0 | 602.7 | 0.995× |

TP8 本地尺寸：每专家 up+down 共2.48832 MB。

| B | 活跃专家 | 唯一 MB | 读取 MB | MXFP4 GB/s | INT4 GB/s | 加速比 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 6 | 14.93 | 14.93 | 237.3 | 245.0 | 1.032× |
| 6 | 6 | 14.93 | 14.93 | 232.0 | 239.6 | 1.033× |
| 6 | 36 | 89.58 | 89.58 | 314.6 | 330.1 | 1.049× |
| 32 | 6 | 14.93 | 29.86 | 266.3 | 273.0 | 1.025× |
| 32 | 192 | 477.76 | 477.76 | 335.1 | 352.6 | 1.052× |
| 128 | 6 | 14.93 | 119.44 | 316.4 | 314.9 | 0.995× |
| 128 | 384 | 955.51 | 955.51 | 337.9 | 353.2 | 1.045× |
| 512 | 6 | 14.93 | 477.76 | 333.4 | 332.2 | 0.996× |
| 512 | 384 | 955.51 | 955.51 | 336.8 | 351.8 | 1.044× |

## PMU 核对与限制

上投影 K5120/N4608，B6，6/36个活跃专家，每格式另采3次 Default。两格式的
AIV GM→UB 读取字节均逐次精确等于79,626,240 / 477,757,440字节；加权 L2
读命中率约0.053% / 0.037%，说明这两组是冷权重读取。

下表每次取最忙 core、再对3次取中位数，单位 μs。不同流水的时间重叠，不能
相加成 task 时长；Default 的 task 时间与 BasicInfo 分开保存，性能表只用 BasicInfo。

| 活跃专家 | 格式 | AIV Vector | AIV MTE3 | AIC MTE2 | AIC Cube |
|---|---|---:|---:|---:|---:|
| 6 | MXFP4 | 136.36 | 87.34 | 116.36 | 28.53 |
| 6 | INT4 | 60.77 | 101.76 | 114.56 | 28.53 |
| 36 | MXFP4 | 749.15 | 510.72 | 659.54 | 156.93 |
| 36 | INT4 | 334.06 | 570.88 | 640.12 | 156.89 |

INT4 将 Vector 活跃时间减半以上，但 panel 写回、Cube 导入和同步等待仍限制
总时长。每个完整 M tile 还要写入并读取 `2*K*N` 字节的 FP16 workspace，
不能把这些流量记作“权重显存读取”。现有全宽双解码槽 grouped 流水的结果不支持
“只改 INT4 解码就能普遍打满 HBM”的结论。

缓存对照：B512/6个活跃专家的上投影，79.63 MB唯一权重被读取32次。PMU 精确
统计2,548,039,680字节 GM→UB 读取，加权 L2命中率96.875%。INT4 的 Default
读取吞吐约625.9 GB/s，但唯一权重吞吐仅19.56 GB/s；不能把625.9 GB/s全当作
HBM读取。两格式的读取次数和 L2命中率一致。

## 复现

先检查所有卡的健康与占用，再选空闲物理卡；输出目录必须尚不存在。

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=7 ASCEND_DEVICE_ID=0 OPENBLAS_NUM_THREADS=4
export ASCENDFLOW_CACHE_DIR="$PWD/deepseek_v4_1_kernels/build/af/int4-grouped-g32"
PY=deepseek_v4_1_kernels/.venv/bin/python

# 与原 MXFP4 共用数值、canary、非默认 stream 和更新路由/权重的 Graph 资格
$PY -m deepseek_v4_1_kernels.tests.operators.test_mxfp4_grouped_gemm \
  --physical 7 --artifact "$ASCENDFLOW_CACHE_DIR" --weight-format int4 \
  --k 5120 --n 4608 --metadata --output runs/int4-grouped-g32/qualification

msprof op --application="$PY -m deepseek_v4_1_kernels.benchmarks.int4_grouped_gemm \
  --physical 7 --k 5120 --n 4608 --output runs/int4-grouped-g32/workload" \
  --output=runs/int4-grouped-g32/profile --kernel-name='*4_grouped_gemm*' \
  --aic-metrics=BasicInfo --launch-count=90 --warm-up=0 --replay-mode=kernel

$PY -m deepseek_v4_1_kernels.benchmarks.int4_grouped_gemm \
  --output runs/int4-grouped-g32/workload --profile runs/int4-grouped-g32/profile
```

将 K/N 换为2304/5120、5120/576、288/5120采集其他投影。PMU 用
`--batches 6 --active 6 36 --only-active --samples 3`，并传
`--aic-metrics=Default --launch-count=12`；缓存重读对照用
`--batches 512 --active 6 --only-active --samples 3`、`--launch-count=6`。

原始 JSON/CSV 和库身份位于本地忽略的 `runs/int4-grouped-g32/`：
`{up,down,tp8-up,tp8-down}-basic-workload/profile.json`、对应 `*-basic-profile/`、
`{up,hot}-default-workload/profile.json` 和 `summary.json`。
每个实际 JIT variant 记录库 hash、constexpr 和 metadata；构建产物另存于
`build/af/int4-grouped-g32/`，保留 DSL/IR/ASC/CANN 参数，不覆盖已加载库。

本轮INT4 grouped 90项、MXFP4共享调度45项数值/Graph回归通过，覆盖空专家、
尾行/canary、metadata/GroupList及更新权重和路由；真实投影与TP8本地尺寸均覆盖。
小问题检查完整输出，大问题每专家抽最多17行；所有输出的有限值和canary完整检查。
相关CPU与包边界51项、Ruff及diff检查通过。18个Default task的权重读取量均与
实际M tile次数精确一致。未追加固定全部排步参数的GEMM/GMM归因实验，因此
单/双解码槽、microtile和跨专家排步各自的收益占比尚未分离。
