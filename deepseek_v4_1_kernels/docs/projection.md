# BF16 dense / C2 FP32 projection / shared MLP / wo_a

实现位于 `ascendflow_ops/projection.py`，薄接口位于 `ops.projection.py`。
复用 AscendFlow 现有 grouped-GEMM 的 panel、tail、流水与 FP32 Cube accumulator；
不修改编译器，不依赖 SGLang，不进行 FP8 计算或在线权重转换。

当前状态：910B3 独立 eager 与 Graph replay 已验证，包括真实模型 shape 的 C2 projection、
shared MLP、wo_a。C2已提供模型补丁；wo_a现新增直接读取checkpoint布局的SGLang接入，
本轮32K server验收结果另记于[mxfp4 prefill](mxfp4_prefill.md)。完整任务质量仍未验收。

## 计算和接口

| entry | 输入/权重 | 输出 |
|---|---|---|
| `dense_projection` | BF16 `X[M,K]`, BF16 `W[1,K,N]` | 显式选择 BF16 或 FP32 `Y[M,N]` |
| `wo_a_projection` | BF16 `X[M,G,K]`, BF16 `W[G,R,K]` | BF16 `Y[M,G,R]` |

两者都用 FP32 累加；`dense_projection` 的 FP32 输出直接从 L0C 写出，**不经过 BF16
中间存储**，适用于 C2 的 KV/score projection。M 是运行时参数，允许零和任意 token 数，
不把 1..8 的验收范围当作 batch 上限。

```python
from deepseek_v4_1_kernels.runtime.ascendflow import TorchRuntime
from deepseek_v4_1_kernels.builders.ascendflow import build_operator
from deepseek_v4_1_kernels.ops.projection import (
    DenseProjection,
    WoAProjection,
    SharedMLP,
    repack_linear,
    repack_wo_a,
)

build_operator(
    "dense_projection", "build/c2-proj", K=5120, COLUMNS=512, OUT_DTYPE="f32"
)
build_operator("dense_projection", "build/shared-up", K=5120, COLUMNS=2304)
build_operator("dense_projection", "build/shared-down", K=2304, COLUMNS=5120)
build_operator("wo_a_projection", "build/wo-a", GROUP_COUNT=8, K=4096, RANK=1024)

runtime = TorchRuntime()
proj = DenseProjection(runtime, "build/c2-proj/dense_projection.so")
packed_wkv = repack_linear(wkv_bf16)  # 启动期 [N,K] -> [1,K,N]
kv_fp32 = proj(hidden_bf16, packed_wkv, out=kv_fp32)
# wgate 使用另一份权重和独立连续输出，避免 fused [T,1024] 的非连续列切片。
score_fp32 = proj(hidden_bf16, packed_wgate, out=score_fp32)

woa = WoAProjection(runtime, "build/wo-a/wo_a_projection.so")
packed_woa = repack_wo_a(woa_bf16)  # [8192,4096] -> [8,1024,4096]，仅view，无副本
o_low_rank = woa(inverse_rope_out.view(T, 8, 4096), packed_woa, out=o_low_rank)
```

wo_a 使用 token-major `[T,8,4096]`，不在每次 forward 转置/拷贝为 group-major。
输出可直接 flatten 成 `[T,8192]`，再由同一 dense entry 的 K8192/N5120 特化实现 wo_b。
inverse RoPE 由独立算子完成；本组件不隐式添加 Q/head normalization。

实际 checkpoint 的 `layers.0.attn.wo_a.weight` 是 FP8 `[8192,4096]`；调用前须按其 E8M0
scale 语义解码为 BF16；wo_a直接消费checkpoint的[G,R,K]布局。本组件不承担 checkpoint FP8 decode。
shared 权重同样先解码为 BF16。这里的 BF16 repack 与 CPU MoE 4-bit 压缩路径独立。

`SharedMLP` 持有三个 projection、已有 clipped SwiGLU 和三份已 repack 权重：

```python
mlp = SharedMLP(gate_op, up_op, down_op, swiglu_op, wg, wu, wd)
shared_output = mlp(
    hidden_bf16,
    gate=gate_scratch,
    up=up_scratch,
    activation=activation_scratch,
    out=shared_output,
)
```

gate/up GEMM 输出 BF16；gate 仅 clamp 上界 10，up clamp 到 [-10,10]；SwiGLU 用 FP32
稳定 sigmoid，带一次 FP32 reciprocal Newton 后写 BF16；down GEMM 输出 BF16。
shared expert 的结果尚未在这里与 CPU routed-expert 输出相加。所有 scratch 显式提供，
可在 graph capture 前一次性分配，forward 不编译、不转换权重。

## 构建和资源政策

`build_operator(name, output, **parameters)` 显式调用现有 `build_file`；每个 entry 包含
Python、分析、ASC、CANN 的 300 秒总硬上限。只在显式构建时解析 worktree examples helper；
加载 artifact 不导入这些 DSL helper。

dense默认BM16/BN128；wo_a默认BM128/BN256，两者BK256/CK64、20个Cube group。dense 的 K/N 需 16 对齐，允许 panel tail；
wo_a 的 K/BK 与 R/BN 要整除。dense默认policy优先覆盖小token数，wo_a的BM128/BN256已验证32K性能；
其他tile的性能资格须另做设备验证，不将参数可构建当作 MFU 最优的证据。

所有 input/output 为同设备连续 ND，实际字节区间互不重叠。runtime 校验 shape、dtype、
布局和别名，内部 tail copy 只读取实际行、补零 tile，在 FIX 时只写实际行。
同一个 artifact 复用 M0/M1..8/M33/M257，Graph replay 可以更新 X 和 weight 的内容；
调用方保证 stream readiness，保留 runtime/输入/输出/权重直至 graph 不再使用。

## 数值合同和独立验收

单个 dense 和 wo_a 与独立 CPU 公式比较，FP32 输出保持 `atol=3e-5, rtol=3e-5`，
BF16 输出保持 `atol=0.005, rtol=0.02`；输入/输出 guard 检查覆盖 clipped M tail。
Graph replay 更新 X 与 weight，而不是仅检查同一组静态内容重复执行。

完整 shared MLP 还单独使用两条**完全独立**的 CPU FP32/FP64 计算链，均按各阶段的
BF16 handoff 语义执行。预先规定的固定输入集资格是 relative L2 <= 5e-3，
这不是任意输入误差上界，也不是全模型质量结论。

不能要求两种合法 FP32 GEMM 累加顺序在 BF16 舍入中点总选择同一侧：极少量 gate/up
相差 1 ULP 后，经 down 在近零位置会有较大的相对差。本验收没有用全局增加 atol 掩盖：
除逐段原容差外，每个 gate/up/down 还核对 FP64 dot 的逐元素 FP32 累加预算和 BF16
舍入包络。BF16 输入乘积可由 FP32 精确表示，测试数据无溢出/下溢；采用标准
`gamma_(K-1) * sum(abs(products))` 累加误差预算（FP32 unit roundoff=2^-24），
再将 FP64 dot ± budget 两端各自 RNE 到 BF16。所有元素必须落在所得区间内。

已完成 576 项记录：180 项 dense/wo_a 比较；3 个固定 seed × M=0,1..8,33,257 ×
eager/两次更新输入 Graph 的 shared 逐段与完全独立全链检查。99 个独立 shared 全链 case 中：

- FP32 dot + BF16 rounding envelope：0 violation。
- 对独立 CPU FP32 全链的最大 relative L2：0.001237643。
- 对独立 CPU FP64 全链的最大 relative L2：0.000922007。

可审计数据见 `runs/`中的本地验证记录。独立运行：

```bash
ASCEND_RT_VISIBLE_DEVICES=4 ASCEND_DEVICE_ID=0 \
  deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests.operators.test_projection \
  --physical 4 --build --swiglu-library path/to/NR-clipped_swiglu.so
```

`--only dense|wo-a|shared` 可独立复验，`--report` 指定报告路径。root 可将两个 entry 加入
统一内容寻址构建，本文没有修改共用 `builders/ascendflow.py` / `builders/cache.py` / `builders/native.py`。

## 当前性能基线

物理 910B3 卡4，固定输入/权重重复执行，20 次调用/Graph，25 个 NPU event 区间取中位数后
除以调用数。该指标含 Graph 执行管理开销，**不是单 kernel 的 device task duration**；
不含构建、repack、传输，也不代表跨层冷权重或全模型吞吐。

| 操作 | M6 us/次 | M256 us/次 |
|---|---:|---:|
| C2 dense 5120→512 FP32 | 14.996 | 49.650 |
| wo_a G8/K4096/R1024 BF16 | 40.883 | 482.623 |
| shared BF16 MLP 5120→2304→5120 | 45.580 | 519.953 |
| C1 epilogue prepare + commit | 5.317 | 16.329 |
| C2 epilogue prepare + commit | 5.739 | 18.522 |

上表是改动前的BM16政策历史数据。大 M 尚未做 BM64/128 的 matched policy
调优，不能据此宣称已达到大 batch 的最优 MFU。
原始 event 样本、库 hash 与政策见 `runs/`中的本地验证记录，复现入口为
`python -m deepseek_v4_1_kernels.benchmarks.benchmark_projection --physical 4`。

## SGLang V4.1 / 910B 接入

外层补丁 `moe_ascend_npu.patches.dsv41_projection` 在checkpoint加载结束后将C2的
BF16 `wkv` / `wgate` 分别repack，forward直接调用BF16 operands、FP32 output的
AscendFlow GEMM，不把完整权重或激活转成FP32再执行框架linear。离线构建：

```bash
python -m deepseek_v4_1_kernels.build --backend ascendflow \
  --operators dense_projection --k 5120 --columns 512 --out-dtype f32 \
  --output deepseek_v4_1_kernels/build/af/compressor_projection --jobs 1
```

该补丁还适配实际 `MQALayer._forward_prepare`：只有 `q_head_norm=True` 才执行
per-head norm（当前Flash配置为False），Q/K和inverse RoPE保留原FP32 trig精度，
BF16输出交给主attention与KV cache。当前CANN虽注册了 `inplace_partial_rotary_mul`，
但910B实测缺少对应aclnn入口，故显式调用已验证的 `PositionQuant.rope`。
完整测试入口为外层 `moe_ascend_npu/tests/test_dsv41_projection.py`，覆盖真实checkpoint
参数、M1/6 Q/K和8-group wo_a、M1/6/33 C2投影及修改输入/位置后的Graph replay。

## wo_a 去除布局副本（2026-10-28）

wo_a改为直接读取BF16 `[G,R,K]` checkpoint权重，在L1/L0B搬运时转置小tile；
输入保持token-major，输出直接发布 `[M,G,R]`，既不重排完整激活，也不保留第二份权重。
`repack_wo_a`现只校验连续存储并返回 `[G,R,K]` view；旧 `[G,K,R]` artifact须重建，
wrapper与启动前检查会拒绝旧ABI。`prepare_dsv41.py`统一构建/检查该组件。

最终政策BM128/BN256/BK256/CK64。已覆盖M0/1..8/33/257与8K/32K，
包括修改输入和权重的Graph、独立CPU公式、输出canary和额外分配检查。
32K调用方预分配输出后，投影过程额外Torch allocation小于1 MiB；
普通eager包含输出时峰值增量约512 MiB，替代原einsum约2.5 GiB的增量。
原始独立记录保存在忽略的 `runs/prefill_memory_20261028/`。
