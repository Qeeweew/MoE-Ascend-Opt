# V4.1 AscendFlow 算子边界与独立验收

这里实现并独立验证浮点算子，不注册 SGLang 补丁，不修改 SGLang 或编译器。
目标是 910B3、BF16 输入/输出与 KV、FP32 统计/累加。主 Q 不增加 head norm。
编译器来自本仓库忽略的 `AscendFlow/` worktree；attention DSL 和 helper 均在本目录
独立维护，构建不再导入编译器的 examples。C1/C2 从该 worktree 的 sparse attention
复制而来，来源提交与文件 hash 见 `ascendflow_ops/SPARSE_ATTENTION_SOURCE.json`。

| 算子 | 实现 | 状态与范围 |
|---|---|---|
| C1 / C2 + SWA | `ascendflow_ops/sparse_attention.py:sparse_mla`，分页/选行 helper 位于 `attention_gather.py` | 910B eager、更新输入的 Graph replay、独立 FP32 oracle 通过 |
| C0 / SWA128 | `ascendflow_ops/swa.py` | 实际仅 QK/softmax/PV 的窗口分支，不执行或假造长程 KV 分支；同上验证通过 |
| weighted RMSNorm | `ascendflow_ops/elementwise.py:rms_norm` | BF16 存储，FP32 平方和/均值/eps/rsqrt/affine；默认 **eps=1e-20** |
| clipped SwiGLU | `ascendflow_ops/elementwise.py:clipped_swiglu` | gate 仅上界 10，up 为 [-10,10]；FP32 稳定 sigmoid，最终写 BF16 |
| interleaved RoPE / inverse RoPE | Ascend C 独立实现 | 当前DSL仍缺UB lane permutation；见[position_quant](position_quant.md)，不以此阻塞独立算子 |
| C1/C2 compressor、cache epilogue、mHC | 已独立实现，见各自接口文档 | attention 调用方提供已经构造好的 KV/cache/indices；模型接线另行验收 |
| DSpark draft 非因果 SWA | `ascendflow_ops/swa.py:draft_swa` | 与 C0 共用 sink softmax 和输出归一化；使用 gather 后的完整草稿块，未来 token 可见 |

普通与 draft SWA 保留两个编译入口和各自的 KV 读取策略：`swa_mla` 直接读取分页 KV，
按 query 计算因果右边界；`draft_swa` 接收 `draft_window` 收集的连续窗口，按 request
共享完整可见范围。公共数学步骤内联展开，窗口语义在编译时确定，不增加运行时分支。
原有 Python 接口和共享库入口名称保持一致。

## 简单接口与离线构建

`ops` 与 `builders` 包导入不初始化 NPU、不导入 Torch、不编译。构建是显式操作；加载和执行
只接收已发布的共享库，不能失败后转 Torch 或静默切到 C0。

```python
from deepseek_v4_1_kernels.builders.ascendflow import build_operator

build_operator("rms_norm", "build/rms", D=5120)  # eps=1e-20
build_operator("rms_norm", "build/rms-hc", D=5120, EPS=1e-6)
build_operator("clipped_swiglu", "build/swiglu", D=2304, CLAMP=10.0)
build_operator("swa", "build/swa", B=1, T=6, MAX_SEQ=4096, BLOCKS=32)
build_operator("draft_swa", "build/draft_swa", B=1, T=6, S=256)
build_operator("c1", "build/c1", B=1, T=6, MAX_SEQ=4096,
               ORI_BLOCKS=32, CMP_BLOCKS=32)
build_operator("c2", "build/c2", B=1, T=6, MAX_SEQ=4096,
               ORI_BLOCKS=32, CMP_BLOCKS=32)
```

每个构建分别受编译器的 **300 秒总进程组硬上限**保护，包含 Python、分析、ASC 和 CANN。
构建目录包含 DSL/物理 IR、ASC、编译命令、共享库 hash 和验证报告；`operator.json`
关联本层名称、显式参数、源码 hash 与库 hash。内容缓存由外层构建系统负责；不在 forward
期间编译，不用多次重试或提高 solver 上限处理拒绝。

RMSNorm / SwiGLU 的 `M` 为运行时维度，没有 batch 上限。D 是 constexpr、64 对齐；
RMSNorm 当前实现 D<=8192，D>4096 时要求 128 对齐并分成两块 FP32 reduction 后合并。
这是向量 reduction 指令几何，不是 batch 限制；D=5120 使用 2×2560。
group 数默认 40，对应目标机器 40 个 AIV，空任务不读输入。

attention 的 B/T/页容量/页数固定在 artifact 中；同一个 artifact 可改变 Cu、实际请求
长度、页映射、indices 和窗口缩短值。需要不同容量时显式预构建对应 artifact，无自动
shape fallback。C1/C2 的 MAX_SEQ 要为 1024 倍数：其整行 INT32 页表 DMA 要求 32 B 对齐。
实际上下文长度不必对齐，可以为零。C0 的基础页大小为 128；C1 压缩页为 128，C2 为 64。
默认 H=64、D=512、window=128、TopK=512。

```python
from ascendflow.runtime.torch import TorchRuntime
from deepseek_v4_1_kernels.ops import RMSNorm, ClippedSwiGLU, WindowAttention, SparseAttention

runtime = TorchRuntime()  # 生命周期覆盖使用这些 kernel 的所有 stream/graph
norm = RMSNorm(runtime, "build/rms/rms_norm.so")
y = norm(x_bf16, gamma_bf16, out=y_bf16)
swiglu = ClippedSwiGLU(runtime, "build/swiglu/clipped_swiglu.so")
z = swiglu(gate_bf16, up_bf16, out=z_bf16)

swa = WindowAttention(runtime, "build/swa/swa_mla.so")
o = swa(q, kv, table, cu, lengths, sinks, window_lengths, out=o)
sparse = SparseAttention(runtime, "build/c2/sparse_mla.so")
o = sparse(q, kv, cmp_kv, indices, table, cmp_table, cu, lengths,
           cmp_lengths, residual, window_lengths, sinks, out=o)
```

所有 Tensor 是逻辑 NPU 0 上连续 ND 张量；调用进程必须显式映射物理卡。
RMSNorm/SwiGLU 输入为 `[M,D]`，gamma 为 `[D]`。attention 的 Tensor shape/dtype
和完整因果合同见 AscendFlow `docs/operators/sparse-mla.md`。原始/压缩 KV 都同时充当 K/V；
每 head 的 FP32 sink 仅贡献一次 softmax 分母；重复压缩索引保留重复贡献。空选中集合输出零。
window_lengths `[T,1]` 为 INT32，0 为普通窗口，正数进一步缩短真实可见后缀。

caller 可以提供 `out` 避免 forward 分配。runtime 检查 rank、shape、dtype、连续性、
ND format，以及输入/输出的实际字节区间必须互不重叠。共享一块 storage 的非重叠连续
view 可以使用；非连续 Gate/Up view 必须先在上游产生合适布局，wrapper 不偷偷复制。
对动态 indices/页表/Cu 的**值**合法性由调用方负责，host 不读取设备张量做检查。
空 attention Q（T=0）由 wrapper 返回空输出、不发射 kernel。

每个 stream 的 workspace 首次调用分配，后续复用。Graph capture 前应在同一个 capture
stream warmup，提供稳定的输入/输出地址，更新内容后 replay；不能在 graph 存活时关闭
runtime。当前 stream 和跨 stream 数据就绪关系仍由调用方负责。

## 验证与性能基线

```bash
# 独立环境，使用物理4；运行器先检查全卡健康和本卡空闲
ASCEND_RT_VISIBLE_DEVICES=4 ASCEND_DEVICE_ID=0 \
  deepseek_v4_1_kernels/.venv/bin/python \
  -m deepseek_v4_1_kernels.tests.operators.test_attention_elementwise --physical 4 --build

# B4/T16 变长请求：覆盖单请求0..8、14行（含6行）
ASCEND_RT_VISIBLE_DEVICES=4 ASCEND_DEVICE_ID=0 \
  deepseek_v4_1_kernels/.venv/bin/python \
  -m deepseek_v4_1_kernels.tests.operators.test_attention_elementwise \
  --physical 4 --only attention --variant --build

ASCEND_RT_VISIBLE_DEVICES=4 ASCEND_DEVICE_ID=0 \
  deepseek_v4_1_kernels/.venv/bin/python \
  -m deepseek_v4_1_kernels.benchmarks.ascendflow --physical 4
```

已完成 66 项 elementwise 比较（M=0,1..8,33,257；每项 eager 和两次更新输入 Graph replay）；
RMSNorm 覆盖零、1e-30 与 1e-10 BF16 输入；SwiGLU 覆盖 -1e30 gate，避免 exp 溢出。
另有 36 项 B1/T6 attention、132 项 B4/T16 变长 attention 比较，覆盖空/短/满缓存、
分页、因果边界、缩短窗口、重复 indices、-1 padding、极端有限 sink 和 Graph 中所有输入更新。
oracle 由 CPU FP32 独立选行、QK、带 sink softmax、PV 构成，不读取 kernel gather workspace。
attention 使用 BF16 P 和 FP32 分母，允许与全 FP32 公式的既有误差
`atol=0.005, rtol=0.02`；不是 native FP8 的位精确模拟或任意输入误差保证。

`runs/af-agent/{elementwise,attention,attention-var}.json` 保存逐项误差及设备健康；
`graph-performance.json` 保存固定 artifact 的稳态 NPU Graph 区间基线。每个 graph 显式包含
20 次算子调用，25 次测量取中位数，event 区间除以调用数，包含 graph 执行管理开销。
这**不是 device task duration**，不能与 msprof 的 kernel 时间混用；需要单 task 时长时
通过 msprof 包裹同一 benchmark，并保留原始 CSV 和库 hash。数据属于正确性实现的基线，
本轮未做 Torch/官方 kernel 的 matched A/B 性能优化，不宣称全模型加速。

910B3 物理4上的 Graph 区间基线（微秒/次；同一组输入和 cache 重复执行）：

| tokens | RMSNorm D5120 eps1e-20 | SwiGLU D2304 |
|---:|---:|---:|
| 1 | 3.757 | 5.079 |
| 6 | 4.771 | 4.972 |
| 128 | 7.100 | 8.876 |
| 2048 | 46.186 | 76.252 |

B1/T6、context4096、H64/D512、BF16 KV、window128：C0 为 14.139 us，
C1/TopK512 为 33.865 us，C2/TopK512 为 33.943 us。以上容量/输入属于 artifact
对应的特化，不能外推到其他 batch、长上下文数据分布或全模型吞吐。

另用 msprof 采集每个算子的设备 task 时长（3 次 eager warmup、5×20 次 Graph warmup 后，
对最后 5×20=100 个设备 task 取中位数）：

| tokens | RMSNorm task us | SwiGLU task us |
|---:|---:|---:|
| 1 | 2.480 | 2.100 |
| 6 | 2.500 | 2.580 |
| 128 | 5.120 | 7.120 |
| 2048 | 44.460 | 74.764 |

同一 B1/T6 attention 政策的 task 中位数：C0 为 9.658 us，C1 为 29.580 us，
C2 为 29.200 us。上述 Graph 区间和设备 task 是不同指标，不能相互替换。
可审计摘要位于 `docs/ascendflow_performance_910b3.json`，原始 op summary CSV 位于
`docs/benchmarks/ascendflow_*_910b3_op_summary.csv`；摘要包含各 CSV 和共享库 SHA256、
精确取样顺序及编译器 HEAD。复现 profiler 时使用 `/usr/bin/env` 保持独立 venv 解释器：

```bash
ASCEND_RT_VISIBLE_DEVICES=4 ASCEND_DEVICE_ID=0 msprof \
  --output=deepseek_v4_1_kernels/runs/af-agent/profile-c2 \
  --task-time=on --ai-core=off \
  --application='/usr/bin/env /root/workspace/MoE-Ascend-Opt/deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.benchmarks.ascendflow --physical 4 --only c2 --samples 5'
```

## 编译器缺口复现

交错 RoPE 要访问 `x[...,0::2]` / `x[...,1::2]`，或将偶/奇 lane 原位交换。
`frontend/builders.py` 的 view 构造明确拒绝 `index.step not in {None,1}`：
`strided source slices are not implemented`。目前没有对应 UB lane shuffle 原语。
`asc-devkit` 的 2201 `asc_gather` 可以作为后续小型通用扩展的硬件依据，但仍需
显式 offsets、完整 source enclosure、真实 R/R/W effects、别名/初始化、同步和设备回归；
不能只在 ASC emitter 注入一条未建模指令。此次没有为了 RoPE 修改多个编译阶段，
也没有逐元素 Scalar fallback 或改变模型的 interleaved layout。

## 扩展入口与编译器边界

mHC浮点部分、dense/shared/wo_a和DSpark非因果窗口均已用AscendFlow实现，见
[mHC](mhc.md)、[投影](projection.md)、[算子清单](../OPERATOR_STATUS.md)。
RoPE / INT8 quant和byte FP8解码暂用Ascend C。本文早期step=2拒绝证据仍是当前DSL边界，
不是这些算子尚未交付。

BF16分页draft gather使用`load_index`和`valid_rows`动态行数copy，
直接处理页表、页边界与尾部。
本次只补通用`store_index`以精确发布INT32/INT64有效长度，不通过FP32编码整数。
GM→UB现已支持`valid_rows`，draft gather使用实际行数逐页DMA。
RMS scratch按32字节向上对齐，支持D128；rsqrt与SwiGLU reciprocal使用FP32 Newton修正。

mHC 嵌套 raw UB 复用的同步缺陷现已在编译器修复，见 [mHC](mhc.md)。
CPU 最小回归位于 AscendFlow `tests/sync/test_nested_cell_channels.py`；原始单 UB
程序已纳入 `tests/probes/mhc_nested_raw.py` 与 `tests/compiler/test_nested_raw.py`。
