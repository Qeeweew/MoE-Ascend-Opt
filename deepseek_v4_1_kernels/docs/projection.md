# BF16 dense / FP32 projection / token-major wo_a

`ops/projection.py` 调用 `native/projection/`，不依赖 AscendFlow。CMake 构建 host，
DeepJIT 按实际几何准备 dense BF16、dense FP32 或 grouped BF16 流水；
`bind()` 准备所选入口，热循环与 Graph replay 不编译。N/K/G、物理 tile/panel 与
worker 预算进入 JIT；M 是运行时行数，可为零，K/N 按16对齐，所有输出以 FP32 Cube accumulator 累加。

| 接口 | 输入与权重 | 输出 |
| --- | --- | --- |
| `DenseProjection` | BF16 `X[M,K]`, BF16 `W[1,K,N]` | BF16 或直接 FP32 `Y[M,N]` |
| `WoAProjection` | BF16 `X[M,G,K]`, BF16 `W[G,R,K]` | BF16 `Y[M,G,R]` |

`repack_linear` 仅在启动期将 checkpoint `[N,K]` 转为 `[1,K,N]`。
`repack_wo_a` 将连续 `[G*R,K]` view 为 `[G,R,K]`，不保留第二份权重副本。
wo_a 直接读 token-major 输入和 checkpoint 权重布局，无在线全张量转置。
FP8 checkpoint 解码属于独立组件；当前主模型/draft/shared 的固定策略是 W8A8 G256，
本接口保留显式 BF16/FP32 单算子合同，不改变该策略。

```bash
python -m deepseek_v4_1_kernels.build --components projection \
  --output deepseek_v4_1_kernels/build/native-local
export DSV41_NATIVE_DIR=$PWD/deepseek_v4_1_kernels/build/native-local
```

```python
from deepseek_v4_1_kernels.ops.projection import DenseProjection, WoAProjection, repack_linear

proj = DenseProjection(k=5120, columns=512, out_dtype="f32")
call = proj.bind(hidden_bf16, repack_linear(w_bf16), out=kv_fp32)
call()  # 提前绑定、预热后可捕获 Graph
wo_a = WoAProjection(k=4096, groups=8, rank=1024)
wo_a(inverse_rope_out.view(T, 8, 4096), checkpoint_weight, out=low_rank)
```

三类流水分别服务 dense BF16、dense FP32 与 grouped BF16；每种实际配置可产生独立入口。双 L1 panel、双 L0A/B
与单 FP32 L0C 显式交接，实际 copy/MMAD/FIX extent 均为运行参数。Dense panel128，
grouped panel256；dense host tiling 根据实际 M/N 和查询到的 Cube 数，比较临界 worker
的 A+B 导入量，选择16..256 行容量。只有真实矩阵状态、资源容量和数据流决定调度，
只编译实际选中的计划，不枚举 BM/BN/BK 的组合。每次入口均独立初始化 FMATRIX 与加载状态。

K/N 按16对齐；尾部仅补本地存储，GM 严格限制有效范围。超过 ND2NZ u16 源 stride
时 host 拒绝，不保留逐行 fallback。容量允许256×128或128×256，排除超出 L0C 的256×256。
资源与事件所有权见 [`native/projection/README.md`](../native/projection/README.md)。

2026-11-07 物理 NPU6 已通过38项独立 FP64 参考资格：M0/1/6/33/128/257/1025，
K16/272/5120、G3/8/65、BF16/FP32、长 stride、row/K/N 尾块、自定义 stream 和 canary。
不同 dtype/layout 入口反向交错，连续两轮变更输入的 Graph replay 均通过。

本轮与 Git HEAD 的实际 AF 实现配对比较，身份、逐项结果与未复测边界见
[重构验收](native_refactor_validation.md)和[性能汇总](native_performance_summary.md)。
独立算子资格不代表完整模型任务质量或跨 batch 一致性已经验收。
