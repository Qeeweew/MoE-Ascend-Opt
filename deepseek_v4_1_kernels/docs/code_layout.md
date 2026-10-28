# 算子库代码结构

生产调用、离线构建、kernel 源码与验证各自有一个明确入口。

```text
deepseek_v4_1_kernels/
  ops/              # 按功能组织的调用接口；包级 lazy exports
    attention.py    # C0/C1/C2、draft 非因果 attention、BF16 draft gather
    elementwise.py  # RMSNorm、clipped SwiGLU
    projection.py   # dense、wo_a、shared MLP
    ...             # QLI、compressor、mHC、Engram、Router、CED、DSpark
  runtime/          # AF metadata合同、ND/shape/device/alias校验、共享扩展加载
  extension/        # Torch-NPU注册、直接native调用、AF ABI、stream/workspace/host memory
  CMakeLists.txt    # CANN ASC静态目标 + 统一Torch-NPU扩展
  builders/         # 两种后端的增量构建、进程组期限、内容缓存和原子发布
  build.py          # 唯一离线构建 CLI：--backend native / ascendflow
  paths.py          # 包/编译器/CANN 路径；不初始化设备
  ascendflow_ops/   # AscendFlow DSL 与本地 attention helper
  native/           # Ascend C / host launcher / 固定上游 QLI
  tests/            # 按验收范围分组；references 与 support 独立共享
  benchmarks/       # 计时与 profiler 摘要脚本
```

调用方使用统一导出：

```python
from deepseek_v4_1_kernels.ops import (
    WindowAttention,
    SparseAttention,
    DraftAttention,
    DraftWindow,
    RMSNorm,
    ClippedSwiGLU,
    DenseProjection,
    QLIPlan,
    Router,
)
from deepseek_v4_1_kernels.builders.ascendflow import build_operator
from deepseek_v4_1_kernels.builders.native import build_native
```

`ops` 包导入只建立 lazy export 表，不导入 Torch、编译器或加载设备库。
取出具体类后只加载该功能需要的 runtime。`ops/` 与 `runtime/` 不导入 builder
或测试；实例构造与 forward 不编译，Graph 使用者继续持有输入、workspace、runtime 与库。
原生 `.so` 和 AF 库均 resolve 到不可覆盖的真实路径后加载。
扩展为native/AF调用记录实际consumer stream；`record_inputs`只保留capture期引用；
eager调用不在算子对象上保留上次激活，避免Router/QLI/RoPE把大prefill临时量变为常驻。
capture时维持原引用行为，Graph调用者仍需持有全部捕获输入、输出和工作区。

普通与 draft SWA 的两个 DSL 入口都在 `ascendflow_ops/swa.py`，共用 softmax/sink
及输出归一化，分别读取分页因果 KV 和 gather 后的非因果窗口。C1/C2 的
`sparse_attention.py` 与 `attention_gather.py` 从 AscendFlow 复制到本库，来源身份
见 `ascendflow_ops/SPARSE_ATTENTION_SOURCE.json`；attention 构建不导入 compiler examples。
投影的 grouped GEMM helper 目前仍显式依赖 AscendFlow 的对应 example，构建缓存追踪该依赖。

构建命令、shape fixture 与缓存合同见 [build.md](build.md)；测试组、固定设备和独立进程
入口见 [tests/README.md](../tests/README.md)。历史 JSON/CSV 保留当时路径与 hash，
不重写成当前版本的资格；当前重构及编译器修复的证据另行记录。
