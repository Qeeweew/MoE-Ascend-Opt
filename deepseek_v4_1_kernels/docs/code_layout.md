# 算子库代码结构

生产调用、离线构建、kernel 源码与验证各自有一个明确入口。

```text
deepseek_v4_1_kernels/
  ops/              # 按功能组织的调用接口；包级 lazy exports
    attention.py    # C0/C1/C2、直接分页的 draft 非因果 attention
    elementwise.py  # RMSNorm、clipped SwiGLU
    projection.py   # dense、wo_a、shared MLP
    ...             # QLI、compressor、mHC、Engram、Router、CED、DSpark
  runtime/          # 扩展加载、有限入口预编译、host memory 生命周期
  CMakeLists.txt    # C++20 host扩展、共用PCH与AICPU metadata
  builders/         # host组件增量构建、源码快照与原子发布
  build.py          # 提前编译 CLI：--backend native
  paths.py          # 包/CANN 路径；不初始化设备
  native/
    components.json # CMake与Python共用的唯一组件清单
    <op>/           # binding/launch、device入口、私有layout与pipeline
    common/         # Tensor/stream/JIT host支持，纯device算术与格式合同
    host_memory/    # 注册主机内存与 NUMA 所有权
  tests/            # 按验收范围分组；references 与 support 独立共享
  benchmarks/       # 计时与 profiler 摘要脚本
```

调用方使用统一导出：

```python
from deepseek_v4_1_kernels.ops import (
    WindowAttention,
    SparseAttention,
    DraftAttention,
    RMSNorm,
    ClippedSwiGLU,
    DenseProjection,
    QLIPlan,
    Router,
)
from deepseek_v4_1_kernels.builders.native import build_native
```

`ops` 包导入只建立 lazy export 表，不导入 Torch、编译器或加载设备库。
取出具体类后只加载该功能需要的 runtime。`ops/` 与 `runtime/` 不导入 builder
或测试。CMake构建统一host扩展，AICore通过固定版本DeepJIT编译和加载。
构造或bind/prepare可首次编译有限入口，显式预编译使用相同缓存路径；热调用直接发射。
Graph捕获前完成准备与预热；调用者持有输入、workspace、operator 与库直到最后一次 replay。
原生 `.so` resolve 到不可覆盖的真实路径后加载，Torch-NPU 扩展记录实际 consumer stream。
`record_inputs`只保留capture期引用；eager调用不在算子对象上保留上次激活，
避免Router/QLI/RoPE把大prefill临时量变为常驻。

普通 SWA、C1/C2 与 draft 非因果 attention 共用 `native/attention/` 的显式流水，
绑定时稳定的头几何、物理容量、stride与worker计划进入JIT；live长度/页表内容保留运行时。
`native/elementwise/`、`mhc/`、`w8a8/`、`projection/` 分别拥有自己的设备与绑定代码。
旧AscendFlow源码、构建器和弃用GEMM接口已移出生产包；基线只保留在冻结任务产物。
`quant_grouped_gemm.py`持有原生grouped GEMM及生产使用的双GMM/SwiGLU组合。
独立CPU packing参考位于 `tests/references/quant_packing.py`，不参与生产加载。

构建命令、shape fixture 与缓存合同见 [build.md](build.md)；测试组、固定设备和独立进程
入口见 [tests/README.md](../tests/README.md)。历史 JSON/CSV 保留当时路径与 hash，
不重写成当前版本的资格；当前重构及编译器修复的证据另行记录。
