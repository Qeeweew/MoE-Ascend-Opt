# CMake、Torch-NPU 扩展与离线产物

Ascend C 算子由 CMake 增量编译，直接链接为一个 Torch-NPU 扩展：
`build/native/libdsv41_kernels.so`。Python 通过 `torch.ops.dsv41` 传 Tensor 和标量；
不使用项目内 ctypes、裸 tensor 地址或函数地址表。import、forward 和 Graph replay 均不编译。

## 构建

使用 CANN 的 `find_package(ASC)` 与 `ascendc_library(... STATIC ...)` 管理设备目标，
再链接到 Torch-NPU 扩展；不维护单独的 bisheng 命令或运行库清单。参考 CANN 9.1 的
`ascendc_kernel_cmake`、CATLASS 和 vllm-ascend 的同类目标组织。

环境需要 CMake ≥3.22、C++17、Torch/Torch-NPU、CANN 9.1，以及 libnuma 开发库。
910B 使用 `dav-2201`。

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
python -m deepseek_v4_1_kernels.build --jobs 2

# 更新组件；CMake 同时重建受头文件变化影响的已选组件。
python -m deepseek_v4_1_kernels.build --components position_quant
```

构建入口只负责调用 CMake、加锁和发布，不再自行编译或链接对象。也可以直接使用 CMake：

```bash
cmake -S deepseek_v4_1_kernels -B deepseek_v4_1_kernels/build/cmake \
  -DPython3_EXECUTABLE="$(command -v python)" \
  -DCANN_ROOT=/usr/local/Ascend/cann-9.1.0
cmake --build deepseek_v4_1_kernels/build/cmake --parallel 2
```

直接 CMake 构建的库供独立测试使用；部署用前一入口发布不可覆盖的版本和原子 symlink。
`DSV41_NATIVE_DIR` 指定扩展目录，默认 `build/native`。Torch 注册是进程全局的：一个进程
只加载一个扩展版本，发布更新在新进程生效；旧进程与已捕获 Graph 继续保留原版本。
编译、链接或源码一致性检查失败时，保持原发布。历史版本不自动删除。
升级CANN或Torch工具链后使用`--force`完整重建。

扩展直接链接 Engram、QLI、RoPE/quant/cache scatter、Compressor、
Router、CED、FP8 解码、DSpark schedule 与 MXFP4 prefill。
MoE 的 gather/GEMM/activate/GEMM/scatter 整专家提交也在扩展内部，直接调用链接的 kernel。
draft attention 直接读取分页 KV；已移除独立 GM draft-window gather。
统一 native ABI 为 7，Engram history 使用紧凑 `[slots,3]` INT32；
旧库须重新构建，不能与新 Python 接口混用。
通用路由组件为 `moe_routes`，Python 接口为 `MoERoutes`；GroupList 转紧凑表的
组件与 Torch 算子统一名为 `grouped_gemm_metadata`，两者都不限定权重量化格式。

每个算子目录包含 `binding.cpp` 和一个 `<op>.asc`（量化 GEMM 保留
`grouped_gemm.asc` 单文件）；只有实际共享的辅助代码放 `native/common/`。
C++ 从 Tensor 提取 shape、dtype、stride，执行校验和 launch 选择。
Python 保留调用适配、checkpoint/CPU 元数据加载和显式输出容器；不传裸地址或 tiling 结构。

量化 grouped GEMM 的 BM 选择、按 stream 的 workspace、L2 bypass 和预绑定执行
均由 C++ `QuantGemm` / `BoundQuantGemm` 管理。K/N、专家数与路由是运行时数据，
仅有限的 tile 资源配置使用模板；一次离线构建支持所有合法 K/N，无 shape 列表或 JIT。
同一个 `grouped_gemm.asc` 按五种 BM 并行编译，再静态链接进统一扩展。
host/device 共用 C++ 资源计算；没有逐几何插件或 family。
`--cce-auto-sync=off` 只用于该 kernel，流水同步在源文件显式维护。

## AscendFlow

全部 AscendFlow 算子直接使用工具链的 `@jit` 与 `bind`，
项目不再保留另一套 C++ AF 桥接、metadata 校验或 workspace 管理。
算子在构造时准备JIT；W8A8在`bind()`取得M/N/K后准备。
`ops`只提供这一套接口，不接受库路径，不从metadata反推构造参数。
AscendFlow是独立Git仓库，不随主仓库复制或提交。
对应AscendFlow提交为`f2a0b13`，包含INT8、FIX直转FP16、混合FMA、精确GM前缀DMA及同容量workspace复用。
此前编译器审计已删除未使用的列广播FMA实验。
同步求解、事件容量和300秒上限保持原合同，逐项依据见[INT8合同](../../AscendFlow/docs/operators/int8-gemm.md)。

```bash
python -m venv --system-site-packages deepseek_v4_1_kernels/.venv
deepseek_v4_1_kernels/.venv/bin/pip install xdsl==0.73.0 z3-solver==4.15.4.0
deepseek_v4_1_kernels/.venv/bin/pip install --no-deps -e ./AscendFlow

deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.build \
  --backend ascendflow --jobs 2
```

模型尺寸集中在 `config.py`，作为显式 constexpr 传入 DSL；kernel 不重复硬编码
5120/20480。Engram gate 从输入取得维度并检查 UB 预算。页大小、压缩格式的 8×1024 tile、
Cube tile 属于算法与存储合同。

| 位置 | 职责 |
|---|---|
| `native/<op>/` | 算子的 Ascend C、C++ Torch binding、tiling 与私有 launch 声明 |
| `native/common/` | 设备/ND/别名检查、stream 记录、扩展 ABI |
| `native/host_memory/` | 注册主机内存与 NUMA 所有权 |
| `ascendflow_ops/` | 直接声明`@jit`的DSL与流水线 |
| `builders/` | 离线构建与原子发布 |
| `ops/` | 张量接口、输出/工作区分配及算子组合 |
| 包内 `patches/dsv41_*.py` | SGLang 调用适配 |

构造和绑定在Graph捕获前完成。热循环只调用预绑定callable；同一callable跟随
Torch当前stream，保持输入、输出与workspace地址稳定：

```python
from deepseek_v4_1_kernels.ops import RMSNorm, W8A8Group

norm = RMSNorm(dimension=5120)  # JIT与磁盘缓存
run_norm = norm.bind(x_bf16, gamma_bf16, out=y_bf16)

linear = W8A8Group(group_size=256, weight_layout="NZ")
run_linear = linear.bind(x_bf16, weight_int8_nz, scales_fp16, out=output_bf16)
run_norm()
run_linear()  # 在将要捕获的stream上预热
# 后续eager热循环与Graph捕获均调用run_norm / run_linear。
```

`ASCENDFLOW_CACHE_DIR`设置JIT缓存目录。源码及inline helper、constexpr、编译器、
CANN与设备资源参与身份；并发构建加锁，版本目录不可覆盖，成功后原子发布。
进程内命中不再访问磁盘或编译，`.bind()`返回的调用不再推导shape或查JIT缓存。
Graph捕获期间拒绝新的特化；先在捕获外准备并预热。关闭runtime后不能复用其绑定。

显式离线测试使用工具链的`load_kernel(library, entry).bind(...)`。离线加载不需要导入
xDSL/Z3，普通launch不等待设备；跨stream的producer就绪由调用方负责。
所有路径复用工具链的dtype、ND/NZ、shape、disjoint校验、host queue提交顺序、
allocator记录与按stream/runtime尺寸隔离的arena。
完整接口见 [AscendFlow runtime](../../AscendFlow/docs/guide/runtime.md)。

离线`build_file`直接读取同一JIT定义，继续同一条编译链。
DSL 算法与 inline helper 均放在本项目的 `ascendflow_ops/`；不从工具链 examples 导入。
AscendFlow 的源码和 benchmark 同样不导入本项目，依赖方向保持为项目调用工具链。

HostBuffer 的 mmap/ACL 分配、NUMA VMA 策略、注册、设备映射和释放由 C++ 所有。
Tensor/view 共享所有权，DMA 退休后才解除注册；MoE staging 仍保持压缩格式和有界环形缓冲。

AF metadata 继续校验 dtype、ND/NZ、shape、runtime 参数和 disjoint 合同。
Attention 的 B/T、页池和页表容量均为 runtime 维度；head/tile 几何与单请求
window reuse 策略为 constexpr。mHC、elementwise、projection 和 W8A8 的 M
同样为 runtime 维度，不逐 batch 重编。

## 验证

```bash
deepseek_v4_1_kernels/.venv/bin/python -m pytest deepseek_v4_1_kernels/tests/unit -q
bash scripts/serve_dsv41_cpu_offload.sh --check-only
```

单元测试验证 CMake 增量编译、头依赖重建、失败保留原发布、共享 runtime 生命周期。
启动预检检查扩展、AF metadata、CPU 压缩布局与 pinned memory，不加载模型。
设备数值与 eager/Graph 验证见[测试入口](../tests/README.md)。原始日志与产物保留在忽略的
`runs/`、`build/` 中，不提交；HTTP 性能验收范围见[算子状态](../OPERATOR_STATUS.md)。

本轮目录与 binding 重构在 910B3 上通过 518 项 CPU 测试、9 项 resident scratch 测试，
以及 CED、position/quant/cache、Router/plan/grouped、compressor、Engram、FP8、QLI、
DSpark、MXFP4 pack/prefill/metadata 与 routes 串联的数值和 Graph 回归。
MXFP4/INT4 × GroupList/metadata 共 116 项 grouped GEMM 数值/canary/Graph 用例通过，
另检查真实 C++ 绑定的 workspace 按 stream 隔离、复用与 A/C 别名拒绝。
14 个 device 源文件与重构前逐字节相同。

同卡交错 Graph A/B 覆盖四组 K/N、48 专家、每专家 M=1/16/64/512 和两种权重格式，
32 点输出逐位一致；原裸 launcher / C++ binding 的耗时比为 0.9899–1.0047，中位 1.0003。
这是本次 binding 迁移的对照；完整模型 HTTP 与原 AscendFlow 全性能矩阵本轮未重跑。
原始结果保存在本地忽略的 `runs/native-reorg/`。

量化 GEMM 后续已改为运行时 K/N、静态 tile 直接链接，统一 ABI 升至7，
移除独立 family builder / manifest / dlopen。526项CPU/arena检查及1920项
小尺寸数值、canary和Graph检查通过。短M的既有L0C冲突已按CANN的MMAD
`PIPE_M` barrier合同修复；模型尺寸和性能结论见[量化 GEMM 合同](quant_grouped_gemm.md)。
