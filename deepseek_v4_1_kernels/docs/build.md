# CMake、Torch-NPU 扩展与离线产物

Ascend C 算子由 CMake 增量编译，直接链接为一个 Torch-NPU 扩展：
`build/native/libdsv41_kernels.so`。Python 通过 `torch.ops.dsv41` 传 Tensor 和标量；
不使用项目内 ctypes、裸 tensor 地址或函数地址表。import、forward 和 Graph replay 均不编译。

## 构建

使用 CANN 的 `find_package(ASC)` 与 `ascendc_library(... STATIC ...)` 管理设备目标，
再链接到 Torch-NPU 扩展；不维护单独的 bisheng 命令或运行库清单。参考 CANN 9.1 的
`ascendc_kernel_cmake`、CATLASS 和 vllm-ascend 的同类目标组织。

环境需要 CMake ≥3.22、C++17、Torch/Torch-NPU、CANN 9.1，以及 libnuma/libffi 开发库。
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

扩展直接链接 Engram、QLI/host schedule、RoPE/quant/cache scatter、Compressor、
mHC Sinkhorn、Router、CED、FP8 解码、DSpark schedule 与 MXFP4 prefill。
MoE 的 gather/GEMM/activate/GEMM/scatter 整专家提交也在扩展内部，直接调用链接的 kernel。
已移除 Ascend C draft-window，保留 AscendFlow 实现与独立 CPU 参考。

## AscendFlow

AscendFlow 仍显式离线生成按入口/shape 专门化的产物。同名入口可对应不同 shape，因此
这些产物独立保存，由同一个 Torch-NPU 扩展加载。生产运行不依赖编译器的 Python runtime。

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
| `native/` | Ascend C 计算、host tiling 和 launch 声明 |
| `extension/` | Torch 注册、当前流、allocator 记录、AF ABI 和 host memory 所有权 |
| `ascendflow_ops/` | DSL 计算与流水线 |
| `builders/` | 离线构建与原子发布 |
| `runtime/ascendflow.py` | metadata/shape 合同与共享句柄生命周期 |
| `ops/` | 张量接口、输出/工作区分配及算子组合 |
| 包内 `patches/dsv41_*.py` | SGLang 调用适配 |

AF 使用 `torch.ops.dsv41.af_run`。扩展通过 libffi 适配离线产物的可变参数 ABI；原生算子
直接链接调用。扩展每次启动前通过 torch_npu 取得当前流并提交 Torch host queue，记录
输入的 allocator stream；AF workspace 按句柄、设备、流和 runtime 参数隔离并保持地址稳定。
显式 `TorchRuntime` 可用于独立测试，服务使用共享 runtime 覆盖 Graph 生命周期。

HostBuffer 的 mmap/ACL 分配、NUMA VMA 策略、注册、设备映射和释放由 C++ 所有。
Tensor/view 共享所有权，DMA 退休后才解除注册；MoE staging 仍保持压缩格式和有界环形缓冲。

AF metadata 继续校验 dtype、ND/NZ、shape、runtime 参数和 disjoint 合同。
Attention 的 B/T 及 head/tile 几何专门化，页池/页表容量为 runtime 维度；mHC、elementwise
和 projection 的 M 为 runtime 维度，不逐 batch 重编。

## 验证

```bash
deepseek_v4_1_kernels/.venv/bin/python -m pytest deepseek_v4_1_kernels/tests/unit -q
bash scripts/serve_dsv41.sh --check-only
```

单元测试验证 CMake 增量编译、头依赖重建、失败保留原发布、共享 runtime 生命周期。
启动预检检查扩展、AF metadata、CPU 压缩布局与 pinned memory，不加载模型。
设备数值与 eager/Graph 验证见[测试入口](../tests/README.md)。原始日志与产物保留在忽略的
`runs/`、`build/` 中，不提交；HTTP 性能验收范围见[算子状态](../OPERATOR_STATUS.md)。
