# DeepJIT 纳入 native 构建的设计

结论：采用 DeepJIT 作为 AICore device kernel 的统一编译、缓存、加载后端；
CMake 保留 host 扩展和现有 AICPU metadata 构建。kernel 默认裸 Ascend C API，
DeepJIT 不负责 tiling、精度或流水。代码标准见 [CONVENTIONS.md](../native/CONVENTIONS.md)。
以下接入设计不代表各组件已完成本轮整改或验收。
可行性依据见 [910B 验证](deepjit_validation.md)。

## 可以删减与必须保留的职责

| 当前代码/职责 | 接入后的安排 |
|---|---|
| 根 CMake 的 AICore `ascendc_library`、BM/BN 变体展开、每个 device 静态库及其链接 | 移交 DeepJIT；CMake 不再枚举 AICore entry 或模板组合 |
| `.asc` 尾部重复的 host launch 函数、`<<<...>>>` 与导出符号声明 | 从 AICore 源移除，binding 使用准备好的 typed kernel handle |
| device 编译/链接命令、缓存命中、并发发布与加载 | 复用 DeepJIT，不在项目中再实现另一套 |
| `builders/native.py` 的 host CMake、不可覆盖 `.so` 发布 | 保留并缩小到 host/AICPU；移除 device 的固定编译波次计数 |
| Python `_sources()` 对 device 的递归 include 闭包 | 由 DeepJIT 的源码/项目头跟踪及外部依赖签名接管；host 闭包仍由 CMake 和 host 发布合同负责 |
| 发布/部署清单 | 分开记录 host ABI/库身份与 device 源快照/预编译产物；不再因纯 device 实现变化要求重链 host 库 |
| Torch 注册、张量合同、stream 记录、host memory | 保留在 host 扩展，Python 公共 `ops/` 接口延续 |
| 算子 tiling、workspace、尾块、数值语义、同步和调度 | 仍由算子显式实现，遵循统一规范 |

修改纯 device 实现或私有 device 头后，只需要重新准备受影响的 kernel；
参数 ABI、binding 或 host tiling 改动仍可能需要重编 host 扩展。

## 构建与调用路径

1. **Host 构建**：GCC 13 / C++20 + CMake 构建 Torch-NPU 扩展；嵌入固定版本 DeepJIT
   头，统一 `DJ_DISABLE_GIL=1` 供 `torch.ops` 路径使用。现有 AICPU metadata 继续 AOT。
2. **Prepare/bind**：在正确 device/context 下选择 dtype/真实流水与稳定几何，调用 DeepJIT compile/load，
   计算 host tiling、验证资源布局并准备稳定 workspace。此阶段可以首次编译。
3. **Eager 热路径**：持有准备好的 kernel，直接 `Kernel::launch_persistent`；显式传任务槽数和运行时参数，blockDim按任务数限制在最大worker预算内，
   每次取当前 stream。不重新解析源码、算 hash、查磁盘或调用 compile。
4. **Graph**：首次编译、加载和预热在捕获前完成；Graph 生命周期内保留 kernel 与 workspace。
   replay 更新设备元数据，不能触发编译或把 stream 固定为先前的值。
5. **预编译入口**：准备有限数据流变体与部署实际使用的几何，提前填充同一份 DeepJIT cache。
   不维护另一条 device AOT 编译器路径；预编译并发有明确上限。

项目只补少量 host 接入代码：配置/获取每 device/context 的 runtime，准备 handle，
以及预编译入口。每个算子保留自己的参数与调用代码，不增加通用 kernel 框架或新 DSL。
DeepJIT 的内存缓存/解析器没有内部互斥；主线程在准备锁内访问它们。
`PrepareOnlyScope` 和 Python `runtime.precompile.prepare_batch()` 收集实际入口，
复用 DeepJIT `Precompiler` 有界队列。工作线程只调用不加载的编译入口；退出 scope 时
先 join 全部任务，再由主线程在对应 context 下加载 handle。异常会在全部任务退休后传播。
`DSV41_JIT_COMPILE_THREADS` 默认 8；热路径不进入编译队列。

### SDK PCH

AICore 后端默认启用 SDK PCH。Bisheng 对 Cube/Vector 的实际 cc1 参数由无 SDK 头的
小入口探测一次，分别生成 PCH；不手工维护编译器内部选项。PCH key 包含 SDK 内容签名、
编译器与路径、有效编译选项和 include 路径；auto-sync 等不同计划不混用。
组件 `extra_bisheng_flags` 的 `-DNAME=value` 在加载 PCH 时注入，仅允许控制项目源码，
不得改变 SDK 头的条件编译。稳定源码、驱动计划和 PCH 均复用 DeepJIT DiskCache 原子发布。
PCH 依赖同一缓存中的固定前导源码，清理时将对应缓存整体清理，不单独删除前导源码。
PCH 同样按 key 加跨进程锁。`DSV41_JIT_USE_PCH=0` 可显式关闭以进行编译 A/B；
不因 PCH 编译失败自动切换编译路径。AICPU 沿用既有路径。

`build --precompile-device --physical <id> --precompile-config <json>` 的实际配置会放入
同一个准备 scope，退出后全部可用。Python 也可以在捕获前合并独立 bind/prepare：

```python
from deepseek_v4_1_kernels.runtime.precompile import prepare_batch

with prepare_batch():
    first = first_operator.bind(first_input, first_weight, first_scales)
    second = second_operator.bind(second_input, second_weight, second_scales)
# 执行和 Graph capture 放在 scope 退出后。
first()
second()
```

仅放入没有 device 运算的准备调用，不用该 scope 包裹模型 forward。
W8A8 bind 已将量化/GEMM 的独立准备合并；此机制不枚举新的几何或资源计划。

## 编译变体与源码组织

bind 时稳定且影响代码生成的 heads/head_dim、层 K/N、top-k、layout/stride 和 tile
配置可进入 DeepJIT key，通过模板/constexpr 消除重复地址计算、除法和分支。参数仍是
通用接口，不在源码写死模型尺寸；只为实际使用的配置准备入口，不预展开维度笛卡尔积。
请求 batch/M/T 及其 GM pitch 使用运行时值，不按每个 Graph 容量编译。
允许 M/batch 选择真正改变指令或资源的有限计划；同一计划复用相同产物。
权重 batch/group 和 cache/state 总容量属于稳定模型布局，与请求数区分。
Persistent worker 数在 prepare 查询并选定后进入 JIT 计划，device 使用 constexpr；
persistent 最大worker预算为编译常量，实际blockDim按请求任务槽数裁剪且不形成新JIT产物。不写死物理核数，也不预枚举核数组合。
边界 Copy/MMAD/Fixpipe 使用实际 extent；并不要求所有 Cube 参数都模板化。

JIT本身不会把参数结构的运行时字段变为常量。几何必须进入编译选项/模板并实际用于
device表达式；把成员改成`const`或把布局函数声明为`constexpr`不足以消除运行时除法。
反过来，编译器已知值不应再重复添加key：例如W8 macro的BM/BN由host合同唯一确定，
可直接使用该调度的编译期常量。变体数按实际不同配置计，不是各参数取值数量的乘积。
新增特化核对实际机器码、代码体积、冷编译时间与成对性能；常量循环不盲目强制展开。

### 请求规模与多进程复用

请求行数和 batch 不构成编译轴。W8A8 的 activation/scale GM pitch、attention/QLI
请求边界、mHC padded GM pitch、metadata 行循环均由运行时 extent 推导。W8A8 保留
8行广播粒度等有限指令计划，attention/QLI 保留既有 tile/K-split，mHC 保留真实 mixed
资源计划；所有入口保留 prepare 选定的constexpr最大worker预算，blockDim按运行时任务槽数裁剪；
host保证已发射actor有工作，删除冗余device空闲核return。

固定版本 DeepJIT 提供共享磁盘缓存与原子发布，未提供跨进程编译互斥。
项目在 `native/common/jit.cpp` 的冷准备流程按 DeepJIT 完整源/选项 digest 获取
`compile_locks/<digest>.lock`，拿锁后再次调用 DeepJIT，让它重查缓存再决定是否编译。
各进程分别加载自己的设备 handle；不同 digest 可以并行。锁文件保留，关闭 fd 或
进程退出释放锁；失败不发布产物，下一进程可以重试。已准备入口的热调用不获取锁。
使用同一可写本机共享 cache root 的八个 rank，因而可复用相同配置的产物。
共享编译锁现在位于 DeepJIT cache 层，供 kernel 和 PCH 共用；仍使用原 DiskCache。
CPU 多进程测试覆盖八进程去重、不同配置
并行、失败重试和编译进程被杀后的重试；实际设备启动资格另行记录。

DeepJIT 当前要求每份加载产物只有一个逻辑入口，混合 AIC/AIV 两段属于同一入口。
可以使用很薄的入口文件或有限的命名编译选项选择入口，共享可读的 C++ 实现；
不把完整流水塞进字符串，不要求每个模板组合都创建一套重复源码。

JIT 首次只编译实际使用的变体，可减少不必要的编译；**全集预编译不保证更快**。
例如 quant_grouped_gemm 现有一个编译单元可包含两种编码，若直接拆为两个 JIT 入口，
会增加前端解析次数。需要记录冷编译、缓存命中、全集预编译时间和实际 entry 数，
通过动态 extent/减少冗余实例控制成本，不先扩展 DeepJIT 的多入口 loader。

## 依赖、发布与缓存身份

- 项目 device 头使用带算子/公共目录前缀的尖括号 include，由 DeepJIT 递归跟踪；
  私有头仍属于自己的算子，公共 device 头不管理流水同步。
- CATLASS等含双引号include的第三方树不依赖该解析器递归跟踪，用固定版本加实际
  内容指纹记录其身份；SDK版本/构建身份同样显式记录。项目自有QLI不再依赖旧vendor树。
- 编译架构、优化级别、auto-sync 等来自统一默认值和算子明确声明的差异，
  不能因切换 DeepJIT 而隐式改变已有数值/同步合同。
- host `.so` 原子发布保持不变；device 二进制使用 DeepJIT 原子发布的 cache entry，
  不再复制成另一个总库。项目保留稳定源快照和资格清单，不重复实现 cache。
- runtime 的头 hash 在进程内缓存；开发修改源码后用新测试进程。已捕获 Graph 保留旧 handle，
  不通过覆盖源文件/二进制做进程内热替换。
- `--check-only` 继续只读清单，不创建 runtime 或初始化 NPU。
  当前 `compile_without_load()` 仍会构造 runtime 并发现设备/编译器，不能称为无 NPU 上下文编译。

## UB、设备能力和 AICPU

UB 查询不是接入门槛。项目不依赖 DeepJIT 的 UB 返回值；布局容量使用 arch2201 SDK/CATLASS
的资源定义并检查预算，实际 AIC/AIV 数仍查询并缓存。本地补丁记录在
`third_party/deepjit/SOURCE.json`，包括移除初始化时未使用的 UB 容量查询和 SDK PCH 支持。
布局直接采用 SDK 合同；没有 fallback 容量，也不为通过断言伪造查询结果。

AICPU bootstrap 的包部署失败单独处理，不阻塞 AICore 接入；当前保留已经使用的
grouped_gemm_metadata AOT 实现。静态 UB / SIMD 示例的目标指令限制也不属于编译缓存层阻碍。

## 实施与验收

先接入一项 vector 和一项动态 Cube，验证 device 修改不重链 host、项目头变化失效、
第三方指纹失效、缓存复用、冷缓存、预编译、Graph、编译失败保留旧产物。
同时检查 prepare 是否真正离开热路径，Graph 持有 handle，编译并发/变体总数有界。
基础通过后，再按 [全组件方案](native_refactor_plan.md) 分组改造。

kernel 数值、性能无回退及普通 msprof 任务 PMU / roofline 验收按实际任务阶段逐项执行。
性能只使用设备 kernel `Task Duration(us)`，不使用 msprof op / Event / Graph 区间计时。
DeepJIT 简化构建和开发迭代，不自动改善 device kernel 的访存、计算或同步效率。
