# 重构期间的统一 JIT host 接口

代码与命名遵循 [Ascend C 代码标准](CONVENTIONS.md)。
本文件描述现有共享 host 接口；参数进度表和旧设计中的状态不是本轮验收结论。
device 默认裸 C API，通用算子编译宏按操作命名；已有 `DSV41_*` device 宏属于待整改项。
共享层由集成者统一维护，单个算子任务不擅自扩展 common、构建器或公共 registry。

## 算子文件

- `binding.cpp`：保留 Torch Tensor 合同、stream 记录和 host tiling。
- `launch.h`：参数与 launch 声明，host/device 都使用的 POD 不包含 host stream。
- `launch.cpp`：该算子有限入口的选择与 DeepJIT 发射，统一 CMake 将其编进 host 扩展。
- 一个或多个 `.asc`：纯 device 实现，不含 host `<<<...>>>` launcher。
  每次编译恰好一个逻辑 kernel；可用命名宏选择入口，或者拆可读的入口文件。

## Kernel 与编译

```cpp
#include "jit.h"  // 仅 host 使用

// 以下是重构后的宏命名示意，源码与 host flags 必须一起整改；
// 不是当前 elementwise 源码可直接复制执行的完整编译配置。
// prepare/bind：width 为实际稳定几何，workers 从设备查询后的计划取得。
// 算子私有 thread_local registry 按 (width, workers) 保存这个 entry；
// 构造和拼接 flags 只发生一次。
auto entry = std::make_unique<native_jit::Kernel>(
    tag.c_str(), "elementwise/elementwise.asc",
    std::vector<std::string>{"--cce-auto-sync=off",
                            "-DRMS_NORM_WIDTH=" + std::to_string(width)},
    workers);
entry->prepare();

// 已绑定的热路径：只传地址和 live rows。launch grid 由 entry 持有。
entry->launch_persistent(stream, input_ptr, weight_ptr, output_ptr, rows);
```

`Kernel` 必须是 `static thread_local`：warm 路径只有按当前 device 取 handle，
不锁、不 hash、不读源码/磁盘。cold `prepare()` 在正确 NPU context 下串行调用 DeepJIT，
并拒绝在 Graph capture 内首次准备。也可显式取得 `entry.prepare()` 返回的 handle。
不要每次调用重新构造 Kernel。heads、head_dim、层 K/N、top-k、persistent worker 数和 tile 等稳定几何
可作为编译选项并在 device 端变为模板/constexpr；只按需准备实际使用的配置。
有效长度、路由、页表内容不进入 JIT key。Persistent worker/grid 在 prepare 查询并
确定后进入实际计划 key，device 使用 constexpr；所有入口以该固定预算 persistent launch，
不按请求规模裁剪发射核数。空 worker 安全退出；bind 后复用已准备入口，
热路径不拼接编译选项、不编译、不读取源码或磁盘。

算子提供 `precompile_<component>(...稳定几何) -> ()` Torch 注册；无几何参数时可为
无参函数，例如 CED 的 `launch.cpp`。该函数只 `.prepare()` 有限数据流变体或调用者指定的稳定几何，不做 device 运算、
不读取设备动态值，不预枚举几何笛卡尔积。
显式预编译由 `build --precompile-device --physical <id>` 使用，和生产共用缓存。
需要实际配置时使用 `--precompile-config <json>`：组件名映射到实际 kwargs 对象列表。
runtime 先按 Torch schema 检查全部组件的必需参数，再逐项准备；不在公共层设置模型
shape 默认值，不预枚举组合。算子的 bind/prepare 与离线调用使用同一入口选择。

bind 若需只准备实际所选变体，可在 binding 增加对应 prepare 入口，利用
`native_jit::PrepareOnlyScope` 复用已检查的 host launch/tiling 路径：
scope 内 `Kernel::launch` 准备 handle 并跳过发射。须检查这条 host 路径没有其他
GPU 运算或读取未写出的中间结果。Python `bind()` 在 capture 前调用 prepare 入口一次。

编译器默认保留 auto-sync；明确手管同步的算子逐 entry 添加 `--cce-auto-sync=off`。
GCC host 宏不会自动传到 Bisheng，有限 dtype/编码宏应在 flags 中显式传入。

## include 与外部依赖

项目 device include 使用 `<mhc/params.h>`、`<common/...>` 等算子前缀，
由 DeepJIT 递归跟踪；SDK 头使用 `<kernel_operator.h>`。device 源中不使用双引号 include。
第三方头中的双引号不批量重写：

- 使用 CATLASS 的 device 入口添加 `<common/catlass_identity.h>`，再 include `<catlass/...>`。
- QLI 只 include 本组件私有头和 SDK；旧 vendor QLI 不进入生产源码快照或搜索路径。

CATLASS identity 头由 builder 写进不可覆盖的源快照，不在工作树手工创建。
源快照的 `native/` 是编译 include 根，CATLASS include 已配置。
修改纯 device 源后重跑该组的 host build 会发布新源快照，host 未变化时不重链。
所有测试用新进程，`DSV41_NATIVE_DIR` 指向本组 output；JIT cache 默认在 output/jit-cache，
可用 `DSV41_JIT_CACHE_DIR` 改到本组独立目录。

## 基线与目录

改造前 Python/host/device 源快照位于
`build/refactor_baseline_20261107/source/deepseek_v4_1_kernels/`。
基线测试通过单独进程、该快照的 PYTHONPATH/cwd 与显式旧 `DSV41_NATIVE_DIR` 运行，
当前 loader 要求 ABI18：MXFP4 startup repack 删除了 `bn` 参数，grouped GEMM 的
geometry 字段改为原生 NZ 资源计划。ABI17 及更早版本必须重建，旧权重必须重新 repack。
ABI17 曾更换项目自有 QLI 的 Config/workspace；旧库测试使用匹配的冻结 loader。
可用的统一旧库目录是
`build/native_migration_final_20261107/`；已存的各组调优候选也可作额外对照。
旧源码与旧统一库未必是同一性能候选，报告须注明实际二进制路径和 SHA。

组名、目录与物理设备沿全组件方案。不要修改其他组、common、根 CMake 或 builders。
先报告可读性整改、实际编译数和数值/Graph，再做成对性能与 PMU 分析。
