# V4.1 / 910B 原生算子

详细 `.asc` 与命名标准见 [统一规范](CONVENTIONS.md)，JIT 接口见
[host 合同](JIT_HOST_API.md)。
device 默认使用裸 Ascend C API；C++ 用于模板、constexpr 和代码组织，
不强制 Tensor/Queue 包装。通用算子宏按操作命名，不加 `DSV41` 模型前缀。
当前编译边界见[参数表](PARAMETERS.md)，设备资格与性能结论见[验收状态](../docs/native_refactor_validation.md)。
完整组件清单只有 [components.json](components.json) 一份，CMake 和 Python builder 共用。
不恢复已弃用的 AF grouped GEMM 或单专家入口。

CMake 构建 C++20 host 扩展与 AICPU metadata；DeepJIT 编译、缓存、加载 AICore。
`launch.cpp` 定义数据流与实际使用的稳定几何配置，`.asc` 只包含 device 实现。
bind稳定且影响代码生成的维度进入JIT key并用于constexpr；persistent worker数在
prepare查询并确定后同样成为编译期计划，launch grid须匹配。有效长度和路由保持
runtime。bind/prepare或显式预编译在Graph捕获前完成，热路径直接发射。

各算子私有 pipeline 持有其事件与缓冲；公共头只包含共享数据合同、资源定义和无状态计算。
实际分块范围与分配容量分开，实际核数由设备查询，设备动态元数据在 replay 中读取。
规范、流水和资格的完整计划见 [重构方案](../docs/native_refactor_plan.md)。

重构正在进行。每个组件的 entry 数量、数值/Graph 资格与成对性能以该组件 README
和最终验收记录为准；历史模板清单与旧二进制的测试结果不能作为新实现的资格。
所有构建与测试使用分组目录，host 二进制、device 源快照和 JIT 产物均按不可覆盖路径发布。
