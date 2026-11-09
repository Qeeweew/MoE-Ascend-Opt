# Native 迁移范围与合同

目标为 DeepSeek V4.1 / Ascend 910B3。详细实现规则见
[Ascend C 标准](../native/CONVENTIONS.md)，执行步骤见
[重构方案](native_refactor_plan.md)，资格见 [验收记录](native_refactor_validation.md)。
当前没有按最新标准完成全部组件验收，不能从历史 AOT 或中间候选的结果推断完成。

## 实现与构建

- AICore 使用固定版本 DeepJIT；CMake 统一构建 host 扩展，AICPU metadata 暂留 AOT。
  组件清单只有 `native/components.json` 一份，构建方式见 [build.md](build.md)。
- device 默认裸 C API。稳定且参与代码生成的 shape/stride/tile/worker 参数直接进入
  JIT；live 行数、路由、长度和页表内容保留 runtime。只准备实际配置，不枚举组合。
- prepare/bind 在捕获和热循环前完成准备、分配与预热；热调用和 Graph replay 不编译。
  不再使用“bind 永不编译”或“部署不需要任何编译工具”的旧 AOT 描述。
- 生产调用不依赖 AscendFlow/xDSL/Z3，不维护双 backend 或自动 fallback。
  旧 AF 可以作为明确版本的离线对照，不能接回生产。

## 算子边界

全部 native 组件都在审查范围，包含既有 `quant_grouped_gemm`；它保留已有有效算法和
调度，不因代码整理无故改 tile/布局/lookahead。已弃用 AF grouped GEMM 与单专家入口
不迁移、不恢复。QLI 使用项目自有实现，不依赖 vendor kernel。

通用算子按操作命名，不加 `DSV41` 等模型前缀。私有布局、流水和同步由组件拥有；
公共头只提取实际共享的纯操作。不引入 TPipe/TBuf/Queue、动态 event ID 或同步同义词包装。
不支持的 dtype/layout、字段范围和对齐在 host 排除，不写不存在场景的 device 兜底。

## 数值与 Graph

先核对实际调用，再与独立参考验证 dtype、scale、clamp、舍入、累加及状态语义。
覆盖实际 decode/prefill、6 token、较大 M 和合同内尾块/空任务；Graph 验证稳定地址，
并在更新输入、权重、路由或请求状态后 replay。不能只比较旧 kernel 的输出。
测试入口见 [tests/README.md](../tests/README.md)，不修改 SGLang/sgl-kernel-npu 源码。

## 性能与历史证据

只用普通 msprof 的 kernel `Task Duration(us)` 做同条件 A/B，不用 msprof op、
host/Event/Graph 区间判性能；1% 以内按用户要求忽略。任务 PMU/roofline 区分有效与
补齐计算、GM 前端流量和物理 HBM，未知指标不编造。

旧 ABI15/AOT、固定实例数、编译耗时和 Graph/Event 性能流水账已移至仓库根
`runs/native_docs_archive_20261108/native_migration.md`。它们只解释历史产物，
不是新代码的用法、支持范围或通过结论；原始数据仍在各 `runs/` 实验目录。
本页不声称完整模型质量、跨 batch 一致性或端到端推理已验收。
