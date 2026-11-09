# Native 初始化所有权

适用于 CANN 9.1 / arch2201。代码要求见 [Ascend C 标准](../native/CONVENTIONS.md)。
每个入口、每类 actor 的状态由一个明确位置初始化；不依赖前一个 kernel 的寄存器状态，
不在入口和私有 pipeline 内重复写同值默认状态。

## SDK 实际行为

依据安装 SDK 及 `reference/cann-source/asc-devkit-public-v9.1.0/` 中的
`impl/basic_api/kernel_utils_base.h::InitSocStateImpl`，arch2201 执行：

| actor | 默认状态 |
|---|---|
| AIC/AIV | `set_atomic_none()`、`set_mask_norm()` |
| AIC | Load3D boundary 清零、padding 清零 |
| AIV | 两个 vector mask 字恢复为全有效 |

它不初始化数据 buffer，不建立 event/跨核协议，也不设置 FLOAT IEEE 位、Fmatrix、
Load3D repeat 或 FIX ND/quant 状态。不能据此删除这些必要设置。

`impl/basic_api/dav_c220/kernel_operator_common_impl.h::SetSaturationFlagImpl`
表明 `SetSaturationFlag<FLOAT>(false)` 设置 CTRL bit48=1；与上述默认初始化不重复。
需要保留 Inf/NaN 语义的入口必须维护该状态，不能仅凭函数名认为它是多余饱和操作。
是否需要它由该入口的数值合同决定，不给所有 kernel 无条件追加。

## 实现规则

- 不使用 TPipe/TBuf/Queue，因此不能再把初始化职责记给 TPipe 构造函数。
- 默认初始化放在入口或唯一 actor 初始化阶段，二者择一；拆到私有头不改变所有权。
  Cube 阶段若已由入口建立默认 padding/boundary，就只设置自己的非默认矩阵/FIX 状态。
- 使用裸初始化指令时列清其实际覆盖状态，与 SDK 调用不能重复执行同一套设置。
- 阶段内 mask 恢复、首次会被读取的 padding 清零、非默认寄存器更新及必要同步仍须保留。
- 初始化、buffer 初始化、事件首次状态和退出退休分别审查，不能用一个“初始化完成”代替。
- MMAD 后是否需短矩阵依赖，查目标 SDK/硬件和具体调用链；既不盲删，也不重复叠加。

## 组件审查与验证

每个组件 README 列出实际入口/actor、初始化位置、状态值与来源。重点检查 mixed
Cube/Vector、mHC 的多入口、QLI score/merge，以及连续调用和 Graph replay。
修改后用独立数值、跨入口交错、改变输入后的 replay 验证；针对实际改动检查状态恢复。

旧表中的“唯一 TPipe 所有者”和初始化整改性能通过记录不再描述当前实现。
历史文档已存入仓库根 `runs/native_docs_archive_20261108/`；原始实验目录保留，
当前版本资格按 [验收记录](native_refactor_validation.md) 单独确认。
