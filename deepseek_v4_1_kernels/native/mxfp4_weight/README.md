# Startup MXFP4 repack

AIV repack按实际K/N/panel/block/编码和worker计划准备DeepJIT入口；32列pack子块与group32 E8M0来自格式。

`format.h`命名nibble、LUT、FP16 exponent和sign-tag常量，并从位宽导出编码偏移。流水为一次LUT/index加载→压缩code查表→UB nibble重排→MTE3最终packed写入→scale编码→最终scale写入。一个slot的ready/reuse事件都在asc，不跨kernel共享。

## 本轮裸 API 与实际 JIT 方案

调用为 `MXFP4WeightPacker`→`mxfp4_pack`；UINT8 E2M1 `[N,K/2]` 与 group32 E8M0
`[N,K/32]`，输出 rank-INT4 N-inner 的 INT32 P 及 S/2（FP16 或 sign-tagged high byte）。
真实 scale 范围 104..143；CPU startup loader 已检查。K/panel 是 group32 整数，
panel 32..512；block N 为 64/128 且完整分块。不展开 GM 权重为 INT8。

| 参数 | 分类 | 原因 |
|---|---|---|
| K/N/panel_k/block_n/compact/workers | JIT 输入 | 绑定稳定的格式、物理 stride、UB 布局与实际 grid |
| row_bytes、rank/scale elements、各 offset | 编译期派生 | 从格式与 panel 推导，无重复 runtime packet |
| codes/scales/tables/P/S2 地址 | runtime 输入 | 固定地址；Graph 可原地更新输入 |
| job、尾部 panel 坐标 | runtime 派生 | 全 panel 合同，不编译 job 内容 |

迁移保留 32-column repack、所有 gather 次序、mask 和事件，不改变输出布局。
UB spans 按 `raw→half→index→rank→gather→acc→output→mask→LUT→source_ids→out_ids→scale_ids`
顺序，offset 为前一 span 末尾，容量分别为 `raw_elements` byte、`raw_elements*2`、
`raw_elements*4`、`raw_elements*2`、`rank_group*2`、`rank_group*4`、
`output_half_elements*2`、`rank_group*2`、`kLutBytes`、`rank_group*4`、
`output_half_elements*4`、`scale_elements*4`。均为 32-byte 对齐、原地址，跨度有 static_assert。
Scalar Select 的 half-zero packet 显式保留于 SDK arch2201 `TMP_UB_OFFSET`，容量 64 bytes；
不再由 SDK 临时 scratch helper 隐式获得。无 L1/L0/额外 GM workspace。

AIV 的 MTE2→V/load、V→MTE2/reuse、V→MTE3/store、MTE3→V/retire 均为各 pipe pair
独占 ID0。首轮 LUT import 后消费 load；每个 codes/scales phase 导入后解码，store 后
归还 UB；最后 MTE2/MTE3→S ID0 消费并退休尾部依赖。同步直接可见，无 queue/event pool。

删除 Tensor views、无参预枚举和 runtime 重复几何。数值以独立 E2M1 公式和目标格式
解码比对，并验证改变 codes/scales 的 Graph、canary、实际准备数及普通 msprof A/B。
本轮这些资格待执行，旧记录不作为新源码通过声明。

## PMU 驱动的空 actor 整理

普通 msprof 的完整混合面板在 K288/N128/panel288 上显示查表导入等待：仅有
4 个有效 32-column job，但固定预算的 40 个 AIV 都导入相同 LUT/index packet。
入口现在在初始化和首次 DMA 前让无 job 的 actor 退出；这些 actor 不拥有任何事件，
无跨核协议。有效 actor 的布局、指令及事件顺序不变。
大配置使用全部 worker 时执行原流水。该改动的数值/Graph/性能资格单独记录。

prepare 使用查询的固定 worker 预算；同一个入口工厂负责真实调用与提前编译，
key、device 步长和 persistent 发射核数均使用该预算。没有 job 的 actor 按空任务路径退出；
每个有效 job 的 tile、布局及流水不变。

## Gather 指令组织修正

开工前的 SDK C++ `Gather(count)` 在 arch2201 使用 NORMAL mask、128个16-bit元素的
完整 repeat 及单独尾部；迁移时采用的 C count overload 则每次进入/退出 COUNTER 模式。
`gather_panel` 恢复原 NORMAL repeat/tail 组织，仍使用公开裸 C API。
依据为安装 SDK 的 `kernel_operator_vec_gather_intf_impl.h` count 拆分及
`dav_c220/kernel_operator_vec_gather_impl.h`；C API 对照为
`npu_arch_2201/vector_compute_impl/asc_gather_impl.h`。

该私有纯向量阶段不拥有事件、DMA 或 scratch；前一个 count Cast/算术已恢复 NORMAL，
阶段显式选择完整或尾部 bitmap，并保持原返回 mask。panel 为32的倍数，scale gather
允许32/64/96个元素尾部；code/rank/output gather 均是整 repeat。没有改 tile、布局、
LUT、nibble 算法或事件。当前修改的构建、数值/Graph及性能资格尚待单独验收，不能据此
宣称真实 weight 对照中的变慢已经修复。
