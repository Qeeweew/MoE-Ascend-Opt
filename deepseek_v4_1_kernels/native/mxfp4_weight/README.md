# MXFP4 启动 repack，FP16 NZ C0=16

## Persistent blockDim 合同

按 (K/panel_k)×(N/kPackColumns)。
最大 worker 预算保持 constexpr，实际 blockDim 不进入 JIT key。通用规则见
[发射合同](../JIT_HOST_API.md#persistent-blockdim-合同)，本轮资格见
[验收记录](../../docs/native_refactor_validation.md#persistent-blockdim)。

`MXFP4WeightPacker(k,n,compact_scales=True)` 将 checkpoint UINT8
`[N,K/2]` 与 UE8M0 `[N,K/32]` 转成压缩 rank codes `[N/16,K,8]` 和 scale
`[N/16,K/32,16]`，供 native quant_grouped_gemm 使用。GM 权重保持4bit，
compact scale 每 K32/N16 元素1字节；没有常驻 FP16/INT8 展开。
旧 flat Tensor 顺序不同，须在启动时重新 repack。

N16 是 FP16 的硬件32字节 C0，不是可配置存储 stripe。原 block_n 参数已经删除。
panel_k 取32..512的 K32 整除块，只控制启动时 UB chunk；不同 panel_k 输出相同格式。
默认 K≤512 时使用整个 K，否则使用 gcd(K,512)；可以显式指定其他合法 chunk。
N 为64倍数，K为32倍数；UE8M0 E104..143保证有限、非零且精确的 FP16 S/2。

MXFP4 scale 默认保存自然 N16 顺序的 FP16 high bytes。E≥114 为 `4*(E-113)`；
E<114 为负 normal 标记 `4*(E-113)+168`，GEMM 通过 `LeakyReLU(-2^-10)` 恢复。
独立 FP16 scale 输出也保留；它用于 reference build，不改变 code 布局。

| 参数 | 分类 | 含义 |
|---|---|---|
| K/N、panel_k、compact、workers | bind-stable JIT | 实际 stride、启动 UB chunk、编码和查询后的 persistent grid |
| row_bytes、各 element/offset、gather indices | 编译期/准备期派生 | 只由格式和 chunk 得出 |
| codes/scales/tables/P/S2 地址 | runtime | Graph 固定地址，内容可更新 |
| job 坐标 | device 派生 | 不按内容编译，不裁剪 worker 预算 |

一次 LUT/index 导入后，AIV 持续处理 N16/K chunk：压缩 code 查表、UB nibble 重排、
连续最终 code 写入、scale 向量编码、最终 scale 写入。没有 job 的 actor 在首次 DMA 前退出。
code 使用一个连续 DMA；compact scale 的奇数 K32 行通过 byte-aligned store 写精确长度。
所有 checkpoint 值的转换为向量工作，不用 Scalar 读取权重或 scale。

UB 按 `raw→half→index→rank→gather→acc→output→mask→LUT→source_ids→out_ids→scale_ids`
顺序，容量与 offset 位于 `mxfp4_weight.asc`，由 `format.h` 计算表大小。
不使用 L1/L0 或额外 GM workspace。Scalar Select 的64字节 half-zero packet 仍使用
显式 SDK `TMP_UB_OFFSET`；全部静态跨度在编译期检查。

MTE2→V/load、V→MTE2/reuse、V→MTE3/store、MTE3→V/retire 各 pipe pair独占ID0。
每个导入紧跟消费；最终 store 后归还 UB，退出时退休 MTE2/MTE3→Scalar 的末次依赖。
没有 Tensor/queue/event pool。`gather_panel` 只拥有 NORMAL-mask 完整 repeat和尾部，
不隐藏 DMA、scratch 或事件；依据安装 SDK 的 arch2201 Gather 合同。

Resident checkpoint 调用方已改成独立选择启动 K chunk，不读取 GEMM 的 PACK_N/PANEL_K。
加载在 Graph 外完成，输出地址保持稳定；新接口需要重新构建扩展并重启进程。

## 验证

本轮按 CPU 独立目标格式逐字节验证全部 nibble、E104..143、K32/64/96/160、
真实 gate/up 与 down shard；同一 Graph 原地改变 codes/scales 后再次逐字节比较。
compact/FP16 两种输出的最终产物验收记录在 grouped GEMM 的本轮结果中。
两种输出各14例通过；本组件可执行源码与已验收的 repack 产物完全相同，格式检查复用。
接入补验的 compact 14例及110项 repack→GEMM eager/变更 Graph 通过；
Resident loader 的 TP 切片与全局专家编号检查通过，详见 grouped GEMM 的接入验收记录。
