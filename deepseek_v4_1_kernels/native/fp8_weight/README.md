# Dense E4M3FN / E8M0 weight decode

## Persistent blockDim 合同

按 ceil(rows/kTileRows)×ceil(cols/kTileColumns)。
最大 worker 预算保持 constexpr，实际 blockDim 不进入 JIT key。通用规则见
[发射合同](../JIT_HOST_API.md#persistent-blockdim-合同)，本轮资格见
[验收记录](../../docs/native_refactor_validation.md#persistent-blockdim)。

`FP8Weight.convert`→`fp8_weight`。连续 codes `[N,K]` UINT8，scales
`[ceil(N/32),ceil(K/32)]` UINT8，每个 32×32 tile 共享 E8M0 scale；输出 BF16。
与 Engram 的每行 group32 scale 合同不同。软件 LUT 解码，不依赖 910B 原生 FP8 cast。

## 本轮方案与参数

保留 32×128 tile、UB 布局、尾块 padding 与 FP32→BF16 舍入顺序，替换为直接地址
与公开 C API。删除 Tensor views、无参预枚举准备和重复的 runtime 几何。

| 字段 | 分类 | 用途 |
|---|---|---|
| `FP8_WEIGHT_ROWS/COLS/WORKERS` | JIT 输入 | 当前 compressed shard 的实际物理 shape、stride 和选定 grid |
| 32×128 tile、scale group、LUT 和 UB offsets | 编译期派生/格式常量 | `format.h` 与 device 布局，未改变分块 |
| codes/scales/output/LUT/group-offset 地址 | runtime 输入 | 绑定生命周期内稳定；内容可在 replay 前更新 |
| row/column tail | runtime 派生 | 实际 tile 边界，不另编译尾块入口 |

`precompile_fp8_weight` 需要实际 rows/cols/workers。首次准备在捕获前；热路径和 replay
不编译。checkpoint loader 的 chunk 是实际编译配置，不预展开所有 shard 大小。

## 内存表

UB span 按下列顺序紧接分配，offset 是前一 span 的结尾；全部 32-byte 对齐，
精确公式为 device 内 `kRaw..kGroups`，总容量有 static_assert。无 L1/L0/GM workspace。

| buffer | 起始 offset | capacity bytes | 生命周期/别名 |
|---|---|---|---|
| raw | 0 | 4096 | MTE2→byte conversion；每 tile 初始化被读取 padding |
| half | raw 结尾 | 8192 | byte→half→index |
| index | half 结尾 | 16384 | offset conversion→Gather |
| FP32 value | index 结尾 | 16384 | Gather→scale multiply→BF16 |
| BF16 output | value 结尾 | 8192 | Cast→MTE3 |
| raw scales | output 结尾 | 32 | MTE2→conversion |
| FP32 scales | raw scales 结尾 | 128 | LUT gather→broadcast gather |
| scale vector | scales 结尾 | 512 | Vector multiply |
| LUT | scale vector 结尾 | 2048 | 一次加载后常驻 |
| group offsets | LUT 结尾 | 512 | 一次加载后常驻 |

## 事件与流水

| actor | producer→consumer | ID | 生命周期 |
|---|---|---|---|
| AIV | V→MTE2 | 0 | padding 清零退休后导入当前 tile |
| AIV | MTE2→V | 0 | LUT 初次与每个 code/scale import 分别发布并消费 |
| AIV | V→MTE3 | 0 | BF16 结果发布并消费 |
| AIV | MTE3→V | 0 | 写回后等待，之后才覆盖 scratch/output |
| AIV | V→S | 0 | 末轮 consumer 退休 |

首轮导入 LUT/offset；稳态清 padding→导入→code/scale decode→multiply→RNE BF16→store。
每次通知均有消费，退出不额外发布 reuse token。入口显式设置 byte padding=0。
无队列、隐式 scratch、动态事件或同步包装，auto-sync 关闭。

## 验证范围

独立 FP8 数值参考、32×32 scale、行列 tail、非默认 stream、changed-input Graph
与输出 canary。普通 msprof 设备任务 A/B 在数值/Graph 后执行。
本轮尚未完成设备验证；历史记录不赋予本轮源码资格。
