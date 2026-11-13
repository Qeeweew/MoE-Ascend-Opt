# Engram E4M3FN / E8M0 gather-decode

## Persistent blockDim 合同

按 rows。
最大 worker 预算保持 constexpr，实际 blockDim 不进入 JIT key。通用规则见
[发射合同](../JIT_HOST_API.md#persistent-blockdim-合同)，本轮资格见
[验收记录](../../docs/native_refactor_validation.md#persistent-blockdim)。

`EngramTable.bind`→`prepare_engram`→`engram_gather`；codes `[vocab,width]` UINT8，
scales `[vocab,width/32]` UINT8，ids INT64，out `[*ids.shape,width]` BF16。
width 是 32 的正倍数。codes/scales 可驻 HBM 或实际注册的 host memory。
负数/越界 ID 输出零；命中行通过两个 256 项 FP32 codebook 解码，FP32 multiply 后
RNE 转 BF16。压缩表不预展开。NaN/Inf 和 signed-zero 以独立 decode 参考验收。

## 本轮方案与参数

沿用 256-element tile、布局、raw/packed 生命周期与事件顺序，改成裸 C API 和
一次绑定的 typed pointer。删除 LocalTensor/GlobalTensor、地址 view helper 以及
runtime 重复几何；`bind` 准备实际配置，constructor 不猜测 ids 容量。

| 字段 | 分类 | 原因 |
|---|---|---|
| `ENGRAM_VOCAB/WIDTH/WORKERS` | JIT 输入 | 压缩表物理 stride 与查询的 worker budget |
| group32、256 tile、512-entry LUT、byte offsets | 编译期派生/格式常量 | `format.h` 是唯一布局来源 |
| codes/scales/ids/out/LUT 地址 | runtime 输入 | 捕获前固定地址；host registration 与分配必须存活 |
| ID 值、有效性、tile tail | runtime 派生 | 允许 replay 原地修改 ids 和压缩内容 |

rows 为 runtime extent；只准备实际表几何和 worker budget。Graph 捕获与 replay 不分配、不编译；
新容量须先 bind/预热。`precompile_engram` 要求实际几何，不枚举组合。

## 内存表

偏移与 byte 容量来自 `DecodeLayout`；所有 span 至少 32-byte 对齐且不重叠。

| UB buffer | offset bytes | capacity bytes | 活跃区间 |
|---|---|---|---|
| raw codes + scales | `raw` | `raw_bytes=512` | MTE2 import→两次 byte Cast |
| half conversion | `half` | `half_bytes=512` | byte→half→INT32 index |
| indices / expanded scale | `offsets` | `vector_bytes=1024` | LUT index；读取完后别名 expanded scale |
| value / scale | `value` / `scale` | 各 `vector_bytes=1024` | codebook gather→multiply |
| packed output | `packed` | `output_bytes=512` | BF16 Cast→MTE3 |
| codebook | `lookup` | `codebook_bytes=2048` | 一次 MTE2 import 后常驻 |
| group offsets | `groups` | `group_offsets_bytes=1024` | 格式常量向量，常驻 |

无 L1/L0/GM workspace。保留 raw 起始 bank phase，不挤压 224-byte padding。

## 事件表与主流水

| actor | producer→consumer | ID | 首轮、发布/消费、复用与退出 |
|---|---|---|---|
| AIV | MTE2→V | lookup 1 / raw 0 | LUT 一次发布；实际有效 ID 的 raw import 才发布，各自当场消费 |
| AIV | V→MTE2 | 0 | 后继有效 import 前才发布/等待；之后必有 DMA→ready→V→store 链 |
| AIV | V→MTE3 | 0 | 每个 packed tile 发布/消费 |
| AIV | MTE3→V | 0 | 仅有后继 tile 时发布/消费；下一 Cast 前退休 |
| AIV | MTE3→S | 0 | 最后 store 退休；覆盖 raw/packed 的尾部 consumer 链 |

首次导入 LUT、生成 group offsets，然后逐 ID/tile 导入压缩字节、解码并写回。
全无效 ID 不发布 raw credit；后续全无效时不会留下裸 MTE2 wait。各 pipe pair
独立拥有静态 ID，无 TPipe、event pool 或同步改名层，auto-sync 关闭。
入口显式恢复 byte padding 为零，避免依赖前一 kernel 的寄存器状态。

## 验证范围

独立参考覆盖 65,536 encoding 组合、无效 ID、tail、不同合法宽度、HBM 与注册 host
实际读取、非默认 stream、changed-input Graph、地址与注册生命周期、重复 dispatch。
本轮源码尚未完成这些验证与普通 msprof A/B；旧产物结果不作为本轮通过结论。
