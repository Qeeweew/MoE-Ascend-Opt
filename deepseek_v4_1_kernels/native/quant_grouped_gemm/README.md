# Quantized grouped GEMM / 910B

FP16 activation/output、FP32 accumulation，group32 signed INT4 或 MXFP4 rank 权重。
GM 中权重始终四位压缩；生产 MXFP4 scale 使用 interleaved FP16 high bytes，
负 normal 表示 tagged subnormal，解码时乘 `-2^-10` 恢复。
独立 FP16 MXFP4 scales 仅由显式 reference build 开启。

`ops/quant_grouped_gemm.py` → `binding.cpp` 检查连续布局、dtype、workspace 与
实际 mixed-core 数量。K 是 32 的正倍数且不超过 UINT16_MAX（ND2NZ source stride）；
N 是 64 的正倍数。超出字段范围在 host 拒绝，不再逐行复制宽 stride。
compact routing 的有效 expert、行范围和空路由在设备上读取；未路由输出不写。
Graph 保持 activation/weight/route/output/workspace 地址，允许原地改变内容与有效行数。

## 本轮方案与参数

保留原 storage policy、UB/L1/L0 地址、双槽、micro-K、scale correction、任务 swizzle、
单 panel lookahead 与事件次序。替换 Tensor views 和指令包装，不改变算法或分块。
`layout.h` 持有 constexpr 布局，`schedule.h` 持有 compact-route cursor，
`decode_pipeline.h` 与 `cube_pipeline.h` 分别拥有 AIV/AIC 完整流水。

| 参数 | 分类 | 来源与用途 |
|---|---|---|
| `QUANT_GMM_K/N/PACKED_K/STEP_K` | JIT 输入 | 实际权重与选定 plan；循环和物理 stride |
| `QUANT_GMM_BM/BN/ENCODING` | JIT 输入 | 实际 tile、N/K 归属与解码格式 |
| `QUANT_GMM_EXPERTS/WORKERS` | JIT 输入 | expert 容量和 prepare 查询确定的 persistent grid |
| `PanelShape` 的 panels/chunks/rows/各 byte 数 | 编译期派生 | 由上面常量计算，无 runtime geometry 副本 |
| 六个 GM 地址 | runtime 输入 | 同一绑定内保持地址；内容可在 replay 前原地更新 |
| active expert、valid rows、panel generation、尾块 M/K | runtime 派生 | 从 live route 与循环位置得到；Cube extent 不形成额外入口 |

只编译实际 binding 使用的配置；九种合法 storage capacity 是 host 选择域，
不是启动时枚举表。冷准备入口数和耗时须以本轮实际 JIT 记录为准。

## 内存表

下表 `P=Layout<BM,BN,encoding>`、`S=PanelShape<P>`、`slots=2`，偏移均为 bytes。
所有地址沿用原实现；局部指针直接绑定地址空间。

| buffer / 空间 | offset bytes | capacity bytes | 对齐 / 所有权与复用 |
|---|---|---|---|
| compressed input / UB | `slot*P::CodeCapacity` | `P::CodeCapacity` | 32；MTE2→V，raw credit 后覆盖 |
| raw scale / UB | `P::ScaleOffset+slot*P::ScaleSlotBytes` | `P::ScaleSlotBytes` | 32；独立 scale credit |
| expanded scale / UB | `P::ScaleOutputOffset` | `S::scale_bytes` | 32；compact byte decode→scale multiply |
| high-byte mask / UB | `P::HighMaskOffset` | 256 | 32；常驻 mask |
| absolute / UB | `P::AbsoluteOffset` | `P::MicroBytes` | 32；MXFP4 correction scratch |
| threshold / UB | `P::ThresholdOffset` | 256 | 32；常驻 +4 FP16 bits |
| decoded / UB | `P::DecodedOffset+slot*P::DecodeCapacity` | `P::DecodeCapacity` | 32；V→MTE3，output credit 后覆盖；INT4 沿用 correction scratch overlay |
| activation / L1 | `slot*P::A1Bytes` | `P::A1Bytes` | 32；MTE2→MTE1；首次读取的 padding 初始化 |
| weight / L1 | `2*P::A1Bytes+slot*P::B1Bytes` | `P::B1Bytes` | 32；MTE2→MTE1 |
| activation / L0A | `slot*P::A0Bytes` | `P::A0Bytes` | 512；MTE1→M |
| weight / L0B | `slot*P::B0Bytes` | `P::B0Bytes` | 512；MTE1→M |
| accumulator / L0C | 0 | `P::Rows*P::Columns*4` | 512；M→FIX，unitFlag 2/3；M footprint 改变先退休 FIX |
| decoded panel / GM | `(core*2+slot)*S::workspace_panel_bytes` | `S::workspace_panel_bytes` | 32；两个 AIV 写入不重叠 N/K 分区，AIC 读后归还 credit |

UB 使用此组件审查过的物理 arena：无 TPipe、KFC/ROC、printf、SIMT 或隐式 scratch。
容量与静态重叠由 `layout.h` 的 static_assert 检查，不查询设备 UB 容量。

## 本地事件与跨核事件

| actor | producer→consumer | ID | 保护对象、首轮、复用和退出 |
|---|---|---|---|
| AIV | MTE2→V / V→MTE2 | raw `slot` / scale `2+slot` | 首次 load 无需 reuse；每个 ready 被 compute 消费；未知长度最终 credit 显式消费 |
| AIV | V→MTE3 / MTE3→V | `slot` | decoded output；前两槽无 reuse；尾轮不发布无后继 credit |
| AIV | MTE2→S / MTE3→S | 7 | 消费最后 credit 后退休实际使用 pipe |
| AIC | MTE2→MTE1 / MTE1→MTE2 | activation `slot` / weight `2+slot` | 前两槽不等待 reuse；末 panel 不留无人消费 token |
| AIC | MTE1→M | `slot` | L0 operand ready 即发即等 |
| AIC | M→MTE1 | `3+slot` | MMAD 后 operand reuse；退出消费仍存活的两个槽 |
| AIC | FIX→MTE1 | 5 | M footprint 改变前退休旧 FIX |
| AIC | MTE1→S / S→MTE1 | 6 | matrix-state 改变与发布 |
| AIC | S→FIX | 0 | 首次 ND state 发布 |
| AIC | MTE2/MTE1/M/FIX→S | 7，各自 pipe pair | 四条原有退出依赖，包含尾部 consumer |
| 两个 AIV→AIC，mode2 | MTE3→MTE2 | ready 0/1 | 两个生产者均写回 GM 后，AIC 才读取相应 panel |
| AIC→两个 AIV，mode2 | MTE2→MTE3 | free 2/3 | AIC 读完归还，下一轮覆盖前消费；未知 route 退出消费尾 credit |

首轮 AIV 导入压缩输入；稳态 Load(s)→Store(s−2)→Decode(s−1)。AIC 保留
Compute(s−1)→Load(s) 的 lookahead；空 actor 不创建 token。最后消费实际存活的
reuse credit 后退休各 pipe。所有 set/wait 和跨核 flag 在调用处可见，auto-sync 关闭。

## 删除项与验证

删除 `AsTensor`、LocalTensor/GlobalTensor views、runtime `PanelShape(Config)`、
同步同义词和 `CopyWideActivation`；宏、flags 和 device 统一为 `QUANT_GMM_*`。
Torch namespace 与 Python 包边界保留。

验证使用独立 FP64 dot/scale 参考，覆盖 INT4/MXFP4、6 token、较大 M、tail、空路由、
多种合法 K/N、非默认 stream、changed-route Graph 与 workspace canary。
`test_quant_grouped_gemm_large_stride` 只对最大合法 stride 做设备验证，对超范围检查 host 拒绝。
本轮构建、数值、Graph 和普通 msprof A/B 尚待执行；历史 Event/Graph/msprof-op 数据
不作为本轮不回退结论。修改前源码身份保存在 `runs/native_conventions_20261108/before.json`。
