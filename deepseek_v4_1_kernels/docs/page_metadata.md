# DSpark draft 页表元数据

`native/page_metadata/` 为纯 Ascend C 实现，不依赖 AscendFlow 编译。它同时生成
draft 的 CU、lengths、routed rows、KV 写入 slots，并更新 attention 实际读取的页。
`DraftAttention` 对每个请求读取 `[max(prefix-128,0), prefix+block)`；旧实现却翻译
整个最大上下文的页表。默认 1M 上下文、local batch8、block5、prefix16384 时，
页表翻译量由 65,552 项减为 16 项。跨页时会多一页，按设备 prefix 决定。

接口为 `ops.DraftPageMetadata`：输入连续 ND 的 `req_to_token:int32[R,C]`、
`full_to_swa:int64[P]`、`requests:int64[B]`、`prefix:int64[B]`、
`full_slots:int64[B*block]`；调用者预分配并传入 `cu:int32[B+1]`、
`lengths:int32[B]`、`table:int32[B,ceil(C/128)]`、`slots:int64[B*block]`、
`routed_rows:int32[1]`。所有非空输出的 `data_ptr()` 必须32B对齐，binding 在启动前
显式校验；输出不得与输入或彼此重叠。block 必须为正、CU 必须可用
INT32 表达。请求号0为 Graph dummy，length为0、slot为−1，页表不写；真实请求号、
prefix 和物理 token index 遵守分配器合同。API 无 batch 上限，较大 block 分块处理。

页表保留完整上下文的 shape 和稳定地址，不对应本次有效 KV fragment 的表项保留
原值；它们不能作为全上下文页表使用。每次 replay 重新读取 prefix 与物理映射，
支持 SWA 页回收后映射改变。没有将模型上下文缩小，也没有复用逻辑位置推断物理页。
每8个请求由一个核拥有，以保持 CU/lengths 相邻缓存行的单核写入归属。

consumer 的精确约束：`DraftAttention` 的 `copy_window_pages` 对零行 fragment
仍读取 clamp 后的页表整数，两个列号均限制在 `[0, columns-1]`；对应
`N.copy(valid_rows=0)` 不读取任何 KV。该保证来自 AscendFlow 的
[零行前缀访问合同](../../AscendFlow/docs/development/memory-contracts.md)，且实际
consumer 已用未使用表项为负 canary 的输入验证。SGLang `_bucket` 用 `torch.zeros`
一次性初始化**所有**页表整数，随后只原地更新有效页；因此未使用表项始终为已定义
的0或历史值，而不是未初始化内存。请求变为 dummy 时长度0与slot−1照常更新，
遗留表值仅允许被零行 fragment 读作元数据，不得导致 KV 访问。公共接口调用者
同样须先初始化整张表；不能用 `torch.empty` 的未初始化部分代替这个前提。

接口要求输出起始地址32B对齐，SGLang生产输出由Torch分配并满足此条件；每组8行的页表边界为
`8*columns*sizeof(int32)=columns*32` 字节，slots 边界为 `8*block*8` 字节，
CU/lengths 边界为32B。即使 columns=8194，row7尾部与row8首部也不共享32B写块；
组内非对齐片段由同核顺序写入。非32B对齐的公共输出view在binding直接拒绝。

SGLang 接入只改 `dsv41_draft.py`，target prefill 路径不变。
`DSV41_DRAFT_PAGE_METADATA_NATIVE=auto` 为默认：库内有新算子且 pool 提供真实
full-to-SWA mapping 时使用融合路径；`0` 用旧路径便于同口径 A/B；`1` 强制依赖，
缺少组件或映射时明确失败。旧不可变库可继续使用。

2026-11-06 在物理 NPU5 / 910B3 的独立验收通过：20组 eager/Graph，B0/1/8/9/33/65，
block1/5/6/129/257，C256/16512/1048832，每组5次改变请求、prefix 和物理 mapping。
覆盖 prefix0、127/128/129、16K、近1M、dummy 恶意无效位置、负 slots、
所有输出前后 canary 与未访问页表项保持不变。真实 DraftAttention 在 prefix
`(0,129)`、`(16383,16384)`、`(1048827,1048703)` 下，与旧完整页表输出逐位一致。
这是元数据与独立 attention 资格；完整八卡服务性能另行验收。

匹配 Graph event 区间，100 replay × 5轮中位数，单位 µs：

| B | block | 表容量 C | prefix | 旧整段元数据 | 融合元数据 |
|---|---|---|---|---|---|
| 1 | 5 | 1048832 | 16384 | 158.89 | 11.41 |
| 8 | 5 | 1048832 | 16384 | 490.01 | 12.59 |
| 33 | 5 | 1048832 | 16384 | 1595.59 | 13.23 |
| 8 | 5 | 1048832 | 1048576 | 484.41 | 12.69 |
| 1 | 5 | 16512 | 16384 | 107.18 | 11.21 |
| 8 | 5 | 16512 | 16384 | 141.40 | 12.50 |
| 33 | 5 | 16512 | 16384 | 190.21 | 13.25 |
| 8 | 129 | 16512 | 16000 | 290.42 | 54.21 |
| 8 | 257 | 16512 | 16000 | 405.31 | 96.35 |
| 8 | 257 | 1048832 | 16384 | 770.93 | 96.38 |

该输入的物理 full-token 页在4096页内重复，SWA mapping 动态变化；这是可重复的
独立元数据实验，不将绝对耗时替代真实服务的缓存分布或 profiler 结果。大 block
未见退化；服务 prefill 未改。当前按单算子无劣化验收，不再追加完整模型prefill统计复测。

同形状 B8/block5/C1048832/prefix16384 的 `msprof op --aic-metrics=Roofline`
结果如下。旧项仅测整表翻译的 Index，新项包含全部元数据，不能把两者当作同范围
加速比。表中 main-memory 字节直接取工具 PMU 字段，旧项为40核求和。

| 指标 | 旧 Index | 新融合元数据 |
|---|---|---|
| device task | 292.80 µs，40核 | 14.48 µs，1核 |
| `read_main_memory_datas(KB)` | 8721.125 | 8.500 |
| `write_main_memory_datas(KB)` | 512.125 | 2.875 |
| MTE2 ratio | 68.28% 核均值 | 7.91% |
| scalar ratio | 29.21% 核均值 | 73.09% |
| L2 read hit | 88.32% 核均值 | 36.76% |
| 工具 roofline 结论 | latency bound: pipeline caused | latency bound: pipeline caused |

这些操作以整数索引和搬运为主，浮点 arithmetic intensity 近零。用
`T >= max(bytes / bandwidth_peak, operations / compute_peak, dependent_pipeline_latency)`
分析时，旧 Index 的 MTE2 占用高但每核 active bandwidth 仅约1.10 GB/s；
main-memory 带宽字段40核合计约30 GB/s，L2 命中高，不能据 MTE2 占比宣称
HBM 带宽已饱和，也不能用此字段直接代替整卡实测 HBM 峰值。主要问题是大量
无效页索引及细粒度 gather 的依赖/流水开销。融合将本次页表访问和中间张量清除，
实测流量下降后，瓶颈转为单核 scalar 和同步的十余微秒固定成本。新项任务很小，
较低的带宽利用率并不表示还应继续增加同样的无用搬运。未给出无连续读峰值测量
支撑的 MFU/带宽效率百分比。

构建和验证入口（从仓库根目录；物理卡由调用者确认空闲）：

```bash
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.builders.native \
  --components page_metadata --output runs/metadata/build --jobs 2
ASCEND_RT_VISIBLE_DEVICES=5 ASCEND_DEVICE_ID=0 TASK_QUEUE_ENABLE=0 \
  deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests.operators.test_page_metadata \
  --physical 5 --library runs/metadata/build/libdsv41_kernels.so \
  --report runs/metadata/correctness.json
# 实际 attention consumer 比较，需要完整 kernel Python 环境
ASCEND_RT_VISIBLE_DEVICES=5 ASCEND_DEVICE_ID=0 TASK_QUEUE_ENABLE=0 \
  deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests.operators.test_page_metadata \
  --physical 5 --library runs/metadata/build/libdsv41_kernels.so --attention-only \
  --report runs/metadata/attention.json
ASCEND_RT_VISIBLE_DEVICES=5 ASCEND_DEVICE_ID=0 TASK_QUEUE_ENABLE=0 \
  deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.benchmarks.page_metadata \
  --physical 5 --library runs/metadata/build/libdsv41_kernels.so --matrix \
  --report runs/metadata/timing.json
```

性能入口的 `--profile native|baseline` 发出3次 isolated eager launch。msprof op 的
`--kernel-name='*draft_page_metadata_kernel*'` 选融合核，`--kernel-name='Index_*'`
选旧整表翻译；`--aic-metrics=Roofline --launch-count=1` 采集 PMU。
当前原始结果位于仓库忽略的 `runs/decode-opt-20261106/metadata/`。
