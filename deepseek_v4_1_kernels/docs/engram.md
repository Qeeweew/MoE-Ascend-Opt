# Engram host 查表：910B3 实测与接口

当前已实现并验证的是 **E4M3FN + E8M0 压缩表的 gather / 软件解码**。
910B3 可以在 Ascend C kernel 中直接读取 registered host memory，输出 BF16，
并支持 NPU Graph replay。没有整表展开，也不依赖 910B 原生 FP8 指令。
hash/history、Engram gate 和全模型接入由其他算子承担；这里的通过状态不是全模型验证。

## 行结构和接口

每张表保持 checkpoint 的两个连续 raw-byte 数组：

```text
codes:  uint8 [vocab, 256]    # E4M3FN 编码，每行 256 B
scales: uint8 [vocab,   8]    # E8M0 编码，每 32 个值一个 scale
ids:    int64 [...]          # NPU，连续；通常 [tokens, 24]
out:    BF16  [..., 256]     # NPU，连续
```

每个有效 ID 的结果为 `BF16(FP32(decode_e4m3(code) * 2**(scale - 127)))`。
E8M0 的 255 和 E4M3FN 的 127/255 按 NaN 处理；只保证 NaN 等价，不保证 NaN payload。
负零保留，溢出按 FP32 乘法再转 BF16 的结果处理。负 ID 或 `id >= vocab` 输出正零，
不访问表。行偏移使用 int64，已通过超过 2 GiB 的 codes 行地址实测。

```python
import torch
from deepseek_v4_1_kernels.ops.engram import HostBuffer, EngramTable

# 初始化阶段；加载器直接向两个 tensor 写入压缩 checkpoint 字节。
codes = HostBuffer((vocab, 256), device=0)  # 默认 anonymous mmap + 注册
scales = HostBuffer((vocab, 8), device=0)
codes.tensor.copy_(raw_codes_cpu)
scales.tensor.copy_(raw_scales_cpu)
table = EngramTable(codes, scales, library=".../libdsv41_kernels.so")

# 执行阶段；out 可由调用者一次分配并在 eager / Graph 中复用。
out = torch.empty((*ids.shape, 256), dtype=torch.bfloat16, device=ids.device)
table.gather(ids, out)

# 所有含上述地址的 Graph 都销毁后，释放 host backing。
codes.close()
scales.close()
```

`HostBuffer(..., allocation="acl")` 使用 `aclrtMallocHost`，作为另一种显式分配方式。

多进程共享表使用 `HostBuffer.from_shared_fd(fd, shape, device=...)`：native owner
复制 fd、`MAP_SHARED` 并在当前 rank 的设备上注册；原 fd 可在所有 rank 映射后关闭。
各 rank 注册同一个 memfd 的物理页，不能为每个 rank 创建一张匿名表。
模型补丁由 TP rank 0 创建 codes/scales 两个 memfd，广播 `(pid, fd)`，其他 rank
通过 `/proc/<pid>/fd/<fd>` 映射。各 rank 只加载自己的行分片，完成后 CPU barrier，
forward 直接查本地请求的完整表，不进行 Engram 输出的 DP gather 或规约。
两进程分别绑定物理 NPU2/3，实际模型加载入口、远端行读取、主机行更新后的同一
Graph replay 已通过；两 rank 的 backing inode 一致。完整 188.8 GiB 表在八卡模型
中的加载及 PSS 验收另行记录，不能由小表结果外推完成。
`EngramTable` 也接受相同 shape 的 uint8 NPU tensors，供 HBM 对照；不会静默搬运整表。
两种分配都经 `aclrtHostRegisterV2(flags=0x10000002)`，即当前 CANN ABI 的
`ACL_HOST_REG_MAPPED | ACL_HOST_REG_PINNED`，随后通过 `aclrtHostGetDevicePointer` 取得设备地址。
64 KiB 和 2.06 GiB backing 上上述 API、unregister/free 返回码均为 0。

## Ascend C 实现和资源合同

`native/engram/engram.asc` 的依据是本地 `asc-devkit-public-v9.1.0` 的公开 API：
`DataCopy` / `DataCopyPad`、`Cast`、`ShiftLeft`、`Gather`、`Mul` 及 `TPipe` hard events。
没有复用只在 A5 开启的 native FP8 cast。

每个 AIV block 启动时将 256 项 FP8 解码 LUT、256 项 E8M0 scale LUT 和 group offsets
从 HBM 放入 UB。每次收集一行 256 B codes 和 8 B scales；字节转整数后用 UB `Gather`
做软件解码，FP32 相乘，最后转 BF16 写 HBM。UB 使用约 7.5 KiB/block。
最多发射 40 个 AIV blocks，按步长继续处理任意更多行；40 是调度并行度，不是 batch 上限。

显式依赖包括 MTE2→V、V→MTE3、MTE3→V，和 **V→MTE2**。
最后一项保证下一行 DMA 不覆盖仍被当前行向量指令读取的 raw buffer。
初始实验实现缺少这个方向，表现为同一 block 中后续行的 scale 污染前一行；已修复，
65,536 种 FP8/scale 编码组合全部通过。

## Stream、Graph 和生命周期

- launcher 在调用者当前 NPU stream 上异步提交；不在每次 gather 内同步。
- Torch-NPU 扩展在实际 consumer stream 上为 IDs、output、LUT/group tensors
  和 HBM 对照表记录 allocator 生命周期，Python 只传 Tensor。
- **Graph owner 必须强引用 table、两个 HostBuffer、IDs、output 及相关稳定地址 buffers，
  保持到最后一次 replay 完成且 Graph 销毁之后。** `record_stream` 不代替 Graph 的对象所有权。
- capture / replay 期间不得 resize、unregister、close 或替换表 backing；修改 IDs 或压缩字节
  必须先完成前一轮 reader，并通过 stream/event 或同步建立下一轮依赖。
- `HostBuffer.close()` 在对应 NPU 上同步所有 stream，再 unregister/free，支持重复调用。
  它使已经提交的 reader 安全完成，但 **close 后重新 replay 旧 Graph 是禁止的调用方式**。
- Python wrapper 在 eager 再次访问已关闭 buffer 时明确报错；原生 Graph replay 没有 Python
  检查，因此不能用这个检查取代上述 owner 合同。不依赖析构时机隐式释放大表。

## NUMA 放置和容量边界

实测 physical NPU2 的 PCI NUMA affinity 为 node4。benchmark 在创建 NPU 运行时及
host backing 前绑定 CPU，再用单线程写表；普通 mmap 页通过 `numa_move_pages` 抽样核验：

| backing | codes 64 页样本 | scales 64 页样本 |
|---|---|---|
| mmap，CPU96/node4 | 64 在 node4 | 64 在 node4 |
| mmap，CPU0/node0 | 61 在 node0、3 在 node1 | 64 在 node0 |

node0/1 同属一个 socket，均相对 NPU2/node4 跨 socket。因此第二组是明确的远端放置，
不能声称每一页都严格在 node0。若上线需要严格节点约束，应在注册前 first-touch / mbind
并核验页归属；这个简单 wrapper 不强行改进程内存策略。

`aclrtMallocHost` 的 driver-backed 地址对 `numa_move_pages` 返回每页 `-EFAULT`，因此
只记录 CPU 绑核条件，**不把 ACL allocation 的结果标为已核验的本地/远端 NUMA 内存**。

本轮实际分配并注册的最大单表 backing：8,392,704 行，codes 2,148,532,224 B，
scales 67,141,632 B，合计约 **2.0635 GiB**。另外在 HBM 创建相同大小的压缩控制表。
两张完整 checkpoint 表合计约 **188.833 GiB**，没有实际全部加载/注册；注册配额、
启动耗时、锁页资源、整表 NUMA 分布、实际 hash 分布和大范围地址转换行为仍需全表阶段验证。
2 GiB 注册成功不证明 188.8 GiB 一定成功。没有为实验占用 200 GiB 表，也没有设置任意
小表上限；后续可按 loader 的生命周期分区注册并保留每区 owner，当前接口只表示连续单表。

## 性能口径和结果

2026-10-26，910B3/CANN 9.1，独占 physical NPU2，默认每 token 24 行。
压缩表为上述 2.06 GiB backing，超出 CPU L3 与 NPU L2 的容量；初始化和注册不计入执行时间。
每个 Graph 连续包含 32 次 gather，7 个测量轮次；**每轮在计时外重新生成全表范围的 IDs**，
随后 replay，避免只重复一组 tiny 热表行。连续模式每个 gather 的起点同样轮换。
随机模式存在通常的统计性碰撞，不宣称每个 cache line 都经硬件计数确认来自 DRAM。

下表是 **NPU event 流区间 / 32 次 gather 的中位数**，包括 gather+解码+BF16 写出，
不包含分配、注册、table repack、IDs 上传，也不是单个 device task 的 profiler 时间。
每个 gather 均返回全部对应行；没有整表展开、token 截断或重复专家路由语义。

| token 数 | mmap host，node4，随机 μs | mmap host，node0/1，随机 μs | HBM 随机 μs，node4 run | mmap host，node4，连续 μs |
|---:|---:|---:|---:|---:|
| 1 | 5.19 | 4.97 | 4.78 | 4.92 |
| 6 | 12.40 | 12.51 | 7.04 | 10.20 |
| 128 | 187.27 | 188.36 | 50.24 | 131.12 |
| 1024 | 1,441.55 | 1,460.66 | 368.95 | 835.21 |

该实现下，随机读更受 host 映射访问成本限制，当前 NUMA4/0 差异很小；不能据此推断
全表、并发请求、多卡读表或其他机器的 NUMA 影响也小。M1024 随机读取的逻辑压缩 payload
为 6.49 MB，对应约 4.5 GB/s 有效 payload，含解码和写出，**不是链路物理读取带宽**。

独立 `msprof` 抓取 M6（144 行）、8 launches/Graph、3 rounds，去掉 warmup 与末尾
单行检查后的 24 个实际 AI_VECTOR task：

| backend | 随机 task 中位数 μs | 连续 task 中位数 μs |
|---|---:|---:|
| mmap host/node4 | **12.574** | 9.292 |
| HBM control | **5.542** | 5.420 |

`msprof` 和 event 分属不同运行与采集开销；两列不应混合算严格 speedup。
保留提取后的原始 task CSV，以及完整 collection 在 `/tmp/engram-host-msprof/`。

ACL allocation 对照的随机 event span 为 M1 5.00、M6 8.18、M128 99.62、M1024 770.35 μs。
它比普通 mmap 更快，但实际 host 页 NUMA 归属未能核验，页映射/分配机制原因未定位；
不能把差异确定归因于 NUMA 或大页。上线可优先评估 ACL 分配与文件加载内存预算的关系，
目前保留显式 allocation 选项，不暗中复制一份表。

CPU 对照使用 `benchmarks/engram_cpu.cpp` 的 **单线程、未做 NEON gather 调优** C++
软件解码，写入 pinned BF16 output，再 H2D。计时是 Python 调用的完整请求 wall time，
包含 CPU decode、H2D、提交和同步：

| token 数，随机/node4 | IDs 已在 CPU，μs | IDs 从 NPU D2H 后再查表，μs |
|---:|---:|---:|
| 1 | 188.63 | 339.04 |
| 6 | 301.50 | 453.77 |
| 128 | 2,748.55 | 2,907.28 |
| 1024 | 22,396.41 | 26,682.84 |

这是可复现的显式备选基线，不代表经过批量预取、NUMA worker、NEON 和 CANN callback
优化的 CPU 方案上限。CPU request wall time 与 NPU event span 计时边界不同，不能直接
用二者报告 kernel speedup。NPU Graph 32 次 gather 的 host-submit+sync wall 均摊也在 JSONL
保留，M6 node4 随机约 18.86 μs；单次 Python 调用的 wall time另受提交/同步固定成本影响。

结论是：**910B 直接读 host 表可以作为首选实现继续集成，M6 已达到十几微秒量级，
无需为了避开 FP8/host pointer 而强制走每层 CPU 同步查表。** 大 batch 仍有 DMA 并行、
double buffering、批量读取/相同行合并等优化空间；应先看全模型占比，避免为了本算子
预先改动编译器或引入未测量的复杂缓存。

## 重现与验收状态

在仓库根目录，先检查全卡健康与目标卡进程，再选择已保留的设备。不要和其他测试共享卡。

```bash
ASCEND_RT_VISIBLE_DEVICES=2 deepseek_v4_1_kernels/.venv/bin/python \
  -m deepseek_v4_1_kernels.tests.operators.test_engram \
  --library deepseek_v4_1_kernels/build/native/libdsv41_kernels.so

ASCEND_RT_VISIBLE_DEVICES=2 deepseek_v4_1_kernels/.venv/bin/python \
  -m deepseek_v4_1_kernels.benchmarks.engram_host --numa 4 --allocation mmap \
  --tokens 1 6 128 1024 --backing-mib 2049 --rounds 7 --launches 32 \
  --output /tmp/engram-numa4.jsonl
```

32 个测试项包含 host/HBM、所有 65,536 个 E4M3/E8M0 编码对、独立 CPU decoder baseline、
正负零/NaN/极值、非法 int64 IDs、空与尾部、24/144/3072/24576 行、输出 canary、
非默认 stream、Graph 更新 IDs/host bytes、异步 reader 后立即 close。
2 GiB/NUMA/超过 int32 偏移的验证由上述独立 benchmark 完成。

原始结果：

- `benchmarks/results/engram_host_910b3_20261026.jsonl`
- `benchmarks/results/engram_m6_msprof_tasks.csv`

状态：Ascend C 实现完成；910B3 单算子和 Graph 验证完成；完整 188.8 GiB 表注册、真实
checkpoint gather、全模型集成、任务质量及最终端到端性能尚未验证。
