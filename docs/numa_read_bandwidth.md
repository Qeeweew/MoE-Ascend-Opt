# Kunpeng 920 NUMA 本地读取带宽

2026-10-26，在默认 **NUMA 0–3，每节点 20 核，共 80 个读取线程** 下，
纯读取带宽中位数为 **311.0 GB/s（289.6 GiB/s）**，最快一轮为 312.0 GB/s。
这里测量的是数组读取的有效字节数除以时间，未使用 DRAM 硬件计数器。

## 测量方法

- 每个 NUMA 节点分配 2 GiB，合计约 8 GiB，远大于每节点 24 MiB L3。
  每个线程读取互不重叠的连续区域，范围按 256 字节对齐；计数使用实际读取字节数。
- 使用 `numa_alloc_onnode`，每个 worker 固定到独立物理核心并先写入自己的区域。
  正式测量前，用 `numa_move_pages` 在每节点均匀抽样 256 页；所有样本均位于目标节点。
- 读取循环为 8 条 `LDP Q,Q`，每轮读取 256 字节，仅执行地址递增和循环分支。
  volatile 汇编保留所有 load；已检查反汇编，没有浮点求和、存储或权重解码。
- 每轮完整读取 3 遍，预热 3 轮，测量 9 轮，报告中位数。
  计时包含开始/结束 barrier，排除内存分配、首次写入及页面位置查询。
- 各配置顺序执行。机器没有 SMT，允许使用全部 192 核，THP 配置为 `always`。

## 实测结果

同一组 NUMA 0–3，改变每节点读取线程数：

| 每节点线程 | 总线程 | 中位读取 GB/s | 最快 GB/s |
|---:|---:|---:|---:|
| 8 | 32 | 145.5 | 145.6 |
| 12 | 48 | 196.3 | 196.4 |
| 16 | 64 | 243.6 | 243.9 |
| **20** | **80** | **311.0** | **312.0** |
| 24 | 96 | 333.2 | 333.9 |

20 核/节点达到 24 核/节点纯读吞吐的约 93.3%。

每节点 20 核，单独测试各节点：

| NUMA 节点 | 中位读取 GB/s |
|---:|---:|
| 0 | 77.4 |
| 1 | 79.6 |
| 2 | 78.6 |
| 3 | 78.7 |

四个节点的单独结果之和约 314.3 GB/s，同步读取结果为 311.0 GB/s。
默认节点 0–3 位于两个 socket；改用分布在四个 socket 的节点 0、2、4、6，
同样每节点 20 核，实测 309.1 GB/s，与默认布局相近。

## 与 MXFP4 MoE 对比

同样 4 × 20，384 专家、H=5120、I=2304、top-k=6 的完整 CPU MoE：

| M | MoE 有效权重带宽 GB/s | 相对 311.0 GB/s 纯读 |
|---:|---:|---:|
| 1 | 177.8 | 57.2% |
| 4 | 204.3 | 65.7% |
| 64 | 261.6 | 84.1% |

MoE 的计数为本次活跃专家的压缩权重字节数除以完整 CPU MoE 时间，
包含激活量化、解码、分组缩放、激活函数、路由、同步及归并。
纯读测试使用连续读取，两者访问模式和开销不同；以上比例衡量与纯读吞吐的距离，
不能直接当作可获得的加速比。M=1/4 的完整 MoE 尚未达到本配置的纯读吞吐。

## 复现

```bash
g++ -O3 -Wall -Wextra -std=c++17 -march=armv8.2-a+dotprod -pthread \
  Int8-gemm/test/benchmark_numa_read.cpp -lnuma -o /tmp/benchmark_numa_read
/tmp/benchmark_numa_read --nodes 0,1,2,3 --threads 20 --mib-per-node 2048
/tmp/benchmark_numa_read --nodes 0,1,2,3 --threads 24 --mib-per-node 2048
/tmp/benchmark_numa_read --nodes 0,2,4,6 --threads 20 --mib-per-node 2048
```

原始计时、全部绑核 CPU ID 和页面抽样结果：
本地实验记录（保存在`runs/`，不随文档提交）。
MoE 基准：[mxfp4_cpu_moe.md](mxfp4_cpu_moe.md)。

## Pinned H2D 的 NUMA 对照（2026-10-27）

`npu-smi info -t topo` 给出本机物理卡的CPU亲和范围：
NPU0/1→144–167（NUMA6），NPU2/3→96–119（NUMA4），
NPU4/5→0–23（NUMA0），NPU6/7→48–71（NUMA2）。逻辑设备0不等于NUMA0。

每个配置使用独立进程；runtime及提交线程先在固定CPU节点初始化，再以
`mmap + MPOL_BIND` 分配并首次写入指定节点，随后用
`aclrtHostRegisterV2(MAPPED|PINNED)` 注册，确认`tensor.is_pinned()`。
每个buffer在注册前后各均匀抽样1024页，`numa_move_pages`全部命中指定节点。
Torch默认`pin_memory=True`由驱动映射，页查询返回`EFAULT`；不能据此宣称它服从普通内存策略。

3个host/device slot循环，预热4遍，每轮至少传1GiB，7轮中位数。
数据大小18,800,640 bytes对应一个H5120/I2304压缩专家；另测64/256MiB。
表中为NPU event区间内的有效GB/s，墙钟值一并记录；不含分配、注册、首次写入及验证回读。
期间没有server、MoE/GEMM或其他本任务负载。

物理NPU5，提交线程始终在NUMA0：

| pinned页所在NUMA | 单专家18.8MB GB/s | 64MiB GB/s | 256MiB GB/s |
|---:|---:|---:|---:|
| 0，本地 | 25.09 | 24.14 | 24.39 |
| 1，同socket另一节点 | 24.60 | 23.73 | 24.04 |
| 2，远端 | 18.98 | 21.87 | 22.18 |
| 3，远端 | 22.39 | 21.60 | 21.40 |
| 4，远端 | 21.64 | 22.12 | 21.68 |
| 5，远端 | 21.55 | 21.55 | 21.43 |
| 6，远端 | 22.25 | 21.68 | 21.58 |
| 7，远端 | 21.35 | 21.51 | 21.49 |

物理NPU0，分别固定内存和提交线程以区分两者影响：

| 提交CPU节点 | pinned页节点 | 单专家18.8MB GB/s | 256MiB GB/s |
|---:|---:|---:|---:|
| 6，本地 | 6，本地 | 23.80 | 24.10 |
| 6，本地 | 7，同socket | 23.68 | 23.91 |
| 6，本地 | 0，远端 | 22.53 | 21.56 |
| 6，本地 | 1，远端 | 22.12 | 21.68 |
| 0，远端 | 6，本地 | 23.96 | 24.39 |
| 0，远端 | 0，远端 | 22.26 | 21.61 |

NPU0的256MiB本地内存比远端约快12%；只移动提交线程，带宽差异约1%，处于本次波动范围。
NPU5单专家尺寸的本地相对不同远端约快12–32%；同socket另一节点仅差约2%。
这证明pinned物理页归属影响纯H2D，不证明现有Torch驱动分配实际落在何处，
也不能把纯传输差距直接外推到含4×20 NUMA worker写入、AIV和Cube的完整流水线。

```bash
python -m deepseek_v4_1_kernels.benchmarks.pinned_h2d \
  --physical 5 --cpu-node 0 --memory-nodes 0 1 2 3 4 5 6 7 \
  --output deepseek_v4_1_kernels/runs/mxfp4_prefill/pinned_h2d_numa.json
python -m deepseek_v4_1_kernels.benchmarks.pinned_h2d \
  --physical 0 --cpu-node 6 --memory-nodes 6 7 0 1 --bytes 18800640 268435456
```

CPU绑定与内存策略仅作用于测试子进程，不更改系统配置。原始记录保留在忽略的`runs/`。
