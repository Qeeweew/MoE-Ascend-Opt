# DeepJIT / GCC 13 / Ascend 910B 验证

2026-11-07 验证对象为 DeepJIT
[`6e4bba88ee9e73a0986714f7f6bb45590ebeb04d`](https://github.com/deepseek-ai/DeepJIT/tree/6e4bba88ee9e73a0986714f7f6bb45590ebeb04d)。
本轮安装工具链并测试 host/Ascend 后端；算子重构和正式集成仍暂停。
CUDA 后端不属于本机 910B 验收范围。

## 工具链

- Ubuntu 22.04.5 ARM64，GCC/G++ 13.4.0；`std::format` 编译、链接、运行通过。
- GCC 13 包版本：`13.4.0-6ubuntu1~22~ppa2`，来源 Ubuntu Toolchain test PPA。
- 该源已不提供对应的 GCC 13 运行库包；APT 安装依赖的 `libstdc++6`、`libgcc-s1`
  等版本为 `16-20260315-1ubuntu1~22~ppa1`。不能将整套运行库称为 GCC 13。
- `/etc/apt/preferences.d/ubuntu-toolchain-r-test` 固定本次工具链依赖版本，
  其余 PPA 包优先级为 50。未切换系统默认编译器，`gcc`/`g++` 仍为 11.4。
- 补齐 `gpg`、`libdw-dev` 及其依赖；后者是 DeepJIT 异常回溯头的实际构建依赖。
- CANN 9.1.0，Bisheng/LLD 15.0.5；Torch 2.10.0+cpu，Torch-NPU 2.10.0.post6，Python 3.12.13。
- 上游 Ascend 套件显式绑定物理 NPU 7；补充数值/Graph/PMU 测试显式绑定物理 NPU 6。
  均为 910B3 / arch2201。构建和运行日志分别位于 `build/` 与 `runs/`。

项目构建时使用 `CC=gcc-13 CXX=g++-13`，device code 仍由 Bisheng 编译。
DeepJIT 是头文件依赖，本轮没有安装其不存在的 Python 源码编译接口。

## 上游测试方法与结果

先原样运行 `tests/test_ascend.py`，保留首个失败。
随后从同一版本的 `tests/test_ascend_proj/main.cpp` 生成可按名称筛选的测试入口，
在独立进程逐项执行全部 31 项；没有修改测试函数、断言或 DeepJIT runtime 头。
测试入口仅增加筛选，不能把其单项结束时的上游成功提示当作完整套件成功。

| 测试 | 结果 |
|---|---|
| executor | 通过，包括正常、阻塞 worker 与禁用 fallback |
| 异常回溯 | 通过，Python/C++ 栈及源文件行号断言通过 |
| 缓存、文件系统、子进程故障注入 | 410/410 通过 |
| Ascend/public 头自包含 | 28/28 通过 |
| Ascend C++ 测试项 | 27/31 通过，4 项失败，详见下表 |
| Python 独立验证 | 全部通过：lazy import、GIL 释放、四进程原子发布、四进程相同 key 编译与缓存命中发射、编译/加载诊断及产物检查 |

已通过的 Ascend 项包括编译/加载、参数 ABI、不同标量宽度、动态 UB、源码/头内容失效、
相同头重定位、磁盘/内存缓存、跨 runtime 和次级缓存、非法选项、编译失败清理、汇编输出、
Python binding 与 launch。上游 C++ 发射测试测得 3.501 μs/次：100 次预热、10000 次发射，
总计时包含末尾同步；这是本次单次运行结果，不是性能无回退结论。

| 失败项 | 实际原因与影响 |
|---|---|
| Ascend device | ACL UB 容量查询返回成功但值为 0，触发上游 `> 0` 断言；项目不依赖此字段，不作为接入阻碍 |
| AICPU | kernel 与 bootstrap 编译成功，私有包部署失败；helper 的 `aclrtSetDevice` 返回 507033，驱动日志报告 host/device package checkcode 不一致。尚不能采用该 AICPU 路径 |
| static UB | 上游示例的 `copy_gm_to_ubuf_align_v2` / `copy_ubuf_to_gm_align_v2` 不支持当前目标；是示例 API 兼容性问题，见补充 C++ 测试 |
| SIMD and SIMT | SIMD 示例使用当前目标不支持的寄存器接口；另行尝试 SIMT 源码也在编译期报不支持当前架构，未发射不支持的指令 |

不能将原版套件或全部 Ascend 能力标记为通过。AICore/Cube 主路径和 AICPU bootstrap
的资格分开；既有 AICPU metadata 入口不能据此直接替换。
UB 的上游断言保留为原始测试结果，不要求为集成补齐该查询；采用 SDK 的架构资源合同验证布局。
后续构建方向见 [DeepJIT 接入设计](deepjit_integration.md)。

## 项目所需的补充验证

使用未修改的 DeepJIT runtime。绑定时编译/加载并持有 kernel；热路径直接调用
`Kernel::launch`，当前 stream 每次发射取得，Graph 生命周期内保留 handle。

| 覆盖 | 结果 |
|---|---|
| Ascend C C++ TPipe/TQue、DataCopy、Add | 20 项数值/Graph 检查通过；4 种长度、尾块、1/3/实际 AIV 数 grid、2 条 stream，replay 更新输入 |
| 混合 `__mix__(1,2)` AIC/AIV | 9 项 Graph 检查通过，1/3/实际 AIC 数 grid；eager 同时检查每个生产者输出 |
| CATLASS BF16 Cube、FP32 累加 | 24 项数值/Graph 检查通过；运行时 M/N/K、实际尾块、1/3/实际 AIC 数 grid |
| 64 KiB 静态 UB | 改用 Ascend C C++ TBuf/DataCopy 后，与独立输入逐字节比较通过 |

CATLASS 测试使用一套有限的缓冲容量和流水，问题尺寸不产生新模板：
`(M,N,K)=(16,32,16),(48,80,96),(160,192,256),(256,256,384)`。
参考在 CPU 以 FP32 GEMM 计算并舍入 BF16，最大绝对误差 0.001953125；
BF16 比较阈值 rtol=0.008、atol=0.002，未将该阈值外推为现有量化算子的精度合同。

所有补充输出包含 guard，并使用 poison 检查 Graph 实际写入。
混合探针的早期结果无效：先误用了 C++ `GetBlockIdx()` 的 AIV 索引，随后发现并发标量写
共享 cache line；最终按 task ratio 计算 group，并按 SDK `CACHE_LINE_SIZE` 隔离生产者。
原失败记录保留，最终混合测试使用修正后的独立二进制。

CATLASS 头不交给 DeepJIT 的尖括号依赖扫描器递归解析；其完整 include 树内容指纹
加入 `extra_signature`，覆盖现有 CATLASS 双引号 include 带来的依赖跟踪边界。

## msprof op / Roofline 兼容性

`msprof op --aic-metrics=Roofline` 成功识别通过 ACL 动态加载的 `catlass_probe`，
导出 ArithmeticUtilization、Memory、MemoryL0、MemoryUB、L2Cache、PipeUtilization
和 ResourceConflictRatio。数值参考同时通过。

本次 workload：BF16 输入/输出、FP32 累加，M=640、N=512、K=256，20 个 AIC，
1800 MHz；profile task 5.38 μs，有效及本例补齐工作均为 167772160 FLOP。
独立 ledger 得到 31.1844 TFLOP/s、GM 前端读取 2626560 B、写入 657920 B，
合计 610.498 GB/s、51.0803 FLOP/B。

Memory.csv 的流量含 L2 命中，不是物理 HBM 流量。此处仅验证 profiling/工作量分析链路，
没有提供匹配的带宽 roof，也没有做 A/B，不能据此归因瓶颈、宣称峰值利用率或性能不回退。

## 本地复现与产物

- `build/deepjit_gcc13_20261107/upstream/`：固定版本原始源码。
- `build/deepjit_gcc13_20261107/prepare_case_driver.py`、`run_cases.py`：测试筛选与逐项驱动。
- `build/deepjit_gcc13_20261107/run_probes.py`、`extra_capability_probes.py`：补充数值、Graph、能力检查。
- `build/deepjit_gcc13_20261107/profile_cube.py`：PMU workload。
- `runs/deepjit_gcc13_20261107/`：安装日志、原版及逐项结果、失败驱动日志、不可覆盖 kernel 缓存、PMU 和独立 roofline ledger。

上述路径相对于 `deepseek_v4_1_kernels/`。构建/运行原始产物不提交。
先 `source /usr/local/Ascend/cann-9.1.0/set_env.sh`，使用项目 `.venv/bin/python`。
原版入口使用 `ASCEND_RT_VISIBLE_DEVICES=7 CC=gcc-13 CXX=g++-13`；
补充探针和 PMU 使用物理 6。完整单算子重构、现有算子性能 A/B 与端到端模型验收尚未执行。
