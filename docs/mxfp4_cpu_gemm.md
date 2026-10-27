# MXFP4 × INT8 CPU GEMM 初版

分支：`feat/mxfp4-int8-gemm`。本文记录初版独立单核 GEMM 的设计和基准；
后续已实现完整专家调度、SwiGLU、CPU 内部 TP 和 NPU Graph 桥接，见
[完整 CPU MoE](mxfp4_cpu_moe.md)。SGLang 与 sgl-kernel-npu 源码保持原样。

## 数值路径

`C[M,N] = Q8_0(A[M,K]) × MXFP4(W[N,K])ᵀ`，输出 FP32。

1. 激活每 32 项取 `sA = amax / 127`，用 nearest-even 转 INT8；全零组的 scale 为 0。
2. 权重保留 4 bit。checkpoint 的低 nibble 对应偶数 K，高 nibble 对应奇数 K。
   加载时重排为 SDOT lane 布局；计算时通过 16 项 NEON TBL 展开到 INT8：
   `[0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12]`。
3. 每组计算 `dot32 = Σ qA × LUT(code)`，INT32 累加。
4. `C += (float(dot32) × sA) × 2^(raw_E8M0-128)`，每组独立缩放并累加到 FP32。
   当前优化版用带偏置的 SDOT 累加器消除分组 SCVTF/FMUL，公式和回退边界见 MoE 文档。

没有跨组整数 scale 近似，也没有对权重的 scale 做行内重映射。
最坏 INT32 部分和的绝对值不超过 `32 × 127 × 12 = 48,768`。

加载时将 E8M0 无损重编码为单字节 `ROR8((E+22) mod 256, 1)`。
带偏置 kernel 使用 `TBL` 将该字节复制到 FP32 的指数所在字节，再用 `BIF`
选择指数位和固定的尾数位，直接构造累加器初值；无需逐级拓宽或指数加法。
普通 kernel 在寄存器内逆变换并构造 `2^(raw_E8M0-128)`，包含 LUT 放大两倍的补偿。
E8M0 的 0、1 对应补偿后的
FP32 subnormal，精确构造其位模式；255 是 NaN，加载时拒绝。
每个权重元素占 `0.5 + 1/32 = 0.53125` 字节，与 checkpoint 相同
（N 非 8 对齐时另有尾部 padding）；未持久化展开权重或 scale。

## 实现与优化

- `Int8-gemm/mxfp4_gemm.{h,cpp}`：Torch 独立 API、权重重排、激活量化、基线 kernel 和 GEMM dispatch。
- `Int8-gemm/mxfp4_gemm_neon.h`：显式 NEON/SDOT 调度，逐 K8 解码，K32 内展开四步。
  FP32 输出累加器跨组保留在寄存器，计算循环没有栈读写。
- MR=1..8 均有编译期模板特化；单 token 和双 token 使用紧凑激活布局。
  MR=1..4 使用 NR=8，MR=5..8 使用 NR=4；后者复用既有 4 行激活及紧凑尾块，
  一次权重解码服务当前 tile 的所有行。M>8 按 8 行循环，尾部直接调用对应特化。
- 对权重和 scale 做预取。N 尾块用局部输出缓冲，不越界写结果。
- 基线采用与现有 Q4_0 相同的 4×8 / K32 分组方式，替换为 FP4 查表；
  基线和优化版共用相同的量化结果与已打包权重。
- 支持任意非负 M/N，K 为正且能被 32 整除；无 batch 上限。
  计算 API 不分配堆内存且不创建线程，便于后续由现有 NUMA 线程池分发。
  独立 Torch GEMM wrapper 每次分配缓冲；完整 MoE 路径复用 scratch。

## 复现

在仓库根目录：

```bash
# 无 Torch/NPU 依赖的正确性和单核性能测试，CPU 0
bash Int8-gemm/test/run_mxfp4.sh --benchmark 0

# 使用真实 checkpoint 的完整 w1、w3、w2，逐项对照独立 FP64 参考
python Int8-gemm/test/check_mxfp4_checkpoint.py /mnt/models/DeepSeek-V4.1-Flash-1017

# 独立编译并校验 Torch 入口
MAX_JOBS=2 python Int8-gemm/test/test_mxfp4_torch.py

# 完整 nanovllm_ext 包构建
pip install -e Int8-gemm/ --no-build-isolation

# 项目原有测试
PYTHONPATH="$PWD/moe_ascend_npu${PYTHONPATH:+:$PYTHONPATH}" bash moe_ascend_npu/tests/run_all.sh
```

安装后实验性调用方式：

```python
import torch
import torch_npu
import nanovllm_ext

# checkpoint 原始 CPU 字节：[N,K/2] 与 [N,K/32]；只重排一次。
projection = torch.classes.nanovllm.MXFP4Gemm(weight_bytes, scale.view(torch.uint8))
y = projection.forward(x.float())  # CPU [M,K] -> FP32 CPU [M,N]
```

输入权重/scale 必须是连续 CPU uint8/int8 张量；激活为有限 FP32 CPU 张量。
非连续激活会先复制为连续张量。当前入口串行计算完整投影。

## 测量口径

机器为 Kunpeng 920 5250，AArch64 NEON + SDOT；GCC 11.4，
`-O3 -march=armv8.2-a+dotprod -std=c++17`，绑定 CPU 0 后分配数据。
一个 MAC 计 2 个操作，`GOPS = 2MNK / seconds / 1e9`。

纯 SDOT 基准使用 16 条独立累加链，循环里没有查表、加载、缩放和输出，实测约
166 GOPS，即 0.166 TOPS/单核。160 的单核量级应使用 GOPS。
GEMM 的查表、INT32→FP32 和每 32 项缩放都消耗同一套 SIMD 执行资源，
所以不能用纯 SDOT 峰值直接推算 GEMM 吞吐。

性能基准使用同形状的合成激活/权重；真实权重用于数值校验。
完整矩阵轮转 8 套权重，工作集分别约 106 MB / 53 MB，超过单 NUMA 节点约 24 MiB L3。
热数据测试另用 N=8、单套权重。各项报告 5 轮计时的中位数，并交替 A/B 顺序。
JSONL 单独记录量化/打包时间，GEMM 时间不包含激活量化或一次性的权重重排。
这些结果是单核 kernel 测量，不代表完整 MoE 或端到端推理收益。

## 验证

- 4856 组独立标量量化 / FP64 参考校验，两套 kernel：M=0..17 及 65 的 tile/尾块，
  N 尾块、输出 stride 与保护区、K=32/64/96/2304/5120、全部 FP4 编码和有限 E8M0
  编码，以及同一向量内混合 normal/subnormal scale。
- Torch 入口 80 组形状/字节类型组合，覆盖非连续输入、空 M 和非法 scale。
  使用独立分组反量化参考；误差阈值按分组贡献绝对值之和设定，覆盖输出抵消的情况。
- 真实权重：`layers.0:0`、`layers.20:0`、`mtp.2:36` 的 w1/w3/w2，
  每个矩阵检查 M=1/4/7/8/9。此项不衡量激活 INT8 量化相对原 FP8 路径的模型精度。

## 单核结果（2026-10-26）

原始计时：本地实验记录（保存在`runs/`，不随文档提交）。

| M | N | K | 基线 ms | 优化 ms | 加速 | 优化 GOPS |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4608 | 5120 | 3.147 | 2.251 | 1.40× | 21.0 |
| 2 | 4608 | 5120 | 3.820 | 2.652 | 1.44× | 35.6 |
| 4 | 4608 | 5120 | 4.827 | 3.384 | 1.43× | 55.8 |
| 8 | 4608 | 5120 | 9.078 | 6.807 | 1.33× | 55.5 |
| 16 | 4608 | 5120 | 17.833 | 13.466 | 1.32× | 56.1 |
| 32 | 4608 | 5120 | 34.493 | 26.710 | 1.29× | 56.5 |
| 1 | 5120 | 2304 | 1.607 | 1.121 | 1.43× | 21.0 |
| 2 | 5120 | 2304 | 1.955 | 1.311 | 1.49× | 36.0 |
| 4 | 5120 | 2304 | 2.552 | 1.699 | 1.50× | 55.6 |
| 8 | 5120 | 2304 | 4.525 | 3.352 | 1.35× | 56.3 |
| 16 | 5120 | 2304 | 8.413 | 6.571 | 1.28× | 57.4 |
| 32 | 5120 | 2304 | 16.801 | 13.146 | 1.28× | 57.4 |

完整矩阵的多 token 结果约 56–57 GOPS，为纯 SDOT 实测峰值的约 34%。
单 token 约 21 GOPS；它对一次查表和分组缩放的复用更少。
单 token 的激活量化/打包约 5.7 µs（K=5120）和 2.6 µs（K=2304）。
权重重排的单次加载成本也记录在 JSONL 中，不计入以上 GEMM 时间。

上述 CPU/真实权重检查、完整扩展构建后的 Torch 检查以及
`moe_ascend_npu/tests/run_all.sh` 均已通过。
完整扩展使用现有 `-ffast-math` 构建选项，并单独运行了相同的 80 组 Torch 检查。
