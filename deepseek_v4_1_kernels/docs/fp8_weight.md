# Dense FP8 权重 → BF16 与流式加载

`native/fp8_weight/fp8_weight.asc` 在 910B3 上软件解码 dense FP8 权重；`ops.fp8_weight.py` 提供简单
device 转换和有界 startup loader。当前独立算子、Graph、真实 shared expert 参数转换
已验证，尚未替换 SGLang loader 或做全模型推理。

## 唯一支持的权重语义

```text
codes:  E4M3FN raw uint8 [N,K]
scales: E8M0 raw uint8 [ceil(N/32),ceil(K/32)]
out:    BF16 [N,K]

out[n,k] = BF16(FP32(decode_e4m3(codes[n,k])
                    * 2**(scales[n//32,k//32] - 127)))
```

scale 对应 **32×32 权重块**。例如真实 checkpoint
`layers.0.ffn.shared_experts.w1.weight [2304,5120]` 配 `.scale [72,160]`。
不能把 Engram 的 `[N,ceil(K/32)]` 行 group32 布局直接用于 dense 权重。
这里也不处理 routed MXFP4 权重；文件加载入口明确要求 header 为 `F8_E4M3` / `F8_E8M0`。

FP8 code127/255 和 E8M0 code255 按 NaN 传播；负零保留，极端 exponent 的 underflow /
overflow 按 FP32 乘法后 BF16 RNE 输出。全部 256×256 编码组合与独立 CPU oracle 通过，
除 NaN payload 外按 BF16 位比较；不依赖 NPU 原生 FP8 cast。

## 接口

```python
from deepseek_v4_1_kernels.ops.fp8_weight import FP8Weight

op = FP8Weight(".../libdsv41_kernels.so")

# 已有压缩 NPU raw-byte tensor：当前 stream 异步转换，可 capture/replay。
op.convert(codes_u8_npu, scales_u8_npu, out=bf16_parameter)

# CPU 压缩 tensor：有界 staging，直接写最终 BF16 参数。
# CPU 也接受 checkpoint 的 torch.float8_e4m3fn / float8_e8m0fnu 类型，
# 仅 view 为字节，不进行 FP8 数学运算。
parameter = op.load_cpu(codes_cpu, scales_cpu, staging_bytes=64 << 20)

# 直接从当前 indexed safetensors checkpoint 流式加载一个参数及其 scale。
parameter = op.load_safetensors(
    "/mnt/models/DeepSeek-V4.1-Flash-1017",
    "layers.0.ffn.shared_experts.w1.weight",
    chunk_rows=256,
    staging_bytes=2 << 20,
)
```

目标为 logical NPU0，输入输出必须连续；拒绝设备转换、输出别名、错误 dtype/shape。
不在 forward 构建或注册算子，也不修改 SGLang/sgl-kernel-npu。

`load_cpu` 的分块行数为 32 的倍数，最后一块可以不足 32 行，从而保持全局 scale block
对齐。若不指定 `chunk_rows`，按 `staging_bytes` 选择块数；最低容纳一个 32 行压缩块。
显式 staging 仅为一个 uint8 codes buffer 和一个 uint8 scales buffer，复用至全部参数
完成。最终 BF16 参数是必要的 NPU 常驻权重，不计入这个 staging 预算。

文件入口通过 index 分别定位 weight/scale，允许它们位于不同 shard。使用 private mmap
和零拷贝 uint8 CPU views，不先读取整份 shard 到 RAM，也不在 CPU 展开整张 FP32/BF16
权重。mmap 的 private writable 属性只用于安全的 Torch buffer view；loader 不写文件或
CPU 源 tensor。每块 H2D 压缩字节，再直接解码到最终 BF16 参数的对应行区间。
`last_load` 记录显式 staging 字节与 chunks，供加载内存审计。

预算不代表整个进程 RSS、操作系统 page cache 或框架内部 pinned-transfer 缓冲的上限。
完整 BF16 权重仍必须放得下。该 helper 处理初始加载；header/index 缓存不提供热重载协议。

## 生命周期与 Graph

- `convert` 在当前 NPU0 stream 异步执行，对真实 tensors 调用 `record_stream`；调用者
  为跨 stream 数据准备建立 event/wait 依赖。
- Graph capture 前分配 codes/scales/out，保持对象与地址存活，更新内容后 replay。
  不得在 Graph 活跃期间 resize、释放、替换底层 storage 或清理已加载的真实库产物。
- `load_cpu` / `load_safetensors` 是 startup helper，会分配 staging，并在返回前同步
  调用者的 NPU0 stream；因此 CPU/file backing 可在返回后释放。这两个接口不用于
  decode Graph 内或异步热换权重。只有 `convert` 是 Graph 内的设备算子。

## 内核和构建

一次处理 32×128 codes，40 个 AIV blocks 按步长处理所有矩阵 tile；没有全矩阵维度上限。
尾部按 `DataCopyPad` 精确读写，保持 int64 全局行/列偏移。UB 约 55 KiB/block。
E4M3/E8M0 用 512 项 FP32 LUT，字节经显式 Cast/ShiftLeft 后 Gather；4 个 scale 被向量
广播到每 32 列，并通过两个带 repeat stride 的 Mul 覆盖 32 行，最后转 BF16。
依据本地 asc-devkit 9.1 的 Cast/Gather/DataCopyPad、repeat geometry 和 TPipe events，
未加入编译器扩展。跨 tile 维护真实 MTE2→V、V→MTE2、V→MTE3、MTE3→V 生命周期。

原生组件名 `fp8_weight`，输出 `libdsv41_kernels.so`，entry
`dsv41_fp8_weight_launch`；交给统一 builder 做内容缓存和不覆盖的产物发布。

## 验证与性能基线

27 项检查通过：全部编码对；N/K 空轴；1/2/31/32/33/63/64/65 等二维边界；
257×513、1025×1025；canary；输出别名；误用 Engram scales；有界 32/64/96 行分块；
CPU FP8 typed views；weight/scale 分 shard；非默认 stream；Graph replay 修改 codes/scales。

真实 `layers.0.ffn.shared_experts.w1.weight` 全部 11,796,480 个输出与独立 CPU 文件读取 +
32×32 scale oracle 按 BF16 位比较通过。256 行分块共 9 次，显式压缩 staging 为
**1,312,000 B**，直接写入最终 23,592,960 B BF16 参数。

```bash
ASCEND_RT_VISIBLE_DEVICES=2 deepseek_v4_1_kernels/.venv/bin/python \
  -m deepseek_v4_1_kernels.tests.operators.test_fp8_weight \
  --library deepseek_v4_1_kernels/build/fp8-weight-agent/libdsv41_kernels.so \
  --checkpoint /mnt/models/DeepSeek-V4.1-Flash-1017
```

910B3 physical NPU2，warm standalone 数据，16 converts/Graph、9 个 event 测量轮次：

| shape | NPU event 流区间 / convert μs | CPU-resident source loader wall ms |
|---|---:|---:|
| 33×257 | 4.68 | 0.573 |
| 2304×5120 | 100.59 | 3.846 |
| 8192×4096 | 273.35 | 12.578 |

loader 列为 256 行 chunk、2 MiB 显式 staging 上限、5 次测量中位数，含 Python 提交、
H2D、转换和最终同步，不含读取 checkpoint 的磁盘 I/O；不是 kernel task 时间。
默认 64 MiB 预算通常可以用更少 chunks；这里选择小块是为记录有界加载基线。
矩阵本身不是 token batch，表中没有把启动加载耗时计入 decode 性能。

原始 event / wall 记录和 library 身份见
`benchmarks/results/fp8_weight_910b3_20261026.json`。device task 用 msprof 单独采集，
不把上述 event 流区间命名为 kernel latency。

2304×5120 的独立 msprof 采集中，排除 warmup 后 24 个实际 AI_VECTOR task 的中位数为
**99.282 μs**（范围 98.684–106.800 μs）。原始任务行见
`benchmarks/results/fp8_weight_2304_msprof_tasks.csv`，完整 collection 在
`/tmp/fp8-weight-msprof/`。这是 startup 权重转换算子性能，不是模型线性层 GEMM 性能。
