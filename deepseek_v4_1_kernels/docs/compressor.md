# V4.1 projected C1/C2 compressor

`ops.compressor.py` 和 `native/compressor.asc` 提供独立 projected epilogue，不依赖
SGLang 注册，不执行 dense 投影、RoPE、Indexer 量化或 KV scatter。D 固定为本模型的 512，
token 数、请求数、状态槽数量均为运行时参数；没有 batch 上限。

当前状态：已实现并在 910B3 上完成独立数值与状态验证，未接入全模型。
投影、cache 与后续算子链仍须由调用方串联。

## 公式与舍入点

C1 输入为 BF16 `[T,512]` projected KV；无 score 投影。每行直接经过下述 norm。
C2 的 KV、score 均为**连续 FP32 `[T,512]`**，不能先写 BF16。对于同请求的原始
位置 `(2g,2g+1)`，每个 channel 独立计算：

```text
m[d]    = max(score[2g,d], score[2g+1,d])
e0[d]   = exp(score[2g,d] - m[d])
e1[d]   = exp(score[2g+1,d] - m[d])
pool[d] = kv[2g,d] * e0[d]/(e0[d]+e1[d])
        + kv[2g+1,d] * e1[d]/(e0[d]+e1[d])
rounded = FP32(BF16(pool))
latent  = BF16(rounded * rsqrt(mean(rounded²) + 1e-20) * gamma_fp32)
```

`pool`、score softmax、norm 的统计和 gamma multiply 都保持 FP32；`pooled` 输出保留
未舍入的 FP32 pool 供审计/后续融合，`latent` 是规范舍入后的 BF16 pre-RoPE latent。
这个 `pool→BF16→FP32 norm` 是明确参考语义，不把 C2 投影提前舍入。
910B 的 Div/Rsqrt 为近似指令；softmax 共享 reciprocal 和 RMS reciprocal sqrt 各做
一次 FP32 Newton refinement，保持 FP32 统计精度，不通过放宽验收容差处理近似误差。

语义依据：SGLang `dsv4/dsv41_sparse.py` 的 `project`、`pool_pairs`、`finish`，以及
vllm-ascend `models/deepseek_v41/compressor.py` 和
`ops/triton/compressor/compressor_triton.py` 的 `TOKEN_ALIGNED` pool/RMS 路径。
vllm-ascend 参考目录 HEAD 为 `2581a69bcc16ee6af56e72985a15799bb5f61808`；这些文件的
源码 hash 随验证摘要记录。SGLang 镜像源码树没有可用 Git 身份，以绝对来源路径和文件
hash 记录，不能把镜像文件状态直接当作某个上游提交资格。

AscendFlow 已能表达浮点 pooling/norm，但当前没有写 INT32/INT64 元数据的 DSL 原语，
完整操作还需要持久状态发布与接受位置输出。本轮采用 Ascend C 完成这一整体接口，
**没有修改编译器或在 emitter 注入未建模指令**。Ascend C 写法参考本地
`reference/cann-source/asc-devkit-public-v9.1.0` 的 `DataCopyPad`、`ReduceSum`、
`GlobalTensor/LocalTensor` 和 `TPipe` 事件接口。未使用跨核 barrier，不扩大事件资源。

## Provisional 与 commit

每个 KV source/layer 持有独立状态：

| Tensor | 类型与形状 | 含义 |
|---|---|---|
| `pending` | FP32 `[slots,2,512]` | 当前未配对偶数位置 token 的 `(KV, score)` |
| `committed_lengths` | INT64 `[slots]` | 已正式接受的原始 token 个数，即下一 token 的位置 |

当 committed length 为奇数时，pending 有效；偶数时其旧内容无语义。
C2 只有一个未配对行，故不引入旧 V4 的 ratio4/128 或 32-row ring 接口。
chunk 切分可以改变 inactive pending 的旧字节，完整输出、长度和 live pending 必须一致。
恢复奇数长度前缀必须同时恢复该 token 的两份 FP32 projection。

```python
from deepseek_v4_1_kernels.ops.compressor import CompressorState, ProjectedCompressor

state = CompressorState.allocate(256, device="npu:0")
op = ProjectedCompressor(2, gamma_fp32, state, library=library)
# Cu=[0,...,T]，可含空请求；request_ids 每次必须唯一。
p = op.prepare(kv_fp32, scores_fp32, cu_int32, request_ids_int32)
# p.latent BF16[T,512], p.pooled FP32[T,512]
# p.positions / p.completion_positions INT64[T], p.rope_positions INT64[T]
# p.starts INT64[B]
accepted_positions, accepted_rope_positions, status = op.commit(p, accepted_prefix_int32)
```

prepare **只读**持久 state。输出与输入 token 行对齐：C1 每行完成；C2 仅原始位置为
奇数的行完成，其他行的 latent/pool 为零，两种位置均为 −1。
有效 `positions`（也可读 `completion_positions`）是 **pair 最后一个 token 的原始位置**，
不是压缩行号；压缩逻辑行是 `positions//ratio`。
**C2 的 RoPE 使用 pair 第一个 token 的偶数原始位置**：原生直接输出
`rope_positions = completion_positions - 1`，C1 两者相同，invalid 保持 −1。
这是 SGLang `low_ratio_compress.py` 的 `freqs[positions-1]` 与 vllm-ascend
`dsa_v41.py` / `c2_ring_metadata.py` 的 `source_positions` 语义；不能把完成位置或压缩行号
当作 RoPE source position。接口显式区分，调用方无需手动修正。

`starts[B]` 是 prepare 捕获的 committed length，用于拒绝过期 commit。
commit 只接受每请求前 `accepted_prefix[b]` 行；按接受后的奇偶更新 pending 和长度。
全部拒绝时状态不变。`accepted_positions[T]` 和 `accepted_rope_positions[T]` 对拒绝行和
未完成 pair 都为 −1，只有接受且完成的行可用于正式 cache 发布。这样被拒绝 draft
不进入下一次的 pool state。

| status 值 | 含义 | 状态与 accepted_positions |
|---:|---|---|
| 0 | 成功 | 仅接受指定前缀 |
| 1 | 接受长度不在 `[0,qlen]` | 本请求不更新，位置全 −1 |
| 2 | prepare snapshot 已过期 | 本请求不更新，位置全 −1 |
| 3 | request/state ID 无效 | 本请求不更新，位置全 −1 |

status 是设备 Tensor；forward 不回读它。调用方应在合适的 graph/scheduler 边界检查。
这套接口支持 speculative **prefix accept/reject**，不支持撤销已经提交的历史 token。
若需要后者，调用方须保存并恢复 `(pending, committed_lengths)` 的一致快照。

## 调用合同与 Graph

所有 Tensor 为同一 NPU 上连续 ND，gamma 为 FP32 `[512]`，Cu 为 INT32 `[B+1]`，
request_ids 为 INT32 `[B]`，accepted prefix 为 INT32 `[B]`。
Tensor 实际字节区间必须互不重叠；wrapper 检查 shape/dtype/layout/alias。
Cu 必须从 0 开始、单调不减、末项为 T；request ID 在同一次 forward 中唯一；
有效长度非负，长度+本次 token 数不溢出 INT64。设备元数据内容合法性由调用方负责，
host 不做隐式 D2H 检查。

同一状态的 prepare、commit、重置和复用必须由调用方在 stream 上正确排序，不能在多个
stream 无同步并发操作。prepare 的 projection/Cu/request IDs 在 commit 完成前不得改变。
请求释放后重新使用槽时，必须在旧计算结束后重置 length=0；此时旧 pending 自动 inactive。

`prepare(..., out=, pooled=, positions=, rope_positions=, starts=)` 与
`commit(..., positions=, rope_positions=, status=)` 支持调用方预分配所有输出，地址稳定。
capture 前在相同 stream warmup；graph 中只更新 Tensor 内容，不改变地址或 shape。
kernel 通过当前 Torch stream launch，并记录 allocator stream lifetime。
图存活期间须保留 op、state、provisional 与全部输入/输出 Tensor。

元数据写入用 UB staging + `DataCopyPad`，避免多个 core 对相邻 INT64 元素作 GM scalar
cache-line 写回。commit 的 accepted positions 每请求以至多 32 元素块写出。
所有 scalar/vector、MTE2/vector、vector/MTE3 和 scratch 复用均有对应有限事件交接。

## 与 RoPE / Indexer / KV cache 的边界

`p.latent.view(T,1,512)` 可用于主长程 KV 的 RoPE；同一份未旋转 normalized latent
先经过 BF16 `wk` 投影与 index-K norm，再交给 INT8 Indexer K quant/scatter。
调用方用有效 `rope_positions` 选择 compact FP32 cos/sin。

本组件没有 physical cache slot 参数。必须按 request 页表把 `position//ratio` 映射为
平坦物理行，再交给 BF16/INT8 scatter；−1 的位置应保持 −1 slot。
正式发布只能使用 accepted_positions。verify attention 需要的临时 proposal KV 由调用方
提供独立 provisional 布局/可见长度；不能把本组件的 pool state 安全性扩称为已实现整条
speculative cache rollback。

## 构建与验证

```bash
ASCEND_RT_VISIBLE_DEVICES=4 ASCEND_DEVICE_ID=0 \
  deepseek_v4_1_kernels/.venv/bin/python \
  -m deepseek_v4_1_kernels.tests.operators.test_compressor --physical 4 --build
```

独立构建入口：`ops.compressor.build_compressor(output)`，源码 `native/compressor.asc`，导出
`dsv41_compressor_prepare_launch`（12 Tensor 指针 + tokens/batches/slots/ratio）和
`dsv41_compressor_commit_launch`（11 Tensor 指针 + batches/slots/ratio）。
host 查询 `dsv41_compressor_abi_version()` 必须返回 2；Python 加载先核对版本，旧库缺少
查询或版本不同会明确要求重建，不会把新参数列表传给旧 kernel。
root 构建系统可以直接把 `compressor: compressor.asc` 注册为普通独立组件；本文件不修改
共用 build/cache 系统。每次构建的编译进程组受 300 秒硬上限保护。

独立 CPU oracle 用显式二行 FP32 softmax/加权、BF16 handoff、FP32 RMS 公式验证；
覆盖 C1/C2、M=0,1..8,33,257、prefix=0/1/127、跨页位置、跨 chunk、pre-fill→decode、
六 token verify、不同接受前缀、全部拒绝、多个请求与空请求、请求状态隔离，
Graph replay 更新 projection/gamma/state/Cu/request IDs/accepted metadata。
另检查过期 snapshot、无效 accepted prefix/slot 拒绝、FP32 pending 精确复制、
拒绝把 BF16 projection 作为 C2 输入。逐项结果和来源/产物 hash 保存在独立验证 JSON 中。
