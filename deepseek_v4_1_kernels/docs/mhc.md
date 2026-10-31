# DeepSeek V4.1 mHC

V4.1 / 910B 的独立 AscendFlow 算子与 SGLang 状态机接入。
所有 mHC 计算均使用工具链 JIT；不需要 native mHC 组件。

## 语义依据

已核对当前 `/sgl-workspace/sglang/python/sglang/` 中：

- `srt/models/deepseek_v4_mhc.py` 的 `_mix_stats_impl`、`_combine`、`post`；
- `kernels/ops/layernorm/mhc.py` 的 `_hc_split_sinkhorn_torch` 和 `hc_combine`；
- `srt/models/deepseek_v4.py` 的 V4.1 最终 head 路径；
- `srt/configs/deepseek_v41.py` 的 `hc_pre_from_prev_sublayer=True`。

`srt/layers/hyperconnection.py` 的 GatedResidual/Gemma 分支不是本模型 mHC 的计算公式，
不将其移植为 DeepSeek V4.1 实现。vllm-ascend `models/deepseek_v41/model.py` 的
`hc_pre(..., pre_mix=...)`、`hc_collapse` 与 `hc_post` 作为 lag 和 post 方向的交叉参考。

固定 residual 为 BF16 `[T,4,5120]`，Fn 为 FP32 `[24,20480]`，scale 为 FP32 `[3]`，
base 为 FP32 `[24]`。令 `r` 为每 token 展平的 20,480 维向量：

```text
mix = (r @ Fn.T) * rsqrt(mean(r²) + rms_eps)
pre  = sigmoid(mix[0:4] * scale[0] + base[0:4]) + hc_eps
post = 2 * sigmoid(mix[4:8] * scale[1] + base[4:8])
L    = reshape(mix[8:24] * scale[2] + base[8:24], [4,4])
```

`rms_eps=1e-20` 来自当前 checkpoint。`hc_eps=1e-6` 用于 pre 和 Sinkhorn，
**不能把 `1e-6` 误用于主 layer RMSNorm 或 mixing RMS**。主 layer norm epsilon 是
AscendFlow artifact 的 `NORM_EPS`（默认 `1e-20`）；mixing RMS epsilon 是 wrapper 的
独立 `rms_eps` 参数，二者没有共享一个“通用 eps”。

4×4 Sinkhorn 共 20 轮：首轮为稳定 row softmax **之后加 eps**，再除以 column sum + eps；
后续 19 轮分别除以 row sum + eps、column sum + eps。首轮不能替换成分母加 eps 的常规
row normalization；20 轮也不是保证任意尖锐 logits 都已精确收敛的条件。

V4.1 的 lag 必须保留：当前 `pre` 给 **下一条 connection** 使用。本条 sublayer 输入为
`main_norm(BF16(sum_i previous_pre[i] * R[i]))`。第一条没有 previous_pre 时选择 `R[:,0,:]`。
post 使用 **当前** post/comb：

```text
R_next[i,h] = BF16(post[i] * X[h] + sum_j comb[j,i] * R[j,h])
```

comb 的 source/destination 方向是 `[j,i]`。主模型最后的 V4.1 head 是 last_pre collapse
再 final norm，复用同一 combine kernel；没有实现已淘汰 V4 的独立 learned hc_head_fn。

## 实现与调度

| AscendFlow entry | 合同 |
|---|---|
| `mhc_project_vector` | 小 M 的 FP32 向量 GEMV，10 个 K 分片 × 3 组输出列 |
| `mhc_project` | 较大 M 的 FP32 Cube/AIV 投影和平方和，L1 驻留权重 |
| `mhc_reduce_stats` | 按 K split 顺序归并、mixing RMS、sigmoid、20 轮 Sinkhorn |
| `mhc_stats_post` | 归并/RMS/Sinkhorn 与 post 融合；各 hidden tile 独立计算 triplet |
| `mhc_combine_norm` | previous_pre collapse → BF16 舍入 → 主 RMSNorm |
| `mhc_post` | 独立 post，保留 BF16 state 边界 |
| `mhc_post_combine_norm` | post → BF16 state → current_pre collapse → BF16 → 下一主 norm |
| `mhc_collapse` | 最终 head 的 FP32 展平 state → BF16 collapse，final norm 独立 |

投影 M≤8 选择向量路径，其余使用 Cube。两者均完整覆写 partial、平方和及 padding，
不需要独立清零任务。按行块选择 `splits=min(10,max(1,20//ceildiv(M,128)))`，
输出为 FP32 `[splits,padded_M,32]` 和 `[splits,padded_M]`，行补齐到 BM128。
每个 K 分片有唯一 producer；投影结束后通过 kernel 边界保证归并输入已完成。

Sinkhorn 在 UB 中使用 8×8 物理 tile，只有前 4 行/列参与模型计算。
稳定 softmax 的 padding 为负无穷，exp 后为零；只给有效四列加 eps。
归约与广播使用 AscendFlow 的 `reduce_sum`、`reduce_max`、`brcb`，
窄 GM 行通过带完整 UB envelope 的精确 tail DMA 写出，不越过 16 字节的 pre/post 行。

小 batch 的已完成 Tensor sublayer 输出在 M≤10 时使用 `mhc_stats_post`，
每个 token 划为 4 个 D1280 tile，各 tile 重算小矩阵，tile 0 唯一发布 triplet。
其他 tile 直接消费自己的 UB 系数；没有跨核 reader、SyncAll 或全局自旋。
独立接口支持任意 M，阈值只属于 SGLang 性能策略。
存在 precomputed triplet 或 collective/deferred 输出时，保留对应上游状态机入口。
M≥16 且下一连接允许融合时，使用 `mhc_post_combine_norm`；其余边界调用独立操作。

residual、post state 和 collapsed handoff 保持 BF16；Fn/scale/base、统计和 Sinkhorn 为 FP32。
RMS 使用 FP32 `sqrt`、`div(1,sqrt)`。当前投影仍使用 FP32，未启用 HF32。
Cube 的 BM128/PK2048/BK256/CK64 几何使用 20 AIC + 40 AIV；
向量投影使用 30 AIV。两者均按行循环，不将核数或调度阈值作为 batch 上限。
Cube 输入/产品 ring 共 40.625 MiB，由 MHC 实例按 stream 持有并跨层、跨长度复用；
向量投影无此 ring。Graph 捕获前预热，replay 时地址保持稳定。

## Python 接口

```python
from ascendflow import TorchRuntime
from deepseek_v4_1_kernels.ops.mhc import MHC

with TorchRuntime() as runtime:
    op = MHC(runtime)
    workspace = op.workspace(residual)
    result = op.pre(
        residual,
        fn,
        scale,
        base,
        norm_weight_fp32,
        previous_pre,
        workspace=workspace,
        out=normalized,
    )
    op.post(
        sublayer_output,
        residual,
        result.triplet.post,
        result.triplet.comb,
        out=next_residual,
    )
    op.head(next_residual, result.triplet.pre, final_norm_weight_fp32, out=head_output)
```

`norm_weight_fp32` 是 FP32 `[5120]`，若源权重为 BF16，可在启动时无损转 FP32 一次。
forward 不做隐式 dtype/layout 转换。`stats(...)` 和 `combine(...)` 也可分别调用，允许
调用方自行安排 stats side stream；跨 stream 的 ready/join 依赖必须由调用者建立。

`collapse(fp32_state, last_pre)` 用于当前SGLang已分离的最终head：输入为FP32
`[T,20480]`或`[T,4,5120]`，输出BF16 `[T,5120]`，随后由原模型final norm归一化。
该入口不要求复制或重写整个model forward；独立接口仍可用 `head` 一次完成collapse与norm。
外层补丁 `moe_ascend_npu.patches.dsv41_mhc` 保留官方 `HcState` 状态机，替换stats、
combine、post与最终collapse，且将BF16主norm权重在load后缓存成FP32。
真实层0参数的T1/6/8/9/10/11/15/16/33/129状态机与改输入Graph测试见外层 `tests/test_dsv41_mhc.py`。
4路FP32归约顺序可能在中间BF16舍入边界两侧，测试同时保留FP64和独立顺序FP32参考，
并限制相对L2误差；不能把这种差异描述成逐位一致。

`out` 和 `workspace` 可由调用者持有并复用；省略时 eager 会显式分配输出。
Graph capture 前预分配并 warmup，Graph owner 强引用 operator/runtime、全部输入、workspace
与输出直到最后一次 replay 完成。内容可以通过同 stream copy 或正确的 event 依赖更新；
不能在 Graph 活跃期间 resize、释放或更换地址。wrapper 拒绝输出/工作区与输入的别名，
AscendFlow runtime 按真实 tensor 生命周期记录 consumer stream。

## 验证与构建

独立数值参考分别使用 FP64 公式与 FP32 计算，保持原有误差预算。
覆盖 M0..9、小 batch 6、策略边界、prefill 尾行、每个 K 分片、padding/canary、
零/极小/大幅值、饱和 sigmoid/softmax、非默认 stream、更新全部输入后的 Graph，
以及 8K/32K 统计采样和 checkpoint 层 0/20/39 的 attention/FFN 参数。
融合 stats/post 另覆盖 triplet、BF16 post、唯一 writer 和大 M 行循环。
SGLang HcState 测试覆盖 eager、Graph、head 与两处 BF16 舍入边界。
完整任务质量仍未验收，单算子数值资格不代表整模型质量资格。

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
ASCEND_RT_VISIBLE_DEVICES=1 ASCEND_DEVICE_ID=0 \
  deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests.operators.test_mhc \
  --model /mnt/models/DeepSeek-V4.1-Flash-1017

# 显式离线构建仅供独立验收；实际接口统一使用工具链 JIT。
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.build \
  --backend ascendflow --operators mhc_reduce_stats mhc_stats_post --jobs 1
```

`benchmarks.mhc` 提供 `project`、`reduce_stats`、`stats`、`stats_post`、
`combine_norm`、`post`、`post_combine_norm`、`head`、`chain`、`fused_chain`、`tiled_chain`。
Graph 事件跨度与 msprof task 时间需分别报告；`--weight-copies` 控制轮换 Fn 地址。
产物身份、原始数据与实验记录保存在忽略的 `runs/`，不写入文档。
