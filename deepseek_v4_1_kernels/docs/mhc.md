# DeepSeek V4.1 mHC

V4.1 / 910B 的 DeepJIT Ascend C 算子与 SGLang 状态机接入。
先显式构建 native `mhc` host 组件，再按实际输入 prepare。流水见 `native/mhc/README.md`。

## 语义依据

已核对当前 `/sgl-workspace/sglang/python/sglang/` 中：

- `srt/models/deepseek_v4_mhc.py` 的 `_mix_stats_impl`、`_combine`、`post`；
- `kernels/ops/layernorm/mhc.py` 的 `_hc_split_sinkhorn_torch` 和 `hc_combine`；
- `srt/models/deepseek_v4.py` 的 V4.1 最终 head 路径；
- `srt/configs/deepseek_v41.py` 的 `hc_pre_from_prev_sublayer=True`。

`srt/layers/hyperconnection.py` 的 GatedResidual/Gemma 分支不是本模型 mHC 的计算公式，
不将其移植为 DeepSeek V4.1 实现。vllm-ascend `models/deepseek_v41/model.py` 的
`hc_pre(..., pre_mix=...)`、`hc_collapse` 与 `hc_post` 作为 lag 和 post 方向的交叉参考。

当前 checkpoint 的 residual 为 BF16 `[T,4,5120]`，Fn 为 FP32 `[24,20480]`，scale 为 FP32 `[3]`，
base 为 FP32 `[24]`。令 `r` 为每 token 展平的 20,480 维向量：

```text
mix = (r @ Fn.T) * rsqrt(mean(r²) + rms_eps)
pre  = sigmoid(mix[0:4] * scale[0] + base[0:4]) + hc_eps
post = 2 * sigmoid(mix[4:8] * scale[1] + base[4:8])
L    = reshape(mix[8:24] * scale[2] + base[8:24], [4,4])
```

`rms_eps=1e-20` 来自当前 checkpoint。`hc_eps=1e-6` 用于 pre 和 Sinkhorn，
**不能把 `1e-6` 误用于主 layer RMSNorm 或 mixing RMS**。主 layer norm epsilon 是
原生主 norm 的固定 epsilon `1e-20`；mixing RMS epsilon 是 wrapper 的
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

| 运算 | 合同 |
|---|---|
| `mhc_project_vector` | 小 M 的 FP32 向量 GEMV，10 个 K 分片 × 3 组输出列 |
| `mhc_project` | 较大 M 的 FP32 Cube/AIV 投影和平方和，L1 驻留权重 |
| `mhc_reduce_stats` | 按 K split 顺序归并、mixing RMS、sigmoid、20 轮 Sinkhorn |
| `mhc_stats_post` | 归并/RMS/Sinkhorn 与 post 融合；各 hidden tile 独立计算 triplet |
| `mhc_combine_norm` | previous_pre collapse → BF16 舍入 → 主 RMSNorm |
| `mhc_post` | 独立 post，保留 BF16 state 边界 |
| `mhc_post_combine_norm` | post → BF16 state → current_pre collapse → BF16 → 下一主 norm |
| `mhc_collapse` | 最终 head 的 BF16 展平 state → BF16 collapse，final norm 独立 |

branches、hidden width、tile/panel/split 和 worker 预算进入 JIT，
请求 rows、由 rows 派生的物理 pitch、epsilon、mean column 和设备数据内容保留运行时输入。branches 为1..8，H 为128的正倍数且不超过8192，
分别来自统计行和双 r64 归约的资源容量；branches 不是请求 batch，M 没有接口上限。
host 查询实际核心数，同时按 UB/L1/L0 预算决定 row tile、K panel、split 与并行组，
不生成尺寸模板积。host/device 参数分类与静态布局见 `native/mhc/README.md`。

投影 M≤8 使用 Vector，compute row tile 为16；GM split pitch 单独补齐到由 L0A
容量推导的128行。只有真实行及其 compute tile 内的 padding 被写入，
compute tile 到 allocation pitch 的间隙不读、不写；该间隙可预填 NaN，
独立参考和 changed-input Graph 检查仍须通过。projection 列按16对齐，
真实 tile 内的列 padding 与尾行由唯一 writer 清零，不增加清零 kernel。
输出连续分配为 FP32 `[splits,padded_M,projection_stride]` 和 `[splits,padded_M]`，
`padded_M` 表示 GM pitch；统计只读取真实行。

较大 M 使用 IEEE FP32 Cube/AIV 流水。Fn 当前 K panel 驻留 L1，A 的双 L1/L0
slot、FP32 L0C 和双 GM ring 的生命周期在 `project_pipeline.h` 中独立维护。
默认 checkpoint 的大尺寸 row tile 为112；单个128行 tile 保留完整128行，
其 L1 K copy extent 相应缩小。每个 K split 有唯一 producer，
projection 与 statistics 通过 kernel 边界衔接。未使用 HF32。Cube 与 Vector
actor 都在本次初始化后显式关闭 FLOAT saturation，保证 IEEE Inf/NaN 和有限值
overflow 传播，不依赖 arch2201 `InitSocState` 未设置的 CTRL48 状态。
原 `MHC_PROJECT_BM64` 开关已不参与当前资源规划。

Sinkhorn 使用 source-major `[B,R,8]` UB 布局，只有 live 行列参加归约与输出。
padding 在 scale 之前为有限零，加 bias 后才变为负无穷，避免负 scale 改变
padding 符号。窄 GM 系数行通过精确 tail DMA 写出；20轮的归约顺序、
首轮无 epsilon 的行归一化与 live-column epsilon 保持原语义。
单行与整 block 统计共享同一主体，按实际绑定几何准备，不预枚举 B/H/M 的组合。

`stats_post` 按 branches 和剩余 UB 容量划分 hidden tile；每个 tile 独立重算
小统计矩阵，tile0 唯一发布 triplet，其他 tile 直接消费自己的 UB 系数。
没有跨核读者或全局自旋。post/combine 保持 FP32 累加以及明确的 BF16
updated/collapse 舍入边界。RMS 以 FP32 sqrt/div 计算 inverse。

Vector/Cube 流水使用裸 Ascend C 指令、固定地址与静态事件，不使用 TPipe/TBuf 或事件池。
reuse credit 只为真实后继消费者发布，退出 drain 覆盖最后 consumer。
完整流水、事件所有权和 SDK 隐式分配限制见 `native/mhc/README.md`。

Python 按 `(device,stream,geometry)` 持有稳定 GM rings，
`MHC()` 只加载 host 扩展，不能从构造器推测输入几何。
`MHC.prepare(residual)` 在捕获前准备实际需要的阶段和当前 stream 的 GM rings；
不同物理 M 可生成不同产物，同配置复用缓存，不预编译未调用阶段。
Graph owner 持有输入、输出、工作区与 operator，replay 期间地址不变。
独立数值、changed-input Graph、运行时非模型维度、padding/canary 和
大尺寸行循环的资格见 `OPERATOR_STATUS.md`；独立 kernel 改善不代表模型收益。

## Python 接口

```python
from deepseek_v4_1_kernels.ops.mhc import MHC

op = MHC()
# 在将要捕获的 stream 中，先用真实 residual 准备入口和稳定 rings。
op.prepare(residual)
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

`collapse(bf16_state, last_pre)` 用于当前SGLang已分离的最终head：输入为BF16
`[T,20480]`或`[T,4,5120]`，输出BF16 `[T,5120]`，随后由原模型final norm归一化。
该入口不要求复制或重写整个model forward；独立接口仍可用 `head` 一次完成collapse与norm。
外层补丁 `moe_ascend_npu.patches.dsv41_mhc` 保留官方 `HcState` 状态机，替换stats、
combine、post与最终collapse，且将BF16主norm权重在load后缓存成FP32。
真实层0参数的T1/6/8/9/10/11/15/16/33/129状态机与改输入Graph测试见外层 `tests/test_dsv41_mhc.py`。
4路FP32归约顺序可能在中间BF16舍入边界两侧，测试同时保留FP64和独立顺序FP32参考，
并限制相对L2误差；不能把这种差异描述成逐位一致。

`out` 和 `workspace` 可由调用者持有并复用；省略时 eager 会显式分配输出。
Graph capture 前预分配并 warmup，Graph owner 强引用 operator、全部输入、workspace
与输出直到最后一次 replay 完成。内容可以通过同 stream copy 或正确的 event 依赖更新；
不能在 Graph 活跃期间 resize、释放或更换地址。wrapper 拒绝输出/工作区与输入的别名，
Torch-NPU 扩展按真实 tensor 生命周期记录 consumer stream。

直接 eager 调用也会通过 native `Kernel::prepare()` 准备本次选中的入口。
SGLang 当前 NPU Graph backend 对每个待捕获形状先执行两次同一 forward，随后才捕获；
target/draft mHC 沿该实际路径准备所需入口，stats 在其实际 stream 上建立 rings。
这不等同于构造器预编译全部入口；调用方若绕过完整 forward 预热，应显式调用
`prepare(residual)`。冷入口在捕获中被明确拒绝。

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

# 构建 mHC host 扩展。
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.build \
  --components mhc --jobs 2

# 进一步提前编译 device；geometry.json 使用实际 kwargs：
# {"mhc": [{"branches": 4, "width": 5120}]}
# M 与 K split 不产生新实例。
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.build \
  --components mhc --jobs 2 --precompile-device --physical 1 \
  --precompile-config geometry.json
```

性能采集与逐组件 fixture 使用[统一 benchmark 合同](../benchmarks/README.md)；旧计时驱动不再提供。
