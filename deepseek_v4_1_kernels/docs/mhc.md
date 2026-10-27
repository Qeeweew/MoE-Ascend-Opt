# DeepSeek V4.1 mHC：独立算子

实现覆盖真实的 FP32 mixing projection、triplet/Sinkhorn、输入 collapse + 主 RMSNorm、
post 更新和 V4.1 head。没有要求调用者预计算 projection 或统计量，也未改编译器或上游 SGLang。
当前状态是 910B3 独立算子与 Graph 验证完成，尚未接入完整模型。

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

## 实现和构建入口

AscendFlow `ascendflow_ops/mhc.py` 提供四个 entry：

| entry | 工作 |
|---|---|
| `mhc_project` | 全量 FP32 Fn projection + residual square sum，固定 split-K=40 |
| `mhc_combine_norm` | previous_pre collapse，保留 BF16 中间舍入，再 FP32 主 norm |
| `mhc_post` | 读取每个 residual tile 一次，生成全部 4 条输出 stream |
| `mhc_collapse` | SGLang最终head的FP32展平state→BF16 collapse，保留独立final norm边界 |

`mhc_project` 的每个 K 分片是 512 维，输入来自 4×10 个 hidden 分片。每个分片对 24 行
完整 FP32 Fn 进行乘法/归约，输出 FP32 `[T,40,32]`；前 24 项为 dot partial，第 24 项为
square sum，剩余 7 项为零。这些是 **算子内部 workspace**，不是调用方提前计算的主功能。
没有把 FP32 Fn 强制转成 BF16 以省略计算。

`native/mhc.asc` 提供 `dsv41_mhc_sinkhorn_launch`。它按固定顺序归并 40 个分片，完成
mixing RMS、pre/post 和 20 轮 Sinkhorn。4×4 的窄轴归约/广播用 asc-devkit 9.1 的
`ReduceRepeat`、`Brcb`、`Gather`、`DataCopyPad` 实现；未向 AscendFlow 添加能力或静默 fallback。
输出分别为连续 FP32 `[T,4]`、`[T,4]`、`[T,4,4]`。

dav-2201 原始 `rsqrt` 是近似值，早期 combine 中约 25% BF16 元素差一 ULP。
现在 mixing RMS 和主 RMSNorm 都在算子内部做两次 FP32 Newton refinement。
Fn/scale/base、统计和 Sinkhorn 状态始终是 FP32，residual、collapsed handoff、最终输出为 BF16。

原生构建组件名为 `mhc`，输出 `libdsv41_mhc.so`。AF entry 各自构建为共享库；运行默认布局：

```text
build/mhc/mhc_project/mhc_project.so
build/mhc/mhc_combine_norm/mhc_combine_norm.so
build/mhc/mhc_post/mhc_post.so
build/mhc/mhc_collapse/mhc_collapse.so
build/native/libdsv41_mhc.so
```

支持动态 T，不按 1..8 分别编译，也不将 40 个 vector workers 当作 batch 上限。
单次构建仍执行 300 秒总期限。产物使用 root builder 的内容缓存/独立真实路径，
不得覆盖已加载或被 Graph 引用的库。

## Python 接口

```python
from ascendflow.runtime.torch import TorchRuntime
from deepseek_v4_1_kernels.ops.mhc import MHC

with TorchRuntime() as runtime:
    op = MHC(runtime, artifacts=".../mhc", native_library=".../libdsv41_mhc.so")
    workspace = op.workspace(residual)
    result = op.pre(residual, fn, scale, base, norm_weight_fp32, previous_pre,
                    workspace=workspace, out=normalized)
    op.post(sublayer_output, residual, result.triplet.post, result.triplet.comb,
            out=next_residual)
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
真实层0参数的T1/6/33状态机与改输入Graph测试见外层 `tests/test_dsv41_mhc.py`。
4路FP32归约顺序可能在中间BF16舍入边界两侧，测试同时保留FP64和独立顺序FP32参考，
并限制相对L2误差；不能把这种差异描述成逐位一致。

`out` 和 `workspace` 可由调用者持有并复用；省略时 eager 会显式分配输出。
Graph capture 前预分配并 warmup，Graph owner 强引用 operator/runtime、全部输入、workspace
与输出直到最后一次 replay 完成。内容可以通过同 stream copy 或正确的 event 依赖更新；
不能在 Graph 活跃期间 resize、释放或更换地址。wrapper 拒绝输出/工作区与输入的别名，
并对原生 launcher 的真实 tensor reader/writer 做 stream 记录。

## 已修复的嵌套 UB 生命周期缺陷

原始 combine 在同一 raw UB 上嵌套执行“token loop → stream loop DMA/cast”。
旧编译器 T257 的最大误差为 10.640625，误差 >0.1 的元素有 605,624 个；
旧失败库与报告仍保存在 `build/mhc-agent/sync-repro/`，不覆盖历史证据。

根因是稳定 cell credit 的相邻性前提不足：条件 child 的保守访问前沿同时保留
“首个 cast→下一外层写”和“首个 cast→内层首写”。外层的长生命周期被允许与
内层 steady release 共用 event ID，内层 Wait 可能消费外层尚未结束的通知，
后续 Set 覆写二值 flag，提前放行 UB 覆写。CPU 独立事件模型在 n=2 即可重现。

`AscendFlow/src/analysis/cell_channels.py` 现在对同 ownership/role/route 的完整
片段集检查重复 Set/Wait 实际位置。重叠 fan-out/fan-in 片段保持独立 credit；
其它相邻片段继续共享，跨 credit 复用须另行取得已有消费回传证明。
没有增加全局 barrier、loop drain、buffer 或特殊 shape 判断。

最小 CPU 回归位于 AscendFlow `tests/sync/test_nested_cell_channels.py`。
原复现已移入 `tests/probes/mhc_nested_raw.py`，实机验收入口为：

```bash
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests \
  --suite compiler --case nested_raw --physical 6 -- --build
```

44 项 eager/Graph/canary 检查覆盖 M0/1/6/39/40/41/80/81/257/512、Initial0/1，
同时对照 FP64 公式与明确 FP32 累加/中间 BF16 舍入合同。
编译器完整 analysis/sync/integration/operators 回归 2073 项通过。
生产 combine 保留一次 DMA 的四平面布局；单 UB 程序本身已恢复数值与 Graph 资格，
不再依赖改变 source 布局规避编译器错误。
