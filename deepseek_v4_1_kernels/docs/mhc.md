# DeepSeek V4.1 mHC：独立算子

实现覆盖真实的 FP32 mixing projection、triplet/Sinkhorn、输入 collapse + 主 RMSNorm、
post 更新和 V4.1 head。没有要求调用者预计算 projection 或统计量，也未改编译器或上游 SGLang。
已提供 SGLang 接入补丁；统一 Cube/AIV 路径完成独立算子与 Graph 验证，
并通过32K server生成、32769-token跨块和target/draft batch1..8 Graph回归。
本轮整模型性能和显存记录见[mxfp4 prefill](mxfp4_prefill.md)，完整任务质量仍未验收。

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

AscendFlow 提供统一投影和三个状态操作：

| entry | 工作 |
|---|---|
| `mhc_project` | 所有 M>0 共用 IEEE FP32 Cube/AIV 流水线，L1 驻留权重、平方和及投影归并 |
| `mhc_combine_norm` | previous_pre collapse，保留 BF16 中间舍入，再 FP32 主 norm |
| `mhc_post` | 读取每个 residual tile 一次，生成全部 4 条输出 stream |
| `mhc_collapse` | SGLang 最终 head 的 FP32 展平 state→BF16 collapse，保留独立 final norm 边界 |

投影仅保留 `ascendflow_ops/mhc_project.py` 一种实现，prefill、decode、verify 共用；
没有小行数 vector 投影或第二套投影 kernel。M=0 不发射 kernel。
`native/mhc.asc` 的唯一入口 `dsv41_mhc_reduce_stats_launch` 读取完整投影和平方和，
按 K split 顺序以 FP32 归并，再完成 mixing RMS、pre/post 和 20 轮 Sinkhorn。4×4 的窄轴归约/广播用 asc-devkit 9.1 的
`ReduceRepeat`、`Brcb`、`Gather`、`DataCopyPad` 实现。输出为连续 FP32
`[T,4]`、`[T,4]`、`[T,4,4]`。

按行块数量选择运行时 K 分区数：`splits=min(10,max(1,20//ceildiv(M,128)))`。
每个 `(K split, token 行块)` 有唯一 Cube/AIV producer，K 分区按 `panel % splits`
分配；投影和平方和输出为 `[splits,padded_M,32]` 与 `[splits,padded_M]`。
1–8 token 使用10个 Cube 分担 K；足够多行块时 splits=1，保留 L1 驻留权重的行块流水线。
同一份离线动态 M/SPLITS 产物服务全部行数；未复制 kernel 或恢复 vector fallback。

投影采用 BM128/PK2048/BK256/CK64，
20 AIC + 40 AIV，输入仍为BF16，Fn始终为FP32。AIV把输入无损转FP32，
发布到双缓冲ring，同时用独立scratch计算平方和；DMA和平方操作只读同一转换结果，
避免原地平方造成MTE3→V串行等待。Cube按K分区将32×2048权重保留在L1，
连续处理token块，内部双缓冲预取输入；24列补齐为32列的零区域只初始化一次。
Cube产品经另一组ring交给AIV，后者以FP32累计到投影输出。
所有ready、最后reader退休和双AIV贡献均由AscendFlow生成，没有手写event或全局barrier。
不启用HF32，不将Fn截断为BF16；矩阵分块改变了合法FP32归约顺序。

输入ring为40 MiB，产品ring为0.625 MiB，由同一MHC实例按stream持有并跨层、跨长度复用，
不按不同M的runtime binding重复分配。内核没有内部arena。32K时另有4 MiB投影和
0.125 MiB平方和，替代旧160 MiB partial；两者每次调用先清零。triplet输出另占3 MiB。
这些缓冲均按真实生命周期计量，未按层累加。并发stream各自持有ring；Graph期间地址稳定。

dav-2201 原始 `rsqrt` 是近似值，早期 combine 中约 25% BF16 元素差一 ULP。
现在 mixing RMS 和主 RMSNorm 都在算子内部做两次 FP32 Newton refinement。
Fn/scale/base、统计和 Sinkhorn 状态始终是 FP32，residual、collapsed handoff、最终输出为 BF16。

原生构建组件名为 `mhc`，输出 `libdsv41_kernels.so`。AF entry 各自构建为共享库；运行默认布局：

```text
build/af/mhc_project/mhc_project.so
build/af/mhc_combine_norm/mhc_combine_norm.so
build/af/mhc_post/mhc_post.so
build/af/mhc_collapse/mhc_collapse.so
build/native/libdsv41_kernels.so
```

支持动态 T，不按 1..8 分别编译，也不将 core 数量当作 batch 上限。
单次构建仍执行 300 秒总期限。产物使用 root builder 的内容缓存/独立真实路径，
不得覆盖已加载或被 Graph 引用的库。

## Python 接口

```python
from deepseek_v4_1_kernels.runtime.ascendflow import TorchRuntime
from deepseek_v4_1_kernels.ops.mhc import MHC

with TorchRuntime() as runtime:
    op = MHC(runtime, artifacts=".../mhc", native_library=".../libdsv41_kernels.so")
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
真实层0参数的T1/6/33状态机与改输入Graph测试见外层 `tests/test_dsv41_mhc.py`。
4路FP32归约顺序可能在中间BF16舍入边界两侧，测试同时保留FP64和独立顺序FP32参考，
并限制相对L2误差；不能把这种差异描述成逐位一致。

`out` 和 `workspace` 可由调用者持有并复用；省略时 eager 会显式分配输出。
Graph capture 前预分配并 warmup，Graph owner 强引用 operator/runtime、全部输入、workspace
与输出直到最后一次 replay 完成。内容可以通过同 stream copy 或正确的 event 依赖更新；
不能在 Graph 活跃期间 resize、释放或更换地址。wrapper 拒绝输出/工作区与输入的别名，
并对原生 launcher 的真实 tensor reader/writer 做 stream 记录。

## FP32 Cube/AIV 验收（2026-10-28）

统一路径独立测试158项通过：含M0..8、33、129、255/256/257及各K分区数边界、更新输入/权重后的
非默认stream Graph（含1/6/8 token）、零/极小/大幅值及饱和输入；8K/32K覆盖全输出有限性与跨group/行块采样。
第0/20/39层attention和FFN的真实checkpoint参数均与独立FP64/FP32参考核对。
每个K分区分别对照独立参考，包含20个core不能整除分区数的空闲group。
不同M之间ring地址保持不变，内部arena为零；输入、workspace和输出canary检查通过。
BF16全链最大relative L2为5.46e-5。combine沿用集成测试的三种参考：
FP64 einsum、FP32 einsum、显式四项顺序FP32，原有逐元素和aggregate容差保持不变。

增量构建与验证：

```bash
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.build \
  --backend ascendflow --operators mhc_project --jobs 1
python -m deepseek_v4_1_kernels.build --components mhc --jobs 1
ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 \
  deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests.operators.test_mhc \
  --model /mnt/models/DeepSeek-V4.1-Flash-1017
```

性能入口 `benchmarks/mhc.py` 使用 `--only project` 或 `--only stats` 等选择计时范围，
记录包含输出清零的投影跨度、完整stats和combine/post/head链；同时报告有效FLOPs、
补齐FLOPs、TFLOPS与输出/ring的buffer容量。Graph事件跨度和msprof设备task分开报告。
原始记录保存在忽略的 `runs/mhc_cv_20261028/`，不将单算子收益外推为整模型加速比。
启动脚本在加载模型前检查新预编译库及原生symbol，forward不编译或回退。

## 统一路径性能（NPU0 / 910B3）

固定输入、warm weights，Graph 内每次4调用、9轮中位数；投影计时包括清零。
所有行数均调用同一个 Cube/AIV kernel，Fn 和乘法累加维持 IEEE FP32。

| token 数 | K 分区数 | 投影 ms | stats ms（含 RMS / Sinkhorn） | 投影有效 TFLOPS |
|---:|---:|---:|---:|---:|
| 1 | 10 | 0.033 | 0.041 | 0.02982 |
| 6 | 10 | 0.034 | 0.042 | 0.1732 |
| 8 | 10 | 0.034 | 0.043 | 0.2308 |
| 8192 | 1 | 0.503 | 1.523 | 16.01 |
| 32768 | 1 | 1.481 | 5.548 | 21.75 |

32K 有效 FLOPs 为32.212 GFLOP，补齐至32列后为42.950 GFLOP；有效 TFLOPS
仅以前24列计量。该形状完整 stats/combine/post/head 链为24.369 ms，
其中 post 为14.882 ms，不能将投影提速直接当作整个 mHC 链或模型的提速。
每 stream 固定 ring 为40.625 MiB；本性能进程同时保留 warmup 和 Graph 两个
stream 的 ring，共81.25 MiB。32K 调用方 workspace（含 triplet）为7.125 MiB。

K维并行改动前的统一产物 msprof 最后5次设备 task 中位数（不作为当前产物PMU）：task 为1.472 ms，
AIC MAC busy 为44.8%，AIC MTE2为82.8%，AIV vector为45.0%。
`cube_utilization` 的97.25%是core覆盖/占用指标，不能解释成MAC算力利用率。
C/V流水线已重叠，但FP32输入搬运仍为主要限制，尚未打满Cube。
原始CSV和汇总保存在忽略的 `runs/mhc_cv_20261028/profile_unified/` 与
`pmu_unified.json`；不将profiler task时间与含清零的Graph事件跨度混用。

SGLang 补丁真实 HcState 的1/6/33 token、checkpoint参数、head与改输入Graph
已单独通过；随后32K server及跨块回归通过，但未单独隔离mHC改动做整模型A/B。
小batch的1/6/8 token投影原为158.015/161.845/158.700 µs，K维并行后为
32.965/34.045/34.070 µs；完整stats为41.380/42.075/42.805 µs。
32K投影原为1.485 ms，现为1.481 ms，保持原有水平。
普通性能与产物身份记录为 `runs/mhc_cv_20261028/performance_splitk.json`；
修改前数据为同目录的 `performance_unified.json`。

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
