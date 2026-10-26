# Compressor / Indexer / MLA 串联验收与 DSpark 原语边界

本文件对应独立算子库的组合测试，不代表 SGLang backend、模型加载或 DSpark
scheduler 已经接线。新增测试均不修改官方 SGLang / sgl-kernel-npu，不在线编译
本工程的自定义算子。2026-10-26 主代理已在物理 6 卡串行完成下列最终复验；
原算子代理没有切换设备。

| 测试 | 已通过证据 |
|---|---|
| Compressor / Indexer / MLA | `runs/integration/compressor_attention_chain.json`，22组（10组CPU参考/fixture，12组NPU组合eager/Graph） |
| 官方 Torch Markov/confidence/greedy 基础原语 | `runs/integration/dspark_torch_primitives.json`，4组NPU eager/Graph |
| 官方 classic sampler | `runs/integration/dspark_sampler.json`，3组NPU eager/Graph；主代理记录进程41.6s含首次JIT，这不是kernel延迟 |
| 官方 Markov随机drafting | `runs/integration/dspark_markov_sampling.json`，11组（1组CPU已知向量，10组NPU eager/Graph/edge）；真M6/R256/V129280、TP1 |
| 官方 accepted SWA slot映射 | `runs/integration/committed_swa_locations.json`，19组NPU eager/Graph，INT64 location、INT32/64 mapping及commit，所有canary通过 |

以上JSON均记录`physical_device=6`和`status=passed`。Markov随机drafting的
Philox/Gumbel链由`test_dspark_markov_sampling.py`独立验证，3组seed各自的eager
与两次Graph replay精确匹配独立token及32位Philox probe；其余边界也通过。

## 真实顺序

只读核对的参考路径：

- `reference/vllm-ascend/vllm_ascend/attention/dsa_v41.py` 的
  `_write_compressed_source`：compressor 先返回归一化的 pre-RoPE latent，
  `indexer.update_keys` 读取它，随后才对 latent 做主 KV 的 RoPE 并写缓存。
- 同仓库 `models/deepseek_v41/indexer.py::update_keys`：
  `wk(latent)` → `k_norm` → 尾64维 RoPE → FP32 dynamic-quant scale 及 INT8 code，
  scale 写入缓存时转换为 FP16，不能使用转换后的 scale 重新量化 K。
- 当前镜像 SGLang 的 `kernels/ops/attention/dsv4/low_ratio_compress.py`：
  C1 使用原位置；C2 的 `freqs_cis` 索引是 `positions - 1`。
  因此 C2 odd completion position 与 even RoPE source position 必须分开。

`test_compressor_attention_chain.py` 的设备链为：

1. C1 BF16 / C2 FP32 projected KV（C2 另有 FP32 channel score）进入 prepare。
2. accepted-prefix commit 产生 accepted completion / RoPE positions。
3. device RoPE positions 从显式 FP32 cos/sin cache 收集旋转参数，并将拒绝、
   未完成行的物理 slot 置为 -1。
4. 原始 pre-RoPE latent → AscendFlow BF16 512→128 投影 → D128 RMSNorm →
   Index K RoPE → INT8 量化 → INT8 K / FP16 scale cache。
5. 同一原始 latent → D512 主 KV RoPE → BF16 compressed cache。
6. projected Index Q → query RoPE → 使用 FP16 rounded scale 的 INT8 量化 → QLI。
7. projected main Q / SWA KV 使用 query position 做 BF16 RoPE；主 query 读取
   BF16 SWA 与 compressed caches，QLI indices 直接作为 AscendFlow MLA 的输入。
8. MLA 输出再做 inverse RoPE，验证不额外除掉 trig cache 的 amplitude。

所有张量、状态、QLI metadata/workspace 和输出预先分配；整链捕获到同一个非默认
stream 的 NPU Graph。capture 后替换输入与 CPU scheduler metadata，再 replay；
缓存与输出地址保持稳定。捕获时使用测试中的最大长度，replay 在该容量内缩短、
增长。测试没有在设备算子之间读取 `.cpu()` / `.item()` 或注入 CPU 参考结果。

trig cache 使用测试明确声明的频率、相位、幅度生成；它只是算子输入，**不推导
模型 theta、YaRN 或层到 rope cache 的映射策略**。C2 fixture 会确认误用 odd
位置可造成明显数值变化；也会确认先旋转主 latent 再做 Index K 投影会改变结果。

## 验证范围

- C1/C2，6 token，prefix127/258，跨128-token物理页边界，主 KV 与 Index K
  共用同一 compressed logical-to-physical page table。
- 独立 CPU compressor / matmul / RMSNorm / RoPE / INT8 / scatter / QLI / attention
  参考，并保留逐级检查，区分 BF16 传递误差与消费者错误。
- 所有上下文的 compressed rows 少于512，因此独立全链参考包含全部可见行；
  QLI 排名末位舍入差异不会改变应该参与 attention 的 key 集合。
- C2 reject-all → 接受1个偶数位置 token（形成 pending）→ 新 bonus 完成该 pair →
  接受3个形成下一个 pending → bonus → 全接受6个。拒绝或未完成行不能发布正式
  compressed cache，未使用的 state slot 必须保持不变。
- 压缩 latent 的 BF16误差、FP32 pool、INT8 code/scale、cache publication 与完整
 输出分别比较。K code 的独立数学参考仅允许原生向量除法在半整数边界产生的
  单个 code 差异；不把其他差异当作量化容差。

测试中的物理 slots、query positions 与 lengths 是显式 scheduler 输入。
**尚未验收**：设备端逻辑position到物理slot的完整模型映射、source/consumer层
调度、CED切点/尾部映射的模型调用、异步多请求scheduler、provisional verify KV
布局及可见性，以及完整 DSpark rollback。正式缓存 commit 测试不能证明这些已实现。
主 Q/原始 SWA KV 与 C1/C2初始 projected输入的 GEMM/Norm 是本测试的输入边界，
由各自独立算子测试覆盖；这里不宣称完整 attention layer 已接线。

## DSpark 官方原语与仍缺的调用路径

当前 checkpoint 的 `dspark_block_size=5`，一次 target verify可包含anchor加5个
proposal，即6行。`correct_len` 只计算匹配的 draft proposal；SGLang
`FinalizeAcceptLens` 使用 `correct_len + 1` 作为已forward的verify提交前缀，
其中包含anchor，新的bonus token应在之后的forward再提交到compressor/Engram。

当前镜像源码中：

| 路径 | 真实操作 | 本次检查方式 |
|---|---|---|
| `DSparkV4MarkovHead` | BF16 embedding；默认 FP32 `F.linear` w2；FP32 logits add | 官方 Torch-NPU 真维度 smoke |
| `DSparkConfidenceHead` | hidden/Markov concat；FP32 linear+bias；`sigmoid(raw/sts)` | 同上 |
| `SoftmaxTemp.torch` | FP32温度除法与softmax | 同上；测试已展开per-row temperature |
| greedy accept | argmax；相邻proposal相等；INT32 cumprod/sum；bonus gather | 同上；CPU参考用逐token前缀循环 |
| classic sampling | `sgl_kernel_npu.sample.chain_speculative_sampling_triton` | 直接调用未修改安装包的独立采样测试 |
| block verification | 当前SGLang明确拒绝NPU | 不宣称支持 |
| Markov stochastic drafting | Philox INT64乘法/位运算、Gumbel noise、argmax | `test_dspark_markov_sampling.py`，TP1独立参考与设备Graph另行记录 |
| survival budget选择 | confidence前缀积，FP64 cast，三次stable argsort和scatter_add | `ScheduleVerifyLensTopk`的NPU Torch路径尚需独立资格验证 |
| accepted SWA slot映射 | full cache location→SWA location，按commit length屏蔽 | `test_committed_swa_locations.py`已通过CPU fixture40组及物理6卡NPU19组 |
| scheduler / finalize / cache commit | ragged/padded映射、预算截断、prefix/state/bonus时序 | 尚未接线；算子通过不等于完整DSpark |

`dispatch.inputs_on_cuda` 判断 `.is_cuda`，NPU输入进入 Torch path；模块中存在
Triton实现不能作为NPU会调用它的依据。sampling的NPU特例在SGLang源码中显式
导入 `sgl_kernel_npu.sample`。本测试记录实际安装文件的SHA256，避免用“上游
有接口”替代这台910B3的执行证据。

`test_dspark_torch_primitives.py` 使用 vocab129280/rank256/hidden5120/M6，
检查上述基础原语的 eager 与更新输入Graph。矩阵结果与FP64 CPU乘法分别比较；
接受前缀与bonus使用独立标量循环作参考。

`test_dspark_sampler.py` 使用6个请求、每请求6行、真vocab129280，令同一批次覆盖
accept0..5。显式固定coins和二进制精确稀疏概率，覆盖拒绝后的
`max(target-draft,0)`分布、全接受后的target分布、跨2048词表块与尾部词表、
置换retrieve indices、完整输出canary以及Graph输入更新。它检查确定性算子
语义，不取代随机数质量、top-k/top-p组合或端到端生成质量评估。

`test_dspark_markov_sampling.py` 直接导入当前镜像未修改的
`MarkovSampleStep.execute`。NPU `.is_cuda=False`，实际进入官方Torch path。
输入使用真实rank256/vocab129280/M6：BF16 embedding、默认FP32 Markov w2，
与源模型一致的FP32 step logits。CPU参考用NumPy uint64完整乘积实现
Philox4x32-10，区别于源代码为避开INT64溢出而采用的16-bit分解；先与公开的
zero-key/zero-counter已知向量核对，再核对高32位counter probes及最终token。
uniform按源代码的FP32转换、加0.5和乘2^-32逐步舍入，Gumbel的transcendental
参考以FP64计算后在FP32操作边界舍入。固定seed、step0/3/4、越过2^32及负offset，
混合温度0/正数与Graph更新覆盖随机和greedy路径；另有NaN/Inf/平局、padding与
`has_sampled_rows=False`独立检查。它不涉及TP vocab gather、随机统计质量或完整
draft scheduler。

在本文件范围内仍不能宣称全部DSpark独立原语已资格验收：预算选择的
`survival_probs.to(torch.float64)`、stable排序及`scatter_add_`需要实际910B
smoke；不得因为普通softmax/argmax已通过而假定它们也可用。无条件Triton的
`committed_swa_locations`已独立通过这台910B3，当前无需Ascend C fallback。
ragged layout、inject/compact/scatter
和正式cache提交的模型选择/组合属于后续接线边界，不能被这几个采样测试替代。

`test_committed_swa_locations.py`对当前镜像无条件Triton的官方wrapper及其
未修改device kernel分别验证。wrapper自行分配输出；第二次以相同launch参数
将该kernel写入带前后32个INT32 canary的caller storage，不替换官方allocator。
独立CPU参考使用Python负索引和整数32位wrap语义；fixture覆盖width1/2/6/7/8/33、
B43×6跨256元素tile、空batch/width、INT32/INT64 mapping及commit lengths。
有效负location包括-1与-map_size，未提交location故意放INT64最小/最大值，验证
mask先于实际读取。Graph更新位置、mapping和ragged commit lengths，保持地址。

## 执行

先由主构建显式生成两个小型特化，测试本身不构建：

```python
build_operator('dense_projection', 'deepseek_v4_1_kernels/build/integration-projection-index',
               K=512, COLUMNS=128)
build_operator('rms_norm', 'deepseek_v4_1_kernels/build/integration-rms-index',
               D=128, EPS=1e-20)
```

根目录、既有独立Python环境下：

```bash
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests.operators.test_compressor_attention_chain --cpu-only
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests.upstream.test_dspark_torch_primitives --cpu-only
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests.upstream.test_dspark_sampler --cpu-only
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests.upstream.test_dspark_markov_sampling --cpu-only
deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests.upstream.test_committed_swa_locations --cpu-only

ASCEND_RT_VISIBLE_DEVICES=6 timeout 300 deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests.operators.test_compressor_attention_chain
ASCEND_RT_VISIBLE_DEVICES=6 timeout 300 deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests.upstream.test_dspark_torch_primitives
ASCEND_RT_VISIBLE_DEVICES=6 timeout 300 deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests.upstream.test_dspark_sampler
ASCEND_RT_VISIBLE_DEVICES=6 timeout 300 deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests.upstream.test_dspark_markov_sampling
ASCEND_RT_VISIBLE_DEVICES=6 timeout 300 deepseek_v4_1_kernels/.venv/bin/python -m deepseek_v4_1_kernels.tests.upstream.test_committed_swa_locations
```

运行AscendFlow预编译库还需环境能导入本worktree的`ascendflow.runtime`；可按
现有环境设置 `PYTHONPATH=$PWD/AscendFlow/src:$PWD`。设备测试不应并发占用同一
物理卡；设备故障或初始化阻塞由主代理处理，不在脚本里重置或切卡。
