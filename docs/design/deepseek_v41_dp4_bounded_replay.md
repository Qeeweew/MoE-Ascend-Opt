# V4.1 Attention DP4/TP2、MoE EP8 bounded replay

目标入口 `scripts/serve_dsv41_8npu.sh`，八张物理910B3。实现全部位于独立补丁包，
不修改 SGLang / sgl-kernel-npu；保留 target/draft NPU Graph、Radix 与 DSpark。

## 实施顺序与合同

1. 复用单卡 BF16 请求私有 SWA ring；target 不再分配40层用于历史/前缀复用的分页SWA。
   DSpark 三层 draft 仍使用分页SWA及共享地址映射，不能声称消除所有SWA存储。
2. encoder replay 合并前缀末尾128行与未命中后缀，主 KV / Indexer 对命中部分只读。
   绝对 position、Engram 前驱和 draft 注入位置同步；scheduler 只分配真实后缀。
3. 在 ForwardBatch 的 MLP sync 前收集实际 query 行数；覆盖 idle 与 verify peer，
   此处已完成 speculative scaling。使用现有 TP8 CPU group 收集八项，检查TP2副本一致，
   再折叠成四个DP计数。保留 scheduler、logits 和 draft coordination 的原始计数。
4. CED 按最后 KV source 推导 cut=21，晚层每请求保留prompt尾140行。
   所有DP的chunk都未到保留区间且无decode/verify工作时，一起跳过21..39层，
   不提交ring、不注入draft KV。任一DP有真实晚层工作时，全部EP rank继续参与，
   空尾窗保留占位query且不写ring，仍计算远端请求的专家贡献。前段开始前收集晚层行数，
   不等长尾部使用SUM_LEN紧凑MoE通信；等长且TP2对齐时保留MAX_LEN / MoE-SP，
   不增加padding。晚层计数和标量提前上传；切点只切换视图，并一次选出尾窗RoPE，
   避免后19层重复生成。结束和异常出口恢复原metadata与通信几何、完整RoPE引用。
   mHC/DSpark AST融合持有私有globals，须同步更新实际层循环的计数和恢复函数引用。
5. TP padding 使用私有dummy request，主KV/source compressor不写入；请求释放清理ring
   有效起点与compressor状态，Graph地址不随请求复用而改变。

## 参考

- SGLang：`models/deepseek_common/decoder_swa_bounded_replay.py`、
  `model_executor/encoder_swa_replay.py`、`models/deepseek_v4.py`。
  原计数收集假定attention TP1；encoder replay原校验拒绝DP与NPU。
- [DeepInfer a679bb86](https://github.com/deepseek-ai/DeepInfer/tree/a679bb86ce36e883a98a97733492b686e5b9a08e)：
  `doc/inference_deployment_qa.md`、`csrc/engine/input_metadata/prepare_tensor_input_v4.cpp`、
  `deepinfer/model_executor/models/v4_modules/yoco.py`。采用其140行保留、占位不写ring、
  主KV只读的近似bounded语义；本项目保持自身SGLang行映射和通信组。
- vllm-ascend本地V4.1实现（`aa17be7cb669`）：`vllm_ascend/attention/dsa_v41.py`。
  核对完整逻辑列页表、chunk全部query加历史127行的存活范围，以及Graph固定地址元数据。
  它本身不能证明本项目多卡bounded replay可用。

## 验收

验收包含配置合同、单卡私有ring/Graph/缓存只读回归、八卡真实通信几何回归，
以及默认八卡server的冷/热前缀、不同DP、不等长并发、跨chunk、DSpark接受提交及Graph。
HTTP入口 `scripts/check_dsv41_bounded_replay.py` 还包含320-token连续计数与另一DP
的32769-token prefill重叠，检查256-row请求ring回绕后仍输出连续整数。
四组合（关闭、仅CED、仅encoder replay、组合）用相同输入和资源测冷TTFT与显存。
约两倍是预期的prefill计算量变化，实际收益以端到端测量为准。
bounded replay采用近似恢复，不承诺与全长prefill逐位一致；任务质量、完整1M请求
和跨batch一致性需独立验收。原始日志保存在忽略的 `runs/ced_dp4_tp2/`。
本实现使用eager prefill；仅沿用现有decode/verify NPU Graph，没有新增prefill Graph或启动预热。

当前SGLang默认已按请求窗口、chunk和Radix tail headroom限制分页SWA池容量。
因此本配置节省的是这个有界池的target部分，不能按完整1M上下文×40层推算显存收益。

## 910B3有限验收结论

2026-11-04，SGLang 0.5.22，物理NPU0..7，Attention DP4/TP2、MoE EP8，
W8A8 G256，DSpark开启，local chunk4096、全局并发预算64、1M KV容量。
四组合各32项HTTP回归通过，共128项；完成空chunk跳过、提前上传与RoPE复用后，
默认组合的32项HTTP回归再次通过。target/draft Graph batch2..16保持开启。
覆盖513/769/4097/8193/32769-token prompt、单DP及不等长四DP、同一DP六请求、
冷/热Radix、请求释放复用，以及320-token连续生成与另一DP长prefill重叠。
固定算术输出42，长生成连续输出整数1..107；这些用例不代表完整任务质量。
组合模式32769-token热请求命中32512个主KV token并重放128个encoder token。

16项CED合同/设备回归、3项投影/RoPE回归、7项私有SWA回归、9项缓存策略检查
及八卡通信/Graph独立参考通过。
独立通信检查包含TP2副本折叠、非均匀/空闲DP、140行等长尾部、shared expert单次累加、
更新有效行的Graph和捕获缓冲扩容后的旧Graph；新增空chunk全局跳过、verify/真实尾窗
peer阻止跳过、提前上传设备视图的复用与恢复。单项本地计数覆盖非零DP rank，保留idle peer的零有效行界限。
未修改编译器或新增native kernel。

下表为固定prompt、缓存清空、仅输出一个token的HTTP总耗时中位数，包含服务端计算、
通信与HTTP开销；每格一次测量预热、七次正式计时，无profiler，不计模型加载。
基线关闭两项，默认组合开启两项；两组均使用本次最终补丁、相同部署预算和客户端。
测量预热沿用benchmark原有逻辑，未增加服务启动预热或prefill Graph。

| 输入token / 并发 | 基线秒 | 默认组合秒 | 基线 / 默认组合 |
|---|---:|---:|---:|
| 4096 / 1 | 0.721 | 0.591 | 1.219× |
| 4096 / 4 | 1.670 | 1.188 | 1.405× |
| 8192 / 1 | 1.439 | 1.006 | 1.430× |
| 8192 / 4 | 2.839 | 1.715 | 1.656× |
| 32768 / 1 | 6.244 | 3.401 | 1.836× |

本轮五组固定prompt负载的中位数均未回退，不将该结论外推到所有prompt、并发或到达模式。
并发请求可能被调度为一次或多次全局forward，因此同时记录每次forward的DP行数。
4K四并发中，两次forward各有两个活动DP时，基线与组合中位数分别为1.669、1.190秒。
补充batch提交中，四DP一次执行的基线/组合中位数为1.141/0.718秒（分别6/3个正式样本）。
组合曾有一次5.024秒异常延迟，原始样本保留；追加64组正式提交、混合HTTP及性能复测
未复现。该异常原因尚未定位，尾延迟无回退仍未验收。

独立层执行检查确认：32K前七个chunk各执行21层，最后一个执行40层。
正式性能计时与诊断分开，不能仅用省略的token-layer数量推断质量或收益。

| CED / encoder replay | target KV池 GiB / rank |
|---|---:|
| 关闭 / 关闭 | 4.402 |
| 开启 / 关闭 | 4.402 |
| 关闭 / 开启 | 2.999 |
| 开启 / 开启 | 2.999 |

KV池统计包含target请求ring及SWA scratch，每rank减少1.403 GiB；这是池内实际存储，
不是整个进程的HBM峰值。draft分页SWA、权重、Graph与算子workspace仍占显存。
