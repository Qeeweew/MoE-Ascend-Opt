# mHC / shared / Router 与 Engram 主机表跨算子验收

入口：`tests/integration/test_mhc_engram.py`。这是独立算子组合测试，
不导入 SGLang，不执行全模型生成，也不替代真实 checkpoint 的质量验证。

## 数据流

第一条链复用已编译的 AscendFlow 与原生库：

1. mHC 完整 FP32 Fn 投影、统计与 Sinkhorn；当前输入由上一连接的
   `previous_pre` 做 BF16 collapse，再执行主 RMSNorm。
2. 同一 BF16 输入送入 NPU shared MLP，以及 BF16 → FP32 的 Router gate GEMM。
3. Router 输出 top-6 IDs 与 FP32 权重；shared MLP 输出进入 mHC post，
   最后按当前 triplet.pre collapse 与 final norm 得到 head 输入。

此测试中的 post sublayer 输出只有 shared 分支。Router 之后的 CPU routed
experts、shared/routed 求和及全模型 MoE 调度不在本测试中，不能据此宣称完整 MoE 已接入。
默认覆盖 M=1、6、33、257；每个 shape 执行 eager 和两次改变输入的 Graph replay。
Graph 中显式提供全部 workspace 和输出，replay 改 residual、Fn、scale、base、
previous_pre、norm、bias、valid_rows 的内容，所有 tensor 地址保持不变。

第二条链使用实际注册的主机内存：

1. 两层 Engram hash 从 token、positions、request boundaries、slot 和已接受历史生成 IDs。
2. 从两个 `HostBuffer` 表直接读取 E4M3FN + E8M0 行，在 NPU 中软件解码 BF16。
3. 24×256 个特征直接 view 为 6144，经真实 shape 的 BF16 GEMM 投影到 25600。
4. 原始基底下的 Engram gate 更新 BF16 `[T,4,5120]`；CED metadata + gather
   继续消费该输出，最后才提交已接受历史。

使用 9 个 token、3 个请求，Graph replay 同时改变 request boundaries、slot、token、
positions、active、hidden、gate weights、accepted prefix 和主机表的压缩内容。
下一次 hash 使用上一次提交的历史。Graph、输入、workspace、主机映射与 runtime
在整个 replay 期间存活；先销毁 Graph，再注销主机映射。

## 独立参考与边界

- mHC 逐段使用 CPU FP32/FP64 参考；shared 每个 GEMM 保持原有逐元素
  FP32 reduction / BF16 rounding 包络检查。完全独立的 mHC → shared →
  post/head 链使用两种 CPU 精度参考，固定测试矩阵的 relative L2 须小于 0.005。
  collapse 另用明确的四项逐次 FP32 乘加参考：先分别舍入乘积，再按 stream0→3
  相加、写 BF16，最后执行 RMSNorm。逐元素保持 rtol=0.008 / atol=2e-6，
  并分别要求对 serial FP32、einsum FP32、einsum FP64 的 relative L2 <5e-4。
- Router gate GEMM 使用 CPU FP32 dot；Router 同时与实际 GEMM logits、独立
  logits 的参考比较。valid_rows 以外的 IDs 必须为 -1，权重必须为 0。
- Engram 使用自己合法的小素数和累计 offsets，两个表各有 1552/4488 行。
  hash 后不再 modulo；没有将真实 checkpoint 的 IDs 映射进小表。
- Engram 投影仍是完整的 6144→25600 dense GEMM，测试权重每个输出只放两个
  非零、2 的幂次系数。这样 CPU 参考可以独立按索引计算，而设备仍执行同一个
  dense kernel。该测试不代表稠密真实权重的模型质量验证。
- 主机查表解码与该结构化权重的 BF16 投影要求逐 bit 一致；gate 保持原有
  atol=0.001 / rtol=0.008。inactive 行须逐 bit 保持 hidden。
- history 必须等于独立 accepted-prefix commit；拒绝后缀与另行产生的 bonus
  不进入历史。bonus 不作为 commit 输入，这是独立 API 的调用合同；SGLang
  DSpark 的 accepted-count 生成与 bonus 调度仍需另做集成测试。
- CED 的 row_map、request_ids、tail_cu、live_count 与 CPU 参考相符；spare
  map 为 -1，gather spare 输出为 0；gather 逐 bit 对照已验证的 gate 输出。

完整约 188.833 GiB 主机表的注册、真实加载、跨 NUMA 访问以及与 CPU MoE
争用尚不包含在此测试内。主机查表单算子的实测与限制见 `ops.engram.md`。

## 运行和记录

在独占且健康的物理卡上运行。默认物理卡 2，逻辑卡 0：

```bash
ASCEND_RT_VISIBLE_DEVICES=2 ASCEND_DEVICE_ID=0 \
  deepseek_v4_1_kernels/.venv/bin/python \
  -m deepseek_v4_1_kernels.tests.integration.test_mhc_engram
```

参数 `--only mhc|engram` 可分开运行；`--rows` 改变第一条链的测试 shape。
该测试只加载已有产物，不在线编译。需要：

- `build/native/` 中的 mhc、router、engram、engram_ops、ced。
- `build/af/` 的 mhc_project / mhc_combine_norm / mhc_post / clipped_swiglu。
- `build/projection-agent/` 的 dense-up / dense-down。
- `build/integration-projection-router/dense_projection.so`：K5120 / N384 / FP32。
- `build/integration-projection-engram/dense_projection.so`：K6144 / N25600 / BF16。

路径均可用参数覆盖。默认记录写入 `runs/integration/mhc_engram.json`，
包含实际库路径、解析后的路径、库 SHA256、测试源码 SHA256、逐项结果与误差。

物理 910B3 卡2组合验收已完成，64 项记录通过：12 个 mHC/shared/Router/post/head
组合及其逐段 shared 检查，4 个双层 Engram 组合。可审计报告见
`cross_operator_validation_910b3.json`，其中实际库 SHA256 与测试源码绑定。

- 完全独立的 mHC/shared/post/head FP32/FP64 全链最大 relative L2：0.0009275035。
- normalize/head handoff 对三种声明参考的最大 relative L2：0.0001072083。
- Engram gather 与结构化权重的完整 dense 投影：逐 bit 通过。
- Engram gate 最大 relative L2：0.00003730006；CED gather、请求元数据和
  accepted history 完全匹配，NPU/host mapped 地址保持不变。

本轮没有修改生产算子，也没有设备故障。曾有单个 collapse 输出不满足仅以
CPU einsum FP32/FP64 判定的元素检查，已独立定位为合法 FP32 累加顺序跨过
BF16 中点：M33 Graph 的 [0,1087]，FP64 collapse 为 -0.07104490813799202，
逐次 FP32 为 -0.071044921875，后者恰处 BF16 舍入中点。两者分别写 BF16
-0.07080078125 / -0.0712890625，归一化后为 -0.11279296875 / -0.11376953125；
设备结果等于后者。使用声明的逐次 FP32 参考保持原容差后通过，没有扩大误差阈值。
精简证据见 `cross_operator_mhc_rounding_910b3.json`。

主代理另在物理NPU6、使用中央mHC和新缓存的projection-final产物独立复验64项通过，
记录为`../runs/integration/mhc_engram_primary.json`。测试允许用`--health-snapshot`
接收Python启动前生成且不超过30秒的npu-smi快照，避免安装的启动hook所建自身context
被误判成其他任务；snapshot仍须证明目标卡空闲健康，不跳过设备检查。
