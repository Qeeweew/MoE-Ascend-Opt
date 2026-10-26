# 实际 checkpoint 投影与 RMSNorm 尺寸复核

本轮只增加独立验证，没有修改算子或编译器。读取目标模型 safetensors 的真实 header，
并在 CPU 通过32×32 E8M0 scale 解码实际 FP8 权重为 BF16；既有 BF16 权重直接读取。
没有重复运行 NPU FP8 转换，也没有修改 checkpoint。具体 shard、header/payload hash
和库身份见 `real_projection_norm_910b3.json`。

| 名称 | checkpoint `[N,K]` | kernel 输入→输出 | BF16 output |
|---|---|---|---|
| wq_a |[1280,5120]|5120→1280|是|
| wq_b |[32768,1280]|1280→32768，随后视为64×512|是|
| indexer.wq_b |[4096,1280]|1280→4096，随后视为32×128|是|
| wo_b |[5120,8192]|8×1024 token-major flatten→5120|是|
| 主 wkv |[512,5120]|5120→512|是|
| indexer.weights_proj |[32,5120]|5120→32，显式BN32|是|

实际 Q/KV norm gamma 分别为BF16 `[1280]` / `[512]`，eps为1e-20。
`wo_b` 的8192输入顺序与已验证的 token-major wo_a 输出 `[M,8,1024]` 一致；
不转成 expert/group-major 的 token 排列。

SGLang `dsv41_sparse.py::DeepseekV41Compressor.project` 明确给 C2 分别计算
两份连续 `[T,512]` FP32 的 KV/score；已完成的 K5120/N512/F32 特化正好覆盖该尺寸，
因此本轮没有重复测试 C2。可选 fused `[T,1024]` 路径不属于当前接口。

Indexer weighting 的边界为 BF16 GEMM→FP32 scaling→FP16 QLI 输入。
vllm-ascend `models/deepseek_v41/indexer.py` 的 `project_weights` 先将 GEMM 输出
转为 FP32 再乘 `weights_scale`，随后进入 INT8 QLI 前转成 FP16。本模型32 heads、
head_dim128，比例恰好是1/64。SGLang 的 `head_weights_raw` 文档和实现也确认 GEMM
先输出 BF16。不能把 GEMM 输出直接视作已经乘过比例的 QLI 权重。

物理NPU4 / 逻辑NPU0，910B3，共120条通过：

- 6个投影，各M1/6/33，eager与2次更新输入的 Graph replay，共54条。每个M的 eager
  恢复原 checkpoint 权重；后续 replay 覆盖输入更新及权重值更新。对照 CPU FP64 dot，
  逐元素使用既有 `gamma_(K-1)·sum(abs(products))` FP32 累加误差包络，再对上下端点
  舍入BF16；0次越界，没有用全局 atol 隐藏近零抵消。
- 2个 norm，各M0..8/33/257，eager与2次更新X/gamma的 Graph replay，共66条。
  每个M的 eager 恢复真实 checkpoint gamma，对照独立 FP64 RMS 方程；包含零、
  1e-30、1e-10和1e10输入；沿用既有atol1e-4/rtol0.008。
- 输出双侧 canary 均通过，无设备错误。wk512→128和D128 RMS 已在主串联中独立
  验证，本轮未重复 shared、wo_a 或 Engram。

构建经中央内容缓存，写入独立 `build/real-shape-agent/`，并发2，每项300秒上限。
没有覆盖默认 artifact aliases。

```bash
ASCEND_RT_VISIBLE_DEVICES=4 ASCEND_DEVICE_ID=0 \
  deepseek_v4_1_kernels/.venv/bin/python \
  -m deepseek_v4_1_kernels.tests.checkpoint.test_projection_norm --physical 4 --build

# 使用同一组不可变产物在另一张空闲卡独立复核，不重建
ASCEND_RT_VISIBLE_DEVICES=6 ASCEND_DEVICE_ID=0 \
  deepseek_v4_1_kernels/.venv/bin/python \
  -m deepseek_v4_1_kernels.tests.checkpoint.test_projection_norm --physical 6 \
  --report deepseek_v4_1_kernels/runs/root-real-projection-norm.json
```

这是实际权重和尺寸的独立算子资格，不等同于完整模型生成、任务质量或性能测试。

主代理另在物理NPU6使用同一组不可变产物独立复验120项通过，记录为`../runs/integration/real_projection_norm_primary.json`。
