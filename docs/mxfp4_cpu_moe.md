# MXFP4 × INT8 CPU MoE

CPU引擎位于`Int8-gemm/mxfp4_moe*`，SGLang method为
`moe_ascend_npu.integrations.mxfp4.MXFP4OffloadMethod`。
包含gate/up/down、SwiGLU、路由gather/scatter、NUMA切分与CPU规约。
NPU模型适配来自SGLang分支，本仓库不再有通用NPU补丁。

## 数值和存储

- 权重E2M1/E8M0始终4 bit压缩，不预展开INT8或BF16主机副本。
  NEON TBL只在寄存器中解码，随后SDOT。激活每32项量化INT8，FP32 scale为amax/127。
- FP4使用放大两倍的精确编码`[0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12]`，
  scale补偿为`2^(raw_E8M0-128)`。驻留scale无损编码为`ROR8((E+22) mod 256,1)`，
  每权重元素`0.5+1/32=0.53125`字节；不保留第二份scale。
- raw E8M0在`[2,232]`时使用偏置整数累加器快速路径，其他有限值走普通路径，
  255拒绝加载。细节与独立参考见[CPU GEMM](mxfp4_cpu_gemm.md)。
- BF16 handoff模式：gate/up结果舍入BF16，gate仅设上限10，up限制`[-10,10]`，
  FP32 SiLU乘up后再舍入BF16，然后按group32量化供down计算。
  clamp非正值关闭；handoff关闭时保留FP32后量化。
- down乘最终routing coefficient，FP32按token累加；输出列由独立任务持有，
  不使用浮点原子或`[M,topk,H]`输出暂存。同token重复expert slot仍逐项贡献。
- 每个输入token只量化一次，按专家聚合跨token路由以复用权重。
  每个专家实际收到1..8行时使用对应MR模板，更多行继续分块，无batch上限。
- gate/up使用混合tile交错分派以避免worker负载失衡；均匀tile保留连续分配。
  输入不超过8行时在调用线程量化，专家计算仍使用完整worker预算。

这是group32 INT8激活路径，不是原生FP8激活路径的逐位仿真。
CPU完成全部NUMA分片规约后，adapter转换回输入dtype；shared expert独立留在NPU。

## NUMA、权重加载和运行时

模型MoE TP/EP=1；CPU TP表示一个进程内部的NUMA张量并行，不使用HCCL。
gate/up按intermediate切片，down计算各片partial，CPU按固定节点顺序FP32规约。
默认4 NUMA节点，各20计算worker，共80个。更多batch不改变预算；显式配置可覆盖。
分片按32元素group对齐，group数可以不均匀。

SGLang的expert-major reader至多保留两个专家输入。CPU method只保留当前expert的
六个weight/scale张量，完整后立即repack，参数占位tensor保持空CPU存储。
不支持在线热重载，不再提供整层原始参数staging分支。
repack复用现有NUMA worker，目标压缩buffer由worker首次写入，不由launcher预清零。
所有worker join成功后才发布分片；异常不逃出持久worker，失败不替换已有专家。

所有层共享NUMA线程池与单个CPU coordinator，不按层/Graph shape增加计算线程。
Graph context按device/stream/rows/topk/dtype持有稳定pinned输入、路由和输出。
eager每个device/stream/topk/dtype仅保留最近rows的context，替换前等其H2D完成事件。
Graph context不在capture/replay中回收。

异步重叠为`D2H → start callback → NPU shared → join callback → H2D`，无整设备同步。
CPU coordinator不占NUMA计算worker。padding以expert_id=-1屏蔽，其他被路由专家全部
计算，包括零系数和重复slot；非法ID、未加载专家、非有限有效系数报错。

大eager prefill可使用[streaming NPU路径](mxfp4_prefill.md)，decode/verify保留CPU Graph。
NPU使用BF16计算，与CPU INT8激活路径不逐位相同。

## 构建和验证

安装与服务命令见[部署](deepseek_v41.md)。独立CPU API保持原名：
使用离线publication时，先将`Int8-gemm/build/cpu/current`加入`PYTHONPATH`；
启动脚本和测试入口会自动选择该路径。

```python
import torch
import nanovllm_ext
moe = torch.classes.nanovllm.MXFP4MoE(384, 5120, 2304, 4, [], 20, 10.0, True)
# load_expert(e, w1, s1, w3, s3, w2, s2)：连续CPU单字节原始矩阵。
# w1/w3[I,H/2]、w2[H,I/2]；scale每32元素一个原始E8M0字节。
moe.load_expert(e, w1, s1, w3, s3, w2, s2)
out = moe.forward(x_cpu, ids_int32_cpu, routing_fp32_cpu)
```

```bash
bash Int8-gemm/test/run_mxfp4.sh
python Int8-gemm/build.py
LIBRARY=$(readlink -e Int8-gemm/build/cpu/current/nanovllm_ext*.so)
NANOVLLM_TP_THREADS_PER_NODE=2 python Int8-gemm/test/test_mxfp4_moe.py --library "$LIBRARY"
NANOVLLM_TP_THREADS_PER_NODE=2 python Int8-gemm/test/test_mxfp4_moe_checkpoint.py \
  /mnt/models/DeepSeek-V4.1-Flash-1017 --library "$LIBRARY" --stream
ASCEND_RT_VISIBLE_DEVICES=7 ASCEND_DEVICE_ID=0 \
  python Int8-gemm/test/test_mxfp4_moe_npu.py --library "$LIBRARY" --cpu-tp 4
# SGLang adapter和prefill完整命令见moe_ascend_npu/tests/run_all.sh。
```

独立参考FP64解码/矩阵乘法，显式模拟INT8group32、BF16 handoff、clamp与路由系数。
覆盖空输入、1..17/64/257/2051行、CPU TP1/2/4/8、跨3节点、重复/非法路由；
设备路径覆盖更新输入/路由的Graph replay。

## 性能测量

`NANOVLLM_MXFP4_PROFILE=/absolute/path/prefix`开启实际callback CSV（默认关闭）。
记录实际活跃专家、有效路由、MR行数直方图、压缩权重有效字节、NUMA/worker及CPU时间。
CPU时间包含量化、路由、三个投影、激活和规约，不含BF16→FP32、NPU topk、shared、
D2H/H2D或启动repack。CSV输出在CPU计时外，但仍影响端到端墙钟。
有效字节按每个活跃专家的三个投影各计一次，不是DDRC实测流量。

独立benchmark使用`benchmark_mxfp4_moe.cpp`；`--route-pool`控制跨token专家复用，
`--route-counts`构造混合MR分布。需要同时测target top6与draft top3，而不是仅测
六行完全共享一组专家。DSpark同时报告step时间与接受长度，不能把SSE事件数当token数。

历史CPU优化与测量身份见[decode性能](deepseek_v41_decode_performance.md)。
重构未改变微核/预取/分配策略，不据此宣称新的性能收益；新W8A16全链路需独立重测。
