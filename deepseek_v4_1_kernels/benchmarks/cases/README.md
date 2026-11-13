# Native benchmark fixtures

每个 fixture 只创建真实输入、预绑定阶段和独立数值校验，返回 `Workload`。
公共 capture 发射、普通 msprof 采集、CPU parser 按完整 task 边界关联；fixture
没有 Event、Graph、profiler 子进程或计时循环。Graph 验证由共享运行器或 `tests/operators/` 执行。

| 组件 | factory（前缀 `deepseek_v4_1_kernels.benchmarks.cases.`） | 当前 fixture 范围 / 必填 JSON |
|---|---|---|
| ced | `vector:ced` | metadata/gather/scatter；rows,width,window,stage |
| fp8_weight | `vector:fp8_weight` | 32×32 scale decode；rows,width |
| dspark_schedule | `vector:dspark_schedule` | prepare+rank 两任务；rows,gamma,budget |
| elementwise | `vector:elementwise` | RMS / separated/packed SwiGLU；rows,width,stage |
| quant_grouped_gemm | `quant_grouped_gemm:create` | INT4/MXFP4；k,n,counts,format |
| attention | `attention:create` | SWA/C1/C2/draft；heads,tokens,mode,length |
| qli | `qli:create` | score/可选 merge；heads,depth,row_counts,lengths |
| projection | `dense:projection` | dense / grouped wo_a；rows,k,n，可选 groups/grouped |
| w8a8 | `dense:w8a8` | quantize+GEMM 两阶段；rows,k,n，可选 batches/group_size/layout |
| W8A8 固定 AF/native 对照 | `frozen_w8a8:create` | `cases`列表；每项name/case及quantize/gemm的ready路径、ready SHA256；加载原AF二进制，全部张量和workspace地址共享 |
| router | `routing:router` | top-k / grouped；rows,experts；grouped 需声明 pipeline=local/multi |
| moe_routes | `routing:moe_routes` | gather/combine：rows,width,stage；`routing:partition`：rows,experts,first,local_experts，可选 pattern=uniform/owned/empty |
| engram | `state:engram` | 注册 host 实际读取 / HBM；rows,width,vocab,residency |
| engram_ops | `state:engram_gate` | gate：rows,branches,width；`state:engram_history` hash/commit：counts,history_tokens,heads,layers,stage |
| position_quant | `state:position_quant` | RoPE/query/key：rows,heads,width,stage；`state:position_cache` gather/scatter_bf16/scatter_index：rows,width,stage |
| page_metadata | `state:page_metadata` | 页表/CU/slot/length；batch,block,context |
| compressor | `compressor:create` | prepare+commit，显式恢复状态；counts,width,ratio |
| mhc | `mhc:create` | combine/collapse/mean/post/post_combine：rows,branches,width,stage；`mhc:projection_stats` project/stats/stats_post：相同几何字段 |
| grouped_gemm_metadata | `metadata:create` | AICPU；counts |
| mxfp4_weight | `weights:create` | native N16 compact/FP16 repack；k,n,panel_k（仅启动时UB分块） |
| mxfp4_prefill | `prefill:create` | ABI4 staging decode：hidden,intermediate；`prefill:routes` gather/activate/scatter：tokens,topk,hidden,intermediate,stage |

以上是代码覆盖表，不能据此声称所有入口或性能已验收。资格运行：

```bash
ASCEND_RT_VISIBLE_DEVICES=7 ASCEND_DEVICE_ID=0 \
DSV41_NATIVE_DIR=/absolute/versions/<release> DSV41_JIT_CACHE_DIR=/absolute/task/jit \
  deepseek_v4_1_kernels/.venv/bin/python -m \
  deepseek_v4_1_kernels.tests.operators.test_benchmark_fixtures \
  --physical 7 --output runs/<task>/fixture-checks
```

该运行器执行独立校验、非默认 stream、稳定地址与 Graph replay，不采集性能。
改变输入/路由/长度后的 Graph 数值资格仍由对应算子测试负责。
历史 34 个 Event/Graph/msprof-op 驱动已删除；源码与原始结果身份保存在
`runs/native_conventions_20261108/`，不作为当前可执行接口。
