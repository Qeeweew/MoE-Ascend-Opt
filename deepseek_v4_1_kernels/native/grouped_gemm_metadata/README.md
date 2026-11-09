# Compact grouped GEMM metadata / AICPU

本轮暂留单个AICPU AOT入口；CMake使用当前SDK构建，继续走当前stream，
不引入AIV转换、host readback或生产DeepJIT AICPU替代实现。

输入为连续NPU INT64 `ends[E]`（E>0），表示expert-major路由行的累加末端。
输出为互不重叠的连续NPU INT64 `metadata[4*(E+1)]`。有效header为
`[active_count,total_rows,status,version=1]`，随后仅前active_count条
`[expert,begin,rows,reserved=0]`有效，按expert升序、忽略空expert。
容量为非负逻辑行数。ends出现下降或超容量时header写`[0,0,1,1]`；
已写record或其余尾部不清零、不作为有效数据读取。这是live metadata的真实错误语义。

| 字段 | 分类 | 原因 |
|---|---|---|
| AICPU格式/record版本、单worker | AOT编译常量 | 暂留AOT，不伪称为DeepJIT配置 |
| ends/metadata地址、E、capacity | runtime输入 | host检验物理shape与输出容量；一次32B launch packet |
| expert行数、active count、状态 | runtime派生 | live ends内容，Graph replay可原地改变 |

| 内存 | offset / bytes / 生命周期 |
|---|---|
| host launch packet | stack offset0，32B、8B对齐；SDK在launch返回前复制 |
| input ends | GM offset0，E×8B，AICPU只读 |
| output header | GM offset0，32B，完成所有record后写入 |
| output active record i | GM `(i+1)*32`，32B；不与input重叠 |
| scratch / UB/L1/L0 | 无申请；少量AICPU循环标量，不使用AICore资源 |

没有AICore event/跨核flag。AICPU末尾DataStoreBarrier完成本任务写入；同stream
任务先后关系负责下游可见性，Torch边界record两张tensor以维持异步生命周期。
Graph保持地址，更新ends后可反复生成新header/active records；空路由输出active=0。

本轮仅整理内部命名/组件include与上述合同，保留循环、状态和发布次序。
验证使用独立prefix参考的`test_grouped_gemm_metadata`（eager、Graph、空工作、错误状态）
及`benchmarks.cases.metadata:create`。改名后R20产物已通过46项eager/Graph；无JIT变体，性能未重新采集。
