# AscendFlow DSpark 窗口收集

`ops.DraftWindow` 现在显式使用 AscendFlow；旧 Ascend C 实现仅通过
`NativeDraftWindow` 作为独立比较对象调用，没有运行时自动切换后端。
`DraftWindow(runtime, batch, capacity=256, library=...)` 启动前分配固定地址的
`window[B,S,512]` BF16 和 `visible[B,8]` INT32，`gather(kv,table,cu,lengths)` 原地更新。
库、runtime、页表和所有输入均由调用方显式提供；空 batch 不加载或启动 kernel。

每个请求保留最后128行 prefix，以及完整当前 draft block；同一请求的所有 query
共享这段非因果窗口。`S` 是128的倍数，可显式构建更大的容量；没有 batch 或 draft
token 数量上限写死在接口中。当前 artifact 对 B、S、物理页数与页表列数专门化，
长度、Cu 和实际页映射在 Graph replay 时更新。

实现使用每请求一个 AIV、超过40个请求时grid stride。先用128行DMA补零输出，
再逐页读取连续片段：`fragment=min(128-offset, remaining)`，
`N.copy(...,valid_rows=fragment)`各发一条GM→UB读和UB→GM写，不再做二进制拆分。
窗口最多S行，所以任意合法起点至多跨`S//128+1`页；循环使用此界限。
元数据非法、容量不足或页号越界时，`visible[b,0]`为负，其余7个元素为零；
合法前缀的输出和原生比较实现一致，不访问无效页，attention据负值输出零。

INT32/INT64页表读取和动态分页寻址原本已支持；
整数标量写回原本缺少通用接口。新增 `N.store_index` 后，typed index SSA 可通过
有序 Scalar pipe 写入单个 INT32/INT64 UB 元素，再通过普通 DMA 发布。动态值须在
目标 signed dtype 范围内，静态常量溢出拒绝；没有浮点转换、饱和或静默回绕。
GM→UB的`valid_rows`现已补齐，复用原有row-prefix访问、定义覆盖和同步路径；未写入的UB行保持原内容。连续或32B对齐跨步片段都支持，0行不发DMA。

编译器修改只在 AscendFlow worktree：保留唯一 source→native→同步→ASC 路径。
`ScalarWriteOp` 复用已有来源、初始化和生命周期分析；新 `index_store` native 保留
4/8字节 S 写 effects，不声明跨 pipe 的隐式完成，也不添加全局 barrier。

## 验证

物理 NPU4、逻辑 NPU0，910B3：

- 编译器8个相关文件、111项 CPU 回归通过，覆盖既有 f32 Scalar store、integer
  load、访问/初始化、标量合流，以及新 integer store 的类型、宽度和同步反例。
- 52项算子检查通过：实际 INT32/INT64 的 MIN/MAX、超过2^24的整数精确写回；
  B1/B4/B43、counts0..8/33/64/126/127/128、单请求257行 draft / S512；prefix0/1/127/128/129/255/511；
  更新输入的 Graph replay；双侧 canary；无效页、容量、长度、空 batch、dtype 与别名。
- 所有合法窗口与独立 CPU 页选择参考逐字节相同；所有合法和错误窗口/visible
  与 Ascend C 比较实现逐字节相同。没有设备错误或 reset。
- 另有25项原生 gather＋AF attention 独立复核：FP64 softmax/PV、更新输入的 Graph、
  双侧 canary、padding，以及最早 query 必须看到最后 future draft 行的判别用例。
  该项不是完整模型生成验证。

证据为 `af_draft_window_test_910b3.json`、`peer_draft_910b3.json`，编译器回归报告
在 `AscendFlow/build/store-index-regression-agent/summary.json`。库真实路径和 SHA256
记录在 JSON，生成的 ASC/IR 与离线缓存库同目录。

```bash
ASCEND_RT_VISIBLE_DEVICES=4 ASCEND_DEVICE_ID=0 \
  deepseek_v4_1_kernels/.venv/bin/python \
  -m deepseek_v4_1_kernels.tests.operators.test_draft_window --physical 4 --build
```

`-m deepseek_v4_1_kernels.benchmarks.draft_window` 输出 Graph event interval，每次 Graph 包含20次 gather、25组采样；
该数字包含 Graph 执行间隔，不能作为设备 task duration。设备时长另用 msprof
`--task-time=on` 采集，需记录实际库身份和原始 `op_summary` CSV。msprof 应通过一个
shell launcher 调用当前 venv Python，防止其解析 Python symlink 后丢失 editable 包。

## 性能

以下为动态行数支持前的二进制拆分版本历史基线：910B3、物理NPU4、固定输入/热KV；每个后端排除100次预热，保留500次测量。
以下是 msprof 的设备 `Task Duration(us)` 中位数，不包含 CPU 查表、传输或 attention。

| 请求/窗口 | draft行/请求 | AscendFlow | 同轮Ascend C |
|---|---:|---:|---:|
| B1 / S256 |6|4.66 us|4.66 us|
| B43 / S256 |6|12.36 us|12.52 us|
| B1 / S512 |257|8.62 us|8.58 us|

第一版16行搬运的B1/S256设备中位数为8.124 us，二进制页片段版本为4.66 us。
Graph event interval 另记录为6.341/6.369、13.578/13.682、9.697/9.508 us
（各项依次为AF/Ascend C），不与设备 task 混用。

原始 CSV、对应库与生成 ASC 的 SHA256、source SHA256 和采样规则见
`af_draft_window_performance_910b3.json` 与 `docs/benchmarks/af_draft_window_*_op_summary.csv`。
Profiler 的 Graph custom-op label 在两个后端间重复使用；统计脚本按明确的 native
eager warmup 时间切分两段，再各自取最后500次测量，不按重名标签混合平均。
`python -m deepseek_v4_1_kernels.benchmarks.summarize_af_draft_window` 可重建统计。
这只是 gather 算子在当前固定输入下的结果，不是完整模型推理性能。

## 动态行数修订（主代理直接实现）

`copy(valid_rows=r)`扩展到GM→UB，复用现有`copy_rows_prefix`；未引入另一个编译入口。
生产编译器仅修改frontend路由、native lowering/合同和后端DMA方向选择四处。
173项相关CPU回归通过，覆盖exact byte访问、0/部分/整块、地址count一致性、
stride/holes、初始化/部分Tile快照、buffer重复使用和原有GM→L1/UB→GM/FIX行为。
NPU6另外通过15项BF16/FP32/INT64精确字节测试（变化counts、保留尾部和孔洞、UB跨stage复用、canary/Graph），
52项完整gather测试，以及22项gather→draft attention串联测试。

同物理NPU6固定输入/热KV对照，每组640次Graph内kernel，排除前128次，统计后512个
msprof device task；Graph event interval单独保存在JSON，不用于下表。

| 单请求用例 | 原二进制拆分 task中位数 | 动态行数 task中位数 |
|---|---:|---:|
|6 token、prefix127|4.62µs|4.42µs|
|126 token、prefix129，两个127行页内片段|8.28µs|5.58µs|

完整证据与当前默认产物身份见[runtime_ub_rows_validation_910b3.json](runtime_ub_rows_validation_910b3.json)，
同卡性能与raw CSV身份见[draft_window_dynamic_rows_performance_910b3.json](draft_window_dynamic_rows_performance_910b3.json)。
