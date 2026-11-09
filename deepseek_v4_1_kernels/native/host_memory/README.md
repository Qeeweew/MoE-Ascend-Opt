# Registered host memory / 910B

`ops.engram.HostBuffer` 持有连续 CPU UINT8 tensor；分配/注册是启动工作，不在 Graph
捕获或热路径执行。支持私有 mmap、aclrtMallocHost、共享文件 mmap；共享方式复制 fd，
要求文件覆盖完整 shape，不能叠加私有 NUMA 策略。私有 NUMA mmap 使用 mbind 后在
注册前 first-touch。使用实际绑定 device 的 guard 注册映射和 pinned 属性。

| 参数/状态 | 分类 | 合同 |
|---|---|---|
| shape、device、NUMA node、allocation、shared fd | host 创建输入 | 正shape且byte乘积不溢出；UINT8使numel就是bytes |
| CPU tensor/view | runtime 所有权 | from_blob deleter捕获Mapping；任意存活view均保留映射/注册 |
| page_nodes的count、physical_device的逻辑device | host查询输入 | 调试查询；不参与device kernel编译或热路径 |
| 注册地址、device别名 | runtime资源 | Engram绑定获得实际device指针；内容可原地更新 |

| 内存 | offset / 容量 / 生命周期 |
|---|---|
| mmap/ACL host span | offset0，product(shape) bytes；OS/ACL返回对齐基址 |
| Torch views | 同一span的合法view；不额外分配或复制compressed权重 |
| duplicated fd | shared方式持有；注册内存退休后close |
| UB/L1/L0/GM workspace | 本组件无AICore入口、无片上arena或workspace |

本组件不分配pipe event或跨核flag。最后tensor view释放时，Mapping析构切回登记device，
先同步实际DMA reader，再注销，最后munmap/FreeHost和关闭fd。退休失败保留仍注册的
内存并报告，不能释放仍可能被设备访问的地址。Python owner.close释放自身引用，
不能使外部view悬空；Graph持有期间调用方仍须保留table/view。

本轮复核保留原注册、所有权和退休次序，没有新增分配/兼容框架。无JIT变体或device
冷准备时间。API返回成功不能证明910B读取可用；实际读取资格由Engram registered-host
fixture和独立数值/Graph测试承担，性能由普通msprof设备任务单独比较。
