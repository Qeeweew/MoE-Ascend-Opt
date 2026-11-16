# MXFP4 CPU offload

DeepSeek V4.1 / Ascend 910B 的 CPU 专家卸载包。SGLang 分支负责 NPU 模型适配；
本包提供压缩 CPU 权重接入、NUMA CPU/NPU Graph 桥接和大 prefill 专家供给。

```bash
python -m pip install -e moe_ascend_npu --no-deps --no-build-isolation
python -m moe_ascend_npu.build --output moe_ascend_npu/build/prefill
bash scripts/serve_dsv41_cpu_offload.sh
```

启动通过 SGLang 原生 `sglang.srt.plugins` entry point 接入，只有显式设置
`MOE_CPU_OFFLOAD=1` 时启用。不安装自动补丁 `.pth`，不拦截 Python import，不替换 NPU
attention、Engram、CED、DSpark 或 dense/shared。`python -m moe_ascend_npu.serve`
提供显式服务入口。CPU 扩展构建与部署配置见根目录的文档。

`native/mxfp4_prefill/` 是唯一保留的补充 NPU 组件，注册到 `moe_offload`，
与 SGLang 的 `dsv41` 内核共存。host helpers/DeepJIT 来自已安装的 SGLang，
构建时记录身份并快照到不可覆盖的 publication。
