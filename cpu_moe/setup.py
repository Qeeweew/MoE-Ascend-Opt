import os
from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

with_npu = os.environ.get("NANOVLLM_BUILD_NPU", "1") == "1"
root = Path(__file__).resolve().parent
sources = ["src/bindings/bindings.cpp", "src/core/mxfp4_gemm.cpp",
           "src/bindings/mxfp4_torch.cpp", "src/core/mxfp4_moe.cpp",
           "src/bindings/mxfp4_moe_torch.cpp", "src/core/quarot_g32.cpp",
           "src/core/quarot_export.cpp", "src/core/quarot_moe.cpp", "src/bindings/quarot_moe_torch.cpp"]
extension = CppExtension
if with_npu:
    from torch_npu.utils.cpp_extension import NpuExtension
    extension = NpuExtension
    sources += ["src/bridge/mxfp4_moe_npu.cpp", "src/bridge/npu_callback.cpp"]

setup(
    name="nanovllm_ext",
    version="0.1.0",
    packages=[],
    ext_modules=[
        extension(
            name="nanovllm_ext",
            sources=sources,
            include_dirs=[str(root / "src/core"), str(root / "src/bindings")],
            define_macros=[("WITH_NPU", None)] if with_npu else [],
            extra_compile_args=[
                "-O3",
                "-ffast-math",
                "-Wall",
                "-fopenmp",
                "-march=armv8.2-a+dotprod+fp16",
                "-std=c++17",
            ],
            extra_link_args=[
                "-fopenmp",
                "-lnuma",
            ],
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
