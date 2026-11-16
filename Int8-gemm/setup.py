import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

with_npu = os.environ.get("NANOVLLM_BUILD_NPU", "1") == "1"
sources = ["bindings.cpp", "mxfp4_gemm.cpp", "mxfp4_torch.cpp",
           "mxfp4_moe.cpp", "mxfp4_moe_torch.cpp"]
extension = CppExtension
if with_npu:
    from torch_npu.utils.cpp_extension import NpuExtension
    extension = NpuExtension
    sources += ["mxfp4_moe_npu.cpp", "npu_callback.cpp"]

setup(
    name="nanovllm_ext",
    version="0.1.0",
    ext_modules=[
        extension(
            name="nanovllm_ext",
            sources=sources,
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
