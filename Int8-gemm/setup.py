import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension
from torch_npu.utils.cpp_extension import NpuExtension

setup(
    name="nanovllm_ext",
    ext_modules=[
        NpuExtension(
            name="nanovllm_ext",
            sources=[
                "q8_gemm.cpp",
                "moe_infer.cpp",
                "nanovllm_ops.cpp",
                "moe_common.cpp",
                "moe_decode_gemv.cpp",
                "gemm_kernels.cpp",
                "mxfp4_gemm.cpp",
                "mxfp4_torch.cpp",
                "mxfp4_moe.cpp",
                "mxfp4_moe_torch.cpp",
                "mxfp4_moe_npu.cpp",
            ],
            define_macros=[("WITH_NPU", None)],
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
