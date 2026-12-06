cmake_minimum_required(VERSION 3.22)
project(moe_offload_kernels LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13)
  message(FATAL_ERROR "DeepJIT requires GCC 13 or newer")
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(COMMAND ${Python3_EXECUTABLE} -c
  "import torch, torch_npu; from pathlib import Path; print(torch.utils.cmake_prefix_path); print(Path(torch_npu.__file__).parent); print(int(torch._C._GLIBCXX_USE_CXX11_ABI))"
  OUTPUT_VARIABLE torch_config OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
string(REPLACE "\n" ";" torch_config "${torch_config}")
list(GET torch_config 0 torch_cmake)
list(GET torch_config 1 torch_npu_root)
list(GET torch_config 2 torch_abi)
list(APPEND CMAKE_PREFIX_PATH "${torch_cmake}")
find_package(Torch REQUIRED)
find_library(TORCH_NPU_LIBRARY torch_npu PATHS "${torch_npu_root}/lib" REQUIRED NO_DEFAULT_PATH)
set(CANN_ROOT "$ENV{ASCEND_HOME_PATH}")
add_library(moe_offload_kernels SHARED
  native/library.cpp native/common/jit.cpp
  native/mxfp4_prefill/binding.cpp native/mxfp4_prefill/g32_expert.cpp native/mxfp4_prefill/launch.cpp
  native/g32_cache/binding.cpp native/g32_cache/launch.cpp)
# The shared host helpers are snapshotted from the installed SGLang checkout.
# Isolate their C++ and Torch registrations from SGLang native publication.
target_compile_definitions(moe_offload_kernels PRIVATE
  _GLIBCXX_USE_CXX11_ABI=${torch_abi} DJ_DISABLE_GIL=1
  native_jit=moe_offload_jit native_host=moe_offload_host)
target_compile_options(moe_offload_kernels PRIVATE -O2 -Wall -Wextra)
target_include_directories(moe_offload_kernels PRIVATE native native/common "${CANN_ROOT}/include")
target_include_directories(moe_offload_kernels SYSTEM PRIVATE
  "${DEEPJIT_ROOT}/include" "${torch_npu_root}/include" ${TORCH_INCLUDE_DIRS})
target_link_directories(moe_offload_kernels PRIVATE "${CANN_ROOT}/lib64")
target_link_libraries(moe_offload_kernels PRIVATE
  ${TORCH_LIBRARIES} ${TORCH_NPU_LIBRARY} ascendcl runtime dl)
target_link_options(moe_offload_kernels PRIVATE "LINKER:-z,defs")
set_target_properties(moe_offload_kernels PROPERTIES
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  BUILD_RPATH "${torch_npu_root}/lib;${TORCH_INSTALL_PREFIX}/lib;${CANN_ROOT}/lib64")
target_precompile_headers(moe_offload_kernels PRIVATE native/common/torch.h native/common/jit.h)
