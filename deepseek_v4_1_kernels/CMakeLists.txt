cmake_minimum_required(VERSION 3.22)

set(CANN_ROOT "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN installation")
if(NOT CANN_ROOT)
  set(CANN_ROOT /usr/local/Ascend/cann-9.1.0)
endif()
set(ENV{ASCEND_HOME_PATH} "${CANN_ROOT}")
find_package(ASC CONFIG REQUIRED PATHS "${CANN_ROOT}/lib64/cmake" NO_DEFAULT_PATH)
set(CMAKE_ASC_ARCHITECTURES dav-2201)
project(dsv41_kernels LANGUAGES CXX ASC)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_ASC_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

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
find_library(NUMA_LIBRARY numa REQUIRED)

set(DSV41_ALL_COMPONENTS engram qli engram_ops position_quant compressor router ced fp8_weight
  dspark_schedule mxfp4_prefill moe_routes mxfp4_weight grouped_gemm_metadata quant_grouped_gemm
  page_metadata)
set(DSV41_COMPONENTS "${DSV41_ALL_COMPONENTS}" CACHE STRING "Native operators to link")
option(DSV41_MXFP4_FP16_SCALES "Build MXFP4 with FP16 scales for reference comparisons" OFF)
add_library(dsv41_kernels SHARED native/common/library.cpp native/host_memory/binding.cpp)
target_compile_options(dsv41_kernels PRIVATE -O2 -Wall -Wextra)
target_compile_definitions(dsv41_kernels PRIVATE _GLIBCXX_USE_CXX11_ABI=${torch_abi})
target_compile_definitions(dsv41_kernels PRIVATE
  DSV41_MXFP4_FP16_SCALES=$<BOOL:${DSV41_MXFP4_FP16_SCALES}>)
# Prefer the selected CANN headers over the older ACL snapshot in Torch-NPU wheels.
target_include_directories(dsv41_kernels PRIVATE native/common "${CANN_ROOT}/include")
target_include_directories(dsv41_kernels SYSTEM PRIVATE "${torch_npu_root}/include" ${TORCH_INCLUDE_DIRS})
target_link_directories(dsv41_kernels PRIVATE "${CANN_ROOT}/lib64")
target_link_libraries(dsv41_kernels PRIVATE ${TORCH_LIBRARIES}
  ${TORCH_NPU_LIBRARY} ${NUMA_LIBRARY} ascendcl runtime dl)
target_link_options(dsv41_kernels PRIVATE "LINKER:-z,defs")
set_target_properties(dsv41_kernels PROPERTIES
  BUILD_RPATH "${torch_npu_root}/lib;${TORCH_INSTALL_PREFIX}/lib;${CANN_ROOT}/lib64")

# Each operator owns its binding, device code and private headers in one directory.
foreach(op IN LISTS DSV41_COMPONENTS)
  if(NOT op IN_LIST DSV41_ALL_COMPONENTS)
    message(FATAL_ERROR "Unknown native operator: ${op}")
  endif()
  target_sources(dsv41_kernels PRIVATE "native/${op}/binding.cpp")
  if(op STREQUAL "grouped_gemm_metadata")
    find_package(AICPU CONFIG REQUIRED PATHS "${CANN_ROOT}/lib64/cmake" NO_DEFAULT_PATH)
    enable_language(AICPU)
    set_source_files_properties(native/grouped_gemm_metadata/grouped_gemm_metadata.cpp PROPERTIES LANGUAGE AICPU)
    add_library(dsv41_grouped_gemm_metadata_cpu STATIC native/grouped_gemm_metadata/grouped_gemm_metadata.cpp)
    add_library(dsv41_grouped_gemm_metadata_launch STATIC native/grouped_gemm_metadata/grouped_gemm_metadata_launch.asc)
    target_compile_options(dsv41_grouped_gemm_metadata_launch PRIVATE --npu-arch=dav-2201)
    target_link_libraries(dsv41_kernels PRIVATE dsv41_grouped_gemm_metadata_launch dsv41_grouped_gemm_metadata_cpu
      ascendc_runtime profapi ascend_dump unified_dlog mmpa c_sec)
  elseif(op STREQUAL "quant_grouped_gemm")
    # One compilation unit per reachable M/N tile; problem dimensions stay runtime.
    foreach(bm 16 128 256)
      foreach(bn 64 128 192 256)
        if((bm EQUAL 16 AND bn EQUAL 192) OR (bm EQUAL 256 AND bn GREATER 128))
          continue()
        endif()
        set(target dsv41_quant_gmm_bm${bm}_bn${bn})
        ascendc_library(${target} STATIC native/quant_grouped_gemm/grouped_gemm.asc)
        target_compile_definitions(${target} PRIVATE
          DSV41_GMM_BM=${bm} DSV41_GMM_BN=${bn}
          DSV41_MXFP4_FP16_SCALES=$<BOOL:${DSV41_MXFP4_FP16_SCALES}>
          DSV41_GMM_ENTRY=dsv41_quant_gmm_bm${bm}_bn${bn}
          DSV41_GMM_KERNEL=quant_grouped_gemm_bm${bm}_bn${bn})
        target_compile_options(${target} PRIVATE -O2 --cce-auto-sync=off
          -mllvm -cce-aicore-dcpreload-args=false)
        target_include_directories(${target} PRIVATE "${CANN_ROOT}/include")
        target_link_libraries(dsv41_kernels PRIVATE ${target})
      endforeach()
    endforeach()
  else()
    ascendc_library(dsv41_${op}_device STATIC "native/${op}/${op}.asc")
    target_compile_options(dsv41_${op}_device PRIVATE -O2)
    target_include_directories(dsv41_${op}_device PRIVATE native/common "${CANN_ROOT}/include")
    target_link_libraries(dsv41_kernels PRIVATE dsv41_${op}_device)
  endif()
endforeach()

install(TARGETS dsv41_kernels LIBRARY DESTINATION lib)
