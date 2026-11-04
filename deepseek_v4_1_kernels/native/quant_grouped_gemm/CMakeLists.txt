cmake_minimum_required(VERSION 3.22)
set(CANN_ROOT /usr/local/Ascend/cann-9.1.0 CACHE PATH "CANN installation")
set(ENV{ASCEND_HOME_PATH} "${CANN_ROOT}")
find_package(ASC CONFIG REQUIRED PATHS "${CANN_ROOT}/lib64/cmake" NO_DEFAULT_PATH)
set(CMAKE_ASC_ARCHITECTURES dav-2201)
project(dsv41_quant_gmm LANGUAGES CXX ASC)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_ASC_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
ascendc_library(dsv41_quant_gmm SHARED grouped_gemm.asc)
# This kernel owns every event and cross-core credit. Match the generated
# AscendFlow translation unit instead of inserting a second synchronization
# scheme around its explicitly scheduled memory operations.
target_compile_options(dsv41_quant_gmm PRIVATE -O2 --cce-auto-sync=off
  -mllvm -cce-aicore-dcpreload-args=false)
target_include_directories(dsv41_quant_gmm PRIVATE "${CANN_ROOT}/include")
foreach(param K N BM BN PN PK SK CK MK MX_MK)
  if(NOT DEFINED GMM_${param})
    message(FATAL_ERROR "GMM_${param} is required")
  endif()
  target_compile_definitions(dsv41_quant_gmm PRIVATE GMM_${param}=${GMM_${param}})
endforeach()
