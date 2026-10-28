cmake_minimum_required(VERSION 3.22)

# Use CANN 9.1's ASC language and library interface, as in CATLASS and
# vllm-ascend. The static device target is linked into one Torch-NPU extension.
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
find_library(FFI_LIBRARY ffi REQUIRED)
find_library(NUMA_LIBRARY numa REQUIRED)

set(DSV41_COMPONENTS "engram;qli;schedule;engram_ops;position_quant;compressor;mhc;router;ced;fp8_weight;dspark_schedule;mxfp4_prefill" CACHE STRING "Native components")
set(device_sources)
set(host_sources native/library.cpp extension/native_ops.cpp extension/ascendflow.cpp
  extension/host_memory.cpp extension/prefill.cpp)
foreach(component IN LISTS DSV41_COMPONENTS)
  if(component STREQUAL "schedule")
    list(APPEND host_sources native/qli_schedule.cpp)
  else()
    list(APPEND device_sources "native/${component}.asc")
  endif()
endforeach()

ascendc_library(dsv41_device STATIC ${device_sources})
target_compile_options(dsv41_device PRIVATE -O2)
target_include_directories(dsv41_device PRIVATE native "${CANN_ROOT}/asc/include" "${CANN_ROOT}/include")

add_library(dsv41_kernels SHARED ${host_sources})
target_compile_options(dsv41_kernels PRIVATE -O2 -Wall -Wextra)
target_compile_definitions(dsv41_kernels PRIVATE _GLIBCXX_USE_CXX11_ABI=${torch_abi})
foreach(component IN LISTS DSV41_COMPONENTS)
  string(TOUPPER "${component}" component_upper)
  target_compile_definitions(dsv41_kernels PRIVATE "DSV41_${component_upper}")
endforeach()
# CANN headers precede the older ACL snapshot shipped in some Torch-NPU wheels.
target_include_directories(dsv41_kernels PRIVATE native extension "${CANN_ROOT}/include")
target_include_directories(dsv41_kernels SYSTEM PRIVATE "${torch_npu_root}/include" ${TORCH_INCLUDE_DIRS})
target_link_libraries(dsv41_kernels PRIVATE dsv41_device ${TORCH_LIBRARIES}
  ${TORCH_NPU_LIBRARY} ${FFI_LIBRARY} ${NUMA_LIBRARY})
target_link_options(dsv41_kernels PRIVATE "LINKER:-z,defs")
set_target_properties(dsv41_kernels PROPERTIES
  BUILD_RPATH "${torch_npu_root}/lib;${TORCH_INSTALL_PREFIX}/lib;${CANN_ROOT}/lib64")
