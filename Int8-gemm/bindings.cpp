#include <pybind11/pybind11.h>
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Compressed MXFP4 CPU MoE and optional Ascend stream bridge";
}
