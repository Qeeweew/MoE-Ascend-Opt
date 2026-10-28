"""AscendFlow metadata contracts with Torch-NPU extension launch and arenas.

Only offline artifacts are loaded. Shapes and layouts are validated here;
streams, workspace allocation and native ABI calls belong to the extension.
"""

from __future__ import annotations

import atexit
import inspect
import json
from functools import cache
from itertools import pairwise
from pathlib import Path

import torch
import torch_npu

from deepseek_v4_1_kernels.runtime.native import load_library

_DTYPES = {
    "f16": "float16",
    "bf16": "bfloat16",
    "f32": "float32",
    "i32": "int32",
    "i64": "int64",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _extent(expression, parameters):
    if type(expression) is int:
        return expression
    if isinstance(expression, str):
        require(
            expression in parameters,
            f"missing runtime parameter {expression}; pass it by name",
        )
        return parameters[expression]
    require(
        isinstance(expression, dict) and set(expression) == {"mul"},
        "invalid compiled tensor extent",
    )
    factors = expression["mul"]
    require(
        isinstance(factors, list) and len(factors) == 2,
        "invalid compiled tensor extent product",
    )
    return _extent(factors[0], parameters) * _extent(factors[1], parameters)


class TensorKernel:
    """One compiled signature; arenas are isolated by stream and scalar binding."""

    def __init__(self, runtime, library, name):
        self.runtime = runtime
        load_library()
        self.library = Path(library).resolve(strict=True)
        self._handle = torch.classes.dsv41.AscendFlowKernel(str(self.library), name)
        self.metadata = json.loads(self._handle.metadata())
        require(
            self.metadata["version"] == 1 and self.metadata["name"] == name,
            "compiled kernel ABI version/name differs",
        )
        require(
            self.metadata["target"] == "dav-2201", "tensor runtime requires dav-2201"
        )
        self.name = name
        self.tensors = tuple(item["name"] for item in self.metadata["tensors"])
        self.parameters = tuple(item["name"] for item in self.metadata["parameters"])
        self.__signature__ = inspect.Signature(
            [
                inspect.Parameter(n, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for n in self.tensors
            ]
            + [
                inspect.Parameter(n, inspect.Parameter.KEYWORD_ONLY, default=None)
                for n in self.parameters
            ]
        )
        runtime._kernels.append(self)

    @property
    def workspace_nbytes(self):
        return self._handle.workspace_nbytes()

    def bind(self, *args, **kwargs):
        """Validate once; bound tensors must keep their shape, dtype and storage."""
        require(not self.runtime._closed, "kernel runtime is closed")
        values = self.__signature__.bind(*args, **kwargs).arguments
        parameters = {
            n: values[n] for n in self.parameters if values.get(n) is not None
        }
        require(
            all(type(n) is int and 0 <= n < 1 << 63 for n in parameters.values()),
            "runtime parameters require nonnegative int64 integers",
        )
        tensors = tuple(values[n] for n in self.tensors)
        device = None
        intervals = []
        for tensor, spec in zip(tensors, self.metadata["tensors"]):
            name = spec["name"]
            require(
                isinstance(tensor, self.runtime.torch.Tensor),
                f"{name}: expected a Torch tensor",
            )
            require(
                tensor.device.type == "npu" and tensor.device.index == 0,
                f"{name}: expected the explicitly mapped logical NPU 0",
            )
            device = tensor.device if device is None else device
            require(tensor.device == device, "kernel tensors must share one device")
            require(
                tensor.is_contiguous(), f"{name}: expected contiguous tensor storage"
            )
            storage_format = self.runtime.tensor_format(tensor)
            if spec["layout"] == "NZ":
                require(storage_format == 29, f"{name}: expected FRACTAL_NZ storage")
            else:
                require(
                    spec["layout"] == "linear",
                    f"{name}: unsupported compiled tensor layout",
                )
                require(storage_format in {0, 2}, f"{name}: expected ND storage")
            require(
                tensor.dtype == getattr(self.runtime.torch, _DTYPES[spec["dtype"]]),
                f"{name}: tensor dtype differs from compiled ABI",
            )
            require(
                len(tensor.shape) == len(spec["shape"]),
                f"{name}: tensor rank differs from compiled ABI",
            )
            for actual, dimension in zip(tensor.shape, spec["shape"]):
                if isinstance(dimension, str):
                    if dimension in parameters:
                        require(
                            parameters[dimension] == actual,
                            f"{name}: conflicting runtime dimension {dimension}",
                        )
                    else:
                        parameters[dimension] = int(actual)
            pointer = tensor.data_ptr()
            nbytes = tensor.numel() * tensor.element_size()
            if nbytes:
                intervals.append((pointer, pointer + nbytes, name))
        for spec, tensor in zip(self.metadata["tensors"], tensors):
            expected = tuple(_extent(n, parameters) for n in spec["shape"])
            require(
                tuple(tensor.shape) == expected,
                f"{spec['name']}: tensor shape differs from compiled ABI",
            )
        for spec in self.metadata["parameters"]:
            name = spec["name"]
            require(
                name in parameters, f"missing runtime parameter {name}; pass it by name"
            )
            value = parameters[name]
            require(
                spec["minimum"] <= value < 1 << 63 and value % spec["multiple"] == 0,
                f"{name}: runtime input contract differs",
            )
        if self.metadata["disjoint_external"]:
            ordered = sorted(intervals)
            require(
                all(a[1] <= b[0] for a, b in pairwise(ordered)),
                "external tensors violate the compiled disjoint contract",
            )
        sizes = tuple(parameters[n] for n in self.parameters)

        def invoke():
            require(not self.runtime._closed, "kernel runtime is closed")
            torch.ops.dsv41.af_run(self._handle, tensors, sizes)

        return invoke

    def __call__(self, *args, **kwargs):
        return self.bind(*args, **kwargs)()


class TorchRuntime:
    """One owner for compiled handles and their per-stream Graph workspaces."""

    def __init__(self):
        self.torch = torch
        self.tensor_format = torch_npu.get_npu_format
        self._kernels = []
        self._closed = False

    def kernel(self, library, name):
        require(not self._closed, "kernel runtime is closed")
        return TensorKernel(self, library, name)

    def close(self):
        if not self._closed:
            for kernel in self._kernels:
                kernel._handle.close()
            self._kernels.clear()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()


@cache
def default_runtime():
    runtime = TorchRuntime()
    atexit.register(runtime.close)
    return runtime


def load_kernel(runtime, library, entry):
    runtime = default_runtime() if runtime is None else runtime
    return runtime.kernel(Path(library).resolve(strict=True), entry)


def read_metadata(library, entry):
    library = Path(library).resolve(strict=True)
    metadata = json.loads(load_library().af_metadata(str(library), entry))
    if (
        metadata["version"] != 1
        or metadata["name"] != entry
        or metadata["target"] != "dav-2201"
    ):
        raise ValueError(f"incompatible AscendFlow artifact: {library}")
    return metadata
