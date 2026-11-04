"""Public operator API. Class imports are lazy; package import has no device effects."""

from importlib import import_module

_EXPORTS = {
    "RMSNorm": "elementwise",
    "ClippedSwiGLU": "elementwise",
    "WindowAttention": "attention",
    "SparseAttention": "attention",
    "DraftAttention": "attention",
    "DenseProjection": "projection",
    "WoAProjection": "projection",
    "SharedMLP": "projection",
    "repack_linear": "projection",
    "repack_wo_a": "projection",
    "QLIPlan": "qli",
    "PositionQuant": "position_quant",
    "RopeTables": "position_quant",
    "ProjectedCompressor": "compressor",
    "CompressorState": "compressor",
    "Provisional": "compressor",
    "MHC": "mhc",
    "Triplet": "mhc",
    "Workspace": "mhc",
    "PreResult": "mhc",
    "EngramTable": "engram",
    "HostBuffer": "engram",
    "EngramOps": "engram_ops",
    "HashParameters": "engram_ops",
    "FP8Weight": "fp8_weight",
    "Router": "router",
    "CED": "ced",
    "TailMetadata": "ced",
    "tail_capacity": "ced",
    "DSparkSchedule": "dspark_schedule",
    "MXFP4GroupedGemm": "mxfp4_grouped_gemm",
    "MXFP4LocalExperts": "mxfp4_grouped_gemm",
    "MXFP4SwiGLU": "mxfp4_grouped_gemm",
    "MXFP4Routes": "mxfp4_routes",
    "MXFP4WeightPacker": "mxfp4_weight",
    "Int4Gemm": "int4",
    "Int4GroupedGemm": "int4",
    "NativeQuantGroupedGemm": "quant_grouped_gemm",
    "NativeGroupedGemm": "quant_grouped_gemm",
    "pack_int4_group32": "int4",
    "W8A8Group": "w8a8",
    "PreparedW8A8": "w8a8",
    "quantize_weight_group": "w8a8",
    "fold_weight_scales_": "w8a8",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    globals()[name] = value
    return value
