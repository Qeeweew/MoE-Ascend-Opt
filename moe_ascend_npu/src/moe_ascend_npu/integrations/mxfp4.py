"""Compatibility imports for existing MXFP4 callers."""
from .routed import (
    CPUDispatcher as MXFP4CPUDispatcher,
    CPUOffloadMethod as MXFP4OffloadMethod,
    is_dsv41_expert_config as is_mxfp4_config,
)

__all__ = ["MXFP4CPUDispatcher", "MXFP4OffloadMethod", "is_mxfp4_config"]
