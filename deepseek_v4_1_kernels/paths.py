"""Package/toolchain locations; importing this module has no device effects."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMPILER = ROOT.parent / "AscendFlow"
CANN = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-9.1.0"))


def native_library_path(library=None, *, directory=None):
    if library is None:
        root = Path(
            directory or os.environ.get("DSV41_NATIVE_DIR", ROOT / "build/native")
        )
        library = root / "libdsv41_kernels.so"
    return Path(library).resolve(strict=True)
