"""Package/toolchain locations; importing this module has no device effects."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMPILER = ROOT.parent / "AscendFlow"
CANN = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-9.1.0"))
