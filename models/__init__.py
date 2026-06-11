from __future__ import annotations

import sys
from pathlib import Path


_ROOT_DIR = Path(__file__).resolve().parents[1]
_MIL_LAB_DIR = _ROOT_DIR / "MIL_Lab"
_MIL_LAB_MODELS_DIR = _MIL_LAB_DIR / "src" / "models"
_MIL_LAB_COMPONENTS_DIR = _MIL_LAB_DIR / "src" / "components"

for path in (_MIL_LAB_DIR, _MIL_LAB_COMPONENTS_DIR):
    if path.exists() and str(path) not in sys.path:
        sys.path.insert(0, str(path))

if _MIL_LAB_MODELS_DIR.exists() and str(_MIL_LAB_MODELS_DIR) not in __path__:
    __path__.append(str(_MIL_LAB_MODELS_DIR))
