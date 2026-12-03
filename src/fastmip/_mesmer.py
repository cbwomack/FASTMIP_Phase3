"""Make the MESMER-O package `overshoot_irf` importable (MESMER-O has no packaging file).

The MESMER-O checkout is MESMER_OVERSHOOT_ROOT (environment or local `.env`), else a sibling
folder of this repository.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from fastmip.paths import REPO_ROOT, load_local_env

load_local_env()

DEFAULT_MESMER_OVERSHOOT_ROOT: Path = REPO_ROOT.parent / "MESMER_Overshoot"
MESMER_OVERSHOOT_ROOT: Path = Path(os.environ.get("MESMER_OVERSHOOT_ROOT") or DEFAULT_MESMER_OVERSHOOT_ROOT).expanduser()

if str(MESMER_OVERSHOOT_ROOT) not in sys.path:
    sys.path.append(str(MESMER_OVERSHOOT_ROOT))
