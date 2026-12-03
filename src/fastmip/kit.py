"""Access from the internal code to the group kit (group_kit/), which is not a package."""

from __future__ import annotations

import importlib.util
import json
import sys
from types import ModuleType
from typing import Any

import xarray as xr

from fastmip import paths


def _load(name: str) -> ModuleType:
    """Import group_kit/<name>.py as a module."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, paths.GROUP_KIT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_checker() -> ModuleType:
    """Import group_kit/fastmip_check.py (the single source of the format rules)."""
    return _load("fastmip_check")


def load_postprocess() -> ModuleType:
    """Import group_kit/fastmip_postprocess.py (realisations to statistics files)."""
    return _load("fastmip_postprocess")


def load_mask() -> xr.Dataset:
    """Return the land mask and region weights of the kit (written by scripts/build_group_mask.py)."""
    return xr.open_dataset(paths.GROUP_KIT / load_spec()["mask_file"])


def load_spec() -> dict[str, Any]:
    """Return the format rules of group_kit/spec.json."""
    return json.loads((paths.GROUP_KIT / "spec.json").read_text())
