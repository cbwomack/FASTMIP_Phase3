"""Thin wrapper around the CDO binary."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from . import config


def has_cdo() -> bool:
    """Return True if the cdo binary is on PATH."""
    return shutil.which("cdo") is not None


def require_cdo() -> None:
    """Exit with a clear message if cdo is missing."""
    if not has_cdo():
        raise SystemExit("cdo not found; load it first (for example `module load cdo`)")


def cdo_version() -> str:
    """Return the first line of `cdo --version`, for example "Climate Data Operators version 1.9.6 (...)"."""
    out = subprocess.run(["cdo", "--version"], capture_output=True, text=True)
    lines = (out.stdout or out.stderr).splitlines()
    return lines[0].strip() if lines else "unknown CDO version"


def cdo(*argv: str) -> None:
    """Run one silent CDO command that overwrites its output."""
    subprocess.run(["cdo", "-s", "-O", *argv], check=True)


def griddes(reference: Path | str | None, dest: Path) -> Path:
    """Write the grid description of a reference file (or the default g025) to dest."""
    if reference:
        with open(dest, "w") as f:
            subprocess.run(["cdo", "-s", "griddes", str(reference)], stdout=f, check=True)
    else:
        dest.write_text(config.DEFAULT_G025)
    return dest
