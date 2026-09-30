"""flat10-MIP from the NIRD Research Data Archive: manifest, staging and import into raw/.

Source: https://archive.sigma2.no/dataset/flat10-mip (DOI 10.11582/2026.dqdlgh8g,
CC BY 4.0; Sanderson et al. 2025, GMD 18, 5699). Each modelling group used its
own file layout, so the files cannot go into raw/{model}/{exp}/{member}/{var}/
as they are:

1. `flat10-search` reads the archive's table of contents and writes a manifest
   whose rows point into the staging folder raw/_sources/flat10/ (original
   names and folders);
2. `download --tag flat10` fetches the files with MD5 verification;
3. `flat10-import` hard-links each staged file into the raw tree under a CMIP
   name with the CMIP7 experiment name, and logs the mapping.

Then `process` and `inspect` run unchanged.
"""

from __future__ import annotations

import csv
import os
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .naming import manifest_dir, parse_cmip_name, raw_dir

DATASET_URL = "https://data.archive.sigma2.no/dataset/08303795-2cd8-4d05-9534-be2701777732/download"
TOC_URL = f"{DATASET_URL}/table_of_contents_10.11582_2026.dqdlgh8g.csv"
ARCHIVE_ROOT = "flat_10"
STAGING = Path("_sources") / "flat10"
TAG = "flat10"

MODELS: tuple[str, ...] = ("ACCESS-ESM1-5", "MPI-ESM1-2-LR")
VARIABLES: tuple[str, ...] = ("tas", "pr")
# Archive folder -> CMIP7 experiment name (decision 2026-09-30).
EXPERIMENTS: dict[str, str] = {
    "flat10": "esm-flat10",
    "flat10_cdr": "esm-flat10-cdr",
    "flat10-cdr": "esm-flat10-cdr",
    "flat10_zec": "esm-flat10-zec",
    "flat10-zec": "esm-flat10-zec",
    # The archive's MPI-ESM1-2-LR esm-piControl is the ESGF r1i1p1f1 run shifted by -1849 years
    # (identical data, checked 2026-09-30); the ESGF copy serves as baseline, so it is left out.
}
IMPORT_LOG_FIELDS: list[str] = ["model", "experiment", "member", "variable", "source", "target", "status"]


@dataclass(frozen=True)
class TocEntry:
    """One file of the archive's table of contents."""

    url: str
    path: str  # relative to the archive root folder flat_10/
    size: int
    md5: str


def parse_toc(text: str) -> list[TocEntry]:
    """Parse the archive table of contents (' | '-separated, with a header and a rule line)."""
    entries = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(" | ")]
        if len(parts) != 7 or not parts[4].isdigit():
            continue
        url, _s3, path, _fmt, size, _modified, md5 = parts
        marker = f"/{ARCHIVE_ROOT}/"
        if marker not in path:
            continue
        entries.append(TocEntry(url, path.split(marker, 1)[1], int(size), md5))
    return entries


def fetch_toc(get: Callable[..., Any] | None = None) -> str:
    """Download the table of contents as text."""
    if get is None:
        import requests
        get = requests.get
    r = get(TOC_URL, timeout=300)
    r.raise_for_status()
    return r.text


def variable_of(model: str, folder: str, name: str) -> str | None:
    """Return the variable of an archive file name, or None if the name is not a known pattern.

    ACCESS-ESM1-5 uses CMIP-like names (tas_Amon_ACCESS-ESM1-5_flat10_cdr_...);
    MPI-ESM1-2-LR uses {folder}_{var}_{model}.nc.
    """
    if name.endswith(".nc") and re.match(r"^[A-Za-z0-9]+_Amon_", name):
        return name.split("_")[0]
    match = re.match(rf"^{re.escape(folder)}_(?P<var>[A-Za-z0-9]+)_{re.escape(model)}\.nc$", name)
    return match["var"] if match else None


def member_of(name: str) -> str:
    """Return the member label in a file name, or "" if the name has none."""
    match = re.search(r"_(r\d+i\d+p\d+f\d+)_", name)
    return match[1] if match else ""


def select(entries: Iterable[TocEntry], models: Sequence[str] = MODELS,
           variables: Sequence[str] = VARIABLES) -> list[dict[str, Any]]:
    """Return manifest rows for the monthly files of the chosen models, variables and experiments."""
    rows = []
    for e in entries:
        parts = e.path.split("/")
        if len(parts) != 3:
            continue
        model, folder, name = parts
        if model not in models or folder not in EXPERIMENTS:
            continue
        var = variable_of(model, folder, name)
        if var not in variables:
            continue
        rows.append({
            "source_id": model, "experiment_id": EXPERIMENTS[folder], "variant_label": member_of(name),
            "variable_id": var, "table_id": "Amon", "grid_label": "", "version": "", "title": name,
            "size": e.size, "checksum": e.md5, "checksum_type": "md5", "urls": e.url,
            "dest": str(STAGING / e.path),
        })
    return sorted(rows, key=lambda r: (r["source_id"], r["experiment_id"], r["variable_id"], r["title"]))


def import_log_path(root: Path) -> Path:
    """Return the CSV log of the flat10 import (source file -> CMIP-named target)."""
    return manifest_dir(root) / "flat10_import.csv"


def file_facets(path: Path) -> dict[str, str]:
    """Return member, grid and the first and last month (YYYYMM) of a monthly netCDF file."""
    import cftime
    import netCDF4
    import numpy as np

    with netCDF4.Dataset(path) as nc:
        t = nc.variables["time"]
        values = np.asarray(t[:])
        calendar = getattr(t, "calendar", "standard")
        first, last = cftime.num2date([values[0], values[-1]], t.units, calendar)
        steps = np.diff(values) if values.size > 1 else np.array([30.0])
        if not 27 <= float(np.median(steps)) <= 32:
            raise ValueError(f"{path.name} is not monthly (median step {float(np.median(steps)):.1f} days).")
        return {
            "member": str(getattr(nc, "variant_label", "")),
            "grid": str(getattr(nc, "grid_label", "")),
            "start": f"{first.year:04d}{first.month:02d}",
            "end": f"{last.year:04d}{last.month:02d}",
        }


def _same_file(a: Path, b: Path) -> bool:
    return a.exists() and b.exists() and os.path.samefile(a, b)


def import_file(root: Path, row: dict[str, Any]) -> dict[str, str]:
    """Link one staged file into raw/{model}/{exp}/{member}/{var}/ under a CMIP name.

    Status: "linked", "exists" (the same file is already there), "missing"
    (not downloaded), "no member"/"no grid" (unknown facet), "member mismatch"
    (file name and attributes disagree) or "conflict" (the run folder holds
    files from another source, for example ESGF).
    """
    model, exp, var = row["source_id"], row["experiment_id"], row["variable_id"]
    source = root / "raw" / row["dest"]
    result = {"model": model, "experiment": exp, "member": row["variant_label"], "variable": var,
              "source": str(source), "target": "", "status": ""}
    if not source.exists():
        return {**result, "status": "missing"}
    facets = file_facets(source)
    member = row["variant_label"] or facets["member"]
    if row["variant_label"] and facets["member"] and row["variant_label"] != facets["member"]:
        return {**result, "status": "member mismatch"}
    if not member:
        return {**result, "status": "no member"}
    if not facets["grid"]:
        return {**result, "member": member, "status": "no grid"}
    name = f"{var}_Amon_{model}_{exp}_{member}_{facets['grid']}_{facets['start']}-{facets['end']}.nc"
    target = raw_dir(root, model, exp, member, var) / name
    result.update(member=member, target=str(target))
    if _same_file(source, target):
        return {**result, "status": "exists"}
    foreign = [p for p in target.parent.glob("*.nc")
               if parse_cmip_name(p.name) is not None and not _is_staged_link(root, p)]
    if target.exists() or foreign:
        return {**result, "status": "conflict"}
    target.parent.mkdir(parents=True, exist_ok=True)
    os.link(source, target)
    return {**result, "status": "linked"}


def _is_staged_link(root: Path, path: Path) -> bool:
    """Return True if path is a hard link of a file in the flat10 staging folder."""
    staging = root / "raw" / STAGING
    return path.stat().st_nlink > 1 and any(_same_file(path, s) for s in staging.rglob("*.nc"))


def import_all(root: Path, rows: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    """Import every staged file of the manifest and write the import log."""
    results = [import_file(root, row) for row in rows]
    path = import_log_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=IMPORT_LOG_FIELDS)
        w.writeheader()
        w.writerows(results)
    return results
