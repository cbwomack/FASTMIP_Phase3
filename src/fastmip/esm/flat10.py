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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import DataRoots
from .naming import manifest_dir, parse_cmip_name, raw_dir, relative_to_root

DATASET_URL = "https://data.archive.sigma2.no/dataset/08303795-2cd8-4d05-9534-be2701777732/download"
TOC_URL = f"{DATASET_URL}/table_of_contents_10.11582_2026.dqdlgh8g.csv"
ARCHIVE_ROOT = "flat_10"
STAGING = Path("_sources") / "flat10"
NORMALIZED = STAGING / "_normalized"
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
ANNUAL_TABLE = "Ayr"


@dataclass(frozen=True)
class Flat10Model:
    """How one model folder of the archive maps to CMIP facets."""

    source_id: str  # canonical name without underscores (file names split on "_")
    folders: dict[str, str] = field(default_factory=lambda: dict(EXPERIMENTS))  # archive folder -> experiment
    pattern: str = ""  # regex with a "var" group; empty: the two patterns of variable_of
    tokens: dict[str, str] = field(default_factory=dict)  # "var" group -> CMIP variable
    member: str = ""  # used when the file name has no member label
    grid: str = ""  # used in place of the grid_label attribute
    table: str = "Amon"
    normalize: str = ""  # name of the conversion to CF, set from the header check


# Archive model folder -> mapping. flat10-MIP holds one realization per experiment.
REGISTRY: dict[str, Flat10Model] = {
    "ACCESS-ESM1-5": Flat10Model("ACCESS-ESM1-5"),
    "MPI-ESM1-2-LR": Flat10Model("MPI-ESM1-2-LR"),
    "GFDL-ESM4": Flat10Model("GFDL-ESM4", grid="gr"),
    "NorESM2-LM": Flat10Model("NorESM2-LM", grid="gn"),
    "CESM2": Flat10Model(
        "CESM2", pattern=r"\.cam\.h0\.ts\.allyears\.(?P<var>tas)\.nc$", member="r1i1p1f1", grid="gn",
        normalize="cam_h0"),
    "CNRM-ESM2-1": Flat10Model(
        "CNRM-ESM2-1", folders={**EXPERIMENTS, "esm-piControl": "esm-piControl"},
        pattern=r"^(?:flat10(?:-cdr|-zec)?|esm-piControl)_(?P<var>tas)_Amon_CNRM-ESM2-1\.nc$",
        member="r1i1p2f2", grid="gr"),
    "UKESM1.2": Flat10Model(
        "UKESM1-2", folders={"FLAT10": "esm-flat10", "FLAT10CDR": "esm-flat10-cdr", "FLAT10ZEC": "esm-flat10-zec"},
        pattern=r"^d[gh]\d{3}_flat10(?:cdr|zec)?_(?P<var>1p5m_temperature_K|precipitation_kg_m2_s)\.nc$",
        tokens={"1p5m_temperature_K": "tas", "precipitation_kg_m2_s": "pr"}, member="r1i1p1f2", grid="gn",
        table=ANNUAL_TABLE),
    "GISS_E2.1": Flat10Model(
        "GISS-E2-1-obio12", folders={"Flat10": "esm-flat10", "Flat10cdr": "esm-flat10-cdr", "Flat10zec": "esm-flat10-zec"},
        pattern=r"^(?P<var>tas)_Ayr_GISSE21obio12_flat10(?:cdr|zec)?_\d+_\d+\.nc$",
        member="r1i1p1f1", grid="gn", table=ANNUAL_TABLE),
}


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


def registry_variable(entry: Flat10Model, model: str, folder: str, name: str) -> str | None:
    """Return the variable of an archive file under the registry entry of its model, else None."""
    if not entry.pattern:
        return variable_of(model, folder, name)
    match = re.search(entry.pattern, name)
    if match is None:
        return None
    return entry.tokens.get(match["var"], match["var"])


def select(entries: Iterable[TocEntry], models: Sequence[str] = MODELS,
           variables: Sequence[str] = VARIABLES) -> list[dict[str, Any]]:
    """Return manifest rows for the chosen model folders, variables and experiments."""
    rows = []
    for e in entries:
        parts = e.path.split("/")
        if len(parts) != 3:
            continue
        model, folder, name = parts
        entry = REGISTRY.get(model)
        if model not in models or entry is None or folder not in entry.folders:
            continue
        var = registry_variable(entry, model, folder, name)
        if var not in variables:
            continue
        rows.append({
            "source_id": entry.source_id, "experiment_id": entry.folders[folder],
            "variant_label": member_of(name) or entry.member,
            "variable_id": var, "table_id": entry.table, "grid_label": entry.grid, "version": "", "title": name,
            "size": e.size, "checksum": e.md5, "checksum_type": "md5", "urls": e.url,
            "dest": str(STAGING / e.path),
        })
    return sorted(rows, key=lambda r: (r["source_id"], r["experiment_id"], r["variable_id"], r["title"]))


def import_log_path(roots: DataRoots, tag: str = TAG) -> Path:
    """Return the CSV log of the flat10 import (source file -> CMIP-named target) of one manifest tag."""
    return manifest_dir(roots) / ("flat10_import.csv" if tag == TAG else f"flat10_import_{tag}.csv")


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
        days = cftime.date2num(cftime.num2date(values, t.units, calendar), "days since 0001-01-01", calendar)
        steps = np.diff(days) if values.size > 1 else np.array([30.0])
        if not 27 <= float(np.median(steps)) <= 32:
            raise ValueError(f"{path.name} is not monthly (median step {float(np.median(steps)):.1f} days).")
        return {
            "member": str(getattr(nc, "variant_label", "")),
            "grid": str(getattr(nc, "grid_label", "")),
            "start": f"{first.year:04d}{first.month:02d}",
            "end": f"{last.year:04d}{last.month:02d}",
        }


def normalize_cam_h0(source: Path, target: Path) -> None:
    """Write a copy of a CAM h0 file with mid-month times; CAM stamps each month at its end, in the next month."""
    import xarray as xr

    with xr.open_dataset(source, decode_times=False) as ds:
        out = ds[["tas"]].load()
        time_attrs = {k: ds["time"].attrs[k] for k in ("units", "calendar")}
        middle = ds["time_bnds"].mean("nbnd").values
    out = out.assign_coords(time=("time", middle))
    out["time"].attrs = time_attrs
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".nc.tmp")
    out.to_netcdf(tmp, encoding={"tas": {"zlib": True, "complevel": 4}})
    os.replace(tmp, target)


NORMALIZERS: dict[str, Callable[[Path, Path], None]] = {"cam_h0": normalize_cam_h0}


def staged_source(roots: DataRoots, row: dict[str, Any]) -> Path:
    """Return the file to import: the staged file, or its CF copy (built once) for a model with a normalizer."""
    source = roots.raw / row["dest"]
    folder = Path(row["dest"]).relative_to(STAGING).parts[0]
    entry = REGISTRY.get(folder)
    if entry is None or not entry.normalize:
        return source
    copy = roots.raw / NORMALIZED / Path(row["dest"]).relative_to(STAGING)
    if not copy.exists():
        NORMALIZERS[entry.normalize](source, copy)
    return copy


# Names of the UM output variables in the UKESM1.2 files.
SOURCE_NAMES: dict[str, str] = {"air_temperature": "tas", "precipitation_flux": "pr"}


def annual_dataset(source: Path, variable: str) -> Any:
    """Return an annual-only archive file as a (time, lat, lon) dataset with a CF mid-year axis.

    GISS holds a numeric year axis; the UM files of UKESM1.2 hold 360-day
    December-November means, labelled by the year in which they end.
    """
    import cftime
    import numpy as np
    import xarray as xr

    coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    with xr.open_dataset(source, decode_times=coder, decode_timedelta=False) as ds:
        names = [variable] if variable in ds else [k for k, v in SOURCE_NAMES.items() if v == variable and k in ds]
        if not names:
            raise ValueError(f"{source.name} holds no {variable}.")
        da = ds[names[0]].load()
    axis = "year" if "year" in da.dims else "time"
    years = da[axis].values.astype(int) if axis == "year" else da[axis].dt.year.values
    lat = da["lat" if "lat" in da.dims else "latitude"].values.astype("float64")
    lon = da["lon" if "lon" in da.dims else "longitude"].values.astype("float64")
    times = [cftime.DatetimeNoLeap(int(y), 7, 2) for y in years]
    out = xr.DataArray(np.asarray(da.transpose(axis, ...).values, dtype="float32"), dims=("time", "lat", "lon"),
                       coords={"time": times, "lat": lat, "lon": lon},
                       attrs={"units": da.attrs.get("units", ""), "long_name": str(da.attrs.get("long_name", variable))})
    out["lat"].attrs = {"units": "degrees_north", "standard_name": "latitude"}
    out["lon"].attrs = {"units": "degrees_east", "standard_name": "longitude"}
    return xr.Dataset({variable: out})


def _same_file(a: Path, b: Path) -> bool:
    return a.exists() and b.exists() and os.path.samefile(a, b)


def import_file(roots: DataRoots, row: dict[str, Any]) -> dict[str, str]:
    """Link one staged file into {model}/{exp}/{member}/{var}/ of the raw root under a CMIP name.

    The returned source and target are relative to the raw root.

    Status: "linked", "exists" (the same file is already there), "missing"
    (not downloaded), "annual" (written by flat10-annual instead), "no
    member"/"no grid" (unknown facet), "member mismatch" (file name and
    attributes disagree), "unreadable: ..." or "conflict" (the run folder
    holds files from another source, for example ESGF).
    """
    model, exp, var = row["source_id"], row["experiment_id"], row["variable_id"]
    source = roots.raw / row["dest"]
    result = {"model": model, "experiment": exp, "member": row["variant_label"], "variable": var,
              "source": relative_to_root(source, roots.raw), "target": "", "status": ""}
    if not source.exists():
        return {**result, "status": "missing"}
    if row.get("table_id") == ANNUAL_TABLE:  # flat10-annual writes these; process expects monthly files
        return {**result, "status": "annual"}
    source = staged_source(roots, row)
    try:
        facets = file_facets(source)
    except ValueError as error:
        return {**result, "status": f"unreadable: {error}"}
    member = row["variant_label"] or facets["member"]
    if row["variant_label"] and facets["member"] and row["variant_label"] != facets["member"]:
        return {**result, "status": "member mismatch"}
    if not member:
        return {**result, "status": "no member"}
    grid = row.get("grid_label") or facets["grid"]
    if not grid:
        return {**result, "member": member, "status": "no grid"}
    name = f"{var}_Amon_{model}_{exp}_{member}_{grid}_{facets['start']}-{facets['end']}.nc"
    target = raw_dir(roots, model, exp, member, var) / name
    result.update(member=member, target=relative_to_root(target, roots.raw))
    if _same_file(source, target):
        return {**result, "status": "exists"}
    foreign = [p for p in target.parent.glob("*.nc")
               if parse_cmip_name(p.name) is not None and not _is_staged_link(roots, p)]
    if target.exists() or foreign:
        return {**result, "status": "conflict"}
    target.parent.mkdir(parents=True, exist_ok=True)
    os.link(source, target)
    return {**result, "status": "linked"}


def _is_staged_link(roots: DataRoots, path: Path) -> bool:
    """Return True if path is a hard link of a file in the flat10 staging folder."""
    staging = roots.raw / STAGING
    return path.stat().st_nlink > 1 and any(_same_file(path, s) for s in staging.rglob("*.nc"))


def import_all(roots: DataRoots, rows: Iterable[dict[str, Any]], tag: str = TAG) -> list[dict[str, str]]:
    """Import every staged file of the manifest and write the import log of its tag."""
    results = [import_file(roots, row) for row in rows]
    path = import_log_path(roots, tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=IMPORT_LOG_FIELDS)
        w.writeheader()
        w.writerows(results)
    return results
