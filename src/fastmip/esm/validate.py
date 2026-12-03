"""Step 3: choose the remap and annual methods, and check the output format.

`compare_methods` reproduces a cmip6-ng annual g025 file from its monthly
native source with every remap x annual combination. `format_check`
rebuilds an existing processed file from its recorded source files and
compares the two files variable by variable and attribute by attribute.
"""

from __future__ import annotations

import csv
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import config, ensemble
from .cdo import cdo, griddes

# Global attributes that change on every run or that the rebuild cannot know.
FORMAT_IGNORED_ATTRS: tuple[str, ...] = ("history",)


def cmip6ng_path(root: Path, var: str, freq: str, grid: str, model: str, exp: str, member: str) -> Path:
    """Return a cmip6-ng file path: {var}/{freq}/{grid}/{var}_{freq}_{model}_{exp}_{member}_{grid}.nc."""
    return root / var / freq / grid / f"{var}_{freq}_{model}_{exp}_{member}_{grid}.nc"


def area_weights(lat: np.ndarray) -> np.ndarray:
    """Return cos(lat) weights, the relative area of regular lat-lon cells."""
    return np.cos(np.deg2rad(lat))


def global_mean(field: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Return the area-weighted mean over the last two axes (lat, lon), skipping NaN."""
    w = np.broadcast_to(area_weights(lat)[:, None], field.shape[-2:])
    valid = np.isfinite(field)
    return np.nansum(field * w, axis=(-2, -1)) / np.sum(np.where(valid, w, 0.0), axis=(-2, -1))


def compare_annual(mine: Path, reference: Path, variable: str) -> dict[str, float]:
    """Return max and mean |difference| of the fields and max |difference| of the global means."""
    a = ensemble.open_annual(mine, variable)
    b = ensemble.open_annual(reference, variable)
    years = sorted(set(a.year.values) & set(b.year.values))
    if not years:
        raise ValueError(f"No common years between {mine.name} and {reference.name}.")
    lat = b.lat.values
    a, b = a.sel(year=years).values.astype("float64"), b.sel(year=years).values.astype("float64")
    diff = np.abs(a - b)
    return {
        "years": float(len(years)),
        "max_abs_diff": float(np.nanmax(diff)),
        "mean_abs_diff": float(np.nanmean(diff)),
        "max_abs_global_mean_diff": float(np.nanmax(np.abs(global_mean(a, lat) - global_mean(b, lat)))),
    }


def compare_methods(ref_root: Path, variable: str, model: str, exp: str, member: str,
                    remaps: Sequence[str] = config.REMAP_METHODS,
                    annuals: Sequence[str] = config.ANNUAL_METHODS) -> list[dict[str, Any]]:
    """Reproduce a cmip6-ng annual g025 file with every method combination; best first."""
    src = cmip6ng_path(ref_root, variable, "mon", "native", model, exp, member)
    ref = cmip6ng_path(ref_root, variable, "ann", "g025", model, exp, member)
    for p in (src, ref):
        if not p.exists():
            raise FileNotFoundError(f"missing reference file: {p}")
    rows = []
    with tempfile.TemporaryDirectory(prefix="fastmip_validate_") as tmp:
        grid = griddes(ref, Path(tmp) / "g025.txt")
        for remap in remaps:
            for annual in annuals:
                result = Path(tmp) / f"{remap}_{annual}.nc"
                cdo(annual, f"-{remap},{grid}", str(src), str(result))
                rows.append({"remap": remap, "annual": annual, **compare_annual(result, ref, variable)})
    return sorted(rows, key=lambda r: (r["max_abs_diff"], r["mean_abs_diff"]))


def write_rows(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Write result rows as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def compare_netcdf(a: Path, b: Path, ignore_global: Sequence[str] = FORMAT_IGNORED_ATTRS) -> list[str]:
    """Return every difference in dimensions, variables, dtypes, attributes and data of two files."""
    import netCDF4

    diffs: list[str] = []
    with netCDF4.Dataset(a) as x, netCDF4.Dataset(b) as y:
        dims_x = {k: len(v) for k, v in x.dimensions.items()}
        dims_y = {k: len(v) for k, v in y.dimensions.items()}
        if dims_x != dims_y:
            diffs.append(f"dimensions: {dims_x} != {dims_y}")
        for key in sorted(set(x.ncattrs()) | set(y.ncattrs())):
            if key in ignore_global:
                continue
            vx, vy = getattr(x, key, None), getattr(y, key, None)
            if vx != vy:
                diffs.append(f"global attribute {key}: {vx!r} != {vy!r}")
        for name in sorted(set(x.variables) | set(y.variables)):
            if name not in x.variables or name not in y.variables:
                diffs.append(f"variable {name} only in {'first' if name in x.variables else 'second'} file")
                continue
            vx, vy = x.variables[name], y.variables[name]
            if vx.dimensions != vy.dimensions:
                diffs.append(f"{name} dimensions: {vx.dimensions} != {vy.dimensions}")
            if vx.dtype != vy.dtype:
                diffs.append(f"{name} dtype: {vx.dtype} != {vy.dtype}")
            ax = {k: vx.getncattr(k) for k in vx.ncattrs()}
            ay = {k: vy.getncattr(k) for k in vy.ncattrs()}
            for key in sorted(set(ax) | set(ay)):
                same = key in ax and key in ay and (
                    str(ax[key]) == str(ay[key]) or np.array_equal(ax[key], ay[key], equal_nan=True))
                if not same:
                    diffs.append(f"{name} attribute {key}: {ax.get(key)!r} != {ay.get(key)!r}")
            if vx.dimensions == vy.dimensions and vx.shape == vy.shape:
                dx, dy = vx[:], vy[:]
                if getattr(vx.dtype, "kind", "O") in "fiu":
                    dx = np.ma.filled(dx.astype("float64"), np.nan)
                    dy = np.ma.filled(dy.astype("float64"), np.nan)
                    if not np.array_equal(dx, dy, equal_nan=True):
                        diffs.append(f"{name} data: max |diff| {np.nanmax(np.abs(dx - dy)):.3e}")
                elif not np.array_equal(np.asarray(dx), np.asarray(dy)):
                    diffs.append(f"{name} data differ")
    return diffs


def format_check(existing: Path, regions: Any = None) -> list[str]:
    """Rebuild an existing processed file from its source_files attribute and compare the two files.

    The existing file must be a non-anomaly file whose source files are
    cmip6-ng annual g025 files. Return the list of differences.
    """
    import netCDF4

    with netCDF4.Dataset(existing) as nc:
        attrs = {k: nc.getncattr(k) for k in nc.ncattrs()}
    if "anomaly_baselines" in attrs:
        raise ValueError("format_check supports non-anomaly files only.")
    variable, _freq, model, exp, label = existing.name.split("_")[:5]
    spatial = existing.stem.split("_")[-1]
    paths = tuple(Path(p) for p in str(attrs["source_files"]).split(","))
    group = ensemble.Group(
        variable=variable, model=model, scenario=exp, label=label, paths=paths,
        members=tuple(p.name.split("_")[4] for p in paths),
        per_member=str(attrs.get("title", "")).startswith("Single member"),
        archives=(config.CMIP6NG_ARCHIVE,) * len(paths),
        source_archive=str(attrs.get("source_archive", config.CMIP6NG_ROOT)),
    )
    ds = ensemble.ensemble_mean(group)
    if spatial == "AR6":
        ds = ensemble.ar6_mean(ds, variable, regions)
    with tempfile.TemporaryDirectory(prefix="fastmip_format_") as tmp:
        rebuilt = Path(tmp) / existing.name
        ensemble.write(ds, rebuilt, variable)
        return compare_netcdf(rebuilt, existing)
