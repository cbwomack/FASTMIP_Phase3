"""The comparison script: difference statistics on common years, symlinks skipped, cmip6-ng time axes."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import cftime
import numpy as np
import xarray as xr

SPEC = importlib.util.spec_from_file_location("compare_processed", Path(__file__).resolve().parents[1] / "scripts" / "compare_processed.py")
compare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare)  # type: ignore[union-attr]


def annual(path: Path, years: range, value: float, variable: str = "tas", cf_time: bool = False) -> Path:
    """Write a small annual g025-style file, with a year axis or a CF time axis."""
    lat, lon = np.array([-45.0, 45.0]), np.array([90.0, 270.0])
    data = np.full((len(years), 2, 2), value, dtype="float32")
    coords = ({"time": [cftime.DatetimeNoLeap(y, 7, 1) for y in years]} if cf_time else {"year": list(years)})
    dim = "time" if cf_time else "year"
    ds = xr.Dataset({variable: ((dim, "lat", "lon"), data)}, coords={**coords, "lat": lat, "lon": lon})
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)
    return path


def test_compare_files_uses_the_common_years_only(tmp_path: Path) -> None:
    a = annual(tmp_path / "a.nc", range(2000, 2010), 10.0)
    b = annual(tmp_path / "b.nc", range(2005, 2015), 10.5)
    row = compare.compare_files(a, b, "tas")
    assert row["years"] == "2005-2009"
    assert np.isclose(row["max_abs"], 0.5) and np.isclose(row["max_abs_global_mean"], 0.5)
    assert np.isclose(row["max_pct_of_mean"], 100 * 0.5 / 10.5)
    assert "years differ" in row["note"]


def test_compare_files_scales_pr_to_mm_per_day(tmp_path: Path) -> None:
    a = annual(tmp_path / "a.nc", range(2000, 2003), 3e-5, "pr")
    b = annual(tmp_path / "b.nc", range(2000, 2003), 2e-5, "pr")
    assert np.isclose(compare.compare_files(a, b, "pr")["max_abs"], 1e-5 * 86400, rtol=1e-4)


def test_compare_files_reads_a_cf_time_axis_as_years(tmp_path: Path) -> None:
    a = annual(tmp_path / "ng.nc", range(2040, 2043), 1.0, cf_time=True)
    b = annual(tmp_path / "b.nc", range(2040, 2043), 1.0)
    row = compare.compare_files(a, b, "tas")
    assert row["years"] == "2040-2042" and row["max_abs"] == 0.0


def test_tree_pairs_skip_symlinks_and_missing_files(tmp_path: Path) -> None:
    rel = "ESM/M/tas/ann/g025/ssp585/tas_ann_M_ssp585_r1i1p1f1_member_g025.nc"
    link = "ESM/M/tas/ann/g025/ssp585/tas_ann_M_ssp585_r2i1p1f1_member_g025.nc"
    only_new = "ESM/M/tas/ann/g025/ssp585/tas_ann_M_ssp585_r3i1p1f1_member_g025.nc"
    old, new = tmp_path / "old", tmp_path / "new"
    for name in (rel, link):
        annual(old / name, range(2000, 2003), 1.0)
    annual(new / rel, range(2000, 2003), 2.0)
    annual(tmp_path / "target.nc", range(2000, 2003), 1.0)
    (new / link).symlink_to(tmp_path / "target.nc")
    annual(new / only_new, range(2000, 2003), 2.0)
    pairs = compare.tree_pairs(old, new, None)
    assert [p[2] for p in pairs] == [Path(rel).name]
