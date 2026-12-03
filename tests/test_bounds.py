"""Grid bounds: the strip step and the regression that `process` drops lat_bnds and lon_bnds by default."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import netCDF4
import numpy as np
import pytest
import xarray as xr

from conftest import needs_cdo, raw_file, roots_args, write_cmip_file
from fastmip.esm import bounds, cli, process
from fastmip.esm.cdo import griddes
from fastmip.esm.config import DataRoots
from fastmip.esm.naming import processed_path

BRCH = "esm-1pct-brch-1000PgC"
KEY = ("CanESM5", BRCH, "r1i1p2f1", "tas")


def _lat_field(i: int, lat2d: np.ndarray, lon2d: np.ndarray) -> np.ndarray:
    return 280.0 + lat2d / 10.0


def test_strip_drops_bounds_and_keeps_everything_else(tmp_path: Path) -> None:
    src = write_cmip_file(tmp_path / "in.nc", n_months=24, values=_lat_field, attrs={"source_id": "CanESM5"})
    out = tmp_path / "out.nc"
    assert bounds.strip_grid_bounds(src, out) == ["lat_bnds", "lon_bnds"]
    with netCDF4.Dataset(src) as a, netCDF4.Dataset(out) as b:
        assert set(a.variables) - set(b.variables) == {"lat_bnds", "lon_bnds"}
        assert "bounds" not in b["lat"].ncattrs() and "bounds" not in b["lon"].ncattrs()
        assert b["time"].bounds == "time_bnds" and "time_bnds" in b.variables
        assert b.source_id == "CanESM5" and b["tas"].units == "K" and b["height"][...] == 2.0
        assert b["tas"].dtype == a["tas"].dtype and b["tas"]._FillValue == a["tas"]._FillValue
        assert b.dimensions["time"].isunlimited()
        for name in ("tas", "time", "lat", "lon", "time_bnds"):
            assert np.array_equal(a[name][:], b[name][:])


def test_strip_copies_long_records_in_blocks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bounds, "BLOCK_STEPS", 5)
    src = write_cmip_file(tmp_path / "in.nc", n_months=17, values=lambda i, la, lo: np.full(la.shape, float(i)))
    out = tmp_path / "out.nc"
    bounds.strip_grid_bounds(src, out)
    with netCDF4.Dataset(out) as b:
        assert b["tas"][:, 0, 0].tolist() == [float(i) for i in range(17)]


def test_strip_writes_nothing_without_bounds(tmp_path: Path) -> None:
    src = write_cmip_file(tmp_path / "in.nc", n_months=12, grid_bounds=False)
    out = tmp_path / "out.nc"
    assert bounds.strip_grid_bounds(src, out) == []
    assert not out.exists()


def _regridded(roots: DataRoots, grid: Path, regions: Any, **kw: Any) -> tuple[xr.DataArray, str]:
    files = process.discover(roots)[KEY]
    process.process_run(roots, KEY, files, grid, regions=regions, **kw)
    with xr.open_dataset(processed_path(roots, "tas", "ann", "g025", "CanESM5", BRCH, "r1i1p2f1", "member")) as ds:
        return ds["tas"].load(), ds.attrs["processing"]


@needs_cdo
def test_process_drops_grid_bounds_by_default(tmp_path: Path, tiny_regions: Any) -> None:
    """Regression: ESGF files hold lat_bnds and lon_bnds, cmip6-ng native files do not.

    remapcon2 used the bounds, so CanESM5 and MIROC-ES2L pr differed by up to 1% between the two
    archives. The default now removes the bounds, so a file with bounds regrids like one without.
    """
    grid = griddes(None, tmp_path / "g025.txt")
    with_bounds, without_bounds, kept = (DataRoots.under(tmp_path / n) for n in ("with", "without", "kept"))
    raw_file(with_bounds, n_months=12, values=_lat_field, lat_bounds_shift=4.0)
    raw_file(kept, n_months=12, values=_lat_field, lat_bounds_shift=4.0)
    raw_file(without_bounds, n_months=12, values=_lat_field, grid_bounds=False)

    stripped, recipe = _regridded(with_bounds, grid, tiny_regions)
    reference, reference_recipe = _regridded(without_bounds, grid, tiny_regions)
    unstripped, kept_recipe = _regridded(kept, grid, tiny_regions, strip_bounds=False)

    assert np.array_equal(stripped.values, reference.values)
    # The test must be able to fail: the same file with its bounds kept gives another field.
    assert np.nanmax(np.abs(unstripped.values - reference.values)) > 0.1

    assert "grid bounds: dropped lat_bnds,lon_bnds and the bounds attribute of lat and lon" in recipe
    assert recipe.index("grid bounds:") < recipe.index("monthly:")
    assert "grid bounds: none in merged.nc" in reference_recipe
    assert "grid bounds: kept (strip_bounds off)" in kept_recipe


@needs_cdo
def test_process_cli_keeps_grid_bounds_on_request(data_root: DataRoots, monkeypatch: pytest.MonkeyPatch,
                                                  offline_regions: Any) -> None:
    monkeypatch.setattr(cli, "DEFAULT_GRID_REF", data_root.raw / "missing.nc")
    raw_file(data_root, n_months=12, values=_lat_field)
    base = ["process", *roots_args(data_root), "-j", "1", "--regionmask-cache", str(data_root.raw / "c")]
    ann = processed_path(data_root, "tas", "ann", "g025", "CanESM5", BRCH, "r1i1p2f1", "member")
    assert cli.main([*base, "--keep-grid-bounds"]) == 0
    with xr.open_dataset(ann) as ds:
        assert "grid bounds: kept" in ds.attrs["processing"]
    assert cli.main([*base, "--overwrite"]) == 0
    with xr.open_dataset(ann) as ds:
        assert "grid bounds: dropped lat_bnds,lon_bnds" in ds.attrs["processing"]
