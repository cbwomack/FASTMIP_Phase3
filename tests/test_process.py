"""Processing: complete years, annual means, regridding, output layout, ensembles and anomalies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import netCDF4
import numpy as np
import pytest
import xarray as xr

from conftest import BRANCH, needs_cdo, raw_file, regular_grid
from fastmip.esm import process
from fastmip.esm.cdo import griddes
from fastmip.esm.config import DataRoots
from fastmip.esm.naming import merged_native_path, processed_path

BRCH = "esm-1pct-brch-1000PgC"


@pytest.fixture
def grid(tmp_path: Path) -> Path:
    """Return the default g025 grid description."""
    return griddes(None, tmp_path / "g025.txt")


def test_year_ranges() -> None:
    assert process.year_ranges([1850, 1851, 1852, 1900, 1902, 1903]) == "1850/1852,1900,1902/1903"
    assert process.year_ranges([]) == ""


def test_complete_years_needs_twelve_months() -> None:
    steps = [1850] * 6 + [1851] * 12 + [1852] * 11
    assert process.complete_years(steps) == [1851]


def test_check_overlap(tmp_path: Path) -> None:
    a = tmp_path / "tas_Amon_M_e_r1i1p1f1_gn_185001-189912.nc"
    b = tmp_path / "tas_Amon_M_e_r1i1p1f1_gn_190001-194912.nc"
    c = tmp_path / "tas_Amon_M_e_r1i1p1f1_gn_189001-194912.nc"
    process.check_overlap([b, a])
    with pytest.raises(ValueError, match="Overlapping"):
        process.check_overlap([a, b, c])


def test_discover_filters(data_root: DataRoots) -> None:
    raw_file(data_root, n_months=12)
    raw_file(data_root, variable="pr", n_months=12)
    raw_file(data_root, model="ACCESS-ESM1-5", exp="piControl", member="r1i1p1f1", n_months=12)
    assert len(process.discover(data_root)) == 3
    assert list(process.discover(data_root, variables=["pr"])) == [("CanESM5", BRCH, "r1i1p2f1", "pr")]
    assert list(process.discover(data_root, models=["ACCESS-ESM1-5"], experiments=["piControl"])) == [
        ("ACCESS-ESM1-5", "piControl", "r1i1p1f1", "tas")]


def test_discover_skips_excluded_runs(data_root: DataRoots) -> None:
    raw_file(data_root, model="MPI-ESM1-2-LR", exp="historical", member="r1i2000p1f1", variable="od550aer",
             n_months=12)
    raw_file(data_root, model="MPI-ESM1-2-LR", exp="historical", member="r1i1p1f1", variable="od550aer",
             n_months=12)
    assert list(process.discover(data_root)) == [("MPI-ESM1-2-LR", "historical", "r1i1p1f1", "od550aer")]


def _run(root: Path, grid: Path, regions: Any, key: tuple[str, str, str, str], **kw: Any) -> str:
    files = process.discover(root)[key]
    return process.process_run(root, key, files, grid, regions=regions, **kw)


def _ann(root: Path, var: str, exp: str, label: str, kind: str = "member", spatial: str = "g025",
         anomaly: bool = False, model: str = "CanESM5") -> Path:
    return processed_path(root, var, "ann", spatial, model, exp, label, kind, anomaly)


@needs_cdo
def test_process_run_writes_local_layout_and_complete_years_only(data_root: DataRoots, grid: Path,
                                                                  tiny_regions: Any) -> None:
    # 30 months: 1850 and 1851 complete, 1852 half; each year has 12 equal months.
    raw_file(data_root, n_months=30, attrs=BRANCH, values=lambda i, la, lo: np.full(la.shape, 280.0 + i // 12))
    key = ("CanESM5", BRCH, "r1i1p2f1", "tas")
    status = _run(data_root, grid, tiny_regions, key)
    assert status == "ok mon ann 1850-1851"

    # The merged native file is temporary by default (decision of 2026-09-30).
    assert not merged_native_path(data_root, "CanESM5", BRCH, "r1i1p2f1", "tas").exists()
    mon = processed_path(data_root, "tas", "mon", "g025", "CanESM5", BRCH, "r1i1p2f1", "member")
    assert mon.exists() and mon.with_name(mon.name.replace("g025", "AR6")).parent.name == BRCH
    assert processed_path(data_root, "tas", "mon", "AR6", "CanESM5", BRCH, "r1i1p2f1", "member").exists()
    with netCDF4.Dataset(mon) as nc:
        assert len(nc["time"]) == 30 and nc["tas"].dimensions == ("time", "lat", "lon")

    ann = _ann(data_root, "tas", BRCH, "r1i1p2f1")
    with xr.open_dataset(ann) as ds:
        assert ds["tas"].dims == ("year", "lat", "lon") and ds.sizes == {"year": 2, "lat": 72, "lon": 144}
        assert ds["year"].values.tolist() == [1850, 1851]
        # The annual mean of 12 equal months equals that value.
        assert np.allclose(ds["tas"].sel(year=1850), 280.0, atol=1e-4)
        assert np.allclose(ds["tas"].sel(year=1851), 281.0, atol=1e-4)
        assert ds.attrs["title"] == f"Single member of tas for CanESM5 {BRCH} r1i1p2f1"
        assert ds.attrs["parent_experiment_id"] == "1pctCO2"
        assert ds.attrs["branch_time_in_parent"] == "22265.0"
        recipe = ds.attrs["processing"]
        assert recipe.startswith("Climate Data Operators version")
        assert "merged: cdo -s -O -f nc4 -z zip_4 mergetime " in recipe
        assert "_185001-185206.nc merged.nc" in recipe
        assert "monthly: cdo -s -O -remapcon2,g025.txt merged.nc mon.nc" in recipe
        assert "annual: cdo -s -O yearmonmean -selyear,1850/1851 mon.nc ann.nc" in recipe
        assert ds.attrs["source_files"].endswith("_185001-185206.nc")
    with xr.open_dataset(_ann(data_root, "tas", BRCH, "r1i1p2f1", spatial="AR6")) as ds:
        assert ds["tas"].dims == ("year", "region")


@needs_cdo
def test_recipe_rebuilds_the_merged_file_and_keep_merged_stores_it(data_root: DataRoots, grid: Path,
                                                                    tiny_regions: Any,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    raw_file(data_root, start=(1850, 1), n_months=12, values=280.0)
    raw_file(data_root, start=(1851, 1), n_months=12, values=290.0)
    key = ("CanESM5", BRCH, "r1i1p2f1", "tas")
    _run(data_root, grid, tiny_regions, key)
    with xr.open_dataset(_ann(data_root, "tas", BRCH, "r1i1p2f1")) as ds:
        merge_step = next(p for p in ds.attrs["processing"].split("; ") if p.startswith("merged: "))
    assert _run(data_root, grid, tiny_regions, key, keep_merged=True) == "ok merged"
    kept = merged_native_path(data_root, "CanESM5", BRCH, "r1i1p2f1", "tas")
    rebuilt = data_root.processed / "rebuilt.nc"
    import os
    import subprocess
    monkeypatch.setenv("RAW_ROOT", str(data_root.raw))  # the recipe names raw files as $RAW_ROOT/...
    command = os.path.expandvars(merge_step.removeprefix("merged: ").replace("merged.nc", str(rebuilt)))
    subprocess.run(command.split(), check=True)
    with xr.open_dataset(kept) as a, xr.open_dataset(rebuilt) as b:
        assert a["tas"].equals(b["tas"]) and a.sizes["time"] == 24
    assert _run(data_root, grid, tiny_regions, key, keep_merged=True) == "cached"


@needs_cdo
def test_untrusted_branch_attributes_are_replaced_by_a_note(data_root: DataRoots, grid: Path, tiny_regions: Any) -> None:
    """Regression: ACCESS-ESM1-5 flat10 files carry the branch attributes of esm-1pct-brch-2000PgC."""
    raw_file(data_root, model="ACCESS-ESM1-5", exp="esm-flat10-zec", member="r1i1p1f2", n_months=12,
             attrs={**BRANCH, "experiment_id": "esm-1pct-brch-2000PgC"})
    key = ("ACCESS-ESM1-5", "esm-flat10-zec", "r1i1p1f2", "tas")
    assert _run(data_root, grid, tiny_regions, key) == "ok mon ann 1850-1850"
    with xr.open_dataset(_ann(data_root, "tas", "esm-flat10-zec", "r1i1p1f2", model="ACCESS-ESM1-5")) as ds:
        assert "parent_experiment_id" not in ds.attrs
        assert "experiment_id=esm-1pct-brch-2000PgC" in ds.attrs["branch_attributes_note"]


@needs_cdo
def test_partial_first_year_is_dropped(data_root: DataRoots, grid: Path, tiny_regions: Any) -> None:
    raw_file(data_root, start=(1850, 7), n_months=30)
    status = _run(data_root, grid, tiny_regions, ("CanESM5", BRCH, "r1i1p2f1", "tas"))
    assert status == "ok mon ann 1851-1852"


@needs_cdo
@pytest.mark.parametrize("remap", ["remapcon", "remapcon2"])
def test_regridding_preserves_area_weighted_global_mean(data_root: DataRoots, grid: Path, tiny_regions: Any,
                                                        remap: str) -> None:
    nlat, nlon = 25, 50  # 7.2 degree cells, not aligned with the 2.5 degree target

    def field(i: int, la: np.ndarray, lo: np.ndarray) -> np.ndarray:
        return 250.0 + 40.0 * np.cos(np.deg2rad(la)) + 5.0 * np.sin(np.deg2rad(2 * lo)) + i % 12

    raw_file(data_root, n_months=12, nlat=nlat, nlon=nlon, values=field)
    _run(data_root, grid, tiny_regions, ("CanESM5", BRCH, "r1i1p2f1", "tas"), remap=remap)

    def exact_mean(values: np.ndarray, lat: np.ndarray) -> float:
        d = (lat[1] - lat[0]) / 2
        w = np.sin(np.deg2rad(lat + d)) - np.sin(np.deg2rad(lat - d))
        return float((values * w[:, None]).sum() / (w.sum() * values.shape[1]))

    lat, lon = regular_grid(nlat, nlon)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    days = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])  # yearmonmean weights, 365_day
    source = np.average([exact_mean(field(i, la, lo), lat) for i in range(12)], weights=days)
    with xr.open_dataset(_ann(data_root, "tas", BRCH, "r1i1p2f1")) as ds:
        target = exact_mean(ds["tas"].values[0].astype("float64"), ds["lat"].values)
    assert abs(target - source) < 1e-3


@needs_cdo
def test_several_raw_files_merge_in_time(data_root: DataRoots, grid: Path, tiny_regions: Any) -> None:
    raw_file(data_root, start=(1850, 1), n_months=12, values=280.0)
    raw_file(data_root, start=(1851, 1), n_months=12, values=290.0)
    assert _run(data_root, grid, tiny_regions, ("CanESM5", BRCH, "r1i1p2f1", "tas")) == "ok mon ann 1850-1851"
    with xr.open_dataset(_ann(data_root, "tas", BRCH, "r1i1p2f1")) as ds:
        assert np.allclose(ds["tas"].mean(("lat", "lon")).values, [280.0, 290.0], atol=1e-4)


@needs_cdo
def test_overlapping_raw_files_fail_with_clear_message(data_root: DataRoots, grid: Path, tiny_regions: Any) -> None:
    """Regression: overlapping files made `cdo mergetime` fail without saying why."""
    raw_file(data_root, start=(1850, 1), n_months=24)
    raw_file(data_root, start=(1851, 1), n_months=12)
    results = process.process_all(data_root, process.discover(data_root), grid, regions=tiny_regions,
                                  log=lambda s: None)
    (status,) = results.values()
    assert status.startswith("FAILED ValueError: Overlapping input files")


@needs_cdo
def test_files_from_other_producers_are_never_replaced(data_root: DataRoots, grid: Path, tiny_regions: Any) -> None:
    """Regression: --overwrite replaced the cmip6-ng-derived files of the MESMER-O preprocessing."""
    raw_file(data_root, n_months=12)
    key = ("CanESM5", BRCH, "r1i1p2f1", "tas")
    foreign = {}
    for spatial in ("g025", "AR6"):
        p = _ann(data_root, "tas", BRCH, "r1i1p2f1", spatial=spatial)
        p.parent.mkdir(parents=True)
        xr.Dataset(attrs={"history": "2026-09-29: experiments/preprocess_ensemble_means.py"}).to_netcdf(p)
        foreign[spatial] = p.read_bytes()
    assert _run(data_root, grid, tiny_regions, key) == "ok mon ann exists (kept)"
    assert _run(data_root, grid, tiny_regions, key) == "cached"
    assert _run(data_root, grid, tiny_regions, key, overwrite=True) == "ok mon ann exists (kept)"
    for spatial, body in foreign.items():
        assert _ann(data_root, "tas", BRCH, "r1i1p2f1", spatial=spatial).read_bytes() == body


@needs_cdo
def test_overwrite_replaces_own_files_only(data_root: DataRoots, grid: Path, tiny_regions: Any) -> None:
    raw_file(data_root, n_months=12)
    key = ("CanESM5", BRCH, "r1i1p2f1", "tas")
    assert _run(data_root, grid, tiny_regions, key) == "ok mon ann 1850-1850"
    ann = _ann(data_root, "tas", BRCH, "r1i1p2f1")
    before = ann.stat().st_mtime_ns
    assert _run(data_root, grid, tiny_regions, key) == "cached"
    assert _run(data_root, grid, tiny_regions, key, overwrite=True) == "ok mon ann 1850-1850"
    assert ann.stat().st_mtime_ns > before


@needs_cdo
def test_process_all_ensembles_and_tas_only_anomalies(data_root: DataRoots, grid: Path, tiny_regions: Any) -> None:
    for var in ("tas", "pr"):
        raw_file(data_root, exp="piControl", variable=var, n_months=24, values=280.0)
        raw_file(data_root, exp="esm-piControl", variable=var, n_months=24, values=279.0)
        raw_file(data_root, exp="1pctCO2", member="r1i1p2f1", variable=var, n_months=24, values=281.0)
        raw_file(data_root, exp="1pctCO2", member="r2i1p2f1", variable=var, n_months=24, values=283.0)
        raw_file(data_root, exp=BRCH, member="r1i1p2f1", variable=var, n_months=24, values=282.0, attrs=BRANCH)
    raw_file(data_root, exp="ssp534-over", member="r1i1p1f1", variable="od550aer", n_months=12, values=0.1)
    logs: list[str] = []
    results = process.process_all(data_root, process.discover(data_root), grid, regions=tiny_regions,
                                  log=logs.append)
    assert all(s.startswith("ok") for s in results.values()), results

    def mean(path: Path, var: str = "tas") -> float:
        with xr.open_dataset(path) as ds:
            return float(ds[var].mean())

    ens = _ann(data_root, "tas", "1pctCO2", "i1p2f1", "ensmean")
    assert mean(ens) == pytest.approx(282.0, abs=1e-4)
    with xr.open_dataset(ens) as ds:
        assert ds.attrs["members"] == "r1i1p2f1,r2i1p2f1" and ds["n_members"].values.tolist() == [2, 2]
    with xr.open_dataset(_ann(data_root, "tas", BRCH, "i1p2f1", "ensmean")) as ds:
        assert ds.attrs["branch_info"].startswith("r1i1p2f1: 1pctCO2 r1i1p2f1 at 22265.0")
    assert not _ann(data_root, "tas", "piControl", "i1p2f1", "ensmean").exists()
    assert _ann(data_root, "pr", "1pctCO2", "i1p2f1", "ensmean").exists()
    assert _ann(data_root, "od550aer", "ssp534-over", "i1p1f1", "ensmean").exists()

    # tas anomalies: idealized runs minus the piControl mean of the same variant.
    assert mean(_ann(data_root, "tas", "1pctCO2", "r1i1p2f1", anomaly=True)) == pytest.approx(1.0, abs=1e-4)
    assert mean(_ann(data_root, "tas", "1pctCO2", "i1p2f1", "ensmean", anomaly=True)) == pytest.approx(2.0, abs=1e-4)
    # The emission-driven branch takes esm-piControl (279 K) as baseline.
    assert mean(_ann(data_root, "tas", BRCH, "r1i1p2f1", anomaly=True)) == pytest.approx(3.0, abs=1e-4)
    assert mean(_ann(data_root, "tas", "piControl", "r1i1p2f1", anomaly=True)) == pytest.approx(0.0, abs=1e-4)
    assert mean(_ann(data_root, "tas", "esm-piControl", "r1i1p2f1", anomaly=True)) == pytest.approx(0.0, abs=1e-4)
    assert not _ann(data_root, "tas", "esm-piControl", "i1p2f1", "ensmean").exists()
    assert _ann(data_root, "tas", "1pctCO2", "i1p2f1", "ensmean", "AR6", anomaly=True).exists()
    assert not _ann(data_root, "tas", "piControl", "i1p2f1", "ensmean", anomaly=True).exists()
    # pr and od550aer stay absolute.
    anom_vars = {p.parts[-5] for p in (data_root.processed / "ESM_anom").rglob("*.nc")}
    assert anom_vars == {"tas"}


@needs_cdo
def test_short_reference_period_skips_only_that_run(data_root: DataRoots, grid: Path, tiny_regions: Any) -> None:
    """A historical file without all of 1850-1900 logs a skip; the other anomaly files still appear."""
    raw_file(data_root, exp="historical", member="r1i1p1f1", n_months=24, values=284.0)
    raw_file(data_root, exp="ssp119", member="r1i1p1f1", n_months=24, values=286.0)
    raw_file(data_root, exp="piControl", member="r1i1p1f1", n_months=24, values=280.0)
    raw_file(data_root, exp="1pctCO2", member="r1i1p1f1", n_months=24, values=281.0)
    logs: list[str] = []
    process.process_all(data_root, process.discover(data_root), grid, regions=tiny_regions, log=logs.append)
    assert any("anomaly tas CanESM5 ssp119" in line and "skipped" in line and "of the 51 years" in line for line in logs)
    assert not _ann(data_root, "tas", "ssp119", "r1i1p1f1", anomaly=True).exists()
    assert _ann(data_root, "tas", "1pctCO2", "r1i1p1f1", anomaly=True).exists()


@needs_cdo
def test_import_annual_writes_member_ensemble_and_anomaly(data_root: DataRoots, grid: Path, tiny_regions: Any) -> None:
    """GISS and UKESM1.2 flat10 enter as annual-only files and need a control for the anomaly."""
    raw_file(data_root, model="M-X", exp="esm-piControl", member="r1i1p1f1", n_months=24, values=280.0)
    process.process_all(data_root, process.discover(data_root), grid, regions=tiny_regions, log=lambda line: None)
    rel = "_sources/flat10/M_X/Flat10/tas_Ayr.nc"
    path = data_root.raw / rel
    path.parent.mkdir(parents=True)
    lat, lon = regular_grid(4, 8)
    xr.Dataset({"tas": (("year", "lat", "lon"), np.full((3, 4, 8), 282.0, dtype="float32"))},
               coords={"year": [1850.0, 1851.0, 1852.0], "lat": lat, "lon": lon}).to_netcdf(path)
    rows = [{"source_id": "M-X", "experiment_id": "esm-flat10", "variant_label": "r1i1p1f1", "variable_id": "tas",
             "table_id": "Ayr", "dest": rel}]
    logs: list[str] = []
    written = process.import_annual(data_root, rows, grid, regions=tiny_regions, log=logs.append)
    assert len(written) == 2 and any("written from annual file (1850-1852)" in line for line in logs)
    ens = _ann(data_root, "tas", "esm-flat10", "i1p1f1", "ensmean", model="M-X", anomaly=True)
    with xr.open_dataset(ens) as ds:
        assert ds["year"].values.tolist() == [1850, 1851, 1852] and float(ds["tas"].mean()) == pytest.approx(2.0, abs=1e-4)
    assert not (data_root.raw / "M-X" / "esm-flat10").exists()


@needs_cdo
def test_files_from_outside_esgf_are_processed(data_root: DataRoots, grid: Path, tiny_regions: Any) -> None:
    """flat10MIP files placed in raw/ need no search or download step."""
    raw_file(data_root, model="UKESM1-0-LL", exp="esm-flat10", member="r1i1p1f2", n_months=12)
    logs: list[str] = []
    results = process.process_all(data_root, process.discover(data_root), grid, regions=tiny_regions,
                                  log=logs.append)
    assert list(results.values()) == ["ok mon ann 1850-1850"]
    assert _ann(data_root, "tas", "esm-flat10", "r1i1p1f2", model="UKESM1-0-LL").exists()
    # flat10 anomalies need esm-piControl; this tree has none, so they are skipped and logged.
    assert any("No esm-piControl i1p1f2 baseline" in line for line in logs)


def test_complete_runs_skip_partial_downloads(data_root: DataRoots) -> None:
    """A run with a missing file of its manifest is incomplete and does not enter the processing."""
    a = raw_file(data_root, exp="hist-GHG", member="r1i1p1f1", n_months=12)
    b = raw_file(data_root, exp="hist-GHG", member="r1i1p1f1", start=(1851, 1), n_months=12)
    c = raw_file(data_root, exp="hist-GHG", member="r2i1p1f1", n_months=12)

    def row(path: Path, member: str, size: int | None = None) -> dict[str, str]:
        return {"source_id": "CanESM5", "experiment_id": "hist-GHG", "variant_label": member, "variable_id": "tas",
                "title": path.name, "size": str(size if size is not None else path.stat().st_size), "dest": "",
                "urls": "", "checksum": "", "checksum_type": ""}

    missing = c.with_name(c.name.replace("185001-185012", "185101-185112"))
    rows = [row(a, "r1i1p1f1"), row(b, "r1i1p1f1"), row(c, "r2i1p1f1"), row(missing, "r2i1p1f1", 1000)]
    complete, partial = process.complete_runs(data_root, rows)
    assert complete == {("CanESM5", "hist-GHG", "r1i1p1f1", "tas")}
    assert partial == {("CanESM5", "hist-GHG", "r2i1p1f1", "tas")}
    assert list(process.discover(data_root, only=complete)) == [("CanESM5", "hist-GHG", "r1i1p1f1", "tas")]
