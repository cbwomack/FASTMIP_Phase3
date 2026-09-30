"""Local-convention output: format, ensemble means, AR6 means and anomaly baselines."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cftime
import netCDF4
import numpy as np
import pytest
import xarray as xr

from conftest import regular_grid
from fastmip_esm import config, ensemble
from fastmip_esm.naming import processed_path


def annual_cf_file(path: Path, years: range, value: float | np.ndarray, variable: str = "tas") -> Path:
    """Write an annual file with a CF time axis, as CDO writes it."""
    lat, lon = regular_grid(4, 8)
    time = [cftime.DatetimeNoLeap(y, 7, 2) for y in years]
    data = np.broadcast_to(np.asarray(value, dtype="float32"), (len(years), 4, 8)).copy()
    da = xr.DataArray(data, dims=("time", "lat", "lon"),
                      coords={"time": time, "lat": lat, "lon": lon, "height": 2.0},
                      attrs={"standard_name": "air_temperature", "long_name": "Near-Surface Air Temperature",
                             "units": "K"})
    path.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset({variable: da}).to_netcdf(path, encoding={"time": {"units": "days since 1850-01-01"}})
    return path


def member_group(paths: tuple[Path, ...], members: tuple[str, ...], scenario: str = "1pctCO2",
                 per_member: bool = False, label: str = "i1p1f1") -> ensemble.Group:
    return ensemble.Group(variable="tas", model="CanESM5", scenario=scenario, label=label, paths=paths,
                          members=members, per_member=per_member, archives=("ESGF",) * len(paths),
                          source_archive="ESGF: /data/raw")


def processed_member(root: Path, scenario: str, member: str, years: range, value: float) -> Path:
    """Write an annual g025-style member file into processed/ESM."""
    src = annual_cf_file(root / "tmp" / f"{scenario}_{member}.nc", years, value)
    ds = ensemble.ensemble_mean(member_group((src,), (member,), scenario, True, member))
    path = processed_path(root, "tas", "ann", "g025", "CanESM5", scenario, member, "member")
    ensemble.write(ds, path, "tas")
    return path


def test_ensemble_mean_takes_union_of_years_and_counts_members(tmp_path: Path) -> None:
    a = annual_cf_file(tmp_path / "a.nc", range(1850, 1853), 1.0)
    b = annual_cf_file(tmp_path / "b.nc", range(1850, 1852), 3.0)
    ds = ensemble.ensemble_mean(member_group((a, b), ("r1i1p1f1", "r2i1p1f1")))
    assert ds["year"].values.tolist() == [1850, 1851, 1852]
    assert ds["n_members"].values.tolist() == [2, 2, 1]
    assert np.allclose(ds["tas"].sel(year=1850), 2.0) and np.allclose(ds["tas"].sel(year=1852), 1.0)
    assert ds.attrs["title"] == "Ensemble mean of tas for CanESM5 1pctCO2 i1p1f1"
    assert ds.attrs["members"] == "r1i1p1f1,r2i1p1f1"
    assert ds.attrs["variant"] == "i1p1f1"
    assert ds.attrs["member_archives"] == "r1i1p1f1:ESGF,r2i1p1f1:ESGF"


def test_written_file_matches_local_format(tmp_path: Path) -> None:
    """The dimensions, dtypes and attributes of processed/ESM files (see PROGRESS.md)."""
    src = annual_cf_file(tmp_path / "a.nc", range(1850, 1853), 280.0)
    group = member_group((src,), ("r1i1p1f1",), "piControl", True, "r1i1p1f1")
    path = tmp_path / "out.nc"
    ensemble.write(ensemble.ensemble_mean(group), path, "tas")
    with netCDF4.Dataset(path) as nc:
        assert list(nc.dimensions) == ["lon", "lat", "year"] or set(nc.dimensions) == {"lon", "lat", "year"}
        assert nc["tas"].dimensions == ("year", "lat", "lon")
        assert nc["tas"].dtype == np.float32 and nc["tas"].filters()["zlib"]
        assert np.isnan(nc["tas"].getncattr("_FillValue"))
        assert nc["year"].dtype == np.int64 and nc["year"].ncattrs() == []
        assert nc["lat"].dtype == np.float64 and np.isnan(nc["lat"].getncattr("_FillValue"))
        assert nc["n_members"].dtype == np.int16 and nc["n_members"].dimensions == ("year",)
        assert nc["n_members"].long_name == "number of ensemble members present in this year"
        assert "height" not in nc.variables
        assert nc.title == "Single member of tas for CanESM5 piControl r1i1p1f1"
        for key in ("source_id", "experiment_id", "variant", "members", "source_files", "source_archive",
                    "member_archives", "citation", "history"):
            assert key in nc.ncattrs()


def test_open_annual_reads_both_time_and_year_files(tmp_path: Path) -> None:
    src = annual_cf_file(tmp_path / "a.nc", range(1900, 1903), 5.0)
    out = tmp_path / "local.nc"
    ensemble.write(ensemble.ensemble_mean(member_group((src,), ("r1i1p1f1",), per_member=True,
                                                       label="r1i1p1f1")), out, "tas")
    for path in (src, out):
        da = ensemble.open_annual(path, "tas")
        assert da.dims == ("year", "lat", "lon") and da.year.values.tolist() == [1900, 1901, 1902]


def test_ar6_mean_of_constant_field_is_constant(tmp_path: Path, tiny_regions: Any) -> None:
    lat, lon = regular_grid(4, 8)
    field = np.where(lon[None, :] < 180, 1.0, 3.0) * np.ones((4, 1))
    src = annual_cf_file(tmp_path / "a.nc", range(1850, 1852), field)
    ds = ensemble.ensemble_mean(member_group((src,), ("r1i1p1f1",), per_member=True, label="r1i1p1f1"))
    out = ensemble.ar6_mean(ds, "tas", tiny_regions)
    assert out["tas"].dims == ("year", "region")
    assert out["abbrevs"].values.tolist() == ["W", "E"]
    assert np.allclose(out["tas"].sel(year=1850).values, [1.0, 3.0])
    assert out.attrs["regions"] == "test regions"
    assert out.attrs["region_weighting"] == "fractional overlap (mask_3D_frac_approx) x cos(lat)"


def test_monthly_member_keeps_cf_time(tmp_path: Path, tiny_regions: Any) -> None:
    from conftest import write_cmip_file

    src = write_cmip_file(tmp_path / "m.nc", n_months=14, nlat=4, nlon=8)
    group = member_group((src,), ("r1i1p1f1",), per_member=True, label="r1i1p1f1")
    ds, enc = ensemble.monthly_member(group)
    assert enc == {"units": "days since 1850-01-01", "calendar": "365_day"}
    out = tmp_path / "out.nc"
    ensemble.write(ds, out, "tas", enc)
    ensemble.write(ensemble.ar6_mean(ds, "tas", tiny_regions), tmp_path / "ar6.nc", "tas", enc)
    with netCDF4.Dataset(out) as nc:
        assert nc["tas"].dimensions == ("time", "lat", "lon")
        assert nc["time"].units == "days since 1850-01-01" and nc["time"].calendar == "365_day"
        assert "time_bnds" not in nc.variables
        # Regression: time:bounds and tas:coordinates pointed to dropped variables.
        assert "bounds" not in nc["time"].ncattrs()
        assert "coordinates" not in nc["tas"].ncattrs() and "height" not in nc.variables
        assert nc["n_members"][:].tolist() == [1] * 14
    with netCDF4.Dataset(tmp_path / "ar6.nc") as nc:
        assert nc["tas"].dimensions == ("time", "region")
    with pytest.raises(ValueError):
        ensemble.monthly_member(member_group((src, src), ("r1i1p1f1", "r2i1p1f1")))


def test_baseline_rules(tmp_path: Path) -> None:
    root = tmp_path
    ctl_p1 = processed_member(root, "piControl", "r1i1p1f1", range(5000, 5010), 280.0)
    ctl_p2 = processed_member(root, "piControl", "r1i1p2f1", range(5000, 5010), 270.0)
    esm_p2 = processed_member(root, "esm-piControl", "r1i1p2f1", range(5000, 5010), 271.0)
    hist = processed_member(root, "historical", "r1i1p1f1", range(1850, 1901), 285.0)

    # Emission-driven runs take esm-piControl (decision 2026-09-30); concentration-driven runs piControl.
    b = ensemble.baseline_for(root, "tas", "CanESM5", "esm-1pct-brch-1000PgC", "r2i1p2f1")
    assert b.paths == (esm_p2,) and b.period is None and b.kind == "esm-piControl variant mean"
    assert b.description == "esm-piControl i1p2f1 full-record mean of 1 members (ESGF)"
    assert ensemble.baseline_for(root, "tas", "CanESM5", "esm-1pctCO2", "r1i1p2f1").paths == (esm_p2,)
    assert ensemble.baseline_for(root, "tas", "CanESM5", "1pctCO2", "r1i1p1f1").paths == (ctl_p1,)
    assert ensemble.baseline_for(root, "tas", "CanESM5", "1pctCO2", "r1i1p2f1").paths == (ctl_p2,)
    own = ensemble.baseline_for(root, "tas", "CanESM5", "piControl", "r1i1p1f1")
    assert own.paths == (ctl_p1,) and own.description == "own piControl full-record mean (ESGF)"
    own_esm = ensemble.baseline_for(root, "tas", "CanESM5", "esm-piControl", "r1i1p2f1")
    assert own_esm.paths == (esm_p2,) and own_esm.kind == "own esm-piControl"
    with pytest.raises(ValueError, match="No esm-piControl i1p1f1"):
        ensemble.baseline_for(root, "tas", "CanESM5", "esm-1pct-brch-1000PgC", "r1i1p1f1")
    h = ensemble.baseline_for(root, "tas", "CanESM5", "ssp534-over", "r1i1p1f1")
    assert h.paths == (hist,) and h.period == config.REFERENCE_PERIOD and h.kind == "own historical"
    fallback = ensemble.baseline_for(root, "tas", "CanESM5", "ssp119", "r5i1p1f1")
    assert fallback.kind == "historical variant mean"
    with pytest.raises(ValueError, match="No historical i1p2f1"):
        ensemble.baseline_for(root, "tas", "CanESM5", "ssp119", "r1i1p2f1")
    with pytest.raises(ValueError, match="No piControl i1p3f1"):
        ensemble.baseline_for(root, "tas", "CanESM5", "1pctCO2", "r1i1p3f1")
    # flat10 (CMIP7 names) is emission-driven: esm-piControl (decision 2026-09-30).
    assert ensemble.baseline_for(root, "tas", "CanESM5", "esm-flat10-zec", "r1i1p2f1").paths == (esm_p2,)
    with pytest.raises(ValueError, match="No anomaly rule"):
        ensemble.baseline_for(root, "tas", "CanESM5", "amip", "r1i1p1f1")


def test_multi_member_control_baseline_is_length_weighted(tmp_path: Path) -> None:
    """Decision 2026-09-30: MPI-ESM1-2-LR piControl r1 (1000 years) and r2 (100 years) weigh by length."""
    root = tmp_path
    processed_member(root, "piControl", "r1i1p1f1", range(1850, 1880), 280.0)  # 30 years
    processed_member(root, "piControl", "r2i1p1f1", range(1900, 1910), 284.0)  # 10 years
    b = ensemble.baseline_for(root, "tas", "CanESM5", "1pctCO2", "r1i1p1f1")
    assert b.description == "piControl i1p1f1 full-record mean of 2 members, length-weighted (ESGF)"
    assert np.allclose(ensemble.baseline_field(b, "tas").values, 281.0)  # (30*280 + 10*284) / 40


def test_anomaly_subtracts_baseline_and_records_it(tmp_path: Path) -> None:
    root = tmp_path
    processed_member(root, "esm-piControl", "r1i1p2f1", range(5000, 5010), 280.0)
    run = processed_member(root, "esm-1pct-brch-1000PgC", "r1i1p2f1", range(1911, 1915), 282.5)
    group = ensemble.with_baselines(member_group((run,), ("r1i1p2f1",), "esm-1pct-brch-1000PgC",
                                                 label="i1p2f1"), root)
    ds = ensemble.ensemble_mean(group, anomaly=True)
    assert np.allclose(ds["tas"].values, 2.5)
    assert ds["tas"].attrs["long_name"] == "Near-Surface Air Temperature anomaly"
    assert ds.attrs["title"] == "Ensemble mean of tas anomaly for CanESM5 esm-1pct-brch-1000PgC i1p2f1"
    assert ds.attrs["anomaly_baselines"] == \
        "r1i1p2f1: esm-piControl i1p2f1 full-record mean of 1 members (ESGF)"
    member = ensemble.per_member_groups(group)[0]
    assert member.per_member and member.label == "r1i1p2f1" and member.baselines == group.baselines


def test_time_mean_requires_full_reference_period(tmp_path: Path) -> None:
    short = processed_member(tmp_path, "historical", "r1i1p1f1", range(1860, 1901), 285.0)
    with pytest.raises(ValueError, match="covers 41 of the 51 years"):
        ensemble.time_mean(short, "tas", (1850, 1900))


def test_archive_label(tmp_path: Path) -> None:
    ours = processed_member(tmp_path, "piControl", "r1i1p1f1", range(1, 3), 1.0)
    assert ensemble.archive_label(ours) == "ESGF"
    ds = xr.open_dataset(ours).load()
    ds.attrs["source_files"] = "/net/ch4/data/cmip6-Next_Generation/tas/ann/g025/x.nc"
    theirs = tmp_path / "theirs.nc"
    ds.to_netcdf(theirs)
    assert ensemble.archive_label(theirs) == "cmip6-ng"


def test_same_variant_sorts_realizations_numerically() -> None:
    assert ensemble.same_variant(["r10i1p1f1", "r2i1p1f1", "r1i1p2f1"]) == {
        "i1p1f1": ["r2i1p1f1", "r10i1p1f1"], "i1p2f1": ["r1i1p2f1"]}


def test_idealized_baseline_falls_back_to_other_forcing_index(tmp_path: Path) -> None:
    """ACCESS-ESM1-5 flat10 runs are f2/f3; its esm-piControl exists as f1 only."""
    ctl = processed_member(tmp_path, "esm-piControl", "r1i1p1f1", range(101, 111), 280.0)
    b = ensemble.baseline_for(tmp_path, "tas", "CanESM5", "esm-flat10-cdr", "r1i1p1f3")
    assert b.paths == (ctl,)
    assert b.description == ("esm-piControl i1p1f1 full-record mean of 1 members, "
                             "forcing index differs from i1p1f3 (ESGF)")
    with pytest.raises(ValueError, match="No esm-piControl i1p2f1"):
        ensemble.baseline_for(tmp_path, "tas", "CanESM5", "esm-flat10", "r1i1p2f1")
