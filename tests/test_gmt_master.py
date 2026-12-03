"""Master GMST and land-only GMT table: chains, year axis, format, checks and agreement with load_run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from fastmip.esm.config import DataRoots
from fastmip.stage1 import gmt_master, inputs
from fastmip.stage1.inputs import CO2, SSP, Piece, RunSpec, regional_path

LAT = np.array([-75.0, -30.0, 30.0, 75.0])
LON = np.array([0.0, 90.0, 180.0, 270.0])


def land_mask(lat: xr.DataArray, lon: xr.DataArray) -> xr.DataArray:
    """Treat the two northern latitude bands as land."""
    land = xr.DataArray((lat.values > 0).astype(float)[:, None] * np.ones((lat.size, lon.size)),
                        coords={"lat": lat.values, "lon": lon.values}, dims=("lat", "lon"))
    return land * np.cos(np.deg2rad(land["lat"]))


def everywhere() -> xr.DataArray:
    return xr.DataArray(np.ones((4, 4)), coords={"lat": LAT, "lon": LON}, dims=("lat", "lon"))


def write_piece(roots: DataRoots, esm: str, experiment: str, variant: str, years: range, north: float, south: float,
                members: int = 1) -> None:
    """Write the g025 and AR6 ensemble-mean anomaly files of one piece."""
    field = np.array([south, south, north, north], dtype="float32")[None, :, None]
    data = np.broadcast_to(field, (len(years), 4, 4)).copy()
    coords = {"year": list(years), "lat": LAT, "lon": LON}
    ds = xr.Dataset({"tas": (("year", "lat", "lon"), data), "n_members": ("year", np.full(len(years), members, "int16"))},
                    coords=coords, attrs={"anomaly_baselines": f"r1{variant}: own control full-record mean (ESGF)"})
    path = regional_path(roots, "tas", esm, experiment, variant, "g025")
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)
    regional = xr.Dataset(
        {"tas": (("year", "region"), np.full((len(years), 2), north, "float32")), "n_members": ("year", np.full(len(years), members, "int16"))},
        coords={"year": list(years), "region": [0, 1], "abbrevs": ("region", ["A", "B"]), "names": ("region", ["a", "b"])})
    path = regional_path(roots, "tas", esm, experiment, variant, "AR6")
    path.parent.mkdir(parents=True, exist_ok=True)
    regional.to_netcdf(path)


def ssp_spec() -> RunSpec:
    return RunSpec("M", "ssp534-over", SSP, "i1p1f1", (Piece("historical", "i1p1f1"), Piece("ssp585", "i1p1f1")))


def flat10_spec() -> RunSpec:
    return RunSpec("M", "esm-flat10-cdr", CO2, "i1p1f1", (Piece("esm-flat10", "i1p1f1"),))


def write_ssp(roots: DataRoots, north: float = 0.6, south: float = 0.2) -> None:
    write_piece(roots, "M", "historical", "i1p1f1", range(1850, 1960), 0.0, 0.0, members=3)
    write_piece(roots, "M", "ssp585", "i1p1f1", range(1960, 1990), north, south)
    write_piece(roots, "M", "ssp534-over", "i1p1f1", range(1990, 2000), north, south)


def test_extra_runs_are_unique_and_outside_stage1() -> None:
    keys = [(s.esm, s.run) for s in inputs.RUNS + gmt_master.EXTRA_RUNS]
    assert len(set(keys)) == len(keys)
    assert all("_" not in s.esm for s in gmt_master.EXTRA_RUNS)


def test_flags_name_the_baseline_of_each_flat10_version() -> None:
    assert any("first 10 years of esm-flat10" in f for f in gmt_master._flags(RunSpec("UKESM1-2", "esm-flat10", CO2, "i1p1f2", ())))
    assert any("cross-version control" in f for f in gmt_master._flags(RunSpec("GISS-E2-1-obio12", "esm-flat10", CO2, "i1p1f1", ())))


def test_build_writes_the_phase2_layout_and_provenance(tmp_path: Path) -> None:
    roots = DataRoots.under(tmp_path)
    write_ssp(roots)
    write_piece(roots, "M", "esm-flat10", "i1p1f1", range(101, 201), 0.6, 0.2)
    write_piece(roots, "M", "esm-flat10-cdr", "i1p1f1", range(201, 251), 0.6, 0.2)
    path = gmt_master.build(roots, "test", [ssp_spec(), flat10_spec()], land_mask, log=lambda line: None)
    assert path == roots.processed / "fastmip3_gmt" / "climate_assessment_ESM_lowess21_vtest.csv"
    table = pd.read_csv(path)
    assert list(table.columns[:8]) == ["model", "scenario", "region", "variable", "unit", "ensemble_member",
                                       "climate_model", "calibration"]
    assert len(table) == 4 and set(table["unit"]) == {"K"} and set(table["calibration"]) == {"LOWESS-21"}
    ssp = table[table["scenario"] == "ssp534-over"]
    assert set(ssp["model"]) == {"REMIND-MAGPIE"} and set(ssp["region"]) == {"World", "World|Land"}
    assert set(table.loc[table["scenario"] == "esm-flat10-cdr", "model"]) == {"idealised"}
    land = ssp[ssp["variable"] == gmt_master.GMT_LAND].iloc[0]
    glob = ssp[ssp["variable"] == gmt_master.GMST].iloc[0]
    assert land["1995"] == pytest.approx(0.6, abs=1e-5)
    # cos weights: 30 degrees (0.866) dominate 75 degrees (0.259), symmetric in both hemispheres.
    assert glob["1995"] == pytest.approx(0.4, abs=1e-5)
    idealized = table[table["scenario"] == "esm-flat10-cdr"].iloc[0]
    assert pd.notna(idealized["1850"]) and "1849" not in table.columns  # model year 101 -> pseudo-calendar 1850
    record = json.loads(path.with_name(path.name + ".provenance.json").read_text())
    assert record["n_runs"] == 2 and record["n_rows"] == 4
    first = record["runs"][0]
    assert first["pieces"][0]["experiment"] == "historical" and first["pieces"][0]["file"].startswith("$PROCESSED_ROOT/")
    assert first["n_members"][0] == [1850, 1959, 3] and first["pieces"][0]["baselines"] == ["own control full-record mean (ESGF)"]
    assert record["runs"][1]["model_year_offset"] == 1749


def test_delivery_keeps_the_global_rows_and_labels_them_gsat(tmp_path: Path) -> None:
    roots = DataRoots.under(tmp_path)
    write_ssp(roots)
    master = gmt_master.build(roots, "test", [ssp_spec()], land_mask, log=lambda line: None)
    path = gmt_master.write_delivery(roots, "test")
    assert path.name == "FASTMIP_phase3_input_ESM_GSAT_lowess21_vtest.csv"
    source, table = pd.read_csv(master), pd.read_csv(path)
    assert list(table.columns) == list(source.columns) and len(table) == 1
    assert set(table["region"]) == {"World"} and set(table["variable"]) == {gmt_master.GSAT}
    assert table["1995"].iloc[0] == source.loc[source["region"] == "World", "1995"].iloc[0]
    record = json.loads(path.with_name(path.name + ".provenance.json").read_text())
    assert record["derived_from"] == master.name and record["n_rows"] == 1 and "GMT land-only" not in record["definitions"]
    assert not {"file", "sha256"} & set(record["runs"][0]["pieces"][0])


def test_lowess_runs_over_the_whole_chain(tmp_path: Path) -> None:
    roots = DataRoots.under(tmp_path)
    write_piece(roots, "M", "historical", "i1p1f1", range(1850, 1950), 0.0, 0.0)
    write_piece(roots, "M", "ssp119", "i1p1f1", range(1950, 2000), 1.2, 0.8)
    spec = RunSpec("M", "ssp119", SSP, "i1p1f1", (Piece("historical", "i1p1f1"),))
    land = everywhere()
    chain = gmt_master.join_chain(spec, [gmt_master.open_piece(roots, "M", p, land) for p in spec.pieces])
    table, _ = gmt_master.master_rows([chain])
    gmst = table[table["variable"] == gmt_master.GMST].iloc[0]
    assert 0.0 < gmst[1950] < 1.0  # the step at the join is smoothed across it
    assert gmst[1990] == pytest.approx(1.0, abs=1e-3)


def test_year_shift_lifts_a_restarted_piece_past_its_parent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(gmt_master.YEAR_SHIFTS, ("M", "1pctCO2-cdr", "i1p1f1"), 140)
    roots = DataRoots.under(tmp_path)
    write_piece(roots, "M", "1pctCO2", "i1p1f1", range(1, 151), 1.0, 1.0)
    write_piece(roots, "M", "1pctCO2-cdr", "i1p1f1", range(1, 201), 2.0, 2.0)
    spec = RunSpec("M", "1pctCO2-cdr", CO2, "i1p1f1", (Piece("1pctCO2", "i1p1f1"),))
    land = everywhere()
    chain = gmt_master.join_chain(spec, [gmt_master.open_piece(roots, "M", p, land) for p in spec.pieces])
    assert chain.years[0] == 1 and chain.years[-1] == 340 and chain.segments[0]["last"] == 140


def test_checks_stop_the_build_and_write_nothing(tmp_path: Path) -> None:
    roots = DataRoots.under(tmp_path)
    write_piece(roots, "M", "historical", "i1p1f1", range(1850, 1960), 1.0, 1.0)  # 1850-1900 mean of 1 K
    write_piece(roots, "M", "ssp119", "i1p1f1", range(1960, 2000), 1.0, 1.0)
    spec = RunSpec("M", "ssp119", SSP, "i1p1f1", (Piece("historical", "i1p1f1"),))
    with pytest.raises(gmt_master.MasterCheckError, match="1850-1900 GMST mean"):
        gmt_master.build(roots, "bad", [spec], land_mask, log=lambda line: None)
    assert not (roots.processed / "fastmip3_gmt").exists()


def test_a_chain_gap_stops_the_build(tmp_path: Path) -> None:
    roots = DataRoots.under(tmp_path)
    write_piece(roots, "M", "esm-flat10", "i1p1f1", range(1, 50), 0.5, 0.5)
    write_piece(roots, "M", "esm-flat10-cdr", "i1p1f1", range(60, 80), 0.5, 0.5)
    with pytest.raises(gmt_master.MasterCheckError, match="gives no years|has a gap"):
        gmt_master.build(roots, "bad", [flat10_spec()], land_mask, log=lambda line: None)


def test_land_check_flags_an_implausible_ratio(tmp_path: Path) -> None:
    roots = DataRoots.under(tmp_path)
    write_piece(roots, "M", "esm-flat10", "i1p1f1", range(1, 100), 6.0, -2.0)  # land warms far more than the globe
    write_piece(roots, "M", "esm-flat10-cdr", "i1p1f1", range(100, 150), 6.0, -2.0)
    with pytest.raises(gmt_master.MasterCheckError, match="land-to-global ratio"):
        gmt_master.build(roots, "bad", [flat10_spec()], land_mask, log=lambda line: None)


def test_unsmoothed_gmst_matches_load_run(tmp_path: Path) -> None:
    roots = DataRoots.under(tmp_path)
    write_ssp(roots)
    land = everywhere()
    chain = gmt_master.join_chain(ssp_spec(), [gmt_master.open_piece(roots, "M", p, land) for p in ssp_spec().pieces])
    run = inputs.load_run(roots, ssp_spec(), "tas", with_aod=False)
    assert chain.years.tolist() == run.years.tolist()
    assert chain.gmst == pytest.approx(run.G, abs=1e-6)
