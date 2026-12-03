"""Tests of the Stage 1 run table, history chains and inventory (synthetic trees, offline)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import pandas as pd
import xarray as xr

from fastmip.esm.config import DataRoots
from fastmip.esm.naming import processed_path
from fastmip.stage1 import inputs
from fastmip.stage1.inputs import Piece, PieceStatus, RunSpec


def write_ensmean(roots: DataRoots, variable: str, model: str, experiment: str, variant: str,
                  years: range, n: int = 3, spatials: tuple[str, ...] = (inputs.REGION_SPATIAL, "g025")) -> None:
    """Write tiny annual ensemble-mean files in the processed layout."""
    members = " ".join(f"r{i + 1}{variant}" for i in range(n))
    for spatial in spatials:
        path = processed_path(roots, variable, "ann", spatial, model, experiment, variant, "ensmean",
                              anomaly=variable == "tas")
        path.parent.mkdir(parents=True, exist_ok=True)
        ds = xr.Dataset({variable: (("year", "region"), np.zeros((len(years), 2), "f4")),
                         "n_members": ("year", np.full(len(years), n, "i2"))},
                        coords={"year": list(years)}, attrs={"members": members})
        ds.to_netcdf(path)


def write_control(roots: DataRoots, variable: str, model: str, control: str, member: str, n_years: int) -> None:
    """Write one control member file in the processed layout."""
    path = processed_path(roots, variable, "ann", inputs.REGION_SPATIAL, model, control, member, "member", anomaly=variable == "tas")
    path.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset({variable: (("year", "region"), np.zeros((n_years, 2), "f4"))},
               coords={"year": np.arange(n_years)}).to_netcdf(path)


def write_cmip6ng(root: Path, variable: str, model: str, experiment: str, member: str, years: range) -> None:
    """Write one cmip6-ng style annual g025 member file with a CF time axis."""
    folder = root / variable / "ann" / "g025"
    folder.mkdir(parents=True, exist_ok=True)
    time = pd.date_range(f"{years[0]}-07-01", periods=len(years), freq="12MS")
    xr.Dataset({variable: (("time",), np.zeros(len(years)))}, coords={"time": time}).to_netcdf(
        folder / f"{variable}_ann_{model}_{experiment}_{member}_g025.nc")


OVERSHOOT = RunSpec("M", "ssp534-over", inputs.SSP, "i1p1f1",
                    (Piece("historical", "i1p1f1"), Piece("ssp585", "i1p1f1")))


def test_chain_years_take_parent_years_before_next_piece() -> None:
    statuses = [PieceStatus("processed", 1850, 2014), PieceStatus("processed", 2015, 2100),
                PieceStatus("processed", 2040, 2300)]
    assert inputs.chain_years(statuses) == [(1850, 2014), (2015, 2039), (2040, 2300)]


def test_chain_years_unknown_after_missing_piece() -> None:
    statuses = [PieceStatus("processed", 1, 300), PieceStatus("missing")]
    assert inputs.chain_years(statuses) == [(1, None), (None, None)]


def test_check_chain_flags_short_parent() -> None:
    statuses = [PieceStatus("processed", 1850, 2014), PieceStatus("processed", 2015, 2030),
                PieceStatus("processed", 2040, 2300)]
    problems = inputs.check_chain(OVERSHOOT, statuses)
    assert problems == ["ssp585 holds 2015-2030, the chain needs 2015-2039"]


def test_check_chain_needs_preindustrial_start() -> None:
    spec = RunSpec("M", "ssp534-over", inputs.SSP, "i1p1f1", (Piece("ssp585", "i1p1f1"),))
    statuses = [PieceStatus("processed", 2015, 2039), PieceStatus("processed", 2040, 2100)]
    assert inputs.check_chain(spec, statuses) == ["ssp585 does not start at preindustrial"]
    late = [PieceStatus("processed", 1851, 2014), PieceStatus("processed", 2015, 2039),
            PieceStatus("processed", 2040, 2100)]
    assert inputs.check_chain(OVERSHOOT, late) == ["historical starts in 1851, not 1850"]


def test_locate_prefers_processed_then_cmip6ng(tmp_path: Path) -> None:
    roots, ng = DataRoots.under(tmp_path), tmp_path / "ng"
    write_ensmean(roots, "tas", "M", "historical", "i1p1f1", range(1850, 2015), n=4)
    for r in (2, 10, 1):
        write_cmip6ng(ng, "tas", "M", "ssp585", f"r{r}i1p1f1", range(2015, 2101))
    hist = inputs.locate(roots, ng, "tas", "M", Piece("historical", "i1p1f1"))
    assert (hist.source, hist.first, hist.last, hist.members_max) == ("processed", 1850, 2014, 4)
    ssp = inputs.locate(roots, ng, "tas", "M", Piece("ssp585", "i1p1f1"))
    assert (ssp.source, ssp.first, ssp.last) == ("cmip6-ng", 2015, 2100)
    assert ssp.members == ["r1i1p1f1", "r2i1p1f1", "r10i1p1f1"]
    assert inputs.locate(roots, ng, "tas", "M", Piece("ssp534-over", "i1p1f1")).source == "missing"


def test_locate_tas_needs_global_file(tmp_path: Path) -> None:
    roots = DataRoots.under(tmp_path)
    write_ensmean(roots, "tas", "M", "historical", "i1p1f1", range(1850, 2015), spatials=(inputs.REGION_SPATIAL,))
    status = inputs.locate(roots, tmp_path / "ng", "tas", "M", Piece("historical", "i1p1f1"))
    assert (status.source, status.detail) == ("missing", "no g025 file")


def test_control_members_fall_back_to_other_forcing(tmp_path: Path) -> None:
    roots = DataRoots.under(tmp_path)
    write_control(roots, "tas", "M", "esm-piControl", "r1i1p1f1", 50)
    write_control(roots, "tas", "M", "esm-piControl", "r1i1p2f1", 30)
    members, years, note = inputs.control_members(roots, "tas", "M", "esm-piControl", "i1p1f2")
    assert (members, years, note) == (["r1i1p1f1"], 50, "forcing index differs from i1p1f2")
    assert inputs.control_members(roots, "tas", "M", "esm-piControl", "i1p2f1")[:2] == (["r1i1p2f1"], 30)


def test_inventory_row_complete_and_aod_only_for_ssp(tmp_path: Path) -> None:
    roots = DataRoots.under(tmp_path)
    for variable in ("tas", "pr", "od550aer"):
        write_ensmean(roots, variable, "M", "historical", "i1p1f1", range(1850, 2015))
        write_ensmean(roots, variable, "M", "ssp585", "i1p1f1", range(2015, 2101))
        write_ensmean(roots, variable, "M", "ssp534-over", "i1p1f1", range(2040, 2301), n=1)
    for variable in ("tas", "pr"):
        write_control(roots, variable, "M", "piControl", "r1i1p1f1", 500)
    co2 = RunSpec("M", "esm-flat10-zec", inputs.CO2, "i1p1f1", (Piece("esm-flat10", "i1p1f1"),))
    table, pieces = inputs.inventory(roots, tmp_path / "ng", [OVERSHOOT, co2])
    over = table[table.run == "ssp534-over"].set_index("variable")
    assert list(over.index) == ["tas", "pr", "od550aer"]
    assert set(over.history_complete) == {"yes"}
    assert over.loc["tas", "members"] == 1 and over.loc["tas", "control_years"] == 500
    assert pieces[(pieces.run == "ssp534-over") & (pieces.variable == "tas")].years_used.tolist() == [
        "1850-2014", "2015-2039", "2040-2300"]
    flat = table[table.run == "esm-flat10-zec"]
    assert list(flat.variable) == ["tas", "pr"]
    assert set(flat.history_complete) == {"no"}
    assert flat.iloc[0].control == "esm-piControl"


def test_esm_flat10_is_its_own_preindustrial_chain(tmp_path: Path) -> None:
    """esm-flat10 has no parent piece; its chain starts at preindustrial and is complete."""
    spec = inputs.find_run("MPI-ESM1-2-LR", "esm-flat10")
    assert spec.parents == () and spec.variables == ("tas", "pr")
    assert inputs.find_run("MPI-ESM1-2-LR", "esm-flat10-zec").parents == (Piece("esm-flat10", "i1p1f1"),)
    roots = DataRoots.under(tmp_path)
    for variable in ("tas", "pr"):
        write_ensmean(roots, variable, "M", "esm-flat10", "i1p1f1", range(1, 302), n=1)
        write_control(roots, variable, "M", "esm-piControl", "r1i1p1f1", 500)
    row, pieces = inputs.run_inventory(roots, tmp_path / "ng", RunSpec("M", "esm-flat10", inputs.CO2, "i1p1f1", ()), "tas")
    assert row["history_complete"] == "yes" and row["years"] == "1-301" and len(pieces) == 1


def test_has_aod_needs_every_piece_and_ssp(tmp_path: Path) -> None:
    roots = DataRoots.under(tmp_path)
    write_ensmean(roots, "od550aer", "M", "historical", "i1p1f1", range(1850, 2015))
    write_ensmean(roots, "od550aer", "M", "ssp585", "i1p1f1", range(2015, 2101))
    assert not inputs.has_aod(roots, OVERSHOOT)  # ssp534-over od550aer missing (as MIROC6)
    write_ensmean(roots, "od550aer", "M", "ssp534-over", "i1p1f1", range(2040, 2301), spatials=(inputs.REGION_SPATIAL,))
    assert not inputs.has_aod(roots, OVERSHOOT)  # no g025 file for the global mean
    write_ensmean(roots, "od550aer", "M", "ssp534-over", "i1p1f1", range(2040, 2301))
    assert inputs.has_aod(roots, OVERSHOOT)
    co2 = RunSpec("M", "ssp534-over", inputs.CO2, "i1p1f1", OVERSHOOT.parents)
    assert not inputs.has_aod(roots, co2)


def write_series(roots: DataRoots, variable: str, model: str, experiment: str, variant: str,
                 years: range, values: np.ndarray, n: int) -> None:
    """Write AR6 (2 regions) and g025 (2 x 4 cells) ensemble means that hold one value per year."""
    yrs = list(years)
    for spatial in (inputs.REGION_SPATIAL, "g025"):
        path = processed_path(roots, variable, "ann", spatial, model, experiment, variant, "ensmean",
                              anomaly=variable == "tas")
        path.parent.mkdir(parents=True, exist_ok=True)
        if spatial == inputs.REGION_SPATIAL:
            data = {variable: (("year", "region"), np.repeat(values[:, None], 2, axis=1)),
                    "abbrevs": ("region", ["A", "B"]), "names": ("region", ["a", "b"])}
            coords = {"year": yrs}
        else:
            data = {variable: (("year", "lat", "lon"), np.broadcast_to(values[:, None, None], (len(yrs), 2, 4)).copy())}
            coords = {"year": yrs, "lat": [-45.0, 45.0], "lon": [45.0, 135.0, 225.0, 315.0]}
        ds = xr.Dataset({**data, "n_members": ("year", np.full(len(yrs), n, "i2"))}, coords=coords)
        ds = ds.set_coords([c for c in ("abbrevs", "names") if c in ds])
        ds.to_netcdf(path)


def test_history_join_has_no_step_at_branch(tmp_path: Path) -> None:
    """A parent and a branch that sample one smooth curve join without a step, at the branch year."""
    roots = DataRoots.under(tmp_path)
    curve = lambda y: 0.01 * (np.asarray(y) - 1) + 0.3 * np.sin(np.asarray(y) / 40.0)
    parent_years, branch_years = range(1, 301), range(101, 321)
    # The parent runs on after the branch year with other values; the join must not use them.
    parent = curve(parent_years) + np.where(np.arange(300) >= 100, 5.0, 0.0)
    write_series(roots, "tas", "M", "esm-flat10", "i1p1f1", parent_years, parent, n=3)
    write_series(roots, "tas", "M", "esm-flat10-zec", "i1p1f1", branch_years, curve(branch_years), n=1)
    spec = RunSpec("M", "esm-flat10-zec", inputs.CO2, "i1p1f1", (Piece("esm-flat10", "i1p1f1"),))
    run = inputs.load_run(roots, spec, "tas")
    assert run.years.tolist() == list(range(1, 321))
    assert np.allclose(run.G, curve(run.years), atol=1e-6)
    assert np.allclose(run.T[:, 0], curve(run.years), atol=1e-6)
    assert np.max(np.abs(np.diff(run.G))) < 0.02  # no step anywhere, also not at year 101
    assert run.n_T[99] == 3 and run.n_T[100] == 1
    assert run.segments == [("esm-flat10", 1, 100), ("esm-flat10-zec", 101, 320)]
    assert run.branch_year == 101 and run.aod is None


def write_aod(roots: DataRoots, experiment: str, years: range, regional: np.ndarray, cells: np.ndarray) -> None:
    """Write od550aer: AR6 (year, 2 regions) and g025 (year, 2 lat x 4 lon cells)."""
    yrs = list(years)
    ar6 = processed_path(roots, "od550aer", "ann", inputs.REGION_SPATIAL, "M", experiment, "i1p1f1", "ensmean")
    g025 = processed_path(roots, "od550aer", "ann", "g025", "M", experiment, "i1p1f1", "ensmean")
    for path in (ar6, g025):
        path.parent.mkdir(parents=True, exist_ok=True)
    n = ("n_members", ("year",), np.full(len(yrs), 3, "i2"))
    xr.Dataset({"od550aer": (("year", "region"), regional), "n_members": n[1:]},
               coords={"year": yrs}).to_netcdf(ar6)
    xr.Dataset({"od550aer": (("year", "lat", "lon"), cells), "n_members": n[1:]},
               coords={"year": yrs, "lat": [-45.0, 45.0], "lon": [45.0, 135.0, 225.0, 315.0]}).to_netcdf(g025)


def test_aod_predictor_is_regional_with_regional_baseline(tmp_path: Path) -> None:
    """dAOD is each region's od550aer minus its own 1850-1900 mean; the global mean is only a variant."""
    from fastmip.stage1 import stage

    roots = DataRoots.under(tmp_path)
    hist_years, ssp_years = range(1850, 2015), range(2015, 2101)
    # Region A rises, region B falls; both differ from the global mean of the cells.
    ramp = {y: np.linspace(0, 0.2, len(y)) for y in (hist_years, ssp_years)}
    for years, exp in ((hist_years, "historical"), (ssp_years, "ssp119")):
        a, b = 0.10 + ramp[years], 0.50 - ramp[years]
        regional = np.column_stack([a, b])
        cells = np.zeros((len(years), 2, 4))
        cells[:, 0, :] = 0.05  # southern cells
        cells[:, 1, :] = (a + b)[:, None] / 2
        write_aod(roots, exp, years, regional, cells)
        values = 0.01 * (np.asarray(years) - 1850)
        write_series(roots, "tas", "M", exp, "i1p1f1", years, values, n=3)
        write_series(roots, "pr", "M", exp, "i1p1f1", years, values, n=3)
    spec = RunSpec("M", "ssp119", inputs.SSP, "i1p1f1", (Piece("historical", "i1p1f1"),))
    assert inputs.has_aod(roots, spec)
    run = inputs.load_run(roots, spec, "tas")
    ref_a, ref_b = 0.10 + ramp[hist_years][:51].mean(), 0.50 - ramp[hist_years][:51].mean()
    expected_a = 0.10 + np.concatenate([ramp[hist_years], ramp[ssp_years]]) - ref_a
    expected_b = 0.50 - np.concatenate([ramp[hist_years], ramp[ssp_years]]) - ref_b
    assert run.aod.shape == (len(run.years), 2)
    assert np.allclose(run.aod[:, 0], expected_a) and np.allclose(run.aod[:, 1], expected_b)
    # The regional predictors differ from each other and from the global mean.
    assert not np.allclose(run.aod[:, 0], run.aod_global) and not np.allclose(run.aod[:, 1], run.aod_global)
    assert not np.allclose(run.aod[:, 0], run.aod[:, 1])
    # The main predictor is regional; the global one is a 1-D variant.
    assert stage.aod_predictor(run).shape == run.aod.shape
    assert stage.aod_predictor(run, "global").shape == (len(run.years),)
    with pytest.raises(ValueError):
        stage.aod_predictor(run, "area")


def test_historical_piece_is_not_scored() -> None:
    """Decision 2026-10-08: the historical piece feeds the fit and the kernel, but the scoring starts after it."""
    years = np.arange(1850, 2101)
    run = inputs.RunData("M", "ssp534-over", "tas", years, np.zeros(years.size), np.zeros((years.size, 2)),
                         np.ones(years.size, int), np.ones(years.size, int),
                         [("historical", 1850, 2014), ("ssp585", 2015, 2039), ("ssp534-over", 2040, 2100)],
                         np.array(["A", "B"]), np.array(["a", "b"]))
    assert run.scored.sum() == 2100 - 2015 + 1 and run.scored[years == 2015].all() and not run.scored[years == 2014].any()
    co2 = inputs.RunData("M", "esm-flat10-zec", "tas", years, np.zeros(years.size), np.zeros((years.size, 2)),
                         np.ones(years.size, int), np.ones(years.size, int),
                         [("esm-flat10", 1850, 1949), ("esm-flat10-zec", 1950, 2100)], np.array(["A", "B"]),
                         np.array(["a", "b"]))
    assert co2.scored.all()  # parents of the CO2-only runs stay scored
