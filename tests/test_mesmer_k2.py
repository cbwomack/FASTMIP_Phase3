"""Tests of fastmip.mesmer_k2: fit choice, driver handling and the cell grid (synthetic inputs, no data on disk)."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from fastmip import mesmer_k2 as mk


def lookup(rows: list[tuple[str, str, str, int]]) -> xr.Dataset:
    """Return a dataset with only the lookup table of a MESMER-O fit file."""
    gate, set_name, test, fit = zip(*rows)
    return xr.Dataset({"lookup_gate": ("lookup", list(gate)), "lookup_set": ("lookup", list(set_name)),
                       "lookup_test": ("lookup", list(test)), "lookup_fit": ("lookup", list(fit))})


FITS = lookup([("all", "emulator", "ssp534-over", 0), ("excl", "emulator", "ssp534-over", 1),
               ("all", "emulator", "ssp119", 2), ("all", "emulator", "ssp245", 3),
               ("all", "emulator", "1pctCO2", 3), ("all", "emulator", "abrupt-4xCO2", 3)])


def test_choose_fit_takes_the_fit_that_left_the_scenario_out() -> None:
    assert mk.choose_fit(FITS, "ssp119") == (2, "left out of training")
    assert mk.choose_fit(FITS, "ssp534-over")[0] == 0


def test_choose_fit_takes_the_full_fit_for_a_scenario_outside_the_pool() -> None:
    index, note = mk.choose_fit(FITS, "esm-flat10-cdr")
    assert index == 3 and note.startswith("full training set")


def test_driver_run_does_not_smooth_the_driver_again() -> None:
    gmt = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
    run = mk.driver_run("x", np.arange(1850, 1855), gmt, 4)
    assert np.array_equal(run.G_tilde, gmt) and run.T.shape == (5, 4)


def test_cell_grid_accepts_lat_major_and_rejects_other_orders() -> None:
    labels = np.array([f"{lat}_{lon}" for lat in (-1.25, 1.25) for lon in (1.25, 3.75, 6.25)])
    lat, lon = mk.cell_grid(labels)
    assert lat.tolist() == [-1.25, 1.25] and lon.tolist() == [1.25, 3.75, 6.25]
    with pytest.raises(ValueError):
        mk.cell_grid(labels[::-1])


def test_control_noise_has_the_remainder_variance_where_the_eofs_are_empty() -> None:
    from overshoot_irf.diagnostics import hysteresis_grid as hg

    rng = np.random.default_rng(0)
    eofs = hg.ControlEOFs([np.zeros((300, 2))], np.zeros((2, 3)), np.array([1.0, 4.0, 0.0]), np.zeros(3), np.zeros(3))
    noise = mk.control_noise(eofs, 4000, rng)
    assert noise.shape == (4000, 3)
    assert np.allclose(noise.std(axis=0), [1.0, 2.0, 0.0], atol=0.1)


def test_is_idealised_reads_the_model_column_of_the_driver() -> None:
    import pandas as pd

    table = pd.DataFrame({"climate_model": ["A", "A"], "scenario": ["esm-flat10", "ssp119"],
                          "model": ["idealised", "IMAGE"]})
    assert mk.is_idealised(table, "A", "esm-flat10") and not mk.is_idealised(table, "A", "ssp119")


def test_select_members_is_fixed_and_ignores_the_label_order() -> None:
    labels = np.array([str(m) for m in (385, 1926, 2551, 9084, 9125, 12, 7)])
    first = mk.select_members(labels, 4, seed=3)
    assert len(set(first)) == 4 and np.array_equal(first, mk.select_members(labels[::-1], 4, seed=3))
    assert [int(m) for m in first] == sorted(int(m) for m in first)
    with pytest.raises(ValueError):
        mk.select_members(labels, 8)


def fair_table(path, scenario: str, rows: np.ndarray, years: np.ndarray) -> None:
    """Write a small FaIR table with the ID columns of the Stage 3 file, GSAT rows plus one other variable."""
    import pandas as pd

    from fastmip.stage1 import gmt_view

    ids = {"model": "m", "scenario": gmt_view.STAGE3_SCENARIOS[scenario], "region": "World", "unit": "K",
           "climate_model": "fair-2.2.4", "calibration": "c"}
    records = [ids | {"variable": gmt_view.FAIR_GSAT, "ensemble_member": str(i)} | dict(zip(years.astype(str), r))
               for i, r in enumerate(rows)]
    records.append(ids | {"variable": "Other", "ensemble_member": "0"} | dict(zip(years.astype(str), rows[0] + 9)))
    pd.DataFrame(records)[list(gmt_view.ID_COLUMNS) + list(years.astype(str))].to_csv(path, index=False)


def test_fair_driver_cuts_the_years_and_smooths_or_rebaselines_each_member(tmp_path) -> None:
    years = np.arange(1849, 1876)
    rows = np.array([0.1 * (years - 1849), 0.5 + 0.0 * years, 0.2 * np.sin(years)])
    fair_table(tmp_path / "t.csv", "HL", rows, years)
    raw = mk.fair_driver(tmp_path / "t.csv", "HL", n=3, years=(1850, 1875), smooth=False)
    assert raw.years[0] == 1850 and raw.years[-1] == 1875 and raw.gsat.shape == (3, 26)
    assert np.allclose(raw.g_tilde[raw.members.tolist().index("1")], 0.5)
    smooth = mk.fair_driver(tmp_path / "t.csv", "HL", n=3, years=(1850, 1875))
    linear = smooth.members.tolist().index("0")
    assert np.allclose(smooth.g_tilde[linear], raw.gsat[linear])  # LOWESS keeps a straight line
    assert np.abs(smooth.g_tilde[smooth.members.tolist().index("2")]).max() < 0.1  # and damps the wiggle
    rebased = mk.fair_driver(tmp_path / "t.csv", "HL", n=3, years=(1850, 1875), smooth=False, rebaseline=True)
    assert np.allclose(rebased.gsat.mean(axis=1), 0.0)
    with pytest.raises(ValueError):
        mk.fair_driver(tmp_path / "t.csv", "HL", n=3, years=(1850, 1880))


def test_global_mean_weights_by_cos_latitude() -> None:
    lat = np.array([0.0, 60.0])
    field = np.array([[1.0, 1.0, 4.0, 4.0]])  # (year, lat-major cells)
    assert np.allclose(mk.global_mean(field, lat), (1.0 + 0.5 * 4.0) / 1.5)


def k2_fit(gated: np.ndarray) -> "mk.ef.FormFit":
    """Return a small K2 fit with two timescales, three cells and a gate."""
    coef = np.array([[0.1, 0.2, 0.3], [1.0, 1.5, 2.0], [5.0, -4.0, 3.0], [0.5, 0.2, -0.3]])
    return mk.ef.FormFit("K2", np.array([1.0, 40.0]), np.zeros(3), coef, coef[:2] * 0.9, gated)


def test_spinup_removes_the_first_year_step_of_a_constant_driver() -> None:
    fit = k2_fit(np.array([True, True, False]))
    years, g0 = np.arange(1850, 1880), -0.2
    run = mk.driver_run("x", years, np.full(len(years), g0), 3)
    spun = mk.predict(fit, run)
    steady = np.where(fit.gated, fit.coef[0] + fit.coef[1] * g0, fit.ps_coef[0] + fit.ps_coef[1] * g0)
    assert np.allclose(spun, steady[None, :])  # the state sits on the driver: no memory term at any time
    cold = mk.predict(fit, run, "zero")
    assert np.allclose(cold, fit.predict(run)) and not np.allclose(cold[:, :2], spun[:, :2])
    assert np.allclose(cold[:, 2], spun[:, 2])  # closed gate: pattern scaling, no state
    with pytest.raises(ValueError):
        mk.predict(fit, run, "warm")


def test_spinup_is_the_cold_start_with_the_driver_held_before_the_run() -> None:
    fit = k2_fit(np.ones(3, bool))
    g = np.linspace(-0.15, 1.0, 40)
    lead = 2000  # long enough for the 40 yr state to forget its own cold start
    held = mk.driver_run("x", np.arange(len(g) + lead), np.concatenate([np.full(lead, g[0]), g]), 3)
    run = mk.driver_run("x", np.arange(len(g)), g, 3)
    assert np.allclose(mk.predict(fit, run), fit.predict(held)[lead:], atol=1e-6)


class FakeFit:
    """A stand-in for a K2 fit: the forced response is G~ times a fixed pattern minus 0.3."""

    def __init__(self, cells: int) -> None:
        self.gated = np.zeros(cells, bool)
        self.taus = np.empty(0)  # no memory terms: the spin-up changes nothing
        self.pattern = np.linspace(0.5, 1.5, cells)

    def predict(self, run) -> np.ndarray:
        """Return (year, cells)."""
        return run.G_tilde[:, None] * self.pattern[None, :] - 0.3


def test_write_fair_realisations_gives_twins_the_same_noise_and_clips_pr(tmp_path, monkeypatch) -> None:
    from overshoot_irf.diagnostics import hysteresis_grid as hg

    lat, lon = np.array([-45.0, 45.0]), np.array([90.0, 270.0])
    monkeypatch.setattr(mk, "load_fit", lambda esm, scenario, variable, form=mk.FORM: mk.LoadedFit(FakeFit(4), lat, lon, 0, ""))
    eofs = hg.ControlEOFs([np.zeros((300, 1))], np.zeros((1, 4)), np.full(4, 0.04), np.zeros(4), np.zeros(4))
    monkeypatch.setattr(mk, "load_eofs", lambda esm, variable: eofs)
    years = np.arange(1850, 1910)
    gsat = np.vstack([np.linspace(0, 1, 60), np.linspace(0, 2, 60)])
    driver = mk.FairDriver("HL", years, np.array(["7", "9"]), gsat, gsat, "t.csv", 0, False, False)
    twin = mk.FairDriver("HL-CTAP", years, np.array(["7", "9"]), gsat, gsat, "t.csv", 0, False, False)
    checks = mk.write_fair_realisations("E", "HL", "pr", driver, tmp_path / "a.nc")
    mk.write_fair_realisations("E", "HL-CTAP", "pr", twin, tmp_path / "b.nc")
    with xr.open_dataset(tmp_path / "a.nc") as a, xr.open_dataset(tmp_path / "b.nc") as b:
        assert a["pr"].dims == ("realisation", "year", "lat", "lon") and a["pr"].shape == (2, 60, 2, 2)
        assert np.array_equal(a["pr"].values, b["pr"].values)
        assert a["fair_config"].values.tolist() == ["7", "9"]
        assert float(a["pr"].min()) == 0.0 and 0 < checks["negative_pr_share"] < 1
        forced = gsat[:, :51, None] * FakeFit(4).pattern - 0.3  # the 1850-1900 years
        assert np.allclose(a["pr_clim"].values.ravel(), forced.mean(axis=(0, 1)), atol=1e-6)
    other = mk.write_fair_realisations("E", "ML", "pr", mk.FairDriver("ML", years, np.array(["7", "9"]), gsat, gsat,
                                                                      "t.csv", 0, False, False), tmp_path / "c.nc")
    with xr.open_dataset(tmp_path / "a.nc") as a, xr.open_dataset(tmp_path / "c.nc") as c:
        assert not np.array_equal(a["pr"].values, c["pr"].values) and other["negative_pr_share"] > 0


def test_write_fair_realisations_reports_the_global_mean_against_the_driver(tmp_path, monkeypatch) -> None:
    from overshoot_irf.diagnostics import hysteresis_grid as hg

    class Exact(FakeFit):
        def predict(self, run) -> np.ndarray:
            """Return G~ in every cell."""
            return np.repeat(run.G_tilde[:, None], len(self.gated), axis=1)

    lat, lon = np.array([-45.0, 45.0]), np.array([90.0, 270.0])
    monkeypatch.setattr(mk, "load_fit", lambda esm, scenario, variable, form=mk.FORM: mk.LoadedFit(Exact(4), lat, lon, 0, ""))
    eofs = hg.ControlEOFs([np.zeros((300, 1))], np.zeros((1, 4)), np.full(4, 0.01), np.zeros(4), np.zeros(4))
    monkeypatch.setattr(mk, "load_eofs", lambda esm, variable: eofs)
    years = np.arange(1850, 1870)
    gsat = np.linspace(0, 1, 20)[None, :]
    driver = mk.FairDriver("HL", years, np.array(["1"]), gsat + 0.1, gsat, "t.csv", 0, True, False)
    checks = mk.write_fair_realisations("E", "HL", "tas", driver, tmp_path / "a.nc")
    assert checks["global_mean_minus_driver_max"] < 1e-12
    assert np.isclose(checks["global_mean_minus_fair_gsat_max"], 0.1)
    assert np.isclose(checks["noise_sd_median"], 0.1, atol=0.03)
