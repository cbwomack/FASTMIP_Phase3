"""Tests of fastmip.naive_ps: the PS fit and prediction, the left-out scenario, and kit files that pass the checker."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from fastmip import kit, mesmer_k2 as mk, naive_ps

ef = mk.ef
B0, B1 = np.array([0.1, -0.2, 0.3, 0.0, 0.5, -0.4]), np.array([1.0, 1.5, 0.5, 2.0, 0.8, 1.2])


def run(name: str, g: np.ndarray, noise: np.ndarray | None = None) -> "ef.Run":
    """Return a training run on 6 cells whose target is B0 + B1 G~ (plus noise); G~ is the driver itself."""
    target = B0 + B1 * g[:, None] + (0.0 if noise is None else noise)
    out = ef.Run(name, np.arange(len(g)), g, target, np.ones(len(g)), "")
    out._g_tilde = g  # already smooth: no LOWESS
    return out


def fits_file(path: Path, pools: list[list["ef.Run"]], lookup: list[tuple[str, str, str, int]]) -> Path:
    """Fit PS on each pool, store the fits in the MESMER-O layout and return the file."""
    cells = np.array([f"{lat}_{lon}" for lat in (-45.0, 45.0) for lon in (60.0, 180.0, 300.0)])
    fits = [{"PS": ef.fit_form("PS", pool, np.zeros(len(cells), bool))} for pool in pools]
    table = pd.DataFrame(lookup, columns=["gate", "set", "test", "fit"])
    ef.fits_dataset(fits, table, cells).to_netcdf(path)
    return path


def test_ps_fit_is_ols_and_predicts_b0_plus_b1_g(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The stored PS fit equals pooled OLS on [1, G~], and the baseline path predicts b0 + b1 G~ for a new driver."""
    rng = np.random.default_rng(0)
    pool = [run("ssp585", np.linspace(0, 4, 80), rng.normal(0, 0.1, (80, 6))),
            run("ssp126", np.linspace(0, 1.5, 80), rng.normal(0, 0.1, (80, 6)))]
    path = fits_file(tmp_path / "fits.nc", [pool], [("all", "emulator", "ssp119", 0)])
    monkeypatch.setattr(mk, "fits_path", lambda esm, variable: path)
    loaded = mk.load_fit("E", "HL", "tas", naive_ps.FORM)
    x = np.concatenate([np.column_stack([np.ones(80), r.G_tilde]) for r in pool])
    ols = np.linalg.lstsq(x, np.concatenate([r.T for r in pool]), rcond=None)[0]
    assert loaded.fit.form == "PS" and np.allclose(loaded.fit.coef, ols, atol=1e-5)  # float32 file
    assert np.allclose(ols, np.vstack([B0, B1]), atol=0.05)
    g = np.array([0.0, 1.0, 2.5, 1.2, 0.3])
    predicted = mk.predict(loaded.fit, mk.driver_run("HL", np.arange(5), g, 6))
    assert np.allclose(predicted, loaded.fit.coef[0] + loaded.fit.coef[1] * g[:, None], atol=1e-6)
    assert np.allclose(mk.predict(loaded.fit, mk.driver_run("HL", np.arange(5), g, 6), "zero"), predicted)


def test_a_pool_scenario_is_emulated_by_the_fit_that_left_it_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ssp119 in the pool: its baseline uses fit 1 (pool without ssp119); a Stage 3 scenario uses the full fit 0."""
    rng = np.random.default_rng(1)
    a = run("ssp585", np.linspace(0, 4, 60), rng.normal(0, 0.2, (60, 6)))
    b = run("ssp119", np.linspace(0, 1.2, 60), rng.normal(0, 0.2, (60, 6)) + 0.3)  # a different response
    path = fits_file(tmp_path / "fits.nc", [[a, b], [a]],
                     [("all", "emulator", "ssp119", 1), ("all", "emulator", "ssp245", 0), ("all", "emulator", "1pctCO2", 0)])
    monkeypatch.setattr(mk, "fits_path", lambda esm, variable: path)
    held = mk.load_fit("E", "ssp119", "tas", naive_ps.FORM)
    full = mk.load_fit("E", "HL", "tas", naive_ps.FORM)
    assert (held.index, held.note) == (1, "left out of training") and full.index == 0
    alone = np.linalg.lstsq(np.column_stack([np.ones(60), a.G_tilde]), a.T, rcond=None)[0]
    assert np.allclose(held.fit.coef, alone, atol=1e-5) and not np.allclose(full.fit.coef, alone, atol=1e-2)


def test_naive_ps_submission_passes_the_checker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A FaIR-driven naive-PS run of two ESMs through draft_submission and the kit: 0 checker failures."""
    from overshoot_irf.diagnostics import hysteresis_grid as hg

    mask = kit.load_mask()
    lat, lon = mask["lat"].values, mask["lon"].values
    cells = len(lat) * len(lon)
    coef = {"tas": np.vstack([np.zeros(cells), np.linspace(0.8, 1.6, cells)]),
            "pr": np.vstack([np.full(cells, 2.0), np.full(cells, 0.05)])}

    def fake_fit(esm: str, scenario: str, variable: str, form: str = mk.FORM) -> mk.LoadedFit:
        assert form == naive_ps.FORM
        c = coef[variable]
        return mk.LoadedFit(ef.FormFit("PS", np.empty(0), np.zeros(cells), c, c, np.zeros(cells, bool)), lat, lon, 0, "")

    years = np.arange(1850, 1862)
    gsat = np.linspace(0, 1, len(years))[None] + np.linspace(0, 0.5, 200)[:, None]
    driver = mk.FairDriver("HL", years, np.array([str(m) for m in range(200)]), gsat, gsat, "t.csv", 0, True, False)
    eofs = hg.ControlEOFs([np.zeros((300, 1))], np.zeros((1, cells)), np.full(cells, 0.01), np.zeros(cells), np.zeros(cells))
    monkeypatch.setattr(mk, "load_fit", fake_fit)
    monkeypatch.setattr(mk, "load_eofs", lambda esm, variable: eofs)
    monkeypatch.setattr(mk, "fair_driver", lambda *a, **k: driver)
    monkeypatch.setattr(mk.gmt_view, "find_stage3", lambda: Path("t.csv"))
    monkeypatch.setattr(mk, "ESMS", ("CanESM5", "MIROC6"))
    table = mk.draft_submission("HL", stage="FaIR", out=tmp_path / "out", staging=tmp_path / "staging",
                                config=naive_ps.CONFIG)
    assert set(table["rule"]) == {"realisations", "written"}, table[~table["rule"].isin(["realisations", "written"])]
    files = sorted((tmp_path / "out" / naive_ps.EMULATOR).rglob("*.nc"))
    assert len(files) == 8 and not list((tmp_path / "staging").glob("*.nc"))
    with xr.open_dataset(files[0]) as ds:
        assert ds.attrs["emulator"] == "naive-PS" and ds.attrs["memory_start"].startswith("none")
        assert ds.attrs["training_declaration"] == naive_ps.TRAINING
    checker = kit.load_checker()
    assert {p: f for p, f in checker.check_tree(tmp_path / "out", kit.load_spec()).items() if f} == {}
