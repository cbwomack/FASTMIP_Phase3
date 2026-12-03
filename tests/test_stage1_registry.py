"""Tests of the metric registry and of the Stage 1 output tables (a small synthetic run, offline)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from overshoot_irf.diagnostics.hysteresis import ControlPool

from fastmip.stage1 import attribution, forms, inputs, registry, stage

N_YEARS, N_REGIONS = 160, 3


def test_every_metric_is_described_completely() -> None:
    assert registry.REGISTRY
    for key, m in registry.REGISTRY.items():
        assert m.key == key
        assert m.direction in (registry.HIGHER, registry.LOWER)
        assert m.kind in (registry.SINGLE, registry.PAIRWISE)
        assert m.scope in (registry.REGIME, registry.ALL)
        assert m.table in {"errors", "ceiling", "hyst", "pairwise"} and m.column and m.global_rule and m.label
        assert m.units in ("variable", "1", "")
        assert (m.kind == registry.PAIRWISE) == (m.table == "pairwise")
    assert {m.key for m in registry.metrics_of("pairwise")} >= {"gain_debiased", "p_value", "mde", "resolution"}
    assert registry.get("rmse").kind == registry.SINGLE and registry.get("rmse").units == "variable"
    assert registry.units_label(registry.get("rmse"), "K") == "K" and registry.units_label(registry.get("skill_vs_ps"), "K") == ""
    assert registry.groups_of(registry.get("hyst_rmse")) == ("all",)
    assert registry.groups_of(registry.get("rmse")) == ("all", "ramp_up", "recovery", "stabilization")
    with pytest.raises(KeyError):
        registry.get("nonsense")


def test_pair_lookup_orients_the_stored_comparison() -> None:
    assert registry.pair_lookup("IRF", "PS") == ("IRF vs PS", 1)
    assert registry.pair_lookup("PS", "IRF") == ("IRF vs PS", -1)
    assert registry.pair_lookup("PS+AOD", "IRF") == ("IRF vs PS+AOD", -1)
    assert registry.pair_lookup("PS", "PS") is None
    # every pair of the four forms has a stored comparison
    pairs = [(a, b) for a in forms.FORMS for b in forms.FORMS if a != b]
    assert all(registry.pair_lookup(a, b) is not None for a, b in pairs)


def synthetic_stage(n_surrogates: int = 12, esm: str = "M", offset: float = 0.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    years = np.arange(1, N_YEARS + 1)
    t = np.arange(N_YEARS)
    G = 2.5 * np.sin(np.pi * t / 120) ** 2 * (t < 120) + 0.4 * (t >= 120)
    X = forms.kernel_columns(G, (5.0,))
    amp = np.array([[0.3, 0.7], [0.6, 0.4], [1.0, 0.0]])
    T = X @ amp.T * 1.2 + offset * (t >= 60)[:, None] + rng.normal(0, 0.15, (N_YEARS, N_REGIONS))
    weights = np.array([0.5, 0.3, 0.2])
    run = inputs.RunData(esm, "esm-flat10-zec", "tas", years, G, T, np.ones(N_YEARS, int), np.ones(N_YEARS, int),
                         [("esm-flat10", 1, 60), ("esm-flat10-zec", 61, N_YEARS)], np.array(["A", "B", "C"]),
                         np.array(["a", "b", "c"]))
    fits = {f: forms.fit_form(f, G, T, weights, decade_subsets=[(0,)]) for f in (forms.PS, forms.IRF)}
    taus = {f: forms.bootstrap_taus(fit, G, T, weights, n_boot=4) for f, fit in fits.items()}
    sf = stage.StageFit(run, fits, taus, weights)
    pool = ControlPool([rng.normal(0, 0.05, 1500)], [rng.normal(0, 0.15, (1500, N_REGIONS))], ["r1"])
    return sf, pool


def test_score_and_save_write_every_table_with_a_global_row(tmp_path: Path) -> None:
    sf, pool = synthetic_stage()
    spec = inputs.RunSpec("M", "esm-flat10-zec", inputs.CO2, "i1p1f1", ())
    result = surrogates_for(sf, pool)
    tables = stage.score(sf, spec, pool, result)
    path = stage.save(sf, spec, tables, tmp_path, result=result)
    assert path.exists()
    for name in ("errors", "ceiling", "pairwise", "orders", "enr", "hyst", "fit", "tau"):
        assert (tmp_path / "metrics" / f"M_esm-flat10-zec_tas_{name}.csv").exists()
    assert (tmp_path / "fits" / "M_esm-flat10-zec_tas_surrogates.nc").exists()
    errors = pd.read_csv(tmp_path / "metrics" / "M_esm-flat10-zec_tas_errors.csv")
    assert set(errors.form) == {"PS", "IRF"} and set(errors.abbrev) == {"A", "B", "C", "GLOBAL"}
    assert {"d_rmse_vs_ps", "rmse_over_sigma20", "enr_noise"} <= set(errors.columns)
    pair = tables["pairwise"]
    assert set(pair.comparison) == {"IRF vs PS"}  # CO2-only: no AOD forms, no gate, no label column
    assert {"gain", "gain_debiased", "effect_E", "p_a", "mde", "power", "resolution"} <= set(pair.columns)
    assert not {"label", "class_memory_1", "delta_gain_memory_1"} & set(pair.columns)
    assert (pair.groupby("group").abbrev.last() == "GLOBAL").all()
    orders = tables["orders"]
    assert set(orders.effect) == {"memory"}  # CO2-only: no forcing comparison exists
    assert orders.order_2.isna().all() and np.allclose(orders.average, orders.order_1, equal_nan=True)
    ceiling = tables["ceiling"]
    assert set(ceiling.ceiling_form) == {"IRF"}
    # Every form is fitted in every region: no region is selected.
    assert errors[(errors.group == "all") & (errors.region < N_REGIONS)].groupby("form").size().eq(N_REGIONS).all()


def surrogates_for(sf, pool):
    return stage.simulate(sf, pool, n_surrogates=12, n_jobs=1)


def test_score_without_surrogates_has_observed_columns_only() -> None:
    sf, pool = synthetic_stage()
    spec = inputs.RunSpec("M", "esm-flat10-zec", inputs.CO2, "i1p1f1", ())
    pair = stage.score(sf, spec, pool)["pairwise"]
    assert pair.gain.notna().all() and pair.p_a.isna().all() and pair.mde.isna().all()
    assert not pair.det_a.any()
    assert stage.simulate(sf, pool, 0) is None


def test_inter_esm_spread_is_added_to_the_tables_of_every_esm(tmp_path: Path) -> None:
    specs = tuple(inputs.RunSpec(esm, "esm-flat10-zec", inputs.CO2, "i1p1f1", ()) for esm in ("M", "N", "O"))
    for i, spec in enumerate(specs):
        sf, pool = synthetic_stage(esm=spec.esm, offset=0.5 * i, seed=i)
        result = surrogates_for(sf, pool)
        stage.save(sf, spec, stage.score(sf, spec, pool, result), tmp_path, result=result)
    lone = inputs.RunSpec("M", "esm-flat10-cdr", inputs.CO2, "i1p1f1", ())  # one ESM only
    sf, pool = synthetic_stage(esm="M")
    sf.run.run = "esm-flat10-cdr"
    stage.save(sf, lone, stage.score(sf, lone, pool), tmp_path)
    summary = stage.add_inter_esm_spread(tmp_path, specs + (lone,), variables=("tas",))
    zec = summary[summary.run == "esm-flat10-zec"]
    assert set(zec.n_esms) == {3} and (zec.abbrev.iloc[-1] == "GLOBAL")
    assert (zec.spread20 > 0.3).all() and (zec.spread20 <= zec.spread20_raw).all()  # forced offsets of 0.5 K
    assert summary[summary.run == "esm-flat10-cdr"].spread20.isna().all()
    for esm in ("M", "N", "O"):
        e = pd.read_csv(tmp_path / "metrics" / f"{esm}_esm-flat10-zec_tas_errors.csv")
        assert np.allclose(e.rmse_over_spread, e.rmse / e.spread20)
        g = e[(e.abbrev == "GLOBAL") & (e.form == "IRF") & (e.group == "all")].iloc[0]
        assert np.isclose(g.spread20, zec.spread20.iloc[-1])
        pw = pd.read_csv(tmp_path / "metrics" / f"{esm}_esm-flat10-zec_tas_pairwise.csv")
        assert np.allclose(pw.mde_over_spread, pw.mde / pw.spread20, equal_nan=True)
        assert {"effect_over_spread", "n_esms"} <= set(pw.columns)
    # A second call replaces the columns instead of adding new ones.
    stage.add_inter_esm_spread(tmp_path, specs, variables=("tas",))
    e = pd.read_csv(tmp_path / "metrics" / "M_esm-flat10-zec_tas_errors.csv")
    assert list(e.columns).count("spread20") == 1


def test_scoring_leaves_out_the_historical_piece(tmp_path: Path) -> None:
    """Metrics, regimes and surrogate gains use the scored years only; the fit still uses the whole chain."""
    sf, pool = synthetic_stage()
    sf.run.segments = [("historical", 1, 60), ("esm-flat10-zec", 61, N_YEARS)]
    assert sf.run.scored.sum() == N_YEARS - 60
    spec = inputs.RunSpec("M", "esm-flat10-zec", inputs.CO2, "i1p1f1", ())
    result = surrogates_for(sf, pool)
    tables = stage.score(sf, spec, pool, result)
    errors = tables["errors"]
    assert (errors[errors.group == "all"].n_years.dropna() == N_YEARS - 60).all()
    regimes = stage.regime_groups(sf.run)
    assert all(not m[:60].any() for m in regimes.values())
    ds = stage.to_dataset(sf, spec)
    assert int(ds.scored.sum()) == N_YEARS - 60 and ds.fitted.sizes["year"] == N_YEARS
    # The gain on the scored years differs from the gain on every year.
    full = sf.fits["PS"].fitted, sf.fits["IRF"].fitted
    mse_all = [((f - sf.run.T) ** 2).mean(0) @ sf.weights for f in full]
    pair = tables["pairwise"]
    g = pair[(pair.group == "all") & (pair.abbrev == "GLOBAL")].gain.iloc[0]
    assert not np.isclose(g, 1 - mse_all[1] / mse_all[0])
