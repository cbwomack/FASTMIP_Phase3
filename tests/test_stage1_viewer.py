"""Tests of the Stage 1 viewer logic: ranking, ties, n/a, the global and regional tables, maps, clicks (offline)."""

from __future__ import annotations

import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from overshoot_irf.diagnostics import hysteresis_plots as hp
from overshoot_irf.diagnostics.hysteresis import ControlPool

pytest.importorskip("ipywidgets")
from fastmip.stage1 import forms, inputs, metrics, registry, stage, surrogates, viewer  # noqa: E402

PS, IRF, PSA, IRFA = forms.PS, forms.IRF, forms.PS_AOD, forms.IRF_AOD
N_YEARS = 160
REGIONS = hp.ar6_regions(viewer.REGIONMASK_CACHE)
ABBREVS = np.array([str(a) for a in REGIONS.abbrevs])
N_REGIONS = len(ABBREVS)


# --- ranking (pure logic) ---------------------------------------------------------------------


def labels(rows: list[viewer.RankRow]) -> dict[str, str]:
    return {r.config: r.label for r in rows}


def test_rank_by_direction_and_na() -> None:
    values = {PS: 0.1, IRF: 0.3, PSA: np.nan, IRFA: np.nan}
    higher = viewer.rank_configs(values, registry.HIGHER)
    assert labels(higher) == {PS: "2", IRF: "1", PSA: "n/a", IRFA: "n/a"}
    lower = viewer.rank_configs(values, registry.LOWER)
    assert labels(lower) == {PS: "1", IRF: "2", PSA: "n/a", IRFA: "n/a"}
    assert all(r.rank is None for r in higher if r.config in (PSA, IRFA))  # n/a has no rank


def test_ties_follow_the_detectability_test() -> None:
    values = {PS: 1.0, IRF: 0.9, PSA: 0.5, IRFA: 0.4}  # lower is better
    separate = {(IRFA, PSA): False, (PSA, IRF): True, (IRF, PS): False}  # sorted: IRF+AOD, PS+AOD, IRF, PS
    rows = viewer.rank_configs(values, registry.LOWER, lambda a, b: separate[(a, b)])
    assert labels(rows) == {IRFA: "1=", PSA: "1=", IRF: "3=", PS: "3="}
    # A tie in the middle takes the rank of its best member; the next rank skips.
    values = {PS: 0.1, IRF: 0.8, PSA: 0.79, IRFA: 0.9}  # higher is better
    separate = {(IRFA, IRF): True, (IRF, PSA): False, (PSA, PS): True}
    rows = viewer.rank_configs(values, registry.HIGHER, lambda a, b: separate[(a, b)])
    assert labels(rows) == {IRFA: "1", IRF: "2=", PSA: "2=", PS: "4"}
    # No test (None) claims no tie; a chain of untied pairs joins into one group.
    assert labels(viewer.rank_configs(values, registry.HIGHER, lambda a, b: None)) == {IRFA: "1", IRF: "2", PSA: "3", PS: "4"}
    assert set(labels(viewer.rank_configs(values, registry.HIGHER, lambda a, b: False)).values()) == {"1="}


def test_equal_values_keep_display_order_and_categorical_metrics_have_no_rank() -> None:
    rows = viewer.rank_configs({PS: 0.0, IRF: 0.0, PSA: 0.0, IRFA: 0.0}, registry.HIGHER)
    assert [r.rank for r in rows] == [1, 2, 3, 4]
    cats = viewer.rank_configs({PS: "reference", IRF: "detectable", PSA: viewer.NA, IRFA: viewer.NA},
                               registry.HIGHER, ranked=False)
    assert all(r.rank is None for r in cats) and cats[2].note == viewer.NA and cats[1].note == ""


# --- tables from saved results ----------------------------------------------------------------


def make_stage(seed: int, scale: float, n_surrogates: int = 16):
    """A CO2-only synthetic run over the 58 AR6 regions: tables, fit file and surrogates in memory."""
    rng = np.random.default_rng(seed)
    years = np.arange(1, N_YEARS + 1)
    t = np.arange(N_YEARS)
    G = 2.5 * np.sin(np.pi * t / 120) ** 2 * (t < 120) + 0.4 * (t >= 120)
    X = forms.kernel_columns(G, (5.0,))
    amp = np.column_stack([np.linspace(0.2, 1.0, N_REGIONS), np.linspace(0.8, 0.0, N_REGIONS)])
    T = scale * X @ amp.T + rng.normal(0, 0.15, (N_YEARS, N_REGIONS))
    weights = rng.uniform(0.5, 1.5, N_REGIONS)
    weights /= weights.sum()
    run = inputs.RunData("M", "esm-flat10-zec", "tas", years, G, T, np.ones(N_YEARS, int), np.ones(N_YEARS, int),
                         [("esm-flat10", 1, 60), ("esm-flat10-zec", 61, N_YEARS)], ABBREVS, ABBREVS)
    fits = {f: forms.fit_form(f, G, T, weights, decade_subsets=[(0,)]) for f in (PS, IRF)}
    taus = {f: forms.bootstrap_taus(fit, G, T, weights, n_boot=4) for f, fit in fits.items()}
    sf = stage.StageFit(run, fits, taus, weights)
    pool = ControlPool([rng.normal(0, 0.05, 1500)], [rng.normal(0, 0.15, (1500, N_REGIONS))], ["r1"])
    n = np.ones(N_YEARS, int)
    result = surrogates.run_surrogates(fits, G, n, n, weights, pool, stage.regime_groups(run), None,
                                       n_surrogates=n_surrogates, decade_subsets=[(0,)])
    return sf, pool, result


@pytest.fixture(scope="module")
def results(tmp_path_factory) -> viewer.Results:
    folder = tmp_path_factory.mktemp("stage1")
    rows = []
    for run, scale in (("esm-flat10-zec", 1.2), ("esm-flat10-cdr", 0.4)):
        sf, pool, result = make_stage(len(rows), scale)
        sf.run.run = run
        spec = inputs.RunSpec("M", run, inputs.CO2, "i1p1f1", ())
        stage.save(sf, spec, stage.score(sf, spec, pool, result), folder, result=result)
        rows.append({"esm": "M", "run": run, "variable": "tas", "family": "CO2", "main": True, "members": 1,
                     "status": "available", "reason": "", "note": ""})
    names = dict(zip(ABBREVS, map(str, REGIONS.names)))
    return viewer.Results(folder, pd.DataFrame(rows), names)


def test_global_table_uses_the_global_row_and_n_a_for_missing_forms(results: viewer.Results) -> None:
    m = registry.get("skill_vs_ps")
    table = viewer.ranking_table(results, m, "M", "esm-flat10-zec", "tas", "all")
    by = table.set_index("configuration")
    assert by.loc[PSA, "rank"] == "n/a" and by.loc[IRFA, "rank"] == "n/a"  # no AOD forms on a CO2-only run
    assert by.loc[PS, "value"] == 0.0 and by.loc[IRF, "value"] > 0
    errors = results.rows("errors", "M", "esm-flat10-zec", "tas")
    glob = errors[(errors.form == IRF) & (errors.group == "all") & (errors.abbrev == metrics.GLOBAL)].iloc[0]
    assert np.isclose(by.loc[IRF, "value"], glob.skill_vs_ps)
    # The global skill is that of the area-weighted MSE, not the mean of the regional skills.
    regional = errors[(errors.form == IRF) & (errors.group == "all") & (errors.abbrev != metrics.GLOBAL)]
    assert not np.isclose(glob.skill_vs_ps, regional.skill_vs_ps.mean())


def test_regional_table_changes_with_region_and_global_does_not(results: viewer.Results) -> None:
    m = registry.get("rmse")
    glob = viewer.ranking_table(results, m, "M", "esm-flat10-zec", "tas", "all")
    a = viewer.ranking_table(results, m, "M", "esm-flat10-zec", "tas", "all", ABBREVS[0])
    b = viewer.ranking_table(results, m, "M", "esm-flat10-zec", "tas", "all", ABBREVS[-1])
    assert not a.value.equals(b.value) and not a.value.equals(glob.value)
    assert glob.equals(viewer.ranking_table(results, m, "M", "esm-flat10-zec", "tas", "all"))


def test_pairwise_metric_scores_each_form_against_ps(results: viewer.Results) -> None:
    m = registry.get("gain_debiased")
    t = viewer.ranking_table(results, m, "M", "esm-flat10-zec", "tas", "all").set_index("configuration")
    assert t.loc[PS, "value"] == 0.0 and t.loc[PS, "note"] == "reference (PS)"
    assert t.loc[IRF, "rank"] in ("1", "1=") and t.loc[PSA, "rank"] == "n/a"
    cls = viewer.ranking_table(results, registry.get("resolution"), "M", "esm-flat10-zec", "tas", "all").set_index("configuration")
    assert cls.loc[IRF, "rank"] == "-" and cls.loc[PSA, "value"] == viewer.NA  # categorical: values, no ranks


def test_every_registered_metric_gives_a_table(results: viewer.Results) -> None:
    """A new metric needs no viewer change: every registry entry reads through the same code."""
    for m in registry.metrics_of():
        for group in registry.groups_of(m):
            t = viewer.ranking_table(results, m, "M", "esm-flat10-zec", "tas", group)
            assert list(t.configuration) == list(viewer.CONFIGS), m.key


def test_oriented_pair_swaps_sign_and_classes(results: viewer.Results) -> None:
    ab = viewer.pair_rows(results, "M", "esm-flat10-zec", "tas", IRF, PS, "all")
    ba = viewer.pair_rows(results, "M", "esm-flat10-zec", "tas", PS, IRF, "all")
    assert np.allclose(ab.gain_debiased, -ba.gain_debiased, equal_nan=True)
    assert np.allclose(ab.delta_rmse, -ba.delta_rmse) and np.allclose(ab.mde, ba.mde, equal_nan=True)
    assert (ab.det_a.values == ba.det_b.values).all()
    assert viewer.pair_rows(results, "M", "esm-flat10-zec", "tas", IRFA, PS, "all").empty  # no AOD form here


# --- maps -------------------------------------------------------------------------------------


def test_difference_map_is_symmetric_and_stippled_where_not_detectable(results: viewer.Results) -> None:
    m = registry.get("gain_debiased")
    spec = viewer.map_spec(results, m, "M", "esm-flat10-zec", "tas", "all", a=IRF, b=PS)
    assert spec.kind == "numeric" and spec.vmin == -spec.vmax and spec.vmax > 0
    rows = viewer.pair_rows(results, "M", "esm-flat10-zec", "tas", IRF, PS, "all")
    assert (spec.stipple == ~(rows.det_a | rows.det_b)).all()
    cls = viewer.map_spec(results, m, "M", "esm-flat10-zec", "tas", "all", a=IRF, b=PS, view="class")
    assert cls.kind == "category" and set(cls.values) <= set(viewer.CLASS_STYLES)
    mde = viewer.map_spec(results, m, "M", "esm-flat10-zec", "tas", "all", a=IRF, b=PS, view="mde")
    assert mde.kind == "numeric" and mde.vmin == 0
    single = viewer.map_spec(results, registry.get("rmse"), "M", "esm-flat10-zec", "tas", "all", config=IRF)
    assert single.vmin == 0 and viewer.map_spec(results, registry.get("rmse"), "M", "esm-flat10-zec", "tas", "all",
                                                config=IRFA) is None


def test_fixed_colour_range_is_shared_across_runs(results: viewer.Results) -> None:
    m = registry.get("gain_debiased")
    own = [viewer.map_spec(results, m, "M", r, "tas", "all", a=IRF, b=PS).vmax for r in ("esm-flat10-zec", "esm-flat10-cdr")]
    assert own[0] != own[1]  # each map has its own range ...
    shared = viewer.shared_limit(results, m, "tas", "all", None, IRF, PS)
    maps = [viewer.map_spec(results, m, "M", r, "tas", "all", a=IRF, b=PS, limit=shared) for r in ("esm-flat10-zec", "esm-flat10-cdr")]
    assert maps[0].vmax == maps[1].vmax == shared and maps[0].vmin == maps[1].vmin == -shared
    assert max(own) >= shared >= min(own)


def test_locator_finds_the_region_under_a_point() -> None:
    loc = viewer.RegionLocator(REGIONS)
    assert (loc.at(-100.0, 40.0), loc.at(2.0, 48.0), loc.at(10.0, 25.0)) == ("CNA", "WCE", "SAH")
    assert loc.at(-150.0, 0.0) == "EPO"  # the ocean regions count too


def test_split_regions_tile_their_ar6_parent() -> None:
    ccrs = pytest.importorskip("cartopy.crs")
    shapes = viewer.stage1_regions(viewer.REGIONMASK_CACHE)
    assert len(shapes.abbrevs) == 61 and len(set(shapes.abbrevs)) == 61
    polygon = dict(zip(shapes.abbrevs, shapes.polygons))
    parent = dict(zip(ABBREVS, REGIONS.polygons))
    for a in ("CAR", "MED", "SEA"):
        land, ocean = polygon[a], polygon[a + viewer.OCEAN_SUFFIX]
        assert land.intersection(ocean).area < 1e-9
        assert abs(land.area + ocean.area - parent[a].area) < 1e-6
        # A degenerate cut once projected as the whole globe, which hid the land regions on the maps.
        rob, plate = ccrs.Robinson(), ccrs.PlateCarree()
        projected = [rob.project_geometry(g, plate).area for g in (land, ocean, parent[a])]
        assert projected[0] + projected[1] < 1.01 * projected[2]
    loc = viewer.RegionLocator(shapes)
    assert (loc.at(102.0, 15.0), loc.at(112.0, 10.0)) == ("SEA", "SEA_OCEAN")  # Thailand, South China Sea


# --- the app ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def app(results: viewer.Results) -> viewer.Stage1App:
    return viewer.Stage1App({"main": results}, regions=REGIONS,
                            initial={"esm": "M", "run": "esm-flat10-zec", "metric": "skill_vs_ps", "region": "CNA"},
                            show=False, headless=True)


def test_app_draws_and_the_region_changes_only_the_regional_table(app: viewer.Stage1App) -> None:
    out = app.select(region="CNA")
    assert out.ok, out.text()
    glob, reg = app.global_table().copy(), app.region_table().copy()
    app.select(region="NEU")
    assert app.last.ok
    assert app.global_table().equals(glob)
    assert not app.region_table().value.equals(reg.value)
    app.select(metric="rmse")  # the global table changes with the metric
    assert not app.global_table().value.equals(glob.value)


def test_a_click_selects_the_region_and_the_menu_moves_the_outline(app: viewer.Stage1App) -> None:
    app.select(region="CNA", metric="gain_debiased", a=IRF, b=PS)
    assert app.select_point(2.0, 48.0) == "WCE" and app.region_w.value == "WCE"  # click -> menu
    assert app.region_table().equals(viewer.ranking_table(app.results, app.metric, "M", "esm-flat10-zec", "tas", "all", "WCE"))
    app.region_w.value = "SAH"  # menu -> map outline and table
    assert len(app._outline) == 1 and app.last.ok
    outside = types.SimpleNamespace(inaxes=None, xdata=None, ydata=None)  # a click outside the map
    app._on_click(outside)
    assert app.region_w.value == "SAH"


def test_app_filters_and_views(app: viewer.Stage1App) -> None:
    app.select(metric="gain_debiased", a=IRF, b=PS, land="land")
    assert all(a in viewer.region_order(REGIONS, "land") for a in [v for _, v in app.region_w.options])
    for view in viewer.VIEWS.values():
        assert app.select(view=view).ok
    assert app.select(fix=True).ok
    blocked = app.select(a=PS, b=PS)  # two equal configurations: the map says so, the tables still draw
    assert blocked.ok
    assert app.select(variable="pr").ok is False and app.last.status in ("missing", "not computed", "no data")
    app.select(variable="tas", land="all", fix=False)


def test_regime_menu_follows_the_metric_scope(app: viewer.Stage1App) -> None:
    app.select(metric="hyst_rmse")
    assert app.group_w.disabled and app.group == "all"
    app.select(metric="rmse", group="recovery")
    assert not app.group_w.disabled and app.group == "recovery"
    assert app.select_point(-100.0, 40.0) == "CNA"
    app.select(group="all")
