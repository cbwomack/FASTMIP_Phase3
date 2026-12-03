"""Smoke tests of the cross-run Stage 1 figures (fastmip.stage1.plots.fig_*) on a small synthetic results folder."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import xarray as xr  # noqa: E402
from overshoot_irf.diagnostics import hysteresis_plots as hp  # noqa: E402
from overshoot_irf.diagnostics.hysteresis import ControlPool  # noqa: E402

pytest.importorskip("cartopy")
from fastmip.stage1 import forms, inputs, metrics, plots, stage, surrogates, viewer  # noqa: E402

REGIONS = hp.ar6_regions(viewer.REGIONMASK_CACHE)
ABBREVS = np.array([str(a) for a in REGIONS.abbrevs])
N_REGIONS = len(ABBREVS)
N_SURROGATES = 8


def overshoot(n: int) -> np.ndarray:
    """Return a G that rises, peaks and declines over n years."""
    t = np.arange(n)
    return 2.0 * np.sin(np.pi * t / (1.3 * n)) ** 2


def save_run(folder, esm: str, run: str, family: str, seed: int) -> None:
    """Fit, score and save one synthetic run over the 58 AR6 regions (SSP runs get dAOD and a historical piece)."""
    rng = np.random.default_rng(seed)
    if family == inputs.SSP:
        years = np.arange(1931, 2091)
        segments = [("historical", 1931, 2014), (run, 2015, 2090)]
    else:
        years = np.arange(1, 161)
        segments = [("esm-flat10", 1, 60), (run, 61, 160)]
    n = len(years)
    G = overshoot(n)
    X = forms.kernel_columns(G, (5.0,))
    amp = np.column_stack([np.linspace(1.6, 0.2, N_REGIONS), np.linspace(-0.6, 0.8, N_REGIONS)])
    T = X @ amp.T + rng.normal(0, 0.1, (n, N_REGIONS))
    aod = None
    if family == inputs.SSP:
        aod = np.exp(-((years - 1990) / 25.0) ** 2)[:, None] * rng.uniform(0.02, 0.1, N_REGIONS)
        T = T - 4.0 * aod
    weights = rng.uniform(0.5, 1.5, N_REGIONS)
    weights /= weights.sum()
    ones = np.ones(n, int)
    data = inputs.RunData(esm, run, "tas", years, G, T, ones, ones, segments, ABBREVS, ABBREVS, aod=aod,
                          aod_global=None if aod is None else aod @ weights)
    spec = inputs.RunSpec(esm, run, family, "i1p1f1", ())
    form_list = stage.forms_for(spec)
    fits = {f: forms.fit_form(f, G, T, weights, aod=aod if f in (forms.PS_AOD, forms.IRF_AOD) else None,
                              decade_subsets=[(0,)]) for f in form_list}
    taus = {f: forms.bootstrap_taus(fit, G, T, weights, aod, n_boot=4) for f, fit in fits.items()}
    sf = stage.StageFit(data, fits, taus, weights, aod)
    pool = ControlPool([rng.normal(0, 0.05, 1500)], [rng.normal(0, 0.1, (1500, N_REGIONS))], ["r1"])
    result = surrogates.run_surrogates(fits, G, ones, ones, weights, pool, stage.regime_groups(data), aod,
                                       n_surrogates=N_SURROGATES, decade_subsets=[(0,)], scored=data.scored)
    stage.save(sf, spec, stage.score(sf, spec, pool, result), folder, result=result)


@pytest.fixture(scope="module")
def results(tmp_path_factory) -> viewer.Results:
    """A results folder with a CO2-only run and an SSP run (all four forms)."""
    folder = tmp_path_factory.mktemp("stage1_plots")
    save_run(folder, "MPI-ESM1-2-LR", "ssp119", inputs.SSP, 1)
    save_run(folder, "ACCESS-ESM1-5", "esm-flat10-zec", inputs.CO2, 0)
    return viewer.Results(folder, pd.DataFrame(), dict(zip(ABBREVS, map(str, REGIONS.names))))


def test_rows_order_co2_before_ssp_and_carry_the_member_count(results: viewer.Results) -> None:
    rows = plots.run_rows(results)
    assert [(r.esm, r.run) for r in rows] == [("ACCESS-ESM1-5", "esm-flat10-zec"), ("MPI-ESM1-2-LR", "ssp119")]
    assert rows[0].label == "esm-flat10-zec, ACCESS (1)"
    assert [r.esm for r in plots.aod_rows(results)] == ["MPI-ESM1-2-LR"]


def test_member_periods_follow_the_scored_years_in_time_order() -> None:
    years = np.arange(2000, 2301)
    n_T = np.select([years < 2015, years < 2040, years < 2101], [50, 25, 5], 1)
    ds = xr.Dataset({"n_T": ("year", n_T), "scored": ("year", (years >= 2015).astype(int))}, coords={"year": years})
    periods = plots.member_periods(ds)
    assert periods == [(2015, 2039, 25), (2040, 2100, 5), (2101, 2300, 1)]
    row = plots.RunRow("CanESM5", "ssp534-over", inputs.SSP, True, tuple(n for _, _, n in periods))
    assert row.label == "ssp534-over, CanESM5 (25→5→1)"


def test_class_and_lead_lag_counts_cover_every_region(results: viewer.Results) -> None:
    rows = plots.run_rows(results)
    assert (plots.class_counts(results, rows, "tas").sum(axis=1) == N_REGIONS).all()
    for row in rows:
        assert sum(plots.lead_lag_counts(results, row, "tas")) == N_REGIONS
    by_region = plots.memory_by_region(results, "tas")
    assert len(by_region) == N_REGIONS and by_region.share.between(0, 1).all()
    # The ESM count uses the SSP runs only (MPI ssp119 here); all families give both ESMs.
    assert (by_region.n_esms == 1).all() and by_region.n_esm.between(0, 1).all()
    every = plots.memory_by_region(results, "tas", esm_family=None)
    assert (every.n_esms == 2).all() and every.n_esm.between(0, 2).all()
    assert np.allclose(every.share, by_region.share) and np.allclose(every.effect, by_region.effect)


def test_showcase_region_prefers_flagged_regions(results: viewer.Results) -> None:
    abbrev = plots.showcase_region(results, "ACCESS-ESM1-5", "esm-flat10-zec", "tas")
    t = results.rows("pairwise", "ACCESS-ESM1-5", "esm-flat10-zec", "tas")
    t = t[(t.comparison == plots.MEMORY) & (t.group == "all") & (t.abbrev != metrics.GLOBAL)]
    flagged = t[plots.flags(t.det_a)]
    if len(flagged):
        assert abbrev == flagged.sort_values("effect_over_sigma20").abbrev.iloc[-1]
    else:
        assert abbrev in set(t.abbrev)


@pytest.mark.parametrize("make", [
    plots.fig_gain_vs_noise, plots.fig_detectability_budget, plots.fig_memory_aerosol_overlap,
    plots.fig_residual_ceiling, plots.fig_timescales,
    lambda r: plots.fig_memory_maps(r, regions=REGIONS),
    lambda r: plots.fig_worked_example(r, [("ACCESS-ESM1-5", "esm-flat10-zec", "tas", None),
                                           ("MPI-ESM1-2-LR", "ssp119", "tas", "ARO")]),
])
def test_every_figure_draws_from_saved_results(results: viewer.Results, make) -> None:
    fig = make(results)
    assert isinstance(fig, plt.Figure) and fig.axes
    fig.canvas.draw()
    plt.close(fig)


def test_row_labels_show_on_the_left_panel_only(results: viewer.Results) -> None:
    fig = plots.fig_gain_vs_noise(results)
    left, right = fig.axes[:2]
    assert [t.get_text() for t in left.get_yticklabels()] == [r.label for r in plots.run_rows(results)]
    assert not any(t.get_visible() and t.get_text() for t in right.get_yticklabels())
    plt.close(fig)


def test_gain_figure_starts_at_zero_and_names_the_families(results: viewer.Results) -> None:
    fig = plots.fig_gain_vs_noise(results)
    left, right = fig.axes[:2]
    assert left.get_xlim()[0] == 0 and right.get_xlim()[0] == 0
    families = [plots.FAMILY_NAMES[inputs.CO2], plots.FAMILY_NAMES[inputs.SSP]]
    assert [t.get_text() for t in right.texts if t.get_text() in families] == families
    assert not [t for t in left.texts if t.get_text() in families]
    plt.close(fig)
