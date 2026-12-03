"""Tests of the surrogate sets and the pairwise statistics (small synthetic runs, offline)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from overshoot_irf.diagnostics.hysteresis import ControlPool, control_block_sd

from fastmip.stage1 import attribution, forms, metrics, surrogates

N_YEARS, N_REGIONS, SUBSETS = 200, 4, [(0,)]
ABBREVS = np.array(list("ABCD"))


def pool(sd: float, seed: int = 0) -> ControlPool:
    rng = np.random.default_rng(seed)
    return ControlPool([rng.normal(0, 0.05, 2000)], [rng.normal(0, sd, (2000, N_REGIONS))], ["r1"])


def g_path() -> np.ndarray:
    t = np.arange(N_YEARS)
    return 2.5 * np.sin(np.pi * t / 160) ** 2 * (t < 160) + 0.3 * (t >= 160)


def run_case(T: np.ndarray, G: np.ndarray, ctrl: ControlPool, form_list, aod=None, n_surrogates=40):
    """Fit the forms, draw both surrogate sets and return the pairwise table and the surrogates."""
    w = np.full(N_REGIONS, 1 / N_REGIONS)
    fits = {f: forms.fit_form(f, G, T, w, aod, decade_subsets=SUBSETS) for f in form_list}
    n = np.ones(N_YEARS, int)
    groups = metrics.regimes(G, np.arange(N_YEARS))
    result = surrogates.run_surrogates(fits, G, n, n, w, ctrl, groups, aod, n_surrogates=n_surrogates,
                                       decade_subsets=SUBSETS)
    masks = {"all": np.ones(N_YEARS, dtype=bool), **groups}
    mse = {f: {g: metrics.group_mse(T, fit.fitted, m, w) for g, m in masks.items()} for f, fit in fits.items()}
    sigma = metrics.with_global(control_block_sd(ctrl, 20), w, "rms")
    table = pd.concat([metrics.pairwise_table(c, mse, sigma, ABBREVS, result.null[name], result.alt.get(name),
                                              result.effect_size.get(name))
                       for name, c in attribution.available(fits).items()], ignore_index=True)
    return table, result, mse, w


def one(table: pd.DataFrame, comparison: str = "IRF vs PS", group: str = "all") -> pd.DataFrame:
    return table[(table.comparison == comparison) & (table.group == group)].reset_index(drop=True)


def test_ps_truth_is_not_resolved_as_memory() -> None:
    rng = np.random.default_rng(1)
    G = g_path()
    T = 0.2 + np.outer(G, np.linspace(0.8, 1.6, N_REGIONS)) + rng.normal(0, 0.3, (N_YEARS, N_REGIONS))
    table, result, _, _ = run_case(T, G, pool(0.3), (forms.PS, forms.IRF))
    assert set(result.null) == {"IRF vs PS"} and set(result.alt) == {"IRF vs PS"}
    assert result.null["IRF vs PS"]["all"].shape == (40, N_REGIONS + 1)
    t = one(table)
    assert list(t.abbrev) == [*ABBREVS, "GLOBAL"] and t.det_a.sum() <= 1
    assert abs(t.gain_debiased[:N_REGIONS].mean()) < 0.05  # the gain of noise is removed


def test_strong_memory_is_detected_and_resolved() -> None:
    rng = np.random.default_rng(2)
    G = g_path()
    X = forms.kernel_columns(G, (6.0,))
    T = X @ np.array([[0.2, 0.8]] * N_REGIONS).T * 1.5 + rng.normal(0, 0.05, (N_YEARS, N_REGIONS))
    table, _, _, _ = run_case(T, G, pool(0.05), (forms.PS, forms.IRF))
    t = one(table)
    assert t.det_a.all() and (t.p_a == 1 / 41).all()
    assert (t.resolution == metrics.DETECT_A).all()
    assert (t.effect_E > 0).all() and (t.gain_debiased > 0).all()
    assert (t.mde <= t.effect_size).all() and (t.power > 0.9).all()  # the observed difference is above the MDE
    assert np.isfinite(t.mde_over_sigma20).all() and (t.mde > 0).all()


def test_global_row_aggregates_mse_not_skills() -> None:
    rng = np.random.default_rng(5)
    G = g_path()
    X = forms.kernel_columns(G, (6.0,))
    amp = np.array([[0.1, 0.9], [0.6, 0.4], [1.0, 0.0], [0.3, 0.7]])
    T = X @ amp.T + rng.normal(0, [0.05, 0.4, 0.2, 0.1], (N_YEARS, N_REGIONS))
    table, _, mse, w = run_case(T, G, pool(0.1), (forms.PS, forms.IRF), n_surrogates=10)
    t = one(table)
    expected = 1 - (w @ mse["IRF"]["all"][:N_REGIONS]) / (w @ mse["PS"]["all"][:N_REGIONS])
    assert np.isclose(t.gain.iloc[-1], expected)
    assert not np.isclose(t.gain.iloc[-1], t.gain[:N_REGIONS].mean())


def test_aod_case_gives_six_comparisons_and_alt_for_nested_only() -> None:
    rng = np.random.default_rng(3)
    G = g_path()
    aod = np.outer(np.exp(-((np.arange(N_YEARS) - 100) / 40.0) ** 2), np.linspace(0.05, 0.2, N_REGIONS))
    T = np.outer(G, np.ones(N_REGIONS)) - 3 * aod + rng.normal(0, 0.1, (N_YEARS, N_REGIONS))
    table, result, _, _ = run_case(T, G, pool(0.1), forms.FORMS, aod, n_surrogates=8)
    assert set(result.null) == set(attribution.COMPARISONS)
    assert set(result.alt) == {n for n, c in attribution.COMPARISONS.items() if c.nested}
    assert set(result.effect_size) == set(result.alt)
    assert result.null["IRF vs PS+AOD"]["recovery"].shape[1] == N_REGIONS + 1
    mixed = one(table, "IRF vs PS+AOD")
    assert mixed.mde.isna().all() and mixed.nested.eq(False).all()
    assert (one(table, "PS+AOD vs PS").gain > 0.1).all()  # the aerosol term explains part of the target


def test_p_values_debias_and_critical_quantile() -> None:
    null = np.array([[0.0, 0.5], [0.1, 0.6], [0.2, 0.7]])
    assert np.allclose(metrics.p_upper(np.array([0.15, 0.1]), null), [2 / 4, 1.0])
    assert np.allclose(metrics.p_lower(np.array([0.15, 0.1]), null), [3 / 4, 1 / 4])
    deb, eff = metrics.debias(np.array([0.3, 0.5]), null, np.array([2.0, 2.0]))
    assert np.allclose(deb, [0.2, -0.1]) and np.allclose(eff, [np.sqrt(0.4), 0.0])


def test_minimum_detectable_matches_the_exact_gaussian_answer() -> None:
    """Gaussian gains: the null has mean 0 and sd s; a class difference of lam D adds lam^2 D^2 to the gain."""
    rng = np.random.default_rng(0)
    s, D, S = 0.01, 1.0, 200_000
    null = rng.normal(0, s, (S, 1))
    alt = rng.normal(D ** 2, s, (S, 1))
    mde, power = metrics.minimum_detectable(null, alt, np.array([D]))
    exact = np.sqrt((1.645 + 0.8416) * s) / D
    assert np.isclose(mde[0], exact, rtol=0.02) and power[0] == 1.0
    # A difference at the MDE is detected with power 0.8, in the shift model.
    shifted = rng.normal(mde[0] ** 2, s, (S, 1))
    assert np.isclose(np.mean(shifted > np.quantile(null, 0.95)), 0.8, atol=0.02)
    # No signal in the alternative: not resolvable.
    assert np.isinf(metrics.minimum_detectable(null, null.copy(), np.array([D]))[0][0])
    assert np.isnan(metrics.minimum_detectable(null, alt, np.array([0.0]))[0][0])


def test_resolution_class() -> None:
    det_a = np.array([True, False, False, False, False])
    det_b = np.array([False, True, False, False, False])
    mde = np.array([0.1, 0.1, 0.05, 0.9, np.nan])
    sigma = np.full(5, 0.2)
    cls = metrics.resolution_class(det_a, det_b, mde, sigma)
    assert list(cls) == [metrics.DETECT_A, metrics.DETECT_B, metrics.RESOLVABLE, metrics.UNRESOLVABLE,
                         metrics.NOT_DETECTABLE]


def test_nested_aod_kernel_stays_nested_in_the_surrogates() -> None:
    rng = np.random.default_rng(3)
    G = g_path()
    aod = np.outer(np.exp(-((np.arange(N_YEARS) - 100) / 40.0) ** 2), np.linspace(0.05, 0.2, N_REGIONS))
    T = np.outer(G, np.ones(N_REGIONS)) - 3 * aod + rng.normal(0, 0.1, (N_YEARS, N_REGIONS))
    w = np.full(N_REGIONS, 1 / N_REGIONS)
    fits = {f: forms.fit_form(f, G, T, w, aod, decade_subsets=SUBSETS) for f in (forms.PS, forms.PS_AOD, forms.IRF)}
    fits[forms.IRF_AOD] = forms.fit_nested(forms.IRF_AOD, fits[forms.IRF], G, T, w, aod)
    n = np.ones(N_YEARS, int)
    result = surrogates.run_surrogates(fits, G, n, n, w, pool(0.1), {}, aod, n_surrogates=8, decade_subsets=SUBSETS)
    for name in ("IRF+AOD vs IRF", "IRF+AOD vs PS+AOD"):
        for gains in (result.null[name]["all"], result.alt[name]["all"]):
            assert (gains >= -1e-9).all()  # in sample, a strictly nested richer form never loses


def test_fit_window_reaches_the_surrogate_refits() -> None:
    rng = np.random.default_rng(4)
    G = g_path()
    aod = np.outer(np.exp(-((np.arange(N_YEARS) - 100) / 40.0) ** 2), np.linspace(0.05, 0.2, N_REGIONS))
    T = np.outer(G, np.ones(N_REGIONS)) - 3 * aod + rng.normal(0, 0.1, (N_YEARS, N_REGIONS))
    w = np.full(N_REGIONS, 1 / N_REGIONS)
    window = np.arange(N_YEARS) >= 100
    fits = {f: forms.fit_form(f, G, T, w, aod, decade_subsets=SUBSETS, fit_mask=window)
            for f in (forms.PS, forms.PS_AOD, forms.IRF)}
    fits[forms.IRF_AOD] = forms.fit_nested(forms.IRF_AOD, fits[forms.IRF], G, T, w, aod)
    n = np.ones(N_YEARS, int)
    result = surrogates.run_surrogates(fits, G, n, n, w, pool(0.1), {}, aod, n_surrogates=8, decade_subsets=SUBSETS,
                                       scored=window)
    for name, c in attribution.COMPARISONS.items():
        if c.nested:  # refitted on the window, a nested richer form never loses there
            assert (result.null[name]["all"] >= -1e-9).all() and (result.alt[name]["all"] >= -1e-9).all(), name
