"""Tests of the Stage 1 metrics (ENR* scaling, windows) and of the attribution ordering rule."""

from __future__ import annotations

import numpy as np
import pandas as pd
from overshoot_irf.diagnostics.hysteresis import ControlPool

from fastmip.stage1 import attribution, forms, metrics


def white_pool(n_years: int = 4000, n_regions: int = 2, seed: int = 0) -> ControlPool:
    rng = np.random.default_rng(seed)
    return ControlPool([rng.normal(size=n_years)], [rng.normal(size=(n_years, n_regions))], ["r1"])


def test_enr_scales_with_sqrt_member_count() -> None:
    pool = white_pool()
    target = np.zeros((40, 2))
    fit = np.full((40, 2), 0.5)
    mask = np.ones(40, dtype=bool)
    one = metrics.enr_windows(fit, target, np.ones(40, int), pool, mask)
    nine = metrics.enr_windows(fit, target, np.full(40, 9), pool, mask)
    assert one.shape == (2, 2)
    assert np.allclose(nine, 3 * one)
    # sigma of 20-year means of white noise is about 1 / sqrt(20).
    assert np.allclose(one, 0.5 * np.sqrt(20), rtol=0.15)


def test_enr_uses_harmonic_mean_of_members() -> None:
    pool = white_pool()
    n = np.array([1] * 10 + [4] * 10)
    mask = np.ones(20, dtype=bool)
    fit, target = np.ones((20, 2)), np.zeros((20, 2))
    e = metrics.enr_windows(fit, target, n, pool, mask)
    e1 = metrics.enr_windows(fit, target, np.ones(20, int), pool, mask)
    assert np.allclose(e, e1 * np.sqrt(1 / np.mean(1 / n)))


def test_phases_split_sixty_years_after_branch() -> None:
    years = np.arange(1850, 2301)
    p = metrics.phases(years, 2040)
    assert years[p["early"]][-1] == 2100 and years[p["late"]][0] == 2101
    flat = metrics.phases(np.arange(1, 321), 101)
    assert flat["early"].sum() == 161 and flat["late"].sum() == 159


def test_windows_split_runs_and_keep_short_groups() -> None:
    mask = np.zeros(70, dtype=bool)
    mask[:45] = True  # two full windows, 5-year remainder dropped
    mask[50:58] = True  # one short group of 8 years
    w = metrics.windows(mask)
    assert [len(x) for x in w] == [20, 20, 8]
    assert w[2][0] == 50


def test_gains_both_orders_and_their_mean() -> None:
    mse = {"PS": np.array([1.0]), "IRF": np.array([0.5]), "PS+AOD": np.array([0.8]), "IRF+AOD": np.array([0.2])}
    g = attribution.gains(mse).iloc[0]
    assert np.isclose(g.memory_1, 0.5) and np.isclose(g.memory_2, 0.75) and np.isclose(g.memory_avg, 0.625)
    assert np.isclose(g.forcing_1, 0.2) and np.isclose(g.forcing_2, 0.6) and np.isclose(g.forcing_avg, 0.4)
    co2 = attribution.gains({"PS": np.array([1.0]), "IRF": np.array([0.5])}).iloc[0]
    assert np.isclose(co2.memory_1, 0.5) and np.isnan(co2.memory_2) and np.isnan(co2.forcing_1)
    assert np.isclose(co2.memory_avg, 0.5) and np.isnan(co2.forcing_avg)  # the one order that exists


def test_comparisons_follow_the_forms_that_exist() -> None:
    assert list(attribution.available({"PS", "IRF"})) == ["IRF vs PS"]
    assert len(attribution.available(set(forms.FORMS))) == 6
    assert attribution.COMPARISONS["IRF vs PS+AOD"].truth == "PS" and not attribution.COMPARISONS["IRF vs PS+AOD"].nested


def make_errors_case(n_years: int = 60, n_regions: int = 3):
    rng = np.random.default_rng(0)
    target = rng.normal(0, 1, (n_years, n_regions))
    groups = {"ramp_up": np.arange(n_years) < 30, "recovery": np.arange(n_years) >= 30}
    weights = np.array([0.5, 0.3, 0.2])
    return target, groups, weights


def test_error_table_global_row_aggregates_mse_first() -> None:
    target, groups, w = make_errors_case()
    ps = np.zeros_like(target)
    fit = target * np.array([0.1, 0.5, 0.9])  # a different error in each region
    sigma = np.array([0.2, 0.2, 0.2])
    noise = {g: np.full(3, 0.5) for g in ("all", *groups)}
    t = metrics.error_table(fit, target, ps, groups, w, sigma, noise)
    a = t[t.group == "all"].reset_index(drop=True)
    assert list(a.region) == [0, 1, 2, 3]
    mse = np.mean((fit - target) ** 2, axis=0)
    mse_ps = np.mean(target ** 2, axis=0)
    assert np.isclose(a.mse[3], w @ mse) and np.isclose(a.rmse[3], np.sqrt(w @ mse))
    assert np.isclose(a.skill_vs_ps[3], 1 - (w @ mse) / (w @ mse_ps))
    assert not np.isclose(a.skill_vs_ps[3], a.skill_vs_ps[:3].mean())
    assert np.allclose(a.d_rmse_vs_ps[:3], np.sqrt(mse) - np.sqrt(mse_ps))
    assert np.isclose(a.rmse_over_sigma20[0], a.rmse[0] / 0.2) and np.isclose(a.enr_noise[1], a.rmse[1] / 0.5)
    assert set(t.group) == {"all", "ramp_up", "recovery"}


def test_relevance_scales_and_residual_ceiling() -> None:
    pool = white_pool(n_years=4000, n_regions=2)
    n = np.array([4] * 20 + [1] * 20)
    masks = {"all": np.ones(40, dtype=bool), "late": np.arange(40) >= 20}
    sigma, noise = metrics.relevance_scales(pool, n, masks)
    assert np.allclose(sigma, 1 / np.sqrt(20), rtol=0.15)
    # n_eff is the harmonic mean of the member count: 1.6 over all years, 1 in the late group.
    assert np.allclose(noise["late"] / noise["all"], np.sqrt(1.6))
    assert np.allclose(noise["all"], metrics.annual_sd(pool) / np.sqrt(1.6))
    errors = pd.DataFrame({"form": ["PS", "IRF", "PS", "IRF"], "group": "all", "region": [0, 0, 1, 1],
                           "rmse": [0.3, 0.2, 0.5, 0.4], "rmse_over_sigma20": 1.0, "enr_noise": 1.0,
                           "sigma20": 0.1, "noise_sd": 0.1})
    best = metrics.residual_ceiling(errors)
    assert set(best.ceiling_form) == {"IRF"} and list(best.rmse) == [0.2, 0.4]
    errors_aod = pd.concat([errors, errors.assign(form="IRF+AOD", rmse=[0.1, 0.1, 0.2, 0.2])])
    assert set(metrics.residual_ceiling(errors_aod).ceiling_form) == {"IRF+AOD"}


def test_inter_esm_spread_recovers_the_forced_spread_and_removes_noise() -> None:
    """Three ESMs with constant offsets per region: the debiased spread is the sd of the offsets."""
    rng = np.random.default_rng(4)
    offsets = np.array([[0.0, 1.0], [0.5, 2.0], [1.0, 3.0]])
    lengths = (400, 400, 200)
    clean = [np.tile(o, (n, 1)) for o, n in zip(offsets, lengths)]
    ones = [np.ones(n) for n in lengths]
    deb, raw, n_blocks = metrics.inter_esm_spread(clean, [np.zeros(2)] * 3, ones)
    assert n_blocks == 20  # blocks after year 200 hold two ESMs
    var3, var2 = offsets.var(axis=0, ddof=1), offsets[:2].var(axis=0, ddof=1)
    assert np.allclose(deb, np.sqrt((10 * var3 + 10 * var2) / 20)) and np.allclose(deb, raw)
    first = metrics.inter_esm_spread([c[:200] for c in clean], [np.zeros(2)] * 3, [o[:200] for o in ones])
    assert np.allclose(first[0], offsets.std(axis=0, ddof=1)) and np.allclose(first[0], first[1])
    # White noise of sd s per year: a 20-year mean has variance s^2 / 20 = sigma20^2 (n = 1 member).
    s = 0.8
    noisy = [c[:200] + rng.normal(0, s, c[:200].shape) for c in clean]
    sigma20 = np.full(2, s / np.sqrt(20))
    deb, raw, _ = metrics.inter_esm_spread(noisy, [sigma20] * 3, [o[:200] for o in ones])
    assert np.all(raw > deb)
    pure = metrics.inter_esm_spread([rng.normal(0, s, (200, 2)) for _ in range(40)], [sigma20] * 40,
                                    [np.ones(200)] * 40)
    assert np.all(pure[0] ** 2 < 0.15 * pure[1] ** 2)  # pure noise: the debiasing removes most of the variance
    # Fewer than two ESMs: no spread.
    alone = metrics.inter_esm_spread(clean[:1], [np.zeros(2)], ones[:1])
    assert np.isnan(alone[0]).all() and alone[2] == 0


def test_inter_esm_spread_uses_scored_blocks_only() -> None:
    offsets = np.array([[0.0], [1.0]])
    series = [np.vstack([np.full((40, 1), 5.0 * i), np.tile(o, (40, 1))]) for i, o in enumerate(offsets)]
    scored = [np.r_[np.zeros(40, bool), np.ones(40, bool)]] * 2
    ones = [np.ones(80)] * 2
    deb, raw, n = metrics.inter_esm_spread(series, [np.zeros(1)] * 2, ones, scored=scored)
    assert n == 2 and np.allclose(deb, offsets.std(ddof=1))  # the unscored blocks (offset 5) are left out
    assert metrics.inter_esm_spread(series, [np.zeros(1)] * 2, ones)[2] == 4
