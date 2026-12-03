"""Stage 1 metrics: wrappers around the MESMER-O definitions in overshoot_irf.

- Skill against PS and RMSE: overshoot_irf.scoring.skill_score, pointwise_metrics.
- Regimes (ramp-up, recovery, stabilization): overshoot_irf.scoring.overshoot_regimes
  on raw annual G with smooth_window=11 (MESMER-O: "pass smooth_window=11 for raw data").
- Hysteresis error: overshoot_irf.scoring.hysteresis_error, plus the correlation and
  slope of emulated against true hysteresis over the paired G levels.
- sigma_ESM: overshoot_irf.diagnostics.hysteresis.control_block_sd, the sd of
  non-overlapping block means of single control realisations.

ENR* (emulator-to-noise ratio) is not defined in overshoot_irf. Here it is
|mean(fit - ESM)| / (sigma_L / sqrt(n_eff)) per window of L = 20 years, with
n_eff the harmonic mean of the member count over the window.

The adopted Stage 1 metrics (decision 2026-10-08)
live here; fastmip.stage1.registry describes each of them for the outputs and
the viewer:

- ceiling skill: error_table (in-sample RMSE and skill against PS);
- debiased gain, effect E, detectability, power and minimum detectable
  effect: pairwise_table (the surrogate sets come from surrogates);
- relevance scale: sigma_20 and the noise of the target ensemble mean
  (relevance_scales), as ratios in error_table and pairwise_table; the
  inter-ESM spread (inter_esm_spread), added to both tables after all
  ESMs are fitted (fastmip.stage1.stage.add_inter_esm_spread);
- residual ceiling: residual_ceiling (the error of the best form);
- regime split: the group column (ramp_up, recovery, stabilization);
- hysteresis error at matched GMT: hysteresis_table (secondary).

Every table has one row per region and a last row "GLOBAL": the
aggregate over all AR6 regions with the area weights of the fit. For
MSE-based metrics, GLOBAL aggregates the area-weighted MSE first and
derives the skill, gain or RMSE from it; it never averages regional skills.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from overshoot_irf import scoring
from overshoot_irf.diagnostics.hysteresis import ControlPool, HysteresisParams, benjamini_hochberg, control_block_sd

from fastmip.stage1.attribution import Comparison, gain
from fastmip.stage1.forms import IRF, IRF_AOD

WINDOW = 20
SMOOTH = 11
# Shortest group (years) that still gets one window of its own length.
MIN_WINDOW = 5
# Years from the branch to the early/late split: 2040 -> 2100 in ssp534-over.
BRANCH_SPAN = 60
GLOBAL = "GLOBAL"
# False discovery rate of the descriptive Benjamini-Hochberg flags (MESMER-O fdr_alpha).
ALPHA_FDR = HysteresisParams().fdr_alpha
# Minimum detectable effect: one-sided test level and target power.
ALPHA_MDE = 0.05
POWER_MDE = 0.8
# Fewest years that make a group (a regime) worth a score.
MIN_GROUP_YEARS = 5
# A block of the inter-ESM spread needs this many ESMs.
MIN_SPREAD_ESMS = 2
# Resolution classes of a comparison in one region.
DETECT_A, DETECT_B = "detectable, A better", "detectable, B better"
RESOLVABLE, UNRESOLVABLE = "not detectable, resolvable", "not resolvable"
NOT_DETECTABLE, NO_DATA = "not detectable (no MDE)", "no data"


def centred_mean(x: np.ndarray, window: int = SMOOTH) -> np.ndarray:
    """Return the centred running mean along axis 0, over the available years at the ends."""
    return pd.DataFrame(np.asarray(x, dtype=float)).rolling(window, center=True, min_periods=1).mean().values.reshape(np.shape(x))


def regimes(G: np.ndarray, years: np.ndarray) -> dict[str, np.ndarray]:
    """Return the MESMER-O regime masks of one run, split on G smoothed over 11 years."""
    return scoring.overshoot_regimes(G, years, smooth_window=SMOOTH)


def phases(years: np.ndarray, branch_year: int) -> dict[str, np.ndarray]:
    """Return the early and late masks of one run, split BRANCH_SPAN years after its branch.

    early: the chain start to branch_year + BRANCH_SPAN; late: the rest.
    For ssp534-over (branch 2040) the split falls at 2100. The same
    offset applies to every run (decision 2026-10-01), so idealized runs
    get the same split relative to their own branch.
    """
    cut = branch_year + BRANCH_SPAN
    return {"early": years <= cut, "late": years > cut}


def windows(mask: np.ndarray, length: int = WINDOW) -> list[np.ndarray]:
    """Return non-overlapping windows (index arrays) of `length` years inside each run of True.

    A run of True shorter than `length` (but at least MIN_WINDOW years)
    gives one window of its own length. A shorter remainder is dropped.
    """
    out = []
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return out
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    for run in runs:
        if len(run) < length:
            if len(run) >= MIN_WINDOW:
                out.append(run)
            continue
        for start in range(0, len(run) - length + 1, length):
            out.append(run[start:start + length])
    return out


def enr_windows(fit: np.ndarray, target: np.ndarray, n_members: np.ndarray, pool: ControlPool,
                mask: np.ndarray, length: int = WINDOW) -> np.ndarray:
    """Return ENR* (window, region) over the windows of one mask."""
    rows = []
    sigma_cache: dict[int, np.ndarray] = {}
    for w in windows(mask, length):
        L = len(w)
        if L not in sigma_cache:
            sigma_cache[L] = control_block_sd(pool, L)
        n_eff = 1.0 / np.mean(1.0 / n_members[w])
        bias = np.abs(np.mean(fit[w] - target[w], axis=0))
        rows.append(bias / (sigma_cache[L] / np.sqrt(n_eff)))
    return np.array(rows) if rows else np.empty((0, target.shape[1]))


def enr_table(fit: np.ndarray, target: np.ndarray, n_members: np.ndarray, pool: ControlPool,
              groups: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """Return ENR* per group and region: mean, max, the share of windows above 1, and the window count."""
    frames = []
    for name, mask in groups.items():
        e = enr_windows(fit, target, n_members, pool, mask)
        n = e.shape[0]
        frames.append(pd.DataFrame({
            "group": name, "region": np.arange(target.shape[1]), "n_windows": n,
            "enr_mean": e.mean(0) if n else np.nan, "enr_max": e.max(0) if n else np.nan,
            "enr_gt1": (e > 1).mean(0) if n else np.nan,
        }))
    return pd.concat(frames, ignore_index=True)


def annual_sd(pool: ControlPool) -> np.ndarray:
    """Return per region the sd of the annual control values (all control members pooled)."""
    return np.concatenate(pool.regional).std(axis=0, ddof=1)


def relevance_scales(pool: ControlPool, n_members: np.ndarray, groups: Mapping[str, np.ndarray],
                     length: int = WINDOW) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return sigma_20 (region,) and the noise of the target ensemble mean per group (region,).

    sigma_20 is the sd of 20-year control means: the relevance scale of a
    difference between emulator classes. The noise of the target is the
    annual control sd divided by sqrt(n_eff), n_eff the harmonic mean of
    the member count in the group: an emulator that is perfect in sample
    has this RMSE, so RMSE / noise = 1 is the noise floor of that group.
    """
    sigma = control_block_sd(pool, length)
    annual = annual_sd(pool)
    noise = {}
    for name, mask in groups.items():
        n_eff = 1.0 / np.mean(1.0 / n_members[mask]) if mask.any() else np.nan
        noise[name] = annual / np.sqrt(n_eff)
    return sigma, noise


def inter_esm_spread(series: Sequence[np.ndarray], sigma20: Sequence[np.ndarray], n_members: Sequence[np.ndarray],
                     block: int = WINDOW, min_esms: int = MIN_SPREAD_ESMS,
                     scored: Sequence[np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """Return the inter-ESM spread of one run per region: (debiased, raw, number of blocks).

    series holds one target (year, R) per ESM, aligned at the first year
    of its chain (index 0 = the preindustrial start); the lengths may
    differ. Each series is cut into blocks of `block` years from index 0.
    A block counts when at least min_esms ESMs cover it. Per block, the
    raw spread is the sample variance across ESMs (ddof 1) of the block
    means. The raw spread is the root of its mean over blocks. The
    debiased spread first subtracts the mean noise variance of a block
    mean, sigma20_e^2 / n_eff,e (n_eff the harmonic mean of the member
    count in the block), and floors the difference at 0 after the mean
    over blocks (a floor per block would bias pure noise upward).
    sigma20 and n_members hold one array per ESM; scored (optional, one
    bool array per ESM) keeps an ESM in a block only if the block lies
    inside its scored years.
    """
    n_regions = series[0].shape[1]
    n_blocks = max(len(s) for s in series) // block
    raw, noise = [], []
    for b in range(n_blocks):
        sl = slice(b * block, (b + 1) * block)
        idx = [e for e, s in enumerate(series) if len(s) >= (b + 1) * block
               and (scored is None or scored[e][sl].all())]
        if len(idx) < min_esms:
            continue
        means = np.stack([series[e][sl].mean(axis=0) for e in idx])
        raw.append(means.var(axis=0, ddof=1))
        noise.append(np.stack([sigma20[e] ** 2 * np.mean(1.0 / n_members[e][sl]) for e in idx]).mean(axis=0))
    if not raw:
        return np.full(n_regions, np.nan), np.full(n_regions, np.nan), 0
    var, var_noise = np.mean(raw, axis=0), np.mean(noise, axis=0)
    return np.sqrt(np.maximum(var - var_noise, 0.0)), np.sqrt(var), len(raw)


def with_global(x: np.ndarray, weights: np.ndarray, rule: str = "mean") -> np.ndarray:
    """Append the GLOBAL entry to a per-region array: the area-weighted mean, or the root of the weighted mean square."""
    x = np.asarray(x, float)
    g = weights @ x if rule == "mean" else np.sqrt(weights @ (x ** 2))
    return np.append(x, g)


def group_mse(target: np.ndarray, fitted: np.ndarray, mask: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return the MSE per region over the years of a mask, plus the area-weighted GLOBAL MSE (R + 1,).

    NaN when the mask holds fewer than MIN_GROUP_YEARS years.
    """
    if mask.sum() < MIN_GROUP_YEARS:
        return np.full(target.shape[1] + 1, np.nan)
    mse = np.mean((fitted[mask] - target[mask]) ** 2, axis=0)
    return np.append(mse, weights @ mse)


def error_table(fit: np.ndarray, target: np.ndarray, ps_fit: np.ndarray, groups: Mapping[str, np.ndarray],
                weights: np.ndarray, sigma20: np.ndarray, noise: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """Return the ceiling skill of one form per group and region, plus a GLOBAL row (region = R).

    Columns: rmse, bias, mse, skill_vs_ps (1 - MSE / MSE_PS), d_rmse_vs_ps
    (RMSE - RMSE_PS, in the units of the variable), rmse_over_sigma20,
    enr_noise (RMSE over the noise of the target), and the scales
    sigma20 and noise_sd. The group "all" covers every year unless groups
    holds its own "all" (the scored years). GLOBAL
    aggregates the area-weighted MSE first (skill and RMSE follow from
    it); its bias is area-weighted, its scales are root-mean-square.
    """
    n_regions = target.shape[1]
    groups = {"all": np.ones(len(target), dtype=bool), **groups}  # a group "all" in groups (the scored years) wins
    frames = []
    for name, mask in groups.items():
        m = [scoring.pointwise_metrics(target[:, r], fit[:, r], mask) for r in range(n_regions)]
        base = [scoring.pointwise_metrics(target[:, r], ps_fit[:, r], mask) for r in range(n_regions)]
        mse = with_global(np.array([x["mse"] for x in m]), weights)
        mse_ps = with_global(np.array([x["mse"] for x in base]), weights)
        bias = with_global(np.array([x["bias"] for x in m]), weights)
        sigma = with_global(sigma20, weights, "rms")
        floor = with_global(noise[name], weights, "rms") if name in noise else np.full(n_regions + 1, np.nan)
        rmse, rmse_ps = np.sqrt(mse), np.sqrt(mse_ps)
        with np.errstate(invalid="ignore", divide="ignore"):
            frames.append(pd.DataFrame({
                "group": name, "region": np.arange(n_regions + 1), "n_years": m[0]["n_samples"],
                "rmse": rmse, "bias": bias, "mse": mse,
                "skill_vs_ps": [scoring.skill_score(a, b) for a, b in zip(mse, mse_ps)],
                "d_rmse_vs_ps": rmse - rmse_ps,
                "sigma20": sigma, "rmse_over_sigma20": rmse / sigma,
                "noise_sd": floor, "enr_noise": rmse / floor,
            }))
    return pd.concat(frames, ignore_index=True)


def residual_ceiling(errors: pd.DataFrame) -> pd.DataFrame:
    """Return the error left after the best form: IRF+AOD where it exists, else IRF.

    This is the irreducible error of GMT(+AOD)-driven emulators (research
    question Q1). errors holds the error_table rows of all forms (column
    form). Columns: ceiling_form, rmse, rmse_over_sigma20, enr_noise
    per group and region.
    """
    best = IRF_AOD if (errors.form == IRF_AOD).any() else IRF
    cols = ["group", "region", "rmse", "rmse_over_sigma20", "enr_noise", "sigma20", "noise_sd"]
    return errors[errors.form == best][cols].assign(ceiling_form=best).reset_index(drop=True)


def hysteresis_table(G: np.ndarray, years: np.ndarray, target: np.ndarray, fit: np.ndarray,
                     weights: np.ndarray | None = None) -> pd.DataFrame:
    """Return the MESMER-O paired-crossing hysteresis error per region, with correlation and slope.

    G, the target and the fit are smoothed with the same 11-year centred
    mean first, so the pairing at matched G compares climate, not weather.
    slope is the least-squares slope of emulated on true hysteresis. With
    weights, a GLOBAL row follows (region = R): the area-weighted
    root-mean-square of the regional hysteresis errors and of the true
    hysteresis; its correlation and slope are NaN.
    """
    Gs, Ts, Fs = centred_mean(G), centred_mean(target), centred_mean(fit)
    rows = []
    for r in range(target.shape[1]):
        h = scoring.hysteresis_error(Gs, years, Ts[:, r], Fs[:, r], smooth_window=1)
        true, emu = np.asarray(h["true_hysteresis"]), np.asarray(h["emulated_hysteresis"])
        corr = slope = np.nan
        if true.size > 2 and np.std(true) > 0:
            corr = float(np.corrcoef(true, emu)[0, 1]) if np.std(emu) > 0 else np.nan
            slope = float(np.polyfit(true, emu, 1)[0])
        rows.append({"region": r, "n_levels": h["n_levels"], "hyst_rmse": h["rmse"], "hyst_bias": h["bias"],
                     "hyst_corr": corr, "hyst_slope": slope,
                     "true_hyst_rms": float(np.sqrt(np.mean(true ** 2))) if true.size else np.nan})
    table = pd.DataFrame(rows)
    if weights is not None:
        glob = {"region": len(rows), "n_levels": np.nan, "hyst_bias": np.nan, "hyst_corr": np.nan, "hyst_slope": np.nan}
        for col in ("hyst_rmse", "true_hyst_rms"):
            v = table[col].to_numpy(float)
            glob[col] = float(np.sqrt(np.nansum(weights * v ** 2) / weights[np.isfinite(v)].sum())) if np.isfinite(v).any() else np.nan
        table = pd.concat([table, pd.DataFrame([glob])], ignore_index=True)
    return table


def hysteresis_curves(G: np.ndarray, years: np.ndarray, target: np.ndarray, fit: np.ndarray,
                      region: int) -> dict[str, np.ndarray]:
    """Return the paired-crossing curves of one region (levels, true and emulated hysteresis)."""
    h = scoring.hysteresis_error(centred_mean(G), years, centred_mean(target)[:, region],
                                 centred_mean(fit)[:, region], smooth_window=1)
    return {k: np.asarray(h[k]) for k in ("levels", "true_hysteresis", "emulated_hysteresis")}


def region_bic(sse: np.ndarray, n_years: int, k_per_region: int) -> np.ndarray:
    """Return the BIC of each region: N ln(SSE/N) + k ln N, with the region's own parameters only.

    The shared timescales belong to the run (see forms.run_bic), not to a region.
    """
    return n_years * np.log(np.maximum(sse, 1e-300) / n_years) + k_per_region * np.log(n_years)


# --- pairwise metrics: debiased gain, detectability, power and minimum detectable effect ---------


def p_upper(observed: np.ndarray, null: np.ndarray) -> np.ndarray:
    """Return the Monte Carlo p-value that A is better than noise gives: (1 + #{null >= observed}) / (1 + S)."""
    return (1 + np.sum(null >= observed[None, :], axis=0)) / (1 + null.shape[0])


def p_lower(observed: np.ndarray, null: np.ndarray) -> np.ndarray:
    """Return the Monte Carlo p-value that B is better than noise gives: (1 + #{null <= observed}) / (1 + S)."""
    return (1 + np.sum(null <= observed[None, :], axis=0)) / (1 + null.shape[0])


def debias(observed: np.ndarray, null: np.ndarray, mse_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the debiased gain and the effect E (units of the variable).

    The debiased gain is the observed gain minus the mean gain of the
    simpler form's surrogates: the gain that overfitting noise alone
    produces. E = sqrt(max(debiased gain, 0) MSE_B) is the RMS that A adds
    beyond that, with the noise part removed in squared terms (MESMER-O
    memory_to_eps).
    """
    debiased = observed - null.mean(axis=0)
    with np.errstate(invalid="ignore"):
        return debiased, np.sqrt(np.clip(debiased, 0, None) * mse_b)


def minimum_detectable(null: np.ndarray, alt: np.ndarray, effect_size: np.ndarray,
                       alpha: float = ALPHA_MDE, power: float = POWER_MDE) -> tuple[np.ndarray, np.ndarray]:
    """Return the minimum detectable effect and the power at the observed class difference.

    null (S, R) are the gains of surrogates whose truth is the simpler form;
    alt (S, R) those whose truth is the richer form. effect_size (R,) is the
    RMS difference of the two truths in the units of the variable: the
    class difference of the alt world, D.

    Shift model: a class difference of lambda D adds lambda^2 Delta to the
    gain, with Delta = mean(alt) - mean(null) the signal at lambda = 1, and
    the gain keeps the spread of the alt surrogates. The test passes when
    the gain exceeds the (1 - alpha) quantile of the null, crit. A share
    `power` of the surrogates passes when
    mean(null) + lambda^2 Delta + q >= crit, with q the (1 - power)
    quantile of the centred alt gains. Solving for lambda gives
    MDE = D sqrt(max(crit - mean(null) - q, 0) / Delta). It is inf when
    Delta <= 0 (the alt surrogates show no signal) and NaN without a class
    difference. power_at_size is the share of alt surrogates above crit.
    """
    m0 = null.mean(axis=0)
    signal = alt.mean(axis=0) - m0
    crit = np.quantile(null, 1 - alpha, axis=0)
    q = np.quantile(alt - alt.mean(axis=0, keepdims=True), 1 - power, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        lam = np.sqrt(np.clip(crit - m0 - q, 0, None) / np.where(signal > 0, signal, 1.0))
        mde = np.where(signal > 0, effect_size * lam, np.inf)
    mde = np.where(np.isfinite(effect_size) & (effect_size > 0), mde, np.nan)
    return mde, np.mean(alt > crit[None, :], axis=0)


def resolution_class(det_a: np.ndarray, det_b: np.ndarray, mde: np.ndarray, sigma20: np.ndarray,
                     relevance: float = 1.0) -> np.ndarray:
    """Return the class of each region for the map.

    detectable (A or B better), else "not detectable, resolvable" when the
    MDE is finite and at most relevance x sigma_20, else "not resolvable"
    (the data cannot detect a difference of the relevance scale); "not
    detectable (no MDE)" where no MDE exists (forms that are not nested).
    """
    resolvable = np.isfinite(mde) & (mde <= relevance * sigma20)
    unresolvable = ~np.isnan(mde) & ~resolvable
    return np.select([det_a, det_b, resolvable, unresolvable],
                     [DETECT_A, DETECT_B, RESOLVABLE, UNRESOLVABLE], NOT_DETECTABLE).astype(object)


def pairwise_table(comp: Comparison, mse: Mapping[str, Mapping[str, np.ndarray]], sigma20: np.ndarray,
                   abbrevs: np.ndarray, null: Mapping[str, np.ndarray] | None = None,
                   alt: Mapping[str, np.ndarray] | None = None,
                   effect_size: Mapping[str, np.ndarray] | None = None,
                   null_dmse: Mapping[str, np.ndarray] | None = None) -> pd.DataFrame:
    """Return the metrics of one comparison per group and region, plus the GLOBAL row.

    mse is {form: {group: MSE (R + 1,)}} of the real data; sigma20 (R + 1,)
    holds the regional sigma_20 and the GLOBAL one (with_global, rms). null and alt
    are {group: gains (S, R + 1)} of the two surrogate sets (the truth is
    the simpler form, and the richer form, respectively); effect_size is
    {group: RMS difference of the two truths (R + 1,)}. Without
    surrogates only the observed columns are filled.

    Columns: gain (1 - MSE_A / MSE_B), delta_rmse (RMSE_A - RMSE_B),
    null_mean, null_sd, gain_debiased, effect_E, gain_debiased_abs and
    effect_E_abs (the same two with the null subtracted as an absolute MSE
    difference; only with null_dmse), p_a and p_b (A or B better
    than noise gives), det_a and det_b (Benjamini-Hochberg over the
    regions at ALPHA_FDR, descriptive; GLOBAL is one raw test at that
    level), effect_size, power, mde, mde_over_sigma20, gain_over_sigma20,
    resolution (see resolution_class).
    """
    n_regions = len(sigma20) - 1
    names = np.append(abbrevs, GLOBAL)
    frames = []
    for group in mse[comp.a]:
        a, b = mse[comp.a][group], mse[comp.b][group]
        g = gain(a, b)
        out = {"comparison": comp.name, "a": comp.a, "b": comp.b, "nested": comp.nested, "group": group,
               "region": np.arange(n_regions + 1), "abbrev": names, "gain": g,
               "delta_rmse": np.sqrt(a) - np.sqrt(b)}
        s = sigma20
        n = null.get(group) if null else None
        if n is not None and np.isfinite(n).any():
            deb, eff = debias(g, n, b)
            pa, pb = p_upper(g, n), (p_lower(g, n) if not comp.nested else np.full(n_regions + 1, np.nan))
            det_a = np.append(benjamini_hochberg(pa[:n_regions], ALPHA_FDR), pa[n_regions] <= ALPHA_FDR) & (g > 0)
            det_b = np.append(benjamini_hochberg(pb[:n_regions], ALPHA_FDR), pb[n_regions] <= ALPHA_FDR) & (g < 0)
            d = null_dmse.get(group) if null_dmse else None
            if d is not None:  # debiasing in absolute units: no 1 / MSE_B factor in the null
                excess = (b - a) - d.mean(axis=0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    out |= {"gain_debiased_abs": np.where(b > 0, excess / b, np.nan), "effect_E_abs": np.sqrt(np.clip(excess, 0, None))}
            out |= {"null_mean": n.mean(axis=0), "null_sd": n.std(axis=0, ddof=1), "gain_debiased": deb,
                    "effect_E": eff, "p_a": pa, "p_b": pb, "det_a": det_a, "det_b": det_b}
        else:
            nan = np.full(n_regions + 1, np.nan)
            out |= {k: nan for k in ("null_mean", "null_sd", "gain_debiased", "effect_E", "p_a", "p_b")}
            out |= {"det_a": np.zeros(n_regions + 1, bool), "det_b": np.zeros(n_regions + 1, bool)}
        size = effect_size.get(group) if effect_size else None
        al = alt.get(group) if alt else None
        if n is not None and al is not None and size is not None and comp.nested:
            mde, power = minimum_detectable(n, al, size)
        else:
            mde, power = np.full(n_regions + 1, np.nan), np.full(n_regions + 1, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            out |= {"effect_size": size if size is not None else np.full(n_regions + 1, np.nan),
                    "power": power, "mde": mde, "sigma20": s, "mde_over_sigma20": mde / s,
                    "effect_over_sigma20": out.get("effect_E", np.nan) / s}
        out["resolution"] = resolution_class(out["det_a"], out["det_b"], mde, s)
        frames.append(pd.DataFrame(out))
    return pd.concat(frames, ignore_index=True)
