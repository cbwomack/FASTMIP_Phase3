"""Stage 2 metrics A1, A2 and A5 on aligned (year, region) arrays; `fastmip.stage2.registry` describes each one.

- A1: bias and RMSE of the emulator mean against the ESM ensemble mean, per region and group (all
  scored years, and each regime), over the control-run noise of that mean.
- A2: position between the idealized anchors, s = (MSE_ps - MSE_emu) / (MSE_ps - MSE_best), only
  in regions where Stage 1 finds the gain of the best form over pattern scaling.
- A1 and A2 also come debiased: the sampling variance of the delivered emulator mean (mc_variance) is
  subtracted from its MSE; the signed value enters pooling and s, and is clipped only before a sqrt.
- A5: share of ESM member values inside the emulator's 5-95 % band (single-member years; and the member-years
  of years with at least MANY_MEMBERS members).

The functions take plain arrays, so the tests need no files. `fastmip.stage2.pipeline` builds the tables.
"""

from __future__ import annotations

import numpy as np

from fastmip import ingest

GROUPS: tuple[str, ...] = ("all", *ingest.REGIME_CODES)
# Fewest years that make a group worth a score (Stage 1: metrics.MIN_GROUP_YEARS).
MIN_GROUP_YEARS = 5
NOMINAL_COVERAGE = 0.90
# Fewest members of a year whose member-years enter the member coverage (provisional; truth.MIN_MEMBERS_SD).
MANY_MEMBERS = 5


def group_masks(scored: np.ndarray, regime: np.ndarray) -> dict[str, np.ndarray]:
    """Return the year masks of the groups: all scored years, and the scored years of each regime."""
    return {"all": scored.copy(), **{name: scored & (regime == code) for name, code in ingest.REGIME_CODES.items()}}


def harmonic_mean(n: np.ndarray) -> float:
    """Return the harmonic mean of member counts (NaN for an empty array)."""
    n = np.asarray(n, float)
    return float(1.0 / np.mean(1.0 / n)) if n.size else np.nan


def noise_floor(control_sd: np.ndarray, n_members: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return the noise sd of the ESM ensemble mean (region,): control sd / sqrt(harmonic mean member count in mask).

    An emulator equal to the forced response has this RMSE against the ensemble mean (Stage 1 noise_sd).
    """
    return np.asarray(control_sd, float) / np.sqrt(harmonic_mean(n_members[mask]))


def mse(truth: np.ndarray, mean: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return the MSE per region over the years of mask; NaN with fewer than MIN_GROUP_YEARS years."""
    if mask.sum() < MIN_GROUP_YEARS:
        return np.full(truth.shape[1], np.nan)
    return np.mean((mean[mask] - truth[mask]) ** 2, axis=0)


def mc_variance(std: np.ndarray | None, n_realisations: int, mask: np.ndarray, n_regions: int) -> np.ndarray:
    """Return the sampling variance of the delivered emulator mean per region, mean(std^2) / n_realisations.

    std is the across-realisation sd (ddof=1) on the scored scale, so std^2 / n is unbiased for the variance of
    the realisation mean (independent realisations). Zeros without std or with one realisation; NaN with fewer
    than MIN_GROUP_YEARS years (as mse).
    """
    if mask.sum() < MIN_GROUP_YEARS:
        return np.full(n_regions, np.nan)
    if std is None or n_realisations <= 1:
        return np.zeros(n_regions)
    return np.mean(std[mask] ** 2, axis=0) / n_realisations


def error_scores(truth: np.ndarray, mean: np.ndarray, mask: np.ndarray, control_sd: np.ndarray,
                 n_members: np.ndarray, mse_mc: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Return the A1 scores per region over the years of mask.

    bias is mean(emulator - truth); rmse and mse as named; noise_sd from noise_floor; the two ratios
    divide bias and RMSE by noise_sd. mse_mc is the sampling variance of the emulator mean (mc_variance;
    None: zeros); mse_debiased = mse - mse_mc is signed, and is clipped at 0 only inside the sqrt of
    rmse_over_noise_debiased. NaN with fewer than MIN_GROUP_YEARS years.
    """
    n_regions = truth.shape[1]
    if mask.sum() < MIN_GROUP_YEARS:
        nan = np.full(n_regions, np.nan)
        return {"n_years": np.full(n_regions, int(mask.sum())), "bias": nan, "mse": nan, "rmse": nan,
                "noise_sd": nan, "bias_over_noise": nan, "rmse_over_noise": nan, "mse_mc": nan,
                "mse_debiased": nan, "rmse_over_noise_debiased": nan}
    m = mse(truth, mean, mask)
    bias = np.mean(mean[mask] - truth[mask], axis=0)
    noise = noise_floor(control_sd, n_members, mask)
    mc = np.zeros(n_regions) if mse_mc is None else np.asarray(mse_mc, float)
    debiased = m - mc
    return {"n_years": np.full(n_regions, int(mask.sum())), "bias": bias, "mse": m, "rmse": np.sqrt(m),
            "noise_sd": noise, "bias_over_noise": bias / noise, "rmse_over_noise": np.sqrt(m) / noise,
            "mse_mc": mc, "mse_debiased": debiased,
            "rmse_over_noise_debiased": np.sqrt(np.clip(debiased, 0.0, None)) / noise}


def pooled_ratio(mse_: np.ndarray, noise: np.ndarray, weights: np.ndarray) -> float:
    """Return sqrt(sum w MSE / sum w noise^2) over the finite regions: the area-weighted RMSE over noise.

    mse_ may be signed (debiased MSE): the regions pool first, and the pooled value is clamped at 0 only
    before the sqrt (a no-op for the raw MSE).
    """
    ok = np.isfinite(mse_) & np.isfinite(noise)
    if not ok.any():
        return np.nan
    w = weights[ok] / weights[ok].sum()
    return float(np.sqrt(max(float(w @ mse_[ok]), 0.0) / (w @ noise[ok] ** 2)))


def anchor_position(mse_ps: np.ndarray, mse_emu: np.ndarray, mse_best: np.ndarray,
                    eligible: np.ndarray) -> np.ndarray:
    """Return s = (MSE_ps - MSE_emu) / (MSE_ps - MSE_best) per region, NaN where not eligible.

    s = 0: as good as pattern scaling; s = 1: as good as the best idealized form; s > 1 is better than
    that in-sample form, s < 0 worse than pattern scaling. A region also drops out when the best form
    is not better than pattern scaling on the scored years (denominator not positive).
    """
    gap = np.asarray(mse_ps, float) - np.asarray(mse_best, float)
    ok = np.asarray(eligible, bool) & np.isfinite(gap) & (gap > 0) & np.isfinite(mse_emu)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok, (mse_ps - mse_emu) / np.where(ok, gap, 1.0), np.nan)


def recentre(members: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Return members (member, year, region) moved so that their mean in each year is centre (year, region).

    The deviations from the member mean are scaled by sqrt(n / (n - 1)), so their variance is unbiased.
    Years with fewer than 2 members are NaN. Coverage of the result tests the band width alone.
    """
    members = np.asarray(members, float)
    n = np.isfinite(members).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nansum(members, 0) / np.where(n > 0, n, 1)
        scale = np.where(n > 1, np.sqrt(n / np.maximum(n - 1, 1)), np.nan)
    return (members - mean[None]) * scale[None] + np.asarray(centre, float)[None]


def coverage(values: np.ndarray, low: np.ndarray, high: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the share (region,) of member values inside [low, high] over the years of mask, and the count used.

    values is (year, region) or (member, year, region); NaN values (no member in that year) do not count.
    """
    values = np.asarray(values, float)
    if values.ndim == 2:
        values = values[None]
    v = values[:, mask]
    finite = np.isfinite(v)
    inside = finite & (v >= low[mask][None]) & (v <= high[mask][None])
    count = finite.sum(axis=(0, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, inside.sum(axis=(0, 1)) / np.maximum(count, 1), np.nan), count
