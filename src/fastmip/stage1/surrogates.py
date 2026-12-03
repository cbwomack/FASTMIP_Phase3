"""Surrogates of Stage 1, with the MESMER-O noise machinery.

Stage 1 compares the best in-sample emulator of each class. Two
surrogate sets answer two questions per comparison (A against B, B
simpler or not nested, see fastmip.stage1.attribution):

- null set: the truth is the simpler form (for forms that are not nested,
  PS, which both contain). The gain of A over B on these surrogates is
  what overfitting noise alone produces. It debiases the observed gain
  and gives the p-value, the detectability of the class difference.
- alternative set: the truth is the richer form A. The gain of A over B
  on these surrogates, set against the null, gives the power and the
  minimum detectable effect (MDE): the smallest class difference that
  the available member count can detect. It separates "no difference"
  from "not resolvable".

One surrogate of a run is

    G^s = G~ + mean of n_G(t) global control series
    T^s = truth(G~) + mean of n_T(t) regional control series

with G~ = LOWESS(G) (MESMER-O window), truth(.) the fitted form that is
the truth of the set, and the noise drawn by overshoot_irf
ControlPool.draw (phase-randomised piControl, global and regional noise
from the same years), averaged over the run's member counts
(overshoot_irf _running_member_mean). Both forms of a comparison are
refitted on each surrogate with the same procedure as the real data
(shared tau, the same term selection: per region or per run), so the
selection effect is part of the surrogate distributions. A real fit that
reuses the kernel of another form (forms.fit_nested, IRF+AOD on IRF) is
refitted the same way, on the refit of that form to the same surrogate.
The refits use the fit window of the real fits (FormFit.fit_mask).
All sets of one surrogate share one noise draw.

Gains come per group (all years and the three overshoot regimes) and per
region, with a last GLOBAL entry: the gain of the area-weighted MSE of
all regions. The statistics are in fastmip.stage1.metrics.pairwise_table.
S must exceed R / alpha (610 for 61 regions at alpha 0.10) for one
region to pass the Benjamini-Hochberg flag alone.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from overshoot_irf.diagnostics.hysteresis import ControlPool, HysteresisParams, _running_member_mean, lowess

from fastmip.stage1 import attribution, forms, metrics
from fastmip.stage1.attribution import Comparison
from fastmip.stage1.forms import PS_AOD, IRF_AOD, FormFit

LOWESS_WINDOW = HysteresisParams().window
N_SURROGATES = 750


@dataclass
class SurrogateResult:
    """Surrogate gains per comparison and group, each (S, R + 1) with GLOBAL last.

    null: truth = the simpler form. alt: truth = the richer form (nested
    comparisons only). effect_size: RMS difference of the two truths per
    group, (R + 1,), in the units of the variable.
    """

    null: dict[str, dict[str, np.ndarray]]
    alt: dict[str, dict[str, np.ndarray]]
    effect_size: dict[str, dict[str, np.ndarray]]
    null_dmse: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)  # null MSE_B - MSE_A, absolute units

    @property
    def n_surrogates(self) -> int:
        """Return the number of surrogates."""
        for per_group in self.null.values():
            for gains in per_group.values():
                return gains.shape[0]
        return 0


def _context(fits: Mapping[str, FormFit], G: np.ndarray, aod: np.ndarray | None) -> tuple[np.ndarray, dict]:
    g_tilde = lowess(G, LOWESS_WINDOW)
    truths = {form: forms.evaluate(fit, g_tilde, aod) for form, fit in fits.items()}
    return g_tilde, truths


def class_difference(truth_a: np.ndarray, truth_b: np.ndarray, masks: Mapping[str, np.ndarray],
                     weights: np.ndarray) -> dict[str, np.ndarray]:
    """Return per group the RMS difference of two noise-free series per region, plus GLOBAL (R + 1,)."""
    out = {}
    for group, mask in masks.items():
        mse = metrics.group_mse(truth_a, truth_b, mask, weights)
        out[group] = np.sqrt(mse)
    return out


def _one(args) -> tuple[dict, dict, dict]:
    (s, seed, g_tilde, truths, aod, weights, pool, n_T, n_G, comps, masks, subsets, lags, selection, nested,
     fit_mask) = args
    rng = np.random.default_rng([seed, s])
    k = int(max(n_T.max(), n_G.max()))
    eta_g, eta_r = pool.draw(k, len(g_tilde), rng, "phase")
    G_s = g_tilde + _running_member_mean(eta_g, n_G)
    noise = _running_member_mean(eta_r, n_T)
    fit_cache: dict[tuple[str, str], FormFit] = {}
    cache: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    def fit_of(truth: str, form: str) -> FormFit:
        if (truth, form) not in fit_cache:
            Y = truths[truth] + noise
            a = aod if form in (PS_AOD, IRF_AOD) else None
            if form in nested:
                fit_cache[truth, form] = forms.fit_nested(form, fit_of(truth, nested[form]), G_s, Y, weights, a)
            else:
                fit_cache[truth, form] = forms.fit_form(form, G_s, Y, weights, a, seed=s, decade_subsets=subsets,
                                                        lags=lags, selection=selection, fit_mask=fit_mask)
        return fit_cache[truth, form]

    def mse_of(truth: str, form: str) -> dict[str, np.ndarray]:
        if (truth, form) not in cache:
            Y = truths[truth] + noise
            fitted = fit_of(truth, form).fitted
            cache[truth, form] = {g: metrics.group_mse(Y, fitted, m, weights) for g, m in masks.items()}
        return cache[truth, form]

    null = {name: {g: attribution.gain(mse_of(c.truth, c.a)[g], mse_of(c.truth, c.b)[g]) for g in masks}
            for name, c in comps.items()}
    alt = {name: {g: attribution.gain(mse_of(c.a, c.a)[g], mse_of(c.a, c.b)[g]) for g in masks}
           for name, c in comps.items() if c.nested}
    dmse = {name: {g: mse_of(c.truth, c.b)[g] - mse_of(c.truth, c.a)[g] for g in masks} for name, c in comps.items()}
    return null, alt, dmse


def run_surrogates(fits: Mapping[str, FormFit], G: np.ndarray, n_T: np.ndarray, n_G: np.ndarray,
                   weights: np.ndarray, pool: ControlPool, groups: Mapping[str, np.ndarray],
                   aod: np.ndarray | None = None, n_surrogates: int = N_SURROGATES, seed: int = 0,
                   n_jobs: int = 1, decade_subsets: Sequence[tuple[int, ...]] | None = None,
                   scored: np.ndarray | None = None) -> SurrogateResult:
    """Draw the surrogates of one run and return the null and alternative gains per comparison and group.

    fits holds the real fits (the truths); groups the year masks of the
    regimes (the group "all" is added: the scored years, every year
    without scored). Both forms are refitted on the fit window of the
    real fits; the gains use the masks. The comparisons are those whose forms are all in
    fits: one for a CO2-only run, six with the AOD forms.
    """
    comps = attribution.available(fits)
    masks = {"all": np.ones(len(G), dtype=bool) if scored is None else np.asarray(scored, dtype=bool), **groups}
    g_tilde, truths = _context(fits, G, aod)
    real = next(iter(fits.values()))
    lags, selection, fit_mask = real.lags, real.selection, real.fit_mask  # the rules of the real fit
    nested = {form: fit.nested_in for form, fit in fits.items() if fit.nested_in}
    effect = {name: class_difference(truths[c.a], truths[c.b], masks, weights)
              for name, c in comps.items() if c.nested}
    tasks = [(s, seed, g_tilde, truths, aod, weights, pool, n_T, n_G, comps, masks, decade_subsets, lags, selection,
              nested, fit_mask) for s in range(n_surrogates)]
    if n_jobs > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(n_jobs) as ex:
            out = list(ex.map(_one, tasks, chunksize=max(1, n_surrogates // (4 * n_jobs))))
    else:
        out = [_one(t) for t in tasks]
    null = {name: {g: np.array([o[0][name][g] for o in out]) for g in masks} for name in comps}
    alt = {name: {g: np.array([o[1][name][g] for o in out]) for g in masks} for name, c in comps.items() if c.nested}
    dmse = {name: {g: np.array([o[2][name][g] for o in out]) for g in masks} for name in comps}
    return SurrogateResult(null, alt, effect, dmse)
