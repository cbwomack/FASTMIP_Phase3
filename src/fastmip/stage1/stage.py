"""Fit the Stage 1 forms to one ESM x run x variable, score them, and save one file group.

Output under results/stage1/ (notebooks read these files and never fit):

    fits/{esm}_{run}_{variable}.nc            target, G, member counts, fitted series, parameters, tau
    fits/{esm}_{run}_{variable}_surrogates.nc  null and alternative gains, all years (surrogate, region + GLOBAL)
    metrics/{esm}_{run}_{variable}_errors.csv  ceiling skill per form, group, region: RMSE, skill and delta RMSE
                                              against PS, ratios to sigma_20 and to the noise of the target
    metrics/{esm}_{run}_{variable}_ceiling.csv residual ceiling: the error of the best form
    metrics/{esm}_{run}_{variable}_pairwise.csv every comparison of two forms per group and region: gain,
                                              debiased gain, effect E, detectability, power, MDE, class
    metrics/{esm}_{run}_{variable}_orders.csv  both orders of memory and forcing and their mean
    metrics/{esm}_{run}_{variable}_enr.csv     ENR* per form, group and region
    metrics/{esm}_{run}_{variable}_hyst.csv    hysteresis error per form and region
    metrics/{esm}_{run}_{variable}_fit.csv     BIC, parameter count, conditioning per form and region
    metrics/{esm}_{run}_{variable}_tau.csv     shared tau with bootstrap range and identification

Every form is fitted in every region and every comparison is reported: no
gate selects regions. Region = R (abbrev GLOBAL) is the area-weighted
aggregate (fastmip.stage1.registry). Training and test data are the same.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from fastmip import paths
from fastmip.esm.config import DataRoots
from fastmip.stage1 import attribution, forms, inputs, metrics, surrogates
from fastmip.stage1.forms import FormFit, TauUncertainty

RESULTS = paths.RESULTS_STAGE1
# Share of regions above which a fit counts as failed or ill-conditioned (stop and ask).
MAX_BAD_SHARE = 0.10


@dataclass
class StageFit:
    """All fits of one ESM x run x variable."""

    run: inputs.RunData
    fits: dict[str, FormFit]
    taus: dict[str, TauUncertainty | None]
    weights: np.ndarray
    aod: np.ndarray | None = None


def forms_for(spec: inputs.RunSpec, with_aod: bool | None = None) -> tuple[str, ...]:
    """Return the forms of a run: all four with dAOD, PS and IRF otherwise (CO2-only runs, MIROC6)."""
    with_aod = spec.family == inputs.SSP if with_aod is None else with_aod
    return forms.FORMS if with_aod else (forms.PS, forms.IRF)


AOD_PREDICTORS: tuple[str, ...] = ("local", "global")


def aod_predictor(run: inputs.RunData, aod: str = "local") -> np.ndarray | None:
    """Return the dAOD predictor of a run: per region ("local", the main one) or the global mean ("global").

    Both use the 1850-1900 historical baseline. None for runs without AOD.
    """
    if aod not in AOD_PREDICTORS:
        raise ValueError(f"Unknown AOD predictor {aod!r}; use one of {AOD_PREDICTORS}.")
    return run.aod if aod == "local" else run.aod_global


def fit_run(roots: DataRoots, spec: inputs.RunSpec, variable: str, n_boot: int = 200,
            n_jobs: int = 1, seed: int = 0, aod: str = "local", lags: str = forms.LAGS,
            selection: str = forms.SELECTION, aod_kernel: str = forms.AOD_KERNEL,
            fit_window: str = forms.FIT_WINDOW) -> StageFit:
    """Load one run and fit its forms.

    aod is "local" (dAOD per region, the main predictor) or "global"
    (sensitivity); lags is the sign rule of the kernel amplitudes
    (forms.LAG_RULES); selection says who selects the kernel terms
    (forms.SELECTIONS: each region, the main rule, or the run);
    aod_kernel "irf" (main) gives IRF+AOD the tau and terms of IRF, so
    its tau uncertainty is that of IRF; "own" refits them (forms.AOD_KERNELS);
    fit_window "scored" (main) fits on the scored years only, "chain" on
    every year (forms.FIT_WINDOWS; the kernel uses every year of G).
    """
    if aod_kernel not in forms.AOD_KERNELS:
        raise ValueError(f"Unknown AOD kernel {aod_kernel!r}; use one of {forms.AOD_KERNELS}.")
    if fit_window not in forms.FIT_WINDOWS:
        raise ValueError(f"Unknown fit window {fit_window!r}; use one of {forms.FIT_WINDOWS}.")
    run = inputs.load_run(roots, spec, variable)
    lat, lon = _g025_axes(roots, spec)
    weights = inputs.region_areas(lat, lon)
    predictor = aod_predictor(run, aod)
    fit_mask = run.scored if fit_window == "scored" else None
    fits, taus = {}, {}
    for form in forms_for(spec, run.aod is not None):  # IRF comes before IRF+AOD
        if form == forms.IRF_AOD and aod_kernel == "irf":
            fits[form] = forms.fit_nested(form, fits[forms.IRF], run.G, run.T, weights, predictor)
            taus[form] = taus[forms.IRF]
            continue
        fits[form] = forms.fit_form(form, run.G, run.T, weights, predictor, seed=seed, lags=lags,
                                     selection=selection, fit_mask=fit_mask)
        taus[form] = forms.bootstrap_taus(fits[form], run.G, run.T, weights, predictor,
                                          n_boot=n_boot, seed=seed, n_jobs=n_jobs)
    return StageFit(run, fits, taus, weights, predictor)


def _g025_axes(roots: DataRoots, spec: inputs.RunSpec) -> tuple[np.ndarray, np.ndarray]:
    path = inputs.regional_path(roots, "tas", spec.esm, spec.run, spec.variant, "g025")
    with xr.open_dataset(path) as ds:
        return ds.lat.values, ds.lon.values


def quality(sf: StageFit) -> pd.DataFrame:
    """Return the share of regions per form with a failed fit (non-finite) or an ill-conditioned design."""
    rows = []
    for form, fit in sf.fits.items():
        failed = ~np.isfinite(fit.sse) | ~np.isfinite(fit.beta1)
        ill = fit.cond > forms.MAX_COND
        rows.append({"form": form, "failed_share": failed.mean(), "ill_share": ill.mean(),
                     "stop": bool(failed.mean() > MAX_BAD_SHARE or ill.mean() > MAX_BAD_SHARE)})
    return pd.DataFrame(rows)


def _tag(sf: StageFit, suffix: str = "") -> str:
    return f"{sf.run.esm}_{sf.run.run}_{sf.run.variable}{suffix}"


def to_dataset(sf: StageFit, spec: inputs.RunSpec) -> xr.Dataset:
    """Return the fit file of one ESM x run x variable."""
    run, form_names = sf.run, list(sf.fits)
    m = len(forms.DECADES)
    tau = np.full((len(form_names), m), np.nan)
    tau_p05, tau_p50, tau_p95 = tau.copy(), tau.copy(), tau.copy()
    identified = np.zeros((len(form_names), m), dtype=np.int8) - 1  # -1: not used
    selected = np.zeros((len(form_names), run.T.shape[1], m), dtype=np.int8)
    for i, form in enumerate(form_names):
        fit, unc = sf.fits[form], sf.taus[form]
        selected[i] = fit.selected
        for j, d in enumerate(fit.decades):
            tau[i, d] = fit.taus[j]
            if unc is not None:
                tau_p05[i, d], tau_p50[i, d], tau_p95[i, d] = unc.p05[j], unc.p50[j], unc.p95[j]
                identified[i, d] = int(unc.identified[j])
    stack = lambda attr: np.stack([getattr(sf.fits[f], attr) for f in form_names])
    ds = xr.Dataset(
        {
            "target": (("year", "region"), run.T),
            "G": ("year", run.G),
            "n_T": ("year", run.n_T), "n_G": ("year", run.n_G),
            "fitted": (("form", "year", "region"), stack("fitted")),
            "beta0": (("form", "region"), stack("beta0")),
            "beta1": (("form", "region"), stack("beta1")),
            "beta2": (("form", "region"), stack("beta2")),
            "amplitude": (("form", "region", "term"), stack("amplitudes")),
            "kernel_coef": (("form", "region", "term"), stack("kernel_coef")),
            "term_selected": (("form", "region", "decade"), selected),
            "sse": (("form", "region"), stack("sse")),
            "cond": (("form", "region"), stack("cond")),
            "bic_run": ("form", np.array([sf.fits[f].bic for f in form_names])),
            "tau": (("form", "decade"), tau), "tau_p05": (("form", "decade"), tau_p05),
            "tau_p50": (("form", "decade"), tau_p50), "tau_p95": (("form", "decade"), tau_p95),
            "tau_identified": (("form", "decade"), identified),
            "area_weight": ("region", sf.weights),
            "scored": ("year", run.scored.astype(np.int8)),
        },
        coords={"year": run.years, "region": np.arange(run.T.shape[1]), "form": form_names,
                "term": ["delta", "tau1", "tau2", "tau3"], "decade": ["1-10", "10-100", "100-1000"],
                "abbrevs": ("region", run.abbrevs), "names": ("region", run.names)},
        attrs={
            "esm": run.esm, "run": run.run, "variable": run.variable, "units": inputs.UNITS[run.variable],
            "family": spec.family, "main_analysis": int(spec.main), "variant": spec.variant,
            "segments": json.dumps(run.segments), "control": spec.control,
            "candidates": json.dumps({f: sf.fits[f].candidates for f in form_names}),
            "note": spec.note,
            "lags": next(iter(sf.fits.values())).lags,
            "unscored_pieces": " ".join(inputs.UNSCORED_PIECES),
            "selection": next(iter(sf.fits.values())).selection,
            "aod_kernel": (("irf" if sf.fits[forms.IRF_AOD].nested_in else "own") if forms.IRF_AOD in sf.fits
                           else "none"),
            "fit_window": "scored" if any(f.fit_mask is not None for f in sf.fits.values()) else "chain",
            "history": f"{time.strftime('%Y-%m-%d')}: fastmip_stage1",
        },
    )
    if run.aod is not None:
        ds["aod"] = (("year", "region"), run.aod)
        ds["aod_global"] = ("year", run.aod_global)
    return ds


def regime_groups(run: inputs.RunData) -> dict[str, np.ndarray]:
    """Return the year masks of the pairwise groups: the three overshoot regimes, inside the scored years.

    The regimes come from the whole G; only their scored years count (the
    group "all" is the scored years, RunData.scored).
    """
    return {name: mask & run.scored for name, mask in metrics.regimes(run.G, run.years).items()}


def simulate(sf: StageFit, pool, n_surrogates: int = surrogates.N_SURROGATES, n_jobs: int = 1,
             seed: int = 0) -> surrogates.SurrogateResult | None:
    """Draw the null and alternative surrogates of one ESM x run x variable (None for n_surrogates = 0)."""
    if n_surrogates <= 0:
        return None
    run = sf.run
    return surrogates.run_surrogates(sf.fits, run.G, run.n_T, run.n_G, sf.weights, pool, regime_groups(run), sf.aod,
                                     n_surrogates=n_surrogates, seed=seed, n_jobs=n_jobs, scored=run.scored)


def score(sf: StageFit, spec: inputs.RunSpec, pool, result: surrogates.SurrogateResult | None = None
          ) -> dict[str, pd.DataFrame]:
    """Return the metric tables of one ESM x run x variable.

    result holds the surrogates (simulate); without it the pairwise table
    has the observed columns only.
    """
    run = sf.run
    regimes = regime_groups(run)
    scored = run.scored
    groups = {**regimes, **{k: m & scored for k, m in metrics.phases(run.years, run.branch_year).items()}}
    masks = {"all": scored, **groups}
    sigma20, noise = metrics.relevance_scales(pool, run.n_T, masks)
    ps = sf.fits[forms.PS].fitted
    keys = {"esm": run.esm, "run": run.run, "variable": run.variable}
    errors, enr, hyst, fit_rows, tau_rows = [], [], [], [], []
    for form, fit in sf.fits.items():
        e = metrics.error_table(fit.fitted, run.T, ps, masks, sf.weights, sigma20, noise)
        errors.append(e.assign(form=form))
        enr.append(metrics.enr_table(fit.fitted, run.T, run.n_T, pool, groups).assign(form=form))
        hyst.append(metrics.hysteresis_table(run.G[scored], run.years[scored], run.T[scored], fit.fitted[scored],
                                             sf.weights).assign(form=form))
        k_region = fit.k_region
        fit_rows.append(pd.DataFrame({
            "form": form, "region": np.arange(fit.n_regions), "bic_region": metrics.region_bic(
                fit.sse, len(run.years) if fit.fit_mask is None else int(fit.fit_mask.sum()), k_region),
            "k_region": k_region, "cond": fit.cond,
            "s1": fit.selected[:, 0], "s2": fit.selected[:, 1], "s3": fit.selected[:, 2],
            "beta0": fit.beta0, "beta1": fit.beta1, "beta2": fit.beta2,
            "a0": fit.amplitudes[:, 0], "a1": fit.amplitudes[:, 1], "a2": fit.amplitudes[:, 2],
            "a3": fit.amplitudes[:, 3], "bic_run": fit.bic, "k_run": fit.k_run}))
        unc = sf.taus[form]
        for j, d in enumerate(fit.decades):
            tau_rows.append({"form": form, "decade": forms.DECADES[d], "tau": fit.taus[j],
                             "p05": unc.p05[j], "p50": unc.p50[j], "p95": unc.p95[j],
                             "at_bound": bool(unc.at_bound[j]), "covers_decade": bool(unc.covers_decade[j]),
                             "identified": bool(unc.identified[j]), "n_boot": len(unc.samples),
                             "n_regions_kept": int(fit.selected[:, d].sum())})
    errors_all = pd.concat(errors, ignore_index=True)
    pair_masks = {"all": masks["all"], **regimes}
    mse = {form: {g: metrics.group_mse(run.T, fit.fitted, m, sf.weights) for g, m in pair_masks.items()}
           for form, fit in sf.fits.items()}
    sigma_all = metrics.with_global(sigma20, sf.weights, "rms")
    pairwise = pd.concat([
        metrics.pairwise_table(c, mse, sigma_all, run.abbrevs,
                               result.null.get(name) if result else None,
                               result.alt.get(name) if result else None,
                               result.effect_size.get(name) if result else None,
                               result.null_dmse.get(name) if result else None)
        for name, c in attribution.available(sf.fits).items()], ignore_index=True)
    tables = {"errors": errors_all, "ceiling": metrics.residual_ceiling(errors_all), "pairwise": pairwise,
              "orders": attribution.order_table(pairwise), "enr": pd.concat(enr), "hyst": pd.concat(hyst),
              "fit": pd.concat(fit_rows), "tau": pd.DataFrame(tau_rows)}
    abbrevs = {**dict(enumerate(run.abbrevs)), len(run.abbrevs): metrics.GLOBAL}
    out = {}
    for name, table in tables.items():
        table = table.assign(**keys)
        if "region" in table and "abbrev" not in table:
            table["abbrev"] = table["region"].map(abbrevs)
        out[name] = table.reset_index(drop=True)
    return out


SPREAD_COLUMNS: tuple[str, ...] = ("spread20", "spread20_raw", "n_esms", "rmse_over_spread",
                                   "effect_over_spread", "mde_over_spread")


def _spread_target(ds: xr.Dataset) -> np.ndarray:
    """Return the target of a fit file for the spread: tas as saved (an anomaly); pr minus its first-block mean."""
    T = ds.target.values.astype(float)
    if ds.attrs["variable"] != "tas":
        T = T - T[:metrics.WINDOW].mean(axis=0)
    return T


def add_inter_esm_spread(out: Path = RESULTS, specs: tuple[inputs.RunSpec, ...] = inputs.RUNS,
                         variables: tuple[str, ...] = ("tas", "pr")) -> pd.DataFrame:
    """Add the inter-ESM spread to the saved errors and pairwise tables; return one row per run, variable, region.

    For each run and variable, the main runs with a saved fit give one
    target per ESM (metrics.inter_esm_spread, aligned at the start of
    the chain, with each ESM's sigma_20 and member count for the
    debiasing). The tables of each ESM get the columns SPREAD_COLUMNS:
    the spread (debiased and raw, GLOBAL = area-weighted root mean
    square), the number of ESMs, and RMSE, effect E and MDE over the
    debiased spread. With fewer than metrics.MIN_SPREAD_ESMS ESMs the
    spread is NaN. Run it after all fits; a refit drops the columns.
    """
    summary = []
    for variable in variables:
        by_run: dict[str, list[inputs.RunSpec]] = {}
        for spec in specs:
            if spec.main and (out / "fits" / f"{spec.esm}_{spec.run}_{variable}.nc").exists():
                by_run.setdefault(spec.run, []).append(spec)
        for run, group in by_run.items():
            tags = [f"{s.esm}_{run}_{variable}" for s in group]
            fits = [xr.load_dataset(out / "fits" / f"{t}.nc") for t in tags]
            errors = [pd.read_csv(out / "metrics" / f"{t}_errors.csv") for t in tags]
            weights = fits[0].area_weight.values
            n_regions = len(weights)
            if any(list(ds.abbrevs.values) != list(fits[0].abbrevs.values) for ds in fits):
                raise ValueError(f"The regions of {run} {variable} differ between ESMs.")
            sigma = [e[(e.form == forms.PS) & (e.group == "all")].sort_values("region").sigma20.values[:n_regions]
                     for e in errors]
            scored = [ds.scored.values.astype(bool) if "scored" in ds else np.ones(ds.year.size, bool) for ds in fits]
            deb, raw, n_blocks = metrics.inter_esm_spread(
                [_spread_target(ds) for ds in fits], sigma, [ds.n_T.values.astype(float) for ds in fits],
                scored=scored)
            spread, spread_raw = (metrics.with_global(x, weights, "rms") for x in (deb, raw))
            for tag in tags:
                _write_spread(out / "metrics" / f"{tag}_errors.csv", spread, spread_raw, len(group),
                              {"rmse": "rmse_over_spread"})
                _write_spread(out / "metrics" / f"{tag}_pairwise.csv", spread, spread_raw, len(group),
                              {"effect_E": "effect_over_spread", "mde": "mde_over_spread"})
            summary.append(pd.DataFrame({
                "run": run, "variable": variable, "region": np.arange(n_regions + 1),
                "abbrev": np.append(fits[0].abbrevs.values, metrics.GLOBAL), "spread20": spread,
                "spread20_raw": spread_raw, "n_esms": len(group), "esms": " ".join(s.esm for s in group),
                "n_blocks": n_blocks}))
    table = pd.concat(summary, ignore_index=True) if summary else pd.DataFrame()
    if len(table):
        table.to_csv(out / "inter_esm_spread.csv", index=False)
    return table


def _write_spread(path: Path, spread: np.ndarray, spread_raw: np.ndarray, n_esms: int,
                  ratios: dict[str, str]) -> None:
    """Replace the spread columns of one saved table; rows match on the region index (GLOBAL = R)."""
    if not path.exists():
        return
    t = pd.read_csv(path).drop(columns=list(SPREAD_COLUMNS), errors="ignore")
    t["spread20"] = spread[t.region.values]
    t["spread20_raw"] = spread_raw[t.region.values]
    t["n_esms"] = n_esms
    with np.errstate(invalid="ignore", divide="ignore"):
        for column, ratio in ratios.items():
            t[ratio] = t[column] / t["spread20"]
    t.to_csv(path, index=False)


def slug(comparison: str) -> str:
    """Return a netCDF-safe name of a comparison: 'IRF+AOD vs PS' becomes 'IRF_AOD_vs_PS'."""
    return re.sub(r"[^A-Za-z0-9]+", "_", comparison).strip("_")


def save(sf: StageFit, spec: inputs.RunSpec, tables: dict[str, pd.DataFrame], out: Path = RESULTS,
         suffix: str = "", result: surrogates.SurrogateResult | None = None) -> Path:
    """Write the fit file, the metric tables and the surrogates of one ESM x run x variable; return the fit file."""
    (out / "fits").mkdir(parents=True, exist_ok=True)
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    path = out / "fits" / f"{_tag(sf, suffix)}.nc"
    to_dataset(sf, spec).to_netcdf(path)
    for name, table in tables.items():
        table.to_csv(out / "metrics" / f"{_tag(sf, suffix)}_{name}.csv", index=False)
    if result is not None:
        save_surrogates(sf, result, out, suffix)
    return path


def save_surrogates(sf: StageFit, result: surrogates.SurrogateResult, out: Path = RESULTS, suffix: str = "") -> None:
    """Write the all-years null and alternative gains (surrogate, region + GLOBAL) as float32."""
    data = {}
    for kind, per_comparison in (("null", result.null), ("alt", result.alt)):
        for name, per_group in per_comparison.items():
            data[f"{kind}__{slug(name)}"] = (("surrogate", "region"), per_group["all"].astype("float32"))
    names = np.append(sf.run.abbrevs, metrics.GLOBAL)
    ds = xr.Dataset(data, coords={"abbrevs": ("region", names)},
                    attrs={"null": "truth = the simpler form (PS for forms that are not nested)",
                           "alt": "truth = the richer form", "n_surrogates": result.n_surrogates})
    ds.to_netcdf(out / "fits" / f"{_tag(sf, suffix)}_surrogates.nc",
                 encoding={k: {"zlib": True, "complevel": 4} for k in data})
