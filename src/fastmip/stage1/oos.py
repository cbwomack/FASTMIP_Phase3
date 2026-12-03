"""Out-of-sample idealized anchors of Stage 2 (ticket T-004): the Stage 1 forms fitted on the MESMER-O training pool.

The in-sample anchors (`fastmip.stage2.anchors`) are fitted on the scored ESM run itself. Here the same two
GMT-only forms, pattern scaling (PS) and the memory kernel (IRF), are fitted on exactly the training data of
the MESMER-O K2 draft and then driven by the Stage 2 driver of the scored run, as the K2 draft is:

- Training pool: `fastmip.mesmer_arms.training_runs` with arm A1 (historical + ssp126, ssp370, ssp585 to 2100;
  ssp534-over from 2040 and ssp119 from 2015 where ssp126 ends in 2100), with the scored scenario (and
  `mesmer_arms.leave_out`) removed from its own fold (`training_fold` raises on a leak).
- Target: kit region means of the pool fields (tas anomaly in K, pr in mm/day). Driver: the smoothed GMT of
  each training piece (`Run.G_tilde`, LOWESS 21 yr), the smoothing of the Stage 2 driver.
- Row weights: the MESMER-O fit weights (`Run.weight`), as weighted least squares. The three SSPs share one
  historical ensemble mean and weigh it 1/3 each, so the historical counts once; years with weight 0 are not
  regression rows. MESMER-O `fit_form` treats the weight the same way (two copies at 1/2 give the fit of one
  at 1; checked in T-004).
- Kernel: one block per piece, from its whole driver, memory start "first" (S(-1) = G~(0)), stacked
  (`pooled_columns`), so no memory state passes from one piece to the next.
- Forms: Stage 1 defaults (signed lags, per-region BIC term selection, one tau per decade, seed 0), with
  normalised kit region areas as region weights. No aerosol predictor: the Stage 2 emulators get GMT only,
  so PS and IRF are the clean GMT-only idealized anchors.
- Prediction: the Stage 2 driver of the scored run (`mesmer_arms.driver`), memory start "first", one
  deterministic series. pr is clipped at 0 mm/day before the log ratio to the truth's pr_clim.

The in-sample parity pair fits the same two forms on the scored run itself, with the same driver and memory
start: target = the truth file (tas_mean or pr_mm_day), rows = the scored years with finite values. It
differs from the Stage 1 anchors only in the driver (Stage 1: the ESM's own annual GMT, unsmoothed, start
zero) and in the aerosol term of the best form.

Output: regional statistics files below the anchors root (`fastmip.stage2.anchors.write_statistics`), one
folder per anchor in ANCHORS; pr files also hold `pr_mm_day` (prediction before the clip) and
`pr_mean_kit_reference` (log ratio to the emulator's own reference, the rule of the K2 draft:
`mesmer_k2.pr_climatology`). Tables in results/stage2: `anchors_oos_written.csv`, `oos_folds.csv`
(write_all also returns the coverage and job timing tables).

    uv run python -m fastmip.stage2 anchors-oos [-j 8]
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from fastmip import _mesmer  # noqa: F401  (overshoot_irf on sys.path)
from fastmip import ingest, kit, mesmer_arms as ma, mesmer_k2 as mk
from fastmip.esm.config import DataRoots
from fastmip.stage1 import forms, gmt_view
from fastmip.stage2 import anchors
from fastmip.stage2 import truth as truth_mod

from overshoot_irf import emulator_forms as ef  # noqa: E402
from overshoot_irf.diagnostics import hysteresis_grid as hg  # noqa: E402
from overshoot_irf.diagnostics import state_dependence as sd  # noqa: E402

START = "first"
PS_OOS, MEM_OOS = "idealized-pattern-scaling-oos", "idealized-memory-oos"
PS_GMT, MEM_GMT = "idealized-pattern-scaling-gmt", "idealized-memory-gmt"
# Anchor name -> (form, in sample).
ANCHORS: dict[str, tuple[str, bool]] = {PS_OOS: (forms.PS, False), MEM_OOS: (forms.IRF, False),
                                        PS_GMT: (forms.PS, True), MEM_GMT: (forms.IRF, True)}
LABELS: dict[str, str] = {PS_OOS: "Pattern scaling, out of sample", MEM_OOS: "Memory kernel, out of sample",
                          PS_GMT: "Pattern scaling, in sample, Stage 2 driver",
                          MEM_GMT: "Memory kernel, in sample, Stage 2 driver"}
TARGET: dict[str, str] = {"tas": "tas_mean", "pr": "pr_mm_day"}  # truth variable of the parity fit
# Training runs that share scored years with a scored scenario (reported, not removed): ssp534-over branches
# from ssp585 in 2040; esm-ssp534-over is the emission-driven twin of ssp534-over.
RELATED: dict[str, tuple[str, ...]] = {"ssp534-over": ("ssp585",), "esm-ssp534-over": ("ssp534-over", "ssp585")}
POOL_NOTE = ("Training pool: the MESMER-O K2 draft default set (fastmip.mesmer_arms arm A1: historical + ssp126, "
             "ssp370, ssp585 to 2100; ssp534-over from 2040 and ssp119 from 2015 where ssp126 ends in 2100), "
             "ensemble means, MESMER-O fit weights as weighted least squares. Leave one scenario out: a scored "
             "scenario in the pool is removed from the fit that emulates it.")
NOTE_OOS = ("Stage 1 idealized form fitted out of sample on the MESMER-O training pool, driven by the Stage 2 "
            "driver (21-yr LOWESS GMT), memory start S(-1) = G~(0). Mean only: no realisations, no quantiles. "
            "Not an operational emulator. ") + POOL_NOTE
NOTE_GMT = ("Stage 1 idealized form fitted in sample on the scored ESM run, on the scored years, with the Stage 2 "
            "driver (21-yr LOWESS GMT) and memory start S(-1) = G~(0). Mean only. Not an operational emulator.")
KIT_REFERENCE = ("pr_mean_kit_reference: log ratio to the emulator's own reference, as the K2 draft: the 1850-1900 "
                 "mean of the prediction (scenario runs), the prediction at zero GMT with no memory (idealized runs)")


# --- training folds -----------------------------------------------------------------------------------


def check_fold(runs: Sequence[ef.Run], scenario: str) -> None:
    """Raise ValueError when a training run is the scored scenario or a piece that it leaves out."""
    leaked = sorted({r.name for r in runs} & ma.leave_out(scenario))
    if leaked:
        raise ValueError(f"Leak: the fold of {scenario} holds {leaked}.")


def training_fold(data: ef.ESMData, scenario: str, variable: str,
                  training: Callable[..., tuple[list[ef.Run], list[str]]] = ma.training_runs
                  ) -> tuple[list[ef.Run], list[str]]:
    """Return the A1 training runs that emulate one scored scenario and the missing pieces; raise on a leak."""
    runs, missing = training(data, ma.ARMS[ma.REFERENCE], scenario, variable)
    check_fold(runs, scenario)
    return runs, missing


@dataclass(frozen=True)
class Piece:
    """One training piece of a pooled fit: its smoothed driver, regional target and row weights (0: no row)."""

    name: str
    driver: np.ndarray  # (N,)
    target: np.ndarray  # (N, R)
    weight: np.ndarray  # (N,)


def region_index(mask: xr.Dataset, regions: np.ndarray) -> np.ndarray:
    """Return the mask columns of the truth regions; raise unless they are the mask regions without GLOBAL*."""
    names = [str(r) for r in mask["region"].values]
    plain = [r for r in names if not r.startswith("GLOBAL")]
    if plain != [str(r) for r in regions]:
        raise ValueError("The regions of the truth file differ from the kit mask regions.")
    return np.array([names.index(str(r)) for r in regions])


def pieces(runs: Sequence[ef.Run], mask: xr.Dataset, regions: np.ndarray) -> list[Piece]:
    """Return the training pieces of a fold: G~, the kit region means of the field, and the MESMER-O weights."""
    cols = region_index(mask, regions)
    out = []
    for r in runs:
        weight = np.ones(len(r.years)) if r.weight is None else np.asarray(r.weight, float)
        target = ma.regional_means(np.asarray(r.T, float), mask)[:, cols]
        if not np.isfinite(target[weight > 0]).all() or not np.isfinite(r.G_tilde).all():
            raise ValueError(f"Missing values in the training piece {r.name}.")
        out.append(Piece(r.name, np.asarray(r.G_tilde, float), target, weight))
    return out


def pooled_columns(parts: Sequence[Piece], start: str = START) -> forms.Columns:
    """Return the kernel block builder of a pooled fit: each piece's block from its own driver, stacked."""
    return lambda taus: np.vstack([forms.kernel_columns(p.driver, taus, start) for p in parts])


def fit_pooled(form: str, parts: Sequence[Piece], weights: np.ndarray, start: str = START,
               seed: int = 0) -> forms.FormFit:
    """Fit one form to the stacked pieces (weighted least squares on the rows with weight > 0)."""
    w = np.concatenate([p.weight for p in parts])
    return forms.fit_form(form, np.concatenate([p.driver for p in parts]), np.vstack([p.target for p in parts]),
                          weights, seed=seed, fit_mask=w > 0, columns=pooled_columns(parts, start), row_weights=w)


def fit_parity(form: str, driver: np.ndarray, target: np.ndarray, rows: np.ndarray, weights: np.ndarray,
               start: str = START, seed: int = 0) -> forms.FormFit:
    """Fit one form in sample on one run: kernel from the whole driver with the memory start, regression on rows."""
    return forms.fit_form(form, driver, np.where(rows[:, None], target, 0.0), weights, seed=seed, fit_mask=rows,
                          columns=lambda taus: forms.kernel_columns(driver, taus, start))


# --- prediction in the units of the spec -------------------------------------------------------------


def to_spec(values: np.ndarray, variable: str, clim: np.ndarray | None) -> tuple[np.ndarray, int]:
    """Return a predicted series in the units of the spec and the count of values clipped at 0 mm/day (pr)."""
    if variable != "pr":
        return values, 0
    return truth_mod.to_log_ratio(np.clip(values, 0.0, None), clim), int((values < 0).sum())


def kit_reference(fit: forms.FormFit, years: np.ndarray, values: np.ndarray, idealised: bool) -> np.ndarray:
    """Return the emulator's own pr reference (region,) in mm/day, by the rule of `mesmer_k2.pr_climatology`.

    Scenario runs: the mean prediction over mk.BASELINE (NaN when the driver does not cover it). Idealized
    runs: the prediction at zero GMT with no memory state.
    """
    if idealised:
        return forms.evaluate(fit, np.zeros(1), start="zero")[0]
    base = (years >= mk.BASELINE[0]) & (years <= mk.BASELINE[1])
    return values[base].mean(axis=0) if base.sum() == mk.BASELINE[1] - mk.BASELINE[0] + 1 \
        else np.full(values.shape[1], np.nan)


def fit_info(fit: forms.FormFit) -> dict:
    """Return the taus, the regions that keep each decade term, and whether a tau sits on its decade bound."""
    lo = np.array(fit.decades, float)
    log_tau = np.log10(fit.taus) if len(fit.taus) else np.array([])
    bound = (log_tau - lo < forms.BOUND_TOL) | (lo + 1 - log_tau < forms.BOUND_TOL)
    kept = fit.selected.sum(axis=0) if fit.selected is not None and len(fit.taus) else np.zeros(0, int)
    return {"taus": ",".join(f"{t:.3f}" for t in fit.taus), "regions_with_term": ",".join(map(str, kept.tolist())),
            "taus_at_bound": ",".join("yes" if b else "no" for b in bound)}


# --- one ESM and variable ----------------------------------------------------------------------------


@dataclass
class Series:
    """One anchor series of one ESM, scenario and variable, ready for write_statistics."""

    anchor: str
    scenario: str
    variable: str
    esm: str
    years: np.ndarray
    values: np.ndarray  # units of the spec
    form_text: str
    mm_day: np.ndarray | None = None
    kit_ref: np.ndarray | None = None  # log ratio to the emulator's own reference (pr)


def esm_job(esm: str, variable: str, truth_root: Path, seed: int = 0) -> dict[str, list]:
    """Fit and predict both OOS anchors and the parity pair for every scored scenario of one ESM with a truth file.

    Returns lists of Series, written-table rows, fold rows and coverage rows.
    """
    ma.no_huge_pages()
    started = time.time()
    roots, mask = DataRoots.from_env(), kit.load_mask()
    table = gmt_view.load_master(gmt_view.find_stage2())
    data = ef.load_esm(esm, sd.analysis_variants()[esm], variable, reader=hg.grid_reader(None))
    lat, lon = mk.cell_grid(np.asarray(data.abbrevs))
    if not (np.allclose(lat, mask.lat) and np.allclose(lon, mask.lon)):
        raise ValueError("The pool grid is not the grid of the kit mask.")
    load_seconds = time.time() - started
    out: dict[str, list] = {"series": [], "written": [], "folds": [], "coverage": []}
    cache: dict[tuple[str, ...], tuple[int, dict[str, forms.FormFit], dict[str, float]]] = {}
    for scenario in ma.scored_scenarios(table, esm):
        truth = ingest.load_truth(truth_root, variable, scenario)
        if truth is None or esm not in truth["esm"].values:
            out["coverage"].append({"esm": esm, "scenario": scenario, "variable": variable, "anchors": "none",
                                    "reason": "no truth file for this ESM and scenario"})
            continue
        regions = truth["region"].values
        weights = ma.area_weights(regions, mask)
        weights = weights / weights.sum()
        t = truth.sel(esm=esm)
        clim = t["pr_clim"].values.astype(float) if variable == "pr" else None
        years, gmt = ma.driver(table, roots, esm, scenario)
        idealised = mk.is_idealised(table, esm, scenario)
        runs, missing = training_fold(data, scenario, variable)
        fold = tuple(r.name for r in runs)
        if fold not in cache:
            parts = pieces(runs, mask, regions)
            fits, seconds = {}, {}
            for form in (forms.PS, forms.IRF):
                t0 = time.time()
                fits[form] = fit_pooled(form, parts, weights, seed=seed)
                seconds[form] = time.time() - t0
            cache[fold] = (len(cache), fits, seconds)
            w = np.concatenate([p.weight for p in parts])
            levels = sorted({round(float(x), 6) for x in w})
            for form, fit in fits.items():
                out["folds"].append({"esm": esm, "variable": variable, "fold": len(cache) - 1, "form": form,
                                     "training_runs": ",".join(fold), "missing_pieces": ",".join(missing),
                                     "rows": int(len(w)), "regression_rows": int((w > 0).sum()),
                                     "weighted_years": float(w.sum()), "weight_levels": ",".join(map(str, levels)),
                                     **fit_info(fit), "fit_seconds": seconds[form], "scenarios": ""})
        index, fits, seconds = cache[fold]
        for row in out["folds"]:
            if row["esm"] == esm and row["fold"] == index:
                row["scenarios"] = ",".join(filter(None, [row["scenarios"], scenario]))
        # parity: the truth target on the driver years, regression on the scored finite years
        on = pd.Index(t["year"].values.astype(int))
        pos = on.get_indexer(years)
        target = np.full((len(years), len(regions)), np.nan)
        target[pos >= 0] = t[TARGET[variable]].transpose("year", "region").values[pos[pos >= 0]]
        scored = np.zeros(len(years), bool)
        scored[pos >= 0] = t["scored"].values[pos[pos >= 0]].astype(bool)
        rows = scored & np.isfinite(target).all(axis=1)
        finite_truth = on[np.isfinite(t[f"{variable}_mean"].values).all(axis=1)]
        common = np.isin(years, on)
        driver_gap = float(np.nanmax(np.abs(t["driver_gmt"].sel(year=years[common]).values - gmt[common])))
        check = {"truth_years_outside_driver": int((~np.isin(finite_truth, years)).sum()),
                 "max_abs_driver_minus_truth_driver_gmt": driver_gap, "parity_rows": int(rows.sum())}
        parity = {}
        for form in (forms.PS, forms.IRF):
            t0 = time.time()
            parity[form] = (fit_parity(form, gmt, target, rows, weights, seed=seed), time.time() - t0)
        for anchor, (form, in_sample) in ANCHORS.items():
            fit, secs = parity[form] if in_sample else (fits[form], seconds[form])
            mm = forms.evaluate(fit, gmt, start=START)
            values, clipped = to_spec(mm, variable, clim)
            kit_ref = None
            if variable == "pr":
                kit_ref = truth_mod.to_log_ratio(np.clip(mm, 0.0, None), kit_reference(fit, years, mm, idealised))
            source = "the scored run (in sample)" if in_sample else "the MESMER-O pool: " + ",".join(fold)
            text = f"{anchors.FORM_TEXT[form]} (Stage 2 driver), memory start {START}, fitted on {source}"
            out["series"].append(Series(anchor, scenario, variable, esm, years, values, text,
                                        mm if variable == "pr" else None, kit_ref))
            out["written"].append({"esm": esm, "scenario": scenario, "variable": variable, "anchor": anchor,
                                   "form": form, "in_sample": int(in_sample), "first_year": int(years[0]),
                                   "last_year": int(years[-1]), "clipped_pr_values": clipped,
                                   "training_runs": "scored run" if in_sample else ",".join(fold),
                                   "fold": -1 if in_sample else index, "idealised": idealised,
                                   "related_in_training": "" if in_sample else
                                   ",".join(r for r in RELATED.get(scenario, ()) if r in fold),
                                   **fit_info(fit), "fit_seconds": secs, **check})
        out["coverage"].append({"esm": esm, "scenario": scenario, "variable": variable, "anchors": "all four",
                                "reason": ""})
    out["jobs"] = [{"esm": esm, "variable": variable, "load_seconds": load_seconds,
                    "total_seconds": time.time() - started}]
    return out


def _job_star(job: tuple) -> dict[str, list]:
    """Unpack one job (for the process pool)."""
    return esm_job(*job)


def write_all(root: Path, truth_root: Path, out: Path, n_jobs: int = 8, esms: Sequence[str] = mk.ESMS,
              variables: Sequence[str] = mk.VARIABLES) -> dict[str, pd.DataFrame]:
    """Fit, predict and write the four anchors for every ESM and variable; write and return the tables.

    Truth pairs of an ESM without MESMER-O pool data get a coverage row and no anchor.
    """
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"  # read by the spawned workers when they load numpy
    jobs = [(esm, v, truth_root) for esm in esms for v in variables]
    with ProcessPoolExecutor(max_workers=min(n_jobs, 8, len(jobs)), mp_context=get_context("spawn")) as pool:
        results = list(pool.map(_job_star, jobs))
    merged = {k: [x for r in results for x in r[k]] for k in ("series", "written", "folds", "coverage", "jobs")}
    for variable, scenario in ingest.truth_scenarios(truth_root):
        truth = ingest.load_truth(truth_root, variable, scenario)
        for esm in truth["esm"].values:
            if esm not in esms:
                merged["coverage"].append({"esm": esm, "scenario": scenario, "variable": variable, "anchors": "none",
                                           "reason": "no MESMER-O pool data (not in mesmer_k2.ESMS)"})
    groups: dict[tuple[str, str, str], list[Series]] = {}
    for s in merged["series"]:
        groups.setdefault((s.anchor, s.scenario, s.variable), []).append(s)
    for (anchor, scenario, variable), items in groups.items():
        in_sample = ANCHORS[anchor][1]
        attrs = {"emulator_kind": "idealized, in sample" if in_sample else "idealized, out of sample",
                 "in_sample": int(in_sample), "n_realisations": 1, "memory_start": START,
                 "memory_start_note": mk.MEMORY_START_NOTE[START], "note": NOTE_GMT if in_sample else NOTE_OOS,
                 "source": "fastmip.stage1.oos"}
        extra = None
        if variable == "pr":
            attrs["kit_reference"] = KIT_REFERENCE
            extra = {"pr_mm_day": ("mm/day", [s.mm_day for s in items]),
                     "pr_mean_kit_reference": ("1", [s.kit_ref for s in items])}
        regions = ingest.load_truth(truth_root, variable, scenario)["region"].values
        anchors.write_statistics(root, anchor, variable, scenario,
                                 [(s.esm, s.years, s.values, s.form_text) for s in items], regions, attrs, extra,
                                 source="fastmip.stage1.oos")
    tables = {name: pd.DataFrame(merged[key]) for name, key in
              (("anchors_oos_written", "written"), ("oos_folds", "folds"), ("coverage", "coverage"), ("jobs", "jobs"))}
    out.mkdir(parents=True, exist_ok=True)
    for name in ("anchors_oos_written", "oos_folds"):
        tables[name].to_csv(out / f"{name}.csv", index=False)
    return tables


def emulators(root: Path) -> dict[str, ingest.Emulator]:
    """Return the four anchors below root as emulators, by name."""
    return {name: ingest.Emulator(name, root / name, LABELS[name], in_sample=ANCHORS[name][1]) for name in ANCHORS}
