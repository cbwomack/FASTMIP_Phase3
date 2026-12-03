"""Compare the two precipitation modules of the MESMER overshoot emulator by held-out skill (TODO MES-3).

(a) MESMER-M-TP driven by the K2 tas forced response: monthly tas from annual tas (MESMER-M), monthly pr
    from monthly tas (MESMER-M-TP), annual pr = mean of the 12 months. Trained parameters of Phase 2,
    land cells only (2652 cells, no Antarctica). Computed by `scripts/_mtp_forced.py` in the MESMER
    environment, two arms: "det" (forced tas alone) and "mc" (mean over N realizations of annual K2
    control-run draws plus MESMER-M monthly variability: the forced response of the delivered ensemble).
    The monthly tas variability raises the expected pr (the GLM is exponential), so "det" is biased low;
    the raw "mc" mean is too noisy in many-member runs. The primary (a), "a_mtp", is det times the
    Jensen factor mc/det smoothed over JENSEN_WINDOW years.
(b) K2 pr fitted directly at annual resolution: the leave-one-scenario-out refit of arm A1
    (`fastmip.mesmer_arms`).
Both take the same tas backbone: the A1 tas forced response, left out of training like (b).

Score (FASTMIP A1): RMSE of the regional forced response against the ESM ensemble mean over the
control-run noise of that mean, per land region and regime, on the Stage 2 scenarios and ssp245. pr as the
kit log ratio (each emulator against its own climatology; ESM against its own) and in mm/day. Paired
differences carry the control-noise sd (`mesmer_arms.paired_change`).

Environment (no defaults; paths are never hard-coded):
    FASTMIP_MESMER_M_PARAMS    root with tas/<ESM>_<scenarios>/params_*.nc (MESMER-M)
    FASTMIP_MESMER_MTP_PARAMS  root with pr/<ESM>_<scenarios>/params_*.nc (MESMER-M-TP)
    FASTMIP_MESMER_PYTHON      interpreter with the MESMER-M-TP development version of mesmer

    uv run python scripts/compare_pr_modules.py prepare [--n-mc 10]
    uv run python scripts/compare_pr_modules.py emulate [-j 2] [--threads 8] [--blas-threads 8]
    uv run python scripts/compare_pr_modules.py score
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from fastmip import _mesmer  # noqa: F401  (overshoot_irf on sys.path)
from fastmip import ingest, kit, mesmer_arms as ma, mesmer_k2 as mk, paths
from fastmip.esm.config import DataRoots
from fastmip.stage1 import gmt_view, inputs, metrics
from fastmip.stage2 import metrics as s2m, truth as s2t

from overshoot_irf import emulator_forms as ef  # noqa: E402

OUT_ROOT: Path = mk.mesmer_paths.RESULTS_ROOT / "pr_modules"
TABLES: Path = paths.REPO_ROOT / "results" / "pr_modules"
HELPER: Path = Path(__file__).with_name("_mtp_forced.py")
ENV_M, ENV_MTP, ENV_PY = "FASTMIP_MESMER_M_PARAMS", "FASTMIP_MESMER_MTP_PARAMS", "FASTMIP_MESMER_PYTHON"
N_MC = 10
ZERO_YEARS = 200
N_SURROGATES = 200
SEED = 0
REFERENCE_ARM = "A1"
# a_mtp: det times the Jensen factor (MC mean over det) smoothed over JENSEN_WINDOW years; the primary (a).
# a_mtp_mc: the raw MC mean (its sampling error is large in many-member runs); a_mtp_det: forced tas alone.
OPTIONS: tuple[str, ...] = ("b_k2", "a_mtp", "a_mtp_mc", "a_mtp_det")
MC_OPTIONS: tuple[str, ...] = ("a_mtp", "a_mtp_mc")
PRIMARY_A = "a_mtp"
COMPARISONS: tuple[tuple[str, str], ...] = (("a_mtp", "b_k2"), ("a_mtp_mc", "b_k2"), ("a_mtp_det", "b_k2"),
                                            ("a_mtp_det", "a_mtp"))
JENSEN_WINDOW = 51
UNITS: tuple[str, ...] = ("log_ratio", "mm_day")
MIN_COVERAGE = 0.99  # share of a region's kit weight on M-TP cells for a land region to be scored
FOCUS: dict[str, tuple[str, ...]] = {"dry": ("SAH", "ARP", "WCA"), "monsoon": ("SAS", "WAF", "EAS", "SEA", "NAU"),
                                     "high latitude": ("GIC", "NWN", "NEN", "RAR", "NEU", "ESB")}
IDEALISED_FAMILIES = ("flat10", "ZECMIP", "1pctCO2-cdr")


def env_path(name: str) -> Path:
    """Return a path from the environment, or stop with what to set."""
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Set {name} (see the module docstring of {Path(__file__).name}).")
    return Path(value)


def param_dir(root: Path, variable: str, esm: str) -> Path:
    """Return the one parameter folder of an ESM below root/variable."""
    found = sorted(p for p in (root / variable).glob(f"{esm}_*") if p.is_dir())
    if len(found) != 1:
        raise FileNotFoundError(f"{len(found)} parameter folders for {esm} below {root / variable}.")
    return found[0]


def folder_scenarios(folder: Path) -> list[str]:
    """Return the training scenarios named in a parameter folder (ESM_ssp126-ssp245-...)."""
    return re.findall(r"ssp\d{3}(?:-over)?", folder.name.split("_", 1)[1])


def tas_input(esm: str, scenario: str) -> Path:
    """Return the A1 tas forced response (year, lat, lon) of one pair."""
    return ma.arm_dir(ma.get_arm(REFERENCE_ARM), esm, "tas") / "forced" / f"{scenario}.nc"


def pair_seed(esm: str, scenario: str) -> int:
    """Return a fixed seed per pair."""
    return zlib.crc32(f"{SEED}|{esm}|{scenario}".encode())


# --- prepare and emulate --------------------------------------------------------------------------------


def mesmer_m_cells(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return lat and lon of the MESMER-M cells (from the harmonic-model parameters)."""
    (path,) = sorted(folder.glob("params_harmonic-model_*.nc"))
    with xr.open_dataset(path) as ds:
        return ds["lat"].values, ds["lon"].values


def annual_noise(esm: str, scenario: str, n_years: int, n: int, cells: np.ndarray) -> np.ndarray:
    """Return n K2 control-run draws of annual tas (n, year, cell) on the given g025 cell indices."""
    eofs = mk.load_eofs(esm, "tas")
    rng = np.random.default_rng(pair_seed(esm, scenario))
    return np.stack([mk.control_noise(eofs, n_years, rng)[:, cells] for _ in range(n)]).astype(np.float32)


def prepare(n_mc: int = N_MC, out: Path = OUT_ROOT) -> dict:
    """Write the noise draws and the job file of the helper; return the jobs."""
    m_root, mtp_root = env_path(ENV_M), env_path(ENV_MTP)
    table = gmt_view.load_master(gmt_view.find_stage2())
    mask = kit.load_mask()
    lat_g, lon_g = np.meshgrid(mask["lat"].values, mask["lon"].values, indexing="ij")
    flat = {(round(a, 3), round(o, 3)): i for i, (a, o) in enumerate(zip(lat_g.ravel(), lon_g.ravel()))}
    jobs = {}
    for esm in mk.ESMS:
        m_dir, mtp_dir = param_dir(m_root, "tas", esm), param_dir(mtp_root, "pr", esm)
        lat, lon = mesmer_m_cells(m_dir)
        cells = np.array([flat[(round(a, 3), round(o % 360, 3))] for a, o in zip(lat, lon)])
        items = []
        for scenario in ma.scored_scenarios(table, esm):
            path = tas_input(esm, scenario)
            if not path.exists():
                raise FileNotFoundError(path)
            with xr.open_dataset(path) as ds:
                n_years = ds.sizes["year"]
            items.append({"scenario": scenario, "tas": str(path), "years": n_years, "seed": pair_seed(esm, scenario)})
        # zero: annual tas 0 for ZERO_YEARS years, the emulator's control climatology (tas file gives the grid only)
        items.append({"scenario": "zero", "tas": items[0]["tas"], "years": ZERO_YEARS, "seed": pair_seed(esm, "zero")})
        for item in items if n_mc else []:
            path = out / "noise" / esm / f"{item['scenario']}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, annual_noise(esm, item["scenario"], item["years"], n_mc, cells))
            item["noise"] = str(path)
        jobs[esm] = {"mesmer_m_dir": str(m_dir), "mtp_dir": str(mtp_dir), "out_dir": str(out / "fields" / esm),
                     "mtp_training": ",".join(folder_scenarios(mtp_dir)), "scenarios": items}
    out.mkdir(parents=True, exist_ok=True)
    (out / "jobs.json").write_text(json.dumps(jobs, indent=1))
    return jobs


def emulate(n_jobs: int = 2, threads: int = 8, blas_threads: int = 8, out: Path = OUT_ROOT,
            esms: tuple[str, ...] = mk.ESMS) -> int:
    """Run the helper for every ESM in the MESMER environment: n_jobs processes, `threads` LOWESS workers each.

    The OpenBLAS of that environment segfaulted (dtrsm in the Cholesky of the MESMER-M covariance) with 1 or
    3 BLAS threads and ran with 8 and 16; the defaults keep 2 x 8 = 16 threads.
    """
    python = env_path(ENV_PY)
    env = {**os.environ, **{k: str(blas_threads) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
           "PYTHONDONTWRITEBYTECODE": "1"}
    (out / "logs").mkdir(parents=True, exist_ok=True)
    pending, running, failed = list(esms), [], 0
    while pending or running:
        while pending and len(running) < n_jobs:
            esm = pending.pop(0)
            log = open(out / "logs" / f"{esm}.log", "w")
            cmd = [str(python), "-I", str(HELPER), "--jobs", str(out / "jobs.json"), "--esm", esm,
                   "--threads", str(threads)]
            running.append((esm, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), log))
        esm, proc, log = running[0]
        code = proc.wait()
        log.close()
        running.pop(0)
        failed += code != 0
        print(f"{esm}: exit {code}", flush=True)
    return failed


# --- regional means ---------------------------------------------------------------------------------------


def land_regions(mask: xr.Dataset) -> np.ndarray:
    """Return the kit land regions (the AR6 land entries, before the _OCEAN and ocean entries)."""
    names = mask["region"].values.astype(str)
    return names[: list(names).index("CAR_OCEAN")]


def cell_weights(mask: xr.Dataset, lat: np.ndarray, lon: np.ndarray, regions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the kit weights (region, cell) on the M-TP cells and the share of each region's weight they hold."""
    w = mask["weights"].sel(region=regions)
    on = w.sel(lat=xr.DataArray(lat, dims="cell"), lon=xr.DataArray(lon % 360, dims="cell")).values.astype(float)
    total = w.sum(("lat", "lon")).values.astype(float)
    return on, on.sum(1) / total


def region_mean(field: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return (..., region) means of a (..., cell) field."""
    return (field @ weights.T) / weights.sum(1)


def zero_climatology_b(esm: str, scenario: str, mask: xr.Dataset, regions: np.ndarray) -> np.ndarray:
    """Return the K2 pr (region,) at zero GMT and no memory state: the emulator's control value (A1 fit of the pair)."""
    with xr.open_dataset(ma.arm_dir(ma.get_arm(REFERENCE_ARM), esm, "pr") / "fits.nc") as fits:
        index = int(fits["lookup_fit"].values[list(fits["lookup_test"].values.astype(str)).index(scenario)])
        fit = ef.fit_from_dataset(fits, index, mk.FORM)
    zero = fit.predict(mk.driver_run(scenario, np.array([0]), np.zeros(1), len(fit.gated)))
    full = ma.regional_means(zero, mask)[0]
    return pd.Series(full, index=mask["region"].values.astype(str)).reindex(regions).to_numpy(float)


# --- truth ----------------------------------------------------------------------------------------------


def truth_pair(roots: DataRoots, esm: str, scenario: str, regions: np.ndarray, truth_root: Path) -> dict:
    """Return the ESM truth of one pair on the land regions: years, log ratio, mm/day, clim, sds, groups, pool."""
    if scenario == ma.CONTROL_SCENARIO:
        spec = ma.run_spec(esm, scenario)
        run = inputs.load_run(roots, spec, "pr", with_aod=False)
        pool = inputs.load_control(roots, spec, "pr")
        cols = [list(run.abbrevs).index(r) for r in regions]
        scored = s2t.scored_years(run)
        ref = (run.years >= s2t.BASELINE[0]) & (run.years <= s2t.BASELINE[1])
        mm = run.T[:, cols]
        clim = mm[ref].mean(0)
        pool.regional = [r[:, cols] for r in pool.regional]
        out = {"years": run.years, "mm_day": mm, "clim": clim, "log_ratio": s2t.to_log_ratio(mm, clim),
               "n": run.n_T, "scored": scored, "regime": s2t.regime_codes(run.G, run.years, scored),
               "sd_mm_day": metrics.annual_sd(pool), "sd_log_ratio": s2t.log_ratio_sd(pool.regional, clim)}
    else:
        spec = s2t.find_spec(esm, scenario)
        t = ingest.load_truth(truth_root, "pr", scenario).sel(esm=esm, region=regions)
        ok = np.isfinite(t["pr_mm_day"].values).all(1)
        pool = inputs.load_control(roots, spec, "pr")
        abbrevs = list(inputs.load_run(roots, spec, "pr", with_aod=False).abbrevs)
        pool.regional = [r[:, [abbrevs.index(x) for x in regions]] for r in pool.regional]
        out = {"years": t["year"].values[ok], "mm_day": t["pr_mm_day"].values[ok], "clim": t["pr_clim"].values,
               "log_ratio": t["pr_mean"].values[ok], "n": t["n_members"].values[ok].astype(int),
               "scored": t["scored"].values[ok].astype(bool), "regime": t["regime"].values[ok].astype(int),
               "sd_mm_day": t["control_sd_mm_day"].values, "sd_log_ratio": t["control_sd"].values}
    out["pool"] = pool
    return out


# --- scores ---------------------------------------------------------------------------------------------


def predictions(esm: str, scenario: str, idealised: bool, mask: xr.Dataset, regions: np.ndarray,
                weights: np.ndarray, zero_a: xr.Dataset) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """Return years, the regional forced pr (year, region) in mm/day per option, each option's climatology, and notes."""
    with xr.open_dataset(OUT_ROOT / "fields" / esm / f"{scenario}.nc") as ds:
        years = ds["year"].values
        det = region_mean(ds["pr_det"].values.astype(float), weights)
        reals = region_mean(ds["pr_mc"].values.astype(float), weights)
        notes = {k: ds.attrs[k] for k in ("mu_above_training_max_det", "mu_above_training_max_mc", "mesmer_m_training")}
    b = ma.read_regional(ma.get_arm(REFERENCE_ARM), esm, scenario, "pr").sel(year=years, region=regions).values.astype(float)
    # Jensen factor of each realization, smoothed in time; its spread over realizations gives the sampling error
    ratio = pd.DataFrame((reals / det[None]).transpose(1, 0, 2).reshape(len(years), -1))
    smooth = ratio.rolling(JENSEN_WINDOW, center=True, min_periods=1).mean().to_numpy()
    reals_js = det[None] * smooth.reshape(len(years), len(reals), -1).transpose(1, 0, 2)
    pred = {"b_k2": b, "a_mtp": reals_js.mean(0), "a_mtp_mc": reals.mean(0), "a_mtp_det": det}
    if idealised:
        clim = {"b_k2": zero_climatology_b(esm, scenario, mask, regions),
                "a_mtp_mc": region_mean(zero_a["pr_mc"].values.astype(float), weights).mean((0, 1)),
                "a_mtp": region_mean(zero_a["pr_mc"].values.astype(float), weights).mean((0, 1)),
                "a_mtp_det": region_mean(zero_a["pr_det"].values.astype(float), weights).mean(0)}
    else:
        base = (years >= mk.BASELINE[0]) & (years <= mk.BASELINE[1])
        clim = {k: v[base].mean(0) for k, v in pred.items()}
    notes["reals"] = {"a_mtp_mc": reals, "a_mtp": reals_js}
    return years, pred, clim, notes


def score_pair(esm: str, scenario: str, table: pd.DataFrame, mask: xr.Dataset, regions: np.ndarray,
               weights: np.ndarray, coverage: np.ndarray, truth_root: Path, training: dict[str, set[str]]
               ) -> tuple[list[dict], list[dict], list[dict]]:
    """Return the score, comparison and climatology rows of one pair."""
    roots = DataRoots.from_env()
    idealised = scenario != ma.CONTROL_SCENARIO and mk.is_idealised(table, esm, scenario)
    with xr.open_dataset(OUT_ROOT / "fields" / esm / "zero.nc") as zero_a:
        years, pred, clim, notes = predictions(esm, scenario, idealised, mask, regions, weights, zero_a.load())
    truth = truth_pair(roots, esm, scenario, regions, truth_root)
    common = np.intersect1d(years, truth["years"])
    ip, it = np.searchsorted(years, common), np.searchsorted(truth["years"], common)
    scored = truth["scored"][it]
    groups = {k: m[scored] for k, m in s2m.group_masks(scored, truth["regime"][it]).items()
              if (m & scored).sum() >= s2m.MIN_GROUP_YEARS}
    n = truth["n"][it][scored]
    rng = np.random.default_rng(pair_seed(esm, scenario))
    noise_mm = ef.target_noise(truth["pool"], n, 1.0, rng, N_SURROGATES)
    family = ma.FAMILIES[scenario]
    in_a = scenario in training["mtp"].get(esm, set()) or scenario in training["m"].get(esm, set())
    base = {"esm": esm, "scenario": scenario, "family": family, "idealised": idealised,
            "in_training_a": in_a, "in_training_b": False}
    area = ma.area_weights(regions, mask)
    # sampling sd (year, region) of the MC means, per option and unit (the climatology's own error is not included)
    mc_se: dict[tuple[str, str], np.ndarray] = {}
    for k in MC_OPTIONS:
        reals = notes["reals"][k][:, ip][:, scored]
        if len(reals) > 1:
            mc_se[k, "mm_day"] = reals.std(0, ddof=1) / np.sqrt(len(reals))
            mc_se[k, "log_ratio"] = s2t.to_log_ratio(reals, clim[k]).std(0, ddof=1) / np.sqrt(len(reals))
    score_rows, compare_rows = [], []
    for unit in UNITS:
        mm_truth = truth["mm_day"][it][scored]
        if unit == "mm_day":
            target, noise = mm_truth, noise_mm
            pred_u = {k: v[ip][scored] for k, v in pred.items()}
        else:
            target = truth["log_ratio"][it][scored]
            noise = s2t.to_log_ratio(np.clip(mm_truth[None] + noise_mm, 0.0, None), truth["clim"]) - target[None]
            pred_u = {k: s2t.to_log_ratio(v[ip][scored], clim[k]) for k, v in pred.items()}
        sd = truth[f"sd_{unit}"]
        floor = {g: s2m.noise_floor(sd, n, m) for g, m in groups.items()}
        obs, draws = {}, {}
        for k, p in pred_u.items():
            obs[k], draws[k] = ma.score_draws(p - target, noise, groups, floor)
            for g, m in groups.items():
                s = s2m.error_scores(target, p, m, sd, n)
                row = {**base, "option": k, "unit": unit, "group": g, "n_years": int(m.sum()),
                       "members": s2m.harmonic_mean(n[m])}
                se = np.full(len(regions), np.nan)
                if (k, unit) in mc_se:
                    se = np.sqrt((mc_se[k, unit][m] ** 2).mean(0)) / floor[g]
                # the MC mean carries its sampling error: remove its variance from the MSE
                debiased = np.sqrt(np.clip(s["rmse_over_noise"] ** 2 - np.nan_to_num(se) ** 2, 0.0, None))
                score_rows += [{**row, "region": r, "rmse_over_noise": s["rmse_over_noise"][j],
                                "rmse_over_noise_debiased": debiased[j],
                                "bias_over_noise": s["bias_over_noise"][j], "noise_sd": s["noise_sd"][j],
                                "coverage_a": coverage[j], "mc_se_over_noise": se[j]}
                               for j, r in enumerate(regions)]
        for k, ref in COMPARISONS:
            for g in groups:
                compare_rows.append({**base, "option": k, "reference": ref, "unit": unit, "group": g,
                                     "n_years": int(groups[g].sum()), "members": s2m.harmonic_mean(n[groups[g]]),
                                     "median_option": float(np.median(obs[k][g])),
                                     "median_reference": float(np.median(obs[ref][g])),
                                     **ma.paired_change(obs[k][g], obs[ref][g], draws[k][g], draws[ref][g], area)})
    clim_rows = [{**base, "option": k, "region": r, "clim_emulator": c[j], "clim_esm": truth["clim"][j],
                  "relative_bias": c[j] / truth["clim"][j] - 1.0,
                  "mu_above_training_max": notes["mu_above_training_max_mc"] if k in MC_OPTIONS
                  else notes["mu_above_training_max_det"] if k == "a_mtp_det" else np.nan}
                 for k, c in clim.items() for j, r in enumerate(regions)]
    return score_rows, compare_rows, clim_rows


def summary_table(scores: pd.DataFrame, compare: pd.DataFrame) -> pd.DataFrame:
    """Return per ESM, family, unit and group: median-region score of (a) and (b), range, and the region counts."""
    keys = ["esm", "family", "unit", "group"]
    s = scores.groupby(keys + ["option"]).agg(median=("rmse_over_noise", "median"), low=("rmse_over_noise", "min"),
                                              high=("rmse_over_noise", "max"),
                                              median_debiased=("rmse_over_noise_debiased", "median")).unstack("option")
    s.columns = [f"{b}_{a}" for a, b in s.columns]
    c = compare[(compare["option"] == PRIMARY_A) & (compare["reference"] == "b_k2")]
    c = c.groupby(keys).agg(runs=("scenario", ",".join), in_training_a=("in_training_a", "any"),
                            delta=("delta", "mean"), noise_sd=("noise_sd", "mean"),
                            regions_a_worse=("regions_worse", "sum"), regions_a_better=("regions_better", "sum"))
    return s.join(c).reset_index()


def focus_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Return the scores of the focus regions (all scored years), (a) mc and (b) side by side."""
    regions = {r: k for k, rs in FOCUS.items() for r in rs}
    d = scores[(scores["group"] == "all") & scores["region"].isin(regions) & scores["option"].isin([PRIMARY_A, "b_k2"])]
    out = d.pivot_table(index=["esm", "scenario", "family", "unit", "region"], columns="option",
                        values=["rmse_over_noise", "bias_over_noise"]).reset_index()
    out.columns = ["_".join(c for c in col if c) for col in out.columns]
    out.insert(4, "kind", out["region"].map(regions))
    return out


def coastal(mask: xr.Dataset, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Return True for M-TP cells with at least one ocean cell (kit land mask) among their 8 neighbours."""
    land = mask["land"].values.astype(bool)
    i = np.searchsorted(mask["lat"].values, lat)
    j = np.searchsorted(mask["lon"].values, lon % 360)
    out = np.zeros(len(lat), bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            ii = np.clip(i + di, 0, land.shape[0] - 1)
            out |= ~land[ii, (j + dj) % land.shape[1]]
    return out


def seam_rows(esm: str, scenario: str, mask: xr.Dataset) -> list[dict]:
    """Return, for coastal and inland land cells, the relative difference (a mc minus b) / b of the forced pr.

    Under (a) a gridded submission takes (a) on these land cells and (b) on the ocean next to them, so a
    coastal difference is the step at the seam. Three quantities: the 1850-1900 (or first 50 years) mean,
    the mean of the last 20 years, and the change between the two.
    """
    with xr.open_dataset(OUT_ROOT / "fields" / esm / f"{scenario}.nc") as ds:
        a, years, lat, lon = ds["pr_mc"].values.mean(0), ds["year"].values, ds["lat"].values, ds["lon"].values
    with xr.open_dataset(ma.arm_dir(ma.get_arm(REFERENCE_ARM), esm, "pr") / "forced" / f"{scenario}.nc") as ds:
        b = ds["pr"].sel(year=years, lat=xr.DataArray(lat, dims="cell"),
                         lon=xr.DataArray(lon % 360, dims="cell")).values.astype(float)
    first, last = slice(0, 51), slice(-20, None)
    values = {"start": (a[first].mean(0), b[first].mean(0)), "end": (a[last].mean(0), b[last].mean(0))}
    values["change"] = (values["end"][0] - values["start"][0], values["end"][1] - values["start"][1])
    coast, rows = coastal(mask, lat, lon), []
    for quantity, (va, vb) in values.items():
        ref = vb if quantity != "change" else values["start"][1]
        rel = (va - vb) / np.maximum(np.abs(ref), 0.1)
        for name, sel in (("coastal", coast), ("inland", ~coast)):
            rows.append({"esm": esm, "scenario": scenario, "quantity": quantity, "cells": name, "n_cells": int(sel.sum()),
                         "median_abs_rel_diff": float(np.median(np.abs(rel[sel]))),
                         "p90_abs_rel_diff": float(np.quantile(np.abs(rel[sel]), 0.9)),
                         "median_rel_diff": float(np.median(rel[sel]))})
    return rows


def score_all(truth_root: Path | None = None, out: Path = TABLES) -> dict[str, pd.DataFrame]:
    """Score every pair with fields on disk and write the tables."""
    jobs = json.loads((OUT_ROOT / "jobs.json").read_text())
    table = gmt_view.load_master(gmt_view.find_stage2())
    mask = kit.load_mask()
    truth_root = truth_root or s2t.default_root()
    training = {"mtp": {e: set(j["mtp_training"].split(",")) for e, j in jobs.items()}, "m": {}}
    rows: dict[str, list[dict]] = {"scores": [], "compare": [], "clim": []}
    coverage_rows, seams = [], []
    for esm, job in jobs.items():
        with xr.open_dataset(OUT_ROOT / "fields" / esm / "zero.nc") as z:
            lat, lon = z["lat"].values, z["lon"].values
            training["m"][esm] = set(z.attrs["mesmer_m_training"].split(","))
        regions = land_regions(mask)
        weights, coverage = cell_weights(mask, lat, lon, regions)
        coverage_rows += [{"esm": esm, "region": r, "coverage_a": c} for r, c in zip(regions, coverage)]
        keep = coverage >= MIN_COVERAGE
        for item in job["scenarios"]:
            if item["scenario"] == "zero" or not (OUT_ROOT / "fields" / esm / f"{item['scenario']}.nc").exists():
                continue
            parts = score_pair(esm, item["scenario"], table, mask, regions[keep], weights[keep], coverage[keep],
                               truth_root, training)
            for name, part in zip(rows, parts):
                rows[name] += part
            seams += seam_rows(esm, item["scenario"], mask)
            print(f"scored {esm} {item['scenario']}", flush=True)
    frames = {k: pd.DataFrame(v) for k, v in rows.items()}
    frames["coverage"] = pd.DataFrame(coverage_rows)
    frames["seam"] = pd.DataFrame(seams)
    frames["training"] = pd.DataFrame([{"esm": e, "mtp_training": ",".join(sorted(training["mtp"][e])),
                                        "mesmer_m_training": ",".join(sorted(training["m"][e])),
                                        "k2_training": "leave-one-scenario-out (arm A1)"} for e in jobs])
    frames["summary"] = summary_table(frames["scores"], frames["compare"])
    frames["focus"] = focus_table(frames["scores"])
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        suffix = ".csv.gz" if name == "scores" else ".csv"
        frame.to_csv(out / f"{name}{suffix}", index=False, float_format="%.5g")
    return frames


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    p = steps.add_parser("prepare", help="noise draws and job file")
    p.add_argument("--n-mc", type=int, default=N_MC)
    e = steps.add_parser("emulate", help="run MESMER-M-TP in the MESMER environment")
    e.add_argument("-j", "--jobs", type=int, default=2)
    e.add_argument("--threads", type=int, default=8, help="LOWESS workers per process")
    e.add_argument("--blas-threads", type=int, default=8)
    e.add_argument("--esm", nargs="+", default=list(mk.ESMS), choices=mk.ESMS)
    steps.add_parser("score", help="score (a) and (b) and write the tables")
    args = parser.parse_args(argv)
    if args.step == "prepare":
        jobs = prepare(args.n_mc)
        print(f"{sum(len(j['scenarios']) for j in jobs.values())} items written to {OUT_ROOT / 'jobs.json'}")
        return 0
    if args.step == "emulate":
        return int(emulate(args.jobs, args.threads, args.blas_threads, esms=tuple(args.esm)) > 0)
    frames = score_all()
    summary = frames["summary"]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3g}".format):
        print(summary[summary["group"] == "all"].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
