"""Stage 2 scores of the out-of-sample anchor ladder (ticket T-004): in-sample Stage 1, OOS Stage 1, the K2 draft.

Rungs, in order (RUNGS): the two in-sample Stage 1 anchors (`fastmip.stage2.anchors`), the in-sample parity pair
and the two out-of-sample anchors (`fastmip.stage1.oos`), and the MESMER-O K2 draft. Nothing here writes the
existing a1/a2/a5 tables. Output in results/stage2/:

    a1_oos_regions.csv, a1_oos_summary.csv   A1 of every rung (schema of a1_regions / a1_summary)
    a2_oos_regions.csv                       per region and group, on the years common to all rungs present: the MSE
                                             of each rung, s_oos = (mse_ps_oos - mse_k2) / (mse_ps_oos - mse_mem_oos),
                                             generalization costs and structure gaps (MSE differences)
    a2_oos_summary.csv                       per run and group: rung medians and pooled ratios of RMSE over noise,
                                             medians of the cost and gap columns in noise units, region counts

The pr columns `mse_*_kitref` score the OOS pr anchors with the K2 draft's own reference climatology
(`pr_mean_kit_reference`) in place of the truth's pr_clim.

    uv run python -m fastmip.stage2 evaluate-oos
"""

from __future__ import annotations

from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from fastmip import ingest
from fastmip.stage1 import metrics as s1_metrics
from fastmip.stage1 import oos
from fastmip.stage2 import anchors, metrics, pipeline

# Short key -> emulator name, in ladder order.
RUNGS: dict[str, str] = {"ps_in": anchors.PATTERN_SCALING, "best_in": anchors.BEST_FORM, "ps_gmt": oos.PS_GMT,
                         "mem_gmt": oos.MEM_GMT, "ps_oos": oos.PS_OOS, "mem_oos": oos.MEM_OOS, "k2": pipeline.K2_NAME}
KITREF: tuple[str, ...] = ("ps_oos", "mem_oos")  # rungs also scored against the emulator's own pr reference
# Cost and gap columns: name -> (minuend, subtrahend) as MSE columns.
DIFFERENCES: dict[str, tuple[str, str]] = {
    "gen_cost_ps": ("mse_ps_oos", "mse_ps_in"), "gen_cost_mem": ("mse_mem_oos", "mse_best_in"),
    "gen_cost_ps_parity": ("mse_ps_oos", "mse_ps_gmt"), "gen_cost_mem_parity": ("mse_mem_oos", "mse_mem_gmt"),
    "structure_gap_ps": ("mse_k2_debiased", "mse_ps_oos"), "structure_gap_mem": ("mse_k2_debiased", "mse_mem_oos")}
# Region counts of the summary: debiased K2 MSE above the MSE of each of these rungs.
EXCEEDS: tuple[str, ...] = ("ps_in", "ps_gmt", "ps_oos", "mem_oos")
KEYS: list[str] = ["esm", "scenario", "variable", "family", "group"]


def emulators(anchors_root: Path = pipeline.ANCHORS_ROOT) -> dict[str, ingest.Emulator]:
    """Return the emulator of each rung by short key (in-sample flags as fitted)."""
    ps, best = anchors.emulators(anchors_root)
    return {"ps_in": ps, "best_in": best, **{k: oos.emulators(anchors_root)[RUNGS[k]] for k in
                                            ("ps_gmt", "mem_gmt", "ps_oos", "mem_oos")},
            "k2": pipeline.default_emulators()[0]}


def with_kit_reference(ds: xr.Dataset | None) -> xr.Dataset | None:
    """Return a pr statistics dataset whose mean is the file's pr_mean_kit_reference (None without it)."""
    if ds is None:
        return None
    with xr.open_dataset(ds.attrs["source_file"]) as raw:
        if "pr_mean_kit_reference" not in raw:
            return None
        ref = raw["pr_mean_kit_reference"].load().transpose("esm", "year", "region")
    out = ds.copy()
    out["mean"] = (("esm", "year", "region"), ref.values)
    return out


def ratio(mse: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Return RMSE over noise per region; a signed (debiased) MSE is clipped at 0 before the sqrt."""
    return np.sqrt(np.clip(mse, 0.0, None)) / noise


def a2_oos_frame(aligned: dict[str, ingest.Aligned], family: str, classes: dict[str, dict[str, str]],
                 n_realisations: int) -> pd.DataFrame:
    """Return the ladder rows (group, region) of one pair on the years common to every rung present.

    Missing rungs give NaN columns. The K2 debiased MSE subtracts its sampling variance (metrics.mc_variance).
    """
    years = reduce(np.intersect1d, [a.years for a in aligned.values()])
    sub = {k: a.subset(years) for k, a in aligned.items()}
    ref = sub.get("k2", next(iter(sub.values())))
    if any(list(a.regions) != list(ref.regions) for a in sub.values()):
        raise ValueError(f"The regions of {ref.esm} {ref.scenario} {ref.variable} differ between rungs.")
    n_regions = len(ref.regions)
    nan = np.full(n_regions, np.nan)
    frames = []
    for group, mask in metrics.group_masks(ref.scored, ref.regime).items():
        m = {f"mse_{k}": metrics.mse(sub[k].truth, sub[k].mean, mask) if k in sub else nan for k in
             [*RUNGS, *(f"{k}_kitref" for k in KITREF)]}
        k2 = sub.get("k2")
        m["mse_k2_debiased"] = (m["mse_k2"] - metrics.mc_variance(k2.std, n_realisations, mask, n_regions)
                                if k2 is not None else nan)
        noise = metrics.noise_floor(ref.control_sd, ref.n_members, mask) if mask.any() else nan
        cls = np.array([classes.get(group, {}).get(r, "") for r in ref.regions], dtype=object)
        eligible, every = cls == s1_metrics.DETECT_A, np.ones(n_regions, bool)
        position = {"s_oos": (m["mse_k2"], every), "s_oos_debiased": (m["mse_k2_debiased"], every),
                    "s_oos_eligible": (m["mse_k2"], eligible),
                    "s_oos_debiased_eligible": (m["mse_k2_debiased"], eligible)}
        frames.append(pd.DataFrame({
            "esm": ref.esm, "scenario": ref.scenario, "variable": ref.variable, "family": family, "group": group,
            "region": ref.regions, "rungs": ",".join(sub), "n_years": int(mask.sum()),
            "members": metrics.harmonic_mean(ref.n_members[mask]) if mask.any() else np.nan,
            "noise_sd": noise, "stage1_class": cls, "eligible": eligible, **m,
            **{name: metrics.anchor_position(m["mse_ps_oos"], emu, m["mse_mem_oos"], ok)
               for name, (emu, ok) in position.items()},
            **{name: m[a] - m[b] for name, (a, b) in DIFFERENCES.items()}}))
    return pd.concat(frames, ignore_index=True)


def summarize_a2(a2: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    """Return one row per run and group: rung medians and pooled ratios, cost medians in noise units, counts."""
    rows = []
    mse_cols = [f"mse_{k}" for k in RUNGS] + ["mse_k2_debiased"] + [f"mse_{k}_kitref" for k in KITREF]
    for key, t in a2.groupby(KEYS, sort=False):
        noise, w = t["noise_sd"].to_numpy(float), weights.reindex(t["region"]).to_numpy(float)
        eligible = t["eligible"].to_numpy(bool)
        row = {**dict(zip(KEYS, key)), "rungs": t["rungs"].iloc[0], "n_years": int(t["n_years"].iloc[0]),
               "members": t["members"].iloc[0], "n_regions": len(t), "n_eligible": int(eligible.sum())}
        r = {c: ratio(t[c].to_numpy(float), noise) for c in mse_cols}
        for c in mse_cols:
            name = c[4:]
            row[f"{name}_median"] = float(np.nanmedian(r[c])) if np.isfinite(r[c]).any() else np.nan
            row[f"{name}_pooled"] = metrics.pooled_ratio(t[c].to_numpy(float), noise, w)
        for name, (a, b) in DIFFERENCES.items():
            d = r[a] - r[b]
            row[f"{name}_median"] = float(np.nanmedian(d)) if np.isfinite(d).any() else np.nan
        deb = t["mse_k2_debiased"].to_numpy(float)
        for k in EXCEEDS:
            other = t[f"mse_{k}"].to_numpy(float)
            ok = np.isfinite(deb) & np.isfinite(other)
            row[f"n_k2_above_{k}"] = int((deb[ok] > other[ok]).sum())
            row[f"n_k2_above_{k}_eligible"] = int((deb[ok & eligible] > other[ok & eligible]).sum())
            row[f"n_compared_{k}"], row[f"n_compared_{k}_eligible"] = int(ok.sum()), int((ok & eligible).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate(truth_root: Path, anchors_root: Path = pipeline.ANCHORS_ROOT,
             out: Path | None = pipeline.RESULTS_STAGE2) -> dict[str, pd.DataFrame]:
    """Score every rung on every truth pair; write the four *_oos tables to out (None: do not write)."""
    rungs = emulators(anchors_root)
    weights = pipeline.region_weights()
    a1, a2 = [], []
    for variable, scenario in ingest.truth_scenarios(truth_root):
        truth = ingest.load_truth(truth_root, variable, scenario)
        data = {k: ingest.load_regional(e, variable, scenario) for k, e in rungs.items()}
        if variable == "pr":
            data |= {f"{k}_kitref": with_kit_reference(data[k]) for k in KITREF}
        for esm in truth["esm"].values:
            family = str(truth["family"].sel(esm=esm).item())
            last = ingest.last_driver_year(scenario, esm)
            aligned, n_real = {}, {}
            for k, ds in data.items():
                a = ingest.align(truth, ds, esm, variable, scenario, last) if ds is not None else None
                if a is None:
                    continue
                aligned[k], n_real[k] = a, ingest.realisations_for(ds, esm)
                if k in rungs:
                    a1.append(pipeline.a1_frame(rungs[k], a, family, n_real[k]))
            if "k2" in aligned and len(aligned) > 1:
                a2.append(a2_oos_frame(aligned, family, pipeline.stage1_classes(esm, scenario, variable),
                                       n_real["k2"]))
    a1_regions = pd.concat(a1, ignore_index=True)
    a2_regions = pd.concat(a2, ignore_index=True) if a2 else pd.DataFrame()
    tables = {"a1_oos_regions": a1_regions,
              "a1_oos_summary": pipeline.summarize(a1_regions, pd.DataFrame(), pd.DataFrame(), weights)["a1_summary"],
              "a2_oos_regions": a2_regions,
              "a2_oos_summary": summarize_a2(a2_regions, weights) if len(a2_regions) else pd.DataFrame()}
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.to_csv(out / f"{name}.csv", index=False)
    return tables
