"""Stage 2 analysis pipeline: every emulator folder through A1, A2 and A5 against the ESM truth, into tidy tables.

Emulators are folders in the submission layout (`fastmip.ingest.Emulator`). The default set is the
MESMER K2 draft and the two idealized anchors; further folders (training-set arms, real submissions)
are added with `--emulator NAME=FOLDER`. Output in `results/stage2/` (columns: `fastmip.stage2.registry`):

    a1_regions.csv, a1_summary.csv   error over control-run noise per region / per run, group and emulator
    a2_regions.csv, a2_summary.csv   position between the anchors (operational emulators only)
    a5_regions.csv, a5_summary.csv   coverage of ESM member values by the 5-95 % band (single-member years;
                                     member-years of many-member years)
    truth_pairs.csv                  member counts, regimes and scenario descriptors of each ESM-scenario pair
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from fastmip import _mesmer  # noqa: F401  (overshoot_irf on sys.path)
from fastmip import ingest, kit, paths
from fastmip.stage1 import forms
from fastmip.stage1 import metrics as s1_metrics
from fastmip.stage2 import anchors, metrics

from overshoot_irf import paths as mesmer_paths  # noqa: E402

RESULTS_STAGE2: Path = paths.REPO_ROOT / "results" / "stage2"
K2_NAME = "MESMER-O-K2-draft"  # fastmip.mesmer_k2.EMULATOR
K2_FOLDER: Path = mesmer_paths.RESULTS_ROOT / "mesmer_k2_draft" / "submission" / K2_NAME
ANCHORS_ROOT: Path = mesmer_paths.RESULTS_ROOT / anchors.FOLDER
KEYS: tuple[str, ...] = ("emulator", "in_sample", "esm", "scenario", "variable", "family", "group")


def default_emulators() -> list[ingest.Emulator]:
    """Return the operational emulators of the default run: the MESMER K2 draft."""
    return [ingest.Emulator(K2_NAME, K2_FOLDER, "MESMER K2 draft")]


def region_weights() -> pd.Series:
    """Return the area of each kit region (sum of its cell weights), by abbreviation."""
    mask = kit.load_mask()
    return pd.Series(mask["weights"].sum(("lat", "lon")).values.astype(float), index=mask["region"].values.astype(str))


def stage1_classes(esm: str, scenario: str, variable: str) -> dict[str, dict[str, str]]:
    """Return the Stage 1 class of the best form against pattern scaling, per group and region ({} without a table)."""
    path = paths.RESULTS_STAGE1 / "metrics" / f"{esm}_{scenario}_{variable}_pairwise.csv"
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    names = set(table["comparison"])
    comparison = f"{forms.IRF_AOD} vs {forms.PS}" if f"{forms.IRF_AOD} vs {forms.PS}" in names else f"{forms.IRF} vs {forms.PS}"
    table = table[(table["comparison"] == comparison) & (table["abbrev"] != s1_metrics.GLOBAL)]
    return {g: dict(zip(t["abbrev"], t["resolution"])) for g, t in table.groupby("group")}


def _base(emulator: ingest.Emulator, a: ingest.Aligned, family: str, group: str, mask: np.ndarray) -> dict:
    """Return the key columns of the rows of one emulator, pair and group."""
    return {"emulator": emulator.name, "in_sample": emulator.in_sample, "esm": a.esm, "scenario": a.scenario,
            "variable": a.variable, "family": family, "group": group,
            "members": metrics.harmonic_mean(a.n_members[mask]) if mask.any() else np.nan}


def a1_frame(emulator: ingest.Emulator, a: ingest.Aligned, family: str, n_realisations: int) -> pd.DataFrame:
    """Return the A1 rows (group, region) of one emulator and pair, raw and with the sampling variance removed.

    sampling_over_noise is the sampling error of the delivered mean, sqrt(mse_mc) = sqrt(mean std^2 /
    n_realisations), over the noise floor (NaN without std or with one realisation).
    """
    frames = []
    has_mc = a.std is not None and n_realisations > 1
    for group, mask in metrics.group_masks(a.scored, a.regime).items():
        mc = metrics.mc_variance(a.std, n_realisations, mask, len(a.regions))
        scores = metrics.error_scores(a.truth, a.mean, mask, a.control_sd, a.n_members, mc)
        sampling = np.sqrt(mc) / scores["noise_sd"] if has_mc else np.full(len(a.regions), np.nan)
        frames.append(pd.DataFrame({**_base(emulator, a, family, group, mask), "region": a.regions, **scores,
                                    "sampling_over_noise": sampling}))
    return pd.concat(frames, ignore_index=True)


def a2_frame(emulator: ingest.Emulator, a: ingest.Aligned, ps: ingest.Aligned, best: ingest.Aligned, family: str,
             classes: dict[str, dict[str, str]], n_realisations: int = 1) -> pd.DataFrame:
    """Return the A2 rows (group, region) of one operational emulator and pair, on the years common to all three.

    The _debiased columns use the emulator MSE minus the sampling variance of its mean (signed); the
    anchors are deterministic and keep their MSE.
    """
    years = np.intersect1d(np.intersect1d(a.years, ps.years), best.years)
    a, ps, best = a.subset(years), ps.subset(years), best.subset(years)
    if not (list(a.regions) == list(ps.regions) == list(best.regions)):
        raise ValueError(f"The regions of {a.esm} {a.scenario} {a.variable} differ between the emulator and the anchors.")
    frames = []
    for group, mask in metrics.group_masks(a.scored, a.regime).items():
        m_emu, m_ps, m_best = (metrics.mse(x.truth, x.mean, mask) for x in (a, ps, best))
        cls = np.array([classes.get(group, {}).get(r, "") for r in a.regions], dtype=object)
        eligible, every = cls == s1_metrics.DETECT_A, np.ones(len(a.regions), bool)
        m_deb = m_emu - metrics.mc_variance(a.std, n_realisations, mask, len(a.regions))
        frames.append(pd.DataFrame({
            **_base(emulator, a, family, group, mask), "region": a.regions, "n_years": int(mask.sum()),
            "mse_emulator": m_emu, "mse_ps": m_ps, "mse_best": m_best, "stage1_class": cls, "eligible": eligible,
            "s": metrics.anchor_position(m_ps, m_emu, m_best, eligible),
            "s_raw": metrics.anchor_position(m_ps, m_emu, m_best, every),
            "mse_emulator_debiased": m_deb, "s_debiased": metrics.anchor_position(m_ps, m_deb, m_best, eligible),
            "s_raw_debiased": metrics.anchor_position(m_ps, m_deb, m_best, every)}))
    return pd.concat(frames, ignore_index=True)


def a5_frame(emulator: ingest.Emulator, a: ingest.Aligned, family: str) -> pd.DataFrame:
    """Return the A5 rows (group, region) of one emulator and pair; empty without a band or without member values.

    coverage counts the single-member years; coverage_members the member-years of the years with at least
    metrics.MANY_MEMBERS members; coverage_members_recentred the same members moved onto the emulator mean
    (metrics.recentre), which removes the forced-response error and leaves the band width.
    """
    if a.low is None or a.members is None:
        return pd.DataFrame()
    recentred = metrics.recentre(a.members, a.mean)
    frames = []
    for group, mask in metrics.group_masks(a.scored, a.regime).items():
        many = mask & (a.n_members >= metrics.MANY_MEMBERS)
        share, count = metrics.coverage(a.members, a.low, a.high, mask & (a.n_members == 1))
        share_m, count_m = metrics.coverage(a.members, a.low, a.high, many)
        if count.sum() + count_m.sum() == 0:
            continue
        frames.append(pd.DataFrame({**_base(emulator, a, family, group, mask), "region": a.regions,
                                    "n_values": count, "coverage": share,
                                    "n_member_values": count_m, "coverage_members": share_m,
                                    "coverage_members_recentred": metrics.coverage(recentred, a.low, a.high, many)[0]}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _q(x: pd.Series, q: float) -> float:
    """Return a quantile of the finite values (NaN for none)."""
    x = x.dropna()
    return float(x.quantile(q)) if len(x) else np.nan


def summarize(a1: pd.DataFrame, a2: pd.DataFrame, a5: pd.DataFrame, weights: pd.Series) -> dict[str, pd.DataFrame]:
    """Return one row per emulator, pair and group of each table (aggregation rules: fastmip.stage2.registry)."""
    out = {}
    rows = []
    for key, t in a1.groupby(list(KEYS), sort=False):
        r, rd = t["rmse_over_noise"], t["rmse_over_noise_debiased"]
        noise, w = t["noise_sd"].to_numpy(), weights.reindex(t["region"]).to_numpy()
        rows.append({**dict(zip(KEYS, key)), "members": t["members"].iloc[0], "n_years": int(t["n_years"].iloc[0]),
                     "n_regions": int(r.notna().sum()), "rmse_over_noise_median": _q(r, 0.5),
                     "rmse_over_noise_q25": _q(r, 0.25), "rmse_over_noise_q75": _q(r, 0.75),
                     "rmse_over_noise_pooled": metrics.pooled_ratio(t["mse"].to_numpy(), noise, w),
                     "share_above_noise": float((r > 1).sum() / max(r.notna().sum(), 1)),
                     "abs_bias_over_noise_median": _q(t["bias_over_noise"].abs(), 0.5),
                     "sampling_over_noise_median": _q(t["sampling_over_noise"], 0.5),
                     "rmse_over_noise_debiased_median": _q(rd, 0.5), "rmse_over_noise_debiased_q25": _q(rd, 0.25),
                     "rmse_over_noise_debiased_q75": _q(rd, 0.75),
                     "rmse_over_noise_debiased_pooled": metrics.pooled_ratio(t["mse_debiased"].to_numpy(), noise, w),
                     "share_above_noise_debiased": float((rd > 1).sum() / max(rd.notna().sum(), 1))})
    out["a1_summary"] = pd.DataFrame(rows)
    rows = []
    for key, t in (a2.groupby(list(KEYS), sort=False) if len(a2) else []):
        s, sd = t["s"], t["s_debiased"]
        rows.append({**dict(zip(KEYS, key)), "members": t["members"].iloc[0], "n_years": int(t["n_years"].iloc[0]),
                     "n_regions": len(t), "n_eligible": int(s.notna().sum()), "s_median": _q(s, 0.5),
                     "s_q25": _q(s, 0.25), "s_q75": _q(s, 0.75),
                     "share_below_ps": float((s < 0).sum() / max(s.notna().sum(), 1)),
                     "share_above_best": float((s > 1).sum() / max(s.notna().sum(), 1)),
                     "s_raw_median": _q(t["s_raw"], 0.5),
                     "s_debiased_median": _q(sd, 0.5), "s_debiased_q25": _q(sd, 0.25), "s_debiased_q75": _q(sd, 0.75),
                     "share_below_ps_debiased": float((sd < 0).sum() / max(sd.notna().sum(), 1)),
                     "share_above_best_debiased": float((sd > 1).sum() / max(sd.notna().sum(), 1)),
                     "s_raw_debiased_median": _q(t["s_raw_debiased"], 0.5)})
    out["a2_summary"] = pd.DataFrame(rows)
    rows = []
    pooled = lambda share, n: float(np.nansum(share * n) / n.sum()) if n.sum() else np.nan
    for key, t in (a5.groupby(list(KEYS), sort=False) if len(a5) else []):
        n, n_m = t["n_values"].to_numpy(float), t["n_member_values"].to_numpy(float)
        rows.append({**dict(zip(KEYS, key)), "members": t["members"].iloc[0], "n_regions": len(t),
                     "n_values": int(n.sum()), "coverage_median": _q(t["coverage"], 0.5),
                     "coverage_pooled": pooled(t["coverage"].to_numpy(), n),
                     "n_member_values": int(n_m.sum()), "coverage_members_median": _q(t["coverage_members"], 0.5),
                     "coverage_members_q10": _q(t["coverage_members"], 0.1),
                     "coverage_members_q90": _q(t["coverage_members"], 0.9),
                     "coverage_members_pooled": pooled(t["coverage_members"].to_numpy(), n_m),
                     "coverage_members_recentred_median": _q(t["coverage_members_recentred"], 0.5),
                     "coverage_members_recentred_pooled": pooled(t["coverage_members_recentred"].to_numpy(), n_m)})
    out["a5_summary"] = pd.DataFrame(rows)
    return out


def evaluate(emulators: list[ingest.Emulator], truth_root: Path, anchors_root: Path = ANCHORS_ROOT,
             out: Path | None = RESULTS_STAGE2) -> dict[str, pd.DataFrame]:
    """Score every emulator and both anchors on every truth file; write the tables to out (None: do not write)."""
    ps_emu, best_emu = anchors.emulators(anchors_root)
    everyone = [ps_emu, best_emu, *emulators]
    weights = region_weights()
    a1, a2, a5 = [], [], []
    for variable, scenario in ingest.truth_scenarios(truth_root):
        truth = ingest.load_truth(truth_root, variable, scenario)
        data = {e.name: ingest.load_regional(e, variable, scenario) for e in everyone}
        for esm in truth["esm"].values:
            family = str(truth["family"].sel(esm=esm).item())
            last = ingest.last_driver_year(scenario, esm)
            aligned: dict[str, ingest.Aligned] = {}
            n_real: dict[str, int] = {}
            for e in everyone:
                ds = data[e.name]
                a = ingest.align(truth, ds, esm, variable, scenario, last) if ds is not None else None
                if a is None:
                    continue
                aligned[e.name], n_real[e.name] = a, ingest.realisations_for(ds, esm)
                a1.append(a1_frame(e, a, family, n_real[e.name]))
                a5.append(a5_frame(e, a, family))
            ps, best = aligned.get(ps_emu.name), aligned.get(best_emu.name)
            if ps is None or best is None:
                continue
            classes = stage1_classes(esm, scenario, variable)
            for e in emulators:
                if e.name in aligned:
                    a2.append(a2_frame(e, aligned[e.name], ps, best, family, classes, n_real[e.name]))
    tables = {"a1_regions": pd.concat(a1, ignore_index=True),
              "a2_regions": pd.concat(a2, ignore_index=True) if a2 else pd.DataFrame(),
              "a5_regions": pd.concat([t for t in a5 if len(t)], ignore_index=True) if any(len(t) for t in a5) else pd.DataFrame()}
    tables |= summarize(tables["a1_regions"], tables["a2_regions"], tables["a5_regions"], weights)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.to_csv(out / f"{name}.csv", index=False)
        pairs = truth_root / "pairs.csv"
        if pairs.exists():
            shutil.copyfile(pairs, out / "truth_pairs.csv")
    return tables


def parse_emulator(text: str) -> ingest.Emulator:
    """Return an emulator from NAME=FOLDER (the folder is the model folder of the submission layout)."""
    name, _, folder = text.partition("=")
    if not folder:
        raise ValueError(f"Expected NAME=FOLDER, got {text!r}.")
    return ingest.Emulator(Path(folder).name, Path(folder).expanduser(), name)
