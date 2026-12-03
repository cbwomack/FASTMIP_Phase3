"""Does the interannual variability of the ESM about its forced response change with warming (TODO S1-13, MES-6)?

Every score of the project divides by the control-run sd, and the bands of the MESMER K2 draft are
control-run draws. This script tests whether the control sd is the right yardstick in the forced runs,
per ESM-scenario pair of Stage 2, region (61 land-ocean regions), variable and GMT bin (0.5 K, on the
LOWESS 21 yr smooth of the ESM's global mean). Units: tas in K; pr in mm/day and as the log10 ratio of
the spec. Two estimates:

- members: the across-member sd (deviation from the ensemble mean of the year, ddof 1) in years with at
  least truth.MIN_MEMBERS_SD members, all years of the chain. No emulator and no smoothing enter. The
  reference is the sd of the linearly detrended control run (the noise floor of the project).
- highpass: the sd of each member minus its own LOWESS 21 yr smooth, on the scored years (historical
  left out: volcanic years are forced), every member with values pooled. The control members get the same
  filter, so the reference is fair. Pairs without member files (MPI-ESM1-2-LR ssp119) use the ensemble mean
  times sqrt(member count) instead (method highpass_mean; forced high-frequency signals are amplified).

Uncertainty: bootstrap of the variance ratio (members resampled for "members"; blocks of 5 years for
"highpass"; control blocks of 10 or 5 years). p is the two-sided bootstrap p of ratio = 1; Benjamini-Hochberg
over the 61 regions of one pair, unit, method and bin, at q = 0.05.

    uv run python scripts/residual_variance_vs_warming.py [--boot 4000] [--out DIR]

Tables in results/mesmer_k2_draft/variance/: bins.csv.gz (one row per pair, unit, method, bin, region),
summary_pairs.csv, summary_esm.csv, pr_scaling.csv, pr_change.csv, fairness.csv, fairness_regions.csv,
cases.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from fastmip import _mesmer  # noqa: F401  (overshoot_irf on sys.path)
from fastmip import ingest, paths
from fastmip.esm.config import DataRoots
from fastmip.stage1 import inputs
from fastmip.stage1.surrogates import LOWESS_WINDOW, lowess
from fastmip.stage2 import pipeline, truth

OUT: Path = paths.REPO_ROOT / "results" / "mesmer_k2_draft" / "variance"
BIN_WIDTH = 0.5  # K
MIN_YEARS_MEMBERS = 10  # also the fewest years of a highpass bin
MIN_VALUES_HIGHPASS = 20
BLOCK_HIGHPASS = 5
BLOCK_CONTROL = 10
FDR_Q = 0.05
FAIR: tuple[float, float] = (0.9, 1.1)
UNITS: dict[str, tuple[str, ...]] = {"tas": ("K",), "pr": ("mm_day", "log_ratio")}


def bh_reject(p: np.ndarray, q: float = FDR_Q) -> np.ndarray:
    """Return the Benjamini-Hochberg rejections at FDR q (NaN p never rejects)."""
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    out = np.zeros(p.shape, bool)
    if not ok.any():
        return out
    ps = p[ok]
    order = np.argsort(ps)
    m = len(ps)
    passed = ps[order] <= q * np.arange(1, m + 1) / m
    k = np.nonzero(passed)[0].max() + 1 if passed.any() else 0
    rej = np.zeros(m, bool)
    rej[order[:k]] = True
    out[ok] = rej
    return out


def highpass(x: np.ndarray, window: int = LOWESS_WINDOW) -> np.ndarray:
    """Return x (year, region) minus its LOWESS smooth on each run of finite years; NaN on runs shorter than window."""
    out = np.full(x.shape, np.nan)
    finite = np.isfinite(x).all(1)
    edges = np.flatnonzero(np.diff(np.r_[0, finite.astype(int), 0]))
    for start, end in zip(edges[::2], edges[1::2]):
        if end - start >= window:
            seg = x[start:end]
            out[start:end] = seg - lowess(seg.T, window).T
    return out


def block_sums(sq: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    """Return per block of consecutive rows the sum of sq (block, region) and the row count (block,); rows may be NaN."""
    sums, counts = [], []
    for start in range(0, len(sq), block):
        part = sq[start:start + block]
        ok = np.isfinite(part).all(1)
        if ok.any():
            sums.append(part[ok].sum(0))
            counts.append(ok.sum())
    return np.array(sums).reshape(-1, sq.shape[1]), np.array(counts, float)


def boot_var(sums: np.ndarray, weights: np.ndarray, rng: np.random.Generator, n_boot: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the variance sum(sums) / sum(weights) (region,) and its bootstrap draws (boot, region), units resampled."""
    k = len(weights)
    counts = rng.multinomial(k, np.full(k, 1.0 / k), size=n_boot).astype(float)
    return sums.sum(0) / weights.sum(), (counts @ sums) / (counts @ weights)[:, None]


def ratio_stats(var: np.ndarray, var_b: np.ndarray, ctrl: np.ndarray, ctrl_b: np.ndarray) -> dict[str, np.ndarray]:
    """Return the sd ratio, its 95 % bootstrap interval and the two-sided bootstrap p of ratio = 1, per region."""
    r_b = np.sqrt(var_b / ctrl_b)
    p = 2 * np.minimum((r_b <= 1).mean(0), (r_b >= 1).mean(0))
    return {"ratio": np.sqrt(var / ctrl), "ci_low": np.quantile(r_b, 0.025, axis=0),
            "ci_high": np.quantile(r_b, 0.975, axis=0), "p": np.maximum(p, 1.0 / len(r_b))}


def to_units(x: np.ndarray, unit: str, clim: np.ndarray | None) -> np.ndarray:
    """Return spec-unit values (K or log ratio) in the analysis unit (mm/day from the log ratio)."""
    return truth.from_log_ratio(x, clim) if unit == "mm_day" else x


def control_series(roots: DataRoots, spec: inputs.RunSpec, variable: str, unit: str,
                   clim: np.ndarray | None) -> list[np.ndarray]:
    """Return the detrended control members (year, region) in the analysis unit (log ratio: placed on clim)."""
    pool = inputs.load_control(roots, spec, variable)
    if unit != "log_ratio":
        return pool.regional
    return [truth.to_log_ratio(np.clip(clim + a, 0.0, None), clim) for a in pool.regional]


def analyse_pair(t: xr.Dataset, esm: str, scenario: str, variable: str, roots: DataRoots,
                 rng: np.random.Generator, n_boot: int) -> list[pd.DataFrame]:
    """Return the bin rows (one frame per unit, method and bin) of one ESM-scenario pair and variable."""
    x = t.sel(esm=esm)
    years = x["year"].values
    n = x["n_members"].values.astype(int)
    valid = n > 0
    years, n = years[valid], n[valid]
    regions = x["region"].values.astype(str)
    gmt = x["gmt"].values[valid]
    g_smooth = lowess(gmt, LOWESS_WINDOW)
    bins = np.floor(g_smooth / BIN_WIDTH) * BIN_WIDTH
    scored = x["scored"].values[valid].astype(bool)
    members = x[f"{variable}_members"].transpose("member", "year", "region").values.astype(float)[:, valid]
    members = members[np.isfinite(members).any(axis=(1, 2))]
    mean_spec = x[f"{variable}_mean"].values[valid]
    clim = x["pr_clim"].values if variable == "pr" else None
    pr_rel = x["pr_mm_day"].values[valid] / clim if variable == "pr" else None
    spec = truth.find_spec(esm, scenario)
    frames = []
    for unit in UNITS[variable]:
        ctrl = control_series(roots, spec, variable, unit, clim if unit == "log_ratio" else None)
        ctrl_sum, ctrl_w = block_sums(np.concatenate([c ** 2 for c in ctrl]), BLOCK_CONTROL)
        ctrl_var, ctrl_b = boot_var(ctrl_sum, ctrl_w, rng, n_boot)
        ctrl_hp = np.concatenate([highpass(c) ** 2 for c in ctrl])
        hp_sum, hp_w = block_sums(ctrl_hp, BLOCK_HIGHPASS)
        hp_var, hp_b = boot_var(hp_sum, hp_w, rng, n_boot)
        vals = to_units(members, unit, clim)
        complete = np.isfinite(vals).all(2)
        count = complete.sum(0)
        many = (count >= truth.MIN_MEMBERS_SD) & (count == n)
        dev = vals - np.nanmean(np.where(complete[..., None], vals, np.nan), axis=0)[None]
        hp_members = np.stack([highpass(v) for v in vals]) if len(vals) else np.empty((0, *mean_spec.shape))
        if not complete.any():  # no member files: the ensemble mean times sqrt(n)
            mean_u = to_units(mean_spec, unit, clim)
            hp_members = (highpass(mean_u) * np.sqrt(n)[:, None])[None]
        hp_method = "highpass" if complete.any() else "highpass_mean"
        for b in np.unique(bins):
            in_bin = bins == b
            base = {"esm": esm, "scenario": scenario, "variable": variable, "unit": unit, "bin_low": b,
                    "region": regions}
            # members: one bootstrap unit per member
            sel = in_bin & many
            if sel.sum() >= MIN_YEARS_MEMBERS:
                d2 = np.where(complete[:, sel, None], dev[:, sel] ** 2, 0.0)
                w = (complete[:, sel] * ((count[sel] - 1) / count[sel])[None]).sum(1)
                keep = w > 0
                var, var_b = boot_var(d2.sum(1)[keep], w[keep], rng, n_boot)
                frames.append(pd.DataFrame({**base, "method": "members", "n_years": int(sel.sum()),
                                            "n_values": int(complete[:, sel].sum()), "members": float(np.median(count[sel])),
                                            "gmt_mean": float(g_smooth[sel].mean()),
                                            "pr_rel_mean": pr_rel[sel].mean(0) if pr_rel is not None else np.nan,
                                            "sd": np.sqrt(var), "control_sd": np.sqrt(ctrl_var),
                                            **ratio_stats(var, var_b, ctrl_var, ctrl_b)}))
            # highpass: blocks of 5 bin-years per member
            sel = in_bin & scored
            sums, ws = [], []
            for series in hp_members:
                s, c = block_sums(series[sel] ** 2, BLOCK_HIGHPASS)
                sums.append(s)
                ws.append(c)
            if not sums:
                continue
            sums_a, ws_a = np.concatenate(sums), np.concatenate(ws)
            if ws_a.sum() >= MIN_VALUES_HIGHPASS and sel.sum() >= MIN_YEARS_MEMBERS:
                var, var_b = boot_var(sums_a, ws_a, rng, n_boot)
                frames.append(pd.DataFrame({**base, "method": hp_method, "n_years": int(sel.sum()),
                                            "n_values": int(ws_a.sum()), "members": float(np.median(n[sel])),
                                            "gmt_mean": float(g_smooth[sel].mean()),
                                            "pr_rel_mean": pr_rel[sel].mean(0) if pr_rel is not None else np.nan,
                                            "sd": np.sqrt(var), "control_sd": np.sqrt(hp_var),
                                            **ratio_stats(var, var_b, hp_var, hp_b)}))
    return frames


GROUP: list[str] = ["esm", "scenario", "variable", "unit", "method", "bin_low"]


def summarize_pairs(rows: pd.DataFrame) -> pd.DataFrame:
    """Return one row per pair, unit, method and bin: median and range of the ratio, shares of significant and fair regions."""
    out = []
    for key, g in rows.groupby(GROUP, sort=False):
        r = g["ratio"]
        out.append({**dict(zip(GROUP, key)), "n_years": int(g["n_years"].iloc[0]), "members": g["members"].iloc[0],
                    "gmt_mean": g["gmt_mean"].iloc[0], "n_regions": len(g), "ratio_median": r.median(),
                    "ratio_q10": r.quantile(0.1), "ratio_q90": r.quantile(0.9), "ratio_min": r.min(), "ratio_max": r.max(),
                    "share_higher": float((g["significant"] & (r > 1)).mean()),
                    "share_lower": float((g["significant"] & (r < 1)).mean()),
                    "share_fair": float(r.between(*FAIR).mean())})
    return pd.DataFrame(out)


def summarize_esm(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return per ESM, variable, unit and method the lowest and the warmest bin over its pairs."""
    out = []
    for key, g in pairs.groupby(["esm", "variable", "unit", "method"], sort=False):
        for which, row in (("coolest", g.loc[g["bin_low"].idxmin()]), ("warmest", g.loc[g["bin_low"].idxmax()])):
            out.append({**dict(zip(["esm", "variable", "unit", "method"], key)), "bin": which,
                        **row.drop(["esm", "variable", "unit", "method"]).to_dict()})
    return pd.DataFrame(out)


def pr_scaling(rows: pd.DataFrame) -> pd.DataFrame:
    """Return per pair, method and region the slope of log sd on log mean pr (mm/day) across GMT bins.

    Slope 1: sd proportional to the mean (the log ratio then removes the change); 0: sd constant.
    Only regions with at least 3 bins and a mean change across bins above 10 %.
    """
    out = []
    pr = rows[(rows["variable"] == "pr") & (rows["unit"] == "mm_day")]
    for key, g in pr.groupby(["esm", "scenario", "method", "region"], sort=False):
        lm, ls = np.log(g["pr_rel_mean"].to_numpy()), np.log(g["sd"].to_numpy())
        ok = np.isfinite(lm) & np.isfinite(ls)
        if ok.sum() < 3 or np.ptp(lm[ok]) < np.log(1.1):
            continue
        slope, intercept = np.polyfit(lm[ok], ls[ok], 1)
        out.append({**dict(zip(["esm", "scenario", "method", "region"], key)), "n_bins": int(ok.sum()),
                    "log_mean_range": float(np.ptp(lm[ok])), "slope": float(slope)})
    return pd.DataFrame(out)


def pr_change(rows: pd.DataFrame) -> pd.DataFrame:
    """Return the median sd ratio (mm/day and log ratio) per ESM, method and class of regional mean pr change."""
    pr = rows[rows["variable"] == "pr"].copy()
    edges = [-np.inf, 0.8, 0.95, 1.05, 1.2, 1.5, np.inf]
    labels = ["< -20 %", "-20 to -5 %", "-5 to +5 %", "+5 to +20 %", "+20 to +50 %", "> +50 %"]
    pr["pr_change"] = pd.cut(pr["pr_rel_mean"], edges, labels=labels)
    t = pr.groupby(["esm", "method", "pr_change", "unit"], observed=True)["ratio"].agg(["median", "count"]).reset_index()
    wide = t.pivot_table(index=["esm", "method", "pr_change"], columns="unit", values=["median", "count"], observed=True)
    wide.columns = [f"ratio_{unit}" if stat == "median" else f"n_{unit}" for stat, unit in wide.columns]
    return wide.reset_index()


def fairness(rows: pd.DataFrame) -> pd.DataFrame:
    """Return per ESM, variable, unit, method and region the ratio at the warmest bin of that ESM and method.

    Where two pairs reach the same warmest bin, the one with more years in it counts. class: fair (ratio
    within FAIR), higher or lower; significant from the BH test of that bin.
    """
    out = []
    for key, g in rows.groupby(["esm", "variable", "unit", "method"], sort=False):
        warm = g[g["bin_low"] == g["bin_low"].max()]
        warm = warm[warm["scenario"] == warm.groupby("scenario")["n_years"].first().idxmax()]
        for _, r in warm.iterrows():
            span = g[g["region"] == r["region"]]["ratio"]
            out.append({"esm": key[0], "variable": key[1], "unit": key[2], "method": key[3], "scenario": r["scenario"],
                        "bin_low": r["bin_low"], "region": r["region"], "ratio": r["ratio"], "ci_low": r["ci_low"],
                        "ci_high": r["ci_high"], "significant": r["significant"],
                        "ratio_min_over_bins": span.min(), "ratio_max_over_bins": span.max(),
                        "class": "fair" if FAIR[0] <= r["ratio"] <= FAIR[1] else ("higher" if r["ratio"] > 1 else "lower")})
    return pd.DataFrame(out)


def fairness_regions(fair: pd.DataFrame) -> pd.DataFrame:
    """Return per variable, unit, method and region the count of ESMs in each class and the median ratio over ESMs."""
    fair = fair[fair["method"] != "highpass_mean"]
    out = fair.groupby(["variable", "unit", "method", "region"]).agg(
        n_esms=("esm", "size"), n_fair=("class", lambda c: int((c == "fair").sum())),
        n_higher=("class", lambda c: int((c == "higher").sum())), n_lower=("class", lambda c: int((c == "lower").sum())),
        n_significant=("significant", "sum"), ratio_median=("ratio", "median"), ratio_min=("ratio", "min"),
        ratio_max=("ratio", "max"))
    return out.reset_index()


def k2_scatter(esm: str, scenario: str, variable: str, region: str, first: int, last: int | None = None,
               mm_day: bool = True) -> float:
    """Return the sd of the ESM ensemble mean minus the K2 draft mean in one region over [first, last] (pr in mm/day)."""
    root = truth.default_root()
    t = ingest.load_truth(root, variable, scenario)
    e = ingest.load_regional(pipeline.default_emulators()[0], variable, scenario)
    if t is None or e is None:
        return np.nan
    a = ingest.align(t, e, esm, variable, scenario, ingest.last_driver_year(scenario, esm))
    keep = (a.years >= first) & (a.years <= (last or a.years[-1]))
    i = list(a.regions).index(region)
    esm_v, emu = a.truth[keep, i], a.mean[keep, i]
    if variable == "pr" and mm_day:
        clim = t.sel(esm=esm)["pr_clim"].sel(region=region).item()
        esm_v, emu = truth.from_log_ratio(esm_v, clim), truth.from_log_ratio(emu, clim)
    return float(np.std(esm_v - emu, ddof=1))


def cases(rows: pd.DataFrame, roots: DataRoots) -> pd.DataFrame:
    """Return the named cases: IPSL-CM6A-LR ssp534-over pr ARP, MIROC6 ssp534-over tas, ACCESS-ESM1-5 f2 spread."""
    out: list[dict] = []
    t = ingest.load_truth(truth.default_root(), "pr", "ssp534-over").sel(esm="IPSL-CM6A-LR", region="ARP")
    years, pr = t["year"].values, t["pr_mm_day"].values
    member = t["pr_members"].values  # log ratio
    clim = float(t["pr_clim"])
    x = truth.from_log_ratio(member[0], clim)
    spec = truth.find_spec("IPSL-CM6A-LR", "ssp534-over")
    ctrl = inputs.load_control(roots, spec, "pr")
    abbrevs = list(ingest.load_truth(truth.default_root(), "pr", "ssp534-over")["region"].values)
    k = abbrevs.index("ARP")
    ctrl_arp = [c[:, k:k + 1] for c in ctrl.regional]
    hp_ctrl = np.sqrt(np.nanmean(np.concatenate([highpass(c) ** 2 for c in ctrl_arp])))
    single = np.isfinite(x)
    hp = highpass(np.where(single, x, np.nan)[:, None])[:, 0]
    for label, sel in (("2015-2039", (years >= 2015) & (years <= 2039)), ("2040-2300", years >= 2040),
                       ("2040-2100", (years >= 2040) & (years <= 2100)), ("2101-2300", years > 2100)):
        out.append({"case": "IPSL-CM6A-LR ssp534-over pr ARP (mm/day)", "window": label,
                    "esm_mean_pr": float(np.nanmean(pr[sel])), "clim": clim,
                    "control_sd_detrended": float(t["control_sd_mm_day"]), "control_sd_highpass": float(hp_ctrl),
                    "esm_highpass_sd": float(np.nanstd(hp[sel], ddof=1)),
                    "ratio_highpass": float(np.nanstd(hp[sel], ddof=1) / hp_ctrl),
                    "esm_minus_k2_sd": k2_scatter("IPSL-CM6A-LR", "ssp534-over", "pr", "ARP", int(years[sel][0]),
                                                  int(years[sel][-1]))})
    sub = rows[(rows["esm"] == "MIROC6") & (rows["scenario"] == "ssp534-over") & (rows["variable"] == "tas")]
    for (method, b), g in sub.groupby(["method", "bin_low"]):
        out.append({"case": "MIROC6 ssp534-over tas (K), median region", "window": f"{method} GMT {b:.1f}-{b + BIN_WIDTH:.1f} K",
                    "n_years": int(g["n_years"].iloc[0]), "ratio_median": g["ratio"].median(),
                    "ratio_q10": g["ratio"].quantile(0.1), "ratio_q90": g["ratio"].quantile(0.9),
                    "share_higher": float((g["significant"] & (g["ratio"] > 1)).mean())})
    sub = rows[(rows["esm"] == "MIROC6") & (rows["scenario"] == "ssp119") & (rows["variable"] == "tas") &
               (rows["method"] == "members")]
    for b, g in sub.groupby("bin_low"):
        out.append({"case": "MIROC6 ssp119 tas (K), median region, 50 members", "window": f"members GMT {b:.1f}-{b + BIN_WIDTH:.1f} K",
                    "n_years": int(g["n_years"].iloc[0]), "ratio_median": g["ratio"].median(),
                    "ratio_q10": g["ratio"].quantile(0.1), "ratio_q90": g["ratio"].quantile(0.9),
                    "share_higher": float((g["significant"] & (g["ratio"] > 1)).mean())})
    # ACCESS-ESM1-5 ssp534-over f2: do the 40 members start from one state in 2041?
    t = ingest.load_truth(truth.default_root(), "tas", "ssp534-over").sel(esm="ACCESS-ESM1-5")
    sd = t["tas_std"].values
    ctrl = inputs.load_control(roots, truth.find_spec("ACCESS-ESM1-5", "ssp534-over"), "tas")
    csd = np.concatenate(ctrl.regional).std(0, ddof=1)
    y = t["year"].values
    for a, b in ((2041, 2042), (2043, 2045), (2046, 2050), (2051, 2060), (2061, 2100)):
        sel = (y >= a) & (y <= b)
        out.append({"case": "ACCESS-ESM1-5 ssp534-over tas f2 members (K), median region", "window": f"{a}-{b}",
                    "ratio_median": float(np.nanmedian(np.sqrt(np.nanmean(sd[sel] ** 2, 0)) / csd))})
    return pd.DataFrame(out)


def main(argv: list[str] | None = None) -> int:
    """Run the analysis on every truth file and write the tables."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--boot", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    roots = DataRoots.from_env()
    rng = np.random.default_rng(args.seed)
    root = truth.default_root(roots)
    frames: list[pd.DataFrame] = []
    for variable, scenario in ingest.truth_scenarios(root):
        t = ingest.load_truth(root, variable, scenario)
        if f"{variable}_members" not in t:
            raise SystemExit("The truth files hold no members; run `uv run python -m fastmip.stage2 truth` first.")
        for esm in t["esm"].values:
            frames += analyse_pair(t, str(esm), scenario, variable, roots, rng, args.boot)
            print(f"{variable} {scenario} {esm}", flush=True)
    rows = pd.concat(frames, ignore_index=True)
    rows["significant"] = False
    for _, idx in rows.groupby(GROUP, sort=False).groups.items():
        rows.loc[idx, "significant"] = bh_reject(rows.loc[idx, "p"].to_numpy())
    args.out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out / "bins.csv.gz", index=False, float_format="%.5g")
    pairs = summarize_pairs(rows)
    pairs.to_csv(args.out / "summary_pairs.csv", index=False, float_format="%.4g")
    summarize_esm(pairs).to_csv(args.out / "summary_esm.csv", index=False, float_format="%.4g")
    pr_scaling(rows).to_csv(args.out / "pr_scaling.csv", index=False, float_format="%.4g")
    pr_change(rows).to_csv(args.out / "pr_change.csv", index=False, float_format="%.4g")
    fair = fairness(rows)
    fair.to_csv(args.out / "fairness.csv", index=False, float_format="%.4g")
    fairness_regions(fair).to_csv(args.out / "fairness_regions.csv", index=False, float_format="%.4g")
    cases(rows, roots).to_csv(args.out / "cases.csv", index=False, float_format="%.4g")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
