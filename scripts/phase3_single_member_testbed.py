"""Single-member testbed for the FASTMIP Phase 3 data request (Step 3e).

Question: a Stage 2 run with one ESM member gives one noisy GMST to drive the
emulators and one noisy truth to score them. How does the choice of the
driver change the error that we measure?

The testbed takes runs with many members, treats each member m in turn as
the only member, and compares its error estimate with an oracle estimate
from the other members. The emulators are the Stage 1 reference forms (PS,
IRF; PS+AOD and IRF+AOD where dAOD exists), fitted with the Stage 1 code on
the ensemble mean of the other members (leave one out), so member m never
enters the fit.

Drivers of member m (forms.evaluate):

- oracle: G of the ensemble mean of the other members (option c at its best);
- raw: G of member m (option a);
- lowess21: LOWESS of G of member m over 21 years (option b; Stage 1 G~);
- lowess50: LOWESS over 50 years. It approximates the MESMER smoothing
  (mesmer.stats.lowess, n_steps=50, per scenario node), which is not
  installed here.

Truths: member m, and the ensemble mean of the other members. The error
metrics are the annual MSE and the MSE of 20-year window means (option d),
per AR6 region and GLOBAL (area-weighted). The noise variance of the truth
(annual control variance, or sigma_20^2, over the member count) gives the
noise-corrected estimate of the structural error. Further outputs: the peak
height, the peak year and the post-peak fall of each driver; the interannual
variability of emulated realisations (raw or smoothed driver plus control
noise) against the ESM member, which shows the double count of option a;
the noise variance of one forced-run member over the piControl noise
variance (noise_ratio), which tests the noise scale of option d.

Runs: CanESM5 ssp119 (25 members) and MIROC6 ssp119 (50), with the whole
chain from 1850; ACCESS-ESM1-5 ssp534-over (40 f2 members from 2041). The
ACCESS f1 parents (historical, ssp585 to 2040) exist only as ensemble means,
so every member series holds the ensemble mean before 2041. The main window
of ACCESS is 2051-2300, away from the join of the LOWESS window.

The script reads processed data and the Stage 1 fit files only. It writes
CSV files to --out.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD \\
        uv run python scripts/phase3_single_member_testbed.py -j 16
    ... --cases CanESM5:ssp119 --variables tas --members 2 --out $TMPDIR/testbed_smoke
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from overshoot_irf.diagnostics.hysteresis import ControlPool, control_block_sd, lowess
from overshoot_irf.diagnostics.hysteresis_members import load_members

from fastmip.esm import config
from fastmip.esm.naming import processed_path
from fastmip.stage1 import forms, inputs, metrics, stage

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "notes" / "phase3_data_request" / "testbed"
FITS = ROOT / "results" / "stage1" / "fits"
CASES: tuple[str, ...] = ("CanESM5:ssp119", "MIROC6:ssp119", "ACCESS-ESM1-5:ssp534-over")
VARIABLES: tuple[str, ...] = ("tas", "pr")
DRIVERS: tuple[str, ...] = ("oracle", "raw", "lowess21", "lowess50")
TRUTHS: tuple[str, ...] = ("member", "others")
# ACCESS-ESM1-5 ssp534-over: first year of the f2 members, and first year of the main window.
ACCESS_FIRST, ACCESS_MAIN = 2041, 2051
# Running mean (years) that defines the peak of the oracle G.
PEAK_SMOOTH = 5
# Years at the end of the window that define the post-peak level.
END_YEARS = 10


@dataclass
class Case:
    """The member series of one run and variable, with everything a member task needs."""

    esm: str
    run: str
    variable: str
    members: list[str]
    years: np.ndarray
    G: np.ndarray            # (M, N)
    T: np.ndarray            # (M, N, R)
    aod: np.ndarray | None   # (N, R), ensemble-mean dAOD
    weights: np.ndarray      # (R,)
    abbrevs: np.ndarray      # (R,)
    groups: dict[str, np.ndarray]
    forms: tuple[str, ...]
    pool: ControlPool
    v1: np.ndarray           # (R,), annual control variance
    v20: np.ndarray          # (R,), variance of 20-year control means
    beta_g: np.ndarray       # (R,), regression of regional on global control noise


def _ssp119_members(spec: inputs.RunSpec, ens: inputs.RunData) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return the members, G (M, N) and T (M, N, R) of an ssp119 run, on the years of the Stage 1 chain."""
    ms = load_members(spec.esm, spec.run, ens.variable)
    if ms is None or ms.variant != spec.variant:
        raise ValueError(f"{spec.esm} {spec.run}: members of variant {spec.variant} not found.")
    if not np.array_equal(ms.years, ens.years):
        raise ValueError(f"{spec.esm} {spec.run}: member years {ms.years[[0, -1]]} differ from the chain.")
    return ms.members, ms.G, ms.T


def _access_members(roots: config.DataRoots, spec: inputs.RunSpec,
                    ens: inputs.RunData) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return the f2 members of ACCESS-ESM1-5 ssp534-over, joined to the ensemble-mean chain before 2041."""
    anomaly = ens.variable in config.ANOMALY_VARIABLES
    folder = processed_path(roots, ens.variable, "ann", "AR6", spec.esm, spec.run, "x", "member",
                            anomaly=anomaly).parent
    members = sorted({m[1] for p in folder.iterdir()
                      if (m := re.search(rf"_(r\d+{spec.variant})_member", p.name))},
                     key=lambda s: int(s[1:].split("i")[0]))
    late = ens.years >= ACCESS_FIRST
    Gs, Ts = [], []
    for member in members:
        with xr.open_dataset(processed_path(roots, ens.variable, "ann", "AR6", spec.esm, spec.run, member,
                                            "member", anomaly=anomaly)) as ds:
            t = ds[ens.variable].sel(year=ens.years[late]).values.astype(float)
        with xr.open_dataset(processed_path(roots, "tas", "ann", "g025", spec.esm, spec.run, member,
                                            "member", anomaly=True)) as ds:
            g = inputs.global_mean(ds["tas"].sel(year=ens.years[late])).values.astype(float)
        G, T = ens.G.copy(), ens.T.copy()
        G[late], T[late] = g, t * inputs.UNIT_FACTOR[ens.variable]
        Gs.append(G)
        Ts.append(T)
    return members, np.stack(Gs), np.stack(Ts)


def _groups(spec: inputs.RunSpec, ens: inputs.RunData) -> dict[str, np.ndarray]:
    """Return the scored windows: "all", the overshoot regimes, and for ACCESS the periods before and after 2100."""
    if spec.esm == "ACCESS-ESM1-5":
        main = ens.years >= ACCESS_MAIN
        groups = {"all": main, "to2100": main & (ens.years <= 2100), "after2100": ens.years > 2100}
    else:
        groups = {"all": ens.scored}
    for name, mask in stage.regime_groups(ens).items():
        groups[name] = mask & groups["all"]
    return groups


def load_case(roots: config.DataRoots, esm: str, run: str, variable: str) -> tuple[Case, dict]:
    """Load one run and variable; return the Case and the reproduction checks against Stage 1."""
    spec = inputs.find_run(esm, run)
    ens = inputs.load_run(roots, spec, variable)
    if esm == "ACCESS-ESM1-5":
        members, G, T = _access_members(roots, spec, ens)
        check_years = ens.years >= ACCESS_FIRST
    else:
        members, G, T = _ssp119_members(spec, ens)
        check_years = np.ones(len(ens.years), dtype=bool)
    with xr.open_dataset(FITS / f"{esm}_{run}_{variable}.nc") as ds:
        weights = ds["area_weight"].values.astype(float)
        saved_irf = ds["fitted"].sel(form=forms.IRF).values.astype(float)
    pool = inputs.load_control(roots, spec, variable)
    glob, reg = np.concatenate(pool.global_), np.concatenate(pool.regional)
    case = Case(esm, run, variable, members, ens.years, G, T, stage.aod_predictor(ens), weights, ens.abbrevs,
                _groups(spec, ens), stage.forms_for(spec, ens.aod is not None), pool,
                metrics.annual_sd(pool) ** 2, control_block_sd(pool, metrics.WINDOW) ** 2,
                (glob - glob.mean()) @ (reg - reg.mean(0)) / np.sum((glob - glob.mean()) ** 2))
    refit = forms.evaluate(forms.fit_form(forms.IRF, ens.G, ens.T, weights, case.aod), ens.G, case.aod)
    checks = {"esm": esm, "run": run, "variable": variable, "members": len(members),
              "member_mean_vs_chain_T": float(np.abs(T.mean(0)[check_years] - ens.T[check_years]).max()),
              "member_mean_vs_chain_G": float(np.abs(G.mean(0)[check_years] - ens.G[check_years]).max()),
              "irf_refit_vs_saved": float(np.abs(refit - saved_irf).max())}
    return case, checks


def block_mse(target: np.ndarray, fitted: np.ndarray, mask: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return the mean square of the 20-year window-mean error per region, plus GLOBAL (R + 1,); NaN without windows."""
    wins = metrics.windows(mask, metrics.WINDOW)
    if not wins:
        return np.full(target.shape[1] + 1, np.nan)
    err = np.stack([np.mean(fitted[w] - target[w], axis=0) for w in wins])
    mse = np.mean(err ** 2, axis=0)
    return np.append(mse, weights @ mse)


def _peak(x: np.ndarray, years: np.ndarray, mask: np.ndarray) -> tuple[float, int, float]:
    """Return the peak value, the peak year, and the fall from the peak to the mean of the last END_YEARS years."""
    xs, ys = x[mask], years[mask]
    i = int(np.argmax(xs))
    return float(xs[i]), int(ys[i]), float(xs[i] - xs[-END_YEARS:].mean())


def _running_mean(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).rolling(n, center=True, min_periods=1).mean().values


def _diff_sd(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return the sd of the year-to-year change over the mask (a measure of interannual variability)."""
    idx = np.flatnonzero(mask)
    pairs = idx[:-1][np.diff(idx) == 1]
    return np.std(x[pairs + 1] - x[pairs], axis=0, ddof=1)


_CASE: Case | None = None


def member_task(args: tuple[int, int]) -> dict:
    """Fit the forms without member m, then score every driver against both truths (runs in a worker)."""
    m, seed = args
    c = _CASE
    M = len(c.members)
    others = np.arange(M) != m
    G_o, T_o = c.G[others].mean(0), c.T[others].mean(0)
    fits = {f: forms.fit_form(f, G_o, T_o, c.weights, c.aod) for f in c.forms}
    drivers = {"oracle": G_o, "raw": c.G[m], "lowess21": lowess(c.G[m], 21), "lowess50": lowess(c.G[m], 50)}
    truths = {"member": (c.T[m], 1), "others": (T_o, M - 1)}
    emu = {(f, d): forms.evaluate(fit, g, c.aod) for f, fit in fits.items() for d, g in drivers.items()}

    scores = {}
    for (f, d), E in emu.items():
        for t, (T, n) in truths.items():
            for name, mask in c.groups.items():
                scores[(f, d, t, name)] = (metrics.group_mse(T, E, mask, c.weights), block_mse(T, E, mask, c.weights))

    main = c.groups["all"]
    peaks = {d: _peak(g if d != "oracle" else _running_mean(g, PEAK_SMOOTH), c.years, main)
             for d, g in drivers.items()}
    peaks["raw5"] = _peak(_running_mean(c.G[m], PEAK_SMOOTH), c.years, main)

    rng = np.random.default_rng(seed)
    eta_g, eta_r = c.pool.draw(1, len(c.years), rng, "phase")
    eta_loc = eta_r[0] - np.outer(eta_g[0], c.beta_g)
    E_raw, E_low = emu[(forms.IRF, "raw")], emu[(forms.IRF, "lowess21")]
    ref = _diff_sd(c.T[m], main)
    series = {"a_none": E_raw, "a_local": E_raw + eta_loc, "a_full": E_raw + eta_r[0], "b_lowess21": E_low + eta_r[0]}
    variability = {k: _diff_sd(x, main) / ref for k, x in series.items()}
    return {"member": c.members[m], "scores": scores, "peaks": peaks, "variability": variability}


def run_case(case: Case, n_members: int | None, jobs: int, seed: int) -> list[dict]:
    """Run the member tasks of one Case in a fork pool."""
    global _CASE
    _CASE = case
    idx = range(len(case.members) if n_members is None else min(n_members, len(case.members)))
    tasks = [(m, seed + 1000 * m) for m in idx]
    if jobs <= 1:
        return [member_task(t) for t in tasks]
    with mp.get_context("fork").Pool(jobs) as pool:
        return pool.map(member_task, tasks)


def tables(case: Case, results: list[dict]) -> dict[str, pd.DataFrame]:
    """Turn the member results into the long tables: GLOBAL per member, regions over members, peaks, variability."""
    regions = list(case.abbrevs) + [metrics.GLOBAL]
    key = {"esm": case.esm, "run": case.run, "variable": case.variable}
    n_truth = {"member": 1, "others": len(case.members) - 1}
    v1 = np.append(case.v1, case.weights @ case.v1)
    v20 = np.append(case.v20, case.weights @ case.v20)

    rows = []
    for r in results:
        for (f, d, t, g), (mse1, mse20) in r["scores"].items():
            rows.append({**key, "member": r["member"], "form": f, "driver": d, "truth": t, "group": g,
                         "n_truth": n_truth[t], "mse1": mse1[-1], "mse20": mse20[-1], "v1": v1[-1], "v20": v20[-1]})
    glob = pd.DataFrame(rows)

    reg_rows = []
    for k in results[0]["scores"]:
        f, d, t, g = k
        mse1 = np.stack([r["scores"][k][0] for r in results])
        mse20 = np.stack([r["scores"][k][1] for r in results])
        agree1 = agree20 = np.full(len(regions), np.nan)
        if f == forms.IRF:
            ps = (forms.PS, d, t, g)
            ora_irf, ora_ps = (forms.IRF, "oracle", "others", g), (forms.PS, "oracle", "others", g)
            for i, agree in ((0, "agree1"), (1, "agree20")):
                mine = np.stack([r["scores"][k][i] < r["scores"][ps][i] for r in results])
                truth = np.stack([r["scores"][ora_irf][i] < r["scores"][ora_ps][i] for r in results])
                if i == 0:
                    agree1 = (mine == truth).mean(0)
                else:
                    agree20 = (mine == truth).mean(0)
        reg_rows.append(pd.DataFrame({
            **key, "form": f, "driver": d, "truth": t, "group": g, "region": regions, "n_truth": n_truth[t],
            "n_members": len(results), "mse1_mean": np.nanmean(mse1, 0), "mse1_sd": np.nanstd(mse1, 0, ddof=1),
            "mse20_mean": np.nanmean(mse20, 0), "mse20_sd": np.nanstd(mse20, 0, ddof=1),
            "v1": v1, "v20": v20, "irf_rank_agrees1": agree1, "irf_rank_agrees20": agree20}))
    regional = pd.concat(reg_rows, ignore_index=True)

    peaks = pd.DataFrame([{**key, "member": r["member"], "driver": d, "peak": p[0], "peak_year": p[1], "fall": p[2]}
                          for r in results for d, p in r["peaks"].items()])

    var_rows = []
    for name in results[0]["variability"]:
        ratio = np.stack([r["variability"][name] for r in results])
        var_rows.append(pd.DataFrame({**key, "series": name, "region": regions,
                                      "sd_ratio_mean": np.append(ratio.mean(0), case.weights @ ratio.mean(0)),
                                      "sd_ratio_sd": np.append(ratio.std(0, ddof=1), np.nan)}))
    return {"global": glob, "regional": regional, "peaks": peaks, "variability": pd.concat(var_rows, ignore_index=True)}


def noise_ratio(case: Case) -> pd.DataFrame:
    """Return the noise variance of one forced-run member over the piControl noise variance, annual and 20-year.

    The member noise is the member minus the mean of the other members,
    times sqrt((M - 1) / M), pooled over members and the years of "all".
    A ratio above 1 means that a piControl noise scale underestimates the
    noise of a single forced member (MESMER-O calls this factor rho_e).
    """
    M = len(case.members)
    mask = case.groups["all"]
    d = np.stack([case.T[m] - case.T[np.arange(M) != m].mean(0) for m in range(M)]) * np.sqrt((M - 1) / M)
    v1 = d[:, mask].var(axis=(0, 1))
    wins = metrics.windows(mask, metrics.WINDOW)
    v20 = (np.stack([d[:, w].mean(1) for w in wins], 1) ** 2).mean(axis=(0, 1))
    w = case.weights
    return pd.DataFrame({"esm": case.esm, "run": case.run, "variable": case.variable,
                         "region": list(case.abbrevs) + [metrics.GLOBAL], "n_windows": len(wins),
                         "ratio_annual": np.append(v1 / case.v1, (w @ v1) / (w @ case.v1)),
                         "ratio_20yr": np.append(v20 / case.v20, (w @ v20) / (w @ case.v20))})


def summary(glob: pd.DataFrame, regional: pd.DataFrame) -> pd.DataFrame:
    """Return the headline numbers: single-member error estimates against the oracle estimate.

    mse_c = MSE - v / n is the noise-corrected structural error (signed);
    z = mse_c / v puts it in units of the noise variance of one member, so
    z of the oracle (oracle driver, truth = other members) says how large
    the structural error is against one-member noise, and an unbiased
    single-member estimate has the same median z. rmse_c = sqrt(max(mse_c,
    0)) and ratio = rmse_c / rmse_c of the oracle of the same member and
    form. GLOBAL: per member, then median and 5-95 % over members. Regions:
    from the mean MSE over members, then the median over regions.
    """
    keys = ["esm", "run", "variable", "form", "driver", "truth", "group"]
    out = []
    for scale, mse, v in (("annual", "mse1", "v1"), ("20yr", "mse20", "v20")):
        g = glob.assign(mse_c=glob[mse] - glob[v] / glob["n_truth"])
        g = g.assign(z=g["mse_c"] / g[v], rmse_c=np.sqrt(g["mse_c"].clip(lower=0)))
        ora = g[(g.driver == "oracle") & (g.truth == "others")].set_index(
            ["esm", "run", "variable", "member", "form", "group"])[["rmse_c", "z"]]
        g = g.join(ora.add_suffix("_oracle"), on=["esm", "run", "variable", "member", "form", "group"])
        g["ratio"] = g["rmse_c"] / g["rmse_c_oracle"].where(g["rmse_c_oracle"] > 0)
        agg = g.groupby(keys).agg(
            global_z_median=("z", "median"),
            global_z_p05=("z", lambda x: x.quantile(0.05)),
            global_z_p95=("z", lambda x: x.quantile(0.95)),
            global_z_oracle=("z_oracle", "median"),
            global_ratio_median=("ratio", "median"),
            global_ratio_p05=("ratio", lambda x: x.quantile(0.05)),
            global_ratio_p95=("ratio", lambda x: x.quantile(0.95)),
            global_rmse_c_median=("rmse_c", "median"),
            global_rmse_c_oracle=("rmse_c_oracle", "median")).reset_index()
        r = regional[regional.region != metrics.GLOBAL]
        r = r.assign(mse_c=r[f"{mse}_mean"] - r[v] / r["n_truth"])
        r = r.assign(z=r["mse_c"] / r[v], rmse_c=np.sqrt(r["mse_c"].clip(lower=0)))
        ora_r = r[(r.driver == "oracle") & (r.truth == "others")].set_index(
            ["esm", "run", "variable", "form", "group", "region"])[["rmse_c", "z"]]
        r = r.join(ora_r.add_suffix("_oracle"), on=["esm", "run", "variable", "form", "group", "region"])
        r["ratio"] = r["rmse_c"] / r["rmse_c_oracle"].where(r["rmse_c_oracle"] > 0)
        reg = r.groupby(keys).agg(
            region_z_median=("z", "median"),
            region_z_oracle=("z_oracle", "median"),
            region_ratio_median=("ratio", "median"),
            region_rank_agrees=(f"irf_rank_agrees{'1' if scale == 'annual' else '20'}", "median")).reset_index()
        out.append(agg.merge(reg, how="left").assign(scale=scale))
    return pd.concat(out, ignore_index=True)


def main() -> None:
    """Run the testbed and write the CSV files."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cases", nargs="+", default=list(CASES), help="ESM:run pairs.")
    p.add_argument("--variables", nargs="+", default=list(VARIABLES))
    p.add_argument("--members", type=int, default=None, help="Use only the first n members (smoke run).")
    p.add_argument("-j", "--jobs", type=int, default=16)
    p.add_argument("--seed", type=int, default=20261012)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    roots = config.DataRoots.from_env()
    args.out.mkdir(parents=True, exist_ok=True)
    frames: dict[str, list[pd.DataFrame]] = {"global": [], "regional": [], "peaks": [], "variability": [],
                                             "noise_ratio": []}
    checks = []
    t_start = time.time()
    for item in args.cases:
        esm, run = item.split(":")
        for variable in args.variables:
            t0 = time.time()
            case, check = load_case(roots, esm, run, variable)
            t1 = time.time()
            results = run_case(case, args.members, args.jobs, args.seed)
            frames["noise_ratio"].append(noise_ratio(case))
            for name, df in tables(case, results).items():
                if name == "peaks" and variable != args.variables[0]:
                    continue
                frames[name].append(df)
            checks.append({**check, "members_run": len(results), "load_s": round(t1 - t0, 1),
                           "run_s": round(time.time() - t1, 1)})
            print(f"{esm} {run} {variable}: {len(results)} members, load {t1 - t0:.0f} s, "
                  f"run {time.time() - t1:.0f} s; IRF refit vs saved {check['irf_refit_vs_saved']:.2e}", flush=True)
    out = {name: pd.concat(dfs, ignore_index=True) for name, dfs in frames.items()}
    for name, df in out.items():
        df.to_csv(args.out / f"testbed_{name}.csv", index=False, float_format="%.6g")
    summary(out["global"], out["regional"]).to_csv(args.out / "testbed_summary.csv", index=False,
                                                    float_format="%.4g")
    pd.DataFrame(checks).assign(total_s=round(time.time() - t_start, 1)).to_csv(args.out / "testbed_checks.csv",
                                                                               index=False)
    print(f"Done in {time.time() - t_start:.0f} s; files in {args.out}")


if __name__ == "__main__":
    main()
