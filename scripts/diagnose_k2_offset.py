"""Diagnose the start and baseline offsets of the draft MESMER K2 forced response (TODO MES-1, MES-6). No fix.

Three symptoms, per ESM, scenario and variable, on the 61 land-ocean regions of the kit mask:

1. intercept: the response at G = 0 with no memory state, a_r (K2 coefficient 0 where gated, else
   the pattern-scaling intercept), against the forced value of the first year, split into
   a_r + b_r G~(0) + memory term at t = 0;
2. first-year jump: F(y1) - F(y0) and F(y2) - F(y1). Test of the cold start: the relaxation
   S_j of `overshoot_irf.emulator_forms.relax` starts from S_j(-1) = 0, so a driver that does not
   start at 0 gives a transient sum_j beta_j G~(0) (1 - zeta_j)^(t+1); a spin-up S_j(-1) = G~(0)
   (the driver held at its first value before year 1) removes it;
3. 1850-1900 mean of the forced response in scenario runs, beside the in-sample value of the
   same fit on its MESMER-O training composite (historical + ssp585 to 2100, g025), to separate
   a driver mismatch from a misfit of the fit itself.

Beside them: first-decade offset against the ESM truth (`PROCESSED_ROOT/stage2_truth/`), and the
A1 score (RMSE over the control-run noise of the ESM mean, `fastmip.stage2.metrics.error_scores`
on `fastmip.ingest.align`) of the current forced response and of candidate fixes computed on the
fly: (i) the emulator's own 1850-1900 mean removed in scenario runs; (ii) the intercept a_r
removed in idealized runs; (iii) the spin-up; (iiib) the fast term started on the steady state of
the first ramp, the slow term spun up as in (iii); (all) (iii) with (i) or (ii); (iv) tas only: the
amplitudes refitted with a_r = 0 (stored timescales and gate, training runs of the reference arm
of `fastmip.mesmer_arms`; the same solve with a_r kept reproduces the stored forced response),
alone and with (iii). This refit is held in memory only. pr is scored as the
log ratio of the kit, aggregated in mm/day first; its reference is already the emulator's own
1850-1900 mean (scenario runs) or a_r (idealized runs), so (i) and (ii) leave pr unchanged.
The score uses the forced response, not the delivered mean of the realisations.

Output (`--out`): regions.csv (one row per pair and region), pairs.csv (one row per pair, with
the checks against the forced files and the refit), fixes.csv (A1 per variant: median region per
pair, then median and range over the pairs). About 1 MB; runs in under a minute.

    uv run python scripts/diagnose_k2_offset.py [--out results/mesmer_k2_draft/offset]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from fastmip import ingest, kit, mesmer_arms as ma, mesmer_k2 as mk, paths
from fastmip.esm.config import DataRoots
from fastmip.stage1 import gmt_view
from fastmip.stage1.surrogates import LOWESS_WINDOW, lowess
from fastmip.stage2 import metrics

from overshoot_irf import emulator_forms as ef  # noqa: E402
from overshoot_irf.diagnostics import hysteresis_grid as hg  # noqa: E402
from overshoot_irf.diagnostics import state_dependence as sd  # noqa: E402

OUT: Path = paths.REPO_ROOT / "results" / "mesmer_k2_draft" / "offset"
FORCED: Path = mk.mesmer_paths.RESULTS_ROOT / mk.DRAFT_FOLDER / "forced"
START_YEARS = 10
FIRST_SCORED = 20
TRAIN_RUN, TRAIN_LAST = "ssp585", 2100  # emulator_forms.TRAIN_LAST_YEAR
VARIANTS: tuple[str, ...] = ("current", "fix_i_baseline", "fix_ii_intercept", "fix_iii_spinup", "fix_iiib_ramp",
                             "fix_all", "fix_iv_origin", "fix_iv_origin_spinup")


@dataclass
class Pair:
    """The K2 forced response of one ESM, scenario and variable, split into its parts (cells lat-major)."""

    esm: str
    scenario: str
    variable: str
    idealised: bool
    years: np.ndarray
    driver: np.ndarray
    fit: ef.FormFit
    fit_index: int
    intercept: np.ndarray   # (C,) a_r
    slope: np.ndarray       # (C,) b_r
    forced: np.ndarray      # (N, C) as mesmer_k2.forced_response
    transient: np.ndarray   # (N, C) spin-up minus cold start
    ramp_transient: np.ndarray  # (N, C) ramp start of the fast term minus cold start
    cells: np.ndarray       # (C,) "<lat>_<lon>" labels of the fit
    origin: np.ndarray | None = None          # (N, C) refit with a_r = 0 (tas only)
    origin_transient: np.ndarray | None = None

    @property
    def memory(self) -> np.ndarray:
        """Return the memory part (N, C): forced minus a_r + b_r G~ (0 where the gate is closed)."""
        return self.forced - self.intercept - self.slope * self.driver[:, None]

    @property
    def spinup(self) -> np.ndarray:
        """Return the forced response with S_j(-1) = G~(0)."""
        return self.forced + self.transient


def cold_start_transient(fit: ef.FormFit, driver: np.ndarray, ramp_fast: bool = False) -> np.ndarray:
    """Return F(S(-1) = s0) - F(S(-1) = 0) (N, C) for K2.

    Both states follow S(t) = (1 - zeta) S(t-1) + zeta G~(t), so they differ by s0 (1 - zeta)^(t+1).
    s0 = G~(0) for every term (driver held at its first value before year 1). With ramp_fast, the
    fast term starts on the steady state of the first ramp instead, s0 = G~(0) - r / zeta with
    r = G~(1) - G~(0), so its memory term starts at -(1 - zeta) r / zeta; the slow term keeps G~(0).
    """
    t = np.arange(len(driver))[:, None]
    zeta = 1.0 - np.exp(-1.0 / fit.taus)
    s0 = np.full(len(fit.taus), driver[0])
    if ramp_fast:
        s0[0] = driver[0] - (driver[1] - driver[0]) / zeta[0]
    decay = s0[None, :] * (1.0 - zeta)[None, :] ** (t + 1)          # (N, terms)
    out = decay @ fit.coef[2:2 + len(fit.taus)]
    return np.where(fit.gated[None, :], out, 0.0)


def load_pair(esm: str, scenario: str, variable: str, table: pd.DataFrame) -> tuple[Pair, float]:
    """Return the parts of one pair and the largest difference to the forced file on disk."""
    years, driver = gmt_view.series(table, esm, scenario, mk.MEASURE)
    with xr.open_dataset(mk.fits_path(esm, variable)) as fits:
        index, _ = mk.choose_fit(fits, scenario)
        fit = ef.fit_from_dataset(fits, index, mk.FORM)
        cells = fits["region"].values.astype(str)
    forced = fit.predict(mk.driver_run(scenario, years, driver, len(fit.gated)))
    with xr.open_dataset(FORCED / esm / f"{variable}_{scenario}_forced.nc") as ds:
        disk = ds[variable].values.reshape(len(years), -1)
    gated = fit.gated
    intercept = np.where(gated, fit.coef[0], fit.ps_coef[0])
    slope = np.where(gated, fit.coef[1], fit.ps_coef[1])
    pair = Pair(esm, scenario, variable, mk.is_idealised(table, esm, scenario), years, driver, fit, index,
                intercept, slope, forced, cold_start_transient(fit, driver),
                cold_start_transient(fit, driver, ramp_fast=True), cells)
    return pair, float(np.abs(forced - disk).max())


class Regions:
    """Region means with the kit weights, in the order of the truth files."""

    def __init__(self, abbrevs: np.ndarray) -> None:
        """Keep the weights of the given regions."""
        mask = kit.load_mask()
        order = [list(mask["region"].values.astype(str)).index(a) for a in abbrevs]
        self.weights = mask["weights"].values[order]
        self.abbrevs = abbrevs
        self.region_mean = kit.load_postprocess().region_mean

    def __call__(self, cells: np.ndarray) -> np.ndarray:
        """Return the region means (..., R) of a lat-major (..., C) cell array, float64."""
        shape = self.weights.shape[1:]
        return self.region_mean(cells.reshape(*cells.shape[:-1], *shape), self.weights).astype(float)


def baseline_mean(years: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Return the mean over mk.BASELINE years of a (year, ...) array."""
    keep = (years >= mk.BASELINE[0]) & (years <= mk.BASELINE[1])
    return x[keep].mean(0)


def variants(pair: Pair, reg: Regions) -> dict[str, np.ndarray]:
    """Return the regional series (year, region) of every variant, in the units of the spec.

    tas: forced minus a reference. pr: log ratio of the regional forced pr to the regional reference
    pr, the kit rule (reference: own 1850-1900 mean in scenario runs, a_r in idealized runs).
    """
    f, fs, a = reg(pair.forced), reg(pair.spinup), reg(pair.intercept)
    fr = reg(pair.forced + pair.ramp_transient)
    base_f, base_fs = baseline_mean(pair.years, f), baseline_mean(pair.years, fs)
    if pair.variable == "pr":
        rule = kit.load_spec()["variables"]["pr"]["fixed_attributes"]
        lr = kit.load_postprocess().log_ratio
        ref = (lambda x: a) if pair.idealised else (lambda x: baseline_mean(pair.years, x))
        current, spin, ramp = (lr(x, ref(x), rule).astype(float) for x in (f, fs, fr))
        return {"current": current, "fix_i_baseline": current, "fix_ii_intercept": current,
                "fix_iii_spinup": spin, "fix_iiib_ramp": ramp, "fix_all": spin}
    zero = np.zeros_like(a)
    extra = {} if pair.origin is None else {"fix_iv_origin": reg(pair.origin),
                                            "fix_iv_origin_spinup": reg(pair.origin + pair.origin_transient)}
    return extra | {"current": f,
            "fix_i_baseline": f - (zero if pair.idealised else base_f),
            "fix_ii_intercept": f - (a if pair.idealised else zero),
            "fix_iii_spinup": fs, "fix_iiib_ramp": fr,
            "fix_all": fs - (a if pair.idealised else base_fs)}


def as_emulator(esm: str, years: np.ndarray, abbrevs: np.ndarray, series: np.ndarray) -> xr.Dataset:
    """Return a one-ESM dataset in the reader layout of fastmip.ingest (mean only)."""
    return xr.Dataset({"mean": (("esm", "year", "region"), series[None])},
                      coords={"esm": [esm], "year": years, "region": abbrevs})


def training_check(pair: Pair, reg: Regions, train: ef.Run) -> dict[str, np.ndarray | float]:
    """Return the in-sample 1850-1900 values of the pair's fit on its training composite.

    The forced 1850-1900 mean equals the in-sample prediction there when the Stage 2 driver equals
    the training G~ over those years.
    """
    if list(train.abbrevs) != list(pair.cells):
        raise ValueError(f"The cells of the {pair.esm} training composite differ from those of the fit.")
    keep = (train.years >= mk.BASELINE[0]) & (train.years <= mk.BASELINE[1])
    on = np.isin(pair.years, train.years[keep])
    predicted = pair.fit.predict(train)
    return {"train_driver_max_diff": float(np.abs(train.G_tilde[keep] - pair.driver[on]).max()),
            "train_pred_1850_1900": reg(predicted[keep].mean(0)),
            "train_target_1850_1900": reg(train.T[keep].mean(0))}


def load_training(esm: str, variable: str) -> ef.ESMData:
    """Return every MESMER-O run of one ESM and variable on the g025 cells, as the grid fits read them."""
    return ef.load_esm(esm, sd.analysis_variants()[esm], variable, reader=hg.grid_reader(None))


def composite(data: ef.ESMData) -> ef.Run:
    """Return the training composite historical + ssp585 (to 2100) of the loaded runs."""
    run = next((r for r in data.ssps if r.name == TRAIN_RUN), None)
    if run is None or run.years[-1] != TRAIN_LAST:
        raise ValueError(f"No {TRAIN_RUN} composite to {TRAIN_LAST} for {data.model}.")
    return run


def origin_fit(pair: Pair, data: ef.ESMData) -> tuple[ef.FormFit, float]:
    """Return the fit refitted with a_r = 0 (stored timescales and gate) and the reproduction error.

    The training runs are those of the reference arm of `fastmip.mesmer_arms`; the same least squares
    with the intercept kept must give the stored forced response (the second value: largest
    difference on the pair's driver).
    """
    runs, _ = ma.training_runs(data, ma.get_arm(ma.REFERENCE), pair.scenario, pair.variable)
    X, Y, w = ef._stack(ef.FORMS[mk.FORM], runs, pair.fit.taus)
    full, ps = ef._wls(X, Y, w)[0], ef._wls(X[:, :2], Y, w)[0]
    zero = np.zeros((1, Y.shape[1]))
    origin = ef.FormFit(mk.FORM, pair.fit.taus, pair.fit.extra, np.vstack([zero, ef._wls(X[:, 1:], Y, w)[0]]),
                        np.vstack([zero, ef._wls(X[:, 1:2], Y, w)[0]]), pair.fit.gated)
    kept = ef.FormFit(mk.FORM, pair.fit.taus, pair.fit.extra, full, ps, pair.fit.gated)
    run = mk.driver_run(pair.scenario, pair.years, pair.driver, len(pair.fit.gated))
    return origin, float(np.abs(kept.predict(run) - pair.forced).max())


def first_scored(scored: np.ndarray, n: int = FIRST_SCORED) -> np.ndarray:
    """Return the mask of the first n scored years."""
    return scored & (np.cumsum(scored) <= n)


def diagnose(pair: Pair, truth: xr.Dataset, reg: Regions, train: ef.Run | None) -> tuple[pd.DataFrame, dict]:
    """Return the region table and the pair row of one pair."""
    esm, abbrevs = pair.esm, reg.abbrevs
    f, fs, fr = reg(pair.forced), reg(pair.spinup), reg(pair.forced + pair.ramp_transient)
    memory, a, b = reg(pair.memory), reg(pair.intercept), reg(pair.slope)
    last = ingest.last_driver_year(pair.scenario, esm)
    cols: dict[str, np.ndarray] = {
        "intercept": a, "slope": b, "slope_term_t0": b * pair.driver[0], "memory_t0": memory[0], "forced_t0": f[0],
        "memory_share": reg(pair.fit.gated.astype(float)),
        "jump_01": f[1] - f[0], "jump_12": f[2] - f[1],
        "jump_01_spinup": fs[1] - fs[0], "jump_12_spinup": fs[2] - fs[1],
        "jump_01_ramp": fr[1] - fr[0], "jump_12_ramp": fr[2] - fr[1]}
    if not pair.idealised:
        cols["forced_1850_1900"] = baseline_mean(pair.years, f)
        cols["memory_1850_1900"] = baseline_mean(pair.years, memory)
    row: dict = {"esm": esm, "scenario": pair.scenario, "variable": pair.variable,
                 "family": "idealized" if pair.idealised else "scenario", "fit_index": pair.fit_index,
                 "tau_fast": pair.fit.taus[0], "tau_slow": pair.fit.taus[1], "driver_t0": pair.driver[0],
                 "driver_t1": pair.driver[1]}
    t = truth.sel(esm=esm)
    gmt = t["gmt"].values
    gmt = gmt[np.isfinite(gmt)]
    row |= {"esm_gmt_first5": float(gmt[:5].mean()), "esm_gmt_lowess_t0": float(lowess(gmt, LOWESS_WINDOW)[0])}
    if pair.variable == "pr":
        mm = t["pr_mm_day"].sel(year=pair.years[:START_YEARS], region=abbrevs).values
        cols["offset10_mm_day"] = (f[:START_YEARS] - mm).mean(0)
        cols["reference_minus_esm_clim_mm_day"] = (a if pair.idealised else baseline_mean(pair.years, f)) \
            - t["pr_clim"].sel(region=abbrevs).values
    elif not pair.idealised:
        cols["esm_1850_1900"] = baseline_mean(t["year"].values, t["tas_mean"].sel(region=abbrevs).values)
    for name, series in variants(pair, reg).items():
        a1 = ingest.align(truth, as_emulator(esm, pair.years, abbrevs, series), esm, pair.variable, pair.scenario, last)
        if list(a1.regions) != list(abbrevs) or a1.years[0] != pair.years[0]:
            raise ValueError(f"Alignment of {esm} {pair.scenario} {pair.variable} lost regions or the first year.")
        cols[f"offset10_{name}"] = (a1.mean[:START_YEARS] - a1.truth[:START_YEARS]).mean(0)
        for group, mask in (("all", a1.scored), ("first20", first_scored(a1.scored))):
            scores = metrics.error_scores(a1.truth, a1.mean, mask, a1.control_sd, a1.n_members)
            cols[f"a1_{group}_{name}"] = scores["rmse_over_noise"]
        row["scored_years"] = int(a1.scored.sum())
    if train is not None:
        check = training_check(pair, reg, train)
        row["train_driver_max_diff_1850_1900"] = check["train_driver_max_diff"]
        cols["train_pred_1850_1900"] = check["train_pred_1850_1900"]
        cols["train_target_1850_1900"] = check["train_target_1850_1900"]
    regions = pd.DataFrame({"esm": esm, "scenario": pair.scenario, "variable": pair.variable,
                            "family": row["family"], "region": abbrevs, **cols})
    row |= cell_row(pair) | pair_summary(regions)
    return regions, row


def cell_row(pair: Pair) -> dict:
    """Return the cell with the largest |forced| in the first year and its parts."""
    c = int(np.argmax(np.abs(pair.forced[0])))
    n = len(pair.fit.taus)
    return {"cell_t0_value": pair.forced[0, c], "cell_t0_cell": pair.cells[c], "cell_t0_gated": bool(pair.fit.gated[c]),
            "cell_t0_intercept": pair.intercept[c], "cell_t0_slope_term": pair.slope[c] * pair.driver[0],
            "cell_t0_memory": pair.memory[0, c], "cell_t0_beta_fast": pair.fit.coef[2, c] if n else np.nan,
            "cell_t0_beta_slow": pair.fit.coef[3, c] if n > 1 else np.nan,
            "cell_t0_spinup_value": pair.spinup[0, c],
            "cell_max_abs_beta_fast": float(np.abs(np.where(pair.fit.gated, pair.fit.coef[2], 0)).max())}


def pair_summary(regions: pd.DataFrame) -> dict:
    """Return median and largest region of the main columns of one pair."""
    out: dict = {}
    for col in ("intercept", "memory_t0", "forced_t0", "jump_01", "jump_12", "jump_01_spinup", "jump_12_spinup",
                "jump_01_ramp", "jump_12_ramp",
                "forced_1850_1900", "train_pred_1850_1900", "offset10_current", "offset10_fix_all"):
        if col not in regions:
            continue
        x = regions[col].abs()
        i = int(x.to_numpy().argmax())
        out |= {f"{col}_abs_median": float(x.median()), f"{col}_abs_max": float(x.iloc[i]),
                f"{col}_max_region": regions["region"].iloc[i], f"{col}_at_max": float(regions[col].iloc[i])}
    for col in [c for c in regions if c.startswith("a1_")]:
        out[f"{col}_median"] = float(regions[col].median())
    return out


def fix_table(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return the A1 summary of every variant: median region per pair, then median and range over the pairs."""
    rows = []
    for family in ("all", "scenario", "idealized"):
        sub = pairs if family == "all" else pairs[pairs["family"] == family]
        for variable, t in sub.groupby("variable", sort=False):
            for group in ("all", "first20"):
                for name in VARIANTS:
                    x = t.get(f"a1_{group}_{name}_median", pd.Series(dtype=float)).reindex(t.index).dropna()
                    if x.empty:
                        continue
                    rows.append({"variable": variable, "family": family, "years": group, "variant": name,
                                 "pairs": len(x), "median_of_pair_medians": x.median(), "min": x.min(), "max": x.max(),
                                 "pairs_better_than_current": int((x < t.loc[x.index, f"a1_{group}_current_median"]
                                                                  - 1e-9).sum())})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    roots = DataRoots.from_env()
    truth_root = roots.processed / ingest.TRUTH_FOLDER
    table = gmt_view.load_master(gmt_view.find_stage2())
    region_rows, pair_rows = [], []
    for variable in mk.VARIABLES:
        for esm in mk.ESMS:
            data = load_training(esm, variable)
            for scenario in gmt_view.scenario_names(table, esm):
                truth = ingest.load_truth(truth_root, variable, scenario)
                if truth is None or esm not in truth["esm"].values:
                    pair_rows.append({"esm": esm, "scenario": scenario, "variable": variable, "error": "no truth"})
                    continue
                pair, disk_diff = load_pair(esm, scenario, variable, table)
                refit_diff = np.nan
                if variable == "tas":  # pr is fitted in absolute units: a_r is its climatology
                    origin, refit_diff = origin_fit(pair, data)
                    pair.origin = origin.predict(mk.driver_run(scenario, pair.years, pair.driver, len(origin.gated)))
                    pair.origin_transient = cold_start_transient(origin, pair.driver)
                regions, row = diagnose(pair, truth, Regions(truth["region"].values.astype(str)),
                                        None if pair.idealised else composite(data))
                row |= {"forced_file_max_diff": disk_diff, "refit_reproduction_max_diff": refit_diff}
                region_rows.append(regions)
                pair_rows.append(row)
                print(f"{esm} {scenario} {variable}: done", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    regions = pd.concat(region_rows, ignore_index=True)
    pairs = pd.DataFrame(pair_rows)
    fixes = fix_table(pairs)
    regions.to_csv(args.out / "regions.csv", index=False, float_format="%.6g")
    pairs.to_csv(args.out / "pairs.csv", index=False, float_format="%.6g")
    fixes.to_csv(args.out / "fixes.csv", index=False, float_format="%.6g")
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.float_format", "{:.3f}".format):
        print(fixes.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
