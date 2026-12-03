"""Check the content of the draft MESMER K2 submission against the ESM data (TODO MES-6).

Per ESM, scenario and variable, on the land-ocean separated regions:

- error: RMSE of the emulated forced response against the ESM ensemble mean over
  the scored years, divided by the noise sd of that mean; beside it the same
  ratio of the Stage 1 forms fitted in sample (pattern scaling and the best form);
- start: mean difference over the first 10 years of the run chain (intercept check);
- files (tas): the regional mean of the submission against the forced response,
  in units of its sampling error, and the regional file against the grid-cell file;
- coverage: where the ESM run has one member, the share of its regional values
  inside the 5-95 % band of the submission (tas; pr for scenario runs only);
- coverage split: the same share after the slow part of the difference between
  the ESM and the emulator median is removed (forced-response error taken out),
  and the share of the ESM's own control-run anomalies inside the band placed on
  the emulator median (band width alone), with and without the same removal.

Beside the table of runs, the script writes one row per region
(`validation_regions.csv`, with `memory_share`: the area-weighted share of the
region's cells where the gate keeps the memory terms, in the fit that made the
forced response) and the regional series of every pair
(`series/<ESM>__<scenario>__<variable>.nc`, tas in K and pr in mm/day), which
the figure scripts in `figures/scripts/` read.

    uv run python scripts/validate_mesmer_k2_draft.py [--out results/mesmer_k2_draft/validation.csv]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from fastmip import kit, mesmer_k2 as mk, paths
from fastmip.esm.config import DataRoots
from fastmip.stage1 import gmt_view, inputs
from fastmip.stage1.surrogates import LOWESS_WINDOW, lowess

DRAFT: Path = mk.mesmer_paths.RESULTS_ROOT / mk.DRAFT_FOLDER
START_YEARS = 10
BAND: tuple[float, float] = (0.05, 0.95)
PR_EPSILON = 0.1  # mm/day, the log-ratio rule of the spec


def inside(value: np.ndarray, low: np.ndarray, high: np.ndarray) -> float:
    """Return the share of values inside the band."""
    return float(((value >= low) & (value <= high)).mean())


def slow_part(difference: np.ndarray) -> np.ndarray:
    """Return the LOWESS smooth (year, region) of a (year, region) difference, driver window."""
    return lowess(difference.T, LOWESS_WINDOW).T


def coverage_split(value: np.ndarray, low: np.ndarray, median: np.ndarray, high: np.ndarray,
                   control: list[np.ndarray], clim: np.ndarray | None) -> dict[str, float]:
    """Split the coverage of a single-member ESM run into forced-response error and band width.

    value, low, median and high are (year, region) on consecutive years.
    control holds the ESM control anomalies (year, region) per member;
    clim is the pr climatology (region,) for the log-ratio, None for tas.
    The control anomalies are placed on the emulator median, so their
    coverage tests the width of the band alone. The smooth also removes
    slow internal variability; the control row with the same removal is
    the reference for the recentred ESM row.
    """
    n = len(value)
    out = {"coverage_recentred": inside(value - slow_part(value - median), low, high)}
    raw, recentred = [], []
    for series in control:
        for start in range(0, len(series) - n + 1, n):
            noise = series[start:start + n]
            if clim is None:
                placed = median + noise
            else:
                forced_pr = 10.0 ** median * (clim + PR_EPSILON) - PR_EPSILON
                placed = np.log10((np.clip(forced_pr + noise, 0.0, None) + PR_EPSILON) / (clim + PR_EPSILON))
            raw.append(inside(placed, low, high))
            recentred.append(inside(placed - slow_part(placed - median), low, high))
    if raw:
        out |= {"control_coverage": float(np.mean(raw)), "control_coverage_recentred": float(np.mean(recentred)),
                "control_segments": len(raw)}
    return out


def regional(field: xr.DataArray, mask: xr.Dataset, abbrevs: np.ndarray) -> np.ndarray:
    """Return the region means (year, region) of a (year, lat, lon) field with the kit weights, in the order of abbrevs."""
    means = kit.load_postprocess().region_mean(field.values, mask["weights"].values)
    order = [list(mask["region"].values).index(a) for a in abbrevs]
    return means[:, order]


def stage1_ratio(esm: str, scenario: str, variable: str, form: str | None) -> pd.Series:
    """Return RMSE over noise sd per region of one Stage 1 form (None: the best form), scored years."""
    kind = "errors" if form else "ceiling"
    table = pd.read_csv(paths.RESULTS_STAGE1 / "metrics" / f"{esm}_{scenario}_{variable}_{kind}.csv")
    table = table[(table["group"] == "all") & (table["abbrev"] != "GLOBAL")]
    if form:
        table = table[table["form"] == form]
    return table.set_index("abbrev")["enr_noise"]


def submission(variable: str, scenario: str, level: str) -> xr.Dataset:
    """Open one statistics file of the draft submission."""
    folder = DRAFT / "submission" / mk.EMULATOR / variable / f"{scenario}_ESM"
    return xr.open_dataset(folder / f"{variable}_{scenario}_{mk.EMULATOR}_{level}_quantiles-by-ESM.nc")


def series_path(out: Path, esm: str, scenario: str, variable: str) -> Path:
    """Return the file of the regional series of one pair."""
    return out / "series" / f"{esm}__{scenario}__{variable}.nc"


def check_pair(esm: str, scenario: str, variable: str, roots: DataRoots, mask: xr.Dataset, table: pd.DataFrame,
               out: Path) -> tuple[dict, pd.DataFrame]:
    """Return the checks of one ESM, scenario and variable, and its table of regions; write its regional series."""
    run = inputs.load_run(roots, inputs.find_run(esm, scenario), variable, with_aod=False)
    abbrevs = np.array([a for a in run.abbrevs if a in set(mask["region"].values)])
    cols = [list(run.abbrevs).index(a) for a in abbrevs]
    forced = xr.open_dataset(DRAFT / "forced" / esm / f"{variable}_{scenario}_forced.nc")
    # Some processed idealised runs keep the model's own year count; the driver counts the same years from 1850.
    run_years = run.years - run.years[0] + int(forced["year"][0]) if run.segments[0][0] != "historical" else run.years
    years = np.intersect1d(run_years, forced["year"].values)
    years = years[years <= kit.load_spec()["years"]["last"]]
    esm_i = np.isin(run_years, years)
    truth = run.T[esm_i][:, cols]
    emulated = regional(forced[variable].sel(year=years), mask, abbrevs)
    scored = run.scored[esm_i]
    rmse = np.sqrt(((emulated - truth)[scored] ** 2).mean(0))
    noise = pd.read_csv(paths.RESULTS_STAGE1 / "metrics" / f"{esm}_{scenario}_{variable}_errors.csv")
    noise = noise[(noise["group"] == "all") & (noise["form"] == "PS")].set_index("abbrev")["noise_sd"].reindex(abbrevs)
    ratio = pd.Series(rmse, index=abbrevs) / noise
    ps = stage1_ratio(esm, scenario, variable, "PS").reindex(abbrevs)
    best = stage1_ratio(esm, scenario, variable, None).reindex(abbrevs)
    start = (emulated - truth)[:START_YEARS].mean(0)
    # same fit as the forced response: a fit that left the scenario out can gate other cells than the full fit
    memory = regional(forced["gated"].astype(float).expand_dims(year=1), mask, abbrevs)[0]
    row = {"esm": esm, "scenario": scenario, "variable": variable, "members": int(np.median(run.n_T[esm_i][scored])),
           "scored_years": int(scored.sum()), "years_missing_in_esm": int(len(forced["year"]) - len(years)),
           "rmse_over_noise_median": float(ratio.median()), "rmse_over_noise_max": float(ratio.max()),
           "worst_region": str(ratio.idxmax()), "stage1_ps_median": float(ps.median()),
           "stage1_best_median": float(best.median()), "regions_worse_than_ps": int((ratio > ps).sum()),
           "start_bias_max": float(np.abs(start).max()), "start_bias_region": str(abbrevs[np.abs(start).argmax()])}
    regions = pd.DataFrame({"esm": esm, "scenario": scenario, "variable": variable, "region": abbrevs,
                            "rmse_over_noise": ratio.values, "stage1_ps": ps.values, "stage1_best": best.values,
                            "start_bias": start, "noise_sd": noise.values, "memory_share": memory})
    stats = submission(variable, scenario, "regional").sel(esm=esm, region=abbrevs, year=years)
    low, median, high = (stats[variable].sel(quantile=q).transpose("year", "region").values
                         for q in (BAND[0], 0.5, BAND[1]))
    shown = (low, median, high)
    if variable == "pr":  # back from the log-ratio to mm/day with the emulator's own reference pr
        reference = regional(mk.pr_climatology(esm, scenario, forced, table).expand_dims(year=1), mask, abbrevs)[0]
        shown = tuple(10.0 ** q * (reference + PR_EPSILON) - PR_EPSILON for q in shown)
    dims = ("year", "region")
    series = xr.Dataset({"esm": (dims, truth), "forced": (dims, emulated), "scored": ("year", scored),
                         "members": ("year", run.n_T[esm_i]),
                         **{name: (dims, value) for name, value in zip(("low", "median", "high"), shown)}},
                        coords={"year": years, "region": abbrevs}, attrs={"units": mk.UNITS[variable], "band": str(BAND)})
    path = series_path(out, esm, scenario, variable)
    path.parent.mkdir(parents=True, exist_ok=True)
    series.astype(np.float32).to_netcdf(path)
    if variable == "tas":
        mean, std = (stats[name].transpose("year", "region").values for name in ("tas_mean", "tas_std"))
        n = int(stats.attrs["n_realisations"])
        row["mean_minus_forced_max_z"] = float(np.abs((mean - emulated) / (std / np.sqrt(n))).max())
        cells = submission(variable, scenario, "gridcell")["tas_mean"].sel(esm=esm, year=years)
        row["regional_minus_gridcell_max"] = float(np.abs(regional(cells, mask, abbrevs) - mean).max())
    single = scored & (run.n_T[esm_i] == 1)
    idealised = mk.is_idealised(table, esm, scenario)
    if single.any() and not (variable == "pr" and idealised):
        value = truth
        if variable == "pr":  # the log-ratio of the spec, with the ESM's own 1850-1900 mean
            clim = truth[(years >= mk.BASELINE[0]) & (years <= mk.BASELINE[1])].mean(0)
            value = np.log10((truth + 0.1) / (clim + 0.1))
        row["coverage_5_95"] = inside(value[single], low[single], high[single])
        pool = inputs.load_control(roots, inputs.find_run(esm, scenario), variable)
        row |= coverage_split(value[single], low[single], median[single], high[single],
                              [series[:, cols] for series in pool.regional], clim if variable == "pr" else None)
        if variable == "tas":
            control_sd = np.sqrt(np.mean([series[:, cols].var(0) for series in pool.regional], axis=0))
            row["band_sd_over_control_sd"] = float(np.median(std[single].mean(0) / control_sd))
    return row, regions


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=paths.REPO_ROOT / "results" / "mesmer_k2_draft" / "validation.csv")
    args = parser.parse_args(argv)
    roots, mask = DataRoots.from_env(), kit.load_mask()
    table = gmt_view.load_master(gmt_view.find_stage2())
    rows, regions = [], []
    for esm in mk.ESMS:
        for scenario in gmt_view.scenario_names(table, esm):
            for variable in mk.VARIABLES:
                try:
                    row, table_regions = check_pair(esm, scenario, variable, roots, mask, table, args.out.parent)
                    rows.append(row)
                    regions.append(table_regions)
                except (KeyError, FileNotFoundError, StopIteration, ValueError) as error:
                    rows.append({"esm": esm, "scenario": scenario, "variable": variable, "error": repr(error)[:200]})
    result = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    pd.concat(regions).to_csv(args.out.with_name(args.out.stem + "_regions.csv"), index=False)
    with pd.option_context("display.width", 300, "display.max_columns", 30, "display.float_format", "{:.2f}".format):
        print(result.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
