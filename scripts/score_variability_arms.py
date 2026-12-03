"""Score the variability arms of the MESMER K2 draft by A5 coverage of the ESM members (TODO MES-5).

Per ESM and variable: fit `fastmip.variability` on all training residuals and once per scored scenario
left out; then, per Stage 2 scenario, add noise from each arm to the stored K2 forced response
(`$RESULTS_ROOT/mesmer_k2_draft/forced/`), aggregate to the kit regions (pr: clipped at 0 per cell,
regional mean in mm/day, then the kit log ratio on the emulator's pr_clim, as the kit does), and score
the 5-95 % and 17-83 % bands with `fastmip.stage2.pipeline.a5_frame`. No submission file is written.

Arms (200 realisations each):
    a_control      control-run draws of mesmer_k2.control_noise, same seeds as the draft submission
    b_ar1_fixed    AR(1) + localized covariance, pooled across-member variance
    c_ar1_gmt      as b, sd per cell log-linear in the driver GMT
    d_control_gmt  the control draws of a times the sd ratio of c against GMT = 0
    e_ar1_prmean   pr only: as b, sd log-linear in the forced pr log ratio of the cell
b, c and e share their unit-variance draws, a and d theirs, so the differences within a pair come from
the variance model alone.

Diagnostics: coverage by driver-GMT bin; lag 1-5 autocorrelation of regional deviations (ESM members
about their mean; arm realisations about theirs); spatial correlation against distance (ESM residuals of
the left-out scenario against grid noise of the arms).

    OMP_NUM_THREADS=16 uv run python scripts/score_variability_arms.py [--esm NAME ...] [--variables tas pr] [-n 200]

Tables in results/variability_arms/; fits in $RESULTS_ROOT/variability_arms/<ESM>/.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from fastmip import _mesmer  # noqa: F401  (overshoot_irf on sys.path)
from fastmip import ingest, kit, mesmer_k2
from fastmip import variability as va
from fastmip.esm.config import DataRoots
from fastmip.stage1 import gmt_view
from fastmip.stage2 import metrics, pipeline, truth

from overshoot_irf import paths as mesmer_paths  # noqa: E402

FORCED: Path = mesmer_paths.RESULTS_ROOT / mesmer_k2.DRAFT_FOLDER / "forced"
OUT: Path = va.TABLES
N_REALISATIONS = 200
SEED = 20261127
BANDS: dict[str, tuple[float, float]] = {"5-95": (0.05, 0.95), "17-83": (0.17, 0.83)}
QUANTILES: tuple[float, ...] = (0.05, 0.17, 0.83, 0.95)
NOMINAL: dict[str, float] = {"5-95": 0.90, "17-83": 0.66}
ARMS: dict[str, tuple[str, ...]] = {"tas": ("a_control", "b_ar1_fixed", "c_ar1_gmt", "d_control_gmt"),
                                    "pr": ("a_control", "b_ar1_fixed", "c_ar1_gmt", "d_control_gmt", "e_ar1_prmean")}
GRID_ARMS: tuple[str, ...] = ("a_control", "b_ar1_fixed", "c_ar1_gmt")
GRID_KEEP = 10  # realisations kept on the grid for the correlation length
BATCH = 10
LAGS = 5
GMT_BIN = 0.5
DIST_EDGES: np.ndarray = np.arange(0.0, 5001.0, 250.0)
N_REF_CELLS = 600
NAMED: tuple[str, ...] = ("ARO", "GIC", "SEA_OCEAN", "EPO", "ARP", "SAH", "NAO", "SOO")


def region_matrix() -> tuple[np.ndarray, np.ndarray, xr.Dataset]:
    """Return the kit regional-mean matrix (cell, region) as fastmip_postprocess.region_mean, the region names and the mask."""
    mask = kit.load_mask()
    flat = mask["weights"].values.reshape(mask.sizes["region"], -1).astype("float64")
    return (flat / flat.sum(1, keepdims=True)).T.astype(np.float32), mask["region"].values.astype(str), mask


def tropical_land(mask: xr.Dataset) -> list[str]:
    """Return the land regions whose weighted centre lies within 23.5° of the equator."""
    w = mask["weights"]
    lat = (w * mask["lat"]).sum(("lat", "lon")) / w.sum(("lat", "lon"))
    out = []
    for name, centre in zip(mask["region"].values.astype(str), lat.values):
        if abs(centre) <= 23.5 and not name.endswith("_OCEAN") and not name.startswith("GLOBAL") and name not in OCEAN:
            out.append(name)
    return out


OCEAN: frozenset[str] = frozenset({"ARO", "NPO", "EPO", "SPO", "NAO", "EAO", "SAO", "ARS", "BOB", "EIO", "SIO", "SOO",
                                   "CAR_OCEAN", "MED_OCEAN", "SEA_OCEAN"})


@dataclass
class Simulation:
    """Regional realisations (arm -> (realisation, year, region)) of one pair, with the driver and kept grid noise."""

    years: np.ndarray
    gmt: np.ndarray
    regional: dict[str, np.ndarray]
    grid: dict[str, np.ndarray]
    forced_mtime: str


def simulate(esm: str, scenario: str, variable: str, fit: va.VariabilityFit, eofs: mesmer_k2.hg.ControlEOFs,
             table: pd.DataFrame, weights: np.ndarray, n: int, keep_grid: bool) -> Simulation:
    """Return the regional realisations of every arm for one ESM, scenario and variable."""
    path = FORCED / esm / f"{variable}_{scenario}_forced.nc"
    with xr.open_dataset(path) as ds:
        forced = ds.sel(year=slice(None, int(kit.load_spec()["years"]["last"]))).load()
    mtime = time.strftime("%Y-%m-%d %H:%M", time.localtime(path.stat().st_mtime))
    years, gmt = forced["year"].values.astype(int), forced["gmt"].values.astype(float)
    base = forced[variable].values.reshape(len(years), -1).astype(np.float32)
    rule = kit.load_spec()["variables"]["pr"]["fixed_attributes"]
    log_ratio = kit.load_postprocess().log_ratio
    sd = {"b_ar1_fixed": fit.sd("fixed")[None].astype(np.float32),
          "c_ar1_gmt": fit.sd("gmt", gmt).astype(np.float32)}
    ratio = fit.scale["gmt"].ratio(gmt[:, None]).astype(np.float32)
    if variable == "pr":
        clim = mesmer_k2.pr_climatology(esm, scenario, forced, table).values.reshape(-1).astype(np.float32)
        clim_reg = clim @ weights
        x = np.log((np.clip(base, 0, None) + va.PR_EPSILON) / (clim + va.PR_EPSILON))
        sd["e_ar1_prmean"] = fit.sd("pr_mean", x).astype(np.float32)
    arms = ARMS[variable]
    out = {arm: np.empty((n, len(years), weights.shape[1]), np.float32) for arm in arms}
    grid = {arm: [] for arm in GRID_ARMS} if keep_grid else {}
    rng_a = mesmer_k2.noise_rng(0, variable, esm, scenario)  # the draft submission's control draws
    rng_z = np.random.default_rng([SEED, mesmer_k2.VARIABLES.index(variable), *esm.encode(), *scenario.encode()])
    for start in range(0, n, BATCH):
        z = va.standard_ar1(fit, len(years), rng_z, n=min(BATCH, n - start))
        for j in range(len(z)):
            k = start + j
            control = mesmer_k2.control_noise(eofs, len(years), rng_a).astype(np.float32)
            noises = {"a_control": control, "d_control_gmt": control * ratio}
            noises |= {arm: z[j] * s for arm, s in sd.items()}
            for arm in arms:
                real = base + noises[arm]
                if variable == "pr":
                    np.maximum(real, 0, out=real)
                    out[arm][k] = log_ratio(real @ weights, clim_reg, rule)
                else:
                    out[arm][k] = real @ weights
                if keep_grid and arm in grid and k < GRID_KEEP:
                    grid[arm].append(noises[arm])
    return Simulation(years, gmt, out, {a: np.stack(v) for a, v in grid.items()}, mtime)


def statistics(regional: np.ndarray, years: np.ndarray, regions: np.ndarray, esm: str) -> xr.Dataset:
    """Return the realisations as the regional statistics of the kit, in the layout of ingest.load_regional."""
    dims = ("esm", "year", "region")
    return xr.Dataset({"mean": (dims, regional.mean(0)[None]), "std": (dims, regional.std(0, ddof=1)[None]),
                       "quantiles": (("quantile", *dims), np.quantile(regional, QUANTILES, axis=0)[:, None])},
                      coords={"esm": [esm], "year": years, "region": regions, "quantile": list(QUANTILES)})


def pooled(share: np.ndarray, count: np.ndarray) -> float:
    """Return the count-weighted share over regions (NaN without values)."""
    count = np.asarray(count, float)
    return float(np.nansum(share * count) / count.sum()) if count.sum() else np.nan


def gmt_bins(a: ingest.Aligned, gmt: pd.Series, base: dict[str, object]) -> list[dict[str, object]]:
    """Return the pooled coverage (single-member years; member-years of years with many members) per GMT bin."""
    g = gmt.reindex(a.years).to_numpy(float)
    bins = np.floor(g / GMT_BIN) * GMT_BIN
    rows = []
    for b in np.unique(bins[np.isfinite(bins)]):
        sel = a.scored & (bins == b)
        single = metrics.coverage(a.members, a.low, a.high, sel & (a.n_members == 1)) if a.members is not None else (np.nan, np.zeros(1))
        many = metrics.coverage(a.members, a.low, a.high, sel & (a.n_members >= metrics.MANY_MEMBERS)) if a.members is not None else (np.nan, np.zeros(1))
        rec = metrics.coverage(metrics.recentre(a.members, a.mean), a.low, a.high,
                               sel & (a.n_members >= metrics.MANY_MEMBERS)) if a.members is not None else (np.nan, np.zeros(1))
        rows.append({**base, "gmt_low": float(b), "n_years": int(sel.sum()),
                     "n_values": int(np.sum(single[1])), "coverage": pooled(*single),
                     "n_member_values": int(np.sum(many[1])), "coverage_members": pooled(*many),
                     "coverage_members_recentred": pooled(*rec)})
    return rows


def acf(dev: np.ndarray, years: np.ndarray, lags: int = LAGS) -> np.ndarray:
    """Return the pooled autocorrelation (lag, region) of deviations (series, year, region), consecutive years only."""
    out = np.full((lags, dev.shape[2]), np.nan)
    var = np.nanmean(dev ** 2, axis=(0, 1))
    for lag in range(1, lags + 1):
        ok = years[lag:] - years[:-lag] == lag
        prod = dev[:, lag:][:, ok] * dev[:, :-lag][:, ok]
        out[lag - 1] = np.nanmean(prod, axis=(0, 1)) / var
    return out


def acf_rows(a: ingest.Aligned, sim: Simulation, regions: np.ndarray, base: dict[str, object]) -> list[dict[str, object]]:
    """Return the lag 1-5 autocorrelation per region of the ESM members (years with many members) and of each arm."""
    if a.members is None:
        return []
    many = a.scored & (a.n_members >= metrics.MANY_MEMBERS)
    if many.sum() < 20:
        return []
    members = np.where(many[None, :, None], a.members, np.nan)
    dev = members - np.nanmean(members, axis=0)[None]
    series = {"ESM": dev}
    year_idx = np.searchsorted(sim.years, a.years)
    region_idx = np.array([list(regions).index(r) for r in a.regions])
    for arm, reg in sim.regional.items():
        x = reg[:, year_idx][:, :, region_idx]
        d = x - x.mean(0)[None]
        series[arm] = np.where(many[None, :, None], d, np.nan)
    rows = []
    for source, d in series.items():
        r = acf(d, a.years)
        for lag in range(LAGS):
            rows += [{**base, "source": source, "lag": lag + 1, "region": reg, "acf": float(r[lag, i])}
                     for i, reg in enumerate(a.regions)]
    return rows


def correlation_curve(x: np.ndarray, distance: np.ndarray, refs: np.ndarray, land: np.ndarray) -> pd.DataFrame:
    """Return the mean correlation per distance bin between reference cells and all cells, for land and ocean references."""
    x = x - x.mean(0)
    norm = np.sqrt((x.astype(float) ** 2).sum(0))
    corr = (x[:, refs].T.astype(float) @ x.astype(float)) / norm[refs][:, None] / norm[None]
    d = np.where(distance[refs] > 0, distance[refs], np.nan)  # leave out each cell's correlation with itself
    rows = []
    for surface, sel in (("all", np.ones(len(refs), bool)), ("land", land[refs]), ("ocean", ~land[refs])):
        idx = np.digitize(d[sel], DIST_EDGES) - 1
        idx[np.isnan(d[sel])] = -1
        c = corr[sel]
        for b in range(len(DIST_EDGES) - 1):
            m = idx == b
            if m.any():
                rows.append({"surface": surface, "distance_km": float(DIST_EDGES[b] + 125.0), "corr": float(c[m].mean())})
    return pd.DataFrame(rows)


def efold(curve: pd.DataFrame) -> float:
    """Return the distance (km) where the mean correlation first falls below 1/e (linear interpolation)."""
    d, c = curve["distance_km"].to_numpy(), curve["corr"].to_numpy()
    below = np.flatnonzero(c < np.exp(-1))
    if not len(below) or below[0] == 0:
        return np.nan
    i = below[0]
    return float(d[i - 1] + (np.exp(-1) - c[i - 1]) * (d[i] - d[i - 1]) / (c[i] - c[i - 1]))


def score_esm(roots: DataRoots, esm: str, variable: str, table: pd.DataFrame, n: int,
              weights: np.ndarray, regions: np.ndarray, mask: xr.Dataset) -> dict[str, pd.DataFrame]:
    """Fit the arms of one ESM and variable, score every scenario, and return the table parts."""
    t0 = time.time()
    training = va.load_training(roots, esm, variable)
    t_load = time.time() - t0
    scenarios = [s for s in gmt_view.scenario_names(table, esm) if (FORCED / esm / f"{variable}_{s}_forced.nc").exists()]
    result = va.fit_esm(roots, training, scenarios)
    va.save_all(result)
    t_fit = time.time() - t0 - t_load
    eofs = mesmer_k2.load_eofs(esm, variable)
    truth_root = truth.default_root(roots)
    held_counts = {s: int(h.sum()) for s, h in result.held.items()}
    corr_pair = max(held_counts, key=held_counts.get) if held_counts and max(held_counts.values()) > 0 else None
    distance = va.chordal_distance(training.lat, training.lon)
    land = mask["land"].values.reshape(-1).astype(bool)
    refs = np.sort(np.random.default_rng(0).choice(len(land), N_REF_CELLS, replace=False))
    parts: dict[str, list] = {"regions": [], "bins": [], "acf": [], "curves": [], "timing": []}
    for scenario in scenarios:
        t1 = time.time()
        truth_ds = ingest.load_truth(truth_root, variable, scenario)
        if truth_ds is None or esm not in truth_ds["esm"].values:
            continue
        family = str(truth_ds["family"].sel(esm=esm).item())
        fit = result.fits[scenario]
        keep_grid = scenario == corr_pair
        sim = simulate(esm, scenario, variable, fit, eofs, table, weights, n, keep_grid)
        last = ingest.last_driver_year(scenario, esm)
        gmt = pd.Series(sim.gmt, index=sim.years)
        for arm, reg in sim.regional.items():
            ds = statistics(reg, sim.years, regions, esm)
            emulator = ingest.Emulator(arm, Path(arm), arm)
            for band, qs in BANDS.items():
                a = ingest.align(truth_ds, ds, esm, variable, scenario, last, band=qs)
                if a is None:
                    continue
                frame = pipeline.a5_frame(emulator, a, family)
                if len(frame):
                    parts["regions"].append(frame.assign(arm=arm, band=band, fit=fit.name))
                base = {"esm": esm, "scenario": scenario, "variable": variable, "family": family, "arm": arm, "band": band}
                parts["bins"] += gmt_bins(a, gmt, base)
                if band == "5-95" and arm == "a_control":
                    parts["acf"] += acf_rows(a, sim, regions, {"esm": esm, "scenario": scenario, "variable": variable})
        if keep_grid:
            sel = result.held[scenario][training.sample_row]
            curves = {"ESM": correlation_curve(training.residuals[sel], distance, refs, land)}
            curves |= {arm: correlation_curve(g.reshape(-1, g.shape[-1]), distance, refs, land) for arm, g in sim.grid.items()}
            for source, c in curves.items():
                parts["curves"].append(c.assign(esm=esm, variable=variable, scenario=scenario, source=source))
        parts["timing"].append({"esm": esm, "variable": variable, "scenario": scenario, "fit": fit.name,
                                "years": len(sim.years), "seconds": round(time.time() - t1, 1),
                                "forced_file_modified": sim.forced_mtime})
        print(f"{esm} {variable} {scenario}: {time.time() - t1:.0f} s", flush=True)
    parts["timing"].append({"esm": esm, "variable": variable, "scenario": "(load, fit)", "fit": "",
                            "years": 0, "seconds": round(t_load + t_fit, 1), "forced_file_modified": ""})
    out = {k: (pd.concat(v, ignore_index=True) if v and isinstance(v[0], pd.DataFrame) else pd.DataFrame(v))
           for k, v in parts.items()}
    out["fits"], out["cv"] = result.summary, result.cv
    return out


def summarize(regions: pd.DataFrame) -> pd.DataFrame:
    """Return per arm, band, pair and group the pooled and median coverage over regions."""
    keys = ["arm", "band", "fit", "esm", "scenario", "variable", "family", "group"]
    rows = []
    for key, t in regions.groupby(keys, sort=False):
        n, n_m = t["n_values"].to_numpy(float), t["n_member_values"].to_numpy(float)
        rows.append({**dict(zip(keys, key)), "nominal": NOMINAL[key[1]], "members": t["members"].iloc[0],
                     "n_values": int(n.sum()), "coverage_pooled": pooled(t["coverage"].to_numpy(), n),
                     "coverage_median": t["coverage"].median(),
                     "n_member_values": int(n_m.sum()),
                     "coverage_members_pooled": pooled(t["coverage_members"].to_numpy(), n_m),
                     "coverage_members_median": t["coverage_members"].median(),
                     "coverage_members_recentred_pooled": pooled(t["coverage_members_recentred"].to_numpy(), n_m),
                     "coverage_members_recentred_median": t["coverage_members_recentred"].median()})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    """Fit, simulate and score every ESM and variable; write the tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--esm", nargs="+", default=list(mesmer_k2.ESMS))
    parser.add_argument("--variables", nargs="+", default=list(mesmer_k2.VARIABLES))
    parser.add_argument("-n", type=int, default=N_REALISATIONS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    roots = DataRoots.from_env()
    table = gmt_view.load_master(gmt_view.find_stage2())
    weights, regions, mask = region_matrix()
    parts_dir = args.out / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    for esm in args.esm:
        for variable in args.variables:
            out = score_esm(roots, esm, variable, table, args.n, weights, regions, mask)
            for name, frame in out.items():
                if len(frame):
                    frame.to_csv(parts_dir / f"{name}_{esm}_{variable}.csv.gz", index=False)
    combine(args.out, mask)
    return 0


def combine(out: Path, mask: xr.Dataset | None = None) -> None:
    """Join the parts and write the summary tables."""
    mask = mask if mask is not None else kit.load_mask()
    parts = out / "parts"
    read = lambda name: pd.concat([pd.read_csv(p) for p in sorted(parts.glob(f"{name}_*.csv.gz"))], ignore_index=True)
    regions = read("regions")
    regions.to_csv(out / "coverage_regions.csv.gz", index=False, float_format="%.4g")
    summarize(regions).to_csv(out / "coverage_pairs.csv", index=False, float_format="%.4g")
    named = set(NAMED) | set(tropical_land(mask))
    focus = regions[(regions["group"] == "all") & regions["region"].isin(named)].copy()
    focus["class"] = np.where(focus["region"].isin(tropical_land(mask)), "tropical land", focus["region"])
    focus.to_csv(out / "coverage_named_regions.csv", index=False, float_format="%.4g")
    read("bins").to_csv(out / "coverage_gmt_bins.csv", index=False, float_format="%.4g")
    acf_t = read("acf")
    acf_t.to_csv(out / "acf_regions.csv.gz", index=False, float_format="%.4g")
    curves = read("curves")
    curves.to_csv(out / "corr_curves.csv", index=False, float_format="%.4g")
    lengths = [{"esm": k[0], "variable": k[1], "scenario": k[2], "source": k[3], "surface": k[4], "efold_km": efold(g)}
               for k, g in curves.groupby(["esm", "variable", "scenario", "source", "surface"])]
    pd.DataFrame(lengths).to_csv(out / "corr_length.csv", index=False, float_format="%.4g")
    read("fits").to_csv(out / "fits.csv", index=False, float_format="%.4g")
    read("cv").to_csv(out / "cv_radius.csv", index=False, float_format="%.5g")
    read("timing").to_csv(out / "timing.csv", index=False)


if __name__ == "__main__":
    raise SystemExit(main())
