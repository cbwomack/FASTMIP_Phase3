"""ESM truth products of Stage 2 (TODO SUB-8): the ESM side of every score, at regional level.

One file per scenario and variable, in the (esm, year, region) layout of a submission, so that the
truth, the idealized anchors and the submissions share one reader and one unit
(`fastmip.ingest.truth_path`; default root `PROCESSED_ROOT/stage2_truth`). Per ESM the file holds:

- `<var>_mean`: the ESM ensemble mean in the units of the spec. tas: K anomaly. pr: log10 ratio
  log10((pr + 0.1) / (pr_clim + 0.1)); the AR6LO files already aggregate pr in mm/day, as the spec asks.
  pr_clim is the ESM's own 1850-1900 mean for scenario runs and its control-run mean for idealized runs.
- `pr_mm_day` and `pr_clim` (pr only), the member count per year, the scored years, the regime of each year;
- `control_sd`: the annual sd of the detrended control run per region, in the units of the spec. The
  noise floor of a score is control_sd / sqrt(harmonic mean of the member count over the scored years);
- `gmt` (global mean tas of the ESM ensemble mean), `driver_gmt` (the Stage 2 driver), and the scenario
  descriptors of the driver: peak, peak year, drawdown, mean decline rate from the peak to the trough;
- `<var>_members` (esm, member, year, region): every member in the units of the spec, NaN where a member
  has no value. Members of the pieces of a chain are joined by realization index (r1, r2, ...); `member_id`
  holds the labels. `<var>_std` (across-member sd, ddof 1) where a year has at least MIN_MEMBERS_SD members,
  and `<var>` (quantile, esm, year, region), the member quantiles of the spec, where it has at least
  MIN_MEMBERS_QUANTILES. Both minima are provisional.

Year axis: calendar years for scenario runs. Idealized runs start at the first driver year (1850), as
in the driver table and the kit (pseudo-calendar years).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from fastmip import ingest, kit
from fastmip.esm import config
from fastmip.esm.config import DataRoots
from fastmip.esm.naming import processed_path
from fastmip.stage1 import gmt_view, inputs, metrics
from fastmip.stage2 import metrics as s2_metrics

EPSILON = 0.1  # mm/day; the log-ratio rule of the spec (checked against spec.json in the tests)
MEASURE = "GSAT"
BASELINE: tuple[int, int] = config.REFERENCE_PERIOD
# Pieces outside the score: Stage 1 leaves out historical; the emission-driven chain has esm-hist instead.
UNSCORED_PIECES: tuple[str, ...] = (*inputs.UNSCORED_PIECES, config.ESM_HISTORICAL)
CALENDAR_STARTS: tuple[str, ...] = (config.HISTORICAL, config.ESM_HISTORICAL)
# Stage 2 runs without a Stage 1 chain. MPI-ESM1-2-LR esm-ssp534-over starts in 2015 from esm-ssp585.
EXTRA_RUNS: tuple[inputs.RunSpec, ...] = (
    inputs.RunSpec("MPI-ESM1-2-LR", "esm-ssp534-over", inputs.SSP, "i1p1f1", (inputs.Piece("esm-hist", "i1p1f1"),),
                   main=False, note="Stage 2 only; not a Stage 1 run (no idealized anchors)"),
)
ESMS: tuple[str, ...] = tuple(dict.fromkeys(s.esm for s in inputs.RUNS))
# Provisional minima of the member statistics: an sd from 5 members has about 50 % relative sampling
# error per year, still usable when pooled over years; the 5-95 % quantiles need about 20 members to sit
# between members rather than on the extremes (the 1 and 99 % quantiles stay extrapolated below 50).
MIN_MEMBERS_SD: int = s2_metrics.MANY_MEMBERS
MIN_MEMBERS_QUANTILES = 20


def default_root(roots: DataRoots | None = None) -> Path:
    """Return the root of the truth files below the processed root."""
    return (roots or DataRoots.from_env()).processed / ingest.TRUTH_FOLDER


def to_log_ratio(pr: np.ndarray, clim: np.ndarray, epsilon: float = EPSILON) -> np.ndarray:
    """Return log10((pr + epsilon) / (clim + epsilon)), pr and clim in mm/day."""
    return np.log10((np.asarray(pr, float) + epsilon) / (np.asarray(clim, float) + epsilon))


def from_log_ratio(value: np.ndarray, clim: np.ndarray, epsilon: float = EPSILON) -> np.ndarray:
    """Return pr in mm/day from the log10 ratio and the reference climatology (inverse of to_log_ratio)."""
    return 10.0 ** np.asarray(value, float) * (np.asarray(clim, float) + epsilon) - epsilon


def find_spec(esm: str, scenario: str) -> inputs.RunSpec:
    """Return the run chain of one ESM and scenario: a Stage 1 run, else an extra Stage 2 run."""
    try:
        return inputs.find_run(esm, scenario)
    except KeyError:
        for spec in EXTRA_RUNS:
            if spec.esm == esm and spec.run == scenario:
                return spec
        raise


def scored_years(run: inputs.RunData) -> np.ndarray:
    """Return the scored years (year,) as bool: every year outside the pieces in UNSCORED_PIECES."""
    mask = np.ones(len(run.years), dtype=bool)
    for name, start, end in run.segments:
        if name in UNSCORED_PIECES:
            mask &= ~((run.years >= start) & (run.years <= end))
    return mask


def regime_codes(G: np.ndarray, years: np.ndarray, scored: np.ndarray) -> np.ndarray:
    """Return the regime code of each year (ingest.REGIME_CODES; 0 outside the scored years).

    Stage 1 rule: MESMER-O overshoot_regimes on the ESM's annual global mean, smoothed over 11 years,
    on the whole chain; only scored years get a code.
    """
    code = np.zeros(len(years), dtype=np.int8)
    for name, mask in metrics.regimes(G, years).items():
        code[mask & scored] = ingest.REGIME_CODES[name]
    return code


def descriptors(years: np.ndarray, gmt: np.ndarray) -> dict[str, float]:
    """Return the scenario descriptors of a driver series: peak, peak year, drawdown, decline rate, end value.

    drawdown is the peak minus the lowest value after the peak; the decline rate is that drawdown over
    the years from the peak to the trough, per decade. A run that peaks in its last year has no decline.
    """
    peak = int(np.argmax(gmt))
    trough = peak + int(np.argmin(gmt[peak:]))
    span = years[trough] - years[peak]
    drawdown = float(gmt[peak] - gmt[trough])
    return {"peak_gmt": float(gmt[peak]), "peak_year": int(years[peak]), "drawdown": drawdown,
            "trough_year": int(years[trough]), "decline_rate": 10.0 * drawdown / span if span > 0 else np.nan,
            "end_gmt": float(gmt[-1])}


def control_climatology(roots: DataRoots, spec: inputs.RunSpec, abbrevs: np.ndarray) -> np.ndarray:
    """Return the mean pr (region,) in mm/day over every year of every control member of the run."""
    members, _, _ = inputs.control_members(roots, "pr", spec.esm, spec.control, spec.variant)
    sums, count = 0.0, 0
    for member in members:
        path = processed_path(roots, "pr", "ann", inputs.REGION_SPATIAL, spec.esm, spec.control, member, "member")
        with xr.open_dataset(path) as ds:
            if list(ds["abbrevs"].values) != list(abbrevs):
                raise ValueError(f"The regions of {path.name} differ from those of the run.")
            values = ds["pr"].values.astype(float) * inputs.UNIT_FACTOR["pr"]
        sums, count = sums + values.sum(0), count + len(values)
    if not count:
        raise ValueError(f"No {spec.control} pr members for {spec.esm} {spec.variant}.")
    return sums / count


def log_ratio_sd(anomalies: list[np.ndarray], clim: np.ndarray) -> np.ndarray:
    """Return the sd (region,) of control anomalies (mm/day) placed on clim and taken to the log ratio.

    Negative pr after the shift is set to 0. Provisional: the sd holds at the reference state only.
    """
    pooled = np.concatenate([to_log_ratio(np.clip(clim + a, 0.0, None), clim) for a in anomalies])
    return pooled.std(axis=0, ddof=1)


def realization(member: str) -> str:
    """Return the realization index of a member label (r12i1p1f2 -> r12)."""
    return member.split("i", 1)[0]


def load_members(roots: DataRoots, spec: inputs.RunSpec, run: inputs.RunData,
                 variable: str) -> tuple[np.ndarray, list[str], list[str]]:
    """Return the member values (member, year, region) of a run chain on run.years in display units, labels and notes.

    Each piece gives the members of its ensemble-mean file (attribute `members`) over the years of its
    segment, so the count of finite members per year equals run.n_T. A missing member file leaves NaN
    (noted); a single-member piece without its member file takes the ensemble mean, which is that member.
    """
    found: dict[str, np.ndarray] = {}
    notes: list[str] = []
    anomaly = variable in config.ANOMALY_VARIABLES
    for piece, (_, start, end) in zip(spec.pieces, run.segments):
        mean_path = inputs.regional_path(roots, variable, spec.esm, piece.experiment, piece.variant)
        with xr.open_dataset(mean_path) as ds:
            members = [m for m in ds.attrs["members"].split(",") if m]
        missing = []
        for member in members:
            path = processed_path(roots, variable, "ann", inputs.REGION_SPATIAL, spec.esm, piece.experiment, member,
                                  "member", anomaly=anomaly)
            if not path.exists():
                if len(members) > 1:
                    missing.append(member)
                    continue
                path = mean_path
            with xr.open_dataset(path) as ds:
                if list(ds["abbrevs"].values) != list(run.abbrevs):
                    raise ValueError(f"The regions of {path.name} differ from those of the run.")
                years = ds["year"].values.astype(int)
                values = ds[variable].values.astype(float) * inputs.UNIT_FACTOR[variable]
            keep = (years >= start) & (years <= end) & np.isin(years, run.years)
            series = found.setdefault(realization(member), np.full(run.T.shape, np.nan))
            series[np.searchsorted(run.years, years[keep])] = values[keep]
        if missing:
            notes.append(f"no member files for {len(missing)} of {len(members)} members of {piece.experiment} "
                         f"{piece.variant} ({start}-{end})")
    labels = sorted(found, key=lambda r: int(r[1:]))
    if not labels:
        return np.full((1, *run.T.shape), np.nan), ["r0"], notes
    return np.stack([found[r] for r in labels]), labels, notes


def member_statistics(members: np.ndarray, quantiles: list[float], min_sd: int = MIN_MEMBERS_SD,
                      min_quantiles: int = MIN_MEMBERS_QUANTILES) -> tuple[np.ndarray, np.ndarray]:
    """Return the across-member sd (year, region) and quantiles (quantile, year, region) of (member, year, region).

    NaN in years with fewer finite members than the minimum (sd: min_sd; quantiles: min_quantiles).
    """
    count = np.isfinite(members).sum(0)
    sd = np.full(members.shape[1:], np.nan)
    q = np.full((len(quantiles), *members.shape[1:]), np.nan)
    ok_sd, ok_q = count >= min_sd, count >= min_quantiles
    if ok_sd.any():
        sd[ok_sd] = np.nanstd(members[:, ok_sd], axis=0, ddof=1)
    if ok_q.any():
        q[:, ok_q] = np.nanquantile(members[:, ok_q], quantiles, axis=0)
    return sd, q


@dataclass
class PairTruth:
    """The truth of one ESM, scenario and variable (see the module docstring)."""

    esm: str
    scenario: str
    variable: str
    family: str
    years: np.ndarray
    abbrevs: np.ndarray
    mean: np.ndarray
    n_members: np.ndarray
    scored: np.ndarray
    regime: np.ndarray
    control_sd: np.ndarray
    gmt: np.ndarray
    driver_gmt: np.ndarray
    year_offset: int
    control_members: int
    control_years: int
    descriptors: dict[str, float]
    mm_day: np.ndarray | None = None
    clim: np.ndarray | None = None
    control_sd_mm_day: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)
    members: np.ndarray | None = None
    member_labels: list[str] = field(default_factory=list)


def build_pair(roots: DataRoots, table: pd.DataFrame, esm: str, scenario: str, variable: str,
               last_year: int) -> PairTruth:
    """Load one ESM run chain and its control, and return its truth on the driver's year axis up to last_year."""
    spec = find_spec(esm, scenario)
    run = inputs.load_run(roots, spec, variable, with_aod=False)
    driver_years, driver = gmt_view.series(table, esm, scenario, MEASURE)
    offset = 0 if spec.pieces[0].experiment in CALENDAR_STARTS else int(driver_years[0] - run.years[0])
    years = run.years + offset
    scored = scored_years(run)
    regime = regime_codes(run.G, run.years, scored)
    keep = years <= last_year
    pool = inputs.load_control(roots, spec, variable)
    sd = metrics.annual_sd(pool)
    driver_on = pd.Series(driver, index=driver_years).reindex(years[keep]).to_numpy(float)
    calendar = driver_years <= last_year
    out = PairTruth(esm, scenario, variable, spec.family, years[keep], run.abbrevs, run.T[keep], run.n_T[keep],
                    scored[keep], regime[keep], sd, run.G[keep], driver_on, offset, len(pool.members),
                    sum(len(r) for r in pool.regional), descriptors(driver_years[calendar], driver[calendar]))
    members, out.member_labels, member_notes = load_members(roots, spec, run, variable)
    members = members[:, keep]
    out.notes += member_notes
    counted = np.isfinite(members).all(2).sum(0)
    if not member_notes and not np.array_equal(counted, out.n_members):
        out.notes.append(f"member files: count differs from n_members in {int((counted != out.n_members).sum())} years")
    out.members = members
    if variable == "pr":
        # Not offset == 0: idealized chains that start in 1850 also have offset 0 (T-006).
        if spec.pieces[0].experiment in CALENDAR_STARTS:
            ref = (run.years >= BASELINE[0]) & (run.years <= BASELINE[1])
            clim = run.T[ref].mean(0)
            out.notes.append(f"pr_clim: ensemble mean {BASELINE[0]}-{BASELINE[1]}")
        else:
            clim = control_climatology(roots, spec, run.abbrevs)
            out.notes.append(f"pr_clim: {spec.control} mean, all members and years")
        out.mm_day, out.clim, out.control_sd_mm_day = run.T[keep], clim, sd
        out.mean = to_log_ratio(run.T[keep], clim)
        out.control_sd = log_ratio_sd(pool.regional, clim)
        out.members = to_log_ratio(members, clim)
    return out


def to_dataset(pairs: list[PairTruth], variable: str, scenario: str) -> xr.Dataset:
    """Return the truth file of one scenario and variable: every ESM on the union of their years."""
    years = np.unique(np.concatenate([p.years for p in pairs]))
    abbrevs = pairs[0].abbrevs
    if any(list(p.abbrevs) != list(abbrevs) for p in pairs):
        raise ValueError(f"The regions of {scenario} {variable} differ between ESMs.")

    def on_years(p: PairTruth, x: np.ndarray, fill: float = np.nan) -> np.ndarray:
        out = np.full((len(years), *x.shape[1:]), fill, dtype=float)
        out[np.searchsorted(years, p.years)] = x
        return out

    dims, dims_r = ("esm", "year", "region"), ("esm", "region")
    data = {
        f"{variable}_mean": (dims, np.stack([on_years(p, p.mean) for p in pairs])),
        "n_members": (("esm", "year"), np.stack([on_years(p, p.n_members, 0) for p in pairs]).astype(np.int16)),
        "scored": (("esm", "year"), np.stack([on_years(p, p.scored, 0) for p in pairs]).astype(np.int8)),
        "regime": (("esm", "year"), np.stack([on_years(p, p.regime, 0) for p in pairs]).astype(np.int8)),
        "control_sd": (dims_r, np.stack([p.control_sd for p in pairs])),
        "gmt": (("esm", "year"), np.stack([on_years(p, p.gmt) for p in pairs])),
        "driver_gmt": (("esm", "year"), np.stack([on_years(p, p.driver_gmt) for p in pairs])),
        "family": ("esm", [p.family for p in pairs]),
        "year_offset": ("esm", [p.year_offset for p in pairs]),
        "control_members": ("esm", [p.control_members for p in pairs]),
        "control_years": ("esm", [p.control_years for p in pairs]),
        "notes": ("esm", ["; ".join(p.notes) for p in pairs]),
        **{k: ("esm", [p.descriptors[k] for p in pairs]) for k in pairs[0].descriptors},
    }
    if variable == "pr":
        data |= {"pr_mm_day": (dims, np.stack([on_years(p, p.mm_day) for p in pairs])),
                 "pr_clim": (dims_r, np.stack([p.clim for p in pairs])),
                 "control_sd_mm_day": (dims_r, np.stack([p.control_sd_mm_day for p in pairs]))}
    coords: dict[str, object] = {"esm": [p.esm for p in pairs], "year": years, "region": abbrevs.astype(str)}
    with_members = [p for p in pairs if p.members is not None]
    if with_members:
        quantiles = [float(q) for q in kit.load_spec()["quantiles"]]
        n = max(len(p.members) for p in with_members)
        stack = np.full((len(pairs), n, len(years), len(abbrevs)), np.nan, dtype=np.float32)
        labels = np.full((len(pairs), n), "", dtype=object)
        for i, p in enumerate(pairs):
            if p.members is not None:
                block = np.full((len(p.members), len(years), len(abbrevs)), np.nan)
                block[:, np.searchsorted(years, p.years)] = p.members
                stack[i, : len(p.members)] = block
                labels[i, : len(p.member_labels)] = p.member_labels
        stats = [member_statistics(m, quantiles) for m in stack.astype(float)]
        data |= {f"{variable}_members": (("esm", "member", "year", "region"), stack),
                 "member_id": (("esm", "member"), labels.astype(str)),
                 f"{variable}_std": (dims, np.stack([s for s, _ in stats])),
                 variable: (("quantile", *dims), np.stack([q for _, q in stats], axis=1).astype(np.float32))}
        coords |= {"member": np.arange(n), "quantile": quantiles}
    ds = xr.Dataset(data, coords=coords)
    units = "K" if variable == "tas" else "1"
    if with_members:
        ds[f"{variable}_members"].attrs = {"units": units, "long_name": f"ESM members of {variable}",
                                           "note": "pieces of a chain joined by realization index (member_id)"}
        ds[f"{variable}_std"].attrs = {"units": units, "long_name": "across-member sd (ddof 1)",
                                       "min_members": MIN_MEMBERS_SD, "provisional": "minimum member count"}
        ds[variable].attrs = {"units": units, "long_name": f"member quantiles of {variable} (linear interpolation)",
                              "min_members": MIN_MEMBERS_QUANTILES, "provisional": "minimum member count"}
    ds[f"{variable}_mean"].attrs = {"units": units, "long_name": f"ESM ensemble mean of {variable}"}
    if variable == "pr":
        ds["pr_mean"].attrs |= {"epsilon_mm_day": EPSILON, "log_base": 10,
                                "reference_period": "1850-1900 (scenario runs); control-run mean (idealized runs)"}
        ds["pr_mm_day"].attrs = {"units": "mm/day"}
    ds["control_sd"].attrs = {"units": units, "long_name": "annual sd of the detrended control run (members pooled)"}
    ds["regime"].attrs = {"flag_values": list(ingest.REGIME_CODES.values()),
                          "flag_meanings": " ".join(ingest.REGIME_CODES), "note": "0: not scored or no regime"}
    ds.attrs = {"title": f"FASTMIP Phase 3 Stage 2 ESM truth, {variable} {scenario}, regional",
                "regions": "61 AR6 regions, land and ocean separated (kit mask); no GLOBAL entries yet",
                "year_axis": "calendar years; idealized runs start at the first driver year (pseudo-calendar)",
                "regime_rule": "MESMER-O overshoot_regimes on the ESM global mean tas, 11-year smooth (Stage 1 rule)",
                "descriptors": "from the Stage 2 driver GMT (LOWESS 21 yr)",
                "provisional": "pr log ratio and its control sd at the reference state (TODO S1-13)",
                "history": f"{pd.Timestamp.today():%Y-%m-%d}: fastmip.stage2.truth"}
    return ds


def write_all(out: Path | None = None, roots: DataRoots | None = None, esms: tuple[str, ...] = ESMS,
              variables: tuple[str, ...] = ("tas", "pr")) -> pd.DataFrame:
    """Write the truth of every Stage 2 ESM-scenario pair of the driver table; return one row per pair.

    A pair without a run chain or without data gets a row with its error and no file entry.
    """
    roots = roots or DataRoots.from_env()
    out = out or default_root(roots)
    table = gmt_view.load_master(gmt_view.find_stage2())
    last = int(kit.load_spec()["years"]["last"])
    rows: list[dict] = []
    built: dict[tuple[str, str], list[PairTruth]] = {}
    for esm in esms:
        for scenario in gmt_view.scenario_names(table, esm):
            for variable in variables:
                row = {"esm": esm, "scenario": scenario, "variable": variable}
                try:
                    pair = build_pair(roots, table, esm, scenario, variable, last)
                except (KeyError, FileNotFoundError, ValueError) as error:
                    rows.append(row | {"error": repr(error)[:200]})
                    continue
                built.setdefault((scenario, variable), []).append(pair)
                rows.append(row | {"family": pair.family, "first_year": int(pair.years[0]), "last_year": int(pair.years[-1]),
                                   "scored_years": int(pair.scored.sum()),
                                   "members_median": float(np.median(pair.n_members[pair.scored])),
                                   "members_min": int(pair.n_members[pair.scored].min()),
                                   "members_max": int(pair.n_members[pair.scored].max()),
                                   "control_members": pair.control_members, "control_years": pair.control_years,
                                   **{f"{k}_years": int(((pair.regime == c) & pair.scored).sum())
                                      for k, c in ingest.REGIME_CODES.items()},
                                   **pair.descriptors, "notes": "; ".join(pair.notes)})
    for (scenario, variable), pairs in built.items():
        path = ingest.truth_path(out, variable, scenario)
        path.parent.mkdir(parents=True, exist_ok=True)
        ds = to_dataset(pairs, variable, scenario)
        encoding = {k: {"zlib": True, "complevel": 4} for k, v in ds.data_vars.items() if v.dtype.kind == "f"}
        ds.to_netcdf(path, encoding=encoding)
    table_out = pd.DataFrame(rows)
    table_out.to_csv(out / "pairs.csv", index=False)
    return table_out
