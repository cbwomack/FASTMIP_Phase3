"""Stage 1 inputs: the run table, the history chains back to preindustrial, and the data inventory.

A Stage 1 run is a chain of pieces, oldest first. Each parent piece
contributes the years before the first year of the next piece, so the
chain starts at preindustrial and the convolution of G can assume G = 0
before its first year. The joins use the time axes of the files, not the
branch attributes (the flat10 files carry wrong branch attributes).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from fastmip import paths
from fastmip.esm import config
from fastmip.esm.ensemble import MASKED_SPATIAL as REGION_SPATIAL  # land-ocean separated region means
from fastmip.esm.config import DataRoots
from fastmip.esm.naming import MEMBER_RE, processed_path

CO2 = "CO2"
SSP = "SSP"
AOD = "od550aer"
# Experiments whose first year is the start of the forcing (preindustrial state).
PREINDUSTRIAL_STARTS: dict[str, int | None] = {
    "historical": 1850, "1pctCO2": None, "esm-1pctCO2": None, "esm-flat10": None,
}


@dataclass(frozen=True)
class Piece:
    """One experiment of a history chain, in one variant (i, p and f index)."""

    experiment: str
    variant: str


@dataclass(frozen=True)
class RunSpec:
    """One Stage 1 run: its family, its own variant, and its parents back to preindustrial."""

    esm: str
    run: str
    family: str
    variant: str
    parents: tuple[Piece, ...]
    main: bool = True
    note: str = ""

    @property
    def pieces(self) -> tuple[Piece, ...]:
        """Return the parents and the run itself, oldest first."""
        return self.parents + (Piece(self.run, self.variant),)

    @property
    def control(self) -> str:
        """Return the control experiment that gives sigma_ESM (esm-piControl for emission-driven runs)."""
        return config.control_for(self.run)

    @property
    def variables(self) -> tuple[str, ...]:
        """Return the variables of the run: tas and pr, plus od550aer for runs with changing aerosols."""
        return ("tas", "pr", AOD) if self.family == SSP else ("tas", "pr")


def _hist(variant: str = "i1p1f1") -> Piece:
    return Piece("historical", variant)


def _overshoot(esm: str, variant: str = "i1p1f1", parent_variant: str = "i1p1f1", note: str = "") -> RunSpec:
    return RunSpec(esm, "ssp534-over", SSP, variant,
                   (_hist(parent_variant), Piece("ssp585", parent_variant)), note=note)


def _ssp119(esm: str, variant: str = "i1p1f1", note: str = "") -> RunSpec:
    return RunSpec(esm, "ssp119", SSP, variant, (_hist(variant),), note=note)


def _flat10(esm: str, run: str, variant: str, parent_variant: str) -> RunSpec:
    if run == "esm-flat10":  # the parent run itself starts at preindustrial
        return RunSpec(esm, run, CO2, variant, ())
    return RunSpec(esm, run, CO2, variant, (Piece("esm-flat10", parent_variant),))


def _zecmip(esm: str, level: str, parent: str, variant: str = "i1p1f1", main: bool = True, note: str = "") -> RunSpec:
    return RunSpec(esm, f"esm-1pct-brch-{level}PgC", CO2, variant, (Piece(parent, variant),), main=main, note=note)


_CANESM5_ZEC_NOTE = ("secondary: no published esm-1pctCO2 parent; 1pctCO2 p2 is a stand-in "
                     "(r1-r3 only, so r4 and r5 have no own-member parent)")

RUNS: tuple[RunSpec, ...] = (
    _flat10("ACCESS-ESM1-5", "esm-flat10", "i1p1f2", "i1p1f2"),
    _flat10("ACCESS-ESM1-5", "esm-flat10-cdr", "i1p1f3", "i1p1f2"),
    _flat10("ACCESS-ESM1-5", "esm-flat10-zec", "i1p1f2", "i1p1f2"),
    _zecmip("ACCESS-ESM1-5", "750", "1pctCO2"),
    _zecmip("ACCESS-ESM1-5", "1000", "1pctCO2"),
    _zecmip("ACCESS-ESM1-5", "2000", "1pctCO2"),
    _overshoot("ACCESS-ESM1-5", variant="i1p1f2",
               note="f2 members (r1-r40) branch from ssp585 f1 in 2041; historical and ssp585 are f1"),
    RunSpec("ACCESS-ESM1-5", "1pctCO2-cdr", CO2, "i1p1f1", (Piece("1pctCO2", "i1p1f1"),)),
    RunSpec("CanESM5", "1pctCO2-cdr", CO2, "i1p2f1", (Piece("1pctCO2", "i1p2f1"),)),
    _overshoot("CanESM5"),
    _ssp119("CanESM5"),
    _zecmip("CanESM5", "1000", "1pctCO2", "i1p2f1", main=False, note=_CANESM5_ZEC_NOTE),
    _zecmip("CanESM5", "2000", "1pctCO2", "i1p2f1", main=False, note=_CANESM5_ZEC_NOTE),
    _flat10("MPI-ESM1-2-LR", "esm-flat10", "i1p1f1", "i1p1f1"),
    _flat10("MPI-ESM1-2-LR", "esm-flat10-cdr", "i1p1f1", "i1p1f1"),
    _flat10("MPI-ESM1-2-LR", "esm-flat10-zec", "i1p1f1", "i1p1f1"),
    _zecmip("MPI-ESM1-2-LR", "1000", "esm-1pctCO2"),
    _ssp119("MPI-ESM1-2-LR", note="historical r1i2000p1f1 is excluded (config.EXCLUDED_RUNS)"),
    _overshoot("IPSL-CM6A-LR"),
    _ssp119("IPSL-CM6A-LR"),
    _overshoot("MIROC6", note="ssp534-over ends in 2100"),
    _ssp119("MIROC6"),
)


@dataclass
class PieceStatus:
    """Where one piece of one variable is, and what it holds."""

    source: str  # "processed", "cmip6-ng" (members only, not processed) or "missing"
    first: int | None = None
    last: int | None = None
    members_min: int = 0
    members_max: int = 0
    members: list[str] = field(default_factory=list)
    detail: str = ""


def regional_path(roots: DataRoots, variable: str, model: str, experiment: str, variant: str,
                  spatial: str = REGION_SPATIAL) -> Path:
    """Return the annual ensemble-mean file of one piece: tas anomalies, absolute pr and od550aer."""
    return processed_path(roots, variable, "ann", spatial, model, experiment, variant, "ensmean",
                          anomaly=variable in config.ANOMALY_VARIABLES)


def _years(ds: xr.Dataset) -> np.ndarray:
    if "year" in ds.dims:
        return ds["year"].values.astype(int)
    return np.array([t.year for t in ds.indexes["time"]], dtype=int)


def _processed_status(path: Path, variable: str) -> PieceStatus:
    with xr.open_dataset(path) as ds:
        years = _years(ds)
        n = ds["n_members"].values if "n_members" in ds else np.ones(len(years), dtype=int)
        members = [m for m in re.split(r"[,\s]+", ds.attrs.get("members", "")) if m]
    return PieceStatus("processed", int(years[0]), int(years[-1]), int(n.min()), int(n.max()), members)


def cmip6ng_members(cmip6ng: Path, variable: str, model: str, experiment: str, variant: str) -> list[Path]:
    """Return the annual g025 member files of one cmip6-ng run in one variant, in member order."""
    folder = cmip6ng / variable / "ann" / "g025"
    if not folder.is_dir():
        return []
    pattern = re.compile(rf"^{variable}_ann_{re.escape(model)}_{re.escape(experiment)}_(r\d+{variant})_g025\.nc$")
    hits = [(m, folder / name) for name in (p.name for p in folder.iterdir()) if (m := pattern.match(name))]
    hits = [(m, p) for m, p in hits if not config.is_excluded(model, experiment, m[1])]
    return [p for _, p in sorted(hits, key=lambda h: int(re.match(r"r(\d+)", h[0][1])[1]))]


def locate(roots: DataRoots, cmip6ng: Path, variable: str, model: str, piece: Piece) -> PieceStatus:
    """Return the status of one piece: the processed ensemble mean first, then the cmip6-ng members.

    tas needs the AR6 file (target) and the g025 file (G). od550aer needs
    both too (local and global-mean AOD). pr needs the AR6 file only.
    """
    regional = regional_path(roots, variable, model, piece.experiment, piece.variant)
    spatials = (REGION_SPATIAL, "g025") if variable in ("tas", AOD) else (REGION_SPATIAL,)
    absent = [s for s in spatials
              if not regional_path(roots, variable, model, piece.experiment, piece.variant, s).exists()]
    if not absent:
        return _processed_status(regional, variable)
    files = cmip6ng_members(cmip6ng, variable, model, piece.experiment, piece.variant)
    if files:
        with xr.open_dataset(files[0], decode_times=xr.coders.CFDatetimeCoder(use_cftime=True)) as ds:
            years = _years(ds)
        members = [re.search(r"_(r\d+i\d+p\d+f\d+)_g025", f.name)[1] for f in files]
        return PieceStatus("cmip6-ng", int(years[0]), int(years[-1]), len(files), len(files), members,
                           "member files only; needs ensemble mean, anomaly and AR6 processing")
    if len(absent) < len(spatials):
        return PieceStatus("missing", detail=f"no {'/'.join(absent)} file")
    return PieceStatus("missing")


def control_members(roots: DataRoots, variable: str, model: str, control: str, variant: str) -> tuple[list[str], int, str]:
    """Return the control members of one variant, their total years, and a note on a forcing fallback.

    Without a member of the same variant, the members with the same i and p
    and another forcing index count (as for the anomaly baselines).
    """
    folder = processed_path(roots, variable, "ann", REGION_SPATIAL, model, control, "x", "member",
                            anomaly=variable in config.ANOMALY_VARIABLES).parent
    found: dict[str, Path] = {}
    if folder.is_dir():
        for p in folder.iterdir():
            m = re.search(r"_(r\d+i\d+p\d+f\d+)_member", p.name)
            if m:
                found[m[1]] = p
    same = {k: v for k, v in found.items() if MEMBER_RE.match(k)["variant"] == variant}
    note = ""
    if not same:
        stem = variant.rsplit("f", 1)[0]
        same = {k: v for k, v in found.items() if MEMBER_RE.match(k)["variant"].rsplit("f", 1)[0] == stem}
        note = f"forcing index differs from {variant}" if same else ""
    years = 0
    for p in same.values():
        with xr.open_dataset(p) as ds:
            years += len(_years(ds))
    return sorted(same), years, note


def _span(first: int | None, last: int | None) -> str:
    return f"{first}-{last}" if first is not None and last is not None else "?"


def chain_years(statuses: Sequence[PieceStatus]) -> list[tuple[int | None, int | None]]:
    """Return the years each piece contributes: from the end of the previous piece to the start of the next.

    The last piece contributes all its years. Unknown years (a missing
    piece) give None.
    """
    used: list[tuple[int | None, int | None]] = []
    for i, st in enumerate(statuses):
        start = st.first if i == 0 else (used[-1][1] + 1 if used[-1][1] is not None else None)
        if i == len(statuses) - 1:
            end = st.last
        else:
            nxt = statuses[i + 1].first
            end = nxt - 1 if nxt is not None else None
        used.append((start, end))
    return used


def check_chain(spec: RunSpec, statuses: Sequence[PieceStatus]) -> list[str]:
    """Return the problems of one history chain; an empty list means a complete history."""
    problems = []
    first_piece = spec.pieces[0].experiment
    if first_piece not in PREINDUSTRIAL_STARTS:
        problems.append(f"{first_piece} does not start at preindustrial")
    elif PREINDUSTRIAL_STARTS[first_piece] is not None and statuses[0].first not in (None, PREINDUSTRIAL_STARTS[first_piece]):
        problems.append(f"{first_piece} starts in {statuses[0].first}, not {PREINDUSTRIAL_STARTS[first_piece]}")
    for piece, st, (y0, y1) in zip(spec.pieces, statuses, chain_years(statuses)):
        if st.source != "processed":
            problems.append(f"{piece.experiment} {piece.variant}: {st.source}")
            continue
        if y0 is None or y1 is None:
            continue
        if y1 < y0:
            problems.append(f"{piece.experiment}: no years left before the next piece")
        elif st.first > y0 or st.last < y1:
            problems.append(f"{piece.experiment} holds {_span(st.first, st.last)}, the chain needs {y0}-{y1}")
    return problems


def run_inventory(roots: DataRoots, cmip6ng: Path, spec: RunSpec, variable: str) -> tuple[dict, list[dict]]:
    """Return the summary row and the piece rows of one run and variable."""
    statuses = [locate(roots, cmip6ng, variable, spec.esm, p) for p in spec.pieces]
    used = chain_years(statuses)
    problems = check_chain(spec, statuses)
    pieces = []
    for piece, st, (y0, y1) in zip(spec.pieces, statuses, used):
        pieces.append({
            "esm": spec.esm, "run": spec.run, "variable": variable, "experiment": piece.experiment,
            "variant": piece.variant, "source": st.source, "years": _span(st.first, st.last),
            "years_used": _span(y0, y1), "members_min": st.members_min, "members_max": st.members_max,
            "members": " ".join(st.members), "detail": st.detail,
        })
    ctrl_variable = variable if variable != AOD else None
    if ctrl_variable:
        ctrl, ctrl_years, ctrl_note = control_members(roots, ctrl_variable, spec.esm, spec.control, spec.variant)
    else:
        ctrl, ctrl_years, ctrl_note = [], 0, "not needed (predictor)"
    main = statuses[-1]
    row = {
        "esm": spec.esm, "run": spec.run, "family": spec.family, "main_analysis": spec.main,
        "variable": variable, "variant": spec.variant,
        "members": main.members_max if main.source != "missing" else 0,
        "members_min": main.members_min if main.source != "missing" else 0,
        "years": _span(main.first, main.last),
        "chain": " > ".join(f"{p.experiment} {p.variant} [{_span(*u)}] n={s.members_max} ({s.source})"
                            for p, s, u in zip(spec.pieces, statuses, used)),
        "history_complete": "yes" if not problems else "no",
        "problems": "; ".join(problems),
        "control": spec.control if ctrl_variable else "",
        "control_members": " ".join(ctrl), "control_years": ctrl_years, "control_note": ctrl_note,
        "note": spec.note,
    }
    return row, pieces


REGIONMASK_CACHE = paths.REGIONMASK_CACHE
# Display units: pr in mm/day, as in MESMER-O (overshoot_irf.diagnostics.hysteresis.VARIABLES).
# Pieces that feed the fit and the kernel but are not scored (decision 2026-10-08): the historical
# period holds forced interannual variability (volcanoes) that the surrogate truth smooths out.
UNSCORED_PIECES: tuple[str, ...] = ("historical",)
UNIT_FACTOR: dict[str, float] = {"tas": 1.0, "pr": 86400.0, AOD: 1.0}
UNITS: dict[str, str] = {"tas": "K", "pr": "mm day-1", AOD: "1"}


@dataclass
class RunData:
    """The joined annual series of one run, from preindustrial to its last year.

    T and aod are (year, region); G, n_T and n_G are (year,). aod and
    aod_global are the change from the 1850-1900 mean of historical, or
    None for runs without changing aerosols.
    """

    esm: str
    run: str
    variable: str
    years: np.ndarray
    G: np.ndarray
    T: np.ndarray
    n_T: np.ndarray
    n_G: np.ndarray
    segments: list[tuple[str, int, int]]
    abbrevs: np.ndarray
    names: np.ndarray
    aod: np.ndarray | None = None
    aod_global: np.ndarray | None = None

    @property
    def branch_year(self) -> int:
        """Return the first year of the run itself (after its parents)."""
        return self.segments[-1][1]

    @property
    def scored(self) -> np.ndarray:
        """Return the scored years (year,) as bool: every year outside the pieces in UNSCORED_PIECES."""
        mask = np.ones(len(self.years), dtype=bool)
        for name, start, end in self.segments:
            if name in UNSCORED_PIECES:
                mask &= ~((self.years >= start) & (self.years <= end))
        return mask


def global_mean(field_: xr.DataArray) -> xr.DataArray:
    """Return the area-weighted (cos latitude) mean over all grid cells, land and ocean."""
    return field_.weighted(np.cos(np.deg2rad(field_.lat))).mean(("lat", "lon"))


def _open(path: Path) -> xr.Dataset:
    if not path.exists():
        raise FileNotFoundError(f"No processed file {path}")
    with xr.open_dataset(path) as ds:
        return ds.load()


def _piece_series(roots: DataRoots, spec: RunSpec, piece: Piece, variable: str) -> tuple[xr.Dataset, xr.Dataset]:
    regional = _open(regional_path(roots, variable, spec.esm, piece.experiment, piece.variant))
    g025 = _open(regional_path(roots, "tas", spec.esm, piece.experiment, piece.variant, "g025"))
    global_ = xr.Dataset({"G": global_mean(g025["tas"]), "n_members": g025["n_members"]})
    return regional, global_


def aod_baseline(roots: DataRoots, spec: RunSpec) -> tuple[np.ndarray, float]:
    """Return the 1850-1900 historical od550aer mean of the run's chain: per region, and global."""
    hist = spec.pieces[0]
    regional = _open(regional_path(roots, AOD, spec.esm, hist.experiment, hist.variant))
    g025 = _open(regional_path(roots, AOD, spec.esm, hist.experiment, hist.variant, "g025"))
    start, end = config.REFERENCE_PERIOD
    ref = regional[AOD].sel(year=slice(start, end))
    if len(ref.year) != end - start + 1:
        raise ValueError(f"{spec.esm} {hist.experiment} od550aer covers {len(ref.year)} of the reference years.")
    glob_ref = global_mean(g025[AOD].sel(year=slice(start, end))).mean("year")
    return ref.mean("year").values.astype(float), float(glob_ref)


def has_aod(roots: DataRoots, spec: RunSpec) -> bool:
    """Return True when the run has changing aerosols and processed od550aer (AR6 and g025) for every piece."""
    return spec.family == SSP and all(
        regional_path(roots, AOD, spec.esm, p.experiment, p.variant, s).exists()
        for p in spec.pieces for s in (REGION_SPATIAL, "g025"))


def load_run(roots: DataRoots, spec: RunSpec, variable: str, with_aod: bool | None = None) -> RunData:
    """Join the pieces of one run at their time axes and return the series.

    Each parent gives the years before the first year of the next piece
    (chain_years). Within a piece, only the years that hold both the
    regional variable and G count. T is the ensemble mean of each piece
    (decision 2026-10-01), so n_T and n_G change at the joins. By default,
    dAOD is loaded when has_aod is True (not for MIROC6).
    """
    with_aod = has_aod(roots, spec) if with_aod is None else with_aod
    pieces = [(p, *_piece_series(roots, spec, p, variable)) for p in spec.pieces]
    statuses = [PieceStatus("processed", int(r.year[0]), int(r.year[-1])) for _, r, _ in pieces]
    if with_aod:
        aod_pieces = [_open(regional_path(roots, AOD, spec.esm, p.experiment, p.variant)) for p in spec.pieces]
        aod_g025 = [_open(regional_path(roots, AOD, spec.esm, p.experiment, p.variant, "g025")) for p in spec.pieces]
        ref, ref_global = aod_baseline(roots, spec)

    Ts, Gs, nT, nG, years, segments, aods, aod_globals = [], [], [], [], [], [], [], []
    for i, ((piece, regional, global_), (y0, y1)) in enumerate(zip(pieces, chain_years(statuses))):
        r = regional.sel(year=slice(y0, y1))
        g = global_.sel(year=slice(y0, y1))
        common = np.intersect1d(r.year.values, g.year.values)
        if with_aod:
            a = aod_pieces[i][AOD].sel(year=slice(y0, y1))
            common = np.intersect1d(common, a.year.values)
            aods.append(a.sel(year=common).values.astype(float) - ref)
            ag = global_mean(aod_g025[i][AOD].sel(year=common))
            aod_globals.append(ag.values.astype(float) - ref_global)
        r, g = r.sel(year=common), g.sel(year=common)
        Ts.append(r[variable].values.astype(float) * UNIT_FACTOR[variable])
        Gs.append(g["G"].values.astype(float))
        nT.append(r["n_members"].values)
        nG.append(g["n_members"].values)
        years.append(common)
        segments.append((piece.experiment, int(common[0]), int(common[-1])))
    years_all = np.concatenate(years)
    if np.any(np.diff(years_all) != 1):
        raise ValueError(f"{spec.esm} {spec.run}: the joined years are not contiguous: {segments}")
    last = pieces[-1][1]
    return RunData(spec.esm, spec.run, variable, years_all, np.concatenate(Gs), np.concatenate(Ts),
                   np.concatenate(nT).astype(int), np.concatenate(nG).astype(int), segments,
                   last["abbrevs"].values, last["names"].values,
                   np.concatenate(aods) if with_aod else None,
                   np.concatenate(aod_globals) if with_aod else None)


def region_areas(lat: np.ndarray | None = None, lon: np.ndarray | None = None) -> np.ndarray:
    """Return the relative area of each region of the region files (sum 1), from the weights of the kit mask.

    Land and ocean are separated (fastmip.esm.ensemble.masked_region_mean); the global means of the mask are left out.
    lat and lon are kept for the callers and must be the mask grid.
    """
    from fastmip import kit

    mask = kit.load_mask()
    if lat is not None and not (np.allclose(lat, mask.lat) and np.allclose(lon, mask.lon)):
        raise ValueError("grid differs from the mask grid")
    weights = mask["weights"].isel(region=~mask["region"].str.startswith("GLOBAL").values)
    area = weights.sum(("lat", "lon")).values
    return area / area.sum()


def _detrend(y: np.ndarray) -> np.ndarray:
    t = np.arange(len(y)) - (len(y) - 1) / 2
    slope = np.tensordot(t, y - y.mean(0), axes=(0, 0)) / (t @ t)
    return y - y.mean(0) - np.multiply.outer(t, slope)


def load_control(roots: DataRoots, spec: RunSpec, variable: str, detrend: bool = True):
    """Return the control pool (overshoot_irf ControlPool) of one run: one entry per control member.

    The control is piControl or esm-piControl (RunSpec.control), in the
    run's variant or, without one, the same i and p with another forcing
    index. Regional noise comes from the AR6 member files, global noise
    from the tas g025 member file of the same member. With detrend, each
    series loses a linear trend (drift), as in MESMER-O load_control.
    """
    from overshoot_irf.diagnostics.hysteresis import ControlPool

    members, _, _ = control_members(roots, variable, spec.esm, spec.control, spec.variant)
    pool = ControlPool([], [], [])
    for member in members:
        regional = _open(processed_path(roots, variable, "ann", REGION_SPATIAL, spec.esm, spec.control, member, "member",
                                        anomaly=variable in config.ANOMALY_VARIABLES))
        g025 = _open(processed_path(roots, "tas", "ann", "g025", spec.esm, spec.control, member, "member",
                                    anomaly=True))
        glob = global_mean(g025["tas"])
        common = np.intersect1d(regional.year.values, glob.year.values)
        r = regional[variable].sel(year=common).values.astype(float) * UNIT_FACTOR[variable]
        g = glob.sel(year=common).values.astype(float)
        r, g = (_detrend(r), _detrend(g)) if detrend else (r - r.mean(0), g - g.mean())
        pool.regional.append(r)
        pool.global_.append(g)
        pool.members.append(member)
    if not pool.members:
        raise ValueError(f"No {spec.control} members for {spec.esm} {spec.variant} {variable}.")
    return pool


def find_run(esm: str, run: str) -> RunSpec:
    """Return the RunSpec of one ESM and run."""
    for spec in RUNS:
        if spec.esm == esm and spec.run == run:
            return spec
    raise KeyError(f"No Stage 1 run {esm} {run}.")


def inventory(roots: DataRoots, cmip6ng: Path = config.CMIP6NG_ROOT,
              runs: Iterable[RunSpec] = RUNS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the inventory (one row per ESM, run and variable) and its piece table."""
    rows, pieces = [], []
    for spec in runs:
        for variable in spec.variables:
            row, piece_rows = run_inventory(roots, cmip6ng, spec, variable)
            rows.append(row)
            pieces.extend(piece_rows)
    return pd.DataFrame(rows), pd.DataFrame(pieces)
