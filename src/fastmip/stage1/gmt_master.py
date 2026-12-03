"""Master table of LOWESS-smoothed GMST and land-only GMT anomalies, in the format of the Phase 2 FaIR tables.

Each row is one ESM, scenario and temperature measure. A row holds the whole
history chain back to preindustrial, as the Phase 2 tables hold the history of
each scenario. Each ensemble-mean series comes from the g025 anomaly files, is
joined at the file time axes (inputs.chain_years) and is then smoothed with
LOWESS over the whole chain.

Year columns are calendar years for scenario runs and pseudo-calendar years
(first chain year = 1850) for idealized runs. The provenance file records the
offset to the model years of each row.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from fastmip.esm import config as esm_config
from fastmip.esm.config import DataRoots
from fastmip.esm.naming import portable_path
from fastmip.stage1.inputs import CO2, RUNS, SSP, Piece, PieceStatus, RunSpec, chain_years, global_mean, regional_path
from fastmip.stage1.surrogates import LOWESS_WINDOW, lowess

FOLDER = "fastmip3_gmt"
GMST = "Climate Assessment|Surface Temperature (GMST)"
GMT_LAND = "Climate Assessment|Surface Temperature (GMT land-only)"
GSAT = "Climate Assessment|Surface Temperature (GSAT)"
REGIONS: dict[str, str] = {GMST: "World", GMT_LAND: "World|Land"}
ID_COLUMNS: list[str] = ["model", "scenario", "region", "variable", "unit", "ensemble_member", "climate_model",
                         "calibration"]
CALIBRATION = f"LOWESS-{LOWESS_WINDOW}"
DELIVERY_STEM = f"FASTMIP_phase3_input_ESM_GSAT_lowess{LOWESS_WINDOW}"
IDEALISED = "idealised"
# The IAM that the Phase 2 tables give for the same scenario.
IAM_OF: dict[str, str] = {"ssp119": "IMAGE", "ssp534-over": "REMIND-MAGPIE", "esm-ssp534-over": "REMIND-MAGPIE"}
# The MESMER-O land mask (overshoot_irf/data.py).
LAND_FRACTION = 1 / 3
SOUTHERN_LIMIT = -60.0
MAX_JOIN_JUMP = 0.5
MAX_BASELINE_DRIFT = 0.02
LAND_RATIO_LIMITS = (1.1, 2.0)
MIN_PEAK_FOR_RATIO = 0.5

# Years to add to a piece whose file axis restarts at its branch: CESM2 1pctCO2-cdr counts from 1, not from 141.
YEAR_SHIFTS: dict[tuple[str, str, str], int] = {("CESM2", "1pctCO2-cdr", "i1p1f1"): 140}


def _spec(esm: str, run: str, variant: str, *parents: tuple[str, str]) -> RunSpec:
    family = SSP if esm_config.historical_for(run) else CO2
    return RunSpec(esm, run, family, variant, tuple(Piece(e, v) for e, v in parents))


def _flat10(esm: str, variant: str) -> tuple[RunSpec, RunSpec, RunSpec]:
    return (_spec(esm, "esm-flat10", variant),
            _spec(esm, "esm-flat10-cdr", variant, ("esm-flat10", variant)),
            _spec(esm, "esm-flat10-zec", variant, ("esm-flat10", variant)))


_F1, _F2 = "i1p1f1", "i1p1f2"
EXTRA_RUNS: tuple[RunSpec, ...] = (
    _spec("MPI-ESM1-2-LR", "esm-ssp534-over", _F1, ("esm-hist", _F1)),
    *_flat10("CESM2", _F1),
    _spec("CESM2", "esm-1pct-brch-1000PgC", _F1, ("1pctCO2", _F1)),
    _spec("CESM2", "1pctCO2-cdr", _F1, ("1pctCO2", _F1)),
    *_flat10("GFDL-ESM4", _F1),
    _spec("GFDL-ESM4", "esm-1pct-brch-1000PgC", _F1, ("1pctCO2", _F1)),
    _spec("GFDL-ESM4", "1pctCO2-cdr", _F1, ("1pctCO2", _F1)),
    _spec("GFDL-ESM4", "ssp119", _F1, ("historical", _F1)),
    *_flat10("GISS-E2-1-obio12", _F1),
    _spec("GISS-E2-1-G-CC", "esm-1pct-brch-1000PgC", _F1, ("esm-1pctCO2", _F1)),
    # i1p1f2 and i1p3f1 tie at 5 members; i1p1f2 has more historical members.
    _spec("GISS-E2-1-G", "ssp534-over", _F2, ("historical", _F2), ("ssp585", _F2)),
    _spec("GISS-E2-1-G", "ssp119", _F2, ("historical", _F2)),
    *_flat10("NorESM2-LM", _F1),
    _spec("NorESM2-LM", "esm-1pct-brch-1000PgC", _F1, ("1pctCO2", _F1)),
    _spec("NorESM2-LM", "1pctCO2-cdr", _F1, ("1pctCO2", _F1)),
    _spec("NorESM2-LM", "ssp534-over", _F1, ("historical", _F1), ("ssp585", _F1)),
    _spec("NorESM2-LM", "esm-ssp534-over", _F1, ("esm-hist", _F1)),
    *_flat10("CNRM-ESM2-1", "i1p2f2"),
    _spec("CNRM-ESM2-1", "1pctCO2-cdr", _F2, ("1pctCO2", _F2)),
    _spec("CNRM-ESM2-1", "ssp534-over", _F2, ("historical", _F2)),  # the files start in 2015
    _spec("CNRM-ESM2-1", "esm-ssp534-over", "i1p1f3", ("esm-hist", "i1p1f3")),
    _spec("CNRM-ESM2-1", "ssp119", _F2, ("historical", _F2)),
    *_flat10("UKESM1-2", _F2),
    _spec("UKESM1-0-LL", "esm-1pct-brch-750PgC", _F2, ("1pctCO2", _F2)),
    _spec("UKESM1-0-LL", "esm-1pct-brch-1000PgC", _F2, ("1pctCO2", _F2)),
    _spec("UKESM1-0-LL", "1pctCO2-cdr", _F2, ("1pctCO2", _F2)),
    _spec("UKESM1-0-LL", "ssp534-over", _F2, ("historical", _F2), ("ssp585", _F2)),
    _spec("UKESM1-0-LL", "esm-ssp534-over", _F2, ("esm-hist", _F2), ("esm-ssp585", _F2)),
    _spec("UKESM1-0-LL", "ssp119", _F2, ("historical", _F2)),
)


class MasterCheckError(RuntimeError):
    """The series fail a check of the master table; nothing is written."""


@dataclass
class PieceSeries:
    """One processed piece: the area means of its g025 ensemble-mean anomaly file."""

    piece: Piece
    years: np.ndarray
    gmst: np.ndarray
    land: np.ndarray
    n_members: np.ndarray
    path: Path
    sha256: str
    baselines: str


@dataclass
class ChainSeries:
    """The joined annual series of one run, oldest year first."""

    spec: RunSpec
    years: np.ndarray
    gmst: np.ndarray
    land: np.ndarray
    n_members: np.ndarray
    segments: list[dict[str, Any]]
    join_jumps: list[float]

    @property
    def offset(self) -> int:
        """Return the years added to the model years: 0 for scenario runs, 1850 - first year for idealized runs."""
        return 0 if self.spec.family == SSP else 1850 - int(self.years[0])


def land_weights(lat: xr.DataArray, lon: xr.DataArray) -> xr.DataArray:
    """Return cos(lat) weights over the land cells of the MESMER-O mask."""
    import regionmask

    fraction = regionmask.defined_regions.natural_earth_v5_0_0.land_110.mask_3D_frac_approx(lon, lat).squeeze(drop=True)
    land = (fraction > LAND_FRACTION) & (lat >= SOUTHERN_LIMIT)
    return land.astype(float) * np.cos(np.deg2rad(lat))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def open_piece(roots: DataRoots, esm: str, piece: Piece, land: xr.DataArray) -> PieceSeries:
    """Return the GMST and land GMT of one processed piece, on the years of the chain axis."""
    path = regional_path(roots, "tas", esm, piece.experiment, piece.variant, "g025")
    if not path.exists():
        raise FileNotFoundError(f"No processed file {path}")
    with xr.open_dataset(path) as ds:
        tas, n_members = ds["tas"].load(), ds["n_members"].load()
        baselines = str(ds.attrs.get("anomaly_baselines", ""))
    if tas.sizes["lat"] != land.sizes["lat"] or tas.sizes["lon"] != land.sizes["lon"]:
        raise MasterCheckError(f"{path.name}: the grid differs from the land mask.")
    tas = tas.assign_coords(lat=land["lat"].values, lon=land["lon"].values)
    years = tas["year"].values.astype(int) + YEAR_SHIFTS.get((esm, piece.experiment, piece.variant), 0)
    return PieceSeries(piece, years, global_mean(tas).values.astype(float),
                       tas.weighted(land).mean(("lat", "lon")).values.astype(float),
                       n_members.values.astype(int), path, _sha256(path), baselines)


def join_chain(spec: RunSpec, pieces: list[PieceSeries]) -> ChainSeries:
    """Join the pieces at their time axes; each parent gives the years before the next piece."""
    statuses = [PieceStatus("processed", int(p.years[0]), int(p.years[-1])) for p in pieces]
    parts, segments, jumps = [], [], []
    for piece, (y0, y1) in zip(pieces, chain_years(statuses)):
        keep = (piece.years >= y0) & (piece.years <= y1)
        if not keep.any():
            raise MasterCheckError(f"{spec.esm} {spec.run}: {piece.piece.experiment} gives no years in {y0}-{y1}.")
        parts.append((piece.years[keep], piece.gmst[keep], piece.land[keep], piece.n_members[keep]))
        segments.append({"experiment": piece.piece.experiment, "variant": piece.piece.variant,
                         "first": int(piece.years[keep][0]), "last": int(piece.years[keep][-1]),
                         "n_members_first": int(piece.n_members[keep][0]),
                         "n_members_last": int(piece.n_members[keep][-1]),
                         "baselines": _baseline_kinds(piece.baselines), "file": piece.path, "sha256": piece.sha256})
    for (_, a, _, _), (_, b, _, _) in zip(parts, parts[1:]):
        jumps.append(float(abs(b[0] - a[-1])))
    years = np.concatenate([p[0] for p in parts])
    if np.any(np.diff(years) != 1):
        raise MasterCheckError(f"{spec.esm} {spec.run}: the chain has a gap: {[(s['experiment'], s['first'], s['last']) for s in segments]}")
    return ChainSeries(spec, years, np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]),
                       np.concatenate([p[3] for p in parts]), segments, jumps)


def _baseline_kinds(text: str) -> list[str]:
    """Return the distinct baselines of one file, with member labels removed."""
    import re

    kinds = {re.sub(r"\br\d+i\d+p\d+f\d+\b", "rN", item.split(": ", 1)[-1]) for item in text.split("; ") if item}
    return sorted(kinds)


def check_chain(chain: ChainSeries) -> list[str]:
    """Return the failed checks of one joined run."""
    spec, problems = chain.spec, []
    name = f"{spec.esm} {spec.run}"
    if chain.join_jumps and max(chain.join_jumps) > MAX_JOIN_JUMP:
        problems.append(f"{name}: a join jump of {max(chain.join_jumps):.2f} K exceeds {MAX_JOIN_JUMP} K.")
    if spec.family == SSP:
        reference = (chain.years >= 1850) & (chain.years <= 1900)
        if reference.any() and abs(float(chain.gmst[reference].mean())) > MAX_BASELINE_DRIFT:
            problems.append(f"{name}: the 1850-1900 GMST mean is {float(chain.gmst[reference].mean()):.3f} K.")
    smooth_gmst, smooth_land = lowess(chain.gmst, LOWESS_WINDOW), lowess(chain.land, LOWESS_WINDOW)
    peak = int(np.argmax(smooth_gmst))
    if smooth_gmst[peak] >= MIN_PEAK_FOR_RATIO:
        ratio = float(smooth_land[peak] / smooth_gmst[peak])
        if not LAND_RATIO_LIMITS[0] <= ratio <= LAND_RATIO_LIMITS[1]:
            problems.append(f"{name}: the land-to-global ratio at the peak is {ratio:.2f}.")
    return problems


def _runs_of_counts(years: np.ndarray, counts: np.ndarray) -> list[list[int]]:
    """Return [first year, last year, n_members] for each stretch of equal member counts."""
    out: list[list[int]] = []
    for year, count in zip(years.tolist(), counts.tolist()):
        if out and out[-1][2] == count:
            out[-1][1] = year
        else:
            out.append([year, year, count])
    return out


def _flags(spec: RunSpec) -> list[str]:
    flags = [spec.note] if spec.note else []
    source = esm_config.CONTROL_SOURCES.get(spec.esm)
    if source is not None:
        flags.append(f"cross-version control: the esm-piControl of {source.model} {source.variant} gives the baseline")
    early = esm_config.EARLY_BASELINES.get(spec.esm)
    if early is not None:
        flags.append(f"own-run baseline: the first {early.years} years of {early.experiment} give the baseline")
    if spec.run.startswith("esm-1pct-brch-") and spec.parents and spec.parents[0].experiment == "1pctCO2":
        flags.append("stand-in parent: the concentration-driven 1pctCO2 precedes this emission-driven branch")
    return flags


def master_rows(chains: Iterable[ChainSeries]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Return the table in the Phase 2 layout and the provenance record of each run."""
    rows, records = [], []
    for chain in chains:
        spec = chain.spec
        labels = (chain.years + chain.offset).tolist()
        values = {GMST: lowess(chain.gmst, LOWESS_WINDOW), GMT_LAND: lowess(chain.land, LOWESS_WINDOW)}
        for variable, series in values.items():
            ids = {"model": IAM_OF.get(spec.run, IDEALISED), "scenario": spec.run, "region": REGIONS[variable],
                   "variable": variable, "unit": "K", "ensemble_member": spec.variant, "climate_model": spec.esm,
                   "calibration": CALIBRATION}
            rows.append({**ids, **dict(zip(labels, series.tolist()))})
        records.append({
            "climate_model": spec.esm, "scenario": spec.run, "ensemble_member": spec.variant,
            "model_year_offset": chain.offset, "first_year": labels[0], "last_year": labels[-1],
            "n_members": _runs_of_counts(chain.years + chain.offset, chain.n_members),
            "pieces": chain.segments, "join_jumps_K": [round(j, 3) for j in chain.join_jumps], "flags": _flags(spec),
        })
    table = pd.DataFrame(rows)
    years = sorted(c for c in table.columns if c not in ID_COLUMNS)
    return table[ID_COLUMNS + years], records


def write_master(table: pd.DataFrame, records: list[dict[str, Any]], path: Path, roots: DataRoots) -> Path:
    """Write the table and its provenance file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    table.to_csv(tmp, index=False, float_format="%.6f")
    tmp.replace(path)
    for record in records:
        for piece in record["pieces"]:
            piece["file"] = portable_path(piece["file"], roots)
    provenance = {
        "file": path.name, "created_utc": datetime.now(timezone.utc).isoformat(), "sha256": _sha256(path),
        "smoother": {"name": "LOWESS", "window_years": LOWESS_WINDOW, "fit": "local linear, tricube weights, no robustness iterations, one-sided at the ends",
                     "applied_to": "the whole chain, after the ensemble mean"},
        "definitions": {"GMST": "cos(lat)-weighted mean of the annual g025 tas anomaly over all cells",
                        "GMT land-only": "the same mean over land cells only",
                        "land_mask": f"Natural Earth 110m land fraction > {LAND_FRACTION:.3f}, no cells south of {SOUTHERN_LIMIT} degrees (the MESMER-O mask)",
                        "baselines": "scenario runs: own 1850-1900 mean of historical or esm-hist; idealized runs: full-record mean of piControl or esm-piControl"},
        "year_columns": "calendar years for scenario runs; pseudo-calendar years for idealized runs (first chain year = 1850). model year = column + model_year_offset",
        "year_shifts": {" ".join(k): v for k, v in YEAR_SHIFTS.items()},
        "n_runs": len(records), "n_rows": len(table), "runs": records,
    }
    path.with_name(path.name + ".provenance.json").write_text(json.dumps(provenance, indent=2))
    return path


def master_path(roots: DataRoots, version: str) -> Path:
    """Return the path of one version of the master table."""
    return roots.processed / FOLDER / f"climate_assessment_ESM_lowess{LOWESS_WINDOW}_v{version}.csv"


def delivery_path(roots: DataRoots, version: str) -> Path:
    """Return the path of one version of the FASTMIP Phase 3 input table."""
    return roots.processed / FOLDER / f"{DELIVERY_STEM}_v{version}.csv"


def write_delivery(roots: DataRoots, version: str) -> Path:
    """Write the FASTMIP Phase 3 input table: the global rows of one master table, labelled GSAT as in Phase 2.

    The values stay those of the master table. The provenance file leaves out the local paths and checksums of the
    source files.
    """
    source = master_path(roots, version)
    master = json.loads(source.with_name(source.name + ".provenance.json").read_text())
    table = pd.read_csv(source)
    table = table[table["region"] == REGIONS[GMST]].assign(variable=GSAT)
    if len(table) != master["n_runs"]:
        raise MasterCheckError(f"{source.name}: {len(table)} global rows for {master['n_runs']} runs.")
    path = delivery_path(roots, version)
    tmp = path.with_suffix(".csv.tmp")
    table.to_csv(tmp, index=False, float_format="%.6f")
    tmp.replace(path)
    runs = [{**run, "pieces": [{k: v for k, v in piece.items() if k not in ("file", "sha256")} for piece in run["pieces"]]}
            for run in master["runs"]]
    provenance = {
        "file": path.name, "created_utc": datetime.now(timezone.utc).isoformat(), "sha256": _sha256(path),
        "derived_from": source.name, "smoother": master["smoother"],
        "definitions": {"GSAT": master["definitions"]["GMST"], "baselines": master["definitions"]["baselines"]},
        "year_columns": master["year_columns"], "year_shifts": master["year_shifts"],
        "n_runs": len(runs), "n_rows": len(table), "runs": runs,
    }
    path.with_name(path.name + ".provenance.json").write_text(json.dumps(provenance, indent=2))
    return path


def build(roots: DataRoots, version: str, runs: Iterable[RunSpec] = RUNS + EXTRA_RUNS,
          weights: Callable[[xr.DataArray, xr.DataArray], xr.DataArray] = land_weights,
          log: Callable[[str], None] = print) -> Path:
    """Build the master table of all runs; raise MasterCheckError and write nothing when a check fails."""
    specs = list(runs)
    keys = [(s.esm, s.run) for s in specs]
    if len(set(keys)) != len(keys):
        raise MasterCheckError(f"Duplicate runs: {sorted({k for k in keys if keys.count(k) > 1})}")
    land: xr.DataArray | None = None
    chains, problems = [], []
    for spec in specs:
        if land is None:
            path = regional_path(roots, "tas", spec.esm, spec.pieces[0].experiment, spec.pieces[0].variant, "g025")
            with xr.open_dataset(path) as ds:
                land = weights(ds["lat"].load(), ds["lon"].load())
        chain = join_chain(spec, [open_piece(roots, spec.esm, p, land) for p in spec.pieces])
        chains.append(chain)
        problems += check_chain(chain)
        log(f"{spec.esm:18s} {spec.run:24s} {chain.years[0]}-{chain.years[-1]}  offset {chain.offset}")
    if problems:
        raise MasterCheckError("\n".join(problems))
    table, records = master_rows(chains)
    return write_master(table, records, master_path(roots, version), roots)
