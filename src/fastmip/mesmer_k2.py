"""Draft MESMER overshoot emulations (K2) for the Stage 2 and Stage 3 drivers: the forced response on the 2.5° grid.

Reads the K2 fits that MESMER-O stores per ESM and variable
(`$RESULTS_ROOT/emulator_grid_evaluation/<ESM>/[pr/]fits_emulator.nc`) and
drives them with the smoothed GMT of the Stage 2 driver table, or (Stage 3)
with FaIR GSAT members of the CMIP7 scenarios. No fit is made here. tas is an
anomaly in K, pr is absolute in mm/day (the units of the fits).

Realisations add control-run variability to the forced response: a
phase-randomised draw of the control principal components on the stored EOFs,
plus an AR(1) remainder per cell (`eofs.npz` of MESMER-O). The variability does
not change with warming, and tas and pr are drawn independently. Draft choice.

The memory state of the kernel starts at the first driver value, S(-1) = G~(0)
(start_transient); `--memory-start zero` gives the MESMER-O cold start S(-1) = 0.

    uv run python -m fastmip.mesmer_k2 forced [--out DIR] [--esm NAME ...] [--memory-start first|zero]
    uv run python -m fastmip.mesmer_k2 submit --scenario ssp119 [--variables tas pr] [-n 200]
    uv run python -m fastmip.mesmer_k2 submit --stage FaIR --scenario HL [-n 200] [--member-seed 0]
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from fastmip import _mesmer  # noqa: F401  (overshoot_irf on sys.path)
from fastmip import kit
from fastmip.esm.config import DataRoots
from fastmip.stage1 import gmt_view

from overshoot_irf import emulator_forms as ef  # noqa: E402
from overshoot_irf import emulator_grid as eg  # noqa: E402
from overshoot_irf import paths as mesmer_paths  # noqa: E402
from overshoot_irf.diagnostics import hysteresis as hy  # noqa: E402
from overshoot_irf.diagnostics import hysteresis_grid as hg  # noqa: E402

ESMS: tuple[str, ...] = ("ACCESS-ESM1-5", "CanESM5", "MPI-ESM1-2-LR", "IPSL-CM6A-LR", "MIROC6")
VARIABLES: tuple[str, ...] = ("tas", "pr")
UNITS: dict[str, str] = {"tas": "K", "pr": "mm/day"}
FORM, GATE, TRAINING_SET = "K2", "all", "emulator"
FITS_FOLDER = "emulator_grid_evaluation"
DRAFT_FOLDER = "mesmer_k2_draft"
MEASURE = "GSAT"
EMULATOR = "MESMER-O-K2-draft"
N_REALISATIONS = 200
BASELINE: tuple[int, int] = (1850, 1900)
IDEALISED = "idealised"  # value of the driver column "model" for runs with a control baseline
STAGES: tuple[str, ...] = ("ESM", "FaIR")
SUBMISSION_FOLDERS: dict[str, str] = {"ESM": "submission", "FaIR": "submission_stage3"}
FAIR_YEARS: tuple[int, int] = (1850, 2150)
MEMBER_SEED = 0
# Twin pairs share FaIR members and noise seeds: each run is seeded by the first run of its pair.
TWIN_LEAD: dict[str, str] = {"HL-CTAP": "HL", "ML-CTAP": "ML", "VL-CTAP": "VL"}
# Start of the memory state: "first" = S(-1) = G~(0) (user decision 2026-11-27), "zero" = S(-1) = 0 as in MESMER-O.
MEMORY_STARTS: tuple[str, ...] = ("first", "zero")
MEMORY_START = "first"
MEMORY_START_NOTE: dict[str, str] = {"first": "S(-1) = G~(first year): driver held at its first value before the run",
                                     "zero": "S(-1) = 0 (MESMER-O default)"}


def fits_path(esm: str, variable: str) -> Path:
    """Return the MESMER-O grid fit file of one ESM and variable."""
    folder = mesmer_paths.RESULTS_ROOT / FITS_FOLDER / esm
    return (folder if variable == "tas" else folder / variable) / f"fits_{TRAINING_SET}.nc"


def choose_fit(fits: xr.Dataset, scenario: str) -> tuple[int, str]:
    """Return the fit index for one scenario and a note on what the fit has seen.

    A scenario that MESMER-O holds as a test gets the fit that left it out of
    training. Any other scenario gets the fit on the full training set.
    """
    tests = set(fits["lookup_test"].values[fits["lookup_set"].values == TRAINING_SET])
    held_out = scenario in tests
    index = ef.find_fit(fits, GATE, TRAINING_SET, scenario if held_out else None)
    if index is None:
        raise KeyError(f"No stored fit for gate {GATE}, set {TRAINING_SET}, scenario {scenario}.")
    return index, "left out of training" if held_out else "full training set; scenario not in the MESMER-O pool"


def driver_run(scenario: str, years: np.ndarray, gmt: np.ndarray, n_cells: int) -> ef.Run:
    """Return a Run whose smoothed driver is the driver table itself (the target is a zero stub)."""
    run = ef.Run(scenario, years, gmt, np.zeros((len(years), n_cells)), np.ones(len(years)), "")
    run._g_tilde = gmt  # the table is already LOWESS-smoothed; do not smooth twice
    return run


def start_transient(fit: ef.FormFit, g_tilde: np.ndarray) -> np.ndarray:
    """Return F(S(-1) = G~(0)) - F(S(-1) = 0) (N, C): the change when the memory state is spun up.

    `emulator_forms.relax` starts every state from S_j(-1) = 0. Holding the
    driver at its first value before year 1 sets S_j(-1) = G~(0) instead. The
    relaxation is linear, so the two states differ by G~(0) (1 - zeta_j)^(t+1),
    times the amplitude beta_j where the gate is open (pattern scaling elsewhere).
    """
    if len(fit.taus) == 0:
        return np.zeros((len(g_tilde), len(fit.gated)))
    if fit.spec.extra is not None or fit.spec.rate:
        raise ValueError(f"The spin-up is defined for plain kernels (K1-K3), not for {fit.form}.")
    zeta = 1.0 - np.exp(-1.0 / np.asarray(fit.taus, float))
    decay = g_tilde[0] * (1.0 - zeta)[None, :] ** (np.arange(len(g_tilde))[:, None] + 1)
    return np.where(fit.gated[None, :], decay @ fit.coef[2:2 + len(fit.taus)], 0.0)


def predict(fit: ef.FormFit, run: ef.Run, start: str = MEMORY_START) -> np.ndarray:
    """Return the forced response (N, C) of a fit; start "first" spins the memory state up, "zero" is the MESMER-O default."""
    if start not in MEMORY_STARTS:
        raise ValueError(f"memory start '{start}' not in {MEMORY_STARTS}")
    field = fit.predict(run)
    return field + start_transient(fit, run.G_tilde) if start == "first" else field


def cell_grid(regions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return lat and lon of the fit's cell labels ("<lat>_<lon>") and check that they form a full lat-major grid."""
    pairs = np.array([label.split("_") for label in regions], dtype=float)
    lat, lon = np.unique(pairs[:, 0]), np.unique(pairs[:, 1])
    expected = np.stack(np.meshgrid(lat, lon, indexing="ij"), axis=-1).reshape(-1, 2)
    if pairs.shape != expected.shape or not np.array_equal(pairs, expected):
        raise ValueError("The cells of the fit file are not a full lat-major grid.")
    return lat, lon


@dataclass(frozen=True)
class LoadedFit:
    """One stored K2 fit with its grid and the note on what it has seen."""

    fit: ef.FormFit
    lat: np.ndarray
    lon: np.ndarray
    index: int
    note: str


def load_fit(esm: str, scenario: str, variable: str, form: str = FORM) -> LoadedFit:
    """Return the fit of `form` that emulates one scenario of one ESM and variable (see choose_fit).

    Every form of one fit index is fitted on the same training runs, so another form (PS) shares the
    training pool and the left-out scenario of the K2 fit.
    """
    with xr.open_dataset(fits_path(esm, variable)) as fits:
        index, note = choose_fit(fits, scenario)
        fit = ef.fit_from_dataset(fits, index, form)
        lat, lon = cell_grid(fits["region"].values)
    return LoadedFit(fit, lat, lon, index, note)


def noise_rng(seed: int, variable: str, esm: str, key: str) -> np.random.Generator:
    """Return the noise generator of one ESM and variable; key is the scenario (Stage 2) or the twin lead (Stage 3)."""
    return np.random.default_rng([seed, VARIABLES.index(variable), *esm.encode(), *key.encode()])


def forced_response(esm: str, scenario: str, variable: str, table: pd.DataFrame,
                    start: str = MEMORY_START, form: str = FORM) -> xr.Dataset:
    """Return the forced response of one form (default K2), ESM, scenario and variable as (year, lat, lon)."""
    years, gmt = gmt_view.series(table, esm, scenario, MEASURE)
    loaded = load_fit(esm, scenario, variable, form)
    fit, lat, lon, index, note = loaded.fit, loaded.lat, loaded.lon, loaded.index, loaded.note
    field = predict(fit, driver_run(scenario, years, gmt, len(fit.gated)), start)
    if not np.isfinite(field).all():
        raise ValueError(f"Missing values in the forced response of {esm} {scenario} {variable}.")
    shape = (len(years), len(lat), len(lon))
    data = xr.DataArray(field.reshape(shape).astype(np.float32), dims=("year", "lat", "lon"),
                        coords={"year": years, "lat": lat, "lon": lon}, attrs={"units": UNITS[variable]})
    gated = xr.DataArray(fit.gated.reshape(shape[1:]), dims=("lat", "lon"),
                         attrs={"long_name": "cells with memory terms (gate open)"})
    attrs = {"esm": esm, "scenario": scenario, "form": form, "gate": GATE, "training_set": TRAINING_SET,
             "fit_index": index, "fit_note": note, "taus_years": fit.taus.tolist(),
             "memory_start": MEMORY_START_NOTE[start],
             "fits_file": mesmer_paths.portable_path(fits_path(esm, variable))}
    return xr.Dataset({variable: data, "gated": gated, "gmt": ("year", gmt)}, attrs=attrs)


def load_eofs(esm: str, variable: str) -> hg.ControlEOFs:
    """Return the control EOFs that MESMER-O stores beside the fits of one ESM and variable."""
    with np.load(fits_path(esm, variable).parent / "eofs.npz") as z:
        pcs = [z[k] for k in sorted((k for k in z.files if k.startswith("pcs_")), key=lambda k: int(k[4:]))]
        return hg.ControlEOFs(pcs, z["eofs"], z["resid_var"], z["resid_phi"], z["explained"])


def control_noise(eofs: hg.ControlEOFs, n_years: int, rng: np.random.Generator) -> np.ndarray:
    """Return one draw of control variability (n_years, cells): PCs on the EOFs plus the AR(1) remainder."""
    pool = hy.ControlPool([np.zeros(len(pc)) for pc in eofs.pcs], eofs.pcs)
    _, pcs = pool.draw(1, n_years, rng, "phase")
    return pcs[0] @ eofs.eofs + eg.ar1_noise(eofs.resid_var, eofs.resid_phi, n_years, rng)


def is_idealised(table: pd.DataFrame, esm: str, scenario: str) -> bool:
    """Return True when the driver row of the run has a control baseline (not 1850-1900)."""
    row = table[(table["climate_model"] == esm) & (table["scenario"] == scenario)]
    return bool((row["model"] == IDEALISED).all())


def pr_climatology(esm: str, scenario: str, forced: xr.Dataset, table: pd.DataFrame) -> xr.DataArray:
    """Return the emulator's reference pr (lat, lon) in mm/day.

    Scenario runs: the mean forced pr of BASELINE. Idealised runs: the forced
    pr at zero GMT anomaly with no memory state, the emulator's control value.
    """
    if not is_idealised(table, esm, scenario):
        return forced["pr"].sel(year=slice(*BASELINE)).mean("year")
    with xr.open_dataset(fits_path(esm, "pr")) as fits:
        fit = ef.fit_from_dataset(fits, forced.attrs["fit_index"], forced.attrs.get("form", FORM))
    zero = fit.predict(driver_run(scenario, np.array([0]), np.zeros(1), len(fit.gated)))[0]
    return xr.DataArray(zero.reshape(forced["pr"].shape[1:]).astype(np.float32), dims=("lat", "lon"))


def write_realisations(esm: str, scenario: str, variable: str, table: pd.DataFrame, path: Path,
                       n: int = N_REALISATIONS, last_year: int | None = None, seed: int = 0,
                       start: str = MEMORY_START, form: str = FORM) -> dict[str, float]:
    """Write the kit input file of one ESM (forced response plus control variability); return a few checks.

    Negative pr is set to 0 (draft rule): the forced pr and the added
    variability are both in mm/day, so dry cells can fall below 0.
    """
    forced = forced_response(esm, scenario, variable, table, start, form)
    if last_year is not None:
        forced = forced.sel(year=slice(None, last_year))
    base = forced[variable].values.reshape(forced.sizes["year"], -1)
    eofs = load_eofs(esm, variable)
    rng = noise_rng(seed, variable, esm, scenario)
    out = np.empty((n, *base.shape), np.float32)
    for k in range(n):
        out[k] = base + control_noise(eofs, len(base), rng)
    negative = float((out < 0).mean()) if variable == "pr" else 0.0
    if variable == "pr":
        np.maximum(out, 0, out=out)
    ds = xr.Dataset({variable: (("realisation", "year", "lat", "lon"), out.reshape(n, *forced[variable].shape))},
                    coords={"realisation": np.arange(n), **{c: forced[c] for c in ("year", "lat", "lon")}})
    if variable == "pr":
        ds["pr_clim"] = pr_climatology(esm, scenario, forced, table)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)
    return {"noise_sd_median": float(np.median((out - base).std(axis=(0, 1)))), "negative_pr_share": negative}


@dataclass(frozen=True)
class FairDriver:
    """The FaIR GSAT members that drive one Stage 3 scenario: gsat and g_tilde are (member, year)."""

    scenario: str
    years: np.ndarray
    members: np.ndarray
    gsat: np.ndarray
    g_tilde: np.ndarray
    source: str
    seed: int
    smoothed: bool
    rebaselined: bool


def read_fair_gsat(path: Path, scenario: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the years, the member labels and the GSAT (member, year) of one Stage 3 scenario of the FaIR table.

    The table is about 1 GB, so only the GSAT rows of the scenario are parsed.
    """
    name = gmt_view.STAGE3_SCENARIOS[scenario]
    first = len(gmt_view.ID_COLUMNS)
    members, rows = [], []
    with open(path, newline="") as fin:
        header = next(csv.reader([fin.readline()]))
        col = {c: header.index(c) for c in ("scenario", "variable", "ensemble_member")}
        for line in fin:
            if gmt_view.FAIR_GSAT not in line[:400] or name not in line[:400]:  # cheap filter before the parse
                continue
            row = next(csv.reader([line]))
            if row[col["variable"]] == gmt_view.FAIR_GSAT and row[col["scenario"]] == name:
                members.append(row[col["ensemble_member"]])
                rows.append([float(x) if x else np.nan for x in row[first:]])
    if not rows:
        raise KeyError(f"No GSAT rows for {scenario} ({name}) in {path.name}.")
    return np.array([int(float(c)) for c in header[first:]]), np.array(members), np.array(rows)


def select_members(members: np.ndarray, n: int, seed: int = MEMBER_SEED) -> np.ndarray:
    """Return n member labels drawn without replacement with a fixed seed, in label order.

    The draw depends only on the set of labels, so two scenarios with the
    same FaIR members (a twin pair) get the same selection.
    """
    pool = np.array(sorted(set(members.tolist()), key=lambda m: (len(m), m)))  # numeric labels in numeric order
    if n > len(pool):
        raise ValueError(f"{n} members asked, the table holds {len(pool)}.")
    return pool[np.sort(np.random.default_rng(seed).choice(len(pool), n, replace=False))]


def fair_driver(path: Path, scenario: str, n: int = N_REALISATIONS, seed: int = MEMBER_SEED,
                years: tuple[int, int] = FAIR_YEARS, smooth: bool = True, rebaseline: bool = False) -> FairDriver:
    """Return the driver of a FaIR-driven run: n FaIR members, cut to `years`, as the K2 fits expect it.

    Provisional design (not decided by the user; each point is a parameter):
    - Realisations: n members drawn from the table with a fixed seed
      (select_members); each gets one control-run noise draw later.
    - Years: the run starts in years[0] = 1850; the memory state is spun up
      to the member's first G~ unless the caller asks for start "zero".
    - Smoothing: LOWESS (21 yr) per member over `years`, the G~ that MESMER-O
      computes from any driver. FaIR's forced GSAT keeps volcanic and solar
      signals (up to 0.5 K in 1992) that the fits never saw in their driver.
    - Baseline: as delivered. With rebaseline, each member's own
      BASELINE mean is set to 0 (the convention of the training drivers).
    """
    all_years, labels, gsat = read_fair_gsat(path, scenario)
    chosen = select_members(labels, n, seed)
    order = {label: i for i, label in enumerate(labels)}
    keep = (all_years >= years[0]) & (all_years <= years[1])
    gsat = gsat[[order[m] for m in chosen]][:, keep]
    span = all_years[keep]
    if not np.isfinite(gsat).all() or span[0] != years[0] or span[-1] != years[1]:
        raise ValueError(f"FaIR GSAT of {scenario} does not cover {years[0]}-{years[1]} without gaps.")
    if rebaseline:
        gsat = gsat - gsat[:, (span >= BASELINE[0]) & (span <= BASELINE[1])].mean(axis=1, keepdims=True)
    g_tilde = hy.lowess(gsat, ef.WINDOW) if smooth else gsat
    return FairDriver(scenario, span, chosen, gsat, g_tilde, path.name, seed, smooth, rebaseline)


def global_mean(field: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Return the area-weighted (cos latitude) global mean of a (year, cells) field on a full lat-major grid."""
    w = np.repeat(np.cos(np.deg2rad(lat)), field.shape[-1] // len(lat))
    return field @ (w / w.sum())


def write_fair_realisations(esm: str, scenario: str, variable: str, driver: FairDriver, path: Path,
                            seed: int = 0, start: str = MEMORY_START, form: str = FORM) -> dict[str, float]:
    """Write the kit input file of one ESM for a FaIR-driven run; return a few checks.

    Realisation k is the forced response to FaIR member k plus control draw k.
    The noise seed comes from the first run of a twin pair, so both runs of
    the pair get the same draws. Negative pr is set to 0 (draft rule), and
    pr_clim is the BASELINE mean of the forced pr, averaged over the members.
    """
    loaded = load_fit(esm, scenario, variable, form)
    fit, cells = loaded.fit, len(loaded.fit.gated)
    n, n_years = driver.g_tilde.shape
    eofs = load_eofs(esm, variable)
    rng = noise_rng(seed, variable, esm, TWIN_LEAD.get(scenario, scenario))
    base_years = (driver.years >= BASELINE[0]) & (driver.years <= BASELINE[1])
    out = np.empty((n, n_years, cells), np.float32)
    clim, noise_sq = np.zeros(cells), np.zeros(cells)
    gap_driver = gap_fair = 0.0
    for k in range(n):
        forced = predict(fit, driver_run(scenario, driver.years, driver.g_tilde[k], cells), start)
        if not np.isfinite(forced).all():
            raise ValueError(f"Missing values in the forced response of {esm} {scenario} {variable}, member {k}.")
        noise = control_noise(eofs, n_years, rng)
        out[k] = forced + noise
        clim += forced[base_years].mean(axis=0) / n
        noise_sq += (noise ** 2).mean(axis=0) / n
        if variable == "tas":
            mean = global_mean(forced, loaded.lat)
            gap_driver = max(gap_driver, float(np.abs(mean - driver.g_tilde[k]).max()))
            gap_fair = max(gap_fair, float(np.abs(mean - driver.gsat[k]).max()))
    negative = float((out < 0).mean()) if variable == "pr" else 0.0
    if variable == "pr":
        np.maximum(out, 0, out=out)
    shape = (len(loaded.lat), len(loaded.lon))
    ds = xr.Dataset({variable: (("realisation", "year", "lat", "lon"), out.reshape(n, n_years, *shape))},
                    coords={"realisation": np.arange(n), "fair_config": ("realisation", driver.members),
                            "year": driver.years, "lat": loaded.lat, "lon": loaded.lon})
    if variable == "pr":
        ds["pr_clim"] = (("lat", "lon"), clim.reshape(shape).astype(np.float32))
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)
    checks = {"noise_sd_median": float(np.median(np.sqrt(noise_sq))), "negative_pr_share": negative}
    if variable == "tas":
        checks |= {"global_mean_minus_driver_max": gap_driver, "global_mean_minus_fair_gsat_max": gap_fair}
    return checks


TRAINING = (f"MESMER-O {FORM}, gate '{GATE}', training set '{TRAINING_SET}': historical, ssp126, ssp370, ssp585 "
            "(to 2100) ensemble means per ESM, with ssp534-over and ssp119 added where ssp126 ends in 2100. "
            "A scenario in this pool is left out of the fit that emulates it. No flat10, ZECMIP or CDR run in "
            "training. Variability: piControl of each ESM. Draft, not a submission.")


@dataclass(frozen=True)
class EmulatorConfig:
    """Which stored form drives a submission, under which name, results folder and training declaration."""

    form: str
    name: str
    folder: str
    training: str

    def memory_note(self, start: str) -> str:
        """Return the memory_start attribute; a form without memory terms has no state to start."""
        return MEMORY_START_NOTE[start] if ef.FORMS[self.form].n_terms else "none: the form has no memory state"


K2 = EmulatorConfig(FORM, EMULATOR, DRAFT_FOLDER, TRAINING)


def global_attributes(table: pd.DataFrame, esms: list[str], scenario: str, driver: Path,
                      start: str = MEMORY_START, config: EmulatorConfig = K2) -> dict[str, str]:
    """Return the global attributes of a draft submission file."""
    idealised = all(is_idealised(table, esm, scenario) for esm in esms)
    reference = ("the emulator at zero GMT anomaly (control baseline of the driver)" if idealised
                 else f"{BASELINE[0]}-{BASELINE[1]}")
    return {"emulator": config.name, "emulator_version": f"draft-{date.today().isoformat()}", "author": "FASTMIP_Phase3",
            "date": date.today().isoformat(), "reference_period": reference, "training_declaration": config.training,
            "ESM_input_version": driver.name, "memory_start": config.memory_note(start)}


def fair_attributes(driver: FairDriver, start: str = MEMORY_START, config: EmulatorConfig = K2) -> dict[str, str]:
    """Return the global attributes of a draft FaIR-driven file (the kit adds fair_config from the inputs)."""
    note = (f"Provisional draft design: {len(driver.members)} FaIR members drawn with seed {driver.seed}, one "
            "control-run noise draw each (realisation k = member k); twin runs share members and noise seeds. "
            f"Driver: FaIR GSAT {driver.years[0]}-{driver.years[-1]}, "
            f"{'LOWESS (21 yr) per member' if driver.smoothed else 'not smoothed'}, "
            f"{'each member set to 0 over ' + '-'.join(map(str, BASELINE)) if driver.rebaselined else 'baseline as delivered'}. "
            "pr_clim: the 1850-1900 mean of the forced pr, averaged over the members.")
    return {"emulator": config.name, "emulator_version": f"draft-{date.today().isoformat()}", "author": "FASTMIP_Phase3",
            "date": date.today().isoformat(), "reference_period": f"{BASELINE[0]}-{BASELINE[1]}",
            "training_declaration": config.training, "fair_input_version": driver.source, "driver_note": note,
            "memory_start": config.memory_note(start)}


def draft_submission(scenario: str, variables: tuple[str, ...] = VARIABLES, n: int = N_REALISATIONS,
                     out: Path | None = None, staging: Path | None = None, keep: bool = False, stage: str = "ESM",
                     member_seed: int = MEMBER_SEED, smooth: bool = True, rebaseline: bool = False,
                     start: str = MEMORY_START, config: EmulatorConfig = K2) -> pd.DataFrame:
    """Write the kit files of one scenario for every ESM that ran it, check them, and return the check table.

    stage "ESM": the Stage 2 driver table. stage "FaIR": n FaIR members of the
    Stage 3 table drive every ESM fit (see fair_driver for the provisional
    design; member_seed, smooth and rebaseline are passed on). start is the
    memory start (MEMORY_STARTS). config picks the stored form and the name
    (default: the K2 draft). The realisation files go to a staging folder
    and are removed after the kit has read them (they are large and can be
    drawn again from the seeds).
    """
    out = out or mesmer_paths.RESULTS_ROOT / config.folder / SUBMISSION_FOLDERS[stage]
    staging = staging or DataRoots.from_env().raw / "_staging" / config.folder
    spec = kit.load_spec()
    if stage == "ESM":
        source = gmt_view.find_stage2()
        table = gmt_view.load_master(source)
        esms = [esm for esm in ESMS if scenario in gmt_view.scenario_names(table, esm)]
        attrs = global_attributes(table, esms, scenario, source, start, config)

        def write(esm: str, variable: str, path: Path) -> dict[str, float]:
            return write_realisations(esm, scenario, variable, table, path, n, spec["years"]["last"], start=start,
                                      form=config.form)
    else:
        fair = fair_driver(gmt_view.find_stage3(), scenario, n, member_seed, smooth=smooth, rebaseline=rebaseline)
        esms, attrs = list(ESMS), fair_attributes(fair, start, config)

        def write(esm: str, variable: str, path: Path) -> dict[str, float]:
            return write_fair_realisations(esm, scenario, variable, fair, path, start=start, form=config.form)
    rows = []
    for variable in variables:
        inputs = {esm: staging / f"{variable}_{scenario}_{stage}_{esm}.nc" for esm in esms}
        for esm, path in inputs.items():
            rows.append({"file": path.name, "rule": "realisations", "message": json.dumps(write(esm, variable, path))})
        try:
            written = kit.load_postprocess().postprocess(inputs, variable, scenario, config.name, stage, attrs, out)
            rows += [{"file": p.name, "rule": "written", "message": ""} for p in written]
        except ValueError as error:
            rows.append({"file": f"{variable}_{scenario}", "rule": "postprocess", "message": str(error)})
        finally:
            for path in () if keep else inputs.values():
                path.unlink(missing_ok=True)
    checker = kit.load_checker()
    for variable in variables:
        for path, failures in checker.check_tree(out / config.name / variable / f"{scenario}_{stage}", spec).items():
            rows += [{"file": Path(path).name, "rule": rule, "message": message} for rule, message in failures]
    return pd.DataFrame(rows)


def write_all(out: Path, esms: tuple[str, ...] = ESMS, variables: tuple[str, ...] = VARIABLES,
              start: str = MEMORY_START) -> pd.DataFrame:
    """Write one forced-response file per ESM, scenario and variable below out; return a summary table."""
    driver = gmt_view.find_stage2()
    table = gmt_view.load_master(driver)
    rows = []
    for esm in esms:
        for scenario in gmt_view.scenario_names(table, esm):
            for variable in variables:
                ds = forced_response(esm, scenario, variable, table, start)
                ds.attrs["driver_file"] = driver.name
                path = out / esm / f"{variable}_{scenario}_forced.nc"
                path.parent.mkdir(parents=True, exist_ok=True)
                ds.to_netcdf(path, encoding={variable: {"zlib": True, "complevel": 4}})
                values = ds[variable].values
                rows.append({"esm": esm, "scenario": scenario, "variable": variable, "memory_start": start,
                             "first_year": int(ds.year[0]), "last_year": int(ds.year[-1]),
                             "fit_index": ds.attrs["fit_index"], "fit_note": ds.attrs["fit_note"],
                             "gated_cells": int(ds["gated"].sum()), "min": float(values.min()),
                             "max": float(values.max()), "peak_gmt": float(ds["gmt"].max())})
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    return summary


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    forced = steps.add_parser("forced", help="write the forced response of every ESM and scenario")
    forced.add_argument("--out", type=Path, default=mesmer_paths.RESULTS_ROOT / DRAFT_FOLDER / "forced")
    forced.add_argument("--esm", nargs="+", default=list(ESMS))
    submit = steps.add_parser("submit", help="write and check the kit files of one scenario")
    submit.add_argument("--scenario", required=True)
    submit.add_argument("--variables", nargs="+", default=list(VARIABLES), choices=VARIABLES)
    submit.add_argument("-n", type=int, default=N_REALISATIONS, help="realisations per ESM")
    submit.add_argument("--stage", default="ESM", choices=STAGES, help="ESM: Stage 2 driver; FaIR: Stage 3 driver")
    submit.add_argument("--member-seed", type=int, default=MEMBER_SEED, help="FaIR: seed of the member draw")
    submit.add_argument("--no-smooth", action="store_true", help="FaIR: drive with GSAT as delivered, no LOWESS")
    submit.add_argument("--rebaseline", action="store_true", help="FaIR: set each member's 1850-1900 mean to 0")
    for step in (forced, submit):
        step.add_argument("--memory-start", default=MEMORY_START, choices=MEMORY_STARTS,
                          help="first: S(-1) = G~(first year) (default); zero: S(-1) = 0, the MESMER-O behaviour")
    args = parser.parse_args(argv)
    if args.step == "forced":
        result = write_all(args.out, tuple(args.esm), start=args.memory_start)
    else:
        result = draft_submission(args.scenario, tuple(args.variables), args.n, stage=args.stage,
                                  member_seed=args.member_seed, smooth=not args.no_smooth, rebaseline=args.rebaseline,
                                  start=args.memory_start)
    with pd.option_context("display.max_colwidth", 200, "display.width", 250):
        print(result.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
