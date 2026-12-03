"""Training-set arms of the MESMER overshoot emulator K2 (TODO MES-2): refit, forced response, score, comparison.

Arms (MES-2 design), all inside the MESMER-O data pool as
`overshoot_irf.emulator_forms.load_esm` holds it:

    A1  default: the MESMER-O emulator set (historical + ssp126, ssp370, ssp585 to 2100;
        ssp534-over from 2040 and ssp119 from 2015 where ssp126 ends in 2100)
    A2  A1 + abrupt-2xCO2, abrupt-4xCO2, 1pctCO2 (all years)
    A3  A2 + the cooling runs ssp534-over (from 2040), ssp119 (from 2015), 1pctCO2-cdr (from its branch)
    A4  A3 + the rest of the pool: ssp245, ssp434, ssp460 (from 2015)

An added piece keeps its whole series for G~ and the memory state; years it
shares with a piece already in the set weigh 0. Form K2 and the gate "all" of
the stored MESMER-O fit are kept; `--gate-off` keeps the memory terms in every
cell. Each scored scenario in the pool is left out of the fit that emulates it;
1pctCO2-cdr also drops 1pctCO2, whose years open the scored series (provisional).
The fit (`ef.fit_form`) starts the memory state of each training piece at 0; the
prediction starts it as `--memory-start` (default `mk.MEMORY_START`, S(-1) = G~(first year)).

Scores: RMSE of the regional forced response against the ESM ensemble mean over
the control-run noise of that mean (annual control sd over the root of the
harmonic mean member count), per land-ocean region and regime. The change of an
arm against A1 is the area-weighted mean over regions of the paired score
difference; its noise is the sd of the same quantity over control-noise draws
added to the target at the run's member count (MESMER-O gain noise). Provisional
veto: worse beyond the noise when the change exceeds VETO_Z times that sd.

    uv run python -m fastmip.mesmer_arms fit --esm CanESM5 --variable tas [--arms A1 A2] [--gate-off] [--memory-start zero]
    uv run python -m fastmip.mesmer_arms fit-all [-j 10] [--arms ...] [--gate-off] [--memory-start zero]
    uv run python -m fastmip.mesmer_arms score [-j 16]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from fastmip import _mesmer  # noqa: F401  (overshoot_irf on sys.path)
from fastmip import kit, mesmer_k2 as mk, paths
from fastmip.esm.config import DataRoots
from fastmip.stage1 import gmt_view, inputs, metrics

from overshoot_irf import emulator_forms as ef  # noqa: E402
from overshoot_irf.diagnostics import hysteresis as hy  # noqa: E402
from overshoot_irf.diagnostics import hysteresis_grid as hg  # noqa: E402
from overshoot_irf.diagnostics import state_dependence as sd  # noqa: E402

STEP: tuple[str, ...] = ("abrupt-2xCO2", "abrupt-4xCO2", "1pctCO2")
COOLING: tuple[str, ...] = ("ssp534-over", "ssp119", ef.CDR_TEST)
REST: tuple[str, ...] = ("ssp245", "ssp434", "ssp460")
# Pieces that a scored scenario removes besides itself: 1pctCO2 is the first part of the 1pctCO2-cdr series.
LEAVE_OUT_EXTRA: dict[str, tuple[str, ...]] = {ef.CDR_TEST: ("1pctCO2",)}
CONTROL_SCENARIO = "ssp245"
GATE_ON, GATE_OFF = "all", "on"
ARMS_FOLDER = "mesmer_k2_arms"
OUT_ROOT: Path = mk.mesmer_paths.RESULTS_ROOT / ARMS_FOLDER
TABLES: Path = paths.REPO_ROOT / "results" / ARMS_FOLDER
REFERENCE = "A1"
N_SURROGATES = 200
VETO_Z = 2.0  # provisional: one-sided, about 2.3 % per test under pure noise
GROUPS: tuple[str, ...] = ("all", "ramp_up", "recovery", "stabilization")
FAMILIES: dict[str, str] = {
    "esm-flat10": "flat10", "esm-flat10-zec": "flat10", "esm-flat10-cdr": "flat10",
    "esm-1pct-brch-750PgC": "ZECMIP", "esm-1pct-brch-1000PgC": "ZECMIP", "esm-1pct-brch-2000PgC": "ZECMIP",
    "1pctCO2-cdr": "1pctCO2-cdr", "ssp534-over": "ssp534-over", "esm-ssp534-over": "ssp534-over",
    "ssp119": "ssp119", CONTROL_SCENARIO: "ssp245 (control)",
}
# Scored runs that are not Stage 1 runs: their chains back to preindustrial.
EXTRA_SPECS: dict[str, inputs.RunSpec] = {
    **{f"{esm}|{CONTROL_SCENARIO}": inputs.RunSpec(esm, CONTROL_SCENARIO, inputs.SSP, "i1p1f1",
                                                   (inputs.Piece("historical", "i1p1f1"),)) for esm in mk.ESMS},
    "MPI-ESM1-2-LR|esm-ssp534-over": inputs.RunSpec("MPI-ESM1-2-LR", "esm-ssp534-over", inputs.SSP, "i1p1f1",
                                                    (inputs.Piece("esm-hist", "i1p1f1"),)),
}
UNSCORED: tuple[str, ...] = ("historical", "esm-hist")


@dataclass(frozen=True)
class Arm:
    """One training-set arm: the pool pieces added to the default set, and whether the gate is off."""

    name: str
    label: str
    added: tuple[str, ...]
    gate_off: bool = False

    @property
    def key(self) -> str:
        """Return the folder and table name of the arm."""
        return f"{self.name}-gateoff" if self.gate_off else self.name


ARMS: dict[str, Arm] = {
    "A1": Arm("A1", "default training set", ()),
    "A2": Arm("A2", "+ abrupt runs and 1pctCO2", STEP),
    "A3": Arm("A3", "+ cooling runs", STEP + COOLING),
    "A4": Arm("A4", "all pool data", STEP + COOLING + REST),
}


def get_arm(key: str) -> Arm:
    """Return the arm of a key such as "A3" or "A3-gateoff"."""
    name, _, suffix = key.partition("-")
    arm = ARMS[name]
    return Arm(arm.name, arm.label + ", gate off", arm.added, True) if suffix == "gateoff" else arm


# --- training sets ------------------------------------------------------------------------------------


def cdr_branch_year(data: ef.ESMData, run: ef.Run, variable: str) -> int:
    """Return the first year of the 1pctCO2-cdr piece of the CO2 composite (read from the MESMER-O files)."""
    variant = hy.piece_variant(data.model, ef.CDR_TEST, ef.CDR_TEST, run.variant)
    piece = ef._piece(data.model, ef.CDR_TEST, variant, variable)
    if piece is None:
        raise FileNotFoundError(f"No {ef.CDR_TEST} piece for {data.model} {variable}.")
    return int(piece[0].year[0])


def from_year(run: ef.Run, first: int) -> ef.Run:
    """Return a copy of a run that weighs 1 from `first` on and 0 before; G~ stays that of the whole series."""
    return ef.with_weight(run, (run.years >= first).astype(float))


def pool_piece(data: ef.ESMData, name: str, variable: str,
               branch: Callable[[ef.ESMData, ef.Run, str], int] = cdr_branch_year) -> ef.Run | None:
    """Return one added training piece of the pool with its fit weights, or None when the ESM lacks it."""
    if name.startswith("abrupt"):
        return data.idealized.get(name)
    if name in ef.EXTRA_SSPS:
        run = next((r for r in data.extra_ssps if r.name == name), None)
        return None if run is None else from_year(run, ef.HISTORICAL_LAST_YEAR + 1)
    run = data.tests.get(name)
    if run is None:
        return None
    if name == "1pctCO2":
        return ef.with_weight(run, np.ones(len(run.years)))
    if name == ef.CDR_TEST:
        return from_year(run, branch(data, run, variable))
    return ef.overshoot_piece(run)  # ssp534-over from 2040, ssp119 and ssp245 from 2015 (their MESMER-O scored years)


def leave_out(scored: str) -> set[str]:
    """Return the pool pieces that the fit scored on one scenario must not see."""
    return {scored, *LEAVE_OUT_EXTRA.get(scored, ())}


def training_runs(data: ef.ESMData, arm: Arm, scored: str, variable: str,
                  piece: Callable[..., ef.Run | None] = pool_piece) -> tuple[list[ef.Run], list[str]]:
    """Return the training runs of one arm for one scored scenario, and the added pieces the ESM lacks."""
    runs, reason = ef.training_set(data, ef.EMULATOR_SET, scored if scored in ef.OVERSHOOT_RUNS else None)
    if runs is None:
        raise ValueError(f"{data.model} {variable}: {reason}")
    held = leave_out(scored)
    runs = [r for r in runs if r.name not in held]
    names, missing = {r.name for r in runs}, []
    for name in arm.added:
        if name in names or name in held:
            continue
        run = piece(data, name, variable)
        if run is None:
            missing.append(name)
        else:
            runs.append(run)
            names.add(name)
    return runs, missing


def stored_gate(esm: str, variable: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the gate "all" of the stored MESMER-O emulator fits (cells,) and their cell labels; it must not vary."""
    with xr.open_dataset(mk.fits_path(esm, variable)) as fits:
        index = sorted(set(fits["lookup_fit"].values[fits["lookup_gate"].values == GATE_ON].tolist()))
        gates = fits["gated"].values[index].astype(bool)
        labels = fits["region"].values.astype(str)
    if not (gates == gates[0]).all():
        raise ValueError(f"The stored gate 'all' of {esm} {variable} differs between fits.")
    return gates[0], labels


# --- forced responses ---------------------------------------------------------------------------------


def run_spec(esm: str, scenario: str) -> inputs.RunSpec:
    """Return the chain of one scored run: the Stage 1 run, or one of EXTRA_SPECS."""
    key = f"{esm}|{scenario}"
    return EXTRA_SPECS[key] if key in EXTRA_SPECS else inputs.find_run(esm, scenario)


def scored_scenarios(table: pd.DataFrame, esm: str) -> list[str]:
    """Return the scored scenarios of one ESM: its Stage 2 scenarios and the control ssp245."""
    return [*gmt_view.scenario_names(table, esm), CONTROL_SCENARIO]


def driver(table: pd.DataFrame, roots: DataRoots, esm: str, scenario: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (years, smoothed GMT) of one scored run, cut at the last year of the spec.

    Stage 2 scenarios take the driver table. ssp245 is not in it and takes the
    same recipe: LOWESS (21 years) of the global mean tas of its chain.
    """
    if scenario == CONTROL_SCENARIO:
        run = inputs.load_run(roots, run_spec(esm, scenario), "tas", with_aod=False)
        years, gmt = run.years, hy.lowess(run.G, ef.WINDOW)
    else:
        years, gmt = gmt_view.series(table, esm, scenario, mk.MEASURE)
    keep = years <= kit.load_spec()["years"]["last"]
    return np.asarray(years)[keep], np.asarray(gmt, float)[keep]


def regional_means(field: np.ndarray, mask: xr.Dataset) -> np.ndarray:
    """Return the kit region means (year, region) of a (year, cells) field on the lat-major mask grid."""
    shape = (field.shape[0], mask.sizes["lat"], mask.sizes["lon"])
    return kit.load_postprocess().region_mean(field.reshape(shape), mask["weights"].values)


def arm_dir(arm: Arm, esm: str, variable: str, root: Path = OUT_ROOT) -> Path:
    """Return the output folder of one arm, ESM and variable."""
    folder = root / arm.key / esm
    return folder if variable == "tas" else folder / variable


def no_huge_pages() -> None:
    """Turn transparent huge pages off for this process (MESMER-O: memory compaction stalls the fits)."""
    if sys.platform.startswith("linux"):
        import ctypes

        try:
            ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)  # PR_SET_THP_DISABLE
        except (OSError, AttributeError):
            pass


def compare_fits(mine: ef.FormFit, stored: ef.FormFit, field: np.ndarray, stored_field: np.ndarray) -> dict:
    """Return the largest differences between a refit and the stored MESMER-O fit."""
    return {"taus_max_abs": float(np.max(np.abs(mine.taus - stored.taus))) if len(mine.taus) else 0.0,
            "coef_max_abs": float(np.nanmax(np.abs(mine.coef - stored.coef))),
            "ps_coef_max_abs": float(np.nanmax(np.abs(mine.ps_coef - stored.ps_coef))),
            "gate_equal": bool(np.array_equal(mine.gated, stored.gated)),
            "forced_max_abs": float(np.max(np.abs(field - stored_field)))}


def memory_attrs(memory_start: str = mk.MEMORY_START) -> dict[str, str]:
    """Return the NetCDF attrs of a memory start (key and note); raise ValueError for an unknown start."""
    if memory_start not in mk.MEMORY_STARTS:
        raise ValueError(f"memory start '{memory_start}' not in {mk.MEMORY_STARTS}")
    return {"memory_start": memory_start, "memory_start_note": mk.MEMORY_START_NOTE[memory_start]}


def forced_field(fit: ef.FormFit, scenario: str, years: np.ndarray, gmt: np.ndarray, n_cells: int,
                 memory_start: str = mk.MEMORY_START) -> np.ndarray:
    """Return the forced response (N, C) of a fit on one scored driver, its memory state started as memory_start."""
    return mk.predict(fit, mk.driver_run(scenario, years, gmt, n_cells), memory_start)


def fit_job(esm: str, variable: str, arm_keys: Sequence[str], root: Path = OUT_ROOT,
            write_grid: bool = True, memory_start: str = mk.MEMORY_START) -> list[dict]:
    """Fit every arm of one ESM and variable, write fits and forced responses; return timing and check rows."""
    memory = memory_attrs(memory_start)
    no_huge_pages()
    started = time.time()
    roots, mask = DataRoots.from_env(), kit.load_mask()
    table = gmt_view.load_master(gmt_view.find_stage2())
    data = ef.load_esm(esm, sd.analysis_variants()[esm], variable, reader=hg.grid_reader(None))
    gate, labels = stored_gate(esm, variable)
    if not np.array_equal(labels, data.abbrevs):
        raise ValueError(f"{esm} {variable}: the cells of the stored fit and of the data differ.")
    lat, lon = mk.cell_grid(labels)
    if not (np.allclose(lat, mask.lat) and np.allclose(lon, mask.lon)):
        raise ValueError("The fit grid is not the grid of the kit mask.")
    load_minutes = (time.time() - started) / 60
    scenarios = scored_scenarios(table, esm)
    drivers = {s: driver(table, roots, esm, s) for s in scenarios}
    rows: list[dict] = []
    for key in arm_keys:
        arm = get_arm(key)
        target = arm_dir(arm, esm, variable, root)
        (target / "regional").mkdir(parents=True, exist_ok=True)
        cells = np.ones_like(gate) if arm.gate_off else gate
        cache: dict[tuple[str, ...], int] = {}
        fits, lookup, folds = [], [], []
        for scenario in scenarios:
            runs, missing = training_runs(data, arm, scenario, variable)
            fold = tuple(r.name for r in runs)
            if fold not in cache:
                t0 = time.time()
                fits.append({mk.FORM: ef.fit_form(mk.FORM, runs, cells)})
                cache[fold] = len(fits) - 1
                folds.append({"arm": arm.key, "esm": esm, "variable": variable, "fit": cache[fold],
                              "training_runs": ",".join(fold), "missing_pieces": ",".join(missing),
                              "train_years": int(sum(len(r.years) for r in runs)),
                              "weighted_years": float(sum(r.weight.sum() if r.weight is not None else len(r.years)
                                                          for r in runs)),
                              "taus": ",".join(f"{t:.2f}" for t in fits[-1][mk.FORM].taus),
                              "gated_cells": int(cells.sum()), "memory_start": memory_start,
                              "fit_seconds": time.time() - t0})
            index = cache[fold]
            lookup.append({"gate": GATE_OFF if arm.gate_off else GATE_ON, "set": arm.key, "test": scenario,
                           "fit": index})
            fit = fits[index][mk.FORM]
            years, gmt = drivers[scenario]
            field = forced_field(fit, scenario, years, gmt, len(cells), memory_start)
            if not np.isfinite(field).all():
                raise ValueError(f"Missing values in the forced response of {arm.key} {esm} {scenario} {variable}.")
            attrs = {"arm": arm.key, "esm": esm, "scenario": scenario, "variable": variable, "fit_index": index,
                     "training_runs": ",".join(fold), "units": mk.UNITS[variable], **memory}
            regional = regional_means(field, mask)
            xr.Dataset({variable: (("year", "region"), regional)},
                       coords={"year": years, "region": mask["region"].values}, attrs=attrs
                       ).to_netcdf(target / "regional" / f"{scenario}.nc")
            if write_grid:
                (target / "forced").mkdir(exist_ok=True)
                grid = field.reshape(len(years), len(lat), len(lon)).astype(np.float32)
                xr.Dataset({variable: (("year", "lat", "lon"), grid), "gmt": ("year", gmt)},
                           coords={"year": years, "lat": lat, "lon": lon}, attrs=attrs
                           ).to_netcdf(target / "forced" / f"{scenario}.nc",
                                       encoding={variable: {"zlib": True, "complevel": 4}})
            if arm.key == REFERENCE:
                rows.append({"kind": "reproduction", "esm": esm, "variable": variable, "scenario": scenario,
                             "memory_start": memory_start,
                             **reproduce(esm, variable, scenario, fit, field, years, gmt, memory_start)})
        fits_ds = ef.fits_dataset(fits, pd.DataFrame(lookup), labels)
        fits_ds.attrs["memory_start"] = memory_start  # the fit does not depend on it; it marks the forced responses beside it
        fits_ds.to_netcdf(
            target / "fits.nc", encoding={k: {"zlib": True} for k in ("taus", "coef", "extra", "extra_low", "extra_high")})
        pd.DataFrame(folds).to_csv(target / "folds.csv", index=False)
        rows += [{"kind": "fold", **f} for f in folds]
    rows.append({"kind": "job", "esm": esm, "variable": variable, "arms": ",".join(arm_keys),
                 "memory_start": memory_start, "load_minutes": load_minutes, "minutes": (time.time() - started) / 60})
    return rows


def reproduce(esm: str, variable: str, scenario: str, fit: ef.FormFit, field: np.ndarray, years: np.ndarray,
              gmt: np.ndarray, memory_start: str = mk.MEMORY_START) -> dict:
    """Return the differences between the A1 refit of one scored scenario and the stored MESMER-O fit it replaces.

    field must have been predicted with the same memory_start as the stored fit here.
    """
    with xr.open_dataset(mk.fits_path(esm, variable)) as fits:
        index, note = mk.choose_fit(fits, scenario)
        stored = ef.fit_from_dataset(fits, index, mk.FORM)
    stored_field = forced_field(stored, scenario, years, gmt, len(stored.gated), memory_start)
    return {"stored_fit": index, "stored_note": note, **compare_fits(fit, stored, field, stored_field)}


# --- scores -------------------------------------------------------------------------------------------


@dataclass
class PairTruth:
    """The ESM target of one scored pair on the scored years, with its groups, noise floor and control pool."""

    years: np.ndarray            # (N,) driver years
    truth: np.ndarray            # (N, R)
    n_members: np.ndarray        # (N,)
    groups: dict[str, np.ndarray]  # name -> (N,) bool
    floor: dict[str, np.ndarray]   # name -> (R,)
    abbrevs: np.ndarray
    pool: hy.ControlPool


def scored_mask(run: inputs.RunData) -> np.ndarray:
    """Return the scored years of a chain: every year outside the historical pieces (historical, esm-hist)."""
    mask = np.ones(len(run.years), bool)
    for name, start, end in run.segments:
        if name in UNSCORED:
            mask &= ~((run.years >= start) & (run.years <= end))
    return mask


def pair_truth(roots: DataRoots, esm: str, scenario: str, variable: str, years: np.ndarray,
               regions: np.ndarray) -> PairTruth:
    """Return the ESM target of one pair on the driver years that it shares with the forced response."""
    spec = run_spec(esm, scenario)
    run = inputs.load_run(roots, spec, variable, with_aod=False)
    abbrevs = np.array([a for a in run.abbrevs if a in set(regions)])
    cols = [list(run.abbrevs).index(a) for a in abbrevs]
    # idealised runs: the driver counts the model years from 1850
    run_years = run.years - run.years[0] + int(years[0]) if spec.family == inputs.CO2 else run.years
    keep = scored_mask(run) & np.isin(run_years, years)
    regimes = metrics.regimes(run.G, run_years)
    groups = {"all": np.ones(int(keep.sum()), bool), **{k: m[keep] for k, m in regimes.items()}}
    groups = {k: m for k, m in groups.items() if m.sum() >= metrics.MIN_GROUP_YEARS}
    pool = inputs.load_control(roots, spec, variable)
    pool.regional = [r[:, cols] for r in pool.regional]
    n = run.n_T[keep]
    _, floor = metrics.relevance_scales(pool, n, groups)
    return PairTruth(run_years[keep], run.T[keep][:, cols], n, groups, floor, abbrevs, pool)


def read_regional(arm: Arm, esm: str, scenario: str, variable: str, root: Path = OUT_ROOT) -> xr.DataArray:
    """Return the stored regional forced response (year, region) of one arm and pair."""
    with xr.open_dataset(arm_dir(arm, esm, variable, root) / "regional" / f"{scenario}.nc") as ds:
        return ds[variable].load()


def score_draws(err: np.ndarray, noise: np.ndarray, groups: dict[str, np.ndarray], floor: dict[str, np.ndarray]
                ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return per group the observed score (R,) and the score with one more noise draw on the target (S, R).

    err is prediction minus target (N, R), noise (S, N, R). The score is RMSE
    over the noise floor of the group.
    """
    observed, draws = {}, {}
    for name, m in groups.items():
        e = err[m]
        observed[name] = np.sqrt((e ** 2).mean(0)) / floor[name]
        draws[name] = np.sqrt(((e[None] - noise[:, m]) ** 2).mean(1)) / floor[name]
    return observed, draws


def paired_change(obs_a: np.ndarray, obs_ref: np.ndarray, draws_a: np.ndarray, draws_ref: np.ndarray,
                  weights: np.ndarray, z: float = VETO_Z) -> dict:
    """Return the area-weighted change of the score (arm minus reference), its noise sd and the region counts.

    The noise sd is the sd over draws of the same weighted change, so the
    spatial correlation of the control noise is kept. A region counts as worse
    (better) when its own change exceeds z times its own sd.
    """
    w = weights / weights.sum()
    delta = float(w @ (obs_a - obs_ref))
    sd_all = float(((draws_a - draws_ref) @ w).std())
    d_region, sd_region = obs_a - obs_ref, (draws_a - draws_ref).std(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        z_region = np.where(sd_region > 0, d_region / sd_region, 0.0)
    return {"delta": delta, "noise_sd": sd_all, "z": delta / sd_all if sd_all > 0 else 0.0,
            "regions_worse": int((z_region > z).sum()), "regions_better": int((z_region < -z).sum()),
            "score_ref": float(w @ obs_ref), "score_arm": float(w @ obs_a)}


def verdict(delta: float, noise_sd: float, z: float = VETO_Z) -> str:
    """Return the provisional reading of a change: worse or better beyond the noise, or within it."""
    if noise_sd <= 0:
        return "identical" if delta == 0 else ("worse beyond the noise" if delta > 0 else "better beyond the noise")
    if delta > z * noise_sd:
        return "worse beyond the noise"
    return "better beyond the noise" if delta < -z * noise_sd else "within the noise"


def area_weights(abbrevs: np.ndarray, mask: xr.Dataset) -> np.ndarray:
    """Return the area of each region (sum of its kit weights), in the order of abbrevs."""
    area = mask["weights"].sum(("lat", "lon")).to_series()
    return area.reindex(abbrevs).to_numpy(float)


def score_pair(esm: str, scenario: str, variable: str, arm_keys: Sequence[str], comparisons: Sequence[tuple[str, str]],
               root: Path = OUT_ROOT, n_surrogates: int = N_SURROGATES, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the score rows (arm, group, region) and the comparison rows of one pair; every arm sees the same draws."""
    roots, mask = DataRoots.from_env(), kit.load_mask()
    forced = {k: read_regional(get_arm(k), esm, scenario, variable, root) for k in arm_keys}
    first = forced[arm_keys[0]]
    truth = pair_truth(roots, esm, scenario, variable, first["year"].values, first["region"].values.astype(str))
    rng = np.random.default_rng([seed, mk.VARIABLES.index(variable), *esm.encode(), *scenario.encode()])
    noise = ef.target_noise(truth.pool, truth.n_members, 1.0, rng, n_surrogates)
    weights = area_weights(truth.abbrevs, mask)
    obs, draws, score_rows = {}, {}, []
    for k, field in forced.items():
        pred = field.sel(year=truth.years, region=truth.abbrevs).values.astype(float)
        obs[k], draws[k] = score_draws(pred - truth.truth, noise, truth.groups, truth.floor)
        for g, m in truth.groups.items():
            n_eff = float(1.0 / np.mean(1.0 / truth.n_members[m]))
            score_rows.append(pd.DataFrame({"arm": k, "esm": esm, "scenario": scenario, "family": FAMILIES[scenario],
                                            "variable": variable, "group": g, "region": truth.abbrevs,
                                            "n_years": int(m.sum()), "members": n_eff,
                                            "noise_floor": truth.floor[g], "score": obs[k][g]}))
    compare_rows = []
    for k, ref in comparisons:
        if k not in obs or ref not in obs:
            continue
        for g, m in truth.groups.items():
            compare_rows.append({"arm": k, "reference": ref, "esm": esm, "scenario": scenario,
                                 "family": FAMILIES[scenario], "variable": variable, "group": g,
                                 "n_years": int(m.sum()), "members": float(1.0 / np.mean(1.0 / truth.n_members[m])),
                                 **paired_change(obs[k][g], obs[ref][g], draws[k][g], draws[ref][g], weights)})
    return pd.concat(score_rows, ignore_index=True), pd.DataFrame(compare_rows)


def family_table(runs: pd.DataFrame, z: float = VETO_Z) -> pd.DataFrame:
    """Return the comparison per arm, ESM, scenario family, variable and group, with the provisional verdict.

    The family change is the mean of its runs; its noise sd is the mean of
    their sds, as if the runs were fully correlated (they share parent years).
    """
    keys = ["arm", "reference", "esm", "family", "variable", "group"]
    out = runs.groupby(keys, sort=False).agg(
        delta=("delta", "mean"), noise_sd=("noise_sd", "mean"), runs=("scenario", ",".join),
        members=("members", lambda m: ",".join(f"{x:.0f}" for x in m)), n_runs=("scenario", "size"),
        regions_worse=("regions_worse", "sum"), regions_better=("regions_better", "sum"),
        score_ref=("score_ref", "mean"), score_arm=("score_arm", "mean")).reset_index()
    out["z"] = np.where(out["noise_sd"] > 0, out["delta"] / out["noise_sd"].where(out["noise_sd"] > 0), 0.0)
    out["verdict"] = [verdict(d, s, z) for d, s in zip(out["delta"], out["noise_sd"])]
    out["rule"] = f"provisional: change > {z:g} noise sd"
    return out


def veto_table(families: pd.DataFrame) -> pd.DataFrame:
    """Return per arm (and per arm and ESM) whether any family is worse beyond the noise over all scored years."""
    all_years = families[families["group"] == "all"].copy()
    all_years["worse"] = all_years["verdict"] == "worse beyond the noise"
    all_years["better"] = all_years["verdict"] == "better beyond the noise"

    rows = []
    for keys in (["arm", "reference"], ["arm", "reference", "esm"]):
        for values, d in all_years.groupby(keys, sort=False):
            worse = d[d["worse"]]
            rows.append({**dict(zip(keys, values)), "cells": len(d), "worse": int(d["worse"].sum()),
                         "better": int(d["better"].sum()), "vetoed": bool(d["worse"].any()),
                         "worse_cells": "; ".join(f"{e} {f} {v}" for e, f, v in
                                                  worse[["esm", "family", "variable"]].itertuples(index=False))})
    return pd.DataFrame(rows).fillna({"esm": "all ESMs"})


def arm_runs_table(root: Path = OUT_ROOT) -> pd.DataFrame:
    """Return every fold of every arm (training runs per fit and the scenarios it emulates) from the stored files."""
    rows = []
    for folds_file in sorted(root.glob("*/*/folds.csv")) + sorted(root.glob("*/*/pr/folds.csv")):
        folds = pd.read_csv(folds_file, keep_default_na=False)
        with xr.open_dataset(folds_file.parent / "fits.nc") as fits:
            tests = pd.DataFrame({"fit": fits["lookup_fit"].values, "test": fits["lookup_test"].values.astype(str)})
        scored = tests.groupby("fit")["test"].agg(",".join)
        rows.append(folds.assign(scored=folds["fit"].map(scored)))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def score_all(root: Path = OUT_ROOT, out: Path = TABLES, n_jobs: int = 8) -> pd.DataFrame:
    """Score every arm found below root on every pair, and write the score, comparison, family and veto tables."""
    keys = sorted({p.name for p in root.iterdir() if p.is_dir() and p.name.split("-")[0] in ARMS})
    comparisons = [(k, REFERENCE) for k in keys if k != REFERENCE]
    comparisons += [(k, k.split("-")[0]) for k in keys if k.endswith("-gateoff") and k.split("-")[0] != REFERENCE]
    table = gmt_view.load_master(gmt_view.find_stage2())
    jobs = [(esm, s, v, keys, comparisons, root) for esm in mk.ESMS for s in scored_scenarios(table, esm)
            for v in mk.VARIABLES]
    with ProcessPoolExecutor(max_workers=n_jobs, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(_score_star, jobs))
    out.mkdir(parents=True, exist_ok=True)
    scores = pd.concat([r[0] for r in results], ignore_index=True)
    runs = pd.concat([r[1] for r in results], ignore_index=True)
    families = family_table(runs)
    scores.to_csv(out / "scores.csv.gz", index=False, float_format="%.5g")
    runs.assign(verdict=[verdict(d, s) for d, s in zip(runs["delta"], runs["noise_sd"])]).to_csv(
        out / "compare_runs.csv", index=False, float_format="%.5g")
    families.to_csv(out / "compare_families.csv", index=False, float_format="%.5g")
    veto_table(families).to_csv(out / "veto.csv", index=False)
    arm_runs_table(root).to_csv(out / "arms.csv", index=False)
    return families


def _score_star(job: tuple) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Unpack one score job (for the process pool)."""
    return score_pair(*job)


def _fit_star(job: tuple) -> list[dict]:
    """Unpack one fit job (for the process pool)."""
    return fit_job(*job)


def fit_all(arm_keys: Sequence[str], esms: Sequence[str] = mk.ESMS, variables: Sequence[str] = mk.VARIABLES,
            n_jobs: int = 10, threads: int = 2, root: Path = OUT_ROOT, write_grid: bool = True,
            memory_start: str = mk.MEMORY_START) -> pd.DataFrame:
    """Run fit_job for every ESM and variable in parallel processes; append the rows to the job log."""
    memory_attrs(memory_start)  # fail before the workers load data
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(threads)  # read by the spawned workers when they load numpy
    jobs = [(esm, v, tuple(arm_keys), root, write_grid, memory_start) for esm in esms for v in variables]
    with ProcessPoolExecutor(max_workers=min(n_jobs, len(jobs)), mp_context=get_context("spawn")) as pool:
        rows = [r for rs in pool.map(_fit_star, jobs) for r in rs]
    return log_rows(rows, root)


def log_rows(rows: list[dict], root: Path = OUT_ROOT) -> pd.DataFrame:
    """Append job rows to root/jobs.csv and the reproduction rows to the reproduction table; return the rows."""
    frame = pd.DataFrame(rows)
    root.mkdir(parents=True, exist_ok=True)
    log = root / "jobs.csv"
    pd.concat([pd.read_csv(log), frame], ignore_index=True).to_csv(log, index=False) if log.exists() \
        else frame.to_csv(log, index=False)
    repro = frame[frame["kind"] == "reproduction"] if "kind" in frame else frame.iloc[:0]
    if len(repro):
        TABLES.mkdir(parents=True, exist_ok=True)
        path = TABLES / "reproduction.csv"
        old = pd.read_csv(path) if path.exists() else repro.iloc[:0]
        key = ["esm", "variable", "scenario"]
        old = old[~old.set_index(key).index.isin(repro.set_index(key).index)]
        pd.concat([old, repro], ignore_index=True).dropna(axis=1, how="all").to_csv(path, index=False)
    return frame


def build_parser() -> argparse.ArgumentParser:
    """Return the command line parser (steps fit, fit-all, score)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    one = steps.add_parser("fit", help="fit the arms of one ESM and variable")
    one.add_argument("--esm", required=True, choices=mk.ESMS)
    one.add_argument("--variable", required=True, choices=mk.VARIABLES)
    every = steps.add_parser("fit-all", help="fit the arms of every ESM and variable in parallel")
    every.add_argument("-j", "--jobs", type=int, default=10)
    every.add_argument("--threads", type=int, default=2, help="BLAS threads per process")
    for p in (one, every):
        p.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
        p.add_argument("--gate-off", action="store_true", help="the arms with memory terms in every cell")
        p.add_argument("--no-grid", action="store_true", help="write the regional forced response only")
        p.add_argument("--memory-start", default=mk.MEMORY_START, choices=mk.MEMORY_STARTS,
                       help="memory state of the prediction at the start of the run")
    score = steps.add_parser("score", help="score every arm on disk and write the tables")
    score.add_argument("-j", "--jobs", type=int, default=8)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    args = build_parser().parse_args(argv)
    if args.step == "score":
        result = score_all(n_jobs=args.jobs)
        result = result[result["group"] == "all"]
    else:
        keys = [f"{a}-gateoff" if args.gate_off else a for a in args.arms]
        if args.step == "fit":
            result = log_rows(fit_job(args.esm, args.variable, keys, write_grid=not args.no_grid,
                                      memory_start=args.memory_start))
        else:
            result = fit_all(keys, n_jobs=args.jobs, threads=args.threads, write_grid=not args.no_grid,
                             memory_start=args.memory_start)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 80,
                           "display.float_format", "{:.3g}".format):
        print(result.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
