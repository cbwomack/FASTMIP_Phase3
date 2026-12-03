"""Reader of emulator statistics files and of the ESM truth, on one year and region axis (analysis step A0).

Any folder in the submission layout of the kit (`<model>/<var>/<scenario>_ESM/...`) is an emulator:
a real submission, our own MESMER draft, a training-set arm, or the idealized anchors written by
`fastmip.stage2.anchors`. Only the regional `quantiles-by-ESM` file is read. Quantiles and std are
optional, so a file with the mean alone (the anchors) passes the same reader.

The ESM truth (`fastmip.stage2.truth`) sits in its own tree and has the same (esm, year, region) layout.
`align` puts one emulator and the truth of one ESM on their common years and regions.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import xarray as xr

from fastmip import kit

STAGE_ESM = "ESM"
LEVEL = "regional"
PRODUCT = "quantiles-by-ESM"
BAND: tuple[float, float] = (0.05, 0.95)
TRUTH_FOLDER = "stage2_truth"
TRUTH_MODEL = "ESM-truth"
# Regime codes of the truth files (0: not in a regime or not scored).
REGIME_CODES: dict[str, int] = {"ramp_up": 1, "recovery": 2, "stabilization": 3}


@dataclass(frozen=True)
class Emulator:
    """One emulator: a model folder in the submission layout.

    in_sample marks the idealized anchors, which are fitted on the scored ESM run itself.
    """

    name: str
    folder: Path
    label: str = ""
    in_sample: bool = False

    @property
    def display(self) -> str:
        """Return the label, or the folder name without one."""
        return self.label or self.name


def statistics_path(emulator: Emulator, variable: str, scenario: str, stage: str = STAGE_ESM,
                    level: str = LEVEL, product: str = PRODUCT) -> Path:
    """Return the path of one statistics file, as the spec names it."""
    model = emulator.folder.name
    return emulator.folder / variable / f"{scenario}_{stage}" / f"{variable}_{scenario}_{model}_{level}_{product}.nc"


def available(emulator: Emulator, stage: str = STAGE_ESM) -> list[tuple[str, str]]:
    """Return the (variable, scenario) pairs for which the emulator has a regional statistics file."""
    pairs = []
    for folder in sorted(emulator.folder.glob(f"*/*_{stage}")):
        variable, scenario = folder.parent.name, folder.name[: -len(stage) - 1]
        if statistics_path(emulator, variable, scenario, stage).exists():
            pairs.append((variable, scenario))
    return pairs


def load_regional(emulator: Emulator, variable: str, scenario: str, stage: str = STAGE_ESM) -> xr.Dataset | None:
    """Return the regional statistics of one scenario and variable, or None without a file.

    The result holds `mean` (esm, year, region) and, where the file has them, `std` (esm, year, region),
    `quantiles` (quantile, esm, year, region) and the coordinate `n_realisations` (esm). Attributes of the
    file and of the variable are kept.
    """
    path = statistics_path(emulator, variable, scenario, stage)
    if not path.exists():
        return None
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    order = ("esm", "year", "region")
    out = xr.Dataset({"mean": ds[f"{variable}_mean"].transpose(*order)}, attrs=dict(ds.attrs))
    if f"{variable}_std" in ds:
        out["std"] = ds[f"{variable}_std"].transpose(*order)
    if variable in ds and "quantile" in ds[variable].dims:
        out["quantiles"] = ds[variable].transpose("quantile", *order)
        out.attrs["variable_attrs"] = str(dict(ds[variable].attrs))
    if "n_realisations" in ds.variables and ds["n_realisations"].dims == ("esm",):
        out = out.assign_coords(n_realisations=ds["n_realisations"].astype(int))
    out = out.assign_coords(year=out["year"].values.astype(int), region=out["region"].values.astype(str),
                            esm=out["esm"].values.astype(str))
    out.attrs |= {"source_file": str(path), "emulator_name": emulator.name}
    return out


def realisations_for(ds: xr.Dataset, esm: str) -> int:
    """Return the realisation count of one ESM: the coordinate n_realisations(esm), else the global attribute (1 without)."""
    if "n_realisations" in ds.coords and "esm" in ds["n_realisations"].dims:
        return int(ds["n_realisations"].sel(esm=esm))
    return int(ds.attrs.get("n_realisations", 1))


def truth_path(root: Path, variable: str, scenario: str) -> Path:
    """Return the ESM truth file of one scenario and variable below the truth root."""
    return root / variable / f"{variable}_{scenario}_{TRUTH_MODEL}_{LEVEL}.nc"


def load_truth(root: Path, variable: str, scenario: str) -> xr.Dataset | None:
    """Return the ESM truth of one scenario and variable, or None without a file."""
    path = truth_path(root, variable, scenario)
    if not path.exists():
        return None
    with xr.open_dataset(path) as ds:
        out = ds.load()
    return out.assign_coords(region=out["region"].values.astype(str), esm=out["esm"].values.astype(str))


def truth_scenarios(root: Path) -> list[tuple[str, str]]:
    """Return the (variable, scenario) pairs that have a truth file."""
    pairs = []
    for path in sorted(root.glob(f"*/*_{TRUTH_MODEL}_{LEVEL}.nc")):
        variable = path.parent.name
        pairs.append((variable, path.name[len(variable) + 1: -len(f"_{TRUTH_MODEL}_{LEVEL}.nc")]))
    return pairs


def last_driver_year(scenario: str, esm: str, stage: str = STAGE_ESM) -> int | None:
    """Return the last driver year of one ESM and scenario from the kit spec, or None when the spec has none."""
    table = kit.load_spec().get("last_driver_year", {}).get(stage, {})
    year = table.get(scenario, {}).get(esm)
    return int(year) if year is not None else None


@dataclass(frozen=True)
class Aligned:
    """One emulator and the truth of one ESM, scenario and variable on common years and regions.

    truth and mean are (year, region) in the units of the spec. low and high are the band quantiles
    (None for an emulator without quantiles). members holds the ESM member values (member, year, region),
    NaN where a member has no value; for truth files without members, the single-member years only (the
    ensemble mean is the member).
    """

    esm: str
    scenario: str
    variable: str
    years: np.ndarray
    regions: np.ndarray
    truth: np.ndarray
    mean: np.ndarray
    n_members: np.ndarray
    scored: np.ndarray
    regime: np.ndarray
    control_sd: np.ndarray
    low: np.ndarray | None = None
    high: np.ndarray | None = None
    std: np.ndarray | None = None
    members: np.ndarray | None = None

    def subset(self, years: np.ndarray) -> Aligned:
        """Return the same pair on the given years (a subset of its own)."""
        keep = np.isin(self.years, years)
        cut = lambda x: None if x is None else x[..., keep, :] if x.ndim == 3 else x[keep]
        return replace(self, years=self.years[keep], truth=self.truth[keep], mean=self.mean[keep],
                       n_members=self.n_members[keep], scored=self.scored[keep], regime=self.regime[keep],
                       low=cut(self.low), high=cut(self.high), std=cut(self.std), members=cut(self.members))


def _quantile(quantiles: xr.DataArray, q: float) -> xr.DataArray:
    """Return one quantile; the coordinate is float, so match within a tolerance."""
    values = quantiles["quantile"].values
    i = int(np.argmin(np.abs(values - q)))
    if abs(values[i] - q) > 1e-6:
        raise KeyError(f"Quantile {q} not in the file (has {values.tolist()}).")
    return quantiles.isel(quantile=i)


def align(truth: xr.Dataset, emulator: xr.Dataset, esm: str, variable: str, scenario: str,
          last_year: int | None = None, band: tuple[float, float] = BAND) -> Aligned | None:
    """Return the emulator and the truth of one ESM on their common years and regions, or None without overlap.

    A year counts when the truth and the emulator mean are finite in every common region and the year
    is not after last_year (the last driver year of the spec; the emulator values are missing after it).
    """
    if esm not in truth["esm"].values or esm not in emulator["esm"].values:
        return None
    t, e = truth.sel(esm=esm), emulator.sel(esm=esm)
    regions = np.array([r for r in t["region"].values if r in set(e["region"].values)])
    years = np.intersect1d(t["year"].values, e["year"].values)
    if last_year is not None:
        years = years[years <= last_year]
    if not len(regions) or not len(years):
        return None
    t, e = t.sel(year=years, region=regions), e.sel(year=years, region=regions)
    truth_v = t[f"{variable}_mean"].transpose("year", "region").values.astype(float)
    mean = e["mean"].transpose("year", "region").values.astype(float)
    keep = np.isfinite(truth_v).all(1) & np.isfinite(mean).all(1)
    if not keep.any():
        return None
    low = high = std = None
    if "quantiles" in e:
        low, high = (_quantile(e["quantiles"], q).transpose("year", "region").values.astype(float)[keep] for q in band)
    if "std" in e:
        std = e["std"].transpose("year", "region").values.astype(float)[keep]
    n = t["n_members"].values[keep].astype(int)
    name = f"{variable}_members"
    if name in t:
        members = t[name].transpose("member", "year", "region").values.astype(float)[:, keep]
        members = members[np.isfinite(members).any(axis=(1, 2))]
    else:  # truth files without members: the ensemble mean of the single-member years
        members = np.where((n == 1)[None, :, None], truth_v[keep][None], np.nan)
    if not np.isfinite(members).any():
        members = None
    return Aligned(esm, scenario, variable, years[keep], regions, truth_v[keep], mean[keep], n,
                   t["scored"].values[keep].astype(bool), t["regime"].values[keep].astype(int),
                   t["control_sd"].values.astype(float), low, high, std, members)
