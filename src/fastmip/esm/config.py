"""Scope, ESGF nodes and processing constants of the FASTMIP Phase 3 ESM pipeline."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from fastmip.paths import load_local_env

load_local_env()

# The data lives in two trees, possibly on two filesystems. Set them with the environment
# variables RAW_ROOT and PROCESSED_ROOT, in the shell or in the local .env file (see .env.example).
DEFAULT_RAW_ROOT = Path("data/raw")
DEFAULT_PROCESSED_ROOT = Path("data/processed")
RAW_ROOT_VAR = "RAW_ROOT"
PROCESSED_ROOT_VAR = "PROCESSED_ROOT"
# Read-only cmip6-ng archive (Brunner et al. 2020): reference for validation and for runs not on ESGF.
DEFAULT_CMIP6NG_ROOT = Path("data/cmip6-ng")
CMIP6NG_ROOT_VAR = "CMIP6NG_ROOT"
CMIP6NG_ROOT = Path(os.environ.get(CMIP6NG_ROOT_VAR) or DEFAULT_CMIP6NG_ROOT)


@dataclass(frozen=True)
class DataRoots:
    """The raw tree and the processed tree. Every data path of the pipeline lies below one of them."""

    raw: Path
    processed: Path

    @classmethod
    def from_env(cls, raw: str | Path | None = None, processed: str | Path | None = None) -> DataRoots:
        """Return the roots: an explicit argument wins, then RAW_ROOT or PROCESSED_ROOT, then the default."""
        return cls(
            Path(raw or os.environ.get(RAW_ROOT_VAR) or DEFAULT_RAW_ROOT),
            Path(processed or os.environ.get(PROCESSED_ROOT_VAR) or DEFAULT_PROCESSED_ROOT),
        )

    @classmethod
    def under(cls, base: str | Path) -> DataRoots:
        """Return roots base/raw and base/processed (one directory, for tests and local trials)."""
        return cls(Path(base) / "raw", Path(base) / "processed")

MODELS: tuple[str, ...] = ("ACCESS-ESM1-5", "CanESM5", "MPI-ESM1-2-LR")


@dataclass(frozen=True)
class Scope:
    """One block of the data request: experiments times variables."""

    experiments: tuple[str, ...]
    variables: tuple[str, ...]


OVERSHOOT = "ssp534-over"
OVERSHOOT_FILL = "ssp585"
# ssp534-over branches from ssp585 in 2040 in some models; ssp585 fills the gap.
OVERSHOOT_FILL_YEARS: tuple[int, int] = (2015, 2039)

SCOPES: dict[str, Scope] = {
    # ZECMIP runs are under activity_id=C4MIP on ESGF; the search uses experiment_id.
    "zecmip": Scope(
        experiments=("esm-1pct-brch-1000PgC", "esm-1pct-brch-750PgC", "esm-1pct-brch-2000PgC",
                     "1pctCO2", "piControl",
                     # Emission-driven parent and control of the branches (decision 2026-09-30).
                     "esm-1pctCO2", "esm-piControl"),
        variables=("tas", "pr"),
    ),
    "aod": Scope(experiments=("historical", "ssp119", OVERSHOOT), variables=("od550aer",)),
}

TABLES: dict[str, str] = {"tas": "Amon", "pr": "Amon", "od550aer": "AERmon"}
GRID_PREFERENCE: tuple[str, ...] = ("gn", "gr", "gr1")


@dataclass(frozen=True)
class IndexNode:
    """One ESGF search endpoint and the options it accepts."""

    url: str
    supports_fields: bool = True
    timeout: float = 180.0


# Results from all reachable nodes merge. IPSL (esgf-node.ipsl.upmc.fr) returned
# HTTP 500 on 2026-09-30; LLNL redirects to the ORNL bridge, which rejects `fields`.
INDEX_NODES: tuple[IndexNode, ...] = (
    IndexNode("https://esgf-data.dkrz.de/esg-search/search"),
    IndexNode("https://esgf.ceda.ac.uk/esg-search/search"),
    IndexNode("https://esgf-node.ornl.gov/esgf-1-5-bridge", supports_fields=False, timeout=600.0),
)

MAX_DOWNLOAD_GB = 50.0

# Runs left out of every step: (model, experiment, member) -> reason.
EXCLUDED_RUNS: dict[tuple[str, str, str], str] = {
    ("MPI-ESM1-2-LR", "historical", "r1i2000p1f1"): "single member with its own variant; left out (decision 2026-09-30)",
}


def is_excluded(model: str, experiment: str, member: str) -> bool:
    """Return True if the run is in EXCLUDED_RUNS."""
    return (model, experiment, member) in EXCLUDED_RUNS


# Raw files that ESGF serves but processing skips: they repeat months of other files of the same run.
# The repeated months were bit-identical when checked (2026-11-09), so the choice changes no result.
REDUNDANT_FILES: frozenset[str] = frozenset({
    *(f"{var}_Amon_GISS-E2-1-G-CC_esm-1pct-brch-1000PgC_r1i1p1f1_gn_{span}.nc"
      for var in ("tas", "pr") for span in ("192001-196912", "197001-201912")),
    "pr_Amon_NorESM2-LM_ssp585_r1i1p1f1_gn_204001-205012.nc",
    *(f"{var}_Amon_NorESM2-LM_esm-ssp534-over_r{r}i1p1f2_gn_225001-225012.nc"
      for var in ("tas", "pr") for r in (1, 2, 3)),
})


# Variables that also get anomaly files in processed/ESM_anom.
ANOMALY_VARIABLES: tuple[str, ...] = ("tas",)
REFERENCE_PERIOD: tuple[int, int] = (1850, 1900)
HISTORICAL = "historical"
ESM_HISTORICAL = "esm-hist"
CONTROL = "piControl"
ESM_CONTROL = "esm-piControl"
CONTROLS: tuple[str, ...] = (CONTROL, ESM_CONTROL)
# Written one file per member, never averaged: realizations are unrelated segments.
PER_MEMBER_SCENARIOS: tuple[str, ...] = CONTROLS
IDEALIZED_RE = re.compile(r"^(abrupt-|1pctCO2|esm-1pctCO2|esm-1pct-brch-|esm-flat10)")
# DAMIP single-forcing runs: hist-X takes its own 1850-1900 mean, ssp245-X that of its hist-X parent.
DAMIP_HIST_RE = re.compile(r"^hist-(aer|GHG|nat|sol|volc|totalO3|stratO3|CO2)$")
DAMIP_SCENARIO_RE = re.compile(r"^ssp245-(aer|GHG|nat|sol|volc|totalO3|stratO3|CO2|cov-\w+)$")


def damip_parent(scenario: str) -> str | None:
    """Return the hist-X run that gives the anomaly baseline of a DAMIP run (itself for hist-X), else None."""
    if DAMIP_HIST_RE.match(scenario):
        return scenario
    if DAMIP_SCENARIO_RE.match(scenario):
        return "hist-" + scenario.split("-", 1)[1]
    return None


# Emission-driven idealized runs take esm-piControl as baseline, the others piControl.
EMISSION_DRIVEN_RE = re.compile(r"^esm-")


def control_for(scenario: str) -> str:
    """Return the control experiment whose mean is the anomaly baseline of an idealized run."""
    return ESM_CONTROL if EMISSION_DRIVEN_RE.match(scenario) else CONTROL


def historical_for(scenario: str) -> str | None:
    """Return the historical run that gives the 1850-1900 baseline of a scenario, else None."""
    if scenario == HISTORICAL or scenario.startswith("ssp"):
        return HISTORICAL
    if scenario == ESM_HISTORICAL or scenario.startswith("esm-ssp"):
        return ESM_HISTORICAL
    return None


@dataclass(frozen=True)
class ControlSource:
    """The control of another model version, for a flat10-MIP model without a control of its own."""

    model: str
    variant: str


# Decisions 2026-11-09. The anomaly shifts by the mean-state difference of the versions.
CONTROL_SOURCES: dict[str, ControlSource] = {
    "GISS-E2-1-obio12": ControlSource("GISS-E2-1-G-CC", "i1p1f1"),
}


@dataclass(frozen=True)
class EarlyBaseline:
    """The first years of a run of the model itself, for a flat10-MIP model without a control of its version."""

    experiment: str
    years: int


# Decision 2026-11-09: the UKESM1-0-LL control lies 0.58 K below the first decade of UKESM1.2 esm-flat10.
EARLY_BASELINES: dict[str, EarlyBaseline] = {
    "UKESM1-2": EarlyBaseline("esm-flat10", 10),
}

REMAP_METHODS: tuple[str, ...] = ("remapcon", "remapcon2", "remapbil")
ANNUAL_METHODS: tuple[str, ...] = ("yearmonmean", "yearmean")
# Chosen by `validate` against the cmip6-ng files of the same runs.
DEFAULT_REMAP = "remapcon2"
DEFAULT_ANNUAL = "yearmonmean"

# Fallback only; prefer --grid-ref, which copies the grid of an existing g025 file.
DEFAULT_G025 = """gridtype = lonlat
xsize    = 144
ysize    = 72
xfirst   = 1.25
xinc     = 2.5
yfirst   = -88.75
yinc     = 2.5
"""

ESGF_ARCHIVE = "ESGF"
CMIP6NG_ARCHIVE = "cmip6-ng"
FLAT10_ARCHIVE = "flat10-MIP"
CITATIONS: dict[str, str] = {
    ESGF_ARCHIVE: (
        "Eyring V. et al. (2016). Overview of the Coupled Model Intercomparison Project Phase 6 "
        "(CMIP6) experimental design and organization. GMD 9, 1937-1958. "
        "DOI: 10.5194/gmd-9-1937-2016. Cite each model dataset as in its further_info_url."
    ),
    CMIP6NG_ARCHIVE: (
        "Brunner L., M. Hauser, R. Lorenz, and U. Beyerle (2020). The ETH Zurich CMIP6 "
        "next generation archive: technical documentation. DOI: 10.5281/zenodo.3734128."
    ),
    FLAT10_ARCHIVE: (
        "Sanderson B. M. et al. (2025). flat10MIP: an emissions-driven experiment to diagnose the climate "
        "response to positive, zero and negative CO2 emissions. GMD 18, 5699-5724. DOI: 10.5194/gmd-18-5699-2025."
    ),
}
