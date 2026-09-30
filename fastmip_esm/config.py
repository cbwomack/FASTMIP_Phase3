"""Scope, ESGF nodes and processing constants of the FASTMIP Phase 3 ESM pipeline."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DATA_ROOT = Path("/home/cwomack/data")
CMIP6NG_ROOT = Path("/net/ch4/data/cmip6-Next_Generation")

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


# Variables that also get anomaly files in processed/ESM_anom.
ANOMALY_VARIABLES: tuple[str, ...] = ("tas",)
REFERENCE_PERIOD: tuple[int, int] = (1850, 1900)
HISTORICAL = "historical"
CONTROL = "piControl"
ESM_CONTROL = "esm-piControl"
CONTROLS: tuple[str, ...] = (CONTROL, ESM_CONTROL)
# Written one file per member, never averaged: realizations are unrelated segments.
PER_MEMBER_SCENARIOS: tuple[str, ...] = CONTROLS
IDEALIZED_RE = re.compile(r"^(abrupt-|1pctCO2|esm-1pctCO2|esm-1pct-brch-|esm-flat10)")
# Emission-driven idealized runs take esm-piControl as baseline, the others piControl.
EMISSION_DRIVEN_RE = re.compile(r"^esm-")


def control_for(scenario: str) -> str:
    """Return the control experiment whose mean is the anomaly baseline of an idealized run."""
    return ESM_CONTROL if EMISSION_DRIVEN_RE.match(scenario) else CONTROL

REMAP_METHODS: tuple[str, ...] = ("remapcon", "remapcon2", "remapbil")
ANNUAL_METHODS: tuple[str, ...] = ("yearmonmean", "yearmean")
# Chosen by `validate` against cmip6-ng; see PROGRESS.md.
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
}
