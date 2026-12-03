"""Interactive view of the Stage 2 ESM input and the Stage 3 FaIR GSAT input of FASTMIP Phase 3.

Both stages read their tables from the shared FASTMIP Phase 3 folder (Stage 3 also from PROCESSED_ROOT, see
find_stage3). Stage 2 shows the smoothed ensemble-mean series of each ESM run; the master table (find_master)
has the same layout and also works. Stage 3 reads only the forced FaIR table and shows the mean and the
2.5-97.5% range over its members.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from fastmip.esm.config import DataRoots
from fastmip.paths import load_local_env

load_local_env()

FOLDER = "fastmip3_gmt"
GLOB = "climate_assessment_ESM_lowess21_v*.csv"
GMT = "Climate Assessment|Surface Temperature (GMT land-only)"
GMST = "Climate Assessment|Surface Temperature (GMST)"
FAIR_GSAT = "Climate Assessment|Surface Temperature (GSAT)"
MEASURES: dict[str, str] = {"GSAT": FAIR_GSAT, "GMT (land only)": GMT, "GMST (land and ocean)": GMST}
ALL_SCENARIOS = "All scenarios"
ID_COLUMNS: tuple[str, ...] = ("model", "scenario", "region", "variable", "unit", "ensemble_member", "climate_model",
                               "calibration")

STAGE2, STAGE3 = "Stage 2 (ESM)", "Stage 3 (FaIR)"
FAIR, GSAT_MEASURE = "FaIR", "GSAT"
DEFAULT_FASTMIP_ROOT = Path("data/fastmip")
FASTMIP_ROOT_VAR = "FASTMIP_ROOT"
STAGE2_FOLDER = "FASTMIP_phase3/FASTMIP_phase3/stage2"
STAGE2_GLOB = "FASTMIP_phase3_input_ESM_GSAT_lowess21_v*.csv"
STAGE3_FOLDER = "FASTMIP_phase3/FASTMIP_phase3/stage3"
STAGE3_GLOB = "climate_assessment_FASTMIP3-overshoot-twins_forced_v*.csv"
STAGE3_PROCESSED_FOLDER = "fastmip3_fair"
# Stage 3 code -> scenario name in the FaIR table (CMIP7 scenario codes, matched 2026-11-16 and 2026-12-01).
STAGE3_SCENARIOS: dict[str, str] = {
    "HL": "SSP5 - Medium-Low Emissions_a",
    "ML": "SSP2 - Medium-Low Emissions",
    "LN": "SSP2 - Low Overshoot_a",
    "VL": "SSP1 - Very Low Emissions",
    "HL-CTAP": "HL-CTAP",
    "ML-CTAP": "ML-CTAP",
    "VL-CTAP": "VL-CTAP",
}
SPREAD: tuple[float, float] = (2.5, 97.5)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3de"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
# A hue per scenario family and a line style within it, so that each scenario keeps one look across ESMs.
STYLES: dict[str, tuple[str, Any]] = {
    "esm-flat10": (BLUE, "-"),
    "esm-flat10-zec": (BLUE, "--"),
    "esm-flat10-cdr": (BLUE, ":"),
    "esm-1pct-brch-750PgC": (ORANGE, ":"),
    "esm-1pct-brch-1000PgC": (ORANGE, "-"),
    "esm-1pct-brch-2000PgC": (ORANGE, "--"),
    "1pctCO2-cdr": (AQUA, "-"),
    "ssp534-over": (YELLOW, "-"),
    "esm-ssp534-over": (YELLOW, "--"),
    "ssp119": (MAGENTA, "-"),
}
# Twins share a hue: the overshoot is solid, its CTAP stabilization twin dashed. LN has no twin.
STAGE3_STYLES: dict[str, tuple[str, Any]] = {
    "HL": (BLUE, "-"),
    "HL-CTAP": (BLUE, "--"),
    "ML": (ORANGE, "-"),
    "ML-CTAP": (ORANGE, "--"),
    "LN": (AQUA, "-"),
    "VL": (MAGENTA, "-"),
    "VL-CTAP": (MAGENTA, "--"),
}


@dataclass(frozen=True)
class Ensemble:
    """The mean and the SPREAD percentiles over the members of one Stage 3 scenario."""

    years: np.ndarray
    mean: np.ndarray
    low: np.ndarray
    high: np.ndarray
    members: int


def find_master(roots: DataRoots | None = None) -> Path:
    """Return the newest version of the master table below the processed root."""
    roots = roots or DataRoots.from_env()
    files = sorted((roots.processed / FOLDER).glob(GLOB))
    if not files:
        raise FileNotFoundError(f"No master table {GLOB} in {roots.processed / FOLDER}")
    return files[-1]


def load_master(path: Path) -> pd.DataFrame:
    """Read the master table."""
    return pd.read_csv(path)


def _find_shared(folder: str, glob: str, root: str | Path | None) -> Path:
    """Return the newest match below the shared FASTMIP root: an explicit root wins, then FASTMIP_ROOT, then the default."""
    where = Path(root or os.environ.get(FASTMIP_ROOT_VAR) or DEFAULT_FASTMIP_ROOT) / folder
    files = sorted(where.glob(glob))
    if not files:
        raise FileNotFoundError(f"No table {glob} in {where}")
    return files[-1]


def find_stage2(root: str | Path | None = None) -> Path:
    """Return the newest Stage 2 ESM input table in the shared folder."""
    return _find_shared(STAGE2_FOLDER, STAGE2_GLOB, root)


def find_stage3(root: str | Path | None = None) -> Path:
    """Return the newest forced Stage 3 FaIR table.

    An explicit root searches only `root / STAGE3_FOLDER`. Without one, both the shared folder
    (FASTMIP_ROOT, then the default) and `PROCESSED_ROOT / fastmip3_fair` are searched, so a table
    built here is found before the PI has copied it to the shared folder. The newest file name wins;
    on equal names the shared copy wins (it is the one the groups receive).
    """
    if root is not None:
        return _find_shared(STAGE3_FOLDER, STAGE3_GLOB, root)
    shared = Path(os.environ.get(FASTMIP_ROOT_VAR) or DEFAULT_FASTMIP_ROOT) / STAGE3_FOLDER
    processed = DataRoots.from_env().processed / STAGE3_PROCESSED_FOLDER
    # Equal names: -rank is larger for the shared copy, so max() picks it.
    found = [(p.name, -rank, p) for rank, where in enumerate((shared, processed)) for p in where.glob(STAGE3_GLOB)]
    if not found:
        raise FileNotFoundError(f"No table {STAGE3_GLOB} in {shared} or {processed}")
    return max(found)[2]


def load_stage3(path: Path) -> dict[str, Ensemble]:
    """Return the GSAT ensemble of each Stage 3 scenario, in the order of STAGE3_SCENARIOS.

    The table is about 1 GB, so only its GSAT rows are parsed.
    """
    codes = {name: code for code, name in STAGE3_SCENARIOS.items()}
    rows: dict[str, list[list[float]]] = {}
    with open(path, newline="") as fin:
        header = next(csv.reader([fin.readline()]))
        first = len(ID_COLUMNS)
        scenario, variable = header.index("scenario"), header.index("variable")
        years = np.array([int(float(c)) for c in header[first:]])
        for line in fin:
            if FAIR_GSAT not in line[:400]:  # cheap filter before the full parse
                continue
            row = next(csv.reader([line]))
            if row[variable] == FAIR_GSAT and row[scenario] in codes:
                rows.setdefault(codes[row[scenario]], []).append([float(x) if x else np.nan for x in row[first:]])
    ensembles = {}
    for code in STAGE3_SCENARIOS:
        if code in rows:
            values = np.array(rows[code])
            keep = np.isfinite(values).any(axis=0)
            low, high = np.nanpercentile(values[:, keep], SPREAD, axis=0)
            ensembles[code] = Ensemble(years[keep], np.nanmean(values[:, keep], axis=0), low, high, len(values))
    return ensembles


def esm_names(table: pd.DataFrame) -> list[str]:
    """Return the ESMs of the table, sorted."""
    return sorted(table["climate_model"].unique())


def measure_names(table: pd.DataFrame) -> list[str]:
    """Return the measures that the table holds, in the order of MEASURES."""
    held = set(table["variable"])
    return [m for m, variable in MEASURES.items() if variable in held]


def scenario_names(table: pd.DataFrame, esm: str) -> list[str]:
    """Return the scenarios of one ESM, in the order of STYLES."""
    held = set(table.loc[table["climate_model"] == esm, "scenario"])
    return [s for s in STYLES if s in held]


def series(table: pd.DataFrame, esm: str, scenario: str, measure: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the years and anomalies of one row of the table."""
    row = table[(table["climate_model"] == esm) & (table["scenario"] == scenario)
                & (table["variable"] == MEASURES[measure])]
    if len(row) != 1:
        raise KeyError(f"Expected one row for {esm} {scenario} {measure}, found {len(row)}.")
    years = [c for c in row.columns if c not in ID_COLUMNS]
    values = row.iloc[0][years].to_numpy(dtype=float)
    keep = np.isfinite(values)
    return np.array(years, dtype=int)[keep], values[keep]


def _finish(ax: Any, ylabel: str, legend: bool, extra: list[Any] | None = None) -> None:
    """Apply the shared axis style and, if asked, the legend beside the axis."""
    ax.axhline(0.0, color=MUTED, linewidth=0.7, zorder=0)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Year", color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.tick_params(colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    if legend:
        handles, _ = ax.get_legend_handles_labels()
        legend = ax.legend(handles=handles + (extra or []), loc="center left", bbox_to_anchor=(1.01, 0.5),
                           frameon=False, fontsize=9, handlelength=2.6)
        for text in legend.get_texts():
            text.set_color(INK)


def draw(ax: Any, table: pd.DataFrame, esm: str, scenario: str, measure: str) -> list[str]:
    """Draw one scenario, or every scenario of the ESM, and return the scenarios drawn."""
    ax.clear()
    ax.set_facecolor(SURFACE)
    chosen = scenario_names(table, esm) if scenario == ALL_SCENARIOS else [scenario]
    for name in chosen:
        years, values = series(table, esm, name, measure)
        color, style = STYLES[name]
        ax.plot(years, values, color=color, linestyle=style, linewidth=1.6, label=name)
    _finish(ax, f"{measure.split(' (')[0]} anomaly (K)", legend=len(chosen) > 1)
    return chosen


def draw_stage3(ax: Any, ensembles: dict[str, Ensemble], scenario: str) -> list[str]:
    """Draw the mean and the SPREAD range of one Stage 3 scenario, or of all, and return the scenarios drawn."""
    ax.clear()
    ax.set_facecolor(SURFACE)
    chosen = list(ensembles) if scenario == ALL_SCENARIOS else [scenario]
    for code in chosen:
        e = ensembles[code]
        color, style = STAGE3_STYLES[code]
        ax.fill_between(e.years, e.low, e.high, color=color, alpha=0.14, linewidth=0)
        ax.plot(e.years, e.mean, color=color, linestyle=style, linewidth=1.6, label=f"{code} mean")
    # The legend names the shading, so it appears for one scenario too.
    band = Patch(facecolor=MUTED, alpha=0.25, label=f"{SPREAD[0]:g}–{SPREAD[1]:g}% range")
    _finish(ax, "GSAT anomaly (K)", legend=True, extra=[band])
    return chosen


class GmtViewer:
    """Menus for the stage, the ESM, the scenario and the temperature measure, above one figure.

    Each change redraws the figure as an image in an output area, so the menus work with any matplotlib backend.
    Stage 3 appears in the stage menu only when ensembles are given.
    """

    def __init__(self, table: pd.DataFrame, esm: str | None = None, headless: bool = False,
                 ensembles: dict[str, Ensemble] | None = None) -> None:
        import ipywidgets as W

        self.table = table
        self.ensembles = ensembles or {}
        self.headless = headless
        self._updating = False
        first = esm or esm_names(table)[0]
        self._stage2 = {"esm": first, "scenario": ALL_SCENARIOS, "measure": measure_names(table)[0]}
        style = {"description_width": "62px"}
        self.stage = W.Dropdown(options=[STAGE2, *([STAGE3] if self.ensembles else [])], value=STAGE2,
                                description="Stage", style=style, layout=W.Layout(width="210px"))
        self.esm = W.Dropdown(options=esm_names(table), value=first, description="ESM", style=style,
                              layout=W.Layout(width="230px"))
        self.scenario = W.Dropdown(options=[ALL_SCENARIOS, *scenario_names(table, first)], value=ALL_SCENARIOS,
                                   description="Scenario", style=style, layout=W.Layout(width="270px"))
        self.measure = W.Dropdown(options=measure_names(table), value=measure_names(table)[0], description="Measure",
                                  style=style, layout=W.Layout(width="250px"))
        self.out = W.Output()
        # Outside pyplot, so that the inline backend does not draw the figure a second time.
        self.fig = Figure(figsize=(9, 4.2), layout="constrained")
        self.ax = self.fig.add_subplot()
        self.fig.patch.set_facecolor(SURFACE)
        self.stage.observe(self._on_stage, names="value")
        self.esm.observe(self._on_esm, names="value")
        self.scenario.observe(self._on_change, names="value")
        self.measure.observe(self._on_change, names="value")

    def widget(self) -> Any:
        """Return the menus and the output area of the figure as one widget."""
        import ipywidgets as W

        return W.VBox([W.HBox([self.stage, self.esm, self.scenario, self.measure]), self.out])

    def _set_menus(self) -> None:
        """Fill the menus for the current stage; Stage 2 gets back its last selection."""
        if self.stage.value == STAGE3:
            self.esm.options, self.esm.disabled = [FAIR], True
            self.scenario.options, self.scenario.value = [ALL_SCENARIOS, *self.ensembles], ALL_SCENARIOS
            self.measure.options, self.measure.disabled = [GSAT_MEASURE], True
            return
        last = self._stage2
        self.esm.options, self.esm.value, self.esm.disabled = esm_names(self.table), last["esm"], False
        self.scenario.options = [ALL_SCENARIOS, *scenario_names(self.table, last["esm"])]
        self.scenario.value = last["scenario"]
        self.measure.options, self.measure.value, self.measure.disabled = measure_names(self.table), last["measure"], False

    def _on_stage(self, change: Any) -> None:
        if self._updating:
            return
        if change["old"] == STAGE2:
            self._stage2 = {"esm": self.esm.value, "scenario": self.scenario.value, "measure": self.measure.value}
        self._updating = True
        try:
            self._set_menus()
        finally:
            self._updating = False
        self.draw()

    def _on_esm(self, _change: Any) -> None:
        if self._updating:
            return
        options = [ALL_SCENARIOS, *scenario_names(self.table, self.esm.value)]
        keep = self.scenario.value if self.scenario.value in options else ALL_SCENARIOS
        self._updating = True
        try:
            self.scenario.options = options
            self.scenario.value = keep
        finally:
            self._updating = False
        self.draw()

    def _on_change(self, _change: Any) -> None:
        if not self._updating:
            self.draw()

    def draw(self) -> list[str]:
        """Redraw the figure for the current menu values and return the scenarios drawn."""
        if self.stage.value == STAGE3:
            chosen = draw_stage3(self.ax, self.ensembles, self.scenario.value)
        else:
            chosen = draw(self.ax, self.table, self.esm.value, self.scenario.value, self.measure.value)
        if not self.headless:
            from IPython.display import display

            self.out.clear_output()
            with self.out:
                display(self.image())
        return chosen

    def image(self) -> Any:
        """Return the figure as a PNG image, which displays with any matplotlib backend."""
        from IPython.display import Image

        buffer = BytesIO()
        self.fig.savefig(buffer, format="png", dpi=120)
        return Image(data=buffer.getvalue(), format="png")

    def select(self, **values: str) -> list[str]:
        """Set the menus (stage, esm, scenario, measure) and return the scenarios drawn."""
        self._updating = True
        try:
            if "stage" in values and values["stage"] != self.stage.value:
                if self.stage.value == STAGE2:
                    self._stage2 = {"esm": self.esm.value, "scenario": self.scenario.value,
                                    "measure": self.measure.value}
                self.stage.value = values["stage"]
                self._set_menus()
            if "esm" in values:
                self.esm.value = values["esm"]
                self.scenario.options = [ALL_SCENARIOS, *scenario_names(self.table, values["esm"])]
            for name in ("scenario", "measure"):
                if name in values:
                    getattr(self, name).value = values[name]
        finally:
            self._updating = False
        return self.draw()
