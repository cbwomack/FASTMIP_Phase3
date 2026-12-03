"""FASTMIP Phase 3: content check of an emulator's statistics files (companion of fastmip_sanity_check.ipynb).

`fastmip_check.py` tests the format of the files. A file can pass that test and still hold wrong
values: a baseline offset, a first-year jump, a shifted grid, a collapsed quantile band. This module
looks at the content, in four checks, each one call of `SanityChecker`:

1. `show_contract()`: a table with one row per file and ESM (missing values, value range, first-year
   jump, realisation counts, FaIR member labels, and schema, unit and coordinate problems).
2. `show_driver_agreement()`: the `GLOBAL` tas against the driver GSAT (Stage 2: the ESM GSAT;
   Stage 3: the FaIR members listed in `fair_config`, and the parting of the twin scenarios).
3. `show_regional_quantiles()`: quantile series of a few regions of the mask file.
4. `show_gridcell_maps()`: maps of the quantiles, the mean, the standard deviation and the band widths.

Each check draws a default view. With ipywidgets in a notebook (and `FASTMIP_STATIC` not "1"), a
menu below the default view redraws the figure for any variable, scenario, ESM, region, year or
statistic. With `preview_dir`, each default view is also saved as a PNG.

Needs numpy, xarray, netCDF4 and matplotlib; ipywidgets and IPython for the menus (optional). Imports
nothing outside this folder. `spec.json` and `ar6_mask_g025.nc` are read from the folder of this file.

    from fastmip_sanity import SanityChecker
    checker = SanityChecker("submission", "MYEMU", 2, "FASTMIP_phase3_input_ESM_GSAT_lowess21_v2026-11-09.csv")
    checker.show_contract()
"""

from __future__ import annotations

import csv
import functools
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.figure import Figure

try:
    import ipywidgets as widgets
except ImportError:  # the menus are optional; the default views need only matplotlib
    widgets = None

KIT_DIR: Path = Path(__file__).resolve().parent
GSAT: str = "Climate Assessment|Surface Temperature (GSAT)"
STAGE_NAMES: dict[int, str] = {2: "ESM", 3: "FaIR"}
VARIABLES: tuple[str, ...] = ("tas", "pr")
LEVELS: tuple[str, ...] = ("regional", "gridcell")
UNITS: dict[str, str] = {"tas": "K", "pr": "log10 ratio"}
ACROSS: str = "(across)"
HEADLINE_REGIONS: tuple[str, ...] = ("GLOBAL_LAND", "NEU", "SAH", "SAS")
STATISTICS: tuple[str, ...] = ("q05", "q50", "q95", "mean", "q95 - q05")
# Spread statistics: drawn on a sequential scale from 0, with their own colourbar label.
SPREADS: dict[str, str] = {"std": "std", "q95 - q05": "5-95 % width", "q99 - q01": "1-99 % width"}
# Stage 3: scenario names of the FaIR driver file, and the twin pairs (first run, its twin). LN has no twin.
FAIR_SCENARIOS: dict[str, str] = {"HL": "SSP5 - Medium-Low Emissions_a", "ML": "SSP2 - Medium-Low Emissions",
                                  "LN": "SSP2 - Low Overshoot_a", "VL": "SSP1 - Very Low Emissions",
                                  "HL-CTAP": "HL-CTAP", "ML-CTAP": "ML-CTAP", "VL-CTAP": "VL-CTAP"}
TWINS: dict[str, str] = {"HL": "HL-CTAP", "ML": "ML-CTAP", "VL": "VL-CTAP"}
CONTRACT_COLUMNS: tuple[str, ...] = ("var", "scenario", "level", "product", "esm", "years", "nan_in", "after",
                                     "q01_min", "q99_max", "jump0", "n_real", "fair_n", "flags")
# 10, not 5: the noise seed alone gives up to 5.5 in Stage 3 regional pr
JUMP_LIMIT: float = 10.0
PARTING_TOL_K: float = 0.01

# Colours: ink for the driver (the data the emulator must follow), blue for the emulator, orange for
# the across-ESM product of Stage 3. Maps: diverging around 0, sequential for the band width.
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, BLUE_LIGHT, BLUE_MID, ORANGE = "#257de0", "#cce3fd", "#84b9f3", "#f47230"
MAPS: dict[str, str] = {"tas": "RdBu_r", "pr": "BrBG", "width": "Purples"}
STYLE: dict[str, Any] = {"figure.dpi": 110, "font.size": 9, "axes.titlesize": 9, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.5}

P = ParamSpec("P")
R = TypeVar("R")
DriverSeries = tuple[np.ndarray, np.ndarray]
FairMembers = tuple[np.ndarray, np.ndarray, np.ndarray]


# --- Helpers without state ---------------------------------------------------------------------------

def resolve_path(path: str | os.PathLike[str], label: str, bases: Sequence[Path]) -> Path:
    """Return an existing path: an absolute path as given, a relative one against each base folder in turn.

    Why: the notebook runs from the kit folder, from a repository root or from a results folder. A
    relative path that works in one place should work in the others, and a missing file should say
    where it was looked for, so that the group can fix the path in one step.
    """
    path = Path(path).expanduser()
    tried = [path] if path.is_absolute() else [Path(base) / path for base in bases]
    for candidate in tried:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"{label} not found. Tried: " + ", ".join(str(p) for p in tried))


def quantile(da: xr.DataArray, q: float) -> xr.DataArray:
    """Select one quantile of a statistics variable by the nearest coordinate value.

    Why: the `quantile` coordinate is float, so an exact `sel(quantile=0.05)` can miss by rounding.
    """
    return da.isel(quantile=int(np.argmin(np.abs(da["quantile"].values - q))))


def quantile_label(q: float) -> str:
    """Return the menu label of a quantile fraction: 0.01 -> "q01", 0.025 -> "q02.5", 0.975 -> "q97.5".

    Why: the label names the quantile as a percentage, and `float(label[1:]) / 100` must give the
    fraction back, so that `cell_fields` can read any quantile of `spec.json` from its label.
    """
    whole, _, frac = f"{round(q * 100, 6):g}".partition(".")  # round: 0.17 * 100 = 17.000000000000004
    return "q" + whole.zfill(2) + (f".{frac}" if frac else "")


def jump_ratio(series: np.ndarray) -> float:
    """Return the step from the first to the second year over the median step of the next 29 years.

    Why: an emulator that starts its memory or its noise in a bad state shows a step in the first
    year that the rest of the run does not have. A ratio above 10 points to such a start-up offset.
    Returns NaN with fewer than three finite steps, inf for a jump after a flat series.
    """
    steps = np.abs(np.diff(np.asarray(series, dtype=float)[:31]))
    steps = steps[np.isfinite(steps)]
    if len(steps) < 3:
        return np.nan
    typical = float(np.median(steps[1:]))
    if typical > 0:
        return float(steps[0] / typical)
    return np.inf if steps[0] > 0 else 0.0


def fair_counts(text: str) -> dict[str, int]:
    """Count the FaIR member labels in each ESM block of a `fair_config` attribute.

    Why: Stage 3 files must name at least as many FaIR members as they have realisations (question 11
    of the README); a short list means that realisations cannot be traced to their driver. One shared
    list (no "ESM:" prefix) is returned under the key "".
    """
    out: dict[str, int] = {}
    for block in str(text).split(";"):
        name, _, labels = block.rpartition(":")
        out[name.strip()] = len([m for m in labels.split(",") if m.strip()])
    return out


def fair_labels(text: str) -> set[str]:
    """Return every FaIR member label named in a `fair_config` attribute, over all ESM blocks.

    Why: check 2 reads exactly these members from the driver file, so that the emulator is compared
    with the FaIR runs it was driven by, not with the whole FaIR ensemble.
    """
    return {m.strip() for block in str(text).split(";") for m in block.rpartition(":")[2].split(",") if m.strip()}


def parting_year(years: np.ndarray, diff: np.ndarray, tol: float = PARTING_TOL_K) -> int | None:
    """Return the first year in which |diff| exceeds tol (K), or None.

    Why: twin scenarios share their FaIR members and seeds, so their difference must be 0 until the
    drivers part; the year in which the emulator parts, set against the year in which FaIR parts,
    shows whether the emulator lets later forcing leak into earlier years.
    """
    hit = np.flatnonzero(np.abs(diff) > tol)
    return int(years[hit[0]]) if len(hit) else None


def text_table(rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> str:
    """Format rows (dicts) as a fixed-width text table with a header line.

    Why: a plain-text table survives every notebook viewer and a headless run, and is easy to paste
    into an e-mail to the FASTMIP team.
    """
    widths = [max([len(c)] + [len(str(r.get(c, ""))) for r in rows]) for c in columns]
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, widths)), "  ".join("-" * w for w in widths)]
    lines += ["  ".join(str(r.get(c, "")).ljust(w) for c, w in zip(columns, widths)) for r in rows]
    return "\n".join(lines)


def scale_limit(values: np.ndarray) -> float:
    """Return the 99th percentile of the finite values, or 1.0 if there is none or it is not positive.

    Why: `float("nan") or 1.0` is NaN, and a NaN limit makes the colour norm of a map fail; an
    all-missing slice (a year after the last driver year) must still get a valid scale.
    """
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    limit = float(np.percentile(finite, 99)) if finite.size else 0.0
    return limit if limit > 0 else 1.0


def read_esm_driver(path: Path) -> dict[tuple[str, str], DriverSeries]:
    """Read the Stage 2 driver file: (ESM, scenario) -> (years, GSAT), finite years only.

    Why: the `GLOBAL` mean of a Stage 2 submission should follow the smoothed ESM GSAT that drove it;
    a difference of tenths of a K points to a baseline, unit or start-year error.
    """
    out: dict[tuple[str, str], DriverSeries] = {}
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        first = header.index("calibration") + 1
        years = np.array([int(float(y)) for y in header[first:]])
        col = {c: header.index(c) for c in ("scenario", "variable", "climate_model")}
        for row in reader:
            if row[col["variable"]] != GSAT:
                continue
            values = np.array([float(x) if x else np.nan for x in row[first:]])
            ok = np.isfinite(values)
            out[(row[col["climate_model"]], row[col["scenario"]])] = (years[ok], values[ok])
    return out


def read_fair_driver(path: Path, wanted: dict[str, set[str]]) -> dict[str, FairMembers]:
    """Read the Stage 3 FaIR driver file: scenario -> (years, member labels, GSAT(member, year)).

    Only the members in `wanted[scenario]` are kept. Why: these are the members the emulator says it
    used (`fair_config`); their GSAT is the driver that the emulated `GLOBAL` tas should follow.
    """
    names = {FAIR_SCENARIOS.get(s, s): s for s in wanted}
    rows: dict[str, tuple[list[str], list[list[float]]]] = {s: ([], []) for s in wanted}
    with open(path, newline="") as f:
        header = next(csv.reader([f.readline()]))
        first = header.index("calibration") + 1
        col = {c: header.index(c) for c in ("scenario", "variable", "ensemble_member")}
        for line in f:
            if GSAT not in line[:400]:  # cheap filter before the parse: the file is about 1 GB
                continue
            row = next(csv.reader([line]))
            scenario = names.get(row[col["scenario"]])
            if row[col["variable"]] == GSAT and scenario and row[col["ensemble_member"]] in wanted[scenario]:
                rows[scenario][0].append(row[col["ensemble_member"]])
                rows[scenario][1].append([float(x) if x else np.nan for x in row[first:]])
    years = np.array([int(float(y)) for y in header[first:]])
    return {s: (years, np.array(m), np.array(v)) for s, (m, v) in rows.items() if m}


def styled(method: Callable[P, R]) -> Callable[P, R]:
    """Run a drawing function inside the style of this module (font sizes, grid, colours of axes).

    Why: a context, not a global `rcParams` change, so that importing the module leaves the
    notebook's other figures as they are.
    """
    @functools.wraps(method)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        """Call the wrapped function inside `plt.rc_context(STYLE)`."""
        with plt.rc_context(STYLE):
            return method(*args, **kwargs)
    return wrapper


def show_object(obj: Any) -> None:
    """Display an object in the notebook (a figure or a widget); do nothing without IPython.

    Why: `display` works in the default view and inside a widget output area alike, while
    `plt.show` would draw the figure again at the end of the cell.
    """
    try:
        from IPython.display import display
    except ImportError:
        return
    display(obj)


def figure_title(fig: Figure) -> str:
    """Return the title of a figure: its suptitle, else the title of its first axes.

    Why: the menus record what they drew, so that a test (or a reader) can see that a menu change
    redrew the figure for the new choice.
    """
    suptitle = fig._suptitle.get_text() if fig._suptitle is not None else ""
    return suptitle or (fig.axes[0].get_title() if fig.axes else "")


# --- Menus --------------------------------------------------------------------------------------------

@dataclass
class Explorer:
    """Menus and an output area for one check: a change of any menu draws the figure again.

    `draw` takes the menu values as keyword arguments (the keys of `controls`) and returns a figure.
    `esm_options`, if given, lists the ESMs of a scenario: a change of the "scenario" menu then
    updates the "esm" menu before the figure is drawn. `draws`, `titles` and `errors` record what the
    menus did; a choice that cannot be drawn shows its error in the output area and in `errors`
    instead of breaking the menu.
    """

    controls: dict[str, Any]
    draw: Callable[..., Figure]
    esm_options: Callable[[str], list[str]] | None = None
    draws: int = 0
    titles: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    output: Any = None
    widget: Any = None
    _busy: bool = False

    def __post_init__(self) -> None:
        """Build the output area and the layout, and connect every menu to `on_change`."""
        self.output = widgets.Output()
        hint = widgets.HTML("<i>Change a menu to draw another view; the default view is above.</i>")
        menus = widgets.Box(list(self.controls.values()), layout=widgets.Layout(flex_flow="row wrap"))
        self.widget = widgets.VBox([menus, hint, self.output])
        for control in self.controls.values():
            control.observe(self.on_change, names="value")

    def on_change(self, change: dict[str, Any]) -> None:
        """React to a menu change: update the ESM list after a new scenario, then redraw once."""
        if self._busy:
            return
        if self.esm_options is not None and change["owner"] is self.controls.get("scenario"):
            esm = self.controls["esm"]
            options = self.esm_options(change["new"])
            self._busy = True  # the ESM menu changes too; draw once, below, not once per menu
            try:
                if options:
                    keep = esm.value if esm.value in options else options[0]
                    esm.options = options
                    esm.value = keep
                else:  # a scenario without readable ESMs: redraw() below reports it
                    esm.options = []
            finally:
                self._busy = False
        self.redraw()

    def redraw(self) -> None:
        """Draw the figure for the current menu values into the output area."""
        values = {name: control.value for name, control in self.controls.items()}
        try:
            fig = self.draw(**values)
        except Exception as err:  # a menu choice without data must leave the menu usable
            self.errors.append(f"{values}: {err!r}")
            with self.output:
                self.output.clear_output(wait=True)
                print(f"Cannot draw {values}: {err}")
            return
        self.draws += 1
        self.titles.append(figure_title(fig))
        with self.output:
            self.output.clear_output(wait=True)
            show_object(fig)
        plt.close(fig)


# --- The checks ---------------------------------------------------------------------------------------

class SanityChecker:
    """Content checks of one emulator's statistics files for one stage of FASTMIP Phase 3.

    Paths: `submission_root` is the folder that holds `<model_name>/`; `driver_path` the driver file
    of the stage (Stage 2: ESM GSAT; Stage 3: FaIR GSAT members). A relative path is looked up in the
    current folder, then in the kit folder, then in the folder above it. `spec.json` and
    `ar6_mask_g025.nc` are read from `kit_dir` (default: the folder of this file). `static` (default:
    environment variable `FASTMIP_STATIC` = "1") turns the menus off. `preview_dir` saves each
    default view as `stage<N>_<name>.png`.

    Regional files are read once into memory (a few MB each). Grid-cell files are opened for each
    read and closed after it, so that no file handle stays open across menu changes.
    """

    def __init__(self, submission_root: str | os.PathLike[str], model_name: str, stage: int,
                 driver_path: str | os.PathLike[str], kit_dir: str | os.PathLike[str] | None = None,
                 preview_dir: str | os.PathLike[str] | None = None, static: bool | None = None,
                 spec_path: str | os.PathLike[str] = "spec.json", mask_path: str | os.PathLike[str] = "ar6_mask_g025.nc",
                 headline_regions: Sequence[str] = HEADLINE_REGIONS) -> None:
        """Resolve the paths, read the spec and the mask, and find the scenarios of the stage."""
        if stage not in STAGE_NAMES:
            raise ValueError(f"STAGE must be 2 (ESM-driven runs) or 3 (FaIR-driven runs), not {stage!r}")
        self.stage: int = stage
        self.stage_name: str = STAGE_NAMES[stage]
        self.model_name: str = model_name
        self.kit_dir: Path = Path(kit_dir).resolve() if kit_dir else KIT_DIR
        bases = (Path.cwd(), self.kit_dir, self.kit_dir.parent)
        self.submission_root: Path = resolve_path(submission_root, "SUBMISSION_ROOT (the folder that holds "
                                                  f"{model_name}/)", bases)
        self.model_dir: Path = self.submission_root / model_name
        if not self.model_dir.is_dir():
            found = sorted(p.name for p in self.submission_root.iterdir() if p.is_dir())
            raise FileNotFoundError(f"No folder {model_name!r} in {self.submission_root}: check MODEL_NAME. "
                                    f"Folders there: {found}")
        kit_bases = (self.kit_dir, Path.cwd())
        self.spec: dict[str, Any] = json.loads(resolve_path(spec_path, "spec.json", kit_bases).read_text())
        with xr.open_dataset(resolve_path(mask_path, "ar6_mask_g025.nc", kit_bases)) as ds:
            self.mask: xr.Dataset = ds.load()
        self.driver_path: Path | None = None
        self.driver_error: str = ""
        try:
            self.driver_path = resolve_path(driver_path, f"DRIVER_PATH (the Stage {stage} driver file)", bases)
        except FileNotFoundError as err:  # checks 1, 3 and 4 do not need the driver; check 2 raises this
            self.driver_error = str(err)
        self.preview_dir: Path | None = Path(preview_dir).resolve() if preview_dir else None
        self.static: bool = os.environ.get("FASTMIP_STATIC", "0") == "1" if static is None else bool(static)
        self.interactive: bool = widgets is not None and not self.static
        self.headline_regions: list[str] = list(headline_regions)
        self.valid: dict[str, list[float]] = {v: self.spec["variables"][v]["valid_range"][self.spec["variables"][v]["units"][0]]
                                              for v in VARIABLES}
        self.explorers: dict[str, Explorer] = {}
        self.contract: list[dict[str, Any]] = []
        self._regional: dict[tuple[str, str, str], xr.Dataset | None] = {}
        self._esm_driver: dict[tuple[str, str], DriverSeries] | None = None
        self._fair: dict[str, FairMembers] | None = None
        self.scenarios: list[str] = self.scenarios_of("tas")
        if not self.scenarios:
            raise FileNotFoundError(f"No {self.stage_name} folders below {self.model_dir / 'tas'}: "
                                    "check SUBMISSION_ROOT, MODEL_NAME and STAGE.")
        heads = [s for s in ("ssp534-over", "HL") if s in self.scenarios] + self.scenarios
        # A broken regional file must not stop check 1, which names the problem; checks 2 to 4 need a default run.
        self.head_scenario: str = next((s for s in heads if self.esms_of(s)), heads[0])
        self.head_esm: str = next(iter(self.esms_of(self.head_scenario)), "")

    def need_default_run(self) -> None:
        """Raise a clear error if no regional by-ESM tas file could be read (checks 2 to 4 start from it)."""
        if not self.head_esm:
            raise FileNotFoundError(f"No readable regional by-ESM tas file below {self.model_dir / 'tas'} "
                                    "(with an `esm` coordinate): see the flags of check 1.")

    # --- Files ---

    def summary(self) -> str:
        """Describe what was found: model, stage, scenarios, the default view and the paths in use."""
        driver = self.driver_path or f"NOT FOUND ({self.driver_error})"
        mode = "static (no menus)" if not self.interactive else "with menus"
        return (f"{self.model_name}, Stage {self.stage} ({self.stage_name}-driven): {len(self.scenarios)} scenarios: "
                f"{', '.join(self.scenarios)}\nDefault view: {self.head_scenario}, {self.head_esm or 'none (see check 1)'}; {mode}\n"
                f"Files: {self.model_dir}\nDriver: {driver}\nKit: {self.kit_dir}"
                + (f"\nPNG previews: {self.preview_dir}" if self.preview_dir else ""))

    def file_path(self, var: str, scenario: str, level: str = "regional", product: str = "quantiles-by-ESM") -> Path:
        """Return the path of one statistics file, as `spec.json` names it."""
        return (self.model_dir / var / f"{scenario}_{self.stage_name}"
                / f"{var}_{scenario}_{self.model_name}_{level}_{product}.nc")

    def scenarios_of(self, var: str = "tas") -> list[str]:
        """Return the scenarios with a folder of this stage for one variable, in the order of the spec."""
        order = self.spec["scenarios"][self.stage_name]
        folder = self.model_dir / var
        found = [p.name[: -len(self.stage_name) - 1] for p in folder.glob(f"*_{self.stage_name}") if p.is_dir()]
        return sorted(found, key=lambda s: (order.index(s) if s in order else len(order), s))

    def regional(self, var: str, scenario: str, product: str = "quantiles-by-ESM") -> xr.Dataset | None:
        """Return a regional statistics file, read into memory once and then closed; None if it is missing."""
        key = (var, scenario, product)
        if key not in self._regional:
            path = self.file_path(var, scenario, "regional", product)
            if path.exists():
                with xr.open_dataset(path) as ds:
                    self._regional[key] = ds.load()
            else:
                self._regional[key] = None
        return self._regional[key]

    def esms_of(self, scenario: str, var: str = "tas") -> list[str]:
        """Return the ESMs of the regional by-ESM file of one scenario (empty if the file is missing)."""
        ds = self.regional(var, scenario)
        return [] if ds is None or "esm" not in ds.coords else [str(e) for e in ds["esm"].values]

    def esm_choices(self, scenario: str, across: bool = False) -> list[str]:
        """Return the ESM menu entries of one scenario; `across` adds the across-ESM file (Stage 3)."""
        return self.esms_of(scenario) + ([ACROSS] if across else [])

    def last_year(self, scenario: str, esm: str, ds: xr.Dataset) -> int:
        """Return the last driver year of an ESM run.

        Why: the runs of one experiment end in different years, and every ESM's values must be
        finite up to its last driver year and missing after it (spec: `last_driver_year`). Stage 3
        drivers all end in the last year of the file.
        """
        if self.stage == 3:
            return int(ds["year"].values[-1])
        table = self.spec.get("last_driver_year", {}).get("ESM", {}).get(scenario, {})
        return int(table.get(esm, self.spec["years"]["last"]))

    def save(self, fig: Figure, name: str) -> None:
        """Save a default view as `stage<N>_<name>.png` in `preview_dir` (if set)."""
        if self.preview_dir is not None:
            self.preview_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(self.preview_dir / f"stage{self.stage}_{name}.png", dpi=160, bbox_inches="tight",
                        facecolor="white")

    def show(self, fig: Figure, name: str | None = None) -> None:
        """Save (if named and `preview_dir` is set), display and close a figure."""
        if name:
            self.save(fig, name)
        show_object(fig)
        plt.close(fig)

    def explore(self, key: str, draw: Callable[..., Figure], controls: dict[str, Any],
                esm_options: Callable[[str], list[str]] | None = None) -> Explorer | None:
        """Display the menus of one check below its default view; nothing in static mode."""
        if not self.interactive:
            return None
        explorer = Explorer(controls, draw, esm_options)
        self.explorers[key] = explorer
        show_object(explorer.widget)
        return explorer

    def dropdown(self, label: str, options: Sequence[Any], value: Any = None) -> Any:
        """Return one menu (a dropdown) with the given options; its value defaults to the first option."""
        options = list(options)
        return widgets.Dropdown(options=options, value=options[0] if value is None else value, description=label)

    # --- Check 1: contract ---

    def file_problems(self, ds: xr.Dataset, var: str, level: str, product: str) -> list[str]:
        """List schema, unit and coordinate problems that keep the values of a file from being read.

        Why: the contract row of a file is computed from `<var>`, `<var>_mean` and the coordinates;
        a file without them would stop the whole table, so it gets one row with its problems instead.
        The format check names the same problems in full.
        """
        problems: list[str] = []
        missing = [name for name in (var, f"{var}_mean") if name not in ds.data_vars]
        if missing:
            problems.append("missing variable " + ", ".join(missing))
        wanted = {"quantile", "year"} | ({"region"} if level == "regional" else {"lat", "lon"})
        wanted |= {"esm"} if product == "quantiles-by-ESM" else set()
        absent = sorted(name for name in wanted if name not in ds.coords)
        if absent:
            problems.append("missing coordinate " + ", ".join(absent))
        if var in ds.data_vars:
            units = str(ds[var].attrs.get("units", ""))
            allowed = [str(u) for u in self.spec["variables"][var]["units"]]
            if units not in allowed:
                problems.append(f"units {units!r}, expected {' or '.join(map(repr, allowed))}")
        if "year" in ds.coords and ds["year"].size > 1 and bool((np.diff(ds["year"].values) != 1).any()):
            problems.append("years not consecutive")
        if level == "regional" and "region" in ds.coords and "GLOBAL" not in ds["region"].values.astype(str):
            problems.append("no GLOBAL region")
        if level == "gridcell" and {"lat", "lon"} <= set(ds.coords):
            same = all(ds[c].size == self.mask[c].size and np.allclose(ds[c].values, self.mask[c].values)
                       for c in ("lat", "lon"))
            if not same:
                problems.append("grid differs from the mask")
        return problems

    def contract_entry(self, ds: xr.Dataset, var: str, scenario: str, level: str, esm: str) -> dict[str, Any]:
        """Compute the contract row of one ESM (or of the across-ESM file) in an open statistics file.

        Why: each number is a cheap test of one promise of the spec: no NaN up to the last driver
        year and none after it, values inside `valid_range`, pr within a factor 10 of the
        climatology, no first-year jump, enough realisations, and (Stage 3) enough FaIR labels.
        """
        by_esm = esm != ACROSS
        sel = {"esm": esm} if by_esm else {}
        last = self.last_year(scenario, esm, ds)
        mean = ds[f"{var}_mean"].sel(sel)
        tails = ds[var].sel(sel).isel(quantile=[0, -1]).sel(year=slice(None, last)).values
        inside = mean.sel(year=slice(None, last)).values
        nan_in = int(np.isnan(inside).sum() + np.isnan(tails).sum())
        after = int(np.isfinite(mean.sel(year=slice(last + 1, None)).values).sum())
        low = float(np.nanmin(tails[0])) if np.isfinite(tails[0]).any() else np.nan
        high = float(np.nanmax(tails[1])) if np.isfinite(tails[1]).any() else np.nan
        jump = jump_ratio(mean.sel(region="GLOBAL").values) if level == "regional" else np.nan
        per_esm = (dict(zip(ds["esm"].values.astype(str), ds["n_realisations"].values.tolist()))
                   if "n_realisations" in ds.coords and "esm" in ds.coords else {})
        n = int(per_esm.get(esm, ds.attrs.get("n_realisations", -1)))
        labels = fair_counts(ds.attrs["fair_config"]) if "fair_config" in ds.attrs else {}
        fair_n: int | str = labels.get(esm, labels.get("", "-")) if labels else "-"
        lo_ok, hi_ok = self.valid[var]
        flags = [text for text, bad in (
            ("NaN inside driver years", nan_in > 0),
            ("values after last driver year", after > 0),
            ("outside valid range", not (lo_ok <= low and high <= hi_ok)),
            # dry grid cells reach a factor 10 legitimately; regions should not
            ("pr beyond a factor 10", var == "pr" and level == "regional" and max(abs(low), abs(high)) > 1),
            ("first-year jump", jump > JUMP_LIMIT),
            ("too few realisations", 1 < n < self.spec["min_realisations"]),
            ("fair_config missing", self.stage == 3 and not labels),
            ("fair_config short", self.stage == 3 and isinstance(fair_n, int) and fair_n < n)) if bad]
        years = ds["year"].values
        return {"esm": esm, "years": f"{years[0]}-{min(last, years[-1])}", "nan_in": nan_in, "after": after,
                "q01_min": f"{low:.2f}", "q99_max": f"{high:.2f}", "jump0": "-" if np.isnan(jump) else f"{jump:.1f}",
                "n_real": n, "fair_n": fair_n, "flags": "; ".join(flags) or "ok"}

    def contract_rows(self) -> list[dict[str, Any]]:
        """Return the contract table: one row per required file and ESM, with flags ("ok" if none).

        Why: the format check tells whether a file can be read; this table tells, at a glance over
        every file, whether the values keep the promises of the spec. A missing file, or one whose
        schema, units or coordinates are wrong, gets one row that names the problem.
        """
        scenarios = self.scenarios_of("tas") + [s for s in self.scenarios_of("pr") if s not in self.scenarios_of("tas")]
        rows: list[dict[str, Any]] = []
        for var in VARIABLES:
            for scenario in scenarios:
                for level in LEVELS:
                    for product in self.spec["required_products"][self.stage_name]:
                        base = {"var": var, "scenario": scenario, "level": level,
                                "product": product.replace("quantiles-", "")}
                        path = self.file_path(var, scenario, level, product)
                        if not path.exists():
                            rows.append({**base, **{c: "-" for c in CONTRACT_COLUMNS[4:-1]}, "flags": "MISSING FILE"})
                            continue
                        with xr.open_dataset(path) as ds:
                            problems = self.file_problems(ds, var, level, product)
                            if problems:
                                rows.append({**base, **{c: "-" for c in CONTRACT_COLUMNS[4:-1]},
                                             "flags": "; ".join(problems)})
                                continue
                            esms = [str(e) for e in ds["esm"].values] if "esm" in ds.dims else [ACROSS]
                            rows += [{**base, **self.contract_entry(ds, var, scenario, level, esm)} for esm in esms]
        return rows

    def show_contract(self) -> None:
        """Check 1: print the contract table and a one-line count of the flagged rows."""
        self.contract = self.contract_rows()
        print(text_table(self.contract, CONTRACT_COLUMNS))
        flagged = sorted({f"{r['var']} {r['scenario']} {r['level']} {r['esm']} ({r['flags']})"
                          for r in self.contract if r["flags"] != "ok"})
        print(f"\n{len(self.contract)} rows, {len(flagged)} flagged" + (": " + "; ".join(flagged) if flagged else ""))
        if flagged:
            print("Note: these flags are advisory screening notices, not a rejection. Inspect the flagged "
                  "series and files by hand to see whether a flag shows a real error (for example a start-up "
                  "or scaling error) or only noise. Run fastmip_check.py for the format check that governs "
                  "acceptance.")

    # --- Check 2: driver agreement ---

    def driver(self) -> Path:
        """Return the driver path, or raise the error that says where it was looked for."""
        if self.driver_path is None:
            raise FileNotFoundError(self.driver_error)
        return self.driver_path

    def global_band(self, ds: xr.Dataset, esm: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return years, mean, 5 % and 95 % of the `GLOBAL` tas of one ESM, or of an across-ESM file."""
        g = ds.sel(region="GLOBAL") if esm in (None, ACROSS) else ds.sel(region="GLOBAL", esm=esm)
        return g["year"].values, g["tas_mean"].values, quantile(g["tas"], 0.05).values, quantile(g["tas"], 0.95).values

    def esm_driver(self) -> dict[tuple[str, str], DriverSeries]:
        """Return the Stage 2 driver (read once)."""
        if self._esm_driver is None:
            self._esm_driver = read_esm_driver(self.driver())
        return self._esm_driver

    def driver_rms(self) -> tuple[list[str], np.ndarray]:
        """Return the ESMs and the RMS (K) of `GLOBAL` mean minus driver GSAT, per ESM and scenario.

        Why: one number per run shows at once which ESM or scenario is off; NaN marks a pair that is
        not in the driver file or not in the submission.
        """
        driver = self.esm_driver()
        esms = [e for e in self.spec["esms"] if any(e in self.esms_of(s) for s in self.scenarios)]
        esms += sorted({e for s in self.scenarios for e in self.esms_of(s)} - set(esms))
        rms = np.full((len(esms), len(self.scenarios)), np.nan)
        for j, scenario in enumerate(self.scenarios):
            ds = self.regional("tas", scenario)
            for i, esm in enumerate(esms):
                if ds is None or esm not in self.esms_of(scenario) or (esm, scenario) not in driver:
                    continue
                years, mean, _, _ = self.global_band(ds, esm)
                dy, dv = driver[(esm, scenario)]
                _, a, b = np.intersect1d(years, dy, return_indices=True)
                keep = np.isfinite(mean[a])
                if keep.any():
                    rms[i, j] = np.sqrt(np.mean((mean[a][keep] - dv[b][keep]) ** 2))
        return esms, rms

    @styled
    def plot_driver_rms(self) -> Figure:
        """Draw the RMS of `GLOBAL` mean minus driver GSAT as a heat map, ESM by scenario (Stage 2)."""
        esms, rms = self.driver_rms()
        fig, ax = plt.subplots(figsize=(1.0 + 0.9 * len(self.scenarios), 0.9 + 0.42 * len(esms)))
        vmax = max(0.1, float(np.nanmax(rms))) if np.isfinite(rms).any() else 0.1
        image = ax.imshow(rms, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
        for i in range(len(esms)):
            for j in range(len(self.scenarios)):
                if np.isfinite(rms[i, j]):
                    ax.text(j, i, f"{rms[i, j]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if rms[i, j] > 0.6 * vmax else INK)
        ax.set_xticks(range(len(self.scenarios)), self.scenarios, rotation=35, ha="right")
        ax.set_yticks(range(len(esms)), esms)
        ax.grid(False)
        fig.colorbar(image, ax=ax, label="RMS of GLOBAL mean minus driver (K)", shrink=0.8)
        ax.set_title("GLOBAL tas mean of the emulator against the ESM driver GSAT, over the driver years")
        return fig

    @styled
    def plot_driver_series(self, scenario: str, esm: str) -> Figure:
        """Draw the `GLOBAL` tas of one ESM run with the driver GSAT (top) and their difference (bottom).

        Why: the RMS hides when the difference occurs; a step in the first years, a constant offset
        and a slow drift each point to a different error.
        """
        years, mean, low, high = self.global_band(self.regional("tas", scenario), esm)
        pair = self.esm_driver().get((esm, scenario))
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True, height_ratios=[2, 1])
        top.fill_between(years, low, high, color=BLUE_LIGHT, lw=0, label="emulator 5-95 %")
        top.plot(years, mean, color=BLUE, label="emulator mean")
        if pair is not None:
            dy, dv = pair
            driver = np.interp(years, dy, dv, left=np.nan, right=np.nan)
            top.plot(dy, dv, color=INK, ls="--", lw=1.2, label="driver GSAT")
            bottom.fill_between(years, low - driver, high - driver, color=BLUE_LIGHT, lw=0)
            bottom.plot(years, mean - driver, color=BLUE)
        bottom.axhline(0, color=INK, lw=0.8)
        top.set_ylabel("GLOBAL tas (K)")
        bottom.set_ylabel("minus driver (K)")
        top.legend(loc="upper left", ncol=3)
        top.set_title(f"{esm} {scenario}: emulated GLOBAL tas and the driver GSAT"
                      + ("" if pair is not None else " (pair not in the driver file)"))
        return fig

    def fair_driver(self) -> dict[str, FairMembers]:
        """Return the FaIR GSAT of the members named in `fair_config`, per scenario (read once)."""
        if self._fair is None:
            wanted: dict[str, set[str]] = {}
            for scenario in self.scenarios:
                ds = self.regional("tas", scenario)
                wanted[scenario] = fair_labels(ds.attrs.get("fair_config", "")) if ds is not None else set()
            self._fair = read_fair_driver(self.driver(), wanted)
        return self._fair

    @styled
    def plot_fair_agreement(self) -> Figure:
        """Draw the across-ESM `GLOBAL` tas against the FaIR GSAT of the members used, one panel per scenario.

        Why: in Stage 3 the emulator median should sit near the median of its own FaIR members; a
        shift points to a baseline error, a band narrower than FaIR to members that were not used.
        """
        fair = self.fair_driver()
        ncol = 3
        nrow = int(np.ceil(len(self.scenarios) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(11, 3.0 * nrow), sharey=True, squeeze=False)
        for ax, scenario in zip(axes.flat, self.scenarios):
            across = self.regional("tas", scenario, "quantiles-across-ESM")
            if across is None:
                ax.set_title(f"{scenario}: no across-ESM file")
                continue
            years, _, low, high = self.global_band(across)
            ax.fill_between(years, low, high, color=BLUE_LIGHT, lw=0, label="emulator 5-95 % (across ESMs)")
            ax.plot(years, quantile(across.sel(region="GLOBAL")["tas"], 0.5).values, color=BLUE, label="emulator median")
            if scenario in fair:
                fy, _, fv = fair[scenario]
                keep = (fy >= years[0]) & (fy <= years[-1])
                for q, style in ((0.05, ":"), (0.5, "-"), (0.95, ":")):
                    ax.plot(fy[keep], np.nanquantile(fv[:, keep], q, axis=0), color=INK, ls=style, lw=1.0,
                            label="FaIR GSAT median (solid), 5 and 95 % (dotted)" if q == 0.5 else None)
            ax.set_title(scenario)
        for ax in axes.flat[len(self.scenarios):]:
            ax.set_visible(False)
        axes[0, 0].set_ylabel("GLOBAL tas (K)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
        fig.tight_layout()
        return fig

    @styled
    def plot_twin_parting(self) -> tuple[Figure | None, list[dict[str, Any]]]:
        """Draw the twin differences (twin minus first run) of emulator and FaIR; return the figure and a table.

        Why: with the same members and seeds in both runs of a pair, the emulator difference must be
        0 until the FaIR drivers part. An earlier parting shows how far later forcing leaks back in
        time (for example through a centred smoothing of each member). None if no pair is complete.
        """
        fair = self.fair_driver()
        pairs = [(a, b) for a, b in TWINS.items() if a in self.scenarios and b in self.scenarios
                 and self.regional("tas", a, "quantiles-across-ESM") is not None
                 and self.regional("tas", b, "quantiles-across-ESM") is not None]
        if not pairs:
            return None, []
        fig, axes = plt.subplots(1, len(pairs), figsize=(4.0 * len(pairs), 3.0), sharey=True, squeeze=False)
        rows: list[dict[str, Any]] = []
        for ax, (lead, twin) in zip(axes[0], pairs):
            y_lead, m_lead, _, _ = self.global_band(self.regional("tas", lead, "quantiles-across-ESM"))
            y_twin, m_twin, _, _ = self.global_band(self.regional("tas", twin, "quantiles-across-ESM"))
            years, a, b = np.intersect1d(y_lead, y_twin, return_indices=True)
            emu = m_twin[b] - m_lead[a]
            ax.plot(years, emu, color=BLUE, label="emulator mean, twin minus first run")
            row: dict[str, Any] = {"pair": f"{twin} - {lead}", "emulator_parts": parting_year(years, emu),
                                   "fair_parts": None, "members_paired": 0}
            if lead in fair and twin in fair:
                fy, ml, fl = fair[lead]
                _, mt, ft = fair[twin]
                common = sorted(set(ml) & set(mt))
                d = ft[[list(mt).index(m) for m in common]] - fl[[list(ml).index(m) for m in common]]
                keep = (fy >= years[0]) & (fy <= years[-1])
                ax.plot(fy[keep], d[:, keep].mean(axis=0), color=INK, ls="--", lw=1.2, label="FaIR GSAT mean, same members")
                row["fair_parts"] = parting_year(fy[keep], d[:, keep].mean(axis=0))
                row["members_paired"] = len(common)
            for year, colour in ((row["emulator_parts"], BLUE), (row["fair_parts"], INK)):
                if year:
                    ax.axvline(year, color=colour, lw=0.8, ls=":")
            before = years < (row["fair_parts"] or years[-1] + 1)
            row["emulator_max_before"] = f"{np.max(np.abs(emu[before])) if before.any() else np.nan:.3f}"
            rows.append(row)
            ax.axhline(0, color=MUTED, lw=0.6)
            ax.set_title(f"{twin} minus {lead}")
        axes[0, 0].set_ylabel("GLOBAL tas difference (K)")
        axes[0, 0].legend(loc="lower left")
        fig.tight_layout()
        return fig, rows

    def show_driver_agreement(self) -> None:
        """Check 2: draw the driver agreement of the stage (Stage 2: heat map, one run with a menu;
        Stage 3: FaIR agreement per scenario, twin parting with its table)."""
        self.need_default_run()
        if self.stage == 2:
            self.show(self.plot_driver_rms(), "driver_agreement_rms")
            self.show(self.plot_driver_series(self.head_scenario, self.head_esm), "driver_agreement_series")
            if self.interactive:
                self.explore("driver", self.plot_driver_series,
                             {"scenario": self.dropdown("scenario", self.scenarios, self.head_scenario),
                              "esm": self.dropdown("ESM", self.esms_of(self.head_scenario), self.head_esm)},
                             self.esm_choices)
            return
        fair = self.fair_driver()
        wanted = {s: len(fair_labels(self.regional("tas", s).attrs.get("fair_config", "")))
                  for s in self.scenarios if self.regional("tas", s) is not None}
        print("FaIR members found per scenario:", {s: len(fair[s][1]) if s in fair else 0 for s in self.scenarios},
              "| labels of fair_config not in the driver file:",
              {s: n - (len(fair[s][1]) if s in fair else 0) for s, n in wanted.items()})
        self.show(self.plot_fair_agreement(), "driver_agreement_fair")
        fig, rows = self.plot_twin_parting()
        if fig is None:
            print("No complete twin pair (HL with HL-CTAP, ML with ML-CTAP, VL with VL-CTAP): twin check skipped.")
            return
        self.show(fig, "twin_parting")
        print(text_table(rows, ["pair", "emulator_parts", "fair_parts", "members_paired", "emulator_max_before"]))

    # --- Check 3: regional quantiles ---

    def regional_panel(self, ax: Axes, var: str, scenario: str, esm: str, region: str, legend: bool = False) -> None:
        """Draw the quantile bands, median and mean of one region into one axes.

        Why: the bands must be ordered, must not collapse onto the mean (unless the emulator has no
        variability), and pr must stay near 0 in the reference period; Stage 3 adds the across-ESM
        band, which should be wider than the band of a single ESM.
        """
        across = esm == ACROSS
        ds = self.regional(var, scenario, "quantiles-across-ESM" if across else "quantiles-by-ESM")
        if ds is None:
            raise FileNotFoundError(f"no regional {'across' if across else 'by'}-ESM {var} file for {scenario}")
        r = ds.sel(region=region) if across else ds.sel(region=region, esm=esm)
        years = r["year"].values
        q = {p: quantile(r[var], p).values for p in (0.05, 0.17, 0.5, 0.83, 0.95)}
        ax.fill_between(years, q[0.05], q[0.95], color=BLUE_LIGHT, lw=0, label="5-95 %")
        ax.fill_between(years, q[0.17], q[0.83], color=BLUE_MID, lw=0, label="17-83 %")
        ax.plot(years, q[0.5], color=BLUE, label="median")
        ax.plot(years, r[f"{var}_mean"].values, color=INK, lw=0.9, ls="--", label="mean")
        band = self.regional(var, scenario, "quantiles-across-ESM") if self.stage == 3 and not across else None
        if band is not None:
            a = band.sel(region=region)
            for p in (0.05, 0.95):
                ax.plot(a["year"].values, quantile(a[var], p).values, color=ORANGE, lw=1.0,
                        label="across ESMs 5 and 95 %" if p == 0.05 else None)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_title(region)
        if legend:
            ax.legend(loc="upper left", fontsize=7)

    @styled
    def plot_regional_default(self) -> Figure:
        """Draw the default view of check 3: tas and pr of the headline regions for the default run."""
        regions = [r for r in self.headline_regions if r in self.spec["regions"]] or ["GLOBAL"]
        fig, axes = plt.subplots(2, len(regions), figsize=(3.1 * len(regions), 5.4), sharex=True, squeeze=False)
        for row, var in enumerate(VARIABLES):
            for col, region in enumerate(regions):
                self.regional_panel(axes[row, col], var, self.head_scenario, self.head_esm, region)
            axes[row, 0].set_ylabel(f"{var} ({UNITS[var]})")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.04))
        fig.suptitle(f"{self.head_esm} {self.head_scenario}: regional quantiles of tas (top) and pr (bottom)", y=1.08)
        fig.tight_layout()
        return fig

    @styled
    def plot_regional(self, var: str, scenario: str, esm: str, region: str) -> Figure:
        """Draw one variable, scenario, ESM (or the across-ESM file) and region: the menu view of check 3."""
        fig, ax = plt.subplots(figsize=(8, 3.6))
        self.regional_panel(ax, var, scenario, esm, region, legend=True)
        ax.set_ylabel(f"{var} ({UNITS[var]})")
        ax.set_title(f"{var} {scenario} {esm} {region}")
        return fig

    def show_regional_quantiles(self) -> None:
        """Check 3: draw the default regional view, and the menus (variable, scenario, ESM, region)."""
        self.need_default_run()
        self.show(self.plot_regional_default(), "regional_quantiles")
        if not self.interactive:
            return
        across = self.stage == 3
        regions = [str(r) for r in self.mask["region"].values]
        self.explore("regional", self.plot_regional,
                     {"var": self.dropdown("variable", VARIABLES),
                      "scenario": self.dropdown("scenario", self.scenarios, self.head_scenario),
                      "esm": self.dropdown("ESM", self.esm_choices(self.head_scenario, across), self.head_esm),
                      "region": self.dropdown("region", regions, "GLOBAL_LAND" if "GLOBAL_LAND" in regions else None)},
                     functools.partial(self.esm_choices, across=across))

    # --- Check 4: grid-cell maps ---

    def peak_year(self, scenario: str, esm: str) -> int:
        """Return the year of the largest `GLOBAL` tas mean: the default year of the maps (largest signal)."""
        years, mean, _, _ = self.global_band(self.regional("tas", scenario), esm)
        return int(years[np.nanargmax(mean)])

    def map_statistics(self) -> list[str]:
        """Return the statistics of the check 4 menu: every quantile of `spec.json`, then mean, std and widths.

        Why: a fault can sit in any quantile (for example an unordered tail at 1 or 99 %), so the menu
        offers all of them, not only the five of the default view.
        """
        return [quantile_label(q) for q in self.spec["quantiles"]] + ["mean", "std", "q95 - q05", "q99 - q01"]

    def cell_fields(self, var: str, scenario: str, esm: str, year: int,
                    statistics: Sequence[str] = STATISTICS) -> tuple[int, dict[str, np.ndarray]]:
        """Read grid-cell fields (lat, lon) of one ESM and year: quantiles "qNN", "mean", "std" and the widths.

        Returns the year read (clipped to the years of the file) and the fields. The file is opened
        for this read and closed after it. Why: a menu change reads one slice of
        a file of several hundred MB; keeping every file open would hold handles and memory for the
        whole session.
        """
        path = self.file_path(var, scenario, "gridcell")
        if not path.exists():
            raise FileNotFoundError(f"no grid-cell {var} file for {scenario}: {path}")
        with xr.open_dataset(path) as ds:
            year = int(np.clip(year, ds["year"].values[0], ds["year"].values[-1]))
            d = ds.sel(esm=esm, year=year).load()
        out: dict[str, np.ndarray] = {}
        for statistic in statistics:
            if statistic in ("mean", "std"):
                out[statistic] = d[f"{var}_{statistic}"].values
            elif statistic == "q95 - q05":
                out[statistic] = quantile(d[var], 0.95).values - quantile(d[var], 0.05).values
            elif statistic == "q99 - q01":
                out[statistic] = quantile(d[var], 0.99).values - quantile(d[var], 0.01).values
            else:
                out[statistic] = quantile(d[var], float(statistic[1:]) / 100).values
        return year, out

    def draw_map(self, ax: Axes, field: np.ndarray, cmap: str, norm: Normalize) -> QuadMesh:
        """Draw one grid-cell field with the land outline of the mask.

        Why: the coastline drawn from the mask, not from a map library, shows at once whether the
        emulator grid is shifted or flipped against the grid of the kit.
        """
        lon, lat = self.mask["lon"].values, self.mask["lat"].values
        image = ax.pcolormesh(lon, lat, field, cmap=cmap, norm=norm, shading="nearest")
        ax.contour(lon, lat, self.mask["land"].values, levels=[0.5], colors=INK, linewidths=0.35)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_aspect("equal")
        return image

    @styled
    def plot_maps_default(self) -> Figure:
        """Draw the default view of check 4: five statistics of tas and pr for the default run at its peak year.

        Why: the quantile and mean maps share one scale per row, centred on 0, so that an unordered
        quantile or a sign error stands out; the 5-95 % width has its own scale, where a width of 0 or
        no contrast between land and ocean points to missing variability.
        """
        year = self.peak_year(self.head_scenario, self.head_esm)
        fig, axes = plt.subplots(2, 5, figsize=(15, 4.6), constrained_layout=True)
        for row, var in enumerate(VARIABLES):
            _, fields = self.cell_fields(var, self.head_scenario, self.head_esm, year)
            limit = max(scale_limit(np.abs(fields[s])) for s in ("q05", "q50", "q95", "mean"))
            diverging = TwoSlopeNorm(0.0, -limit, limit)
            width = Normalize(0.0, scale_limit(fields["q95 - q05"]))
            images: dict[bool, QuadMesh] = {}
            for ax, statistic in zip(axes[row], STATISTICS):
                wide = statistic == "q95 - q05"
                images[wide] = self.draw_map(ax, fields[statistic], MAPS["width"] if wide else MAPS[var],
                                             width if wide else diverging)
                ax.set_title(f"{var} {statistic}")
            fig.colorbar(images[False], ax=list(axes[row, :4]), shrink=0.8, pad=0.01, label=f"{var} ({UNITS[var]})")
            fig.colorbar(images[True], ax=axes[row, 4], shrink=0.8, pad=0.01, label=f"5-95 % width ({UNITS[var]})")
        fig.suptitle(f"{self.head_esm} {self.head_scenario}, year {year} (peak of the GLOBAL tas mean): "
                     "grid-cell statistics")
        return fig

    @styled
    def plot_map(self, var: str, scenario: str, esm: str, year: int, statistic: str) -> Figure:
        """Draw one statistic of one variable, scenario, ESM and year: the menu view of check 4.

        Why: a spread (std or a band width) must be positive, so it gets a sequential scale from 0, on
        which a zero or negative width stands out; quantiles and the mean get a diverging scale centred on 0.
        """
        year, fields = self.cell_fields(var, scenario, esm, year, (statistic,))
        field_ = fields[statistic]
        if not np.isfinite(field_).any():
            raise ValueError(f"no finite grid-cell values for {var} {scenario} {esm} in {year}")
        fig, ax = plt.subplots(figsize=(9, 4.4))
        if statistic in SPREADS:
            image = self.draw_map(ax, field_, MAPS["width"], Normalize(0.0, scale_limit(field_)))
            label = f"{var} {SPREADS[statistic]} ({UNITS[var]})"
        else:
            limit = scale_limit(np.abs(field_))
            image = self.draw_map(ax, field_, MAPS[var], TwoSlopeNorm(0.0, -limit, limit))
            label = f"{var} {statistic} ({UNITS[var]})"
        fig.colorbar(image, ax=ax, shrink=0.8, label=label)
        ax.set_title(f"{var} {statistic}, {esm} {scenario}, {year}")
        return fig

    def show_gridcell_maps(self) -> None:
        """Check 4: draw the default maps, and the menus (variable, scenario, ESM, year, statistic)."""
        self.need_default_run()
        self.show(self.plot_maps_default(), "gridcell_maps")
        if not self.interactive:
            return
        year = widgets.IntSlider(value=self.peak_year(self.head_scenario, self.head_esm),
                                 min=self.spec["years"]["first"], max=self.spec["years"]["last"],
                                 description="year", continuous_update=False)
        self.explore("maps", self.plot_map,
                     {"var": self.dropdown("variable", VARIABLES),
                      "scenario": self.dropdown("scenario", self.scenarios, self.head_scenario),
                      "esm": self.dropdown("ESM", self.esms_of(self.head_scenario), self.head_esm),
                      "year": year,
                      "statistic": self.dropdown("statistic", self.map_statistics(), "q50")},
                     self.esm_choices)
