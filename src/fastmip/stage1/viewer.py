"""Interactive views of the Stage 1 results, for notebooks/stage1_viewer.ipynb.

Stage 1 fits every emulator form in every region and asks how large the
differences between emulator classes are, and whether the data can detect
them against internal variability. The viewer shows this for one ESM, run
and variable at a time. It reads every metric through the registry
(fastmip.stage1.registry): a new metric needs a registry entry and a
column in a metric table, and no change here.

One app (Stage1App) holds the shared controls: ESM, run, variable, IRF
variant (main signed lags or lag-only a_i >= 0), metric, regime (when the
metric has a regime scope), land/ocean filter, and for a single metric one
configuration, for a pairwise metric two (A and B). Its figure has

- two ranking tables: the global one (the aggregate of all AR6 regions;
  it changes with the ESM, run, variable, metric and regime only) and the
  regional one (it follows the selected region);
- a map of the AR6 regions coloured by the metric. A click on a region
  selects it; so does the region menu. A pairwise metric maps the
  difference of A and B, the detectability class, or the minimum
  detectable effect (MDE), with stippling where the difference is not
  detectable;
- the region explorer: G, the target and the fits against time, T against
  G, and the surrogate distributions of the selected pair.

Rank rules: configurations are ranked by the direction of the metric;
two adjacent configurations that the data cannot separate (the pairwise
detectability test, fastmip.stage1.metrics.pairwise_table, flags neither
direction) share a tie group, written "2="; configurations that do not
exist for a run (the AOD forms of a CO2-only run) are "n/a" and have no
rank. A pairwise metric scores each configuration against PS.

The widget machinery (guards, Outcome, error log, hover read-out) comes
from MESMER-O (overshoot_irf.diagnostics.hysteresis_plots). The views read
saved results only; they never fit.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
from overshoot_irf.diagnostics import hysteresis_plots as hp
from overshoot_irf.diagnostics.hysteresis_plots import Outcome

from fastmip import paths
from fastmip.stage1 import forms, inputs, metrics, registry
from fastmip.stage1.plots import FORM_COLORS
from fastmip.stage1.registry import Metric

RESULTS = paths.RESULTS_STAGE1
ERROR_LOG = RESULTS / "viewer_errors.log"
REGIONMASK_CACHE = paths.REGIONMASK_CACHE
LAG_ONLY_FOLDER = Path("variants") / "lags_nonnegative"
VARIABLES: tuple[str, ...] = ("tas", "pr")
USABLE = ("available", "fit only")
# Configurations in display order.
CONFIGS: tuple[str, ...] = (forms.PS, forms.IRF, forms.PS_AOD, forms.IRF_AOD)
IRF_VARIANTS: dict[str, str] = {"main (signed lags)": "main", "lag-only (a_i >= 0)": "lag-only"}
REGION_SETS: tuple[str, ...] = ("all", "land", "ocean")
VIEWS: dict[str, str] = {"difference or value": "value", "detectability class": "class", "minimum detectable effect": "mde"}
NA = "n/a"
COLOUR_QUANTILE = 0.98

CLASS_STYLES: dict[str, tuple[str, str]] = {
    metrics.DETECT_A: (hp.DECLINING, ""),
    metrics.DETECT_B: (hp.RISING, ""),
    metrics.RESOLVABLE: ("#ffffff", "...."),
    metrics.UNRESOLVABLE: ("#bdbbb4", "////"),
    metrics.NOT_DETECTABLE: ("#ffffff", ".."),
    metrics.NO_DATA: (hp.MISSING, hp.MISSING_HATCH),
}
CLASS_NAMES: dict[str, str] = {metrics.DETECT_A: "detectable, A better", metrics.DETECT_B: "detectable, B better"}


# --- results ---------------------------------------------------------------------------------


@dataclass
class Results:
    """The saved Stage 1 results of one folder: metric tables by name, run availability and region names."""

    folder: Path
    availability: pd.DataFrame
    region_names: dict[str, str]
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def esms(self) -> list[str]:
        """Return the ESMs of the run table, in its order."""
        return list(dict.fromkeys(s.esm for s in inputs.RUNS))

    def table(self, name: str) -> pd.DataFrame:
        """Return the concatenated metric tables of one name (errors, pairwise, ceiling, hyst, orders); may be empty.

        A registered column that no file holds yet (the inter-ESM spread
        before its step has run) is added as NaN.
        """
        key = ("table", name)
        if key not in self._cache:
            paths = sorted((self.folder / "metrics").glob(f"*_{name}.csv"))
            t = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True) if paths else pd.DataFrame()
            if len(t):
                for m in registry.metrics_of():
                    if m.table == name and m.column not in t:
                        t[m.column] = np.nan
            self._cache[key] = t
        return self._cache[key]

    def rows(self, name: str, esm: str, run: str, variable: str) -> pd.DataFrame:
        """Return the rows of one table for one ESM x run x variable."""
        t = self.table(name)
        if t.empty:
            return t
        return t[(t.esm == esm) & (t.run == run) & (t.variable == variable)]

    def fit(self, esm: str, run: str, variable: str) -> xr.Dataset | None:
        """Return the fit file of one selection, or None."""
        return self._open(self.folder / "fits" / f"{esm}_{run}_{variable}.nc")

    def null(self, esm: str, run: str, variable: str) -> xr.Dataset | None:
        """Return the surrogate file of one selection, or None."""
        return self._open(self.folder / "fits" / f"{esm}_{run}_{variable}_surrogates.nc")

    def _open(self, path: Path) -> xr.Dataset | None:
        key = ("file", path)
        if key not in self._cache:
            self._cache[key] = xr.load_dataset(path) if path.exists() else None
        return self._cache[key]

    def forms_of(self, esm: str, run: str, variable: str) -> tuple[str, ...]:
        """Return the forms that were fitted for one selection, in display order."""
        e = self.rows("errors", esm, run, variable)
        present = set(e.form) if len(e) else set()
        return tuple(f for f in CONFIGS if f in present)

    def variants(self) -> list[str]:
        """Return the available runs of the results as 'esm run variable' keys with a usable status."""
        a = self.availability
        return [f"{r.esm} {r.run} {r.variable}" for r in a[a.status.isin(USABLE)].itertuples()]


def load_results(folder: Path = RESULTS, regionmask_cache: Path | None = REGIONMASK_CACHE) -> Results:
    """Read the inventory and the region names; the metric tables load on first use."""
    regions = stage1_regions(regionmask_cache)
    names = dict(zip(map(str, regions.abbrevs), map(str, regions.names)))
    results = Results(folder, pd.DataFrame(), names)
    results.availability = availability_table(results)
    return results


def availability_table(results: Results) -> pd.DataFrame:
    """Return one row per ESM x run x variable of the run table, with its status and the reason.

    available: errors and pairwise tables saved. fit only: errors but no
    pairwise table. not computed: the data are complete, nothing saved
    yet. no data: the inventory marks the history incomplete.
    """
    inv_path = results.folder / "inventory.csv"
    if not inv_path.exists():
        inv_path = results.folder.parent / "inventory.csv"
    inv = pd.read_csv(inv_path) if inv_path.exists() else pd.DataFrame()
    errors, pairwise = results.table("errors"), results.table("pairwise")
    keys = ["esm", "run", "variable"]
    done_err = set(map(tuple, errors[keys].drop_duplicates().values)) if len(errors) else set()
    done_pair = set(map(tuple, pairwise[keys].drop_duplicates().values)) if len(pairwise) else set()
    rows = []
    for spec in inputs.RUNS:
        for variable in VARIABLES:
            key = (spec.esm, spec.run, variable)
            match = inv[(inv.esm == spec.esm) & (inv.run == spec.run) & (inv.variable == variable)] if len(inv) else inv
            members = int(match.members.iloc[0]) if len(match) else 0
            complete = bool(len(match)) and match.history_complete.iloc[0] == "yes"
            if key in done_err and key in done_pair:
                status, reason = "available", ""
            elif key in done_err:
                status, reason = "fit only", "fits saved; the pairwise table has not been written"
            elif complete:
                status, reason = "not computed", "the data are complete; the fit has not run yet"
            else:
                problems = match.problems.iloc[0] if len(match) else "not in the inventory"
                status, reason = "no data", f"history incomplete: {problems}"
            note = "single member" if members == 1 else ""
            rows.append({"esm": spec.esm, "run": spec.run, "variable": variable, "family": spec.family,
                         "main": spec.main, "members": members, "status": status, "reason": reason,
                         "note": "; ".join(n for n in (note, spec.note) if n)})
    return pd.DataFrame(rows)


# --- values of one metric ---------------------------------------------------------------------


def oriented(frame: pd.DataFrame, sign: int) -> pd.DataFrame:
    """Return a pairwise frame seen from the other side when sign is -1 (A and B swapped).

    Antisymmetric columns change sign; A-better and B-better swap. The
    class names swap too. The MDE, power and sigma_20 do not change.
    """
    if sign == 1 or frame.empty:
        return frame
    out = frame.copy()
    for m in registry.metrics_of("pairwise"):
        if m.antisymmetric and m.column in out:
            out[m.column] = -out[m.column]
    out[["p_a", "p_b"]] = frame[["p_b", "p_a"]].to_numpy()
    out[["det_a", "det_b"]] = frame[["det_b", "det_a"]].to_numpy()
    swap = {metrics.DETECT_A: metrics.DETECT_B, metrics.DETECT_B: metrics.DETECT_A}
    out["resolution"] = out["resolution"].map(lambda c: swap.get(c, c))
    return out


def pair_rows(results: Results, esm: str, run: str, variable: str, a: str, b: str, group: str) -> pd.DataFrame:
    """Return the pairwise rows of the ordered pair (A, B) of one group, indexed by AR6 abbreviation (and GLOBAL).

    Empty when the run has no such comparison (an AOD form on a CO2-only run).
    """
    found = registry.pair_lookup(a, b)
    if found is None:
        return pd.DataFrame()
    name, sign = found
    t = results.rows("pairwise", esm, run, variable)
    if t.empty:
        return t
    sub = t[(t.comparison == name) & (t.group == group)].set_index("abbrev")
    return oriented(sub, sign)


def single_rows(results: Results, metric: Metric, esm: str, run: str, variable: str, group: str) -> pd.DataFrame:
    """Return the values of a single metric as a frame indexed by abbreviation, one column per configuration."""
    t = results.rows(metric.table, esm, run, variable)
    if t.empty:
        return pd.DataFrame()
    if "group" in t:
        t = t[t.group == (group if metric.scope == registry.REGIME else "all")]
    if metric.fixed_form is not None:  # the residual ceiling belongs to the best form only
        wide = pd.DataFrame({t.ceiling_form.iloc[0] if len(t) else forms.IRF: t.set_index("abbrev")[metric.column]})
        return wide.reindex(columns=list(CONFIGS))
    wide = t.pivot_table(index="abbrev", columns="form", values=metric.column, aggfunc="first")
    return wide.reindex(columns=list(CONFIGS))


def config_values(results: Results, metric: Metric, esm: str, run: str, variable: str, group: str,
                  abbrev: str) -> dict[str, float | str]:
    """Return the score of each configuration for one metric in one region (or GLOBAL).

    A single metric scores the configuration itself. A pairwise metric
    scores the configuration against PS; PS itself is the reference
    (value 0 for the antisymmetric metrics, NaN or "reference" otherwise).
    A configuration that does not exist for the run has NaN (a string
    metric: NA).
    """
    out: dict[str, float | str] = {}
    if metric.kind == registry.SINGLE:
        wide = single_rows(results, metric, esm, run, variable, group)
        for c in CONFIGS:
            out[c] = float(wide.at[abbrev, c]) if len(wide) and abbrev in wide.index and c in wide else np.nan
        return out
    for c in CONFIGS:
        if c == registry.REFERENCE:
            out[c] = 0.0 if metric.antisymmetric else ("reference" if metric.categorical else np.nan)
            continue
        rows = pair_rows(results, esm, run, variable, c, registry.REFERENCE, group)
        if rows.empty or abbrev not in rows.index:
            out[c] = NA if metric.categorical else np.nan
        else:
            v = rows.at[abbrev, metric.column]
            out[c] = v if metric.categorical else float(v)
    return out


@dataclass
class RankRow:
    """One line of a ranking table: configuration, value, rank (None when it has none) and a note."""

    config: str
    value: float | str
    rank: int | None = None
    tied: bool = False
    note: str = ""

    @property
    def label(self) -> str:
        """Return the rank as text: '2', '2=' for a tie group, or 'n/a' / '-' without a rank."""
        if self.rank is None:
            return NA if self.note == NA else "-"
        return f"{self.rank}{'=' if self.tied else ''}"


Separable = Callable[[str, str], "bool | None"]


def rank_configs(values: Mapping[str, float | str], direction: str, separable: Separable | None = None,
                 ranked: bool = True) -> list[RankRow]:
    """Rank configurations by a metric.

    values maps each configuration to its score; NaN or NA means that the
    configuration does not exist for the run ("n/a", no rank). The
    configurations with a value sort by direction (higher or lower is
    better; equal values keep the display order). Adjacent
    configurations that the data cannot separate form a tie group:
    separable(a, b) is False for them (True when the test separates them,
    None when there is no test; both count as separated). The tie group
    starts at its best member's rank, written "2=". ranked=False (a
    categorical metric) lists the values without ranks.
    """
    rows = {c: RankRow(c, values.get(c, np.nan)) for c in CONFIGS}
    live = [c for c in CONFIGS if isinstance(values.get(c), (int, float, np.floating)) and np.isfinite(values.get(c))]
    for c in CONFIGS:
        v = values.get(c, np.nan)
        if c not in live and not (isinstance(v, str) and v != NA):
            rows[c].note = NA
    if not ranked:
        return [rows[c] for c in CONFIGS]
    live.sort(key=lambda c: (-values[c] if direction == registry.HIGHER else values[c], CONFIGS.index(c)))
    start = 0
    for i in range(1, len(live) + 1):
        if i == len(live) or (separable is None or separable(live[i - 1], live[i]) is not False):
            members = live[start:i]
            for c in members:
                rows[c].rank, rows[c].tied = start + 1, len(members) > 1
            start = i
    return [rows[c] for c in CONFIGS]


def separable_in(results: Results, esm: str, run: str, variable: str, group: str, abbrev: str) -> Separable:
    """Return the test that says whether the data separate two configurations in one region and group.

    True when the pairwise test flags a detectable difference in either
    direction, False when it flags none, None when there is no test (no
    surrogates, or no stored comparison).
    """
    pw = results.rows("pairwise", esm, run, variable)
    pw = pw[(pw.group == group) & (pw.abbrev == abbrev)] if len(pw) else pw

    def separable(a: str, b: str) -> bool | None:
        found = registry.pair_lookup(a, b)
        if found is None or pw.empty:
            return None
        row = pw[pw.comparison == found[0]]
        if row.empty or row.p_a.isna().all():
            return None
        return bool(row.det_a.iloc[0] or row.det_b.iloc[0])

    return separable


def ranking_table(results: Results, metric: Metric, esm: str, run: str, variable: str, group: str,
                  abbrev: str = metrics.GLOBAL) -> pd.DataFrame:
    """Return the ranking table of one metric in one region: configuration, value, rank, note.

    abbrev = GLOBAL gives the global table (the aggregate of all AR6
    regions, rules in the registry); an AR6 abbreviation gives the
    regional table. Both use the same layout.
    """
    values = config_values(results, metric, esm, run, variable, group, abbrev)
    ranked = not metric.categorical and metric.fixed_form is None
    sep = separable_in(results, esm, run, variable, group if metric.scope == registry.REGIME else "all", abbrev)
    rows = rank_configs(values, metric.direction, sep, ranked=ranked)
    if metric.fixed_form is not None:  # one configuration holds the value; rank it alone
        for r in rows:
            if isinstance(r.value, float) and np.isfinite(r.value):
                r.rank = 1
    return pd.DataFrame([{"configuration": r.config, "value": r.value, "rank": r.label,
                          "note": r.note if r.note else ("reference (PS)" if r.config == registry.REFERENCE
                                                          and metric.kind == registry.PAIRWISE else "")}
                         for r in rows])


# --- maps -------------------------------------------------------------------------------------


@dataclass
class MapSpec:
    """What a map shows: a value or a category per region, stippling, the colour scale and the hover texts."""

    values: pd.Series
    kind: str  # "numeric" or "category"
    label: str
    title: str
    cmap: object = None
    vmin: float = 0.0
    vmax: float = 1.0
    stipple: pd.Series | None = None
    hover: dict[str, str] = field(default_factory=dict)
    styles: Mapping[str, tuple[str, str]] | None = None
    note: str = ""
    norm: Normalize | None = None  # replaces Normalize(vmin, vmax), for example a BoundaryNorm for discrete steps
    ticks: Sequence[float] | None = None


def _limit(values: np.ndarray) -> float:
    finite = np.abs(values[np.isfinite(values)])
    return float(np.quantile(finite, COLOUR_QUANTILE)) if finite.size else 1.0


def shared_limit(results: Results, metric: Metric, variable: str, group: str, config: str | None,
                 a: str | None, b: str | None, view: str = "value") -> float:
    """Return one colour limit for every ESM and run of a variable (the 'fix colour range' option).

    It is the COLOUR_QUANTILE quantile of the absolute regional values over
    all runs with results, so maps of different ESMs compare.
    """
    chunks = []
    for r in results.availability[(results.availability.variable == variable)
                                  & results.availability.status.isin(USABLE)].itertuples():
        spec = map_spec(results, metric, r.esm, r.run, variable, group, config, a, b, view, limit=None)
        if spec is not None and spec.kind == "numeric":
            chunks.append(spec.values.drop(metrics.GLOBAL, errors="ignore").to_numpy(float))
    return _limit(np.concatenate(chunks)) if chunks else 1.0


def map_spec(results: Results, metric: Metric, esm: str, run: str, variable: str, group: str,
             config: str | None = None, a: str | None = None, b: str | None = None, view: str = "value",
             limit: float | None = None) -> MapSpec | None:
    """Return the map of one metric, or None when the selection has no values.

    A single metric maps the value of one configuration. A pairwise
    metric maps the difference of A and B (a diverging scale symmetric
    around zero), the detectability class (view "class"), or the MDE
    (view "mde"). Stippling marks the regions where the difference is
    not detectable. limit fixes the colour limit (None: from this map).
    """
    units = inputs.UNITS[variable]
    unit = registry.units_label(metric, units)
    unit_text = f" ({unit})" if unit else ""
    group_text = "" if metric.scope == registry.ALL else f", {group.replace('_', ' ')}"
    if metric.kind == registry.SINGLE:
        wide = single_rows(results, metric, esm, run, variable, group)
        if wide.empty or config not in wide or wide[config].dropna().empty:
            return None
        values = wide[config]
        lim = limit if limit is not None else _limit(values.drop(metrics.GLOBAL, errors="ignore").to_numpy(float))
        hover = {k: f"{v:.3g}{unit_text}" for k, v in values.items() if np.isfinite(v)}
        return MapSpec(values, "numeric", metric.label + unit_text,
                       f"{config}: {metric.label}{group_text}", hp.SEQUENTIAL, 0.0, lim, None, hover)
    rows = pair_rows(results, esm, run, variable, a, b, group)
    if rows.empty:
        return None
    sigma = rows["sigma20"]
    detectable = rows["det_a"].astype(bool) | rows["det_b"].astype(bool)
    stipple = ~detectable & rows["p_a"].notna()  # no test, no stippling claim
    pair_text = f"{a} vs {b}"
    hover = {}
    for k, r in rows.iterrows():
        hover[k] = (f"{r[metric.column]:.3g}" if not metric.categorical else str(r[metric.column]))
        hover[k] += (f"{unit_text}; p(A better) = {r['p_a']:.3f}; {r['resolution']}" if np.isfinite(r["p_a"]) else "")
    if view == "class" or metric.categorical:
        cls = rows["resolution"].astype(object)
        cls = cls.where(cls.notna(), metrics.NO_DATA)
        return MapSpec(cls, "category", "detectability class", f"{pair_text}: detectability class{group_text}",
                       styles=CLASS_STYLES, hover={k: f"{v}" for k, v in cls.items()},
                       note="A = " + a + ", B = " + b + "; resolvable: the MDE is at most sigma_20")
    if view == "mde":
        mde = rows["mde"]
        if mde.drop(metrics.GLOBAL, errors="ignore").replace(np.inf, np.nan).dropna().empty:
            return None
        finite = mde.replace(np.inf, np.nan)
        lim = limit if limit is not None else _limit(finite.drop(metrics.GLOBAL, errors="ignore").to_numpy(float))
        unresolved = (mde > sigma) | np.isinf(mde)
        hover = {k: (f"MDE {v:.3g} {units}; sigma_20 {sigma[k]:.3g}" if np.isfinite(v) else "MDE: not resolvable")
                 for k, v in mde.items()}
        return MapSpec(mde.replace(np.inf, lim * 1.5), "numeric", f"MDE ({units})",
                       f"{pair_text}: minimum detectable effect{group_text}", hp.SEQUENTIAL, 0.0, lim,
                       unresolved & mde.notna(), hover,
                       note="stippled: the MDE exceeds sigma_20 (a difference of the relevance scale is not resolvable)")
    values = rows[metric.column]
    if metric.antisymmetric:
        lim = limit if limit is not None else _limit(values.drop(metrics.GLOBAL, errors="ignore").to_numpy(float))
        cmap = hp.DIVERGING if metric.direction == registry.HIGHER else hp.DIVERGING.reversed()
        return MapSpec(values, "numeric", f"{metric.label}{unit_text}", f"{pair_text}: {metric.label}{group_text}",
                       cmap, -lim, lim, stipple, hover,
                       note="stippled: not detectable against noise; the scale is symmetric around zero, A better on the "
                            "positive side" if metric.direction == registry.HIGHER else
                            "stippled: not detectable against noise; the scale is symmetric, A better on the blue side")
    lim = limit if limit is not None else _limit(values.drop(metrics.GLOBAL, errors="ignore").replace(np.inf, np.nan)
                                                  .to_numpy(float))
    return MapSpec(values.replace(np.inf, lim * 1.5), "numeric", f"{metric.label}{unit_text}",
                   f"{pair_text}: {metric.label}{group_text}", hp.SEQUENTIAL, 0.0, lim, stipple, hover)


@dataclass(frozen=True)
class RegionShapes:
    """Map outlines of the Stage 1 regional entries, in the order of the fit files (same fields as regionmask)."""

    abbrevs: tuple[str, ...]
    names: tuple[str, ...]
    polygons: tuple


OCEAN_SUFFIX = "_OCEAN"
_SHAPES: dict[Path | None, RegionShapes] = {}


def stage1_regions(regionmask_cache: Path | None = REGIONMASK_CACHE) -> RegionShapes:
    """Return the outlines of the land-ocean separated entries of the kit mask (GLOBAL entries left out).

    CAR, MED and SEA are split by the mask: the land entry is the AR6
    polygon cut to its 2.5° land cells, <abbrev>_OCEAN is the rest of the
    polygon, so the two tile the parent. Every other entry keeps its AR6
    polygon. The coast of a split region is therefore blocky; it shows the
    cells that were averaged.
    """
    if regionmask_cache in _SHAPES:
        return _SHAPES[regionmask_cache]
    import shapely
    from shapely.geometry import box
    from shapely.ops import unary_union

    from fastmip import kit

    ar6 = hp.ar6_regions(regionmask_cache)
    polygon = dict(zip(map(str, ar6.abbrevs), ar6.polygons))
    mask = kit.load_mask()
    entries = [str(a) for a in mask.region.values]
    names = dict(zip(entries, map(str, mask.region_name.values)))
    lon = np.where(mask.lon.values > 180, mask.lon.values - 360, mask.lon.values)
    half = 0.5 * float(mask.lat.values[1] - mask.lat.values[0])
    split = {a.removesuffix(OCEAN_SUFFIX) for a in entries if a.endswith(OCEAN_SUFFIX)} & set(polygon)
    shapes: dict[str, object] = {}
    for a in split:
        w = mask.weights.sel(region=a).values > 0
        cells = unary_union([box(lon[j] - half, mask.lat.values[i] - half, lon[j] + half, mask.lat.values[i] + half)
                             for i, j in zip(*np.nonzero(w))])
        # Snapping removes near-duplicate vertices of the cut, which cartopy otherwise fills as the whole globe.
        shapes[a] = shapely.set_precision(polygon[a].intersection(cells), 1e-6)
        shapes[a + OCEAN_SUFFIX] = shapely.set_precision(polygon[a].difference(shapes[a]), 1e-6)
    kept = [a for a in entries if a in polygon or a in shapes]
    _SHAPES[regionmask_cache] = RegionShapes(tuple(kept), tuple(names[a] for a in kept),
                                             tuple(shapes.get(a, polygon.get(a)) for a in kept))
    return _SHAPES[regionmask_cache]


class RegionLocator:
    """Find the AR6 region under a point: used for the click on the map."""

    def __init__(self, regions) -> None:
        from shapely import prepared

        self.shapes = [(str(a), prepared.prep(p)) for a, p in zip(regions.abbrevs, regions.polygons)]

    def at(self, lon: float, lat: float) -> str | None:
        """Return the abbreviation of the region that holds the point, or None (open ocean outside every region)."""
        from shapely.geometry import Point

        point = Point(lon, lat)
        for abbrev, shape in self.shapes:
            if shape.contains(point):
                return abbrev
        return None


def region_order(regions, region_set: str = "all") -> list[str]:
    """Return the AR6 abbreviations of one region set, in the regionmask order (land: ar6.land)."""
    import regionmask

    abbrevs = [str(a) for a in regions.abbrevs]
    if region_set == "all":
        return abbrevs
    land = {str(a) for a in regionmask.defined_regions.ar6.land.abbrevs}
    return [a for a in abbrevs if (a in land) == (region_set == "land")]


def draw_map(ax: plt.Axes, cax: plt.Axes, spec: MapSpec, regions, shown: set[str]) -> list:
    """Draw a MapSpec on a cartopy axis with its colour bar or legend in cax; return the region artists by abbreviation."""
    import cartopy.crs as ccrs

    norm = (spec.norm if spec.norm is not None else Normalize(spec.vmin, spec.vmax)) if spec.kind == "numeric" else None
    for abbrev, poly in zip(regions.abbrevs, regions.polygons):
        abbrev = str(abbrev)
        v = spec.values.get(abbrev, np.nan)
        if abbrev not in shown:
            face, hatch = "#f1f0ec", None
        elif spec.kind == "category":
            face, hatch = spec.styles.get(v, spec.styles[metrics.NO_DATA])
        elif np.isfinite(v):
            face = spec.cmap(norm(v))
            hatch = ".." if spec.stipple is not None and bool(spec.stipple.get(abbrev, False)) else None
        else:
            face, hatch = hp.MISSING, hp.MISSING_HATCH
        ax.add_geometries([poly], crs=ccrs.PlateCarree(), facecolor=face, hatch=hatch or None,
                          edgecolor=hp.INK_2, linewidth=0.3)
    ax.set_global()
    ax.spines["geo"].set_edgecolor(hp.GRID)
    hp._region_hover(ax, regions, spec.hover)
    cax.clear()
    if spec.kind == "numeric":
        cax.figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=spec.cmap), cax=cax, orientation="horizontal",
                            label=spec.label, ticks=spec.ticks)
        cax.tick_params(labelsize=7)
        cax.xaxis.label.set_size(8)
        return []
    cax.set_axis_off()
    present = [c for c in spec.styles if (spec.values == c).any()]
    handles = [Patch(facecolor=spec.styles[c][0], hatch=spec.styles[c][1], edgecolor=hp.INK_2, linewidth=0.3,
                     label=f"{c} ({int((spec.values == c).sum())})") for c in present]
    cax.legend(handles=handles, frameon=False, fontsize=7, ncol=3, loc="center")
    return []


# --- guards -----------------------------------------------------------------------------------


def selection(esm: str | None = None, variable: str | None = None, run: str | None = None,
              region: str | None = None, layer: str | None = None) -> dict[str, str]:
    """Return the selection of an Outcome; the family follows from the run table."""
    family = next((s.family for s in inputs.RUNS if s.esm == esm and s.run == run), None)
    items = {"model": esm, "variable": variable, "family": family, "run": run, "region": region, "layer": layer}
    return {key: str(v) for key, v in items.items() if v is not None}


def status_of(results: Results, esm: str | None, variable: str | None, run: str | None) -> tuple[str, str]:
    """Return (status, reason) of one ESM x run x variable."""
    if esm is None or variable is None or run is None:
        return "missing", "no usable combination is selected; tick 'show all combinations' to see the others"
    a = results.availability
    row = a[(a.esm == esm) & (a.run == run) & (a.variable == variable)]
    if row.empty:
        return "missing", f"{esm} {run} is not a Stage 1 run"
    return str(row.status.iloc[0]), str(row.reason.iloc[0])


def guard(results: Results, esm: str | None, variable: str | None, run: str | None,
          region: str | None = None, layer: str | None = None) -> Outcome:
    """Return the Outcome of one selection: ok when its results exist and the region is an AR6 region."""
    sel = selection(esm, variable, run, region, layer)
    status, reason = status_of(results, esm, variable, run)
    if status not in USABLE:
        return Outcome(False, status, reason, sel)
    if region is not None and region not in results.region_names:
        return Outcome(False, "missing", f"{region} is not an AR6 region", sel)
    return Outcome(True, status, reason, sel)


# --- region explorer panels -------------------------------------------------------------------


def _segments(ds: xr.Dataset) -> list[tuple[str, int, int]]:
    return [tuple(s) for s in json.loads(ds.attrs["segments"])]


def unscored_note(ds: xr.Dataset) -> str:
    """Return what the years outside the scoring window are: not fitted (fit window 'scored') or fitted."""
    return "not fitted, not scored" if ds.attrs.get("fit_window", "chain") == "scored" else "fitted, not scored"


def plot_series(ds: xr.Dataset, r: int, ax_g: plt.Axes, ax_t: plt.Axes) -> None:
    """Plot GMT (top) and the target with every fitted form (bottom) against year, with the joins.

    Years outside the scoring window (the historical piece) are shaded grey.
    """
    years = ds.year.values
    ax_g.plot(years, ds.G, color=hp.INK_2, linewidth=0.6, alpha=0.7, label="GMT (annual)")
    ax_g.plot(years, metrics.centred_mean(ds.G.values), color=hp.INK, linewidth=1.6, label="GMT (11-yr mean)")
    ax_t.plot(years, ds.target.values[:, r], color=hp.INK_2, linewidth=0.6, alpha=0.6, label="ESM")
    for form in ds.form.values:
        ax_t.plot(years, ds.fitted.sel(form=form).values[:, r], color=FORM_COLORS[str(form)], linewidth=1.3,
                  label=str(form))
    unscored = years[ds.scored.values == 0] if "scored" in ds else years[:0]
    for ax in (ax_g, ax_t):
        for _, first, _ in _segments(ds)[1:]:
            ax.axvline(first, color=hp.INK_2, linewidth=0.7, linestyle=":")
        if unscored.size:  # the historical piece; its GMT feeds the kernel
            ax.axvspan(unscored[0] - 0.5, unscored[-1] + 0.5, color=hp.INK_2, alpha=0.08, linewidth=0)
        hp._style(ax)
    ax_g.set_ylabel("GMT (K)", fontsize=8)
    ax_t.set_ylabel(f"{ds.attrs['variable']} ({ds.attrs['units']})", fontsize=8)
    ax_t.set_xlabel("year", fontsize=8)
    ax_g.legend(frameon=False, fontsize=7, loc="upper left")
    ax_t.legend(frameon=False, fontsize=7, loc="upper left", ncol=5)
    ax_g.set_title("dotted: joins of the history chain" + (f"; grey: {unscored_note(ds)}" if unscored.size else ""),
                   fontsize=8, color=hp.INK_2, loc="left")


def plot_loop(ds: xr.Dataset, r: int, ax: plt.Axes) -> None:
    """Plot the target against GMT, both 11-year means: the ESM and every form; rising solid, declining dashed."""
    G = metrics.centred_mean(ds.G.values)
    peak = int(np.argmax(G))
    series = [("ESM", ds.target.values[:, r], hp.INK, 2.0)]
    series += [(str(f), ds.fitted.sel(form=f).values[:, r], FORM_COLORS[str(f)], 1.3) for f in ds.form.values]
    for name, y, color, lw in series:
        ys = metrics.centred_mean(y)
        ax.plot(G[:peak + 1], ys[:peak + 1], color=color, linewidth=lw, label=name)
        ax.plot(G[peak:], ys[peak:], color=color, linewidth=lw, linestyle="--")
    variable = ds.attrs["variable"]
    ax.set_xlabel("GMT (K, 11-yr mean)", fontsize=8)
    ax.set_ylabel(f"{variable} ({ds.attrs['units']}, 11-yr mean)", fontsize=8)
    ax.set_title(f"{variable} against GMT: dashed after the peak", fontsize=8, color=hp.INK_2, loc="left")
    hp._style(ax)


def plot_null(null: xr.Dataset | None, pair_row: pd.Series | None, comparison: str, column: int, ax: plt.Axes) -> None:
    """Plot the null and alternative surrogate gains of one comparison, with the observed gain and its p-value.

    column is the region index, or R for GLOBAL (the last column of the surrogate file).
    """
    from fastmip.stage1.stage import slug

    if null is None or f"null__{slug(comparison)}" not in null or pair_row is None:
        hp._message(ax, Outcome(False, "no surrogates", f"{comparison} has no surrogate sets in this run"))
        return
    g0 = null[f"null__{slug(comparison)}"].values[:, column]
    ax.hist(g0, bins=35, color=hp.SHARED, edgecolor="white", linewidth=0.4, label=f"null (truth = simpler form), S = {len(g0)}")
    alt_name = f"alt__{slug(comparison)}"
    if alt_name in null:
        ax.hist(null[alt_name].values[:, column], bins=35, color=hp.RISING, alpha=0.5, edgecolor="white",
                linewidth=0.4, label="alternative (truth = richer form)")
    ax.axvline(pair_row["gain"], color=hp.DECLINING, linewidth=2.0, label=f"observed {pair_row['gain']:.3g}")
    ax.axvline(float(np.mean(g0)), color=hp.INK, linewidth=1.0, linestyle=":", label=f"gain of noise {np.mean(g0):.3g}")
    ax.set_xlabel(f"gain, {comparison}", fontsize=8)
    ax.set_ylabel("surrogates", fontsize=8)
    ax.set_title(f"p = {pair_row['p_a']:.3f}, power {pair_row['power']:.2f}, {pair_row['resolution']}", fontsize=8,
                 color=hp.INK_2, loc="left")
    ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    hp._style(ax)


def draw_table(ax: plt.Axes, table: pd.DataFrame, title: str, unit: str) -> None:
    """Draw a ranking table in an axis: rank, configuration, value; n/a rows in grey."""
    ax.clear()
    ax.set_axis_off()
    ax.set_title(title, fontsize=9, color=hp.INK, loc="left")
    cells = []
    for r in table.itertuples():
        v = r.value
        text = (f"{v:.3g}" if isinstance(v, (float, np.floating)) and np.isfinite(v) else (str(v) if isinstance(v, str) else NA))
        cells.append([r.rank, r.configuration, text + (f" {unit}" if text not in (NA, "reference") and unit else "")])
    tab = ax.table(cellText=cells, colLabels=["rank", "configuration", "value"], loc="upper center",
                   cellLoc="left", colWidths=[0.16, 0.38, 0.46])
    tab.auto_set_font_size(False)
    tab.set_fontsize(8)
    tab.scale(1.0, 1.25)
    for (row, col), cell in tab.get_celld().items():
        cell.set_edgecolor(hp.GRID)
        if row == 0:
            cell.set_text_props(weight="bold", color=hp.INK)
            cell.set_facecolor("#f4f3ef")
        elif cells[row - 1][0] == NA:
            cell.set_text_props(color=hp.INK_2, style="italic")
        elif cells[row - 1][0].startswith("1"):
            cell.set_text_props(weight="bold")


# --- the app ----------------------------------------------------------------------------------


class Stage1App(hp._App):
    """The Stage 1 viewer: shared controls, ranking tables, map and region explorer in one figure."""

    def __init__(self, results: Results | Mapping[str, Results], regions=None,
                 initial: Mapping[str, str] | None = None, interactive: bool = False, show: bool = True,
                 log_path: Path = ERROR_LOG, headless: bool = False) -> None:
        import ipywidgets as W

        super().__init__(interactive, show, log_path, (16, 13), headless)
        self.variants = dict(results) if isinstance(results, Mapping) else {"main": results}
        self.regions = regions if regions is not None else stage1_regions(REGIONMASK_CACHE)
        self.locator = RegionLocator(self.regions)
        self.axes: dict[str, plt.Axes] | None = None
        self._updating = True
        init = {"variable": "tas", "esm": "MPI-ESM1-2-LR", "run": "esm-flat10-zec", "metric": "skill_vs_ps",
                "region": "NPO", **(initial or {})}
        self.var_w = W.Dropdown(options=list(VARIABLES), description="Variable")
        self.esm_w = W.Dropdown(description="ESM")
        self.run_w = W.Dropdown(description="Run", layout=W.Layout(width="300px"))
        self.variant_w = W.Dropdown(options=list(IRF_VARIANTS.items()), description="IRF variant",
                                    layout=W.Layout(width="260px"))
        self.metric_w = W.Dropdown(options=[(m.label + (" [secondary]" if m.secondary else ""), m.key)
                                            for m in registry.metrics_of()], description="Metric",
                                   layout=W.Layout(width="560px"))
        self.group_w = W.Dropdown(options=[(g.replace("_", " "), g) for g in registry.GROUPS], description="Regime")
        self.land_w = W.Dropdown(options=list(REGION_SETS), description="Regions")
        self.config_w = W.Dropdown(options=list(CONFIGS), value=forms.IRF, description="Configuration")
        self.a_w = W.Dropdown(options=list(CONFIGS), value=forms.IRF, description="A")
        self.b_w = W.Dropdown(options=list(CONFIGS), value=forms.PS, description="B")
        self.view_w = W.Dropdown(options=list(VIEWS.items()), description="Map view", layout=W.Layout(width="330px"))
        self.fix_w = W.Checkbox(value=False, description="fix colour range across ESMs and runs", indent=False)
        self.region_w = W.Dropdown(description="Region", layout=W.Layout(width="320px"))
        self.all_w = W.Checkbox(value=False, description="show all combinations", indent=False)
        self.var_w.value = init["variable"] if init["variable"] in VARIABLES else VARIABLES[0]
        self.metric_w.value = init["metric"]
        self._refresh(init["esm"], init["run"], init["region"])
        self._updating = False
        for w in (self.all_w, self.var_w, self.esm_w, self.variant_w, self.land_w, self.metric_w):
            w.observe(self._on_change, names="value")
        for w in (self.run_w, self.group_w, self.config_w, self.a_w, self.b_w, self.view_w, self.fix_w):
            w.observe(self.draw, names="value")
        self.region_w.observe(self._on_region, names="value")
        if self.interactive:
            self.fig.canvas.mpl_connect("button_press_event", self._on_click)

    # -- state ------------------------------------------------------------------------------

    @property
    def results(self) -> Results:
        """Return the results of the selected IRF variant (the main ones when that variant has none)."""
        return self.variants.get(self.variant_w.value, self.variants["main"])

    @property
    def metric(self) -> Metric:
        """Return the selected metric."""
        return registry.get(self.metric_w.value)

    @property
    def group(self) -> str:
        """Return the selected regime, or "all" for a metric without a regime scope."""
        return self.group_w.value if self.metric.scope == registry.REGIME else "all"

    def widget(self):
        """Return the controls, the information line and the figure as one box."""
        import ipywidgets as W

        return W.VBox([W.HBox([self.var_w, self.esm_w, self.run_w, self.variant_w]),
                       W.HBox([self.metric_w, self.group_w, self.land_w]),
                       W.HBox([self.config_w, self.a_w, self.b_w, self.view_w, self.fix_w]),
                       W.HBox([self.region_w, self.all_w]), self.info, self.out])

    def selection(self) -> dict[str, str]:
        """Return the current selection."""
        return selection(self.esm_w.value, self.var_w.value, self.run_w.value, self.region_w.value, self.metric.label)

    def _rows(self, **match: str) -> pd.DataFrame:
        a = self.results.availability
        rows = a[a.variable == self.var_w.value]
        for column, value in match.items():
            rows = rows[rows[column] == value]
        return rows

    def _refresh(self, esm: str | None = None, run: str | None = None, region: str | None = None) -> None:
        """Update the ESM, run and region menus to the variable, variant and filters, and the metric-dependent menus."""
        updating, self._updating = self._updating, True
        try:
            rows = self._rows()
            usable = list(dict.fromkeys(rows[rows.status.isin(USABLE)].esm))
            opts = ([(e if e in usable else f"{e} (no results)", e) for e in dict.fromkeys(rows.esm)]
                    if self.all_w.value else [(e, e) for e in usable])
            self._set_options(self.esm_w, opts)
            if esm in [v for _, v in self.esm_w.options]:
                self.esm_w.value = esm
            runs = self._rows(esm=self.esm_w.value)
            runs = runs if self.all_w.value else runs[runs.status.isin(USABLE)]
            self._set_options(self.run_w, [(r.run if r.status in USABLE else f"{r.run} ({r.status})", r.run)
                                           for r in runs.itertuples()])
            if run in [v for _, v in self.run_w.options]:
                self.run_w.value = run
            shown = region_order(self.regions, self.land_w.value)
            self._set_options(self.region_w, [(f"{a} – {self.results.region_names.get(a, '')}", a) for a in shown])
            if region in shown:
                self.region_w.value = region
            m = self.metric
            self.group_w.disabled = m.scope != registry.REGIME
            self.config_w.disabled = m.kind != registry.SINGLE or m.fixed_form is not None
            self.a_w.disabled = self.b_w.disabled = m.kind != registry.PAIRWISE
            self.view_w.disabled = m.kind != registry.PAIRWISE
        finally:
            self._updating = updating

    # -- drawing ----------------------------------------------------------------------------

    def _layout(self) -> None:
        self.fig.clear()
        import cartopy.crs as ccrs

        gs = self.fig.add_gridspec(4, 3, height_ratios=[1.5, 0.08, 0.55, 0.95], width_ratios=[1.45, 1.45, 1.1],
                                   hspace=0.5, wspace=0.28, left=0.05, right=0.985, top=0.93, bottom=0.05)
        tables = gs[0, 2].subgridspec(2, 1, hspace=0.35)
        self.axes = {"map": self.fig.add_subplot(gs[0, :2], projection=ccrs.Robinson()),
                     "cbar": self.fig.add_subplot(gs[1, :2]),
                     "global": self.fig.add_subplot(tables[0]), "region": self.fig.add_subplot(tables[1]),
                     "g": self.fig.add_subplot(gs[2, :2]), "t": self.fig.add_subplot(gs[3, :2]),
                     "loop": self.fig.add_subplot(gs[2, 2]), "null": self.fig.add_subplot(gs[3, 2])}

    def _pair(self) -> tuple[str, str]:
        """Return the pair (A, B) of the selection: the menus for a pairwise metric, else the strongest pair that exists."""
        if self.metric.kind == registry.PAIRWISE:
            return self.a_w.value, self.b_w.value
        have = self.results.forms_of(self.esm_w.value, self.run_w.value, self.var_w.value)
        return (forms.IRF_AOD if forms.IRF_AOD in have else forms.IRF), forms.PS

    def _units(self) -> str:
        return registry.units_label(self.metric, inputs.UNITS[self.var_w.value])

    def _limit(self, a: str | None, b: str | None) -> float | None:
        if not self.fix_w.value:
            return None
        return shared_limit(self.results, self.metric, self.var_w.value, self.group, self.config_w.value, a, b,
                            VIEWS_BY_VALUE[self.view_w.value])

    def _draw(self) -> Outcome:
        """Draw the figure of the current selection, or its status and reason."""
        esm, variable, run, region = self.esm_w.value, self.var_w.value, self.run_w.value, self.region_w.value
        outcome = guard(self.results, esm, variable, run, region, self.metric.label)
        if not outcome.ok:
            self.axes = None
            hp._message_figure(self.fig, outcome)
            return outcome
        ds = self.results.fit(esm, run, variable)
        if ds is None:
            self.axes = None
            outcome = Outcome(False, "not computed", f"no fit file for {esm} {run} {variable}", outcome.selection)
            hp._message_figure(self.fig, outcome)
            return outcome
        if self.axes is None or not self.fig.axes:
            self._layout()
        self._draw_map(outcome)
        self._draw_tables()
        self._draw_explorer(ds)
        self.fig.suptitle(f"{esm} {run} {variable} | {self.variant_w.label} | {self.metric.label}"
                          + ("" if self.metric.scope == registry.ALL else f" | {self.group.replace('_', ' ')}"),
                          fontsize=11, color=hp.INK, x=0.01, ha="left")
        return outcome

    def _draw_map(self, outcome: Outcome) -> None:
        ax = self.axes["map"]
        ax.clear()
        self._outline = []
        a, b = self._pair()
        view = VIEWS_BY_VALUE[self.view_w.value]
        spec = None
        if self.metric.kind == registry.PAIRWISE and a == b:
            note = "choose two different configurations for A and B"
        else:
            spec = map_spec(self.results, self.metric, self.esm_w.value, self.run_w.value, self.var_w.value, self.group,
                            self.config_w.value, a, b, view, self._limit(a, b))
            note = ""
        if spec is None:
            self.axes["cbar"].clear()
            self.axes["cbar"].set_axis_off()
            ax.set_global()
            ax.set_title(note or f"{self.metric.label}: no values for this selection (for example an AOD form "
                                 f"on a CO2-only run)", fontsize=9, color=hp.INK_2, loc="left")
            self._spec = None
            return
        shown = set(region_order(self.regions, self.land_w.value))
        draw_map(ax, self.axes["cbar"], spec, self.regions, shown)
        ax.set_title(spec.title + (f"\n{spec.note}" if spec.note else ""), fontsize=9, color=hp.INK, loc="left")
        self._spec = spec
        self._highlight(ax)

    def _highlight(self, ax: plt.Axes) -> None:
        """Outline the selected region on the map."""
        import cartopy.crs as ccrs

        for artist in getattr(self, "_outline", []):
            artist.remove()
        self._outline = []
        region = self.region_w.value
        for abbrev, poly in zip(self.regions.abbrevs, self.regions.polygons):
            if str(abbrev) == region:
                self._outline.append(ax.add_geometries([poly], crs=ccrs.PlateCarree(), facecolor="none",
                                                       edgecolor=hp.INK, linewidth=1.8))

    def _table_title(self, scope: str) -> str:
        g = "" if self.metric.scope == registry.ALL else f", {self.group.replace('_', ' ')}"
        return f"{scope}{g}" + (" [pairwise: each against PS]" if self.metric.kind == registry.PAIRWISE else "")

    def global_table(self) -> pd.DataFrame:
        """Return the global ranking table of the selection (the aggregate of all AR6 regions)."""
        return ranking_table(self.results, self.metric, self.esm_w.value, self.run_w.value, self.var_w.value, self.group)

    def region_table(self) -> pd.DataFrame:
        """Return the ranking table of the selected region."""
        return ranking_table(self.results, self.metric, self.esm_w.value, self.run_w.value, self.var_w.value, self.group,
                             self.region_w.value)

    def _draw_tables(self, regional_only: bool = False) -> None:
        unit = self._units()
        if not regional_only:
            draw_table(self.axes["global"], self.global_table(), self._table_title("Global (all AR6 regions)"), unit)
        draw_table(self.axes["region"], self.region_table(),
                   self._table_title(f"Region {self.region_w.value}"), unit)

    def _draw_explorer(self, ds: xr.Dataset, regional_only: bool = False) -> None:
        esm, variable, run, region = self.esm_w.value, self.var_w.value, self.run_w.value, self.region_w.value
        r = list(ds.abbrevs.values.astype(str)).index(region)
        for key in ("g", "t", "loop", "null"):
            self.axes[key].clear()
        plot_series(ds, r, self.axes["g"], self.axes["t"])
        plot_loop(ds, r, self.axes["loop"])
        a, b = self._pair()
        found = registry.pair_lookup(a, b)
        comparison = found[0] if found else f"{forms.IRF} vs {forms.PS}"
        rows = self.results.rows("pairwise", esm, run, variable)
        row = None
        if len(rows):
            sub = rows[(rows.comparison == comparison) & (rows.group == self.group) & (rows.abbrev == region)]
            row = sub.iloc[0] if len(sub) else None
        plot_null(self.results.null(esm, run, variable), row, comparison, r, self.axes["null"])
        self.info.value = self._info(ds)

    def _info(self, ds: xr.Dataset) -> str:
        esm, variable, run = self.esm_w.value, self.var_w.value, self.run_w.value
        av = self.results.availability
        av = av[(av.esm == esm) & (av.run == run) & (av.variable == variable)].iloc[0]
        taus = []
        for form in ds.form.values:
            t, ident = ds.tau.sel(form=form).values, ds.tau_identified.sel(form=form).values
            parts = [f"{v:.3g}{'' if i == 1 else '*'}" for v, i in zip(t, ident) if np.isfinite(v)]
            if str(form) in (forms.IRF, forms.IRF_AOD):
                taus.append(f"{form}: tau = {', '.join(parts) or 'none'}")
        segs = " > ".join(f"{e} {y0}–{y1}" for e, y0, y1 in _segments(ds))
        line = (f"<b>{escape(esm)} {escape(run)} {variable}</b> | {escape(segs)} | members: {av.members} | "
                f"{escape('; '.join(taus))} (* = not identified) | lags: {ds.attrs.get('lags', '?')}")
        return line + (f"<br>{escape(av.note)}" if av.note else "")

    # -- events -----------------------------------------------------------------------------

    def _on_region(self, change: dict) -> None:
        """Callback of the region menu: redraw the regional table, the explorer and the map outline."""
        if self._updating or self.axes is None:
            return self.draw()
        outcome = hp.safe(self._draw_region, self.selection(), self.log_path)
        if outcome.status == "error":
            hp._message_figure(self.fig, outcome)
            self.axes = None
        self._show()
        self.last = outcome

    def _draw_region(self) -> Outcome:
        ds = self.results.fit(self.esm_w.value, self.run_w.value, self.var_w.value)
        self._draw_tables(regional_only=True)
        self._draw_explorer(ds)
        self._highlight(self.axes["map"])
        return Outcome(True, "available", "", self.selection())

    def _on_click(self, event) -> None:
        """Callback of a click on the map: select the region under the cursor."""
        if self.axes is None or event.inaxes is not self.axes["map"] or event.xdata is None:
            return
        self.click(event.xdata, event.ydata)

    def click(self, x: float, y: float) -> str | None:
        """Select the region at map coordinates (x, y of the Robinson axis); return its abbreviation or None."""
        import cartopy.crs as ccrs

        lon, lat = ccrs.PlateCarree().transform_point(x, y, self.axes["map"].projection)
        return self.select_point(lon, lat)

    def select_point(self, lon: float, lat: float) -> str | None:
        """Select the region that holds a longitude and latitude (what a click does)."""
        abbrev = self.locator.at(lon, lat)
        if abbrev is not None and abbrev in [v for _, v in self.region_w.options]:
            self.region_w.value = abbrev
        return abbrev

    def select(self, **values: str | bool) -> Outcome:
        """Set the menus by name (variable, esm, run, variant, metric, group, land, config, a, b, view, fix, region), draw once."""
        widgets = {"variable": self.var_w, "esm": self.esm_w, "run": self.run_w, "variant": self.variant_w,
                   "metric": self.metric_w, "group": self.group_w, "land": self.land_w, "config": self.config_w,
                   "a": self.a_w, "b": self.b_w, "view": self.view_w, "fix": self.fix_w, "region": self.region_w,
                   "all": self.all_w}
        self._updating = True
        try:
            for key in ("variable", "variant", "all", "land", "metric"):
                if key in values:
                    widgets[key].value = values[key]
            self._refresh(values.get("esm"), values.get("run"), values.get("region"))
            if (values.get("esm") and self.esm_w.value != values["esm"]) or (
                    values.get("run") and self.run_w.value != values["run"]):
                self.all_w.value = True
                self._refresh(values.get("esm"), values.get("run"), values.get("region"))
            for key in ("group", "config", "a", "b", "view", "fix"):
                if key in values:
                    widgets[key].value = values[key]
        finally:
            self._updating = False
        return self.draw()


VIEWS_BY_VALUE: dict[str, str] = {v: v for v in VIEWS.values()}
