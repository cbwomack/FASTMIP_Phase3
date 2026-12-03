"""Stage 1 figures. Every function reads saved results (fit files, metric tables) and never fits.

The fig_* functions are the cross-run figures of the perfect-emulator
setup (scripts/stage1_preliminary_figures.py writes them); each takes a
viewer.Results and returns a Figure.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation, blended_transform_factory

from fastmip.stage1 import forms, inputs, metrics

# Categorical slots 1-4 of the dataviz reference palette, in fixed order per form.
FORM_COLORS: dict[str, str] = {forms.PS: "#2a78d6", forms.IRF: "#eb6834",
                               forms.PS_AOD: "#1baf7a", forms.IRF_AOD: "#eda100"}
RUN_COLORS: tuple[str, ...] = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#dddcd6"
# Expected ENR* of a residual that is pure noise: E|Z| = sqrt(2/pi).
ENR_NOISE = float(np.sqrt(2 / np.pi))
REGIMES: tuple[str, ...] = ("ramp_up", "recovery", "stabilization")


def style(ax: plt.Axes) -> None:
    """Apply recessive axes: no top or right spine, light grid behind the marks."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def region_kernels(ds: xr.Dataset, form: str = forms.IRF, n_lags: int = 40) -> np.ndarray:
    """Return w(k) (region, lag) of one fit file."""
    fit = ds.sel(form=form)
    used = np.isfinite(fit["tau"].values)
    taus = fit["tau"].values[used]
    amps = fit["amplitude"].values  # (region, term)
    cols = [0] + [i + 1 for i in np.flatnonzero(used)]
    return np.array([forms.kernel_weights(np.nan_to_num(a[cols]), taus, n_lags) for a in amps])


def plot_kernels(fits: dict[str, xr.Dataset], form: str = forms.IRF, n_lags: int = 30) -> plt.Figure:
    """Plot the fitted kernels per run (regions thin, area-weighted mean bold) and tau with its bootstrap range."""
    fig, axes = plt.subplots(1, len(fits) + 1, figsize=(3.2 * (len(fits) + 1), 3.0),
                             gridspec_kw={"width_ratios": [1] * len(fits) + [0.8]})
    k = np.arange(n_lags)
    for i, (run, ds) in enumerate(fits.items()):
        ax = axes[i]
        w = region_kernels(ds, form, n_lags)
        for row in w:
            ax.plot(k[1:], row[1:], color=GRID, linewidth=0.8)
        mean = ds["area_weight"].values @ w
        ax.plot(k[1:], mean[1:], color=RUN_COLORS[i], linewidth=2)
        a0 = ds["area_weight"].values @ ds["amplitude"].sel(form=form).values[:, 0]
        ax.set_title(f"{run}\narea-mean a0 = {a0:.2f}, w(0) = {mean[0]:.2f}", fontsize=9, color=INK)
        ax.set_xlabel("lag k (years)", fontsize=8, color=INK_2)
        if i == 0:
            ax.set_ylabel("w(k), k >= 1", fontsize=8, color=INK_2)
        style(ax)
    ax = axes[-1]
    for i, (run, ds) in enumerate(fits.items()):
        fit = ds.sel(form=form)
        for d in np.flatnonzero(np.isfinite(fit["tau"].values)):
            t, lo, hi = (float(fit[v].values[d]) for v in ("tau", "tau_p05", "tau_p95"))
            ax.errorbar(i, t, yerr=[[t - lo], [hi - t]], fmt="o", color=RUN_COLORS[i], markersize=6,
                        capsize=3, linewidth=2)
    ax.set_yscale("log")
    ax.set_ylim(1, 1000)
    for edge in (10, 100):
        ax.axhline(edge, color=INK_2, linewidth=0.6, linestyle=":")
    ax.set_xticks(range(len(fits)), list(fits), rotation=30, ha="right", fontsize=7)
    ax.set_xlim(-0.5, len(fits) - 0.5)
    ax.set_title("shared tau (5-95% bootstrap)", fontsize=9, color=INK)
    ax.set_ylabel("tau (years)", fontsize=8, color=INK_2)
    style(ax)
    fig.tight_layout()
    return fig


def plot_skill(errors: pd.DataFrame, form: str = forms.IRF, groups: Sequence[str] = REGIMES) -> plt.Figure:
    """Plot the skill of one form against PS per regime and run: every region a dot, the median a bar."""
    runs = list(dict.fromkeys(errors["run"]))
    fig, axes = plt.subplots(1, len(runs), figsize=(3.2 * len(runs), 3.0), sharey=True)
    rng = np.random.default_rng(0)
    for ax, run in zip(np.atleast_1d(axes), runs):
        sub = errors[(errors.run == run) & (errors.form == form)]
        for j, group in enumerate(groups):
            s = sub[sub.group == group]["skill_vs_ps"].dropna().values
            if s.size == 0:
                ax.text(j, 0, "no years", ha="center", fontsize=7, color=INK_2)
                continue
            ax.scatter(j + rng.uniform(-0.18, 0.18, s.size), s, s=9, color=FORM_COLORS[form], alpha=0.6,
                       linewidths=0)
            ax.hlines(np.median(s), j - 0.3, j + 0.3, color=INK, linewidth=2)
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_xticks(range(len(groups)), [g.replace("_", " ") for g in groups], fontsize=8)
        ax.set_title(run, fontsize=9, color=INK)
        style(ax)
    np.atleast_1d(axes)[0].set_ylabel(f"skill of {form} vs PS (1 - MSE ratio)", fontsize=8, color=INK_2)
    fig.tight_layout()
    return fig


def plot_enr(enr: pd.DataFrame, groups: Sequence[str] = REGIMES + ("early", "late"),
             stat: str = "enr_mean") -> plt.Figure:
    """Plot ENR* per group, form and run: median over regions, bar = interquartile range.

    The dotted line is E|Z| = 0.80, the ENR* of a residual that is pure noise.
    """
    runs = list(dict.fromkeys(enr["run"]))
    form_list = [f for f in FORM_COLORS if f in set(enr["form"])]
    fig, axes = plt.subplots(1, len(runs), figsize=(3.4 * len(runs), 3.0), sharey=True)
    for ax, run in zip(np.atleast_1d(axes), runs):
        sub = enr[enr.run == run]
        for f_i, form in enumerate(form_list):
            offset = (f_i - (len(form_list) - 1) / 2) * 0.22
            for j, group in enumerate(groups):
                v = sub[(sub.form == form) & (sub.group == group)][stat].dropna().values
                if v.size == 0:
                    continue
                q1, med, q3 = np.percentile(v, [25, 50, 75])
                ax.vlines(j + offset, q1, q3, color=FORM_COLORS[form], linewidth=2)
                ax.plot(j + offset, med, "o", color=FORM_COLORS[form], markersize=6,
                        markeredgecolor="white", markeredgewidth=1.5, label=form if j == 0 else None)
        ax.axhline(ENR_NOISE, color=INK_2, linewidth=0.8, linestyle=":")
        ax.set_xticks(range(len(groups)), [g.replace("_", " ") for g in groups], rotation=30, ha="right", fontsize=8)
        ax.set_title(run, fontsize=9, color=INK)
        style(ax)
    first = np.atleast_1d(axes)[0]
    first.set_ylabel(f"ENR* ({stat.replace('enr_', '')} over 20-year windows)", fontsize=8, color=INK_2)
    first.legend(frameon=False, fontsize=8, loc="upper left",
                 handles=first.get_legend_handles_labels()[0]
                 + [plt.Line2D([], [], color=INK_2, linewidth=0.8, linestyle=":")],
                 labels=first.get_legend_handles_labels()[1] + ["pure noise, E|Z| = 0.80"])
    fig.tight_layout()
    return fig


def plot_hysteresis(fits: dict[str, xr.Dataset], regions: Sequence[str],
                    form_list: Sequence[str] = (forms.PS, forms.IRF)) -> plt.Figure:
    """Plot the target against GMT (both 11-year means) per run and region: ESM and fits, rising solid, falling dashed."""
    fig, axes = plt.subplots(len(regions), len(fits), figsize=(3.2 * len(fits), 2.7 * len(regions)),
                             squeeze=False)
    for c, (run, ds) in enumerate(fits.items()):
        G = metrics.centred_mean(ds["G"].values)
        peak = int(np.argmax(G))
        abbrevs = list(ds["abbrevs"].values)
        for r_i, region in enumerate(regions):
            ax = axes[r_i, c]
            r = abbrevs.index(region)
            series = [("ESM", ds["target"].values[:, r], INK, 2.0)]
            series += [(f, ds["fitted"].sel(form=f).values[:, r], FORM_COLORS[f], 1.6) for f in form_list]
            for name, y, color, lw in series:
                ys = metrics.centred_mean(y)
                ax.plot(G[:peak + 1], ys[:peak + 1], color=color, linewidth=lw, label=name)
                ax.plot(G[peak:], ys[peak:], color=color, linewidth=lw, linestyle="--")
            h = ds.attrs.get("run", run)
            ax.set_title(f"{region}, {h}", fontsize=9, color=INK)
            if c == 0:
                ax.set_ylabel(f"{ds.attrs['variable']} ({ds.attrs['units']}, 11-yr mean)", fontsize=8, color=INK_2)
            if r_i == len(regions) - 1:
                ax.set_xlabel("GMT (K, 11-yr mean)", fontsize=8, color=INK_2)
            style(ax)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left", title="solid: rising, dashed: falling",
                      title_fontsize=7)
    fig.tight_layout()
    return fig


def plot_gain_null(results, esm: str, runs: Sequence[str], pairwise: pd.DataFrame,
                   comparison: str = f"{forms.IRF} vs {forms.PS}", variable: str = "tas") -> plt.Figure:
    """Plot the observed gain per region against its null surrogates and the gain that noise alone gives.

    Grey bar: the 95% range of the null (truth = the simpler form plus
    noise). Dash: the null mean, the gain of overfitting. Dot: the
    observed gain; filled where the Benjamini-Hochberg flag (FDR 0.10,
    descriptive) marks A as detectably better than noise gives.
    """
    from fastmip.stage1.stage import slug

    fig, axes = plt.subplots(len(runs), 1, figsize=(11, 2.4 * len(runs)), sharex=True, squeeze=False)
    for ax, run in zip(axes[:, 0], runs):
        with xr.open_dataset(results / "fits" / f"{esm}_{run}_{variable}_surrogates.nc") as ds:
            null = ds[f"null__{slug(comparison)}"].values[:, :-1]
            abbrevs = [str(a) for a in ds["abbrevs"].values[:-1]]
        a = pairwise[(pairwise.run == run) & (pairwise.comparison == comparison) & (pairwise.group == "all")
                     & (pairwise.region < len(abbrevs))].set_index("region").sort_index()
        x = np.arange(len(abbrevs))
        lo, hi = np.percentile(null, [2.5, 97.5], axis=0)
        observed = a["gain"].values
        det = a["det_a"].values.astype(bool)
        color = FORM_COLORS[forms.IRF]
        ax.vlines(x, lo, hi, color=GRID, linewidth=4, label="null, 95% range")
        ax.plot(x, null.mean(axis=0), "_", color=INK_2, markersize=9, label="null mean (gain of noise)")
        ax.plot(x[~det], observed[~det], "o", markerfacecolor="white", markeredgecolor=color, markersize=6,
                label="observed, not flagged")
        ax.plot(x[det], observed[det], "o", color=color, markeredgecolor="white", markersize=7,
                label="observed, flagged (BH 0.10)")
        ax.set_title(f"{run}: {det.sum()} of {len(x)} regions flagged", fontsize=9, color=INK)
        ax.set_ylabel(f"{comparison} gain", fontsize=8, color=INK_2)
        style(ax)
    axes[-1, 0].set_xticks(x, abbrevs, rotation=90, fontsize=7)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


# --- cross-run figures of the perfect-emulator setup ------------------------------------------

VARIABLES: tuple[str, ...] = ("tas", "pr")
MEMORY = f"{forms.IRF} vs {forms.PS}"
DETECT_LEVEL = 0.10  # one raw test for the GLOBAL row, as the BH level of the regions
MUTED, BASELINE = "#898781", "#c3c2b7"
ESM_SHORT: dict[str, str] = {"ACCESS-ESM1-5": "ACCESS", "MPI-ESM1-2-LR": "MPI", "IPSL-CM6A-LR": "IPSL"}
FAMILY_ORDER: tuple[str, ...] = (inputs.CO2, inputs.SSP)
RUN_ORDER: tuple[str, ...] = ("esm-flat10", "esm-flat10-zec", "esm-flat10-cdr", "esm-1pct-brch-750PgC",
                              "esm-1pct-brch-1000PgC", "esm-1pct-brch-2000PgC", "1pctCO2-cdr", "ssp119", "ssp534-over")
ESM_ORDER: tuple[str, ...] = tuple(dict.fromkeys(s.esm for s in inputs.RUNS))
FAMILY_NAMES: dict[str, str] = {inputs.CO2: "CO$_2$-only", inputs.SSP: "SSP"}
# Blue is PS, so "IRF = PS" (no term kept) is blue in every figure; PS better (absent with nested fits) is dark blue.
CLASS_ORDER: tuple[str, ...] = (metrics.DETECT_A, metrics.DETECT_B, metrics.RESOLVABLE, metrics.UNRESOLVABLE,
                                metrics.NOT_DETECTABLE)
CLASS_COLORS: dict[str, str] = {metrics.DETECT_A: FORM_COLORS[forms.IRF], metrics.DETECT_B: "#104281",
                                metrics.RESOLVABLE: BASELINE, metrics.UNRESOLVABLE: MUTED,
                                metrics.NOT_DETECTABLE: FORM_COLORS[forms.PS]}
NO_TERM = f"no term kept ({forms.IRF} = {forms.PS})"
# A kernel that leads GMT: dark orange, validated against the IRF orange and the PS blue (CVD ΔE >= 17.7).
LEAD_COLOR = "#9c3a12"
# One-hue OKLCH steps, light to dark (monotone L, ΔL >= 0.06): ESM counts in the IRF orange, the effect size in
# violet, which no form uses.
STEP_ORANGE: tuple[str, ...] = ("#ffe0d6", "#feb196", "#f87f53", "#d55e30", "#a64a26", "#7a361c")
STEP_VIOLET: tuple[str, ...] = ("#d9dbfe", "#a9a8fc", "#7e78e7", "#5a49c6", "#382a83")
EFFECT_LEVELS: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 1.5)  # E / sigma_20 bins of Fig 3; the top bin is open
ESM_SHARE = 0.5  # an ESM detects the gain in a region when at least this share of its counted runs flags it
# The ESM count uses one experiment family, which every ESM ran, so that no ESM is judged on other experiments.
ESM_FAMILY: str | None = inputs.SSP


@dataclass(frozen=True)
class RunRow:
    """One ESM x run of the cross-run figures, with what orders and labels it."""

    esm: str
    run: str
    family: str
    main: bool
    members: tuple[int, ...]  # member count of each period of the scored years, in time order (tas, else pr)

    @property
    def label(self) -> str:
        """Return the row label: run, short ESM name and the member count of each period (25→5→1)."""
        return f"{self.run}, {short(self.esm)} ({'→'.join(map(str, self.members))})"

    @property
    def order(self) -> tuple[int, int, int]:
        """Return the sort key: family, experiment, ESM (unknown names last)."""
        def index(seq: Sequence[str], x: str) -> int:
            return seq.index(x) if x in seq else len(seq)
        return index(FAMILY_ORDER, self.family), index(RUN_ORDER, self.run), index(ESM_ORDER, self.esm)


def short(esm: str) -> str:
    """Return the short ESM name of the figures."""
    return ESM_SHORT.get(esm, esm)


def flags(values: pd.Series) -> np.ndarray:
    """Return a bool array from a saved flag column (bool, or 'True'/'False' text next to NaN)."""
    return values.map(lambda v: str(v) == "True").to_numpy(bool)


def tint(color: str, amount: float) -> tuple[float, float, float]:
    """Return the colour mixed with white: amount 0 is the colour, 1 is white."""
    return tuple(c + (1 - c) * amount for c in to_rgb(color))


def panel_letter(ax: plt.Axes, letter: str) -> None:
    """Write a bold panel letter above the top-left corner of an axis."""
    ax.text(0.0, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK,
            ha="left", va="bottom")


def member_periods(ds: xr.Dataset) -> list[tuple[int, int, int]]:
    """Return (first year, last year, member count) of each period of constant member count in the scored years."""
    scored = ds.scored.values.astype(bool) if "scored" in ds else np.ones(ds.year.size, bool)
    years, n = ds.year.values[scored], ds.n_T.values[scored].astype(int)
    starts = np.flatnonzero(np.r_[True, n[1:] != n[:-1]])
    ends = np.r_[starts[1:] - 1, n.size - 1]
    return [(int(years[s]), int(years[e]), int(n[s])) for s, e in zip(starts, ends)]


def run_rows(results, main_only: bool = True) -> list[RunRow]:
    """Return the ESM x run rows that have results, in figure order (CO2-only, then SSP)."""
    errors = results.table("errors")
    rows = []
    for esm, run in errors[["esm", "run"]].drop_duplicates().itertuples(index=False):
        ds = next((d for d in (results.fit(esm, run, v) for v in VARIABLES) if d is not None), None)
        if ds is None:
            continue
        members = tuple(n for _, _, n in member_periods(ds))
        rows.append(RunRow(esm, run, str(ds.attrs.get("family", "")), bool(int(ds.attrs.get("main_analysis", 1))),
                           members))
    return sorted((r for r in rows if r.main or not main_only), key=lambda r: r.order)


def pair_frame(results, row: RunRow, variable: str, comparison: str = MEMORY, group: str = "all") -> pd.DataFrame:
    """Return the pairwise rows of one run, comparison and group (regions and GLOBAL)."""
    t = results.rows("pairwise", row.esm, row.run, variable)
    if t.empty:
        return t
    return t[(t.comparison == comparison) & (t.group == group)]


def null_range(results, row: RunRow, variable: str, comparison: str, global_row: pd.Series) -> tuple[float, float]:
    """Return the 5-95% range of the GLOBAL null gains; mean +- 1.645 sd when the surrogate file is missing."""
    from fastmip.stage1.stage import slug

    ds = results.null(row.esm, row.run, variable)
    key = f"null__{slug(comparison)}"
    if ds is not None and key in ds:
        lo, hi = np.percentile(ds[key].values[:, -1], [5, 95])
        return float(lo), float(hi)
    return (global_row.null_mean - 1.645 * global_row.null_sd, global_row.null_mean + 1.645 * global_row.null_sd)


def row_axis(ax: plt.Axes, rows: Sequence[RunRow]) -> None:
    """Set the row axis: one tick per run, top to bottom, a hairline between the families.

    The panels share the y axis, so only the left panel shows the labels.
    """
    ax.set_yticks(np.arange(len(rows)), [r.label for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0, labelsize=8, colors=INK)
    ax.grid(axis="y", visible=False)
    for i in range(1, len(rows)):
        if rows[i].family != rows[i - 1].family:
            ax.axhline(i - 0.5, color=INK_2, linewidth=0.6)


def family_labels(ax: plt.Axes, rows: Sequence[RunRow], pad: float = 6.0) -> None:
    """Name each family block (CO2-only, SSP) with a bracket line and text pad points right of the axis."""
    base = blended_transform_factory(ax.transAxes, ax.transData)
    line = base + ScaledTranslation(pad / 72, 0, ax.figure.dpi_scale_trans)
    text = base + ScaledTranslation((pad + 3) / 72, 0, ax.figure.dpi_scale_trans)
    start = 0
    for i in range(1, len(rows) + 1):
        if i < len(rows) and rows[i].family == rows[start].family:
            continue
        top, bottom = start - 0.35, i - 0.65
        ax.plot([1, 1], [top, bottom], transform=line, color=INK_2, linewidth=0.8, clip_on=False)
        ax.text(1, (top + bottom) / 2, FAMILY_NAMES.get(rows[start].family, rows[start].family), transform=text,
                rotation=270, ha="left", va="center", fontsize=8, color=INK, clip_on=False)
        start = i


def row_figure(rows: Sequence[RunRow], n_panels: int, width: float, **kwargs) -> tuple[plt.Figure, np.ndarray]:
    """Return a figure with n_panels side by side that share the run rows."""
    fig, axes = plt.subplots(1, n_panels, figsize=(width, 0.24 * len(rows) + 1.5), sharey=True, **kwargs)
    return fig, np.atleast_1d(axes)


def fig_gain_vs_noise(results, comparison: str = MEMORY, level: float = DETECT_LEVEL) -> plt.Figure:
    """Plot the GLOBAL gain of each run against the gain that noise alone gives (null surrogates).

    Grey bar: 5-95% of the null gains; tick: the null mean; dot: the
    observed gain, filled where its surrogate p-value is at most level.
    The connector is the debiased gain.
    """
    rows = run_rows(results)
    a, b = comparison.split(" vs ")
    color = FORM_COLORS[a]
    fig, axes = row_figure(rows, 2, 8.6)
    for p, (ax, variable) in enumerate(zip(axes, VARIABLES)):
        low = 0.0
        for i, row in enumerate(rows):
            g = pair_frame(results, row, variable, comparison)
            g = g[g.abbrev == metrics.GLOBAL]
            if g.empty:
                continue
            g = g.iloc[0]
            lo, hi = null_range(results, row, variable, comparison, g)
            low = min(low, lo, g.null_mean, g.gain)
            ax.hlines(i, lo, hi, color=GRID, linewidth=6)
            ax.plot([g.null_mean, g.gain], [i, i], color=INK_2, linewidth=0.8)
            ax.plot(g.null_mean, i, "|", color=INK_2, markersize=10, markeredgewidth=1.6, clip_on=False)
            filled = g.p_a <= level
            ax.plot(g.gain, i, "o", markersize=7, color=color, markerfacecolor=color if filled else "white",
                    markeredgecolor="white" if filled else color, markeredgewidth=1.5 if filled else 1.2,
                    clip_on=False)
        # The left spine is zero; a zero line is needed only where a gain is negative (possible in variants).
        if low < 0:
            ax.axvline(0, color=INK_2, linewidth=0.8)
        ax.set_xlim(left=1.05 * low)
        ax.set_xlabel(f"gain of {a} over {b} (1 − MSE$_{{{a}}}$ / MSE$_{{{b}}}$)", fontsize=8, color=INK_2)
        ax.set_title(variable, fontsize=9, color=INK)
        style(ax)
        row_axis(ax, rows)
        panel_letter(ax, "ab"[p])
    family_labels(axes[-1], rows)
    handles = [Line2D([], [], marker="o", linestyle="", color=color, markeredgecolor="white", markersize=7,
                      label=f"observed, p ≤ {level:.2f}"),
               Line2D([], [], marker="o", linestyle="", color=color, markerfacecolor="white", markersize=7,
                      label=f"observed, p > {level:.2f}"),
               Line2D([], [], marker="|", linestyle="", color=INK_2, markersize=10, markeredgewidth=1.6,
                      label="null mean (gain of noise)"),
               Line2D([], [], color=GRID, linewidth=6, label="null, 5–95%")]
    fig.legend(handles=handles, frameon=False, fontsize=8, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def class_counts(results, rows: Sequence[RunRow], variable: str, comparison: str = MEMORY) -> pd.DataFrame:
    """Return the number of regions per detectability class (rows: runs, columns: CLASS_ORDER)."""
    counts = []
    for row in rows:
        t = pair_frame(results, row, variable, comparison)
        t = t[t.abbrev != metrics.GLOBAL] if len(t) else t
        vc = t.resolution.value_counts() if len(t) else pd.Series(dtype=int)
        counts.append([int(vc.get(c, 0)) for c in CLASS_ORDER])
    return pd.DataFrame(counts, index=[r.label for r in rows], columns=list(CLASS_ORDER))


def fig_detectability_budget(results, comparison: str = MEMORY) -> plt.Figure:
    """Plot how the AR6 regions of each run split into the detectability classes of one comparison."""
    rows = run_rows(results)
    a, b = comparison.split(" vs ")
    names = {metrics.DETECT_A: f"detectable, {a} better", metrics.DETECT_B: f"detectable, {b} better",
             metrics.RESOLVABLE: "not detected, resolvable (MDE ≤ σ$_{20}$)",
             metrics.UNRESOLVABLE: "not resolvable (MDE > σ$_{20}$)",
             metrics.NOT_DETECTABLE: NO_TERM if comparison == MEMORY else "no MDE"}
    fig, axes = row_figure(rows, 2, 8.6)
    present: set[str] = set()
    n_regions = 0
    for p, (ax, variable) in enumerate(zip(axes, VARIABLES)):
        counts = class_counts(results, rows, variable, comparison)
        n_regions = max(n_regions, int(counts.sum(axis=1).max()))
        left = np.zeros(len(rows))
        for c in CLASS_ORDER:
            v = counts[c].to_numpy(float)
            if v.sum() == 0:
                continue
            present.add(c)
            ax.barh(np.arange(len(rows)), v, left=left, height=0.62, color=CLASS_COLORS[c], edgecolor="white",
                    linewidth=1.0)
            left += v
        ax.set_xlabel("number of AR6 regions", fontsize=8, color=INK_2)
        ax.set_title(variable, fontsize=9, color=INK)
        style(ax)
        ax.grid(axis="x", visible=False)
        row_axis(ax, rows)
        panel_letter(ax, "ab"[p])
    family_labels(axes[-1], rows)
    for ax in axes:
        ax.set_xlim(0, n_regions)
    handles = [Patch(facecolor=CLASS_COLORS[c], edgecolor="none", label=names[c]) for c in CLASS_ORDER if c in present]
    fig.legend(handles=handles, frameon=False, fontsize=8, loc="lower center", ncol=len(handles))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def memory_by_region(results, variable: str, comparison: str = MEMORY, esm_share: float = ESM_SHARE,
                     esm_family: str | None = ESM_FAMILY) -> pd.DataFrame:
    """Return per AR6 region how often the gain is BH-flagged across the main runs, and its median E / sigma_20.

    share, effect, n_runs: over all main runs. n_esm: the number of ESMs
    that flag the region in at least esm_share of their main runs of
    esm_family (None: all families), so an ESM with many runs counts once
    and every ESM is judged on the same experiment family. n_esms: the
    ESMs with runs of that family.
    """
    frames = []
    for row in run_rows(results):
        t = pair_frame(results, row, variable, comparison)
        if t.empty:
            continue
        t = t[t.abbrev != metrics.GLOBAL]
        frames.append(pd.DataFrame({"esm": row.esm, "family": row.family, "abbrev": t.abbrev.values,
                                    "flag": flags(t.det_a), "effect": t.effect_over_sigma20.values}))
    if not frames:
        return pd.DataFrame(columns=["share", "n_esm", "n_esms", "effect", "n_runs"])
    allf = pd.concat(frames, ignore_index=True)
    out = allf.groupby("abbrev").agg(share=("flag", "mean"), effect=("effect", "median"), n_runs=("flag", "size"))
    counted = allf if esm_family is None else allf[allf.family == esm_family]
    per_esm = counted.groupby(["abbrev", "esm"]).flag.mean()
    out["n_esm"] = (per_esm >= esm_share).groupby(level="abbrev").sum().reindex(out.index, fill_value=0).astype(int)
    out["n_esms"] = per_esm.groupby(level="abbrev").size().reindex(out.index, fill_value=0).astype(int)
    return out


def steps(colors: Sequence[str], n: int) -> ListedColormap:
    """Return n colours spread evenly over a light-to-dark step ramp."""
    return ListedColormap([colors[int(i)] for i in np.round(np.linspace(0, len(colors) - 1, n))])


def fig_memory_maps(results, comparison: str = MEMORY, regions=None) -> plt.Figure:
    """Map, per AR6 region, how many ESMs detect the gain and its median size, in discrete steps.

    Rows: tas and pr. Left: the number of ESMs whose ESM_FAMILY runs flag
    the region (Benjamini-Hochberg, FDR 0.10) in at least ESM_SHARE of the
    runs. Right: median effect E over sigma_20 over all main runs, in the
    EFFECT_LEVELS bins.
    """
    import cartopy.crs as ccrs

    from fastmip.stage1 import viewer

    regions = regions if regions is not None else viewer.stage1_regions(viewer.REGIONMASK_CACHE)
    a = comparison.split(" vs ")[0]
    data = {v: d for v in VARIABLES if len(d := memory_by_region(results, v, comparison))}
    n_esms = max(int(d.n_esms.max()) for d in data.values())
    esm_norm = BoundaryNorm(np.arange(n_esms + 2) - 0.5, n_esms + 1)
    effect_norm = BoundaryNorm(EFFECT_LEVELS, len(EFFECT_LEVELS), extend="max")
    family = FAMILY_NAMES.get(ESM_FAMILY, "main") if ESM_FAMILY else "main"
    columns = (("n_esm", steps(STEP_ORANGE, n_esms + 1), esm_norm, list(range(n_esms + 1)),
                f"ESMs (of {n_esms}) with a detectable {a} gain in ≥ {ESM_SHARE:.0%} of their {family} runs"),
               ("effect", steps(STEP_VIOLET, len(EFFECT_LEVELS)), effect_norm, list(EFFECT_LEVELS),
                "median effect E / σ$_{20}$ over all main runs"))
    fig = plt.figure(figsize=(10, 0.3 + 2.75 * len(data)))
    gs = fig.add_gridspec(len(data) + 1, 2, height_ratios=[1] * len(data) + [0.05], hspace=0.12, wspace=0.05)
    caxes = [fig.add_subplot(gs[len(data), c]) for c in range(2)]
    letters = iter("abcd")
    for r, variable in enumerate(data):
        for c, (column, cmap, norm, ticks, label) in enumerate(columns):
            ax = fig.add_subplot(gs[r, c], projection=ccrs.Robinson())
            values = data[variable][column].astype(float)
            spec = viewer.MapSpec(values, "numeric", label, "", cmap, norm=norm, ticks=ticks)
            viewer.draw_map(ax, caxes[c], spec, regions, set(values.index))
            panel_letter(ax, next(letters))
            if c == 0:
                ax.text(-0.04, 0.5, variable, transform=ax.transAxes, rotation=90, fontsize=9, color=INK,
                        ha="right", va="center")
    for cax in caxes:
        cax.xaxis.label.set_color(INK_2)
        cax.tick_params(colors=INK_2)
    fig.subplots_adjust(left=0.04, right=0.98, top=0.96, bottom=0.08)
    return fig


def aod_rows(results) -> list[RunRow]:
    """Return the main runs that have the AOD forms."""
    return [r for r in run_rows(results) if forms.IRF_AOD in results.forms_of(r.esm, r.run, "tas")]


def order_values(results, row: RunRow, variable: str, effect: str, regional: bool = False) -> pd.DataFrame:
    """Return the gain of an effect (memory or forcing) in both orders: GLOBAL, or the regions."""
    t = results.rows("orders", row.esm, row.run, variable)
    t = t[(t.effect == effect) & (t.quantity == "gain") & (t.group == "all")]
    return t[t.abbrev != metrics.GLOBAL] if regional else t[t.abbrev == metrics.GLOBAL]


def fig_memory_aerosol_overlap(results) -> plt.Figure:
    """Plot the memory and aerosol gains in both orders for the SSP runs with the AOD forms.

    a, b: GLOBAL gains; a light bar is the gain when the effect is added
    second. Below each bar panel, one panel per scenario: the regional
    aerosol gain added second against added first; points below the 1:1
    line lose part of their aerosol gain to the kernel.
    """
    rows = aod_rows(results)
    if not rows:
        raise ValueError("No main run has the AOD forms.")
    scenarios = list(dict.fromkeys(r.run for r in rows))
    mem, aer = FORM_COLORS[forms.IRF], FORM_COLORS[forms.PS_AOD]
    bars = (("memory", "order_1", mem, f"memory added first ({forms.IRF} vs {forms.PS})"),
            ("memory", "order_2", tint(mem, 0.55), f"memory added second ({forms.IRF_AOD} vs {forms.PS_AOD})"),
            ("forcing", "order_1", aer, f"aerosol added first ({forms.PS_AOD} vs {forms.PS})"),
            ("forcing", "order_2", tint(aer, 0.55), f"aerosol added second ({forms.IRF_AOD} vs {forms.IRF})"))
    n_s = len(scenarios)
    fig = plt.figure(figsize=(12, 7.6))
    gs = fig.add_gridspec(2, len(VARIABLES) * n_s, height_ratios=[1.0, 1.0])
    letters = iter("abcdefghijkl")
    x = np.arange(len(rows))
    width = 0.2
    bar_axes = [fig.add_subplot(gs[0, p * n_s:(p + 1) * n_s]) for p in range(len(VARIABLES))]
    for ax, variable in zip(bar_axes, VARIABLES):
        for j, (effect, order, color, label) in enumerate(bars):
            v = []
            for row in rows:
                o = order_values(results, row, variable, effect)
                v.append(float(o[order].iloc[0]) if len(o) else np.nan)
            ax.bar(x + (j - 1.5) * width, v, width=width, color=color, edgecolor="white",
                   linewidth=1.0, label=label)
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_xticks(x, [r.label for r in rows], fontsize=7, rotation=30, ha="right")
        ax.set_ylabel("GLOBAL gain (1 − MSE ratio)", fontsize=8, color=INK_2)
        ax.set_title(variable, fontsize=9, color=INK)
        style(ax)
        ax.grid(axis="x", visible=False)
        panel_letter(ax, next(letters))

    for p, variable in enumerate(VARIABLES):
        regional = {s: [order_values(results, row, variable, "forcing", regional=True)
                        for row in rows if row.run == s] for s in scenarios}
        v = np.concatenate([t[["order_1", "order_2"]].to_numpy(float).ravel() for ts in regional.values() for t in ts])
        lo, hi = min(0.0, float(np.nanmin(v, initial=0))), max(0.0, float(np.nanmax(v, initial=0)))
        pad = 0.04 * (hi - lo) or 0.05  # a variable without results keeps a non-empty axis
        for c, scenario in enumerate(scenarios):
            ax = fig.add_subplot(gs[1, p * n_s + c])
            for t in regional[scenario]:
                ax.plot(t.order_1, t.order_2, "o", color=aer, markersize=4, alpha=0.75,
                        markeredgecolor="white", markeredgewidth=0.5)
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=INK_2, linewidth=0.8, linestyle="--")
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(f"{variable}, {scenario}", fontsize=9, color=INK)
            ax.set_xlabel(f"aerosol gain added first\n({forms.PS_AOD} vs {forms.PS})", fontsize=8, color=INK_2)
            if c == 0:
                ax.set_ylabel(f"aerosol gain added second\n({forms.IRF_AOD} vs {forms.IRF})", fontsize=8,
                              color=INK_2)
            style(ax)
            panel_letter(ax, next(letters))
    fig.legend(*bar_axes[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def ceiling_values(results, row: RunRow, variable: str, kind: str) -> pd.DataFrame:
    """Return the residual ceiling of one run (all scored years): its error-to-noise ratio or RMSE over the spread."""
    c = results.rows("ceiling", row.esm, row.run, variable)
    if c.empty:
        return c
    c = c[c.group == "all"]
    if kind == "enr":
        return c.rename(columns={"enr_noise": "value"})[["abbrev", "value"]]
    e = results.rows("errors", row.esm, row.run, variable)
    e = e[(e.form == c.ceiling_form.iloc[0]) & (e.group == "all")]
    return e.rename(columns={"rmse_over_spread": "value"})[["abbrev", "value"]]


BOX_FACE = tint(MUTED, 0.6)


def range_box(ax: plt.Axes, values: np.ndarray, y: float, height: float = 0.5) -> None:
    """Draw the spread of values at row y: box 25-75%, whiskers 5-95%, median tick, dots outside the whiskers."""
    p5, q1, med, q3, p95 = np.percentile(values, [5, 25, 50, 75, 95])
    ax.hlines([y, y], [p5, q3], [q1, p95], color=INK_2, linewidth=0.8)
    ax.vlines([p5, p95], y - height / 4, y + height / 4, color=INK_2, linewidth=0.8)
    ax.barh(y, q3 - q1, left=q1, height=height, color=BOX_FACE, edgecolor=INK_2, linewidth=0.6)
    ax.vlines(med, y - height / 2, y + height / 2, color=INK, linewidth=1.4)
    out = values[(values < p5) | (values > p95)]
    ax.scatter(out, np.full(out.size, y), s=8, color=MUTED, alpha=0.8, linewidths=0, zorder=2)


def fig_residual_ceiling(results) -> plt.Figure:
    """Plot the error of the best form (IRF+AOD, else IRF) per run against the noise floor and the inter-ESM spread.

    Box: 25-75% of the AR6 regions, whiskers 5-95%, a tick at the median,
    dots for the regions outside the whiskers; diamond: GLOBAL. a, b: RMSE
    over the noise sd of the ensemble mean (1 = a perfect emulator). c, d:
    RMSE over the inter-ESM spread (none for runs of one ESM).
    """
    rows = run_rows(results)
    panels = (("tas", "enr"), ("pr", "enr"), ("tas", "spread"), ("pr", "spread"))
    xlabels = {"enr": "RMSE / noise of the ensemble mean", "spread": "RMSE / inter-ESM spread"}
    fig, axes = row_figure(rows, 4, 12.5)
    for p, (ax, (variable, kind)) in enumerate(zip(axes, panels)):
        n_values = 0
        for i, row in enumerate(rows):
            t = ceiling_values(results, row, variable, kind)
            if t.empty:
                continue
            reg = t[t.abbrev != metrics.GLOBAL].value.to_numpy(float)
            reg = reg[np.isfinite(reg) & (reg > 0)]
            n_values += reg.size
            if reg.size:
                range_box(ax, reg, i)
            glob = t[t.abbrev == metrics.GLOBAL].value.to_numpy(float)
            if glob.size and np.isfinite(glob[0]):
                ax.plot(glob[0], i, "D", color=INK, markeredgecolor="white", markeredgewidth=1.2, markersize=6,
                        zorder=3)
        if kind == "enr":
            ax.axvline(1, color=INK_2, linewidth=0.8, linestyle="--")
        elif n_values:  # no spread before the spread step has run
            ax.set_xscale("log")
        ax.set_xlabel(xlabels[kind], fontsize=8, color=INK_2)
        ax.set_title(variable, fontsize=9, color=INK)
        style(ax)
        row_axis(ax, rows)
        panel_letter(ax, "abcd"[p])
    family_labels(axes[-1], rows)
    handles = [Patch(facecolor=BOX_FACE, edgecolor=INK_2, linewidth=0.6, label="AR6 regions, 25–75%"),
               Line2D([], [], color=INK_2, linewidth=0.8, label="5–95%"),
               Line2D([], [], marker="|", linestyle="", color=INK, markersize=9, markeredgewidth=1.4,
                      label="median"),
               Line2D([], [], marker="o", linestyle="", color=MUTED, markersize=4, label="regions outside 5–95%"),
               Line2D([], [], marker="D", linestyle="", color=INK, markeredgecolor="white", markersize=6,
                      label="GLOBAL")]
    fig.legend(handles=handles, frameon=False, fontsize=8, loc="lower center", ncol=len(handles))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def showcase_region(results, esm: str, run: str, variable: str, comparison: str = MEMORY) -> str:
    """Return the region with the largest E / sigma_20 among the BH-flagged regions (all regions if none)."""
    t = results.rows("pairwise", esm, run, variable)
    t = t[(t.comparison == comparison) & (t.group == "all") & (t.abbrev != metrics.GLOBAL)]
    flagged = t[flags(t.det_a)]
    pick = (flagged if len(flagged) else t).sort_values("effect_over_sigma20", ascending=False)
    return str(pick.abbrev.iloc[0])


def fig_worked_example(results, cases: Sequence[tuple[str, str, str, str | None]], n_lags: int = 30) -> plt.Figure:
    """Plot one region per case: GMT, the target and the fits over time, the target against GMT, and the IRF kernel.

    cases: (esm, run, variable, region abbreviation or None for showcase_region).
    """
    from overshoot_irf.diagnostics import hysteresis_plots as hp

    from fastmip.stage1 import viewer

    fig = plt.figure(figsize=(5.4 * len(cases), 7.6))
    subfigs = np.atleast_1d(fig.subfigures(1, len(cases), wspace=0.02))
    letters = iter("abcdefghijkl")
    for sub, (esm, run, variable, abbrev) in zip(subfigs, cases):
        ds = results.fit(esm, run, variable)
        if ds is None:
            raise ValueError(f"No fit file for {esm} {run} {variable}.")
        abbrev = abbrev or showcase_region(results, esm, run, variable)
        r = [str(a) for a in ds.abbrevs.values].index(abbrev)
        shown = ds.sel(form=[f for f in (forms.PS, forms.IRF) if f in ds.form.values])
        gs = sub.add_gridspec(3, 2, height_ratios=[0.7, 1.3, 1.5], hspace=0.4, wspace=0.4, top=0.93)
        ax_g, ax_l, ax_k = sub.add_subplot(gs[0, :]), sub.add_subplot(gs[2, 0]), sub.add_subplot(gs[2, 1])
        ax_t = sub.add_subplot(gs[1, :], sharex=ax_g)
        viewer.plot_series(shown, r, ax_g, ax_t)
        viewer.plot_loop(shown, r, ax_l)
        for ax in (ax_g, ax_t, ax_l):
            ax.set_title("", loc="left")
            if ax.get_legend() is not None:
                ax.get_legend().remove()
        ax_g.tick_params(labelbottom=False)
        w = region_kernels(ds, forms.IRF, n_lags)[r]
        k = np.arange(n_lags)
        ax_k.axhline(0, color=INK_2, linewidth=0.8)
        ax_k.vlines(k, 0, w, color=FORM_COLORS[forms.IRF], linewidth=2)
        ax_k.set_xlabel("lag k (years)", fontsize=8)
        ax_k.set_ylabel("IRF kernel w(k)", fontsize=8)
        hp._style(ax_k)
        for ax in (ax_g, ax_t, ax_l, ax_k):
            panel_letter(ax, next(letters))
        sub.suptitle(f"{run}, {short(esm)}, {abbrev} ({variable})", fontsize=9, color=INK)
    handles = [Line2D([], [], color=INK_2, linewidth=0.8, label="annual (GMT or ESM ensemble mean)"),
               Line2D([], [], color=INK, linewidth=1.6, label="11-yr mean (GMT or ESM ensemble mean)"),
               *(Line2D([], [], color=FORM_COLORS[f], linewidth=1.6, label=f) for f in (forms.PS, forms.IRF)),
               Line2D([], [], color=INK_2, linewidth=1.2, linestyle="--", label="after the peak of GMT")]
    fig.legend(handles=handles, frameon=False, fontsize=8, loc="lower center", ncol=len(handles))
    fig.subplots_adjust(bottom=0.1)
    return fig


def lead_lag_counts(results, row: RunRow, variable: str) -> tuple[int, int, int]:
    """Return the number of regions whose IRF kernel leads GMT (a0 > 1), lags GMT (a0 <= 1), or keeps no term."""
    f = results.rows("fit", row.esm, row.run, variable)
    f = f[(f.form == forms.IRF) & (f.abbrev != metrics.GLOBAL)]
    kept = np.column_stack([flags(f[s]) for s in ("s1", "s2", "s3")]).any(axis=1)
    a0 = f.a0.to_numpy(float)
    return int((kept & (a0 > 1)).sum()), int((kept & (a0 <= 1)).sum()), int((~kept).sum())


def fig_timescales(results) -> plt.Figure:
    """Plot the shared IRF timescales per run with their bootstrap range, and the regions that lead or lag GMT.

    a, b: one dot per decade, filled where the timescale is identified;
    the bar is the 5-95% range of the region bootstrap; dotted lines are
    the decade edges. c, d: regions per run whose kernel leads GMT (a0 > 1),
    lags GMT, or keeps no exponential term.
    """
    rows = run_rows(results)
    fig, axes = row_figure(rows, 4, 12.5, gridspec_kw={"width_ratios": [1.2, 1.2, 1, 1]})
    color = FORM_COLORS[forms.IRF]
    for p, variable in enumerate(VARIABLES):
        ax = axes[p]
        for i, row in enumerate(rows):
            t = results.rows("tau", row.esm, row.run, variable)
            t = t[t.form == forms.IRF].reset_index(drop=True)
            ident = flags(t.identified)
            for d, rec in enumerate(t.itertuples()):
                y = i + (d - 1) * 0.22
                ax.plot([rec.p05, rec.p95], [y, y], color=tint(color, 0.5), linewidth=1.5)
                ax.plot(rec.tau, y, "o", markersize=4.5, color=color, markerfacecolor=color if ident[d] else "white",
                        markeredgecolor="white" if ident[d] else color, markeredgewidth=1.0)
        for edge in (10, 100):
            ax.axvline(edge, color=INK_2, linewidth=0.8, linestyle=":")
        ax.set_xscale("log")
        ax.set_xlim(0.8, 1300)
        ax.set_xlabel("shared τ (years)", fontsize=8, color=INK_2)
        ax.set_title(variable, fontsize=9, color=INK)
        style(ax)
        row_axis(ax, rows)
        panel_letter(ax, "ab"[p])
        ax = axes[2 + p]
        counts = np.array([lead_lag_counts(results, row, variable) for row in rows], float)
        left = np.zeros(len(rows))
        for j, (c, name) in enumerate(zip((LEAD_COLOR, color, CLASS_COLORS[metrics.NOT_DETECTABLE]),
                                          ("leads GMT (a0 > 1)", "lags GMT (a0 ≤ 1)", NO_TERM))):
            ax.barh(np.arange(len(rows)), counts[:, j], left=left, height=0.62, color=c, edgecolor="white",
                    linewidth=1.0, label=name)
            left += counts[:, j]
        ax.set_xlim(0, left.max())
        ax.set_xlabel("number of AR6 regions", fontsize=8, color=INK_2)
        ax.set_title(variable, fontsize=9, color=INK)
        style(ax)
        ax.grid(axis="x", visible=False)
        row_axis(ax, rows)
        panel_letter(ax, "cd"[p])
    family_labels(axes[-1], rows)
    handles = [Line2D([], [], marker="o", linestyle="", color=color, markeredgecolor="white", markersize=5,
                      label="τ identified"),
               Line2D([], [], marker="o", linestyle="", color=color, markerfacecolor="white", markersize=5,
                      label="τ not identified"),
               Line2D([], [], color=tint(color, 0.5), linewidth=1.5, label="bootstrap 5–95%"),
               *axes[2].get_legend_handles_labels()[0]]
    labels = [h.get_label() for h in handles[:3]] + axes[2].get_legend_handles_labels()[1]
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=6)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig
