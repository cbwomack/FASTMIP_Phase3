"""Figure: regional error of the MESMER K2 draft against the noise floor and the two in-sample idealized anchors.

Question shown (TODO MES-6, analysis step A1/A2): where, by region, does the forced response of the K2 draft
reach the noise level of the ESM ensemble mean, and where does it fall behind idealized emulators fitted on the
scored run itself.
Data: `results/mesmer_k2_draft/validation_regions.csv` and `validation.csv`, written by
`scripts/validate_mesmer_k2_draft.py`. Region names: `fastmip.kit.load_mask()`.
Run: uv run python figures/scripts/fig_k2_draft_regions.py [--inline]
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from fastmip import kit, paths
from fastmip.viz import Control, FigureSpec, line, points, theme, write_figure, write_index

DRAFT = paths.REPO_ROOT / "results" / "mesmer_k2_draft"
VARIABLES: dict[str, str] = {"tas": "Near-surface air temperature (tas)", "pr": "Precipitation (pr)"}
DEFAULT_RUN = "ACCESS-ESM1-5|ssp534-over"
DEFAULT_VARIABLE = "tas"
TICKS: list[float] = [0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10]
FINE_TICKS: list[float] = [0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.2, 1.5, 2, 2.5, 3]  # views spanning less than a factor 4
HUE = theme.ENTITY_HUE


def load() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Regional table, run table (failed rows dropped) and long region names by abbreviation."""
    regions = pd.read_csv(DRAFT / "validation_regions.csv")
    runs = pd.read_csv(DRAFT / "validation.csv")
    runs = runs[runs["error"].isna()]
    mask = kit.load_mask()
    names = dict(zip(mask["region"].values.astype(str), mask["region_name"].values.astype(str)))
    return regions, runs, names


def run_options(regions: pd.DataFrame) -> tuple[tuple[str, str], ...]:
    """(value, label) per ESM and scenario in table order; only pairs with regional rows."""
    pairs = regions[["esm", "scenario"]].drop_duplicates()
    return tuple((f"{e}|{s}", f"{e}, {s}") for e, s in pairs.itertuples(index=False))


def form_text(share: float) -> str:
    """The K2 form of one region in words, from the area share of its cells where the gate keeps the memory kernel."""
    if share == 0:
        return "pattern scaling only"
    return "memory kernel on GMT" if share == 1 else f"memory kernel in {100 * share:.0f} % of the area"


def k2_points(x: list[str], k2: np.ndarray, custom: list, hover: str, kernel: np.ndarray, filled: bool) -> dict:
    """K2 draft markers of the regions with (filled) or without (hollow) the memory kernel; regions of the other kind are null."""
    pick = kernel if filled else ~kernel
    name = "MESMER K2 draft, memory kernel on GMT" if filled else "MESMER K2 draft, pattern scaling only"
    trace = points(x, np.where(pick, k2, np.nan), name, HUE["mesmer_k2"], size=10, customdata=custom, hovertemplate=hover)
    if not filled:
        trace["marker"] |= dict(color="@bg", line=dict(color=HUE["mesmer_k2"], width=2.2))
    return trace


def view(regions: pd.DataFrame, runs: pd.DataFrame, names: dict[str, str], run: str, variable: str) -> dict:
    """Traces, layout and the title sentence of one run and variable."""
    esm, scenario = run.split("|")
    d = regions[(regions["esm"] == esm) & (regions["scenario"] == scenario) & (regions["variable"] == variable)]
    d = d.sort_values("rmse_over_noise", ascending=False)  # worst region first, at the left
    meta = runs[(runs["esm"] == esm) & (runs["scenario"] == scenario) & (runs["variable"] == variable)].iloc[0]
    x = d["region"].tolist()
    k2, ps, best, memory = (d[c].to_numpy() for c in ("rmse_over_noise", "stage1_ps", "stage1_best", "memory_share"))
    n = len(d)
    worse = int(np.sum((k2 > 1) & (k2 > ps)))
    above_noise = int(np.sum(k2 > 1))
    median = float(np.median(k2))
    long = [names.get(r, r) for r in x]

    custom = [[name, f"{a:.2f}", f"{b:.2f}", f"{c:.2f}", form_text(m)] for name, a, b, c, m in zip(long, k2, ps, best, memory)]
    hover = ("<b>%{customdata[0]}</b> (%{x})<br>K2 draft %{customdata[1]}<br>pattern scaling, in sample %{customdata[2]}"
             "<br>best idealized form, in sample %{customdata[3]}<br>K2 form: %{customdata[4]}<extra></extra>")
    kernel = memory > 0
    # the in-sample anchors as one segment per region, broken by nulls
    seg_x = [v for r in x for v in (r, r, r)]
    seg_y = [v for b, p in zip(best, ps) for v in (b, p, None)]
    traces = [
        dict(type="scatter", mode="lines", x=seg_x, y=seg_y, showlegend=False,
             line=dict(color="@axis", width=2), hoverinfo="skip"),
        points(x, best, "Best idealized form, fitted on this run", HUE["best_form"], size=7, customdata=custom, hovertemplate=hover),
        points(x, ps, "Pattern scaling, fitted on this run", HUE["pattern_scaling"], size=7, customdata=custom, hovertemplate=hover),
        k2_points(x, k2, custom, hover, kernel, True),
        k2_points(x, k2, custom, hover, kernel, False),
    ]
    values = np.concatenate([k2, ps, best])
    lo, hi = float(values.min()) * 0.9, float(values.max()) * 1.12
    ticks = [t for t in (FINE_TICKS if hi / lo < 4 else TICKS) if lo <= t <= hi]
    layout = dict(
        margin=dict(l=96, r=40, t=240, b=96),
        xaxis=dict(type="category", categoryorder="array", categoryarray=x, tickangle=-90,
                   tickfont=dict(size=11), title=dict(text="Region, sorted by the K2 draft error (largest first)", standoff=8)),
        yaxis=dict(type="log", range=[np.log10(lo), np.log10(hi)], tickvals=ticks,
                   ticktext=[f"{t:g} noise" if t == 1 else f"{t:g}" for t in ticks],
                   title=dict(text="RMSE / control-run noise of the ESM mean")),
        legend=dict(orientation="h", x=0.0, xanchor="left", y=1.01, yanchor="bottom", font=dict(size=14)),
        shapes=[dict(type="line", xref="paper", x0=0, x1=1, yref="y", y0=1, y1=1, line=dict(color="@ink2", width=1.5, dash="dash"), layer="below")],
    )
    members = int(meta["members"])
    title = (f"The K2 draft error exceeds the control-run noise and in-sample pattern scaling in {worse} of {n} regions "
             f"(median {median:.2f} times that noise)")
    message = (f"{esm}, {scenario}, {VARIABLES[variable].split(' (')[0].lower()}: {int(meta['scored_years'])} scored years, "
               f"median member count {members}. The K2 draft error lies above the control-run noise in {above_noise} of {n} regions. "
               f"An emulator that matched the forced response exactly would sit near 1. Filled K2 markers: memory kernel on GMT "
               f"({int(kernel.sum())} regions); hollow: pattern scaling only.")
    return dict(traces=traces, layout=layout, title=title, message=message)


def build() -> FigureSpec:
    """The figure with one view per run and variable."""
    regions, runs, names = load()
    options = run_options(regions)
    views = {(r, v): view(regions, runs, names, r, v) for r, _ in options for v in VARIABLES}
    return FigureSpec(
        slug="k2_draft_regions",
        title=views[(DEFAULT_RUN, DEFAULT_VARIABLE)]["title"],
        message=views[(DEFAULT_RUN, DEFAULT_VARIABLE)]["message"],
        caption=("Each region shows the root-mean-square error of the forced response over the scored years against the ESM ensemble mean, "
                 "divided by the control-run noise of that mean: the standard deviation of the ESM control run scaled to the member count. "
                 "Variability under warming can exceed the control run, so a score above 1 is not by itself an emulator error; "
                 "the in-sample anchors show how far a GMT-driven fit gets on the same yardstick. "
                 "A filled K2 marker means that the K2 gate keeps the memory kernel on GMT in the region (in the fit that made the forced "
                 "response); a hollow marker means pattern scaling only. In the draft fits the gate is the same across a whole region. "
                 "We use the 61 AR6 regions with land and ocean separated. "
                 "The K2 draft is driven by the smoothed GMT of the Stage 2 driver table and is not fitted on the scored run: "
                 "it is trained on the ensemble means of historical and SSP runs (ssp126, ssp370, ssp585, and ssp534-over and ssp119 "
                 "where ssp126 ends in 2100), a scenario of this pool is left out of the fit that emulates it, and no flat10, ZECMIP "
                 "or CO2 removal run enters training. Its memory state starts at the first value of the smoothed GMT driver. "
                 "The two idealized emulators, pattern scaling and the best idealized form, are fitted on the scored run itself. "
                 "The gap between the K2 draft and these anchors therefore mixes the structure of the emulator with its generalization to an unseen run. "
                 "In-sample forms can fall below 1 because they absorb part of the noise. "
                 "SSP runs are scored from 2015 and the CO2-only runs over their full series. "
                 "Runs with one member have a large noise floor, so their ratios sit close to 1 and separate the forms less."),
        controls=(Control("run", "ESM and scenario", options, DEFAULT_RUN),
                  Control("variable", "Variable", tuple(VARIABLES.items()), DEFAULT_VARIABLE)),
        views=views,
        source="results/mesmer_k2_draft/validation_regions.csv (scripts/validate_mesmer_k2_draft.py, 2026-11-30)",
        tags=("Stage 2: MESMER K2 draft", "Stage 1: idealized anchors, in sample", "Draft, not a submission"),
    )


if __name__ == "__main__":
    print(write_figure(build(), inline="--inline" in sys.argv))
    print(write_index())
