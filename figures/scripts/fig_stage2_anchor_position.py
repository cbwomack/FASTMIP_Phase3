"""Figure: where the K2 draft sits between the two in-sample idealized anchors, per ESM run.

Question shown (analysis step A2, TODO SUB-7): in the regions where Stage 1 detects a gain of the best idealized
form over pattern scaling, is the K2 draft closer to pattern scaling (s = 0) or to the best idealized form (s = 1)? Default: the K2 MSE with the sampling variance of its delivered mean removed (`s_debiased`); a
control switches to the mean as delivered (`s`).
Data: `results/stage2/a2_regions.csv` and `a2_summary.csv` (`uv run python -m fastmip.stage2 evaluate`).
Run: uv run python figures/scripts/fig_stage2_anchor_position.py [--inline]
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from fastmip import paths
from fastmip.viz import Control, FigureSpec, theme, write_figure, write_index

TABLES = paths.REPO_ROOT / "results" / "stage2"
VARIABLES: dict[str, str] = {"tas": "Near-surface air temperature (tas)", "pr": "Precipitation (pr, log ratio)"}
GROUPS: dict[str, str] = {"all": "All scored years", "ramp_up": "Ramp-up", "recovery": "Recovery",
                          "stabilization": "Stabilization"}
MEANS: dict[str, str] = {"debiased": "Sampling variance removed", "delivered": "As delivered"}
COLUMN: dict[str, str] = {"debiased": "s_debiased", "delivered": "s"}  # s per region; the run median adds "_median"
N_REALISATIONS = 200  # realisations behind the delivered K2 mean (attribute n_realisations of the submission)
K2 = "MESMER-O-K2-draft"
FAMILY_ORDER: tuple[str, ...] = ("CO2", "SSP")
CLASSES: dict[str, tuple[str, str]] = {  # class: (legend, colour)
    "below": ("Worse than pattern scaling (s < 0)", theme.ENTITY_HUE["pattern_scaling"]),
    "between": ("Between the anchors", "@muted/0.55"),
    "above": ("At or beyond the best idealized form (s ≥ 1)", theme.ENTITY_HUE["best_form"]),
}


def members_text(m: float) -> str:
    """Member count in words; a harmonic mean that is not whole keeps one decimal."""
    text = f"{m:.0f}" if abs(m - round(m)) < 0.05 else f"{m:.1f}"
    return f"{text} member" + ("" if text == "1" else "s")


def shares(s: pd.Series) -> dict[str, float]:
    """Share of eligible regions in each class of s."""
    s = s.dropna()
    return {"below": float((s < 0).mean()), "between": float(((s >= 0) & (s < 1)).mean()), "above": float((s >= 1).mean())}


def run_order(summary: pd.DataFrame) -> list[tuple[str, str]]:
    """(ESM, scenario) of every run with A2 rows: CO2-only first, then by member count over all scored years."""
    d = summary[(summary["group"] == "all") & (summary["variable"] == "tas")]
    d = d.assign(f=d["family"].map(FAMILY_ORDER.index)).sort_values(["f", "members", "esm", "scenario"])
    return list(zip(d["esm"], d["scenario"]))


def view(regions: pd.DataFrame, summary: pd.DataFrame, order: list[tuple[str, str]], variable: str, group: str,
         mean: str) -> dict:
    """Traces, layout, title and message of one variable, regime and version of the emulator mean."""
    col = COLUMN[mean]
    d = regions[(regions["variable"] == variable) & (regions["group"] == group) & regions[col].notna()]
    sm = summary[(summary["variable"] == variable) & (summary["group"] == group)].set_index(["esm", "scenario"])
    runs = [r for r in order if r in sm.index and sm.loc[r, "n_eligible"] > 0]
    by_run = {r: d[(d["esm"] == r[0]) & (d["scenario"] == r[1])][col] for r in runs}
    y = [f"{e}, {s} ({members_text(sm.loc[(e, s), 'members'])}, {int(sm.loc[(e, s), 'n_eligible'])} regions)" for e, s in runs]
    table = {r: shares(v) for r, v in by_run.items()}
    traces = []
    for cls, (legend, hue) in CLASSES.items():
        x = [table[r][cls] for r in runs]
        traces.append(dict(type="bar", orientation="h", x=x, y=y, name=legend, marker=dict(color=hue, line=dict(width=0)),
                           customdata=[[f"{100 * v:.0f}", f"{sm.loc[r, f'{col}_median']:.2f}"] for r, v in zip(runs, x)],
                           hovertemplate="<b>%{y}</b><br>" + legend + ": %{customdata[0]} %<br>median s %{customdata[1]}<extra></extra>"))
    annotations = [dict(xref="paper", x=1.01, xanchor="left", yref="y", y=label, text=f"{sm.loc[r, f'{col}_median']:.1f}",
                        showarrow=False, font=dict(size=13, color="@ink2")) for r, label in zip(runs, y)]
    annotations.append(dict(xref="paper", x=1.01, xanchor="left", yref="paper", y=1.0, yanchor="bottom", text="median s",
                            showarrow=False, font=dict(size=13, color="@muted")))
    shapes = []
    co2 = [label for r, label in zip(runs, y) if sm.loc[r, "family"] == "CO2"]
    if co2 and len(co2) < len(runs):  # line between the CO2-only and the SSP runs (rows run top to bottom)
        cut = len(runs) - len(co2) - 0.5
        shapes.append(dict(type="line", xref="paper", x0=0, x1=1, yref="y", y0=cut, y1=cut, line=dict(color="@ink", width=1.5)))
    layout = dict(
        barmode="stack", bargap=0.25,
        margin=dict(l=400, r=90, t=245, b=70),
        title=dict(xref="container", x=24 / theme.WIDTH),
        xaxis=dict(range=[0, 1], tickvals=[0, 0.25, 0.5, 0.75, 1], ticktext=["0", "25 %", "50 %", "75 %", "100 %"],
                   title=dict(text="Share of the regions where Stage 1 detects the gain of the best idealized form")),
        yaxis=dict(type="category", categoryorder="array", categoryarray=list(reversed(y)), tickfont=dict(size=12), showgrid=False),
        legend=dict(orientation="h", xref="paper", x=0.0, xanchor="left", y=1.01, yanchor="bottom", font=dict(size=13), traceorder="normal"),
        shapes=shapes, annotations=annotations,
    )
    title, message = texts(d[col], sm.loc[runs, f"{col}_median"], variable, group, len(runs), mean)
    tags = [] if mean == "debiased" else ["K2 mean as delivered"]
    return dict(traces=traces, layout=layout, title=title, message=message, tags=tags)


def texts(s: pd.Series, medians: pd.Series, variable: str, group: str, n_runs: int, mean: str) -> tuple[str, str]:
    """Title and subtitle of one view, computed from its s per region and its median s per run."""
    word = "temperature" if variable == "tas" else "precipitation"
    n, below, above = len(s), int((s < 0).sum()), int((s >= 1).sum())
    title = (f"In {below} of {n} region-run cases ({100 * below / n:.0f} %), the K2 draft {word} error exceeds that of "
             f"in-sample pattern scaling")
    version = (f"with the sampling variance of its {N_REALISATIONS}-realisation mean removed" if mean == "debiased"
               else "for its mean as delivered")
    reach = "in no case" if above == 0 else f"in {above} case{'' if above == 1 else 's'}"
    message = (f"{GROUPS[group]}, {n_runs} ESM runs, K2 draft {version}. Position between the anchors, s = (MSE of pattern "
               f"scaling minus MSE of the K2 draft) / (MSE of pattern scaling minus MSE of the best idealized form): 0 at pattern "
               f"scaling, 1 at the best idealized form. The K2 draft reaches s of 1 or more {reach}; the median s per run lies "
               f"between {medians.min():.1f} and {medians.max():.1f}.")
    return title, message


def missing_text(regions: pd.DataFrame, summary: pd.DataFrame) -> str:
    """Caption sentences naming the K2 runs without anchors and those without an eligible tas region, from the tables."""
    a1 = pd.read_csv(TABLES / "a1_summary.csv")
    k2_runs = a1[a1["emulator"] == K2][["esm", "scenario"]].drop_duplicates().to_numpy()
    with_a2 = set(map(tuple, regions[["esm", "scenario"]].to_numpy()))
    no_anchor = [f"{e} {s}" for e, s in k2_runs if (e, s) not in with_a2]
    tas = summary[(summary["variable"] == "tas") & (summary["group"] == "all") & (summary["n_eligible"] == 0)]
    no_gain = [f"{e} {s}" for e, s in zip(tas["esm"], tas["scenario"])]
    out = []
    if no_anchor:
        out.append(f"{' and '.join(no_anchor)} {'has' if len(no_anchor) == 1 else 'have'} no anchors.")
    if no_gain:
        out.append(f"{' and '.join(no_gain)} {'has' if len(no_gain) == 1 else 'have'} no region with a detected gain in tas "
                   "over all scored years.")
    out.append("A run without such a region in the chosen variable and regime is left out of that view.")
    return " ".join(out)


def build() -> FigureSpec:
    """The figure with one view per variable and regime."""
    regions = pd.read_csv(TABLES / "a2_regions.csv")
    regions = regions[regions["emulator"] == K2]
    summary = pd.read_csv(TABLES / "a2_summary.csv")
    summary = summary[summary["emulator"] == K2]
    order = run_order(summary)
    views = {(v, g, m): view(regions, summary, order, v, g, m) for v in VARIABLES for g in GROUPS for m in MEANS}
    default = views[("tas", "all", "debiased")]
    return FigureSpec(
        slug="stage2_anchor_position",
        title=default["title"], message=default["message"],
        caption=("For each ESM run and region we compute the mean squared error (MSE) against the ESM ensemble mean of three "
                 "emulators on the same scored years: pattern scaling and the best idealized form (a memory kernel on GMT, with "
                 "aerosol optical depth where the run has aerosol changes), both fitted on the scored run itself, and the MESMER "
                 "K2 draft. Each bar counts the regions where Stage 1 detects the gain of the best idealized form over pattern "
                 "scaling in the chosen regime (Benjamini-Hochberg at a false discovery rate of 0.1 against 750 noise surrogates); "
                 "elsewhere the gap between the anchors is too small to place an emulator between them. "
                 "The anchors are fitted on the scored run, while the K2 draft is not: it is driven by the smoothed GMT of the "
                 "Stage 2 driver table and trained on historical and SSP ensemble means, and its memory state starts at the "
                 "first value of the smoothed GMT driver. "
                 f"By default, the K2 draft enters s with its MSE less the sampling variance of its mean of {N_REALISATIONS} "
                 f"independent realisations (std² / {N_REALISATIONS}, averaged over the scored years), kept signed; the anchors "
                 "are deterministic and keep their MSE. 'As delivered' shows s for the mean without this correction. "
                 "The gap between the anchors measures "
                 "structure in sample, so a K2 draft below 0 mixes a weaker structure with the cost of generalizing to an unseen "
                 "run; out-of-sample idealized fits (TODO S1-3) would separate the two. Because the gap between the anchors is "
                 "often small next to the error of an out-of-sample emulator, s can fall far below 0 (the median is printed at the "
                 "right). Precipitation is scored as the log ratio of the submission format, while Stage 1 detects the gain in "
                 f"mm/day. {missing_text(regions, summary)}"),
        controls=(Control("variable", "Variable", tuple(VARIABLES.items()), "tas"),
                  Control("group", "Years scored", tuple(GROUPS.items()), "all"),
                  Control("mean", "Emulator mean", tuple(MEANS.items()), "debiased")),
        views=views,
        source="results/stage2/a2_regions.csv (fastmip.stage2, 2026-11-30)",
        tags=("Stage 2: analysis pipeline, draft inputs", "Stage 1: idealized anchors, in sample"),
    )


if __name__ == "__main__":
    spec = build()
    for key, v in spec.views.items():
        print(key, "|", v["title"], "|", v["message"][-90:])
    print(write_figure(spec, inline="--inline" in sys.argv))
    print(write_index())
