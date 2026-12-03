"""Figure: error over control-run noise of the K2 draft and the two in-sample idealized anchors, per ESM run.

Question shown (analysis step A1, TODO SUB-7): how far each emulator sits from the control-run noise of the ESM
ensemble mean, by ESM, scenario family (CO2-only against SSP) and regime, with the member count beside each run,
since the member count sets the floor that every form approaches. The K2 draft is shown with the sampling variance
of its delivered mean removed (filled, `*_debiased` columns) and as delivered (hollow).
Data: `results/stage2/a1_summary.csv` (`uv run python -m fastmip.stage2 evaluate`).
Run: uv run python figures/scripts/fig_stage2_error_overview.py [--inline]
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
EMULATORS: dict[str, tuple[str, str, float]] = {  # name: (legend, hue, row offset)
    "idealized-best-form": ("Best idealized form, in sample", theme.ENTITY_HUE["best_form"], -0.22),
    "idealized-pattern-scaling": ("Pattern scaling, in sample", theme.ENTITY_HUE["pattern_scaling"], 0.0),
    "MESMER-O-K2-draft": ("MESMER K2 draft, sampling variance removed", theme.ENTITY_HUE["mesmer_k2"], 0.22),
}
DELIVERED = "MESMER K2 draft, mean as delivered"
K2 = "MESMER-O-K2-draft"
FAMILIES: dict[str, str] = {"CO2": "CO2-only runs", "SSP": "SSP runs"}
RAW, DEB = "rmse_over_noise", "rmse_over_noise_debiased"  # column stems: mean as delivered, sampling variance removed
N_REALISATIONS = 200  # realisations behind the delivered K2 mean (attribute n_realisations of the submission)
MANY = 20  # runs with at least this many members (harmonic mean) count as many-member runs in the title
TICKS: list[float] = [0.7, 0.8, 0.9, 1, 1.2, 1.5, 2, 2.5, 3]


def members_text(m: float) -> str:
    """Member count in words; a harmonic mean that is not whole keeps one decimal."""
    text = f"{m:.0f}" if abs(m - round(m)) < 0.05 else f"{m:.1f}"
    return f"{text} member" + ("" if text == "1" else "s")


def run_order(table: pd.DataFrame) -> list[tuple[str, str]]:
    """(ESM, scenario) of every run, CO2-only first, then by member count over all scored years and by name."""
    k2 = table[(table["emulator"] == K2) & (table["group"] == "all") & (table["variable"] == "tas")]
    k2 = k2.assign(f=k2["family"].map(list(FAMILIES).index)).sort_values(["f", "members", "esm", "scenario"])
    return list(zip(k2["esm"], k2["scenario"]))


def view(table: pd.DataFrame, order: list[tuple[str, str]], variable: str, group: str) -> dict:
    """Traces, layout, title and message of one variable and regime.

    The K2 marker and its interquartile bar are the scores with the sampling variance of the delivered mean removed;
    a hollow K2 marker at the score of the mean as delivered is joined to it by a thin line.
    """
    d = table[(table["variable"] == variable) & (table["group"] == group)]
    k2 = d[d["emulator"] == K2].set_index(["esm", "scenario"])
    runs = [r for r in order if r in k2.index and np.isfinite(k2.loc[r, f"{DEB}_median"])]
    rows = {r: i for i, r in enumerate(reversed(runs))}  # first run at the top
    labels = [f"{e}, {s} ({members_text(k2.loc[(e, s), 'members'])})" for e, s in reversed(runs)]
    hue_k2, offset_k2 = EMULATORS[K2][1], EMULATORS[K2][2]
    raw, deb = k2.loc[runs, f"{RAW}_median"].to_numpy(), k2.loc[runs, f"{DEB}_median"].to_numpy()
    y_k2 = [rows[r] + offset_k2 for r in runs]
    # thin line from the debiased to the delivered score, one segment per run, broken by nulls
    traces = [dict(type="scatter", mode="lines", x=[v for a, b in zip(deb, raw) for v in (a, b, None)],
                   y=[v for r in y_k2 for v in (r, r, None)], line=dict(color=hue_k2, width=1),
                   showlegend=False, hoverinfo="skip")]
    for name, (legend, hue, offset) in EMULATORS.items():
        e = d[d["emulator"] == name].set_index(["esm", "scenario"])
        column = f"{DEB}_median" if name == K2 else f"{RAW}_median"
        keep = [r for r in runs if r in e.index and np.isfinite(e.loc[r, column])]
        x = e.loc[keep, column].to_numpy()
        custom = [[f"{r[0]}, {r[1]}", f"{v:.2f}", int(e.loc[r, "n_regions"]), f"{e.loc[r, f'{RAW}_median']:.2f}"]
                  for r, v in zip(keep, x)]
        hover = f"<b>%{{customdata[0]}}</b><br>{legend.split(' (')[0]}: median %{{customdata[1]}} over %{{customdata[2]}} regions"
        trace = dict(type="scatter", mode="markers", name=legend, x=x, y=[rows[r] + offset for r in keep],
                     marker=dict(color=hue, size=10 if name == K2 else 8, line=dict(color="@bg", width=1.5)),
                     customdata=custom, hovertemplate=hover + "<extra></extra>")
        if name == K2:
            trace["hovertemplate"] = hover + "<br>mean as delivered: median %{customdata[3]}<extra></extra>"
            trace["error_x"] = dict(type="data", symmetric=False, array=e.loc[keep, f"{DEB}_q75"].to_numpy() - x,
                                    arrayminus=x - e.loc[keep, f"{DEB}_q25"].to_numpy(), color=hue, thickness=1.5, width=3)
            trace["legendrank"] = 1003
            traces.append(dict(type="scatter", mode="markers", name=DELIVERED, x=raw, y=y_k2, customdata=custom, legendrank=1004,
                               marker=dict(color="@bg", size=7, line=dict(color=hue, width=1.5)),
                               hovertemplate="<b>%{customdata[0]}</b><br>K2 draft, mean as delivered: median "
                                             "%{customdata[3]}<extra></extra>"))
        traces.append(trace)
    # a line between the two families, and their names at the right edge
    co2 = [r for r in runs if k2.loc[r, "family"] == "CO2"]
    shapes = [dict(type="line", xref="x", x0=1, x1=1, yref="paper", y0=0, y1=1, line=dict(color="@ink2", width=1.5, dash="dash"), layer="below")]
    annotations = []
    if co2 and len(co2) < len(runs):
        cut = len(runs) - len(co2) - 0.5
        shapes.append(dict(type="line", xref="paper", x0=0, x1=1, yref="y", y0=cut, y1=cut, line=dict(color="@axis", width=1)))
    for family, text in FAMILIES.items():
        members = [rows[r] for r in runs if k2.loc[r, "family"] == family]
        if members:
            annotations.append(dict(xref="paper", x=0.995, xanchor="right", yref="y", y=max(members), yanchor="middle",
                                    text=text, showarrow=False, font=dict(size=13, color="@muted")))
    values = pd.concat([d[d["emulator"].isin(EMULATORS)][f"{RAW}_median"], k2[f"{DEB}_median"]]).dropna()
    hi = max(float(k2.loc[runs, f"{DEB}_q75"].max()), float(values.max())) * 1.05
    lo = min(float(k2.loc[runs, f"{DEB}_q25"].min()), float(values.min())) * 0.95
    ticks = [t for t in TICKS if lo <= t <= hi]
    layout = dict(
        margin=dict(l=330, r=30, t=268, b=70),  # room for two legend rows
        xaxis=dict(type="log", range=[np.log10(lo), np.log10(hi)], tickvals=ticks,
                   ticktext=[f"{t:g} noise" if t == 1 else f"{t:g}" for t in ticks],
                   title=dict(text="RMSE / control-run noise of the ESM mean (median over regions)")),
        yaxis=dict(tickvals=list(range(len(runs))), ticktext=labels, range=[-0.6, len(runs) - 0.4], tickfont=dict(size=12),
                   showgrid=False, zeroline=False),
        title=dict(xref="container", x=24 / theme.WIDTH),
        # two columns of fixed width: wrapped entries would otherwise align to the widest one, one per row
        legend=dict(orientation="h", xref="paper", x=0.0, xanchor="left", y=1.01, yanchor="bottom", font=dict(size=13),
                    entrywidthmode="fraction", entrywidth=0.45),
        shapes=shapes, annotations=annotations,
    )
    title, message = texts(d, k2.loc[runs], variable, group)
    return dict(traces=traces, layout=layout, title=title, message=message)


def span(x: pd.Series) -> str:
    """'a to b' with two decimals."""
    return f"{x.min():.2f} to {x.max():.2f}"


def texts(d: pd.DataFrame, k2: pd.DataFrame, variable: str, group: str) -> tuple[str, str]:
    """Title and subtitle of one view, computed from its rows (K2 draft with the sampling variance removed)."""
    single = k2[k2["members"] < 1.5][f"{DEB}_median"]
    many_rows = k2[k2["members"] >= MANY]
    many = many_rows[f"{DEB}_median"]
    best = d[d["emulator"] == "idealized-best-form"][f"{RAW}_median"]
    ps = d[d["emulator"] == "idealized-pattern-scaling"][f"{RAW}_median"]
    word = "temperature" if variable == "tas" else "precipitation"
    n_many = f"{many_rows['members'].min():.0f} to {many_rows['members'].max():.0f} members"
    if len(single) and len(many):
        title = (f"The K2 draft {word} error lies at {span(single)} times the control-run noise in the {len(single)} runs with "
                 f"mostly one member and at {span(many)} in the {len(many)} runs with {n_many}")
    else:
        title = f"The K2 draft {word} error lies at {span(k2[f'{DEB}_median'])} times the control-run noise"
    message = (f"{GROUPS[group]}. Each row is one ESM run, with its member count (harmonic mean over the years shown). "
               f"An emulator that matched the forced response would score 1. The in-sample anchors span {span(best)} "
               f"(best idealized form) and {span(ps)} (pattern scaling) across the same runs.")
    if len(many):
        message += (f" The K2 draft mean as delivered (hollow) scores {span(many_rows[f'{RAW}_median'] - many)} higher "
                    f"in the runs with {n_many}.")
    return title, message


def sampling_text(table: pd.DataFrame) -> str:
    """Caption sentences on the sampling term of the K2 mean, ranges over the many-member runs, all scored years."""
    k2 = table[(table["emulator"] == K2) & (table["group"] == "all") & (table["members"] >= MANY)]
    term = {v: span(k2[k2["variable"] == v]["sampling_over_noise_median"]) for v in VARIABLES}
    drop = {v: span(r[f"{RAW}_median"] - r[f"{DEB}_median"]) for v, r in ((v, k2[k2["variable"] == v]) for v in VARIABLES)}
    return (f"The delivered K2 mean averages {N_REALISATIONS} realisations, which are independent draws, so it carries a sampling "
            f"variance. We subtract that variance from the MSE of each region: the variance across realisations divided by "
            f"{N_REALISATIONS} (std² / {N_REALISATIONS}), averaged over the scored years. In the runs with at least {MANY} members "
            f"(all scored years), the sampling error of the mean is {term['tas']} times the noise for temperature and "
            f"{term['pr']} for precipitation (median over regions); removing it lowers the median score by {drop['tas']} and "
            f"{drop['pr']}. The filled K2 marker and its bar show the score with the sampling variance removed, the hollow "
            f"marker the score of the mean as delivered. ")


def no_anchor_text(table: pd.DataFrame) -> str:
    """Caption sentence naming the runs of the K2 draft without idealized anchors, from the table."""
    runs = table[table["emulator"] == K2][["esm", "scenario"]].drop_duplicates()
    anchored = set(map(tuple, table[table["emulator"] != K2][["esm", "scenario"]].to_numpy()))
    missing = [f"{e} {s}" for e, s in runs.to_numpy() if (e, s) not in anchored]
    if not missing:
        return ""
    return f"{' and '.join(missing)} {'has' if len(missing) == 1 else 'have'} no idealized anchors."


def build() -> FigureSpec:
    """The figure with one view per variable and regime."""
    table = pd.read_csv(TABLES / "a1_summary.csv")
    order = run_order(table)
    views = {(v, g): view(table, order, v, g) for v in VARIABLES for g in GROUPS}
    default = views[("tas", "all")]
    return FigureSpec(
        slug="stage2_error_overview",
        title=default["title"], message=default["message"],
        caption=("For each ESM run, emulator and region we compute the root-mean-square error of the emulator mean against the ESM "
                 "ensemble mean over the scored years of the chosen regime, and divide it by the control-run noise of that mean: the "
                 "annual standard deviation of the detrended ESM control run over the square root of the harmonic mean member count. "
                 "Markers give the median over the 61 AR6 regions with land and ocean separated; the bar on the filled K2 marker "
                 "spans the interquartile range of the regions. The member count confounds the score. In runs with one member the floor is the "
                 "full interannual noise, so every form sits close to 1 and the forms separate little; in runs with 25 to 50 members "
                 "the floor is five to seven times smaller and forced-response errors show. "
                 "The two idealized emulators (pattern scaling and the best idealized form, a memory kernel on GMT with aerosol "
                 "optical depth where the run has aerosol changes) are fitted on the scored run itself, so they can fall below 1. "
                 "The K2 draft is not fitted on the scored run: it is driven by the smoothed GMT of the Stage 2 driver table and "
                 "trained on historical and SSP ensemble means, so its gap to the anchors mixes emulator structure with generalization. "
                 "Its memory state starts at the first value of the smoothed GMT driver. "
                 + sampling_text(table) +
                 "Precipitation is scored as the log ratio of the submission format "
                 "(epsilon 0.1 mm/day) against each ESM's own reference climatology. SSP runs are scored from 2015, CO2-only runs over "
                 f"their full series up to 2300. {no_anchor_text(table)} Where variability changes "
                 "with warming, the control-run noise understates the scatter of the ESM, so part of any score above 1 is a yardstick effect."),
        controls=(Control("variable", "Variable", tuple(VARIABLES.items()), "tas"),
                  Control("group", "Years scored", tuple(GROUPS.items()), "all")),
        views=views,
        source="results/stage2/a1_summary.csv (fastmip.stage2, 2026-11-30)",
        tags=("Stage 2: analysis pipeline, draft inputs", "Stage 1: idealized anchors, in sample"),
    )


if __name__ == "__main__":
    spec = build()
    for key, v in spec.views.items():
        print(key, "|", v["title"])
    print(write_figure(spec, inline="--inline" in sys.argv))
    print(write_index())
