"""Figure: why the 5-95 % bands of the MESMER K2 draft miss the single-member ESM runs.

Question shown (TODO MES-6, item 1; analysis step A5): for tas, the bands miss the ESM runs mainly through slow
forced-response error, not because the bands are too narrow; for pr a gap to the control reference remains.
Data: `results/mesmer_k2_draft/validation.csv`, written by `scripts/validate_mesmer_k2_draft.py`.
Run: uv run python figures/scripts/fig_k2_draft_coverage.py [--inline]
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from fastmip import paths
from fastmip.viz import Control, FigureSpec, theme, write_figure, write_index

DRAFT = paths.REPO_ROOT / "results" / "mesmer_k2_draft"
VARIABLES: dict[str, str] = {"tas": "Near-surface air temperature (tas)", "pr": "Precipitation (pr)"}
NOMINAL = 0.90
TICKS: list[float] = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
GAP_TOLERANCE = 0.05  # a run whose removed-error coverage stays this far below its control reference is an exception
ESM_HUE, CONTROL_HUE = theme.ENTITY_HUE["esm"], theme.ENTITY_HUE["control"]
COLUMNS = ("coverage_5_95", "coverage_recentred", "control_coverage", "control_coverage_recentred")


def load() -> pd.DataFrame:
    """Rows with a coverage value (single-member ESM runs); failed rows dropped."""
    table = pd.read_csv(DRAFT / "validation.csv")
    return table[table["error"].isna() & table["coverage_5_95"].notna()].copy()


def span(values: pd.Series) -> str:
    """'a to b' with two decimals, as the table values are shown everywhere in the figure."""
    return f"{values.min():.2f} to {values.max():.2f}"


def between(values: pd.Series) -> str:
    """'between a and b' with two decimals."""
    return f"between {values.min():.2f} and {values.max():.2f}"


def marker(x: list[float], y: list[str], name: str, hue: str, filled: bool, symbol: str, hover: str, custom: list) -> dict:
    """Markers of one quantity: filled after removal of the slow difference, hollow before."""
    return dict(type="scatter", mode="markers", x=x, y=y, name=name, customdata=custom, hovertemplate=hover,
                marker=dict(symbol=symbol, size=15 if symbol == "diamond" else 11, color=hue if filled else "@bg", line=dict(color=hue, width=2.2)))


def texts(d: pd.DataFrame, variable: str) -> tuple[str, str]:
    """Title and subtitle of one view, computed from its rows."""
    gap = d["control_coverage_recentred"] - d["coverage_recentred"]
    out, keep = d[gap > GAP_TOLERANCE], d[gap <= GAP_TOLERANCE]
    n = len(d)
    if len(keep) > n / 2:
        title = (f"Once we remove the slow forced-response error, {variable} coverage rises from {between(d['coverage_5_95'])} "
                 f"to {between(keep['coverage_recentred'])} in {len(keep)} of {n} runs")
        exceptions = "; ".join(f"{r.esm}, {r.scenario}, which stays at {r.coverage_recentred:.2f} against {r.control_coverage_recentred:.2f}"
                               for r in out.itertuples())
        message = (f"The control reference with the same removal lies at {span(keep['control_coverage_recentred'])}"
                   + (f"; the exception is {exceptions}" if len(out) else "") + ". "
                   f"The band width alone, tested with control anomalies on the emulator median, gives {span(d['control_coverage'])}.")
    else:
        rises = int(np.sum(d["coverage_recentred"] > d["coverage_5_95"]))
        where = f"all {n} runs" if rises == n else f"{rises} of {n} runs"
        title = (f"Removing the slow forced-response error raises {variable} coverage in {where}, "
                 f"but a gap of {span(gap)} to the control reference remains")
        message = (f"Coverage rises from {between(d['coverage_5_95'])} to {between(d['coverage_recentred'])}, against a control reference "
                   f"of {span(d['control_coverage_recentred'])}. The band width alone gives {span(d['control_coverage'])}.")
    return title, message


def view(table: pd.DataFrame, variable: str) -> dict:
    """Traces, layout and texts of one variable: one row per single-member run, worst coverage at the top."""
    d = table[table["variable"] == variable].sort_values("coverage_5_95")
    y = [f"{e}, {s}" for e, s in zip(d["esm"], d["scenario"])]
    custom = [[f"{v:.3f}" for v in row] for row in d[list(COLUMNS)].to_numpy()]
    hover = ("<b>%{y}</b><br>ESM run, as is %{customdata[0]}<br>ESM run, slow difference removed %{customdata[1]}"
             "<br>control, band width alone %{customdata[2]}<br>control, slow part removed %{customdata[3]}<extra></extra>")
    # arrow shaft from as-is to removed coverage, one segment per run, broken by nulls
    seg_x = [v for a, b in zip(d["coverage_5_95"], d["coverage_recentred"]) for v in (a, b, None)]
    seg_y = [v for r in y for v in (r, r, r)]
    traces = [
        dict(type="scatter", mode="lines", x=seg_x, y=seg_y, line=dict(color="@ink2/0.6", width=2), hoverinfo="skip", showlegend=False),
        marker(d["control_coverage"].tolist(), y, "Control, band width alone", CONTROL_HUE, False, "diamond", hover, custom),
        marker(d["control_coverage_recentred"].tolist(), y, "Control, slow part removed (reference)", CONTROL_HUE, True, "diamond", hover, custom),
        marker(d["coverage_5_95"].tolist(), y, "ESM run, as is", ESM_HUE, False, "circle", hover, custom),
        marker(d["coverage_recentred"].tolist(), y, "ESM run, slow difference removed", ESM_HUE, True, "circle", hover, custom),
    ]
    title, message = texts(d, variable)
    layout = dict(
        # legend at the right, so subtitles of any length never meet it
        margin=dict(l=300, r=330, t=216, b=84),
        # the title starts at the page edge, not at the plot area behind the long run names
        title=dict(xref="container", x=96 / theme.WIDTH),
        xaxis=dict(range=[0.70, 0.955], tickvals=TICKS, ticktext=[f"{t:.2f}<br>nominal" if t == NOMINAL else f"{t:.2f}" for t in TICKS],
                   title=dict(text="Share of yearly regional values inside the 5 to 95 % band")),
        yaxis=dict(type="category", categoryorder="array", categoryarray=y, autorange="reversed", showgrid=True,
                   tickfont=dict(family=theme.FONT_TEXT, size=14, color="@ink2"), title=dict(text="")),
        legend=dict(orientation="v", x=1.03, xanchor="left", y=1.0, yanchor="top", font=dict(size=14), traceorder="normal",
                    tracegroupgap=6, title=dict(text="Hollow: as is. Filled: slow part removed.", font=dict(size=13, color="@muted"))),
        shapes=[dict(type="line", xref="x", x0=NOMINAL, x1=NOMINAL, yref="paper", y0=0, y1=1,
                     line=dict(color="@ink2", width=1.5, dash="dash"), layer="below")],
    )
    return dict(traces=traces, layout=layout, title=title, message=message)


def build() -> FigureSpec:
    """The figure with one view per variable."""
    table = load()
    views = {(v,): view(table, v) for v in VARIABLES}
    return FigureSpec(
        slug="k2_draft_coverage",
        title=views[("tas",)]["title"],
        message=views[("tas",)]["message"],
        caption=("Each row is an ESM run with one member over its scored years. We count the yearly values of the 61 AR6 regions with land and "
                 "ocean separated that fall inside the 5 to 95 % band of the 200 K2 draft realizations. The memory state of the "
                 "K2 draft starts at the first value of the smoothed GMT driver. "
                 "To remove the slow forced-response error, we subtract the LOWESS smooth (21 years) of the difference between the ESM run "
                 "and the emulator median. The same smooth also removes slow internal variability, so we apply it to the ESM's own "
                 "control-run anomalies placed on the emulator median as well; that row is the reference for the ESM run after removal. "
                 "Without removal, the control row tests the width of the band alone. "
                 "pr is compared as the log10 ratio to the 1850 to 1900 mean with 0.1 mm/day added, the rule of the submission format, "
                 "and only for the SSP runs, where that baseline exists. "
                 f"We mark a run as an exception when its coverage after removal stays more than {GAP_TOLERANCE:.2f} below its control reference. "
                 "The band of the draft holds control-run variability only: it does not change with warming, and tas and pr are drawn independently."),
        controls=(Control("variable", "Variable", tuple(VARIABLES.items()), "tas"),),
        views=views,
        source="results/mesmer_k2_draft/validation.csv (scripts/validate_mesmer_k2_draft.py, 2026-11-30)",
        tags=("Stage 2: MESMER K2 draft", "Draft, not a submission"),
    )


if __name__ == "__main__":
    print(write_figure(build(), inline="--inline" in sys.argv))
    print(write_index())
