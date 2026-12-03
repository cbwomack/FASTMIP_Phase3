"""Figure: regional time series of the MESMER K2 draft against the ESM ensemble mean, one file per ESM.

Question shown (TODO MES-6, items 6 and 7): does the forced response of the K2 draft, driven by the smoothed GMT
of each ESM, follow the ESM ensemble mean within the noise of that mean, and does the 5-95 % band of its 200
realizations hold the ESM years of single-member runs.
Data: `results/mesmer_k2_draft/series/<ESM>__<scenario>__<variable>.nc` and `validation_regions.csv`, written by
`scripts/validate_mesmer_k2_draft.py`. Region names: `fastmip.kit.load_mask()`.
Run: uv run python figures/scripts/fig_k2_draft_series.py [--inline]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from fastmip import kit, paths
from fastmip.mesmer_k2 import ESMS
from fastmip.viz import Control, FigureSpec, line, theme, write_figure, write_index

DRAFT: Path = paths.REPO_ROOT / "results" / "mesmer_k2_draft"
SERIES: Path = DRAFT / "series"
HUE = theme.ENTITY_HUE
DIGITS = 3  # significant digits of the plotted series; keeps the largest file below 10 MB
SCENARIOS: dict[str, str] = {  # display order: overshoot scenarios first, then the idealized chains
    "ssp534-over": "ssp534-over, overshoot",
    "ssp119": "ssp119, low emissions",
    "esm-flat10": "esm-flat10, constant emissions",
    "esm-flat10-zec": "esm-flat10-zec, zero emissions after 1000 PgC",
    "esm-flat10-cdr": "esm-flat10-cdr, removal after 1000 PgC",
    "esm-1pct-brch-750PgC": "esm-1pct-brch-750PgC, zero emissions after 750 PgC",
    "esm-1pct-brch-1000PgC": "esm-1pct-brch-1000PgC, zero emissions after 1000 PgC",
    "esm-1pct-brch-2000PgC": "esm-1pct-brch-2000PgC, zero emissions after 2000 PgC",
    "1pctCO2-cdr": "1pctCO2-cdr, ramp-up and ramp-down of CO2",
}
VARIABLES: dict[str, str] = {"tas": "Temperature (tas)", "pr": "Precipitation (pr)"}
Y_TITLE: dict[str, str] = {"tas": "Temperature anomaly (K)", "pr": "Precipitation (mm/day)"}
UNIT: dict[str, str] = {"tas": "K", "pr": "mm/day"}
SHARED = 1.15  # a K2 score within this factor of the best in-sample form is not called an emulator miss
TAGS = ("Stage 2: MESMER K2 draft", "Draft, not a submission")
PLOT_WIDTH_PX = 860  # data area of the 1280 px stage with margins l=96, r=300 and the y-axis labels
CHAR_PX = 7.0  # mean width of a 13 px IBM Plex Sans character
NB = " "  # keeps a number and its % sign on one line when the subtitle is wrapped


def pretty(name: str) -> str:
    """AR6 long name in plain words: 'N.W.North-America' -> 'N.W. North America'."""
    name = name.replace("-", " ").replace("Equatorial.", "Equatorial ").replace("&", " and ")
    return re.sub(r"\.(?=[A-Z][a-z])", ". ", name)


def in_region(name: str) -> str:
    """'In <name>' with the article that English needs ('In the Sahara', 'In Central Africa')."""
    if name == "South American Monsoon":
        return "In the South American Monsoon region"
    base = name.removesuffix(" (ocean part)")
    article = base.endswith(("Ocean", "Sea", "Plateau", "Peninsula")) or base.startswith(("Caribbean", "Mediterranean", "Sahara", "Russian", "Bay"))
    return f"In {'the ' if article else ''}{name}"


def round_sig(x: np.ndarray, digits: int = DIGITS) -> list[float | None]:
    """Values rounded to `digits` significant digits; non-finite values to None."""
    return [float(f"{v:.{digits}g}") if np.isfinite(v) else None for v in np.asarray(x, dtype=float)]


def segments(years: np.ndarray, members: np.ndarray) -> list[tuple[int, int, int]]:
    """(first year, last year, member count) of each stretch with a constant member count."""
    out: list[tuple[int, int, int]] = []
    for y, m in zip(years.astype(int), members.astype(int)):
        if out and out[-1][2] == m:
            out[-1] = (out[-1][0], y, m)
        else:
            out.append((y, y, m))
    return out


def members_text(segs: list[tuple[int, int, int]]) -> str:
    """Member counts in words, for example '33 members to 2014, 7 to 2039 and 1 after'."""
    word = lambda n: "member" if n == 1 else "members"
    if len(segs) == 1:
        return f"{segs[0][2]} {word(segs[0][2])} in every year"
    parts = [f"{segs[0][2]} {word(segs[0][2])} to {segs[0][1]}"] + [f"{m} to {b}" for _, b, m in segs[1:-1]]
    return ", ".join(parts) + f" and {segs[-1][2]} after"


def title_for(region: str, ratio: float, best: float) -> str:
    """Title sentence of one view, worded from the K2 draft score and the score of the best in-sample idealized form.

    Both scores are RMSE over the control-run noise of the ESM mean. Rule: at most 1.1 is close to that noise; within
    15 % of the best in-sample form (or below it) the excess is shared by a fit on the run itself, so it is not called
    an emulator miss; above that the wording follows the size (up to 2, then "misses").
    """
    r, b, where = f"{ratio:.2f}", f"{best:.2f}", in_region(region)
    if ratio <= 1.1:
        return f"{where}, the K2 draft forced response stays close to the control-run noise of the ESM mean ({r} times that noise)."
    if ratio <= SHARED * best:
        return (f"{where}, the K2 draft scores {r} times the control-run noise, close to the {b} of the best idealized form "
                "fitted on this run.")
    if ratio <= 2:
        return f"{where}, the K2 draft error is {r} times the control-run noise, above the {b} of the best idealized form."
    return f"{where}, the K2 draft misses the ESM mean by {r} times the control-run noise; the best idealized form reaches {b}."


def message_for(segs: list[tuple[int, int, int]], best: float, single_share: float | None, n_single: int) -> str:
    """Subtitle of one view: what is plotted, the yardstick, the in-sample comparison and the band share where it applies."""
    text = (f"We plot the ESM ensemble mean ({members_text(segs)}), the K2 draft forced response and the 5 to 95{NB}% band of its "
            f"200 realizations. Scores divide the RMSE by the noise expected from the control run at this member count, so 1 is "
            f"that noise; the best idealized form fitted on this run scores {best:.2f}.")
    if single_share is not None:
        text += (f" In single-member years about 90{NB}% of ESM values should fall inside the band; here {100 * single_share:.0f}{NB}% "
                 f"of {n_single} scored years do.")
    return text


def form_tag(share: float) -> str:
    """Tag naming the K2 form in the region: the area share of its cells where the gate keeps the memory kernel on GMT."""
    if share == 0:
        return "K2 form here: pattern scaling only"
    if share == 1:
        return "K2 form here: memory kernel on GMT"
    return f"K2 form here: memory kernel in {100 * share:.0f}{NB}% of the area"


def strip_labels(labels: list[tuple[float, str]], x_range: tuple[float, float]) -> list[dict]:
    """Annotations in a strip above the plot, one row up wherever a label would run into the one before it.

    Labels sit outside the data area so that they never cover a series; widths are estimated from the character count.
    """
    px_per_year = PLOT_WIDTH_PX / (x_range[1] - x_range[0])
    row_end: list[float] = []  # right edge (in px) of the last label in each row
    out = []
    for x, text in sorted(labels):
        start = (x - x_range[0]) * px_per_year
        row = next((i for i, end in enumerate(row_end) if start > end + 8), len(row_end))
        end = start + CHAR_PX * len(text) + 6
        if row == len(row_end):
            row_end.append(end)
        else:
            row_end[row] = end
        out.append(dict(showarrow=False, xref="x", x=x, yref="paper", y=1, yanchor="bottom", xanchor="left", xshift=3,
                        yshift=2 + 17 * row, text=text, font=dict(size=13, color="@muted")))
    return out


def view(d: xr.Dataset, abbrev: str, name: str, row: pd.Series, variable: str) -> dict:
    """Traces, layout, title and message of one scenario, variable and region."""
    years = d["year"].values.astype(int)
    if not np.all(np.diff(years) == 1):
        raise ValueError("years are not consecutive; x0/dx would misplace the series")
    r = d.sel(region=abbrev)
    esm, forced, low, high = (r[v].values for v in ("esm", "forced", "low", "high"))
    scored = d["scored"].values.astype(bool)
    members = d["members"].values
    segs = segments(years, members)
    single = scored & (members == 1)
    share = float(((esm >= low) & (esm <= high))[single].mean()) if single.any() else None

    x = dict(x0=int(years[0]), dx=1)
    fmt = f"%{{y:.3g}} {UNIT[variable]}"
    quiet = dict(type="scatter", mode="lines", line=dict(width=0), showlegend=False, **x)
    traces = [
        dict(quiet, y=round_sig(low), hovertemplate=f"5 % of realizations {fmt}<extra></extra>"),
        dict(quiet, y=round_sig(high), fill="tonexty", fillcolor=f"{HUE['mesmer_k2']}/0.2", showlegend=True,
             name="K2 draft, 5 to 95 % of<br>200 realizations", hovertemplate=f"95 % of realizations {fmt}<extra></extra>"),
        line(None, round_sig(esm), "ESM ensemble mean", HUE["esm"], width=1.4, hovertemplate=f"ESM mean {fmt}<extra></extra>", **x),
        line(None, round_sig(forced), "K2 draft forced response", HUE["mesmer_k2"], width=2.6,
             hovertemplate=f"K2 forced response {fmt}<extra></extra>", **x),
    ]
    for t in traces[2:]:
        t.pop("x")  # line() always sets x; x0/dx replace it

    shapes, labels = [], []
    if not scored.all():
        last = int(years[~scored].max())
        shapes.append(dict(type="rect", xref="x", yref="paper", x0=years[0] - 0.5, x1=last + 0.5, y0=0, y1=1,
                           fillcolor="@ink/0.05", line=dict(width=0), layer="below"))
        labels.append((years[0] - 0.5, "historical, not scored"))
    for first, _, m in segs[1:]:  # where the member count of the ESM mean changes
        shapes.append(dict(type="line", xref="x", yref="paper", x0=first - 0.5, x1=first - 0.5, y0=0, y1=1,
                           line=dict(color="@axis", width=1.2, dash="dot"), layer="below"))
        labels.append((first - 0.5, f"{m} {'member' if m == 1 else 'members'} from {first}"))
    annotations = strip_labels(labels, (years[0] - 1, years[-1] + 1))
    layout = dict(
        margin=dict(l=96, r=300, t=250, b=84),
        hovermode="x unified",
        xaxis=dict(title=dict(text="Year"), range=[years[0] - 1, years[-1] + 1]),
        yaxis=dict(title=dict(text=Y_TITLE[variable])),
        legend=dict(x=1.02, y=1.0, xanchor="left", yanchor="top"),
        shapes=shapes, annotations=annotations,
    )
    ratio, best = float(row["rmse_over_noise"]), float(row["stage1_best"])
    return dict(traces=traces, layout=layout, title=title_for(name, ratio, best), tags=[form_tag(float(row["memory_share"]))],
                message=message_for(segs, best, share, int(single.sum())))


def headline(table: pd.DataFrame, esm: str) -> pd.Series:
    """Default view of one ESM: the scenario, variable and region with the largest error over the noise (MES-6 item 6)."""
    rows = table[table["esm"] == esm]
    return rows.loc[rows["rmse_over_noise"].idxmax()]


def spec_for(esm: str, table: pd.DataFrame, names: dict[str, str]) -> FigureSpec:
    """The figure of one ESM: one view per scenario, variable and region."""
    scenarios = [s for s in SCENARIOS if all((SERIES / f"{esm}__{s}__{v}.nc").exists() for v in VARIABLES)]
    rows = table[table["esm"] == esm].set_index(["scenario", "variable", "region"])
    regions = list(xr.open_dataset(SERIES / f"{esm}__{scenarios[0]}__tas.nc")["region"].values.astype(str))
    views = {}
    for s in scenarios:
        for v in VARIABLES:
            with xr.open_dataset(SERIES / f"{esm}__{s}__{v}.nc") as d:
                d = d.load()
            if list(d["region"].values.astype(str)) != regions:
                raise ValueError(f"{esm} {s} {v}: region order differs")
            for a in regions:
                views[(s, v, a)] = view(d, a, pretty(names[a]), rows.loc[(s, v, a)], v)
    top = headline(table, esm)
    return FigureSpec(
        slug=f"k2_draft_series_{esm}",
        title=views[(top["scenario"], top["variable"], top["region"])]["title"],
        message=views[(top["scenario"], top["variable"], top["region"])]["message"],
        caption=(f"Regional series of {esm} on the 61 land-ocean separated AR6 regions. The ESM ensemble mean is taken over the "
                 "members of the run chain back to preindustrial; temperature is an anomaly against 1850 to 1900 for SSP runs and "
                 "against the control run for idealized runs, and precipitation is in mm/day. The K2 draft is the MESMER overshoot "
                 "configuration K2, driven by the GMT of the ESM smoothed with LOWESS over 21 years, with the grid fits of MESMER-O as they stand (no refit here). "
                 "Its memory state starts at the first value of the smoothed GMT driver. "
                 "Its band adds control-run variability to the forced response. The score in the title is the RMSE of the forced "
                 "response against the ESM mean over the scored years (from 2015 for SSP runs, all years for idealized runs), divided "
                 "by the control-run noise of that mean: the standard deviation of the ESM control run scaled to the member count of "
                 "the run. Variability under warming can exceed the control run, so a score above 1 is not by itself an emulator "
                 "error; the best idealized form, fitted on the scored run itself (Stage 1), shows how far a GMT-driven fit gets on "
                 f"the same yardstick. We call a view a miss only when the K2 score exceeds {SHARED:.2f} times that in-sample score. "
                 "The form tag gives the share of the region's area where the K2 gate keeps the memory kernel on GMT, in the fit "
                 "that made this forced response; elsewhere K2 is pattern scaling. In the draft fits the gate is the same across "
                 "a whole region, so the share is 0 or 1. Dotted lines mark years where the member count of the ESM mean changes. "
                 "The band share in the subtitle counts the scored single-member years of the plotted series (precipitation in "
                 "mm/day), so it can differ from the run-level coverage in validation.csv. "
                 f"The default view is the region with the largest score for {esm}."),
        controls=(Control("scenario", "Scenario", tuple((s, SCENARIOS[s]) for s in scenarios), str(top["scenario"])),
                  Control("variable", "Variable", tuple(VARIABLES.items()), str(top["variable"])),
                  Control("region", "Region", tuple((a, f"{pretty(names[a])} ({a})") for a in regions), str(top["region"]))),
        views=views,
        source="results/mesmer_k2_draft/series/ and validation_regions.csv (scripts/validate_mesmer_k2_draft.py, 2026-11-30)",
        tags=TAGS,
    )


def main(argv: list[str]) -> None:
    """Write one figure per ESM, then the figure list."""
    table = pd.read_csv(DRAFT / "validation_regions.csv")
    mask = kit.load_mask()
    names = dict(zip(mask["region"].values.astype(str), mask["region_name"].values.astype(str)))
    for esm in ESMS:
        path = write_figure(spec_for(esm, table, names), inline="--inline" in argv)
        print(f"{path}  {path.stat().st_size / 1e6:.1f} MB")
    write_index()


if __name__ == "__main__":
    main(sys.argv)
