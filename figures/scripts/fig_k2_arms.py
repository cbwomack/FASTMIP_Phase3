"""Figure: where each training-set arm of MESMER K2 gains or loses against the default set, relative to the noise.

Question shown (TODO MES-2, analysis step A1): per ESM and scenario family, does adding CO2-only, cooling or
the remaining pool runs to the K2 training set lower the error of the forced response beyond the control-run
noise, and does it raise the error anywhere (the veto).
Data: `results/mesmer_k2_arms/compare_families.csv`, written by `uv run python -m fastmip.mesmer_arms score`.
Run: uv run python figures/scripts/fig_k2_arms.py [--inline]
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from fastmip import mesmer_k2 as mk, paths
from fastmip.viz import Control, FigureSpec, heatmap, write_figure, write_index

TABLES = paths.REPO_ROOT / "results" / "mesmer_k2_arms"
ARMS: dict[str, str] = {"A2": "+ abrupt runs<br>and 1pctCO2", "A3": "+ cooling<br>runs", "A4": "all pool<br>data",
                        "A1-gateoff": "default set,<br>gate off"}
ADDED = ("A2", "A3", "A4")
VARIABLES: dict[str, str] = {"tas": "Temperature (tas)", "pr": "Precipitation (pr)"}
GROUPS: dict[str, str] = {"all": "All scored years", "ramp_up": "Ramp-up", "recovery": "Recovery",
                          "stabilization": "Stabilization"}
FAMILIES: dict[str, str] = {"flat10": "flat10 runs", "ZECMIP": "ZECMIP branches", "1pctCO2-cdr": "1pctCO2-cdr",
                            "ssp534-over": "SSP5-3.4 overshoot", "ssp119": "SSP1-1.9",
                            "ssp245 (control)": "SSP2-4.5 (control)"}
CO2_ONLY = ("flat10", "ZECMIP", "1pctCO2-cdr")
LIMIT = 0.5  # colour saturates here, in noise units
COLORSCALE = [[0.0, "@cat1"], [0.5, "@grid"], [1.0, "@cat3"]]  # better (negative) cyan, worse (positive) coral


def load() -> pd.DataFrame:
    """Family comparison against the default set, with the provisional verdict."""
    table = pd.read_csv(TABLES / "compare_families.csv", keep_default_na=False, na_values=[""])
    return table[table["reference"] == "A1"]


def members_text(members: str) -> str:
    """The member counts of the runs of one family, without repeats."""
    values = list(dict.fromkeys(members.split(",")))
    return "n = " + " and ".join(values)


def row_order(table: pd.DataFrame) -> list[tuple[str, str]]:
    """(ESM, family) rows in ESM order, then family order."""
    pairs = set(map(tuple, table[["esm", "family"]].drop_duplicates().to_numpy()))
    return [(e, f) for e in mk.ESMS for f in FAMILIES if (e, f) in pairs]


def cell_text(delta: float, verdict: str) -> str:
    """Printed value: plain beyond the noise, in parentheses within it."""
    if not np.isfinite(delta):
        return ""
    if verdict == "identical":
        return "0"
    value = f"{delta:+.3f}" if abs(delta) < 0.005 else f"{delta:+.2f}"  # a resolved change too small for two decimals
    return value if "beyond" in verdict else f"({value})"


def panel(d: pd.DataFrame, rows: list[tuple[str, str]], labels: list[str], variable: str, axis: str,
          colorbar: bool) -> dict:
    """One heatmap of one variable: rows ESM and family, columns the arms."""
    z, text, custom = [], [], []
    for (esm, family), label in zip(rows, labels):
        zr, tr, cr = [], [], []
        for arm in ARMS:
            hit = d[(d["esm"] == esm) & (d["family"] == family) & (d["variable"] == variable) & (d["arm"] == arm)]
            if hit.empty:
                zr.append(np.nan), tr.append(""), cr.append([label, "", "", "", "", "", ""])
                continue
            r = hit.iloc[0]
            beyond = "beyond" in r["verdict"]
            zr.append(float(np.clip(r["delta"], -LIMIT, LIMIT)) if beyond else 0.0)
            tr.append(cell_text(r["delta"], r["verdict"]))
            cr.append([label, ARMS[arm].replace("<br>", " "), f"{r['delta']:+.3f}", f"{r['noise_sd']:.3f}",
                       r["verdict"], f"{r['score_ref']:.2f} to {r['score_arm']:.2f}", r["runs"]])
        z.append(zr), text.append(tr), custom.append(cr)
    trace = heatmap(np.array(z, float), [ARMS[a] for a in ARMS], labels, diverging=True, zmin=-LIMIT, zmax=LIMIT,
                    text=text, colorbar_title="Change in error / control-run noise",
                    xaxis=axis, yaxis="y", customdata=custom, showscale=colorbar,
                    hovertemplate=("<b>%{customdata[0]}</b><br>%{customdata[1]}<br>change %{customdata[2]}, noise sd "
                                   "%{customdata[3]}<br>%{customdata[4]}<br>error / noise, default to arm: "
                                   "%{customdata[5]}<br>runs: %{customdata[6]}<extra></extra>"))
    trace["colorscale"] = COLORSCALE
    trace["textfont"] = dict(trace["textfont"], size=12)
    trace["colorbar"] |= dict(tickvals=[-LIMIT, -0.25, 0, 0.25, LIMIT], len=0.9,
                              ticktext=[f"-{LIMIT:g} better", "-0.25", "0", "+0.25", f"+{LIMIT:g} worse"])
    return trace


def sentences(d: pd.DataFrame) -> tuple[str, str]:
    """Title and message of one view, with the numbers taken from its rows."""
    added = d[d["arm"].isin(ADDED)]
    step = added[added["arm"] == "A2"]  # the only arm whose added runs are all CO2-only
    co2, ssp = step[step["family"].isin(CO2_ONLY)], step[~step["family"].isin(CO2_ONLY)]
    worse = added[added["verdict"] == "worse beyond the noise"]
    per_arm = worse.groupby("arm").size().reindex(list(ADDED), fill_value=0)
    gate = d[d["arm"] == "A1-gateoff"].dropna(subset=["delta"])
    best, worst = gate.loc[gate["delta"].idxmin()], gate.loc[gate["delta"].idxmax()]
    gate_worse = int((gate["verdict"] == "worse beyond the noise").sum())
    lo, hi = per_arm.min(), per_arm.max()
    count = f"{lo}" if lo == hi else f"{lo} to {hi}"
    veto = "so none passes the veto" if lo > 0 else f"so {int((per_arm == 0).sum())} of {len(ADDED)} pass the veto"
    gain = -co2["delta"].min() if len(co2) else np.nan
    loss = ssp["delta"].max() if len(ssp) else np.nan
    if np.isfinite(gain) and np.isfinite(loss):
        title = (f"Adding the abrupt runs and 1pctCO2 cuts the error on idealized runs by up to {gain:.2f} and raises it "
                 f"on SSP runs by up to {loss:.2f} control-run noise units")
    else:
        title = (f"Added training runs change the error by {added['delta'].min():+.2f} to {added['delta'].max():+.2f} "
                 f"control-run noise units")
    message = (f"Area-weighted mean change of the error over control-run noise (61 regions), arm minus default set; "
               f"negative (cyan) is better, and values in parentheses lie within twice the noise of the change. "
               f"Each arm with added data is worse beyond the noise in {count} of {len(added) // len(ADDED)} cells, {veto}. "
               f"The default set with the gate off is worse beyond the noise in {gate_worse} of {len(gate)} cells; its changes "
               f"range from {best['delta']:+.2f} ({best['esm']}, {FAMILIES[best['family']]}, {best['variable']}) to "
               f"{worst['delta']:+.2f} ({worst['esm']}, {FAMILIES[worst['family']]}, {worst['variable']}).")
    return title, message


def memory_text() -> str:
    """Caption sentences on the start of the memory state in prediction and fit, with the start values of the pieces."""
    pieces = pd.read_csv(TABLES / "gmt0_training_pieces.csv")
    abrupt, other = pieces[pieces["abrupt"]], pieces[~pieces["abrupt"]]
    return ("In the prediction, the memory state starts at the first value of the smoothed GMT driver; the fit itself still "
            "starts the memory state of each training piece at 0. The two starts differ most for the abrupt runs of the "
            f"second to fourth arms, whose smoothed GMT starts at up to {abrupt['abs_G_tilde0'].max():.2f} K; the other "
            f"training pieces start within {other['abs_G_tilde0'].max():.2f} K of 0.")


def view(table: pd.DataFrame, group: str) -> dict:
    """Traces, layout and sentences of one regime."""
    d = table[table["group"] == group]
    rows = row_order(table[table["group"] == "all"])
    first = d.drop_duplicates(["esm", "family"]).set_index(["esm", "family"])["members"]
    base = table[table["group"] == "all"].drop_duplicates(["esm", "family"]).set_index(["esm", "family"])["members"]
    labels = [f"{e} · {FAMILIES[f]} · {members_text(first.get((e, f), base[(e, f)]))}" for e, f in rows]
    traces = [panel(d, rows, labels, v, ax, ax == "x2") for v, ax in zip(VARIABLES, ("x", "x2"))]
    axis = dict(type="category", side="bottom", tickangle=0, tickfont=dict(size=12), showline=False, ticks="")
    layout = dict(
        margin=dict(l=40, r=40, t=232, b=86),
        title=dict(xref="container", x=0.02),
        xaxis=dict(axis, domain=[0.0, 0.43], title=dict(text=VARIABLES["tas"], standoff=6)),
        xaxis2=dict(axis, domain=[0.47, 0.90], title=dict(text=VARIABLES["pr"], standoff=6)),
        yaxis=dict(type="category", autorange="reversed", tickfont=dict(size=12), showline=False, ticks=""),
    )
    title, message = sentences(d)
    return dict(traces=traces, layout=layout, title=title, message=message,
                tags=[] if group == "all" else [f"Regime: {GROUPS[group].lower()}"])


def build() -> FigureSpec:
    """The figure with one view per regime."""
    table = load()
    views = {(g,): view(table, g) for g in GROUPS}
    return FigureSpec(
        slug="k2_arms",
        title=views[("all",)]["title"],
        message=views[("all",)]["message"],
        caption=("We refit MESMER K2 (pattern scaling on smoothed GMT plus two memory terms where the K2 gate is open) "
                 "on four training sets, all drawn from the MESMER-O data pool. The default set holds historical, ssp126, "
                 "ssp370 and ssp585 to 2100, plus ssp534-over and ssp119 where ssp126 ends in 2100. The second arm adds "
                 "abrupt-2xCO2, abrupt-4xCO2 and 1pctCO2; the third also adds the cooling runs ssp534-over, ssp119 and "
                 "1pctCO2-cdr; the fourth also adds ssp245, ssp434 and ssp460. A scored scenario that is in the pool is "
                 "left out of the fit that emulates it, and 1pctCO2-cdr also drops 1pctCO2. No flat10, ZECMIP or "
                 "esm-ssp534-over run enters training. The gate stays on in every arm; the last column keeps the memory "
                 "terms in every cell for the default set, because no arm with added data passes the veto. "
                 f"{memory_text()} "
                 "The forced response is driven by the Stage 2 driver table (ssp245 by the same LOWESS recipe) and scored "
                 "against the ESM ensemble mean: the RMSE over the scored years, divided by the control-run noise of the "
                 "mean (annual control standard deviation over the root of the member count), per land-ocean region. "
                 "The noise of a change is its standard deviation when a fresh control-noise draw is added to the target "
                 "at the run's member count (200 draws, shared by all arms). The rule 'worse beyond the noise' (change "
                 "above twice that standard deviation) is provisional. In families with several runs, the change is the "
                 "mean over runs and its noise the mean of their noise, since the runs share parent years. Runs with many "
                 "members resolve small changes; single-member runs have a large noise floor and change little in these "
                 "units, so compare cells within a row, not across rows."),
        controls=(Control("group", "Years scored", tuple(GROUPS.items()), "all"),),
        views=views,
        source="results/mesmer_k2_arms/compare_families.csv (python -m fastmip.mesmer_arms score, 2026-11-30)",
        tags=("Stage 2: MESMER K2 training sets", "Draft"),
    )


if __name__ == "__main__":
    print(write_figure(build(), inline="--inline" in sys.argv))
    print(write_index())
