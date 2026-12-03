"""Build notebooks/stage1_viewer.ipynb: the interactive views of the Stage 1 results.

The notebook only reads results/stage1 (it never fits). Run it in Jupyter
or VS Code with ipympl for interactive figures and cursor read-outs. A
headless run (nbconvert --execute) must set FASTMIP_STATIC=1: without a
browser, a cell with an ipympl figure never reports idle. Set
FASTMIP_RESULTS to another results folder (for example results/stage1/pilot).

    uv run python scripts/build_stage1_viewer_notebook.py
    FASTMIP_STATIC=1 uv run jupyter nbconvert --to notebook --execute --inplace notebooks/stage1_viewer.ipynb
"""

from __future__ import annotations

from pathlib import Path

import nbformat

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "stage1_viewer.ipynb"
CELLS: list = []


def md(text: str) -> None:
    """Append a markdown cell."""
    CELLS.append(nbformat.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    """Append a code cell."""
    CELLS.append(nbformat.v4.new_code_cell(text.strip()))


md(r"""
# Stage 1 viewer: the skill ceiling of each emulator class by ESM, run, variable and region

In Stage 1, every emulator form is fitted in every region to the Earth system model (ESM) ensemble mean on which it
is then tested. Because the training and test data are identical, each fit is the best in-sample emulator that its
class can produce, and no criterion is needed to select regions. The analysis asks whether the differences in skill
between the classes can be detected against internal variability, and in which regions they matter. MESMER-O asks a
different question, namely which minimal configuration captures the memory of the climate response where that memory
is warranted, and it therefore needs such a selection criterion.

Four configurations are compared: pattern scaling (PS), an impulse-response form with memory (IRF), and each of the
two with the aerosol optical depth as an additional predictor (PS+AOD and IRF+AOD). The AOD forms exist for the SSP
runs only, so on runs forced by CO2 alone the comparison reduces to pattern scaling against the impulse-response form.

The notebook reads the saved results (`results/stage1/fits`, `metrics` and `inventory.csv`) and does not fit any
model. Every metric is described in the metric registry (`src/fastmip/stage1/registry.py`), which records its name,
units, direction (whether higher or lower values are better), kind (a single configuration or a pair), scope (all
years or each overshoot regime), and the rule that aggregates the regions into the global row. Adding a metric
therefore requires a registry entry and a column in a metric table, but no change to the viewer.

The adopted metrics are the following:

- The *ceiling skill* is the in-sample root-mean-square error (RMSE) and the skill relative to pattern scaling.
- The *debiased gain* is the observed gain minus the gain that overfitting to noise alone would produce. It is
  estimated from null surrogates, in which control noise is added to the simpler form and both forms are refitted.
- The *detectability* is the surrogate p-value of a difference between two classes. A Benjamini-Hochberg correction
  across regions serves as a descriptive flag.
- The *power* and the *minimum detectable effect (MDE)* come from a second surrogate set whose truth is the richer
  form. The MDE is the smallest difference between classes that the available number of members can detect, and it
  separates the absence of a difference from a difference that cannot be resolved.
- The *relevance scale* comprises sigma_20 (the standard deviation of 20-year means of the control run), the noise
  of the target ensemble mean, and the spread between ESMs. The spread is the standard deviation across ESMs of the
  20-year means of the same run, corrected for internal variability, and it is undefined for runs of a single ESM.
- The *residual ceiling*, the *regime split*, and the *hysteresis error at matched global temperature* are
  secondary metrics.
""")

code(r"""
import os
import sys
from pathlib import Path

REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

# Interactive figures when ipympl is present; static figures otherwise (FASTMIP_STATIC=1 for headless runs).
STATIC = os.environ.get("FASTMIP_STATIC") == "1"
try:
    if STATIC:
        raise RuntimeError("static figures requested")
    get_ipython().run_line_magic("matplotlib", "widget")
except Exception:
    get_ipython().run_line_magic("matplotlib", "inline")
INTERACTIVE = "ipympl" in plt.get_backend()

from fastmip.stage1 import registry, viewer as v

FOLDER = Path(os.environ.get("FASTMIP_RESULTS", REPO_ROOT / "results" / "stage1"))
MAIN = v.load_results(FOLDER)
# The IRF variant "lag-only" (a_i >= 0) lives in variants/lags_nonnegative; the menu offers it when it exists.
VARIANTS = {"main": MAIN}
if (FOLDER / v.LAG_ONLY_FOLDER / "metrics").exists():
    VARIANTS["lag-only"] = v.load_results(FOLDER / v.LAG_ONLY_FOLDER)
pd.set_option("display.width", 200)
print(MAIN.availability.pivot_table(index="status", columns="variable", values="run", aggfunc="count", fill_value=0))
""")

md(r"""
## 1. The metric registry

Each row describes one metric. A metric of kind *single* scores one configuration (for example the RMSE), whereas a
*pairwise* metric compares a configuration A with a configuration B (for example the debiased gain, the
detectability and the MDE). A scope of `regime` means that the metric has values for all years together and for each
overshoot regime (ramp-up, recovery and stabilization). The global rule states how the GLOBAL row aggregates the 61
land-ocean AR6 regions. Metrics based on the mean squared error (MSE) first aggregate the area-weighted MSE and then
derive the skill, gain or RMSE from it.
""")

code(r"""
pd.DataFrame([{"metric": m.key, "kind": m.kind, "scope": m.scope, "direction": m.direction + " is better",
               "units": m.units, "global rule": m.global_rule, "secondary": m.secondary}
              for m in registry.metrics_of()]).set_index("metric")
""")

md(r"""
## 2. Availability

The table has one row for each combination of ESM, run and variable in the Stage 1 run table, with its status and
the reason for it. The status "available" means that the metric tables have been saved, "not computed" means that
the data are complete but the fit has not been run, and "no data" means that the chain of parent runs back to the
preindustrial state is incomplete.
""")

code(r"""
with pd.option_context("display.max_rows", 200, "display.max_colwidth", 120):
    display(MAIN.availability)
""")

md(r"""
## 3. The viewer

**Controls.** The menus apply to the whole figure. They select the ESM, the run, the variable (tas or pr), the
variant of the impulse-response form, the metric, the regime (for metrics with a regime scope), a filter for land or
ocean regions (applied to the map and the region menu), and either one configuration (for a single metric) or the
two configurations A and B (for a pairwise metric). In the main variant of the impulse-response form, the lag
amplitudes may take either sign and the terms are selected in each region; in the lag-only variant, all lag
amplitudes are non-negative (a_i >= 0).

**Ranking tables.** Two tables to the right of the map rank the configurations. The upper table aggregates all AR6
regions for the selected ESM, run, metric and regime, and it does not change when another region is selected. The
lower table has the same layout for the selected region. The configurations are ranked in the direction of the
metric. When the data cannot separate two adjacent configurations, that is, when the pairwise detectability test
favours neither, they share a tie group, written as `2=`. Configurations that do not exist for a run, such as the
AOD forms of a run forced by CO2 alone, are marked `n/a`. A pairwise metric scores each configuration against pattern
scaling.

**Map.** The map colours the AR6 regions by the selected metric. In the interactive figure, a click on a region
selects it, as does the region menu, and the selected region is outlined. For a pairwise metric, the map shows the
difference between A and B on a scale symmetric about zero, with stippling where the difference is not detectable.
Three map views are available:

- *difference or value* shows the selected metric;
- *detectability class* sorts the regions into three classes: detectable (A or B is better), not detectable but
  resolvable (the MDE is at most sigma_20), and not resolvable (the MDE exceeds sigma_20);
- *minimum detectable effect* shows the MDE itself, with stippling where it exceeds sigma_20.

The option "fix colour range" applies one colour limit to every ESM and run of a variable, so that maps of different
ESMs can be compared.

**Region explorer.** The panels below the map show, for the selected region, the global temperature G, the target
and the fits against time (dotted lines mark the joins of the run chain), the regional temperature T against G
(dashed after the peak of G), and the gains of the null and alternative surrogates for the selected pair together
with the observed gain.
""")

code(r"""
INITIAL = {"variable": "tas", "esm": "ACCESS-ESM1-5", "run": "esm-flat10-zec", "metric": "gain_debiased", "region": "NPO"}
ready = MAIN.availability[MAIN.availability.status == "available"]
if len(ready) and not ((ready.esm == INITIAL["esm"]) & (ready.run == INITIAL["run"])).any():
    INITIAL.update(ready.iloc[0][["esm", "run", "variable"]].to_dict())  # start on a run with results
VIEWER = v.Stage1App(VARIANTS, initial=INITIAL, interactive=INTERACTIVE, headless=STATIC)
display(VIEWER.widget())
VIEWER.draw();
""")

md(r"""
## 4. Counts of regions by detectability class

For the comparison of the impulse-response form with pattern scaling over all years, the table counts how many of
the 61 land-ocean AR6 regions show a detectable difference, how many show no detectable difference although the data
could resolve a difference of the size of the relevance scale, and how many cannot resolve such a difference at all.
""")

code(r"""
pw = MAIN.table("pairwise")
if len(pw):
    t = pw[(pw.group == "all") & (pw.comparison == "IRF vs PS") & (pw.abbrev != "GLOBAL")]
    display(t.groupby(["variable", "esm", "run"]).resolution.value_counts().unstack(fill_value=0))
""")


def main() -> None:
    """Write the notebook."""
    nb = nbformat.v4.new_notebook()
    nb.cells = CELLS
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, OUT)
    print(f"Wrote {OUT} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
