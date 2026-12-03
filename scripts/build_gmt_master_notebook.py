"""Build notebooks/gmt_master_viewer.ipynb: the interactive view of the Stage 2 ESM master table and the Stage 3 FaIR input.

The notebook reads only the master table. Run it in Jupyter or VS Code for the
menus. A headless run must set FASTMIP_STATIC=1: without a browser, a figure in
an output widget makes the run wait for the cell timeout.

    uv run python scripts/build_gmt_master_notebook.py
    FASTMIP_STATIC=1 uv run jupyter nbconvert --to notebook --execute --inplace notebooks/gmt_master_viewer.ipynb
"""

from __future__ import annotations

from pathlib import Path

import nbformat

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "gmt_master_viewer.ipynb"
CELLS: list = []


def md(text: str) -> None:
    """Append a markdown cell."""
    CELLS.append(nbformat.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    """Append a code cell."""
    CELLS.append(nbformat.v4.new_code_cell(text.strip()))


md(r"""
# FASTMIP Phase 3: global temperature drivers of Stages 2 and 3

This notebook shows the global temperature series that drive the emulators in Stage 2 and Stage 3. The menus
select a stage and then a single scenario or all scenarios. For Stage 2, two further menus select the Earth system
model (ESM) and the temperature measure.

**Stage 2 (ESM-driven).** The series are read from the Stage 2 input table in the shared FASTMIP folder
(`FASTMIP_phase3/FASTMIP_phase3/stage2/`). The global surface air temperature (GSAT) is the area-weighted mean of
the near-surface air temperature anomaly over all grid cells. The measure menu also offers the global mean surface
temperature (GMST) and the global mean temperature over land cells only (GMT). The land-only GMT exists only in the
internal master table (`v.find_master()`), which the viewer can read as well. Each series is the ensemble mean of its run, joined to its preindustrial parent
runs and smoothed with a 21-year LOWESS filter. Scenario runs use calendar years. Idealized runs use pseudo-calendar
years, in which the first year of the run chain is labeled 1850. Each scenario family has one colour, and the line
style distinguishes the runs within a family.

**Stage 3 (FaIR-driven).** The series are read from the newest forced FaIR table. The notebook looks for it in the
shared FASTMIP folder (`FASTMIP_phase3/FASTMIP_phase3/stage3/`) and, for a version that has not yet been copied
there, in the folder `fastmip3_fair/` below the processed data root (the environment variable `PROCESSED_ROOT`). The
table holds the GSAT of the CMIP7 overshoot scenarios HL, ML, LN and VL and of the WIEMIP stabilization scenarios
HL-CTAP, ML-CTAP and VL-CTAP. The line shows the mean over the FaIR members, and the shading shows their 2.5 to
97.5% range. The two scenarios of each twin pair share a colour (HL with HL-CTAP, ML with ML-CTAP, VL with VL-CTAP),
with the overshoot scenario drawn solid and the stabilization scenario dashed. LN has no twin. Because the FaIR
GSAT is anchored to 1.05 K over 2004 to 2024, its 1850 to 1900 mean is not exactly zero.
""")

code(r"""
import os
import sys
from pathlib import Path

REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(REPO_ROOT))

from IPython.display import display

# FASTMIP_STATIC=1 for headless runs: one figure, no menus.
STATIC = os.environ.get("FASTMIP_STATIC") == "1"

from fastmip.stage1 import gmt_view as v

STAGE2 = v.find_stage2()
TABLE = v.load_master(STAGE2)
print(STAGE2.name)
print(f"{TABLE['climate_model'].nunique()} ESMs, {TABLE.groupby(['climate_model', 'scenario']).ngroups} runs")

try:  # Stage 3 reads about 1 GB, so this takes a few seconds
    STAGE3 = v.find_stage3()
    ENSEMBLES = v.load_stage3(STAGE3)
    print(STAGE3.name)
    print(", ".join(f"{code} ({e.members} members)" for code, e in ENSEMBLES.items()))
except FileNotFoundError as error:
    ENSEMBLES = {}
    print(f"Stage 3 is not available: {error}")
""")

md(r"""
## Temperature anomalies

Each change of a menu redraws the figure. In a static run without menus, the figure shows Stage 2 for the first
ESM with all of its scenarios.
""")

code(r"""
VIEWER = v.GmtViewer(TABLE, headless=STATIC, ensembles=ENSEMBLES)
if STATIC:
    VIEWER.draw()
    display(VIEWER.image())
else:
    display(VIEWER.widget())
    VIEWER.draw()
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
