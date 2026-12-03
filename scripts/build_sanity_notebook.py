"""Build the content-check notebook of the group kit, and its two preview copies.

The notebook is a thin wrapper around `group_kit/fastmip_sanity.py` (`SanityChecker`): one cell sets
the paths, finds the kit folder and builds the checker; each check is then one call with its caption
below. The kit copy imports nothing from this repository.

Writes, without outputs:
- `group_kit/fastmip_sanity_check.ipynb`: the shipped notebook, with template paths.
- `results/kit_sanity_preview/fastmip_sanity_check_stage{2,3}.ipynb`: the same cells, with the paths of the
  naive-PS baseline and the Stage 2 and Stage 3 drivers filled in, and the PNG folder set to that folder.
  Skipped with `--kit-only` (the paths come from `fastmip` and the data roots).

    uv run python scripts/build_sanity_notebook.py [--kit-only]

Execution: the menus need a browser; a headless run (nbconvert) of the default views sets `FASTMIP_STATIC=1`.
Environment variables `FASTMIP_SANITY_ROOT`, `_MODEL`, `_STAGE`, `_DRIVER`, `_PREVIEW` override the paths.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat

REPO: Path = Path(__file__).resolve().parents[1]
KIT_NOTEBOOK: Path = REPO / "group_kit" / "fastmip_sanity_check.ipynb"
PREVIEW_DIR: Path = REPO / "results" / "kit_sanity_preview"
TEMPLATE: dict[str, str] = {"root": "submission", "model": "MYEMU", "stage": "2",
                            "driver": "FASTMIP_phase3_input_ESM_GSAT_lowess21_v2026-11-09.csv", "preview": ""}

TITLE = r"""
# FASTMIP Phase 3: content check of your statistics files

`fastmip_check.py` checks the format of your files. This notebook looks at their content, in four checks:

1. **Contract and missing values**: one row per file and ESM (years, missing values, value range, first-year jump, realisation counts, FaIR member labels, and schema, unit or coordinate problems).
2. **Global driver agreement**: your `GLOBAL` tas against the driver (Stage 2: the ESM GSAT; Stage 3: the FaIR GSAT members you used, and the parting of the twin scenarios).
3. **Regional quantile series** (land and ocean regions of the mask file).
4. **Grid-cell maps** of the quantiles, their 5–95 % width and the mean.

Set the paths in the next cell and run all cells. The code is in `fastmip_sanity.py`, which must stay in the kit folder beside `spec.json` and `ar6_mask_g025.nc`; the notebook finds that folder from wherever it runs (or set the environment variable `FASTMIP_KIT_DIR`). A relative path is looked up in the folder where Jupyter runs, then in the kit folder. The notebook needs `numpy`, `xarray`, `netCDF4` and `matplotlib`; with `ipywidgets` it adds a menu below each figure. For a run without a browser, set `FASTMIP_STATIC=1`.
"""

SETUP = r"""
import os
import sys
from pathlib import Path

# --- Configuration: edit these lines (environment variables override them, for scripted runs) ---
SUBMISSION_ROOT = os.environ.get("FASTMIP_SANITY_ROOT", {root!r})  # the folder that holds <MODEL_NAME>/
MODEL_NAME = os.environ.get("FASTMIP_SANITY_MODEL", {model!r})
STAGE = int(os.environ.get("FASTMIP_SANITY_STAGE", {stage!r}))  # 2: ESM-driven runs, 3: FaIR-driven runs
DRIVER_PATH = os.environ.get("FASTMIP_SANITY_DRIVER", {driver!r})  # driver file of that stage
PREVIEW_DIR = os.environ.get("FASTMIP_SANITY_PREVIEW", {preview!r}) or None  # optional: save each default view as PNG

# Find the kit folder (the one with fastmip_sanity.py), from the kit folder, a folder above it or below it.
candidates = [Path(os.environ["FASTMIP_KIT_DIR"])] if os.environ.get("FASTMIP_KIT_DIR") else []
candidates += [Path.cwd(), Path.cwd() / "group_kit"] + [folder / "group_kit" for folder in Path.cwd().parents]
KIT_DIR = next((p.resolve() for p in candidates if (p / "fastmip_sanity.py").is_file()), None)
if KIT_DIR is None:
    raise FileNotFoundError("fastmip_sanity.py not found: run the notebook in the kit folder or set FASTMIP_KIT_DIR.")
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))
from fastmip_sanity import SanityChecker

checker = SanityChecker(SUBMISSION_ROOT, MODEL_NAME, STAGE, DRIVER_PATH, kit_dir=KIT_DIR, preview_dir=PREVIEW_DIR)
print(checker.summary())
"""

CONTRACT_CAPTION = r"""
**Check 1. Contract and missing values.** One row per file and ESM (`(across)`: the across-ESM file of Stage 3). The values are read up to the last driver year of each ESM (`last_driver_year` in `spec.json`; Stage 3: the last year of the file).

- `nan_in`: missing values in the mean, the 1 % and the 99 % quantile up to the last driver year (expected 0). `after`: finite mean values after it (expected 0).
- `q01_min`, `q99_max`: the smallest 1 % and the largest 99 % quantile. For pr (log10 ratio), ±1 is a factor of 10 against your climatology; it is flagged in regional files only (dry grid cells reach it).
- `jump0`: the step of the `GLOBAL` mean from the first to the second year over the median step of the next 29 years (regional files only). A value above 10 points to a start-up offset in the first year.
- `n_real`: `n_realisations` of the ESM (per-ESM coordinate if the file has it, else the global attribute); `fair_n`: FaIR member labels in `fair_config` for that ESM.
- `flags`: `ok`, or the broken rules. A file that is missing, or whose variables, units or coordinates do not match the spec, gets one row that names the problem; run `fastmip_check.py` for the details.

The flags of Check 1 are **advisory screening flags only**. Inspect a flagged series or file by hand to see whether the flag reflects an initialization or scaling error or only random noise. `fastmip_check.py` alone decides whether the format is accepted.
"""

DRIVER_CAPTION = r"""
**Check 2. Global driver agreement.**

*Stage 2, heat map.* Root-mean-square difference (K) between the `GLOBAL` entry of your regional `tas_mean` and the GSAT of the driver file, over the years of each ESM–scenario pair (blank: pair not in the driver file). The `GLOBAL` entry is the area-weighted mean of all cells, the same measure as the driver GSAT. A pattern-scaling emulator driven by the smoothed GSAT gives values well below 0.1 K; a value of several tenths points to a baseline, unit or start-year error.

*Stage 2, series.* One ESM and scenario (default: the first ESM of ssp534-over; the menu selects any pair). Top: your `GLOBAL` tas (mean in blue, 5–95 % band shaded) and the driver GSAT (ink, dashed). Bottom: mean and band minus the driver. The mean should follow the driver within a few hundredths of a K over the whole run, including the first years.

*Stage 3, panels.* Every scenario. Blue: the `GLOBAL` tas of your across-ESM regional file (median, 5–95 % band, which includes the spread between ESMs). Ink: the median (solid) and the 5 and 95 % (dotted) of the FaIR GSAT members listed in `fair_config`, read from the driver file. The emulator median should sit near the FaIR median; volcanic dips in FaIR are absent from an emulator that smooths its driver.

*Stage 3, twins.* HL-CTAP − HL, ML-CTAP − ML, VL-CTAP − VL (LN has no twin). Blue: the difference of the across-ESM `GLOBAL` tas means; ink: the mean difference of the FaIR GSAT over the members both runs share. Dotted lines mark the first year with a difference above 0.01 K (table: `emulator_parts`, `fair_parts`; `emulator_max_before`: the largest emulator difference before the FaIR twins part). With the same members and seeds in both runs, the emulator difference is 0 until the drivers part; an emulator that smooths each member (for example with a 21-year LOWESS) parts a few years earlier than FaIR.
"""

REGIONAL_CAPTION = r"""
**Check 3. Regional quantile series.** Default ESM and scenario, four regions of the mask file (land and ocean separated); tas in K (top) and pr as log10((pr + 0.1) / (pr_clim + 0.1)) (bottom). Shading: 5–95 % and 17–83 % of your realisations; blue line: median; dashed ink: mean. Stage 3 adds the across-ESM 5 and 95 % (orange). The quantiles must be ordered, the band must not collapse onto the mean (unless `n_realisations` = 1), and pr should stay within a few tenths of 0 in the reference period. The menu below the figure selects any variable, scenario, ESM (Stage 3: also the across-ESM file) and region.
"""

MAPS_CAPTION = r"""
**Check 4. Grid-cell maps.** Default ESM and scenario in the year of the largest `GLOBAL` tas mean: the 5, 50 and 95 % quantiles, the mean, and the 5–95 % width, for tas in K (top) and pr as log10 ratio (bottom). The quantile and mean maps share one colour scale per row, centred on 0 (red/blue: warmer/colder; green/brown: wetter/drier than your climatology); the width has its own scale. Ink lines: the land boundary of the mask (land fraction above 1/3). Look for missing cells, a grid that is shifted or flipped against the coastlines, and a width that is 0 or does not change between land and ocean. The menu selects any variable, scenario, ESM and year, and any of the 13 quantiles, the mean, the standard deviation, or the 5–95 % and 1–99 % widths (`q95 - q05`, `q99 - q01`). The mean and quantiles are drawn on a scale centred on 0; the standard deviation and widths are drawn on a scale that starts at 0.
"""


def notebook(defaults: dict[str, str]) -> nbformat.NotebookNode:
    """Return the notebook with the given configuration defaults (root, model, stage, driver, preview)."""
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    cells = [md(TITLE.strip()), code(SETUP.format(**defaults).strip()),
             code("checker.show_contract()"), md(CONTRACT_CAPTION.strip()),
             code("checker.show_driver_agreement()"), md(DRIVER_CAPTION.strip()),
             code("checker.show_regional_quantiles()"), md(REGIONAL_CAPTION.strip()),
             code("checker.show_gridcell_maps()"), md(MAPS_CAPTION.strip())]
    return nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}})


def preview_defaults(stage: int) -> dict[str, str]:
    """Return the configuration of a preview copy: the naive-PS baseline and the driver of one stage."""
    from fastmip import mesmer_k2 as mk, naive_ps
    from fastmip.stage1 import gmt_view

    folder = mk.SUBMISSION_FOLDERS["ESM" if stage == 2 else "FaIR"]
    driver = gmt_view.find_stage2() if stage == 2 else gmt_view.find_stage3()
    return {"root": str(mk.mesmer_paths.RESULTS_ROOT / naive_ps.FOLDER / folder), "model": naive_ps.EMULATOR,
            "stage": str(stage), "driver": str(driver), "preview": str(PREVIEW_DIR)}


def main() -> int:
    """Write the kit notebook and (unless --kit-only) the two preview copies, all without outputs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kit-only", action="store_true", help="write the kit notebook only")
    args = parser.parse_args()
    nbformat.write(notebook(TEMPLATE), KIT_NOTEBOOK)
    print(KIT_NOTEBOOK)
    if not args.kit_only:
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        for stage in (2, 3):
            out = PREVIEW_DIR / f"fastmip_sanity_check_stage{stage}.ipynb"
            nbformat.write(notebook(preview_defaults(stage)), out)
            print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
