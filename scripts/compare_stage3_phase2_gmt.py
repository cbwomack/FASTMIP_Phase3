"""Compare the GSAT of the CMIP7 scenarios in the Stage 3 FaIR table with the Phase 2 FaIR tables.

Answers one question from the groups: are the CMIP7 global temperatures of the Stage 3 driver file
the same as those of Phase 2? Reads the Phase 2 tables in the shared FASTMIP folder (env FASTMIP_ROOT) and
the newest Stage 3 table (`gmt_view.find_stage3`: shared folder or PROCESSED_ROOT), and prints a table.

    uv run python scripts/compare_stage3_phase2_gmt.py [--response forced]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from fastmip.esm.config import DataRoots
from fastmip.stage1 import gmt_view

FASTMIP_ROOT = Path(os.environ.get(gmt_view.FASTMIP_ROOT_VAR) or gmt_view.DEFAULT_FASTMIP_ROOT)
GSAT = gmt_view.FAIR_GSAT
KEYS = ["scenario", "ensemble_member"]
# Stage 3 code -> scenario name in the tables (decisions 2026-11-16 and 2026-12-01).
CMIP7 = {
    "HL": "SSP5 - Medium-Low Emissions_a",
    "ML": "SSP2 - Medium-Low Emissions",
    "LN": "SSP2 - Low Overshoot_a",
    "VL": "SSP1 - Very Low Emissions",
}


def read_gsat(path: Path) -> pd.DataFrame:
    """Return the GSAT rows of a climate-assessment table, indexed by scenario and member, columns = years."""
    parts = []
    for chunk in pd.read_csv(path, chunksize=20_000, low_memory=False):
        parts.append(chunk[chunk["variable"] == GSAT])
    table = pd.concat(parts, ignore_index=True)
    years = [c for c in table.columns if c.isdigit()]
    out = table.set_index(KEYS)[years]
    out.columns = out.columns.astype(int)
    return out


def compare(new: pd.DataFrame, old: pd.DataFrame, label: str) -> pd.DataFrame:
    """Compare the CMIP7 scenarios of two tables on their common years: member-wise and as distributions."""
    rows = []
    years = new.columns.intersection(old.columns)
    for code, name in CMIP7.items():
        row: dict[str, object] = {"against": label, "code": code, "scenario": name}
        if name not in old.index.get_level_values("scenario"):
            rows.append(row | {"in_old_table": False})
            continue
        a, b = new.loc[name, years], old.loc[name, years]
        members = a.index.intersection(b.index)
        diff = (a.loc[members] - b.loc[members]).abs().to_numpy()
        late = [y for y in years if 2015 <= y <= 2150]
        med_diff = (a[late].median() - b[late].median()).abs()
        rows.append(row | {
            "in_old_table": True,
            "members_new": len(a), "members_old": len(b), "members_common": len(members),
            "years": f"{years.min()}-{years.max()}",
            "max_abs_diff_memberwise_K": float(np.nanmax(diff)) if diff.size else np.nan,
            "max_abs_diff_median_2015_2150_K": float(med_diff.max()),
            "peak_median_new_K": float(a[late].median().max()), "peak_median_old_K": float(b[late].median().max()),
            "peak_year_new": int(a[late].median().idxmax()), "peak_year_old": int(b[late].median().idxmax()),
        })
    return pd.DataFrame(rows)


def main() -> int:
    """Print the comparison of the Stage 3 table with both Phase 2 CMIP7 versions."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--response", default="forced", choices=["forced", "full"])
    args = parser.parse_args()
    r = args.response
    forced = gmt_view.find_stage3()
    stage3 = forced.with_name(forced.name.replace("_forced_", f"_{r}_"))
    if not stage3.exists():  # the shared folder holds only the forced table; the full one stays in PROCESSED_ROOT
        stage3 = DataRoots.from_env().processed / gmt_view.STAGE3_PROCESSED_FOLDER / stage3.name
    print("Stage 3 table:", stage3)
    phase2 = FASTMIP_ROOT / "FASTMIP_phase2" / "CMIP7" / "fair"
    new = read_gsat(stage3)
    print("Stage 3 scenarios:", sorted(set(new.index.get_level_values("scenario"))))
    tables = []
    for version in ("v2026-10-23", "v2026-03-25"):
        old = read_gsat(phase2 / f"climate_assessment_CMIP7_{r}_{version}.csv")
        print(f"Phase 2 {version} scenarios:", sorted(set(old.index.get_level_values("scenario"))))
        tables.append(compare(new, old, version))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(pd.concat(tables, ignore_index=True).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
