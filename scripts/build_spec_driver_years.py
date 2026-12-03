"""Write the last driver year of every ESM and scenario of Stage 2 into group_kit/spec.json.

The checker allows missing values only after this year (runs of one scenario
differ in length between ESMs). Years above the last year of the spec are cut.

    uv run python scripts/build_spec_driver_years.py
"""

from __future__ import annotations

import json

from fastmip import kit, paths
from fastmip.stage1 import gmt_view

KEY = "last_driver_year"


def last_years(last_allowed: int) -> tuple[dict[str, dict[str, int]], str]:
    """Return {scenario: {ESM: last year}} of the newest Stage 2 driver table, and the table's file name."""
    driver = gmt_view.find_stage2()
    table = gmt_view.load_master(driver)
    out: dict[str, dict[str, int]] = {}
    for esm in gmt_view.esm_names(table):
        for scenario in gmt_view.scenario_names(table, esm):
            years, _ = gmt_view.series(table, esm, scenario, "GSAT")
            out.setdefault(scenario, {})[esm] = min(int(years[-1]), last_allowed)
    return {scenario: dict(sorted(esms.items())) for scenario, esms in sorted(out.items())}, driver.name


def main() -> int:
    """Update spec.json in place."""
    spec = kit.load_spec()
    table, source = last_years(spec["years"]["last"])
    spec[KEY] = {"source": source, "ESM": table}
    (paths.GROUP_KIT / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(json.dumps(spec[KEY], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
