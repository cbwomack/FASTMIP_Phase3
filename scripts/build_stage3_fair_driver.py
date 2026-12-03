"""Build the Stage 3 FaIR driver tables (forced and full) from the Phase 2 CMIP7 and WIEMIP FaIR tables.

Seven scenarios: the CMIP7 overshoot runs HL, ML, LN and VL, and the WIEMIP stabilization runs
HL-CTAP, ML-CTAP and VL-CTAP. Rows are copied byte for byte from the sources; nothing is recomputed.
Why a rebuild: VL-CTAP is the twin of VL (SSP1 - Very Low Emissions), not of LN (T-008), and the
v2026-11-16 table had no VL.

The build fails if any of these does not hold:
1. the CSV headers of all sources are identical;
2. each scenario has 841 members x 12 variables = 10,092 rows, one per member and variable;
3. the GSAT rows of the six scenarios of v2026-11-16 are byte-identical to that table;
4. VL-CTAP - VL GSAT is at most 1e-6 K in every member up to 2035;
5. the written file, read back, has the same counts and the sha256 of the provenance file.

    uv run python scripts/build_stage3_fair_driver.py [--response forced full] [--version v2026-12-01] [--force]

Reads `$FASTMIP_ROOT/FASTMIP_phase2/{CMIP7,WIEMIP}/fair/` (read only). Writes
`$PROCESSED_ROOT/fastmip3_fair/climate_assessment_FASTMIP3-overshoot-twins_<response>_<version>.csv`
and `.provenance.json`. The PI copies the forced table to the shared Stage 3 folder.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from fastmip.esm.config import DataRoots
from fastmip.stage1 import gmt_view

VERSION = "v2026-12-01"
PREVIOUS = "v2026-11-16"
RESPONSES: tuple[str, ...] = ("forced", "full")
CMIP7_VERSION = "v2026-10-23"
FOLDER = "fastmip3_fair"
STEM = "climate_assessment_FASTMIP3-overshoot-twins"
N_MEMBERS, N_VARIABLES = 841, 12
GSAT = gmt_view.FAIR_GSAT
ID_COLUMNS = gmt_view.ID_COLUMNS
# Stage 3 code -> (scenario name in the source, source key), in delivery order.
SCENARIOS: dict[str, tuple[str, str]] = {
    "HL": ("SSP5 - Medium-Low Emissions_a", "CMIP7"),
    "ML": ("SSP2 - Medium-Low Emissions", "CMIP7"),
    "LN": ("SSP2 - Low Overshoot_a", "CMIP7"),
    "VL": ("SSP1 - Very Low Emissions", "CMIP7"),
    "HL-CTAP": ("HL-CTAP", "WIEMIP"),
    "ML-CTAP": ("ML-CTAP", "WIEMIP"),
    "VL-CTAP": ("VL-CTAP", "WIEMIP"),
}
# Overshoot run -> stabilization twin; LN has no twin. ("VL-CTAP", "LN") is the rejected pairing, kept as a check.
TWINS: tuple[tuple[str, str], ...] = (("HL", "HL-CTAP"), ("ML", "ML-CTAP"), ("VL", "VL-CTAP"), ("LN", "VL-CTAP"))
TWIN_BITWISE_UNTIL, TWIN_TOL_K = 2035, 1e-6
PARTING_TOL_K = 0.01
STATS_YEARS: tuple[int, ...] = (2050, 2062, 2100, 2150)
MIN_FREE_BYTES = 1e12  # shared server: never leave less than 1 TB free


def source_paths(fastmip_root: Path, response: str) -> dict[str, Path]:
    """Return the CMIP7 and WIEMIP FaIR tables of one response below the shared FASTMIP root."""
    phase2 = fastmip_root / "FASTMIP_phase2"
    return {"CMIP7": phase2 / "CMIP7" / "fair" / f"climate_assessment_CMIP7_{response}_{CMIP7_VERSION}.csv",
            "WIEMIP": phase2 / "WIEMIP" / "fair" / f"climate_assessment_WIEMIP_{response}.csv"}


def sha256(path: Path) -> str:
    """Return the sha256 of a file, read in 16 MB blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def id_fields(line: bytes) -> list[str]:
    """Return the identifier columns of one raw CSV line (csv-parsed, so quoted commas are safe)."""
    prefix = line[:600].decode(errors="replace")  # the ids sit well inside the first 600 bytes; values follow
    return next(csv.reader([prefix]))[:len(ID_COLUMNS)]


@dataclass
class ScenarioRows:
    """The raw lines of one scenario, in source order, with the ids needed for the checks."""

    lines: list[bytes]
    keys: list[tuple[str, str]]  # (ensemble_member, variable) per line
    calibrations: set[str]


def read_source(path: Path, wanted: dict[str, str]) -> tuple[bytes, dict[str, ScenarioRows]]:
    """Return the raw header and the raw lines of the wanted scenarios (name -> code) of one source table."""
    col = {c: ID_COLUMNS.index(c) for c in ("scenario", "variable", "ensemble_member", "calibration")}
    out = {code: ScenarioRows([], [], set()) for code in wanted.values()}
    with open(path, "rb") as f:
        header = f.readline()
        if tuple(next(csv.reader([header.decode()]))[:len(ID_COLUMNS)]) != ID_COLUMNS:
            raise ValueError(f"{path.name}: identifier columns differ from {ID_COLUMNS}.")
        for line in f:
            ids = id_fields(line)
            code = wanted.get(ids[col["scenario"]])
            if code is None:
                continue
            rows = out[code]
            rows.lines.append(line)
            rows.keys.append((ids[col["ensemble_member"]], ids[col["variable"]]))
            rows.calibrations.add(ids[col["calibration"]])
    return header, out


def check_counts(code: str, keys: list[tuple[str, str]]) -> dict[str, int]:
    """Return rows, members and variables of one scenario; raise unless 841 x 12, each pair once."""
    members = {m for m, _ in keys}
    variables = {v for _, v in keys}
    repeated = [k for k, n in Counter(keys).items() if n > 1]
    counts = {"rows": len(keys), "members": len(members), "variables": len(variables)}
    if (counts != {"rows": N_MEMBERS * N_VARIABLES, "members": N_MEMBERS, "variables": N_VARIABLES}
            or repeated or GSAT not in variables):
        raise ValueError(f"{code}: counts {counts}, {len(repeated)} repeated member-variable pairs, "
                         f"GSAT present: {GSAT in variables}; expected {N_MEMBERS} x {N_VARIABLES}, each once.")
    return counts


def gsat_lines(rows: ScenarioRows) -> dict[str, bytes]:
    """Return member -> raw GSAT line of one scenario."""
    return {m: line for line, (m, v) in zip(rows.lines, rows.keys) if v == GSAT}


def gsat_array(lines: dict[str, bytes], members: list[str], n_id: int = len(ID_COLUMNS)) -> np.ndarray:
    """Return the GSAT (member, year) of the given members from their raw lines (empty cells as NaN)."""
    out = []
    for m in members:
        values = next(csv.reader([lines[m].decode()]))[n_id:]
        out.append([float(x) if x else np.nan for x in values])
    return np.array(out)


def twin_stats(years: np.ndarray, lead: np.ndarray, twin: np.ndarray) -> dict[str, Any]:
    """Return the statistics of twin minus lead GSAT (member, year), members in the same order."""
    diff = twin - lead
    mean, median = np.nanmean(diff, axis=0), np.nanmedian(diff, axis=0)
    early = years <= TWIN_BITWISE_UNTIL
    m_lead, m_twin = np.nanmean(lead, axis=0), np.nanmean(twin, axis=0)
    scored = (years >= 2015) & (years <= 2150)

    def first(values: np.ndarray) -> int | None:
        """Return the first year in which |values| exceeds the parting tolerance."""
        hit = np.flatnonzero(np.abs(values) > PARTING_TOL_K)
        return int(years[hit[0]]) if len(hit) else None

    extreme = int(np.nanargmax(np.abs(np.where(scored, mean, 0.0))))
    any_diff = np.flatnonzero(np.nanmax(np.abs(diff), axis=0) > 0)
    return {
        "members": int(len(diff)),
        f"max_abs_diff_memberwise_to_{TWIN_BITWISE_UNTIL}_K": float(np.nanmax(np.abs(diff[:, early]))),
        "first_year_any_member_diff": int(years[any_diff[0]]) if len(any_diff) else None,
        f"first_year_mean_diff_above_{PARTING_TOL_K}_K": first(mean),
        f"first_year_median_diff_above_{PARTING_TOL_K}_K": first(median),
        "largest_mean_diff_2015_2150_K": float(mean[extreme]), "largest_mean_diff_year": int(years[extreme]),
        "mean_diff_K": {str(y): float(mean[years == y][0]) for y in STATS_YEARS if (years == y).any()},
        "peak_mean_lead_K": float(np.nanmax(np.where(scored, m_lead, -np.inf))),
        "peak_year_lead": int(years[np.nanargmax(np.where(scored, m_lead, -np.inf))]),
        "peak_mean_twin_K": float(np.nanmax(np.where(scored, m_twin, -np.inf))),
        "peak_year_twin": int(years[np.nanargmax(np.where(scored, m_twin, -np.inf))]),
    }


def check_free_space(folder: Path, expected_bytes: int) -> None:
    """Raise if the write exceeds 1 % of the free space or leaves less than 1 TB free (shared-server rule)."""
    free = shutil.disk_usage(folder).free
    if expected_bytes > 0.01 * free or free - expected_bytes < MIN_FREE_BYTES:
        raise OSError(f"Not enough free space in {folder}: {free / 1e12:.2f} TB free, write {expected_bytes / 1e9:.1f} GB.")


def read_back(path: Path) -> dict[str, dict[str, int]]:
    """Return rows, members and variables per scenario name of a written table (check 5)."""
    col = {c: ID_COLUMNS.index(c) for c in ("scenario", "variable", "ensemble_member")}
    keys: dict[str, list[tuple[str, str]]] = {}
    with open(path, "rb") as f:
        f.readline()
        for line in f:
            ids = id_fields(line)
            keys.setdefault(ids[col["scenario"]], []).append((ids[col["ensemble_member"]], ids[col["variable"]]))
    names = {name: code for code, (name, _) in SCENARIOS.items()}
    return {name: check_counts(names.get(name, name), k) for name, k in keys.items()}


def build(response: str, fastmip_root: Path, out_dir: Path, version: str = VERSION, force: bool = False) -> Path:
    """Write the Stage 3 table of one response and its provenance file after all checks; return the table path."""
    out = out_dir / f"{STEM}_{response}_{version}.csv"
    previous = out_dir / f"{STEM}_{response}_{PREVIOUS}.csv"
    if out.exists() and not force:
        raise FileExistsError(f"{out} exists; pass --force to replace it.")
    sources = source_paths(fastmip_root, response)
    headers: dict[str, bytes] = {}
    rows: dict[str, ScenarioRows] = {}
    for key, path in sources.items():
        wanted = {name: code for code, (name, src) in SCENARIOS.items() if src == key}
        headers[key], found = read_source(path, wanted)
        rows |= found
        print(f"read {path.name}: " + ", ".join(f"{c} {len(found[c].lines)}" for c in found), flush=True)
    if len(set(headers.values())) != 1:  # check 1
        raise ValueError(f"CSV headers differ between {', '.join(p.name for p in sources.values())}.")
    header = headers["CMIP7"]
    counts = {code: check_counts(code, rows[code].keys) for code in SCENARIOS}  # check 2
    years = np.array([int(float(c)) for c in next(csv.reader([header.decode()]))[len(ID_COLUMNS):]])

    # Check 3: the six scenarios of the previous table keep their GSAT rows byte for byte.
    _, old = read_source(previous, {name: code for code, (name, _) in SCENARIOS.items()})
    regression: dict[str, dict[str, Any]] = {}
    for code, old_rows in old.items():
        if not old_rows.lines:
            continue
        new_g, old_g = gsat_lines(rows[code]), gsat_lines(old_rows)
        same_gsat = new_g == old_g
        same_all = sorted(rows[code].lines) == sorted(old_rows.lines)
        regression[code] = {"gsat_rows_identical": same_gsat, "all_rows_identical": same_all}
        if not same_gsat:
            raise ValueError(f"{code}: GSAT rows differ from {previous.name}.")
    if sorted(regression) != sorted(c for c in SCENARIOS if c != "VL"):
        raise ValueError(f"{previous.name} holds {sorted(regression)}, expected the six scenarios without VL.")

    # Check 4: VL-CTAP equals VL up to 2035 in every member; statistics of every pair.
    twins: dict[str, dict[str, Any]] = {}
    for lead, twin in TWINS:
        lead_g, twin_g = gsat_lines(rows[lead]), gsat_lines(rows[twin])
        if set(lead_g) != set(twin_g):
            raise ValueError(f"{twin} and {lead} hold different FaIR members.")
        members = sorted(lead_g, key=lambda m: (len(m), m))
        twins[f"{twin} - {lead}"] = twin_stats(years, gsat_array(lead_g, members), gsat_array(twin_g, members))
    vl = twins["VL-CTAP - VL"][f"max_abs_diff_memberwise_to_{TWIN_BITWISE_UNTIL}_K"]
    if not vl <= TWIN_TOL_K:
        raise ValueError(f"VL-CTAP - VL GSAT reaches {vl:.3g} K before {TWIN_BITWISE_UNTIL}; tolerance {TWIN_TOL_K} K.")

    size = len(header) + sum(len(line) for r in rows.values() for line in r.lines)
    check_free_space(out_dir, size)
    partial = out.with_name(out.name + ".partial")
    with open(partial, "wb") as f:
        f.write(header)
        for code in SCENARIOS:
            f.writelines(rows[code].lines)
    digest = sha256(partial)
    written = read_back(partial)  # check 5
    expected = {name: counts[code] for code, (name, _) in SCENARIOS.items()}
    if written != expected:
        raise ValueError(f"Read-back counts differ: {written} against {expected}.")
    partial.replace(out)

    provenance = {
        "file": out.name, "created_utc": datetime.now(timezone.utc).isoformat(), "sha256": digest,
        "bytes": out.stat().st_size, "builder": "scripts/build_stage3_fair_driver.py", "response": response,
        "content": "CMIP7 overshoot scenarios HL, ML, LN, VL and the WIEMIP CTAP scenarios HL-CTAP, ML-CTAP, "
                   "VL-CTAP; rows copied byte for byte from the sources, in this scenario order",
        "scenario_codes": {name: code for code, (name, _) in SCENARIOS.items()},
        "twin_pairs": {"HL": "HL-CTAP", "ML": "ML-CTAP", "VL": "VL-CTAP", "LN": None},
        "code_basis": "HL, ML, LN matched by name and median GSAT peak year (decision 2026-11-16); VL is the "
                      f"twin of VL-CTAP: identical GSAT in all members to {TWIN_BITWISE_UNTIL} (T-008)",
        "sources": [{"file": str(p), "sha256": sha256(p)} for p in sources.values()],
        "header_identical_across_sources": True,
        "data_rows": sum(c["rows"] for c in counts.values()),
        "scenarios": {code: {"name": name, "source": sources[src].name, **counts[code],
                             "calibration": sorted(rows[code].calibrations)}
                      for code, (name, src) in SCENARIOS.items()},
        "regression_against": {"file": previous.name, "sha256": sha256(previous), "scenarios": regression},
        "twin_checks": {"tolerance_K": TWIN_TOL_K, "bitwise_until": TWIN_BITWISE_UNTIL,
                        "parting_tolerance_K": PARTING_TOL_K, "pairs": twins},
    }
    out.with_name(out.name + ".provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    """Build the requested responses and print a short summary of each."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--response", nargs="+", default=list(RESPONSES), choices=RESPONSES)
    parser.add_argument("--version", default=VERSION)
    parser.add_argument("--fastmip-root", type=Path,
                        default=Path(os.environ.get(gmt_view.FASTMIP_ROOT_VAR) or gmt_view.DEFAULT_FASTMIP_ROOT))
    parser.add_argument("--processed-root", help="processed tree (env PROCESSED_ROOT)")
    parser.add_argument("--force", action="store_true", help="replace an existing table of this version")
    args = parser.parse_args(argv)
    out_dir = DataRoots.from_env(processed=args.processed_root).processed / FOLDER
    for response in args.response:
        path = build(response, args.fastmip_root, out_dir, args.version, args.force)
        prov = json.loads(path.with_name(path.name + ".provenance.json").read_text())
        print(f"\n{path}\n  sha256 {prov['sha256']}  data rows {prov['data_rows']}")
        for code, s in prov["scenarios"].items():
            print(f"  {code:8s} {s['rows']} rows, {s['members']} members, {s['variables']} variables, {s['calibration']}")
        for code, r in prov["regression_against"]["scenarios"].items():
            print(f"  {code:8s} vs {PREVIOUS}: GSAT identical {r['gsat_rows_identical']}, all rows {r['all_rows_identical']}")
        print(json.dumps(prov["twin_checks"]["pairs"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
