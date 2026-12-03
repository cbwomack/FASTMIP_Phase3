"""Audit the Stage 1 ESM data on disk: raw, cmip6-ng and processed, per ESM x experiment x variable x variant.

Writes results/stage1/data_audit.csv. One row per variant that any source holds:

- raw: member labels and years from the CMIP file names in RAW_ROOT;
- cmip6-ng: annual g025 member files (read-only source of the MESMER-O files);
- processed: annual member files and the ensemble mean (with its members and
  years) of the land-ocean separated regions (AR6LO, the Stage 1 input), and for
  tas the anomaly ensemble mean; the ensemble means of the unmasked regions (AR6,
  read by MESMER-O) and of the g025 grid are checked for presence.

od550aer is audited only for the SSP chains (decision 2026-10-08). Usage:

    uv run python scripts/stage1_data_audit.py [--out results/stage1/data_audit.csv]
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
import xarray as xr

from fastmip.esm import config
from fastmip.esm.config import DataRoots
from fastmip.esm.naming import MEMBER_RE, parse_cmip_name, processed_path
from fastmip.stage1 import inputs

ESMS: tuple[str, ...] = ("ACCESS-ESM1-5", "CanESM5", "MPI-ESM1-2-LR", "IPSL-CM6A-LR", "MIROC6")
GROUPS: dict[str, tuple[str, ...]] = {
    "flat10": ("esm-flat10", "esm-flat10-zec", "esm-flat10-cdr"),
    "ZECMIP": ("esm-1pct-brch-750PgC", "esm-1pct-brch-1000PgC", "esm-1pct-brch-2000PgC", "esm-1pctCO2", "1pctCO2"),
    "CDRMIP": ("1pctCO2-cdr",),
    "SSP": ("ssp119", "ssp534-over", "historical", "ssp585"),
    "control": ("piControl", "esm-piControl"),
}
AOD_EXPERIMENTS: tuple[str, ...] = GROUPS["SSP"]
RESULTS = Path(__file__).resolve().parents[1] / "results" / "stage1"
# Both region trees and the grid; Stage 1 reads inputs.REGION_SPATIAL (AR6LO).
SPATIALS: tuple[str, ...] = ("AR6", inputs.REGION_SPATIAL, "g025")


def variables_of(experiment: str) -> tuple[str, ...]:
    """Return the audited variables: tas and pr, plus od550aer for the SSP chain pieces."""
    return ("tas", "pr", "od550aer") if experiment in AOD_EXPERIMENTS else ("tas", "pr")


def _variant(member: str) -> str:
    return MEMBER_RE.match(member)["variant"]


def _r(member: str) -> int:
    return int(re.match(r"r(\d+)", member)[1])


def _span(years: list[int]) -> str:
    return f"{min(years)}-{max(years)}" if years else ""


def raw_index(roots: DataRoots) -> dict[tuple[str, str, str, str], dict[str, list[int]]]:
    """Return {(esm, exp, var, variant): {member: [first and last years of its files]}} from the raw tree."""
    out: dict[tuple[str, str, str, str], dict[str, list[int]]] = defaultdict(dict)
    for esm in ESMS:
        for f in (roots.raw / esm).glob("*/*/*/*.nc"):
            name = parse_cmip_name(f.name)
            if name is None or name.model != esm or not MEMBER_RE.match(name.member):
                continue
            years = [y for y in (name.start_year, name.end_year) if y is not None]
            out[esm, name.experiment, name.variable, _variant(name.member)].setdefault(name.member, []).extend(years)
    return out


def cmip6ng_index(root: Path) -> dict[tuple[str, str, str, str], list[str]]:
    """Return {(esm, exp, var, variant): [members]} of the annual g025 cmip6-ng files."""
    out: dict[tuple[str, str, str, str], list[str]] = defaultdict(list)
    pattern = re.compile(r"^(tas|pr)_ann_([^_]+)_([^_]+)_(r\d+i\d+p\d+f\d+)_g025\.nc$")
    for var in ("tas", "pr"):
        folder = root / var / "ann" / "g025"
        if not folder.is_dir():
            continue
        for p in folder.iterdir():
            m = pattern.match(p.name)
            if m and m[2] in ESMS:
                out[m[2], m[3], var, _variant(m[4])].append(m[4])
    return out


def processed_members(roots: DataRoots, esm: str, exp: str, var: str) -> dict[str, list[str]]:
    """Return {variant: [members]} of the annual Stage 1 region member files (anomalies for tas)."""
    anomaly = var in config.ANOMALY_VARIABLES
    folder = processed_path(roots, var, "ann", inputs.REGION_SPATIAL, esm, exp, "x", "member", anomaly=anomaly).parent
    out: dict[str, list[str]] = defaultdict(list)
    if folder.is_dir():
        for p in folder.iterdir():
            m = re.search(r"_(r\d+i\d+p\d+f\d+)_member", p.name)
            if m:
                out[_variant(m[1])].append(m[1])
    return out


def ensmean_variants(roots: DataRoots, esm: str, exp: str, var: str) -> set[str]:
    """Return the variants that have an annual Stage 1 region ensemble-mean file (absolute or anomaly)."""
    found = set()
    for anomaly in (False, True):
        folder = processed_path(roots, var, "ann", inputs.REGION_SPATIAL, esm, exp, "x", "ensmean", anomaly=anomaly).parent
        if folder.is_dir():
            found |= {m[1] for p in folder.iterdir() if (m := re.search(r"_(i\d+p\d+f\d+)_ensmean", p.name))}
    return found


def ensmean_info(path: Path) -> tuple[str, str, int]:
    """Return (years, members attribute, largest member count) of one ensemble-mean file."""
    with xr.open_dataset(path, decode_times=False) as ds:
        years = ds["year"].values.astype(int) if "year" in ds.dims else []
        members = ds.attrs.get("members", "")
        n = int(ds["n_members"].max()) if "n_members" in ds else len(members.split())
    return (f"{years[0]}-{years[-1]}" if len(years) else ""), members, n


def audit(roots: DataRoots, cmip6ng: Path = config.CMIP6NG_ROOT) -> pd.DataFrame:
    """Return the audit table (one row per ESM x experiment x variable x variant on any source)."""
    raw, ng = raw_index(roots), cmip6ng_index(cmip6ng)
    rows = []
    for esm in ESMS:
        for group, experiments in GROUPS.items():
            for exp in experiments:
                for var in variables_of(exp):
                    members = processed_members(roots, esm, exp, var)
                    variants = ({v for (e, x, w, v) in raw if (e, x, w) == (esm, exp, var)}
                                | {v for (e, x, w, v) in ng if (e, x, w) == (esm, exp, var)}
                                | set(members) | ensmean_variants(roots, esm, exp, var))
                    if not variants:
                        rows.append({"esm": esm, "group": group, "experiment": exp, "variable": var,
                                     "variant": "", "on_disk": "no"})
                        continue
                    for variant in sorted(variants):
                        rows.append(_row(roots, raw, ng, members, esm, group, exp, var, variant))
    return pd.DataFrame(rows)


def _row(roots, raw, ng, members, esm, group, exp, var, variant) -> dict:
    raw_m = raw.get((esm, exp, var, variant), {})
    raw_years = [y for ys in raw_m.values() for y in ys]
    ng_m = sorted(ng.get((esm, exp, var, variant), []), key=_r)
    row = {
        "esm": esm, "group": group, "experiment": exp, "variable": var, "variant": variant, "on_disk": "yes",
        "raw_members": len(raw_m), "raw_years": _span(raw_years),
        "raw_labels": " ".join(sorted(raw_m, key=_r)),
        "cmip6ng_members": len(ng_m),
        "member_files": len(members.get(variant, [])),
    }
    anomaly = var in config.ANOMALY_VARIABLES
    for spatial in SPATIALS:
        path = processed_path(roots, var, "ann", spatial, esm, exp, variant, "ensmean")
        row[f"ensmean_{spatial}"] = "yes" if path.exists() else "no"
        if anomaly:
            apath = processed_path(roots, var, "ann", spatial, esm, exp, variant, "ensmean", anomaly=True)
            row[f"anom_{spatial}"] = "yes" if apath.exists() else "no"
        else:
            row[f"anom_{spatial}"] = "n/a"
    ref = processed_path(roots, var, "ann", inputs.REGION_SPATIAL, esm, exp, variant, "ensmean", anomaly=anomaly)
    if ref.exists():
        row["years"], labels, row["ensmean_members"] = ensmean_info(ref)
        row["ensmean_labels"] = labels
    return row


def main() -> int:
    """Write the audit table and print a compact view."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--raw-root")
    p.add_argument("--processed-root")
    p.add_argument("--out", default=str(RESULTS / "data_audit.csv"))
    args = p.parse_args()
    table = audit(DataRoots.from_env(args.raw_root, args.processed_root))
    table.to_csv(args.out, index=False)
    cols = ["esm", "experiment", "variable", "variant", "raw_members", "raw_years", "cmip6ng_members",
            "member_files", *(f"ensmean_{s}" for s in SPATIALS), f"anom_{inputs.REGION_SPATIAL}", "years",
            "ensmean_members"]
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(table.reindex(columns=cols).fillna("").to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
