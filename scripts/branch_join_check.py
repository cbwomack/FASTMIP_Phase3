"""Estimate the jump in global-mean tas and pr where a ZECMIP branch joins a parent run.

For each branch member and each candidate parent, the jump is the mean of the
first N branch years minus the parent's linear trend over its last M years
before the branch, extrapolated to the same N years. The jump is also given in
units of the parent's interannual standard deviation (residuals of that trend).

A candidate parent is the named parent (parent_experiment_id) or 1pctCO2 of
the same member, or the 1pctCO2 ensemble mean of the same variant when no such
member exists. ACCESS-ESM1-5 branches from its true parent (1pctCO2), so its
jumps show the size of a correct join.

    uv run python scripts/branch_join_check.py [--models ...] [--out CSV]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr

from fastmip.esm import config
from fastmip.esm.ensemble import member_files, same_variant
from fastmip.esm.naming import processed_path, split_member

N_BRANCH = 5
M_PARENT = 20


def global_mean(path: Path, variable: str) -> xr.DataArray:
    """Return the cos(lat)-weighted global mean of an annual g025 file, by year."""
    with xr.open_dataset(path) as ds:
        return ds[variable].weighted(np.cos(np.deg2rad(ds.lat))).mean(("lat", "lon")).load()


def jump(branch: xr.DataArray, parent: xr.DataArray) -> tuple[float, float] | None:
    """Return (jump, interannual std of the parent) at the first branch year, or None without overlap."""
    start = int(branch.year[0])
    before = parent.sel(year=slice(start - M_PARENT, start - 1))
    if before.sizes["year"] < M_PARENT:
        return None
    years = before.year.values
    slope, intercept = np.polyfit(years, before.values, 1)
    sigma = float(np.std(before.values - (slope * years + intercept), ddof=2))
    first = branch.isel(year=slice(0, N_BRANCH))
    expected = slope * first.year.values + intercept
    return float(first.mean() - expected.mean()), sigma


def candidates(roots: config.DataRoots, variable: str, model: str, member: str, named: str) -> dict[str, xr.DataArray]:
    """Return the candidate parent series of one branch member, by label."""
    out = {}
    variant = split_member(member)[1]
    for exp in dict.fromkeys([named, "1pctCO2"]):
        if not exp:
            continue
        files = member_files(roots, variable, model, exp)
        if member in files:
            out[f"{exp} {member}"] = global_mean(files[member], variable)
        elif exp == "1pctCO2":
            ens = processed_path(roots, variable, "ann", "g025", model, exp, variant, "ensmean")
            if ens.exists():
                out[f"{exp} {variant} ensmean"] = global_mean(ens, variable)
    return out


def main(argv: list[str] | None = None) -> int:
    """Print and optionally write the jump table."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw-root", help="Raw tree (env RAW_ROOT).")
    p.add_argument("--processed-root", help="Processed tree (env PROCESSED_ROOT).")
    p.add_argument("--models", nargs="+", default=list(config.MODELS))
    p.add_argument("--out", help="CSV file for the table.")
    args = p.parse_args(argv)
    roots = config.DataRoots.from_env(args.raw_root, args.processed_root)

    rows = []
    for model in args.models:
        for exp in [e for e in config.SCOPES["zecmip"].experiments if e.startswith("esm-1pct-brch-")]:
            for variable in ("tas", "pr"):
                files = member_files(roots, variable, model, exp)
                for member in [m for ms in same_variant(list(files)).values() for m in ms]:
                    with netCDF4.Dataset(files[member]) as nc:
                        named = str(getattr(nc, "parent_experiment_id", ""))
                    branch = global_mean(files[member], variable)
                    for label, parent in candidates(roots, variable, model, member, named).items():
                        result = jump(branch, parent)
                        if result is None:
                            continue
                        size, sigma = result
                        rows.append({"model": model, "experiment": exp, "member": member, "variable": variable,
                                     "named_parent": named, "joined_to": label, "jump": size, "sigma": sigma,
                                     "jump_in_sigma": size / sigma})
    for r in rows:
        unit = "K" if r["variable"] == "tas" else "kg m-2 s-1"
        print(f"{r['model']:14s} {r['experiment']:22s} {r['member']:10s} {r['variable']:4s} "
              f"-> {r['joined_to']:26s} jump {r['jump']:+.3g} {unit} ({r['jump_in_sigma']:+.2f} sigma)")
    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
