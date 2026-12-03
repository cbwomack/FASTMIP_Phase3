"""Compare annual g025 files: two processed trees, or a processed tree against cmip6-ng.

For each pair, the script reads the years that both files hold and reports
the largest absolute difference, that difference as a percentage of the
mean absolute field, and the largest difference of the area-weighted global
mean. Round-off of float32 files shows as a percentage near 1e-5.

    # two trees (old against rebuilt); files match by relative path
    uv run python scripts/compare_processed.py trees OLD_PROCESSED NEW_PROCESSED --out diff.csv
    # a tree against cmip6-ng (pr and tas member files that cmip6-ng holds)
    uv run python scripts/compare_processed.py cmip6ng NEW_PROCESSED --variables pr --out diff.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastmip.esm import config  # noqa: E402

FIELDS = ["file", "model", "variable", "experiment", "member", "years", "max_abs", "max_pct_of_mean",
          "max_abs_global_mean", "note"]
SCALE = {"pr": 86400.0}  # kg m-2 s-1 -> mm day-1


def _open(path: Path) -> xr.Dataset:
    """Open an annual file; a CF time axis becomes an integer year axis (cmip6-ng files, 360-day calendars too)."""
    ds = xr.open_dataset(path, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))
    if "year" not in ds.coords and "time" in ds.coords:
        ds = ds.assign_coords(time=ds["time"].dt.year.values).rename(time="year")
    return ds


def compare_files(a: Path, b: Path, variable: str) -> dict[str, object]:
    """Return the difference statistics of two annual g025 files on their common years (a minus b)."""
    with _open(a) as da, _open(b) as db:
        ya, yb = da["year"].values, db["year"].values
        common = np.intersect1d(ya, yb)
        if common.size == 0:
            return {"years": "", "note": "no common years"}
        fa = da[variable].sel(year=common).values.astype("float64")
        fb = db[variable].sel(year=common).values.astype("float64")
        lat = da["lat"].values
    scale = SCALE.get(variable, 1.0)
    diff = np.abs(fa - fb) * scale
    weights = np.cos(np.deg2rad(lat))[None, :, None]
    gm = lambda f: np.nansum(f * weights, axis=(1, 2)) / np.nansum(np.where(np.isnan(f), 0, 1) * weights, axis=(1, 2))
    return {
        "years": f"{int(common[0])}-{int(common[-1])}",
        "max_abs": float(np.nanmax(diff)),
        "max_pct_of_mean": float(100 * np.nanmax(diff) / (np.nanmean(np.abs(fb)) * scale)),
        "max_abs_global_mean": float(np.nanmax(np.abs(gm(fa) - gm(fb))) * scale),
        "note": "" if (common.size == len(ya) == len(yb)) else f"years differ: {len(ya)} vs {len(yb)}",
    }


def _job(args: tuple[Path, Path, str, str]) -> dict[str, object]:
    a, b, name, variable = args
    parts = name.split("_")
    kind = "anom" if "anom" in parts[-2] else ""
    row: dict[str, object] = {"file": name, "model": parts[2], "variable": variable + ("_anom" if kind else ""),
                              "experiment": parts[3], "member": f"{parts[4]}_{parts[5]}"}
    try:
        row.update(compare_files(a, b, variable))
    except Exception as error:  # report the pair and go on
        row["note"] = f"ERROR {type(error).__name__}: {error}"
    return row


def tree_pairs(old: Path, new: Path, variables: Iterable[str] | None) -> list[tuple[Path, Path, str, str]]:
    """Return the (old, new) annual g025 files (members, ensemble means, anomalies) at the same relative path.

    A symlink in the new tree (a staging view of an unchanged file) is skipped.
    """
    out = []
    for tree in ("ESM", "ESM_anom"):
        for b in sorted((new / tree).glob("*/*/ann/g025/*/*_g025.nc")):
            variable = b.name.split("_")[0]
            a = old / b.relative_to(new)
            if not b.is_symlink() and (variables is None or variable in variables) and a.exists():
                out.append((a, b, b.name, variable))
    return out


def cmip6ng_pairs(new: Path, variables: Iterable[str] | None, ref: Path = config.CMIP6NG_ROOT
                  ) -> list[tuple[Path, Path, str, str]]:
    """Return the (cmip6-ng, new) member files for the runs that cmip6-ng holds."""
    out = []
    for b in sorted((new / "ESM").glob("*/*/ann/g025/*/*_member_g025.nc")):
        variable, _, model, exp, member = b.name.split("_")[:5]
        a = ref / variable / "ann" / "g025" / f"{variable}_ann_{model}_{exp}_{member}_g025.nc"
        if (variables is None or variable in variables) and a.exists():
            out.append((a, b, b.name, variable))
    return out


def main(argv: list[str] | None = None) -> int:
    """Compare the files, print a summary per (model, variable, experiment) and write the CSV."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("trees", help="Compare two processed trees (A minus B).")
    t.add_argument("old", type=Path)
    t.add_argument("new", type=Path)
    c = sub.add_parser("cmip6ng", help="Compare a processed tree (B) with cmip6-ng (A): A minus B.")
    c.add_argument("new", type=Path)
    c.add_argument("--ref", type=Path, default=config.CMIP6NG_ROOT)
    for sp in (t, c):
        sp.add_argument("--variables", nargs="+")
        sp.add_argument("--models", nargs="+")
        sp.add_argument("--experiments", nargs="+")
        sp.add_argument("--out")
        sp.add_argument("-j", "--jobs", type=int, default=8)
    args = p.parse_args(argv)

    pairs = (tree_pairs(args.old, args.new, args.variables) if args.mode == "trees"
             else cmip6ng_pairs(args.new, args.variables, args.ref))
    pairs = [x for x in pairs if (args.models is None or x[2].split("_")[2] in args.models)
             and (args.experiments is None or x[2].split("_")[3] in args.experiments)]
    with ProcessPoolExecutor(args.jobs) as pool:  # netCDF4/HDF5 is not thread-safe
        rows = list(pool.map(_job, pairs, chunksize=4))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, restval="")
            w.writeheader()
            w.writerows(rows)
    groups: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for r in rows:
        groups.setdefault((str(r["model"]), str(r["variable"]), str(r["experiment"])), []).append(r)
    print(f"{len(rows)} file pairs compared ({args.mode}). Max over members, per (model, variable, experiment):")
    print(f"{'model':15s} {'var':4s} {'experiment':24s} {'n':>4s} {'max abs':>11s} {'max % of mean':>14s} "
          f"{'max |dGMT|':>11s}")
    for key, rs in sorted(groups.items()):
        ok = [r for r in rs if "max_abs" in r]
        if ok:
            print(f"{key[0]:15s} {key[1]:4s} {key[2]:24s} {len(rs):4d} {max(float(r['max_abs']) for r in ok):11.3e} "
                  f"{max(float(r['max_pct_of_mean']) for r in ok):14.3e} "
                  f"{max(float(r['max_abs_global_mean']) for r in ok):11.3e}")
        else:
            print(f"{key[0]:15s} {key[1]:4s} {key[2]:24s} {len(rs):4d}  {rs[0].get('note', '')}")
    errors = [r for r in rows if str(r.get("note", "")).startswith("ERROR")]
    print(f"\n{len(errors)} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
