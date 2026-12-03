#!/usr/bin/env python3
"""Turn emulator realisations into the FASTMIP Phase 3 statistics files.

    python fastmip_postprocess.py --var tas --scenario ssp534-over --model MYEMU --stage ESM \\
        --attrs attrs.json --out submission/ CanESM5=canesm5.nc MIROC6=miroc6.nc

One input file per ESM, on the 2.5 degree grid of spec.json, with the variable
    tas(realisation, year, lat, lon)   anomaly in K, or
    pr(realisation, year, lat, lon)    in mm/day, plus pr_clim(lat, lon) in mm/day, your reference climatology.
attrs.json holds the global attributes (see README.md, question 8). --stage FaIR also writes the across-ESM files,
and each input then needs a coordinate fair_config(realisation), the FaIR member label of each realisation; the
script writes the labels into the global attribute fair_config (encoding: fair_config_note in spec.json).
ESM-driven runs may differ in length between ESMs: the output is missing (NaN) after the last year of each file.
ESMs may differ in their number of realisations: the by-ESM files hold it per ESM in the coordinate
n_realisations(esm); the global attribute n_realisations is the smallest count.
Writes <out>/<model>/<var>/<scenario>_<stage>/<var>_<scenario>_<model>_<level>_<product>.nc.
Needs numpy, xarray and netCDF4, and spec.json and the mask file beside this script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

HERE = Path(__file__).parent
BLOCK = 10  # years in memory at a time


def log_ratio(pr: np.ndarray, clim: np.ndarray, rule: dict[str, Any]) -> np.ndarray:
    """Precipitation rule of the spec: log((pr + eps) / (pr_clim + eps)) with the fixed base and eps."""
    eps = rule["epsilon_mm_day"]
    return (np.log((pr + eps) / (clim + eps)) / np.log(rule["log_base"])).astype("float32")


def region_mean(field: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted means (..., lat, lon) -> (..., region); weights(region, lat, lon) from the mask file."""
    flat = weights.reshape(len(weights), -1).astype("float64")
    return (field.reshape(*field.shape[:-2], -1) @ (flat / flat.sum(axis=1, keepdims=True)).T).astype("float32")


def statistics(sample: np.ndarray, quantiles: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantiles, mean and standard deviation over the first axis (realisations)."""
    std = sample.std(axis=0, ddof=1) if len(sample) > 1 else np.zeros(sample.shape[1:], "float32")
    return np.quantile(sample, quantiles, axis=0).astype("float32"), sample.mean(axis=0), std.astype("float32")


def fair_config(files: dict[str, xr.Dataset]) -> str:
    """The fair_config attribute: one comma-separated label list, or '<ESM>: <labels>' blocks when the ESMs differ."""
    labels = {}
    for esm, ds in files.items():
        if "fair_config" not in ds.coords or ds["fair_config"].dims != ("realisation",):
            raise ValueError(f"{esm}: a FaIR-driven input needs a coordinate fair_config(realisation), the FaIR member of each realisation")
        labels[esm] = [str(v) for v in ds["fair_config"].values]
        if any(set(m) & set(",;:") or not m.strip() for m in labels[esm]):
            raise ValueError(f"{esm}: fair_config labels must be non-empty and contain no comma, semicolon or colon")
    lists = {",".join(m) for m in labels.values()}
    return lists.pop() if len(lists) == 1 else "; ".join(f"{esm}: {','.join(m)}" for esm, m in labels.items())


def postprocess(inputs: dict[str, Path], var: str, scenario: str, model: str, stage: str, attrs: dict[str, Any],
                out: Path, spec: dict[str, Any] | None = None, mask: xr.Dataset | None = None) -> list[Path]:
    """Write the grid-cell and regional statistics files of one variable and scenario; return their paths."""
    spec = spec or json.loads((HERE / "spec.json").read_text())
    mask = mask if mask is not None else xr.open_dataset(HERE / spec["mask_file"])
    raw = {esm: xr.open_dataset(path) for esm, path in inputs.items()}
    try:
        files = {esm: ds.transpose("realisation", "year", "lat", "lon", ...) for esm, ds in raw.items()}
        return write_statistics(files, var, scenario, model, stage, attrs, out, spec, mask)
    finally:
        # Close the opened objects (a transposed copy cannot close the file). A caller may delete the
        # inputs; a new file can then get the inode of a deleted one that is still open, and HDF5,
        # which tracks open files by inode, crashes on the next open.
        for ds in raw.values():
            ds.close()


def write_statistics(files: dict[str, xr.Dataset], var: str, scenario: str, model: str, stage: str,
                     attrs: dict[str, Any], out: Path, spec: dict[str, Any], mask: xr.Dataset) -> list[Path]:
    """Write the statistics files of one variable and scenario from open realisation files; return their paths."""
    weights, rule = mask["weights"].values, spec["variables"][var].get("fixed_attributes", {})
    first = next(iter(files.values()))
    ends = [(int(ds["year"].values[0]), int(ds["year"].values[-1])) for ds in files.values()]
    across = stage == "FaIR"
    if len({start for start, _ in ends}) > 1 or (across and len(set(ends)) > 1):
        raise ValueError("all ESM files of one scenario must start in the same year (FaIR-driven runs: same years)")
    members = {"fair_config": fair_config(files)} if across else {}
    years = np.arange(ends[0][0], max(end for _, end in ends) + 1, dtype="int32")
    parts: dict[tuple[str, str, str], list[np.ndarray]] = {}  # (level, ESM or "", statistic) -> year blocks
    for start in range(0, len(years), BLOCK):
        pooled: dict[str, list[np.ndarray]] = {"gridcell": [], "regional": []}
        for esm, ds in files.items():
            block = ds[var].isel(year=slice(start, start + BLOCK)).values.astype("float32")
            short = min(BLOCK, len(years) - start) - block.shape[1]
            if short:  # this ESM's run has ended: missing values after its last year
                block = np.concatenate([block, np.full((len(block), short, *block.shape[2:]), np.nan, "float32")], axis=1)
            levels = {"gridcell": block, "regional": region_mean(block, weights)}
            if var == "pr":  # regions: aggregate pr and pr_clim in mm/day first, then the log-ratio
                clim = ds["pr_clim"].values
                levels = {"gridcell": log_ratio(block, clim, rule), "regional": log_ratio(levels["regional"], region_mean(clim, weights), rule)}
            for level, sample in levels.items():
                pooled[level].append(sample)
                for name, values in zip(("q", "mean", "std"), statistics(sample, spec["quantiles"])):
                    parts.setdefault((level, esm, name), []).append(values)
        for level, samples in pooled.items() if across else ():
            for name, values in zip(("q", "mean", "std"), statistics(np.concatenate(samples), spec["quantiles"])):
                parts.setdefault((level, "", name), []).append(values)
    units = spec["variables"][var]["units"][0]
    space = {"gridcell": {"lat": first["lat"].values, "lon": first["lon"].values}, "regional": {"region": mask["region"].values}}
    counts = {esm: ds.sizes["realisation"] for esm, ds in files.items()}
    attrs = dict(attrs) | members | {"n_realisations": min(counts.values())}  # global attribute: spec 1.2 readers
    folder = Path(out) / model / var / f"{scenario}_{stage}"
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for level, coords in space.items():
        for product in ["quantiles-by-ESM"] + (["quantiles-across-ESM"] if across else []):
            esms = list(files) if product == "quantiles-by-ESM" else [""]
            data = {}
            for name, label in (("q", var), ("mean", f"{var}_mean"), ("std", f"{var}_std")):
                axis = 1 if name == "q" else 0  # the year axis of one block
                stack = np.stack([np.concatenate(parts[level, esm, name], axis=axis) for esm in esms], axis=axis)
                dims = (["quantile"] if name == "q" else []) + ["esm", "year"] + list(coords)
                data[label] = xr.DataArray(stack, dims=dims, attrs={"units": units})
                if esms == [""]:
                    data[label] = data[label].isel(esm=0)
            ds = xr.Dataset(data, coords={"quantile": spec["quantiles"], "year": years, **coords}, attrs=attrs)
            if esms != [""]:
                ds = ds.assign_coords(esm=esms, n_realisations=("esm", np.array([counts[e] for e in esms], "int32")))
                ds["n_realisations"].attrs = {"long_name": "number of realisations of each ESM"}
            if var == "pr":
                ds[var].attrs |= rule | {"reference_period": attrs["reference_period"]}
            path = folder / f"{var}_{scenario}_{model}_{level}_{product}.nc"
            ds.to_netcdf(path, encoding={name: {"zlib": True, "complevel": 4, "dtype": "float32"} for name in ds.data_vars})
            written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", metavar="ESM=FILE", help="one realisation file per ESM")
    parser.add_argument("--var", required=True, choices=["tas", "pr"])
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--model", required=True, help="your emulator name, without underscores")
    parser.add_argument("--stage", required=True, choices=["ESM", "FaIR"])
    parser.add_argument("--attrs", required=True, type=Path, help="JSON file with the global attributes")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    inputs = {esm: Path(path) for esm, path in (item.split("=", 1) for item in args.inputs)}
    for path in postprocess(inputs, args.var, args.scenario, args.model, args.stage, json.loads(args.attrs.read_text()), args.out):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
