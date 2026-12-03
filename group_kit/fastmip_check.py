#!/usr/bin/env python3
"""Check FASTMIP Phase 3 submission files against the format rules in spec.json.

    python fastmip_check.py <file or folder> [--spec spec.json] [--report report.txt]

Exit code 0: every file passes. Exit code 1: at least one rule fails.
Needs numpy, xarray and netCDF4. Each rule is one function in RULES.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import xarray as xr

NAME = re.compile(r"^(?P<var>[A-Za-z0-9]+)_(?P<scenario>[^_]+)_(?P<model>[^_]+)_(?P<level>[^_]+)_(?P<product>[^_]+)\.nc$")
BLOCK = 20  # years read at a time, so large grid-cell files fit in memory


@dataclass
class Context:
    """One file with the fields parsed from its name and path."""

    path: Path
    spec: dict[str, Any]
    ds: xr.Dataset | None = None
    parts: dict[str, str] = field(default_factory=dict)
    stage: str | None = None  # "ESM" or "FaIR", from the folder name or the scenario

    @property
    def var(self) -> str:
        """Name of the main variable (tas or pr)."""
        return self.parts.get("var", "")

    def expected(self) -> dict[str, list[str]]:
        """Variable name -> expected dimensions (any order) for this product and level."""
        product = self.spec["products"].get(self.parts.get("product", ""), {"variables": {}})
        space = self.spec["levels"].get(self.parts.get("level", ""), [])
        return {name.format(var=self.var): dims + space for name, dims in product["variables"].items()}


def rule_name(c: Context) -> list[str]:
    """File name: <var>_<scenario>_<model>_<level>_<product>.nc with known parts."""
    match = NAME.match(c.path.name)
    if not match:
        return [f"name does not match <var>_<scenario>_<model>_<level>_<product>.nc: {c.path.name}"]
    c.parts = match.groupdict()
    s, out = c.spec, []
    scenarios = {stage: set(names) for stage, names in s["scenarios"].items()}
    folder = c.path.parent.name
    for stage in scenarios:
        if folder == f"{c.parts['scenario']}_{stage}":
            c.stage = stage
    if c.stage is None:
        c.stage = next((stage for stage, names in scenarios.items() if c.parts["scenario"] in names), None)
        out.append(f"folder is '{folder}', expected '{c.parts['scenario']}_ESM' or '{c.parts['scenario']}_FaIR'")
    for key, allowed in (("var", s["variables"]), ("level", s["levels"]), ("product", s["products"])):
        if c.parts[key] not in allowed:
            out.append(f"{key} '{c.parts[key]}' not in {sorted(allowed)}")
    if c.stage and c.parts["scenario"] not in scenarios[c.stage]:
        out.append(f"scenario '{c.parts['scenario']}' is not a {c.stage} scenario: {sorted(scenarios[c.stage])}")
    product = s["products"].get(c.parts["product"])
    if product and c.stage and c.stage not in product["stages"]:
        out.append(f"product '{c.parts['product']}' is not requested for {c.stage}-driven runs")
    return out


def rule_variables(c: Context) -> list[str]:
    """Variables and their dimensions (order is free)."""
    out = []
    for name, dims in c.expected().items():
        if name not in c.ds:
            out.append(f"variable '{name}' is missing")
        elif set(c.ds[name].dims) != set(dims):
            out.append(f"'{name}' has dimensions {tuple(c.ds[name].dims)}, expected {tuple(dims)}")
        elif str(c.ds[name].dtype) != c.spec["dtype"]:
            out.append(f"'{name}' is {c.ds[name].dtype}, expected {c.spec['dtype']}")
    return out


def close(found: Any, expected: list[float], label: str) -> list[str]:
    """Compare a numeric coordinate with its expected values."""
    found = np.asarray(found)
    if not np.issubdtype(found.dtype, np.number):
        return [f"{label} is not numeric"]
    if found.shape != (len(expected),) or not np.allclose(found.astype(float), expected, atol=1e-6):
        shown = np.array2string(found[:4], precision=4)
        return [f"{label} has {found.size} values starting {shown}, expected {len(expected)} starting {expected[:4]}"]
    return []


def same(found: Any, expected: Any) -> bool:
    """Equal as numbers when both are numbers (10 == 10.0), else equal as text."""
    try:
        return abs(float(found) - float(expected)) < 1e-6
    except (TypeError, ValueError):
        return str(found) == str(expected)


def rule_coordinates(c: Context) -> list[str]:
    """Quantiles, grid, regions, ESM names and years."""
    s, ds, out = c.spec, c.ds, []
    if "quantile" in ds.dims:
        out += close(ds["quantile"].values, s["quantiles"], "quantile") if "quantile" in ds.coords else ["no 'quantile' coordinate"]
    g = s["grid"]
    for dim, first, n in (("lat", g["lat_first"], g["n_lat"]), ("lon", g["lon_first"], g["n_lon"])):
        if dim in ds.dims:
            out += close(ds[dim].values, [first + g["step"] * i for i in range(n)], dim) if dim in ds.coords else [f"no '{dim}' coordinate"]
    for dim, allowed, exact in (("region", s["regions"], True), ("esm", s["esms"], False)):
        if dim not in ds.dims:
            continue
        found = [str(v) for v in ds[dim].values] if dim in ds.coords else []
        if exact and sorted(found) != sorted(allowed):
            out.append(f"{dim} labels differ: missing {sorted(set(allowed) - set(found))[:5]}, unknown {sorted(set(found) - set(allowed))[:5]}")
        elif not exact and (not found or set(found) - set(allowed)):
            out.append(f"{dim} labels {sorted(set(found) - set(allowed)) or 'missing'} not in {allowed}")
    if "year" in ds.dims:
        years = np.asarray(ds["year"].values)
        if not np.issubdtype(years.dtype, np.integer):
            out.append(f"year is {years.dtype}, expected integers")
        elif years.size < 2 or np.any(np.diff(years) != 1) or years[0] < s["years"]["first"] or years[-1] > s["years"]["last"]:
            out.append(f"years {years[0]}..{years[-1]} ({years.size}) must be consecutive and inside {s['years']['first']}..{s['years']['last']}")
    return out


def beyond_driver(c: Context) -> tuple[Any, list[str]]:
    """Mask (esm, year) of the years after each ESM's last driver year, or None; and the ESMs without a driver."""
    last = c.spec.get("last_driver_year", {}).get(c.stage or "", {}).get(c.parts["scenario"])
    if last is None or "esm" not in c.ds.dims or "esm" not in c.ds.coords:
        return None, []
    esms = [str(e) for e in c.ds["esm"].values]
    ends = xr.DataArray([last.get(e, c.spec["years"]["last"]) for e in esms], dims="esm", coords={"esm": c.ds["esm"]})
    return c.ds["year"] > ends, [e for e in esms if e not in last]


def rule_values(c: Context) -> list[str]:
    """Units, no missing values inside the driver years, plausible range, quantiles in rising order."""
    out, v = [], c.spec["variables"][c.var]
    names = [n for n in c.expected() if n in c.ds and "year" in c.ds[n].dims]
    if not names:
        return out
    units = str(c.ds[names[0]].attrs.get("units", ""))
    for name in names:
        if str(c.ds[name].attrs.get("units", "")) != units or units not in v["units"]:
            out.append(f"'{name}' has units '{c.ds[name].attrs.get('units', '')}', expected one of {v['units']}")
    if out:
        return out
    for attr in v.get("required_attributes_by_units", {}).get(units, []):
        if attr not in c.ds[c.var].attrs:
            out.append(f"'{c.var}' with units '{units}' needs the attribute '{attr}'")
    for attr, value in v.get("fixed_attributes", {}).items():
        if attr in c.ds[c.var].attrs and not same(c.ds[c.var].attrs[attr], value):
            out.append(f"'{c.var}' has {attr} = {c.ds[c.var].attrs[attr]}, expected {value}")
    low, high = v["valid_range"][units]
    bad = {"missing": set(), "beyond": set(), "range": set(), "order": set()}
    beyond, unknown = beyond_driver(c)
    if unknown:
        out.append(f"no driver for {unknown} in scenario '{c.parts['scenario']}': emulate only the pairs of the driver file")
    for start in range(0, c.ds.sizes["year"], BLOCK):
        block = c.ds[names].isel(year=slice(start, start + BLOCK)).load()
        for name in names:
            data = block[name]
            if beyond is not None and "esm" in data.dims:  # runs of one scenario differ in length between ESMs
                after = beyond.isel(year=slice(start, start + BLOCK))
                if bool(data.where(after).notnull().any()):
                    bad["beyond"].add(name)
                data = data.where(~after, 0.0)
            if not bool(np.isfinite(data).all()):
                bad["missing"].add(name)
            if not name.endswith("_std") and (float(data.min()) < low or float(data.max()) > high):
                bad["range"].add(name)
            if name.endswith("_std") and float(data.min()) < 0:
                bad["range"].add(name)
            if "quantile" in data.dims and bool((data.diff("quantile") < -1e-6).any()):
                bad["order"].add(name)
    out += [f"'{n}' holds NaN or infinite values inside the driver years" for n in sorted(bad["missing"])]
    out += [f"'{n}' holds values after the last driver year of an ESM (expected NaN there; see last_driver_year in spec.json)" for n in sorted(bad["beyond"])]
    out += [f"'{n}' has values outside the plausible range {low}..{high} {units} (or a negative standard deviation)" for n in sorted(bad["range"])]
    out += [f"'{n}' is not non-decreasing along 'quantile'" for n in sorted(bad["order"])]
    return out


def rule_attributes(c: Context) -> list[str]:
    """Global attributes, number of realisations, training declaration, FaIR member labels."""
    s, attrs, out = c.spec, c.ds.attrs, []
    stage_attrs = s.get("stage_attributes", {}).get(c.stage, []) if c.stage else []
    required = list(s["global_attributes"]) + ([s["driver_attribute"][c.stage]] if c.stage else []) + stage_attrs
    out += [f"global attribute '{a}' is missing or empty" for a in required if not str(attrs.get(a, "")).strip()]
    if "n_realisations" in attrs:
        try:
            n = int(attrs["n_realisations"])
        except (TypeError, ValueError):
            return out + [f"n_realisations is '{attrs['n_realisations']}', expected an integer"]
        if s["min_realisations"] and 1 < n < s["min_realisations"]:  # n = 1: emulator without variability
            out.append(f"n_realisations is {n}, minimum is {s['min_realisations']}")
        per_esm = per_esm_realisations(c, n, out)
        if "fair_config" in stage_attrs and str(attrs.get("fair_config", "")).strip():
            # one list, or '<ESM>: <labels>' blocks separated by ';'
            labels: dict[str, int] = {}  # ESM ("" for one shared list) -> number of labels
            for block in str(attrs["fair_config"]).split(";"):
                name, _, text = block.rpartition(":")
                labels[name.strip()] = len([m for m in text.split(",") if m.strip()])
            if min(labels.values()) < n:
                out.append(f"fair_config lists {min(labels.values())} FaIR members, n_realisations is {n} (comma-separated labels, see fair_config_note in spec.json)")
            for esm, count in per_esm.items():
                listed = labels.get(esm, labels.get("", min(labels.values())))
                if listed < count:
                    out.append(f"fair_config lists {listed} FaIR members for {esm}, its n_realisations is {count}")
    return out


def per_esm_realisations(c: Context, n: int, out: list[str]) -> dict[str, int]:
    """Optional coordinate n_realisations(esm): integers, each 1 or at least the minimum, smallest = the attribute.

    Appends failures to out; returns the count per ESM ({} without the coordinate).
    """
    if "n_realisations" not in c.ds.variables:
        return {}
    coord, s = c.ds["n_realisations"], c.spec
    if coord.dims != ("esm",) or "esm" not in c.ds.coords:
        out.append(f"n_realisations as a variable must be a coordinate on 'esm', found dimensions {coord.dims}")
        return {}
    if not np.issubdtype(coord.dtype, np.integer):
        out.append(f"n_realisations(esm) is {coord.dtype}, expected integers")
        return {}
    counts = {str(e): int(v) for e, v in zip(c.ds["esm"].values, coord.values)}
    low = [f"{e}: {v}" for e, v in counts.items() if v < 1 or (s["min_realisations"] and 1 < v < s["min_realisations"])]
    if low:
        out.append(f"n_realisations(esm) below the minimum {s['min_realisations']} (1 allowed): {', '.join(low)}")
    if counts and min(counts.values()) != n:
        out.append(f"global attribute n_realisations is {n}, the smallest n_realisations(esm) is {min(counts.values())}")
    return counts


RULES: list[tuple[str, Callable[[Context], list[str]]]] = [
    ("name", rule_name),
    ("variables", rule_variables),
    ("coordinates", rule_coordinates),
    ("values", rule_values),
    ("attributes", rule_attributes),
]


def check_file(path: Path, spec: dict[str, Any]) -> list[tuple[str, str]]:
    """Return (rule, message) for every failed rule of one file; an empty list means the file passes."""
    c = Context(Path(path), spec)
    failures = [("name", m) for m in rule_name(c)]
    if not c.parts or any(c.parts[k] not in spec[t] for k, t in (("var", "variables"), ("level", "levels"), ("product", "products"))):
        return failures  # the other rules need a valid name
    try:
        c.ds = xr.open_dataset(c.path, decode_times=False)
    except Exception as error:  # noqa: BLE001 (any unreadable file is a failed check)
        return failures + [("open", f"cannot open as netCDF: {error}")]
    with c.ds:
        for rule, function in RULES[1:]:
            failures += [(rule, m) for m in function(c)]
    return failures


def check_tree(target: Path, spec: dict[str, Any]) -> dict[Path, list[tuple[str, str]]]:
    """Check one file or every .nc file below a folder; also report required products that are absent."""
    target = Path(target)
    files = [target] if target.is_file() else sorted(target.rglob("*.nc"))
    results = {f: check_file(f, spec) for f in files}
    if target.is_dir():
        for folder in sorted({f.parent for f in files}):
            stage = folder.name.rsplit("_", 1)[-1]
            names = " ".join(f.name for f in files if f.parent == folder)
            for product in spec["required_products"].get(stage, []):
                for level in spec["levels"]:
                    if f"_{level}_{product}.nc" not in names:
                        results.setdefault(folder, []).append(("complete", f"no {level} {product} file in this folder"))
        if not files:
            results[target] = [("complete", "no .nc file found")]
    return results


def report(results: dict[Path, list[tuple[str, str]]]) -> str:
    """Format the results: one line per failure, then a summary line."""
    lines = [f"FAIL  {path}  [{rule}]  {message}" for path, failures in results.items() for rule, message in failures]
    failed = sum(1 for failures in results.values() if failures)
    lines.append(f"{len(results) - failed} passed, {failed} failed, {len(lines)} problems" if failed else f"all {len(results)} files passed")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", type=Path, help="a submission file or folder")
    parser.add_argument("--spec", type=Path, default=Path(__file__).with_name("spec.json"))
    parser.add_argument("--report", type=Path, help="also write the report to this file")
    args = parser.parse_args(argv)
    spec = json.loads(args.spec.read_text())
    results = check_tree(args.target, spec)
    text = f"FASTMIP Phase 3 format check, spec {spec['spec_version']}\n{report(results)}"
    print(text)
    if args.report:
        args.report.write_text(text + "\n")
    return 1 if any(results.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
