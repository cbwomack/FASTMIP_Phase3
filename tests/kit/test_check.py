"""Tests of the group kit checker (group_kit/fastmip_check.py) and the upload sweep, on small synthetic files."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

from fastmip import kit, paths

check = kit.load_checker()

SPEC: dict[str, Any] = kit.load_spec() | {
    "grid": {"lat_first": -45.0, "n_lat": 2, "lon_first": 45.0, "n_lon": 4, "step": 90.0},
    "regions": ["GIC", "NWN", "GLOBAL"],
    "esms": ["CanESM5", "MIROC6"],
    "min_realisations": 200,
}
ATTRS = {"emulator": "TEST", "emulator_version": "1", "author": "a", "date": "2026-11-24", "n_realisations": 200,
         "reference_period": "1850-1900", "training_declaration": "ESMs: CanESM5; scenarios: ssp585; no overshoot run seen",
         "ESM_input_version": "CanESM5 global GSAT"}


def build(folder: Path, var: str = "tas", level: str = "gridcell", product: str = "quantiles-by-ESM",
          scenario: str = "ssp119", units: str = "K", stage: str = "ESM") -> tuple[Path, xr.Dataset]:
    """Return the path and a valid dataset for one product (not yet written)."""
    rng = np.random.default_rng(0)
    coords: dict[str, Any] = {"year": np.arange(2015, 2040), "esm": SPEC["esms"], "quantile": SPEC["quantiles"],
                              "realisation": np.arange(3)}
    if level == "gridcell":
        coords |= {"lat": [-45.0, 45.0], "lon": [45.0, 135.0, 225.0, 315.0]}
    else:
        coords |= {"region": SPEC["regions"]}
    data = {}
    for template, dims in SPEC["products"][product]["variables"].items():
        dims = dims + SPEC["levels"][level]
        values = rng.normal(1.0, 0.1, [len(coords[d]) for d in dims]).astype("float32")
        if "quantile" in dims:
            values = np.sort(values, axis=dims.index("quantile"))
        if template.endswith("_std"):
            values = np.abs(values)
        data[template.format(var=var)] = (dims, values, {"units": units})
    ds = xr.Dataset(data, coords={k: v for k, v in coords.items() if any(k in d[0] for d in data.values())}, attrs=ATTRS)
    if stage == "FaIR":
        ds.attrs = {k: v for k, v in ATTRS.items() if k != "ESM_input_version"} | {
            "fair_input_version": "v1", "fair_config": ",".join(str(m) for m in range(200))}
    path = folder / "TEST" / var / f"{scenario}_{stage}" / f"{var}_{scenario}_TEST_{level}_{product}.nc"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path, ds


def rules(path: Path) -> set[str]:
    """Return the names of the rules that one file fails."""
    return {rule for rule, _ in check.check_file(path, SPEC)}


@pytest.mark.parametrize("level", ["gridcell", "regional"])
@pytest.mark.parametrize("product", ["quantiles-by-ESM", "selected-realisations", "forced"])
def test_valid_files_pass(tmp_path: Path, level: str, product: str) -> None:
    path, ds = build(tmp_path, level=level, product=product)
    ds.to_netcdf(path)
    assert check.check_file(path, SPEC) == []


def test_each_broken_rule_is_named(tmp_path: Path) -> None:
    cases = {
        "variables": lambda ds: ds.drop_vars("tas_mean"),
        "coordinates": lambda ds: ds.assign_coords(quantile=np.linspace(0.05, 0.95, 13)),
        "values": lambda ds: ds.assign(tas=ds["tas"].isel(quantile=slice(None, None, -1)).assign_coords(quantile=ds["quantile"])),
        "attributes": lambda ds: ds.assign_attrs(training_declaration=""),
    }
    for i, (rule, breaker) in enumerate(cases.items()):
        path, ds = build(tmp_path / str(i))
        breaker(ds).to_netcdf(path)
        assert rules(path) == {rule}, rule


def test_specific_failures(tmp_path: Path) -> None:
    path, ds = build(tmp_path / "nan")
    ds["tas_mean"][0, 0, 0, 0] = np.nan
    ds.to_netcdf(path)
    assert any("NaN" in m for _, m in check.check_file(path, SPEC))

    path, ds = build(tmp_path / "f64")
    ds.astype("float64").assign_coords(year=ds["year"]).to_netcdf(path)
    assert any("float64" in m for _, m in check.check_file(path, SPEC))

    path, ds = build(tmp_path / "esm")
    ds.assign_coords(esm=["CanESM5", "NotAModel"]).to_netcdf(path)
    assert any("NotAModel" in m for _, m in check.check_file(path, SPEC))

    path, ds = build(tmp_path / "few")
    ds.assign_attrs(n_realisations=20).to_netcdf(path)
    assert any("minimum is 200" in m for _, m in check.check_file(path, SPEC))

    path, ds = build(tmp_path / "region", level="regional")
    ds.assign_coords(region=["GIC", "NWN", "XXX"]).to_netcdf(path)
    assert rules(path) == {"coordinates"}


def test_names_folders_and_stage_rules(tmp_path: Path) -> None:
    path, ds = build(tmp_path)
    wrong = path.with_name("tas_ssp119_TEST_gridcell.nc")
    ds.to_netcdf(wrong)
    assert rules(wrong) == {"name"}
    across = path.with_name("tas_ssp119_TEST_gridcell_quantiles-across-ESM.nc")
    ds.to_netcdf(across)
    assert any("not requested for ESM-driven" in m for _, m in check.check_file(across, SPEC))
    unknown = path.with_name("tas_ssp999_TEST_gridcell_quantiles-by-ESM.nc")
    ds.to_netcdf(unknown)
    assert "name" in rules(unknown)


def test_pr_is_a_log_ratio_with_documented_definition(tmp_path: Path) -> None:
    path, ds = build(tmp_path / "abs", var="pr", units="kg m-2 s-1")
    ds.to_netcdf(path)
    assert any("expected one of ['1']" in m for _, m in check.check_file(path, SPEC))
    path, ds = build(tmp_path / "bare", var="pr", units="1")
    ds.to_netcdf(path)
    assert any("epsilon_mm_day" in m for _, m in check.check_file(path, SPEC))
    path, ds = build(tmp_path / "log", var="pr", units="1")
    ds = ds - np.float32(1.0)
    for name in ds.data_vars:
        ds[name] = np.abs(ds[name]) if name.endswith("_std") else ds[name]
        ds[name].attrs["units"] = "1"
    ds["pr"].attrs |= {"epsilon_mm_day": 0.1, "log_base": 10, "reference_period": "1850-1900"}
    ds.assign_attrs(ATTRS).to_netcdf(path)
    assert check.check_file(path, SPEC) == []
    ds["pr"].attrs |= {"epsilon_mm_day": np.float32(0.1), "log_base": 10.0}
    ds.to_netcdf(path)
    assert check.check_file(path, SPEC) == []
    ds["pr"].attrs["epsilon_mm_day"] = 1.0
    ds.to_netcdf(path)
    assert any("epsilon_mm_day = 1.0, expected 0.1" in m for _, m in check.check_file(path, SPEC))
    ds["pr"].attrs["log_base"] = "e"
    ds.to_netcdf(path.with_name("pr_ssp534-over_TEST_gridcell_quantiles-by-ESM.nc"))
    assert any("log_base = e, expected 10" in m for _, m in check.check_file(path.with_name("pr_ssp534-over_TEST_gridcell_quantiles-by-ESM.nc"), SPEC))


def test_deterministic_emulator_is_exempt_from_the_minimum(tmp_path: Path) -> None:
    path, ds = build(tmp_path)
    ds.assign_attrs(n_realisations=1).to_netcdf(path)
    assert check.check_file(path, SPEC) == []


def test_tree_reports_missing_required_product(tmp_path: Path) -> None:
    path, ds = build(tmp_path)
    ds.to_netcdf(path)
    results = check.check_tree(tmp_path, SPEC)
    assert results[path] == []
    assert results[path.parent] == [("complete", "no regional quantiles-by-ESM file in this folder")]
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps(SPEC))
    assert check.main([str(tmp_path), "--spec", str(spec_file), "--report", str(tmp_path / "r.txt")]) == 1
    assert "1 failed" in (tmp_path / "r.txt").read_text()


def test_sweep_sorts_uploads_and_leaves_running_ones(tmp_path: Path) -> None:
    spec_file = importlib.util.spec_from_file_location("sweep_uploads", paths.REPO_ROOT / "scripts" / "sweep_uploads.py")
    sweep_uploads = importlib.util.module_from_spec(spec_file)
    spec_file.loader.exec_module(sweep_uploads)
    incoming = tmp_path / "incoming"
    good, ds = build(incoming)
    ds.to_netcdf(good)
    bad, ds = build(incoming, scenario="ssp534-over")
    ds.drop_vars("tas_std").to_netcdf(bad)
    running, ds = build(incoming, scenario="esm-flat10")
    ds.to_netcdf(running)
    old = 1_000_000.0
    for f in (good, bad):
        os.utime(f, (old, old))
    os.utime(running, (old + 3590, old + 3590))
    now = old + 3600

    dry = sweep_uploads.sweep(incoming, SPEC, quiet_minutes=30, apply=False, now=now)
    assert sorted(v for _, v, _ in dry) == ["accepted", "rejected", "waiting"] and good.exists() and bad.exists()

    sweep_uploads.sweep(incoming, SPEC, quiet_minutes=30, apply=True, now=now)
    assert (tmp_path / "accepted" / good.relative_to(incoming)).exists() and not good.exists()
    rejected = tmp_path / "rejected" / bad.relative_to(incoming)
    assert rejected.exists() and "tas_std" in rejected.with_name(rejected.name + ".REPORT.txt").read_text()
    assert running.exists()


def test_missing_values_are_allowed_only_after_the_last_driver_year(tmp_path: Path) -> None:
    spec = SPEC | {"last_driver_year": {"ESM": {"ssp119": {"CanESM5": 2039, "MIROC6": 2030}}}}
    after = {"esm": "MIROC6", "year": slice(2031, None)}

    def messages(name: str, change) -> list[str]:
        path, ds = build(tmp_path / name)
        for var in ds.data_vars:
            ds[var].loc[after] = np.nan
        change(ds)
        ds.to_netcdf(path)
        return [m for _, m in check.check_file(path, spec)]

    def fill(ds: xr.Dataset, where: dict[str, Any], value: float) -> None:
        ds["tas_mean"].loc[where] = value

    assert messages("ok", lambda ds: None) == []
    assert any("after the last driver year" in m for m in messages("late", lambda ds: fill(ds, after, 1.0)))
    assert any("inside the driver years" in m for m in messages("gap", lambda ds: fill(ds, {"esm": "CanESM5", "year": 2035}, np.nan)))
    path, ds = build(tmp_path / "pair")
    ds.to_netcdf(path)
    only_one = SPEC | {"last_driver_year": {"ESM": {"ssp119": {"CanESM5": 2039}}}}
    assert any("no driver for ['MIROC6']" in m for _, m in check.check_file(path, only_one))


def test_fair_runs_need_the_member_labels(tmp_path: Path) -> None:
    def messages(name: str, **attrs: Any) -> list[str]:
        path, ds = build(tmp_path / name, scenario="HL", stage="FaIR")
        ds.attrs |= attrs
        ds.attrs = {k: v for k, v in ds.attrs.items() if v is not None}
        ds.to_netcdf(path)
        return [m for _, m in check.check_file(path, SPEC)]

    assert messages("ok") == []
    assert messages("blocks", fair_config="CanESM5: " + ",".join(map(str, range(200))) + "; MIROC6: " + ",".join(map(str, range(200, 400)))) == []
    assert any("'fair_config' is missing" in m for m in messages("none", fair_config=None))
    assert any("lists 1 FaIR members" in m for m in messages("spaces", fair_config=" ".join(map(str, range(200)))))
    assert any("lists 3 FaIR members" in m for m in messages("short", fair_config="CanESM5: 1,2,3; MIROC6: " + ",".join(map(str, range(200)))))
    assert messages("one", fair_config="median", n_realisations=1) == []
    path, ds = build(tmp_path / "esm")
    ds.to_netcdf(path)
    assert check.check_file(path, SPEC) == []  # ESM-driven runs do not need it


def test_per_esm_realisation_counts(tmp_path: Path) -> None:
    """The optional coordinate n_realisations(esm): integers, each 1 or >= the minimum, smallest = the attribute."""
    def messages(name: str, counts: np.ndarray, stage: str = "ESM", **attrs: Any) -> list[str]:
        path, ds = build(tmp_path / name, scenario="HL" if stage == "FaIR" else "ssp119", stage=stage)
        ds = ds.assign_coords(n_realisations=("esm", counts)).assign_attrs(**attrs)
        ds.to_netcdf(path)
        return [m for _, m in check.check_file(path, SPEC)]

    labels = lambda n: ",".join(map(str, range(n)))  # noqa: E731
    pair = np.array([200, 400], "int32")
    assert messages("ok", pair) == []
    assert messages("one", np.array([1, 200], "int32"), n_realisations=1) == []
    assert any("below the minimum 200" in m for m in messages("few", np.array([200, 20], "int32")))
    assert any("expected integers" in m for m in messages("float", np.array([200.0, 400.0])))
    assert any("smallest n_realisations(esm) is 300" in m for m in messages("attr", np.array([300, 400], "int32")))
    assert messages("fair", pair, "FaIR", fair_config=f"CanESM5: {labels(200)}; MIROC6: {labels(400)}") == []
    short = messages("fair_short", pair, "FaIR", fair_config=f"CanESM5: {labels(400)}; MIROC6: {labels(200)}")
    assert any("200 FaIR members for MIROC6, its n_realisations is 400" in m for m in short)
    shared = messages("fair_shared", pair, "FaIR", fair_config=labels(300))
    assert any("300 FaIR members for MIROC6" in m for m in shared)
