"""Tests of the group kit postprocessing (group_kit/fastmip_postprocess.py) and the mask file, with the real spec."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from fastmip import kit

check, post, SPEC = kit.load_checker(), kit.load_postprocess(), kit.load_spec()
ATTRS = {"emulator": "TEST", "emulator_version": "1", "author": "a", "date": "2026-11-24", "reference_period": "1850-1900",
         "training_declaration": "ESMs: CanESM5; scenarios: ssp585; no overshoot run seen",
         "ESM_input_version": "v1", "fair_input_version": "v1"}


def realisations(folder: Path, var: str, esms: tuple[str, ...] = ("CanESM5", "MIROC6"), n: int = 200,
                 members: dict[str, list[str]] | None = None) -> dict[str, Path]:
    """Write one small realisation file per ESM (n members, 12 years) and return the paths.

    members: FaIR member labels per ESM, written as the coordinate fair_config(realisation).
    """
    mask = kit.load_mask()
    rng = np.random.default_rng(1)
    shape = (n, 12, mask.sizes["lat"], mask.sizes["lon"])
    out = {}
    for esm in esms:
        values = rng.gamma(2.0, 1.5, shape) if var == "pr" else rng.normal(1.0, 0.5, shape)
        ds = xr.Dataset({var: (("realisation", "year", "lat", "lon"), values.astype("float32"))},
                        coords={"year": np.arange(2015, 2027), "lat": mask["lat"].values, "lon": mask["lon"].values})
        if var == "pr":
            ds["pr_clim"] = (("lat", "lon"), rng.gamma(2.0, 1.5, shape[2:]).astype("float32"))
        if members is not None:
            ds = ds.assign_coords(fair_config=("realisation", members[esm]))
        out[esm] = folder / f"{esm}_{var}.nc"
        ds.to_netcdf(out[esm])
    return out


@pytest.mark.parametrize("var,scenario,stage", [("tas", "ssp534-over", "ESM"), ("pr", "ssp534-over", "ESM"), ("tas", "HL", "FaIR")])
def test_output_passes_the_checker(tmp_path: Path, var: str, scenario: str, stage: str) -> None:
    labels = [str(m) for m in range(100, 300)]
    members = {"CanESM5": labels, "MIROC6": labels} if stage == "FaIR" else None
    written = post.postprocess(realisations(tmp_path, var, members=members), var, scenario, "TEST", stage, ATTRS, tmp_path / "out")
    assert len(written) == (4 if stage == "FaIR" else 2)
    assert {path: failures for path, failures in check.check_tree(tmp_path / "out", SPEC).items() if failures} == {}


def test_command_line_and_deterministic_emulator(tmp_path: Path) -> None:
    inputs = realisations(tmp_path, "tas", esms=("CanESM5",), n=1)
    attrs = tmp_path / "attrs.json"
    attrs.write_text(__import__("json").dumps(ATTRS))
    assert post.main([f"CanESM5={inputs['CanESM5']}", "--var", "tas", "--scenario", "ssp119", "--model", "TEST", "--stage", "ESM",
                      "--attrs", str(attrs), "--out", str(tmp_path / "out")]) == 0
    assert check.main([str(tmp_path / "out")]) == 0


def test_regional_pr_aggregates_before_the_log_ratio(tmp_path: Path) -> None:
    inputs = realisations(tmp_path, "pr", esms=("CanESM5",), n=3)
    regional = xr.open_dataset(post.postprocess(inputs, "pr", "ssp119", "TEST", "ESM", ATTRS, tmp_path / "out")[1])
    raw, weights = xr.open_dataset(inputs["CanESM5"]), kit.load_mask()["weights"].sel(region="SAH")
    expected = np.log10((raw["pr"].weighted(weights).mean(("lat", "lon")) + 0.1) / (raw["pr_clim"].weighted(weights).mean(("lat", "lon")) + 0.1))
    np.testing.assert_allclose(regional["pr_mean"].sel(region="SAH", esm="CanESM5"), expected.mean("realisation"), atol=1e-5)


def test_mask_separates_land_and_ocean() -> None:
    mask = kit.load_mask()
    inside, land = mask["weights"] > 0, mask["land"] == 1
    assert list(mask["region"].values) == SPEC["regions"] and len(SPEC["regions"]) == 64
    assert not bool((inside.sel(region="SAH") & ~land).any()) and not bool((inside.sel(region="NAO") & land).any())
    assert not bool((inside.sel(region="MED") & inside.sel(region="MED_OCEAN")).any())
    assert int(inside.sel(region="GLOBAL_LAND").sum()) + int(inside.sel(region="GLOBAL_OCEAN").sum()) == land.size
    assert int(land.sum()) == 3651 and bool(inside.any(("lat", "lon")).all())


def test_runs_of_unequal_length_end_in_missing_values_and_pass(tmp_path: Path) -> None:
    inputs = realisations(tmp_path, "tas", n=3)
    short = xr.open_dataset(inputs["MIROC6"]).sel(year=slice(None, 2020)).load()
    inputs["MIROC6"] = tmp_path / "short.nc"
    short.to_netcdf(inputs["MIROC6"])
    spec = SPEC | {"min_realisations": 3, "last_driver_year": {"ESM": {"ssp534-over": {"CanESM5": 2026, "MIROC6": 2020}}}}
    written = post.postprocess(inputs, "tas", "ssp534-over", "TEST", "ESM", ATTRS, tmp_path / "out", spec=spec)
    ds = xr.open_dataset(written[0])
    assert list(ds["year"].values[[0, -1]]) == [2015, 2026]
    assert bool(ds["tas_mean"].sel(esm="MIROC6", year=slice(2021, None)).isnull().all())
    assert bool(ds["tas"].sel(esm="MIROC6", year=slice(None, 2020)).notnull().all())
    assert bool(ds["tas"].sel(esm="CanESM5").notnull().all())
    assert {path: failures for path, failures in check.check_tree(tmp_path / "out", spec).items() if failures} == {}


def test_fair_members_become_the_global_attribute(tmp_path: Path) -> None:
    def inputs(name: str, members: dict[str, list[str]] | None) -> dict[str, Path]:
        (tmp_path / name).mkdir()
        return realisations(tmp_path / name, "tas", n=3, members=members)

    with pytest.raises(ValueError, match="fair_config"):
        post.postprocess(inputs("none", None), "tas", "HL", "TEST", "FaIR", ATTRS, tmp_path / "out_none")
    spec = SPEC | {"min_realisations": 3}
    same = inputs("same", {"CanESM5": ["7", "9", "12"], "MIROC6": ["7", "9", "12"]})
    for path in post.postprocess(same, "tas", "HL", "TEST", "FaIR", ATTRS, tmp_path / "out_same", spec=spec):
        assert xr.open_dataset(path).attrs["fair_config"] == "7,9,12"
    differ = inputs("differ", {"CanESM5": ["7", "9", "12"], "MIROC6": ["1", "2", "3"]})
    written = post.postprocess(differ, "tas", "HL", "TEST", "FaIR", ATTRS, tmp_path / "out", spec=spec)
    assert {xr.open_dataset(p).attrs["fair_config"] for p in written} == {"CanESM5: 7,9,12; MIROC6: 1,2,3"}
    assert {path: failures for path, failures in check.check_tree(tmp_path / "out", spec).items() if failures} == {}
    bad = inputs("bad", {"CanESM5": ["7", "9,1", "12"], "MIROC6": ["1", "2", "3"]})
    with pytest.raises(ValueError, match="comma"):
        post.postprocess(bad, "tas", "HL", "TEST", "FaIR", ATTRS, tmp_path / "out_bad", spec=spec)


@pytest.mark.parametrize("stage", ["ESM", "FaIR"])
def test_unequal_realisation_counts_are_kept_per_esm(tmp_path: Path, stage: str) -> None:
    """200 and 400 realisations: by-ESM files hold n_realisations(esm), the attribute is the smallest, the checker passes."""
    counts = {"CanESM5": 200, "MIROC6": 400}
    inputs: dict[str, Path] = {}
    for esm, n in counts.items():
        (tmp_path / esm).mkdir()
        members = {esm: [str(m) for m in range(n)]} if stage == "FaIR" else None
        inputs |= realisations(tmp_path / esm, "tas", esms=(esm,), n=n, members=members)
    scenario = "HL" if stage == "FaIR" else "ssp534-over"
    written = post.postprocess(inputs, "tas", scenario, "TEST", stage, ATTRS, tmp_path / "out")
    for path in written:
        ds = xr.open_dataset(path)
        assert ds.attrs["n_realisations"] == 200
        if "esm" in ds.dims:
            assert ds["n_realisations"].dtype == np.int32 and ds["n_realisations"].dims == ("esm",)
            assert dict(zip(ds["esm"].values, ds["n_realisations"].values.tolist())) == counts
        else:  # across-ESM file: no ESM axis, the attribute only
            assert "n_realisations" not in ds.variables
    if stage == "FaIR":
        assert xr.open_dataset(written[0]).attrs["fair_config"].startswith("CanESM5: 0,1,")
    assert {path: failures for path, failures in check.check_tree(tmp_path / "out", SPEC).items() if failures} == {}


def test_deterministic_fair_run_names_its_one_member(tmp_path: Path) -> None:
    inputs = realisations(tmp_path, "tas", n=1, members={"CanESM5": ["385"], "MIROC6": ["385"]})
    written = post.postprocess(inputs, "tas", "LN", "TEST", "FaIR", ATTRS, tmp_path / "out")
    assert xr.open_dataset(written[0]).attrs["fair_config"] == "385"
    assert {path: failures for path, failures in check.check_tree(tmp_path / "out", SPEC).items() if failures} == {}
