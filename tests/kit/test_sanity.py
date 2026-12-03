"""Tests of the kit content check (group_kit/fastmip_sanity.py and its notebook), on small synthetic submissions.

The module is loaded from its file, as a group would use it: nothing here imports `fastmip`.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

REPO: Path = Path(__file__).resolve().parents[2]
KIT: Path = REPO / "group_kit"
MODULE_PATH: Path = KIT / "fastmip_sanity.py"
NOTEBOOK_PATH: Path = KIT / "fastmip_sanity_check.ipynb"
MODEL: str = "TESTEMU"
ESMS: tuple[str, ...] = ("CanESM5", "MIROC6")
YEARS: np.ndarray = np.arange(2015, 2050)
QUANTILES: np.ndarray = np.array([0.01, 0.05, 0.17, 0.5, 0.83, 0.95, 0.99])
MEMBERS: list[str] = [str(m) for m in range(100, 103)]
# Synthetic Stage 3 drivers: the year in which each twin leaves its first run, and the start of the
# early offset of the unpaired LN (the real LN leaves VL-CTAP from 2025; VL-CTAP leaves VL in 2043).
TWIN_PARTS: dict[str, int] = {"HL-CTAP": 2030, "ML-CTAP": 2030, "VL-CTAP": 2043}
LN_FROM: int = 2025


def load_module() -> ModuleType:
    """Import group_kit/fastmip_sanity.py from its file path (registered in sys.modules for dataclasses)."""
    spec = importlib.util.spec_from_file_location("fastmip_sanity", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["fastmip_sanity"] = module
    spec.loader.exec_module(module)
    return module


sanity = load_module()
SPEC: dict = json.loads((KIT / "spec.json").read_text())
with xr.open_dataset(KIT / "ar6_mask_g025.nc") as _mask:
    MASK: xr.Dataset = _mask.load()


def stage3_offset(scenario: str) -> np.ndarray:
    """Return the offset (over YEARS) of one synthetic Stage 3 scenario from the common trend.

    A twin is 0.2 higher from its TWIN_PARTS year on; LN is 0.1 higher from LN_FROM, so a check that
    paired VL-CTAP with LN would see a difference long before the drivers part.
    """
    if scenario in TWIN_PARTS:
        return 0.2 * (YEARS >= TWIN_PARTS[scenario])
    if scenario == "LN":
        return 0.1 * (YEARS >= LN_FROM)
    return np.zeros(len(YEARS))


def stats_dataset(var: str, level: str, esms: tuple[str, ...] | None, offset: np.ndarray | None = None,
                  fair_config: str | None = None) -> xr.Dataset:
    """Return one valid statistics file: a warming trend plus ordered quantile offsets (None esms: across-ESM).

    offset: added to the trend in every year (a Stage 3 scenario, see stage3_offset).
    """
    space = {"regional": {"region": np.array(SPEC["regions"])},
             "gridcell": {"lat": MASK["lat"].values, "lon": MASK["lon"].values}}[level]
    space_shape = tuple(len(v) for v in space.values())
    n_esm = 1 if esms is None else len(esms)
    trend = (0.02 if var == "tas" else 0.001) * (YEARS - YEARS[0])
    if offset is not None:
        trend = trend + offset
    mean = np.broadcast_to(trend[None, :, *([None] * len(space_shape))], (n_esm, len(YEARS), *space_shape))
    spread = (0.3 if var == "tas" else 0.05) * (QUANTILES - 0.5)
    values = mean[None] + spread[:, None, None, *([None] * len(space_shape))]
    dims_space = tuple(space)
    data = {var: (("quantile", "esm", "year", *dims_space), values.astype("float32")),
            f"{var}_mean": (("esm", "year", *dims_space), mean.astype("float32")),
            f"{var}_std": (("esm", "year", *dims_space), np.full_like(mean, 0.1, dtype="float32"))}
    coords = {"quantile": QUANTILES, "year": YEARS.astype("int32"), **space}
    if esms is not None:
        coords["esm"] = list(esms)
        coords["n_realisations"] = ("esm", np.full(len(esms), 200, dtype="int32"))
    ds = xr.Dataset(data, coords=coords)
    if esms is None:
        ds = ds.isel(esm=0, drop=True)
    ds[var].attrs["units"] = SPEC["variables"][var]["units"][0]
    ds.attrs.update({"emulator": MODEL, "n_realisations": 200})
    if fair_config is not None:
        ds.attrs["fair_config"] = fair_config
    return ds


def write_submission(root: Path, stage: int, scenarios: tuple[str, ...]) -> Path:
    """Write every required file of a synthetic submission; return the model folder."""
    stage_name = sanity.STAGE_NAMES[stage]
    labels = ",".join(MEMBERS * 70)  # 210 labels: at least n_realisations
    for scenario in scenarios:
        for var in sanity.VARIABLES:
            folder = root / MODEL / var / f"{scenario}_{stage_name}"
            folder.mkdir(parents=True, exist_ok=True)
            offset = stage3_offset(scenario) if stage == 3 else None
            for level in sanity.LEVELS:
                for product in SPEC["required_products"][stage_name]:
                    esms = ESMS if product == "quantiles-by-ESM" else None
                    ds = stats_dataset(var, level, esms, offset, labels if stage == 3 else None)
                    ds.to_netcdf(folder / f"{var}_{scenario}_{MODEL}_{level}_{product}.nc")
    return root / MODEL


def write_esm_driver(path: Path, scenarios: tuple[str, ...]) -> Path:
    """Write a Stage 2 driver CSV with the GSAT of each ESM and scenario equal to the synthetic GLOBAL mean."""
    header = "model,scenario,region,variable,unit,ensemble_member,climate_model,calibration," + ",".join(map(str, YEARS))
    lines = [header] + [f"m,{s},World,{sanity.GSAT},K,0,{esm},c," + ",".join(f"{0.02 * k:.4f}" for k in range(len(YEARS)))
                        for s in scenarios for esm in ESMS]
    path.write_text("\n".join(lines) + "\n")
    return path


def write_fair_driver(path: Path, scenarios: tuple[str, ...]) -> Path:
    """Write a Stage 3 FaIR driver CSV with three members per scenario, offset as in stage3_offset."""
    header = "model,scenario,region,variable,unit,ensemble_member,climate_model,calibration," + ",".join(map(str, YEARS))
    lines = [header]
    for scenario in scenarios:
        name = sanity.FAIR_SCENARIOS[scenario]
        for member in MEMBERS:
            gsat = 0.02 * (YEARS - YEARS[0]) + stage3_offset(scenario)
            lines.append(f"m,{name},World,{sanity.GSAT},K,{member},FaIR,c," + ",".join(f"{v:.4f}" for v in gsat))
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture(scope="module")
def stage2(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A valid Stage 2 submission of two scenarios and its driver: (submission root, driver path)."""
    root = tmp_path_factory.mktemp("stage2")
    scenarios = ("ssp119", "ssp534-over")
    write_submission(root / "submission", 2, scenarios)
    return root / "submission", write_esm_driver(root / "driver.csv", scenarios)


@pytest.fixture(scope="module")
def stage3(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A valid Stage 3 submission of two twin pairs (HL, HL-CTAP; VL, VL-CTAP), the unpaired LN, and its FaIR driver."""
    root = tmp_path_factory.mktemp("stage3")
    scenarios = ("HL", "HL-CTAP", "LN", "VL", "VL-CTAP")
    write_submission(root / "submission", 3, scenarios)
    return root / "submission", write_fair_driver(root / "fair.csv", scenarios)


@pytest.fixture
def elsewhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Run the test from an empty folder that is not the kit folder."""
    folder = tmp_path / "elsewhere"
    folder.mkdir()
    monkeypatch.chdir(folder)
    monkeypatch.delenv("FASTMIP_STATIC", raising=False)
    yield folder


# --- Paths ---

def test_kit_files_resolve_from_another_folder(stage2: tuple[Path, Path], elsewhere: Path) -> None:
    checker = sanity.SanityChecker(stage2[0], MODEL, 2, stage2[1], static=True)
    assert checker.kit_dir == KIT and checker.spec["spec_version"] == SPEC["spec_version"]
    assert checker.scenarios == ["ssp119", "ssp534-over"] and checker.head_scenario == "ssp534-over"
    assert checker.head_esm == "CanESM5" and checker.driver_path == stage2[1].resolve()


def test_relative_paths_resolve_against_the_working_folder(stage2: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(stage2[0].parent)
    checker = sanity.SanityChecker("submission", MODEL, 2, "driver.csv", static=True)
    assert checker.submission_root == stage2[0].resolve() and checker.driver_path == stage2[1].resolve()


def test_missing_paths_name_where_they_were_sought(stage2: tuple[Path, Path], elsewhere: Path) -> None:
    with pytest.raises(FileNotFoundError, match="SUBMISSION_ROOT.*Tried"):
        sanity.SanityChecker("no_such_folder", MODEL, 2, stage2[1])
    with pytest.raises(FileNotFoundError, match="check MODEL_NAME"):
        sanity.SanityChecker(stage2[0], "OTHER", 2, stage2[1])
    with pytest.raises(FileNotFoundError, match="No FaIR folders"):
        sanity.SanityChecker(stage2[0], MODEL, 3, stage2[1])
    checker = sanity.SanityChecker(stage2[0], MODEL, 2, "missing_driver.csv", static=True)
    assert checker.driver_path is None
    with pytest.raises(FileNotFoundError, match="DRIVER_PATH"):
        checker.show_driver_agreement()


def notebook_cells() -> list[str]:
    """Return the sources of the code cells of the kit notebook."""
    cells = json.loads(NOTEBOOK_PATH.read_text())["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


@pytest.mark.parametrize("where", ["env", "repo_subfolder", "kit"])
def test_notebook_setup_cell_finds_the_kit(stage2: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                           where: str) -> None:
    folder = {"env": tmp_path, "repo_subfolder": REPO / "tests" / "kit", "kit": KIT}[where]
    monkeypatch.chdir(folder)
    monkeypatch.setattr(sys, "path", list(sys.path))
    if where == "env":
        monkeypatch.setenv("FASTMIP_KIT_DIR", str(KIT))
    else:
        monkeypatch.delenv("FASTMIP_KIT_DIR", raising=False)
    for name, value in {"ROOT": stage2[0], "MODEL": MODEL, "STAGE": "2", "DRIVER": stage2[1]}.items():
        monkeypatch.setenv(f"FASTMIP_SANITY_{name}", str(value))
    monkeypatch.setenv("FASTMIP_STATIC", "1")
    namespace: dict = {}
    exec(notebook_cells()[0], namespace)
    assert namespace["KIT_DIR"] == KIT and namespace["checker"].scenarios == ["ssp119", "ssp534-over"]


# --- Check 1 ---

def test_valid_submission_passes_the_contract(stage2: tuple[Path, Path], stage3: tuple[Path, Path]) -> None:
    for (root, driver), stage, n_scenarios in ((stage2, 2, 2), (stage3, 3, 5)):
        rows = sanity.SanityChecker(root, MODEL, stage, driver, static=True).contract_rows()
        # by-ESM files: one row per ESM; across-ESM files: one row each
        per_file = len(ESMS) + (1 if stage == 3 else 0)
        assert len(rows) == 2 * n_scenarios * 2 * per_file
        assert {r["flags"] for r in rows} == {"ok"}, [r for r in rows if r["flags"] != "ok"]
        assert {r["n_real"] for r in rows} == {200}
        assert {r["fair_n"] for r in rows} == ({210} if stage == 3 else {"-"})


def breakers() -> dict[str, tuple[str, str, object, str]]:
    """Return named violations: (variable, level, function that breaks a dataset, expected flag)."""
    def nan_inside(ds: xr.Dataset) -> xr.Dataset:
        """Put a missing value in the mean of the second year."""
        ds["tas_mean"][0, 1, 0] = np.nan
        return ds

    def out_of_range(ds: xr.Dataset) -> xr.Dataset:
        """Write a tas 99 % quantile of 100 K."""
        ds["tas"][-1, 0, 5, 0] = 100.0
        return ds

    def pr_factor(ds: xr.Dataset) -> xr.Dataset:
        """Write a regional pr 1 % quantile of -1.5 (a factor 30 drier)."""
        ds["pr"][0, 0, 5, 0] = -1.5
        return ds

    def jump(ds: xr.Dataset) -> xr.Dataset:
        """Move the first year of every series down by 1 K (a start-up offset)."""
        ds["tas_mean"][:, 0, :] -= 1.0
        return ds

    def few_realisations(ds: xr.Dataset) -> xr.Dataset:
        """Give the first ESM 50 realisations."""
        return ds.assign_coords(n_realisations=("esm", np.array([50, 200], dtype="int32")))

    def wrong_units(ds: xr.Dataset) -> xr.Dataset:
        """Label tas in degrees Celsius."""
        ds["tas"].attrs["units"] = "degC"
        return ds

    def no_mean(ds: xr.Dataset) -> xr.Dataset:
        """Drop the mean variable."""
        return ds.drop_vars("tas_mean")

    def no_esm(ds: xr.Dataset) -> xr.Dataset:
        """Drop the esm coordinate."""
        return ds.drop_vars(["esm", "n_realisations"])

    def gap(ds: xr.Dataset) -> xr.Dataset:
        """Drop one year in the middle."""
        return ds.drop_sel(year=2020)

    def flipped(ds: xr.Dataset) -> xr.Dataset:
        """Flip the latitude axis."""
        return ds.assign_coords(lat=ds["lat"].values[::-1])

    return {"nan": ("tas", "regional", nan_inside, "NaN inside driver years"),
            "range": ("tas", "regional", out_of_range, "outside valid range"),
            "pr": ("pr", "regional", pr_factor, "pr beyond a factor 10"),
            "jump": ("tas", "regional", jump, "first-year jump"),
            "realisations": ("tas", "regional", few_realisations, "too few realisations"),
            "units": ("tas", "regional", wrong_units, "units 'degC', expected 'K'"),
            "schema": ("tas", "regional", no_mean, "missing variable tas_mean"),
            "coordinate": ("tas", "regional", no_esm, "missing coordinate esm"),
            "years": ("tas", "regional", gap, "years not consecutive"),
            "grid": ("tas", "gridcell", flipped, "grid differs from the mask")}


@pytest.mark.parametrize("name", list(breakers()))
def test_contract_flags_each_violation(tmp_path: Path, name: str) -> None:
    var, level, brake, flag = breakers()[name]
    model = write_submission(tmp_path / "submission", 2, ("ssp534-over",))
    path = model / var / "ssp534-over_ESM" / f"{var}_ssp534-over_{MODEL}_{level}_quantiles-by-ESM.nc"
    with xr.open_dataset(path) as ds:
        broken = brake(ds.load())
    path.unlink()
    broken.to_netcdf(path)
    rows = sanity.SanityChecker(tmp_path / "submission", MODEL, 2, "none.csv", static=True).contract_rows()
    bad = [r for r in rows if r["flags"] != "ok"]
    assert bad and all(r["var"] == var and r["level"] == level for r in bad), bad
    assert any(flag in r["flags"] for r in bad), bad


@pytest.mark.parametrize(("ratio", "expected"), [(6.0, "ok"), (12.0, "first-year jump")])
def test_contract_jump0_limit(tmp_path: Path, ratio: float, expected: str) -> None:
    model = write_submission(tmp_path / "submission", 2, ("ssp534-over",))
    path = model / "tas" / "ssp534-over_ESM" / f"tas_ssp534-over_{MODEL}_regional_quantiles-by-ESM.nc"
    with xr.open_dataset(path) as ds:
        shifted = ds.load()
    # trend step is 0.02 K/yr, so lowering year 1 by d gives ratio (0.02 + d) / 0.02
    shifted["tas_mean"][:, 0, :] -= 0.02 * (ratio - 1.0)
    path.unlink()
    shifted.to_netcdf(path)
    rows = sanity.SanityChecker(tmp_path / "submission", MODEL, 2, "none.csv", static=True).contract_rows()
    row = next(r for r in rows if r["var"] == "tas" and r["level"] == "regional" and r["esm"] == "CanESM5")
    assert float(row["jump0"]) == pytest.approx(ratio, abs=0.1)
    assert row["flags"] == expected


def test_contract_flags_a_missing_file_and_fair_labels(tmp_path: Path) -> None:
    model = write_submission(tmp_path / "submission", 3, ("HL",))
    (model / "pr" / "HL_FaIR" / f"pr_HL_{MODEL}_gridcell_quantiles-across-ESM.nc").unlink()
    path = model / "tas" / "HL_FaIR" / f"tas_HL_{MODEL}_regional_quantiles-by-ESM.nc"
    with xr.open_dataset(path) as ds:
        short = ds.load()
    short.attrs["fair_config"] = "CanESM5: 1,2; MIROC6: " + ",".join(map(str, range(200)))
    path.unlink()
    short.to_netcdf(path)
    rows = sanity.SanityChecker(tmp_path / "submission", MODEL, 3, "none.csv", static=True).contract_rows()
    flags = {(r["var"], r["level"], r["product"], r["esm"]): r["flags"] for r in rows if r["flags"] != "ok"}
    assert flags == {("pr", "gridcell", "across-ESM", "-"): "MISSING FILE",
                     ("tas", "regional", "by-ESM", "CanESM5"): "fair_config short"}


def test_jump_ratio_and_fair_counts() -> None:
    smooth = 0.02 * np.arange(40)
    assert sanity.jump_ratio(smooth) == pytest.approx(1.0)
    assert sanity.jump_ratio(np.r_[-1.0, smooth[1:]]) > sanity.JUMP_LIMIT
    assert sanity.JUMP_LIMIT == 10.0
    assert np.isnan(sanity.jump_ratio(np.array([1.0, 2.0])))
    assert sanity.fair_counts("1,2,3") == {"": 3}
    assert sanity.fair_counts("CanESM5: 1,2; MIROC6: 7") == {"CanESM5": 2, "MIROC6": 1}
    assert sanity.fair_labels("CanESM5: 1,2; MIROC6: 2,7") == {"1", "2", "7"}
    assert sanity.parting_year(np.arange(2000, 2005), np.array([0, 0.005, 0.02, 0.1, 0.2])) == 2002


def test_quantile_labels_round_trip_and_fill_the_map_menu(stage2: tuple[Path, Path]) -> None:
    labels = {0.01: "q01", 0.025: "q02.5", 0.5: "q50", 0.17: "q17", 0.975: "q97.5", 0.99: "q99"}
    assert {q: sanity.quantile_label(q) for q in labels} == labels
    for q in SPEC["quantiles"]:
        assert float(sanity.quantile_label(q)[1:]) / 100 == pytest.approx(q, abs=1e-12)
    checker = sanity.SanityChecker(stage2[0], MODEL, 2, stage2[1], static=True)
    assert checker.map_statistics() == ["q01", "q02.5", "q05", "q10", "q17", "q33", "q50", "q67", "q83", "q90",
                                        "q95", "q97.5", "q99", "mean", "std", "q95 - q05", "q99 - q01"]
    assert sanity.STATISTICS == ("q05", "q50", "q95", "mean", "q95 - q05")  # the default view is unchanged


# --- Checks 2 to 4, static and with menus ---

def test_static_mode_draws_and_saves_the_default_views(stage2: tuple[Path, Path], stage3: tuple[Path, Path],
                                                       tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FASTMIP_STATIC", "1")
    for (root, driver), stage in ((stage2, 2), (stage3, 3)):
        checker = sanity.SanityChecker(root, MODEL, stage, driver, preview_dir=tmp_path / "png")
        assert not checker.interactive
        for name in ("show_contract", "show_driver_agreement", "show_regional_quantiles", "show_gridcell_maps"):
            getattr(checker, name)()
        assert checker.explorers == {}
    assert sorted(p.name for p in (tmp_path / "png").glob("*.png")) == [
        "stage2_driver_agreement_rms.png", "stage2_driver_agreement_series.png", "stage2_gridcell_maps.png",
        "stage2_regional_quantiles.png", "stage3_driver_agreement_fair.png", "stage3_gridcell_maps.png",
        "stage3_regional_quantiles.png", "stage3_twin_parting.png"]


def test_driver_agreement_numbers(stage2: tuple[Path, Path], stage3: tuple[Path, Path]) -> None:
    esms, rms = sanity.SanityChecker(stage2[0], MODEL, 2, stage2[1], static=True).driver_rms()
    assert esms == list(ESMS) and np.allclose(rms, 0.0, atol=1e-4)
    checker = sanity.SanityChecker(stage3[0], MODEL, 3, stage3[1], static=True)
    assert {s: len(m[1]) for s, m in checker.fair_driver().items()} == {s: 3 for s in ("HL", "HL-CTAP", "LN", "VL", "VL-CTAP")}
    _, rows = checker.plot_twin_parting()
    assert [r["pair"] for r in rows] == ["HL-CTAP - HL", "VL-CTAP - VL"]  # LN has no twin
    for row, parts in zip(rows, (2030, 2043)):
        assert row["members_paired"] == 3 and row["fair_parts"] == parts and row["emulator_parts"] == parts
        assert row["emulator_max_before"] == "0.000"


def test_vl_ctap_is_the_twin_of_vl_and_ln_is_unpaired() -> None:
    assert sanity.TWINS == {"HL": "HL-CTAP", "ML": "ML-CTAP", "VL": "VL-CTAP"}
    assert sanity.TWINS["VL"] == "VL-CTAP" and "LN" not in sanity.TWINS and "LN" not in sanity.TWINS.values()
    assert sanity.FAIR_SCENARIOS["VL"] == "SSP1 - Very Low Emissions"
    assert set(SPEC["scenarios"]["FaIR"]) == set(sanity.FAIR_SCENARIOS)  # the spec and the module list the same runs


def fire(explorer: object, changes: list[tuple[str, object]]) -> None:
    """Set menu values one after the other, as a reader would."""
    for name, value in changes:
        explorer.controls[name].value = value


def test_menus_redraw_on_every_change(stage2: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FASTMIP_STATIC", "0")
    checker = sanity.SanityChecker(stage2[0], MODEL, 2, stage2[1])
    assert checker.interactive
    checker.show_driver_agreement()
    checker.show_regional_quantiles()
    checker.show_gridcell_maps()
    assert set(checker.explorers) == {"driver", "regional", "maps"}
    driver, regional, maps = (checker.explorers[k] for k in ("driver", "regional", "maps"))
    assert list(driver.controls) == ["scenario", "esm"]
    assert list(regional.controls) == ["var", "scenario", "esm", "region"]
    assert list(maps.controls) == ["var", "scenario", "esm", "year", "statistic"]

    fire(driver, [("scenario", "ssp119"), ("esm", "MIROC6")])
    assert driver.draws == 2 and driver.titles[-1].startswith("MIROC6 ssp119")
    fire(regional, [("var", "pr"), ("scenario", "ssp119"), ("esm", "MIROC6"), ("region", "SAH")])
    assert regional.draws == 4 and regional.titles[-1] == "pr ssp119 MIROC6 SAH"
    fire(maps, [("var", "pr"), ("scenario", "ssp119"), ("esm", "MIROC6"), ("year", 2300), ("statistic", "q95 - q05")])
    # the slider reaches 2300; the map clips to the last year of the file
    assert maps.draws == 5 and maps.titles[-1] == "pr q95 - q05, MIROC6 ssp119, 2049"
    assert list(maps.controls["statistic"].options) == checker.map_statistics()
    for statistic in ("q02.5", "q97.5", "std", "q99 - q01"):
        fire(maps, [("statistic", statistic)])
        assert maps.titles[-1] == f"pr {statistic}, MIROC6 ssp119, 2049"
    assert maps.draws == 9
    for explorer in (driver, regional, maps):
        assert explorer.errors == []
        assert explorer.widget.children[-1] is explorer.output


def test_menus_of_stage3_offer_the_across_file(stage3: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FASTMIP_STATIC", "0")
    checker = sanity.SanityChecker(stage3[0], MODEL, 3, stage3[1])
    checker.show_driver_agreement()
    checker.show_regional_quantiles()
    regional = checker.explorers["regional"]
    assert set(checker.explorers) == {"regional"}
    assert list(regional.controls["esm"].options) == [*ESMS, sanity.ACROSS]
    fire(regional, [("esm", sanity.ACROSS), ("scenario", "HL-CTAP"), ("var", "pr")])
    # the ESM menu keeps the across-ESM entry after a scenario change
    assert regional.controls["esm"].value == sanity.ACROSS
    assert regional.draws == 3 and regional.errors == [] and regional.titles[-1] == "pr HL-CTAP (across) GLOBAL_LAND"


def test_a_menu_choice_without_data_is_reported_not_raised(stage2: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FASTMIP_STATIC", "0")
    checker = sanity.SanityChecker(stage2[0], MODEL, 2, stage2[1])
    checker.show_regional_quantiles()
    regional = checker.explorers["regional"]
    regional.controls["esm"].options = [*ESMS, "NOT-AN-ESM"]
    regional.controls["esm"].value = "NOT-AN-ESM"
    assert regional.draws == 0 and len(regional.errors) == 1 and "NOT-AN-ESM" in regional.errors[0]


def test_checks_run_without_ipywidgets(stage2: tuple[Path, Path], stage3: tuple[Path, Path],
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sanity, "widgets", None)
    monkeypatch.setenv("FASTMIP_STATIC", "0")
    for (root, driver), stage in ((stage2, 2), (stage3, 3)):
        checker = sanity.SanityChecker(root, MODEL, stage, driver)
        assert not checker.interactive
        for name in ("show_contract", "show_driver_agreement", "show_regional_quantiles", "show_gridcell_maps"):
            getattr(checker, name)()
        assert checker.explorers == {}


def test_a_scenario_without_esms_empties_the_esm_menu() -> None:
    def draw(scenario: str, esm: str | None) -> Figure:
        """Draw an empty figure; fail without an ESM, as a real check would."""
        if esm is None:
            raise ValueError("no ESM")
        return plt.figure()

    scenario = sanity.widgets.Dropdown(options=["a", "b"], value="a")
    esm = sanity.widgets.Dropdown(options=["X"], value="X")
    explorer = sanity.Explorer({"scenario": scenario, "esm": esm}, draw, lambda s: ["X"] if s == "a" else [])
    scenario.value = "b"
    assert list(esm.options) == [] and esm.value is None
    assert explorer.draws == 0 and len(explorer.errors) == 1 and "no ESM" in explorer.errors[0]
    scenario.value = "a"
    assert esm.value == "X" and explorer.draws == 1


def test_an_all_nan_map_year_raises_a_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = write_submission(tmp_path / "submission", 2, ("ssp534-over",))
    path = model / "tas" / "ssp534-over_ESM" / f"tas_ssp534-over_{MODEL}_gridcell_quantiles-by-ESM.nc"
    with xr.open_dataset(path) as ds:
        cut = ds.load()
    for name in ("tas", "tas_mean"):  # MIROC6 ends in 2044, as a run before its last year
        cut[name] = cut[name].where(~((cut["esm"] == "MIROC6") & (cut["year"] > 2044)))
    path.unlink()
    cut.to_netcdf(path)
    monkeypatch.setenv("FASTMIP_STATIC", "0")
    checker = sanity.SanityChecker(tmp_path / "submission", MODEL, 2, "none.csv")
    message = "no finite grid-cell values for tas ssp534-over MIROC6 in 2046"
    with pytest.raises(ValueError, match=message):
        checker.plot_map("tas", "ssp534-over", "MIROC6", 2046, "q50")
    checker.show_gridcell_maps()
    maps = checker.explorers["maps"]
    fire(maps, [("year", 2030), ("esm", "MIROC6"), ("year", 2046)])  # the slider starts at 2049, after MIROC6 ends
    assert maps.draws == 2 and len(maps.errors) == 1 and message in maps.errors[0]


# --- Isolation and code standard ---

FORBIDDEN = re.compile(r"^(fastmip|overshoot_irf)(\.|$)")


def imported_modules(tree: ast.AST) -> set[str]:
    """Return the names of all modules imported in a syntax tree."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_kit_module_notebook_and_tests_import_nothing_from_the_repository() -> None:
    sources = {MODULE_PATH: MODULE_PATH.read_text(), Path(__file__): Path(__file__).read_text()}
    sources[NOTEBOOK_PATH] = "\n".join("\n".join(line for line in c.splitlines() if not line.startswith("%"))
                                       for c in notebook_cells())
    for path, source in sources.items():
        bad = sorted(n for n in imported_modules(ast.parse(source)) if FORBIDDEN.match(n))
        assert bad == [], f"{path}: {bad}"


def test_every_function_has_annotations_and_a_docstring() -> None:
    tree = ast.parse(MODULE_PATH.read_text())
    assert ast.get_docstring(tree)
    missing: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and not ast.get_docstring(node):
            missing.append(f"{node.name}: docstring")
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not ast.get_docstring(node):
            missing.append(f"{node.name}: docstring")
        if node.returns is None:
            missing.append(f"{node.name}: return annotation")
        args = node.args
        params = args.posonlyargs + args.args + args.kwonlyargs + [a for a in (args.vararg, args.kwarg) if a]
        missing += [f"{node.name}({a.arg}): annotation" for a in params if a.annotation is None and a.arg not in ("self", "cls")]
    assert missing == []
    assert "from __future__ import annotations" in MODULE_PATH.read_text()


def test_shipped_notebook_has_template_paths_and_no_outputs() -> None:
    cells = json.loads(NOTEBOOK_PATH.read_text())["cells"]
    code = [c for c in cells if c["cell_type"] == "code"]
    assert all(not c.get("outputs") and c.get("execution_count") is None for c in code)
    assert 7 <= len(cells) <= 10 and "/net/" not in NOTEBOOK_PATH.read_text()
    assert ["".join(c["source"]) for c in code[1:]] == ["checker.show_contract()", "checker.show_driver_agreement()",
                                               "checker.show_regional_quantiles()", "checker.show_gridcell_maps()"]


def test_no_file_handles_stay_open(stage2: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FASTMIP_STATIC", "0")
    checker = sanity.SanityChecker(stage2[0], MODEL, 2, stage2[1])
    checker.show_contract()
    checker.show_gridcell_maps()
    fire(checker.explorers["maps"], [("year", 2030), ("var", "pr")])
    folder = str(stage2[0])
    if not Path(f"/proc/{os.getpid()}/fd").exists():
        pytest.skip("no /proc on this system")
    open_files = [os.readlink(f) for f in Path(f"/proc/{os.getpid()}/fd").iterdir() if f.is_symlink()]
    assert [f for f in open_files if f.startswith(folder)] == []
