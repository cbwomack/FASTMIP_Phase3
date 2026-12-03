"""Master-table viewer: file lookup, menus, series selection and drawing."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from fastmip.esm.config import DataRoots
from fastmip.stage1 import gmt_master, gmt_view as v


def table() -> pd.DataFrame:
    """Return a small table in the layout of the master file; the second run starts later."""
    rows = []
    for esm, scenario, base in (("A", "esm-flat10-zec", 1.0), ("A", "ssp119", 2.0), ("B", "esm-flat10-zec", 3.0)):
        for variable, factor in ((v.GMST, 1.0), (v.GMT, 1.5)):
            rows.append({"model": "x", "scenario": scenario, "region": "World", "variable": variable, "unit": "K",
                         "ensemble_member": "i1p1f1", "climate_model": esm, "calibration": "LOWESS-21",
                         "1850": np.nan if scenario == "ssp119" else base * factor, "1851": base * factor})
    return pd.DataFrame(rows)


def test_names_match_the_master_builder() -> None:
    assert v.GMST == gmt_master.GMST and v.GMT == gmt_master.GMT_LAND and tuple(gmt_master.ID_COLUMNS) == v.ID_COLUMNS
    assert v.FOLDER == gmt_master.FOLDER and v.FAIR_GSAT == gmt_master.GSAT
    assert v.STAGE2_GLOB == f"{gmt_master.DELIVERY_STEM}_v*.csv"


def test_every_run_of_the_master_builder_has_a_style() -> None:
    runs = {s.run for s in gmt_master.RUNS + gmt_master.EXTRA_RUNS}
    assert runs <= set(v.STYLES)


def test_find_master_takes_the_newest_version(tmp_path: Path) -> None:
    roots = DataRoots.under(tmp_path)
    folder = roots.processed / "fastmip3_gmt"
    with pytest.raises(FileNotFoundError):
        v.find_master(roots)
    folder.mkdir(parents=True)
    for version in ("2026-11-09", "2026-11-10"):
        (folder / f"climate_assessment_ESM_lowess21_v{version}.csv").write_text("")
    (folder / "FASTMIP_phase3_input_ESM_GSAT_lowess21_v2026-11-11.csv").write_text("")  # not a master table
    assert v.find_master(roots).name.endswith("2026-11-10.csv")


def test_series_drops_empty_years_and_picks_the_measure() -> None:
    years, values = v.series(table(), "A", "ssp119", "GMT (land only)")
    assert years.tolist() == [1851] and values.tolist() == [3.0]
    with pytest.raises(KeyError):
        v.series(table(), "B", "ssp119", "GMST (land and ocean)")


def test_draw_one_scenario_has_no_legend_and_all_have_one() -> None:
    fig, ax = plt.subplots()
    assert v.draw(ax, table(), "A", "ssp119", "GMST (land and ocean)") == ["ssp119"]
    assert ax.get_legend() is None and ax.get_ylabel() == "GMST anomaly (K)" and ax.get_title() == ""
    assert v.draw(ax, table(), "A", v.ALL_SCENARIOS, "GMT (land only)") == ["esm-flat10-zec", "ssp119"]
    assert ax.get_legend() is not None and ax.get_ylabel() == "GMT anomaly (K)"
    plt.close(fig)


def test_a_scenario_keeps_its_style_across_esms() -> None:
    fig, ax = plt.subplots()
    v.draw(ax, table(), "A", "esm-flat10-zec", "GMT (land only)")
    first = (ax.lines[0].get_color(), ax.lines[0].get_linestyle())
    v.draw(ax, table(), "B", "esm-flat10-zec", "GMT (land only)")
    assert (ax.lines[0].get_color(), ax.lines[0].get_linestyle()) == first
    plt.close(fig)


def test_viewer_menus_follow_the_esm() -> None:
    app = v.GmtViewer(table(), headless=True)
    assert app.esm.value == "A" and list(app.scenario.options) == [v.ALL_SCENARIOS, "esm-flat10-zec", "ssp119"]
    assert app.draw() == ["esm-flat10-zec", "ssp119"]
    app.scenario.value = "ssp119"
    app.esm.value = "B"  # B has no ssp119, so the menu falls back to all scenarios
    assert app.scenario.value == v.ALL_SCENARIOS and list(app.scenario.options) == [v.ALL_SCENARIOS, "esm-flat10-zec"]
    assert app.select(esm="A", scenario="esm-flat10-zec", measure="GMST (land and ocean)") == ["esm-flat10-zec"]
    assert app.ax.get_ylabel() == "GMST anomaly (K)"


def test_viewer_shows_the_menus_above_the_output_area() -> None:
    app = v.GmtViewer(table())
    box = app.widget()
    assert [menu.description for menu in box.children[0].children] == ["Stage", "ESM", "Scenario", "Measure"]
    assert box.children[1] is app.out
    assert app.select(esm="B") == ["esm-flat10-zec"]
    assert app.image().data.startswith(b"\x89PNG")


def stage3_file(path: Path) -> Path:
    """Write a small FaIR table: two scenarios with three GSAT members each, plus a row of another variable."""
    header = ",".join([*v.ID_COLUMNS, "2000", "2001"])
    lines = [header]
    for name, base in (("SSP2 - Low Overshoot_a", 1.0), ("HL-CTAP", 2.0)):
        for member, delta in enumerate((-0.1, 0.0, 0.4)):
            lines.append(f"m,{name},World,{v.FAIR_GSAT},K,{member},fair-2.2.4,1.6.0-forced,{base + delta},{base + delta}")
    lines.append("m,HL-CTAP,World,Climate Assessment|Effective Radiative Forcing,W/m2,0,fair-2.2.4,1.6.0-forced,9,9")
    path.write_text("\n".join(lines) + "\n")
    return path


def test_load_stage3_gives_the_mean_and_range_per_code(tmp_path: Path) -> None:
    ensembles = v.load_stage3(stage3_file(tmp_path / "t.csv"))
    assert list(ensembles) == ["LN", "HL-CTAP"]  # the order of STAGE3_SCENARIOS
    e = ensembles["LN"]
    assert e.members == 3 and e.years.tolist() == [2000, 2001]
    assert e.mean[0] == pytest.approx(1.1) and e.low[0] == pytest.approx(np.percentile([0.9, 1.0, 1.4], 2.5))
    assert e.high[0] == pytest.approx(np.percentile([0.9, 1.0, 1.4], 97.5))


def test_find_stage3_reads_the_shared_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / v.STAGE3_FOLDER
    folder.mkdir(parents=True)
    path = stage3_file(folder / "climate_assessment_FASTMIP3-overshoot-twins_forced_v2026-11-16.csv")
    (folder / "climate_assessment_FASTMIP3-overshoot-twins_full_v2026-11-17.csv").write_text("")  # never the full table
    monkeypatch.setenv(v.FASTMIP_ROOT_VAR, str(tmp_path))
    monkeypatch.setenv("PROCESSED_ROOT", str(tmp_path / "processed"))  # empty: only the shared folder holds a table
    assert v.find_stage3() == path
    with pytest.raises(FileNotFoundError):
        v.find_stage3(tmp_path / "empty")


def stage3_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Point FASTMIP_ROOT and PROCESSED_ROOT at empty folders below tmp_path; return (shared, processed) Stage 3 folders."""
    shared, processed = tmp_path / "shared" / v.STAGE3_FOLDER, tmp_path / "processed" / v.STAGE3_PROCESSED_FOLDER
    shared.mkdir(parents=True)
    processed.mkdir(parents=True)
    monkeypatch.setenv(v.FASTMIP_ROOT_VAR, str(tmp_path / "shared"))
    monkeypatch.setenv("PROCESSED_ROOT", str(tmp_path / "processed"))
    return shared, processed


def test_find_stage3_takes_the_newest_version_of_both_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shared, processed = stage3_roots(tmp_path, monkeypatch)
    old = shared / "climate_assessment_FASTMIP3-overshoot-twins_forced_v2026-11-16.csv"
    new = processed / "climate_assessment_FASTMIP3-overshoot-twins_forced_v2026-12-01.csv"
    old.write_text("")
    new.write_text("")
    (processed / "climate_assessment_FASTMIP3-overshoot-twins_full_v2026-12-02.csv").write_text("")  # never full
    assert v.find_stage3() == new  # built here, not yet copied to the shared folder
    assert v.find_stage3(tmp_path / "shared") == old  # an explicit root searches only its shared folder


def test_find_stage3_prefers_the_shared_copy_of_one_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shared, processed = stage3_roots(tmp_path, monkeypatch)
    name = "climate_assessment_FASTMIP3-overshoot-twins_forced_v2026-12-01.csv"
    (processed / name).write_text("")
    (shared / name).write_text("")
    assert v.find_stage3() == shared / name
    (shared / name).unlink()
    assert v.find_stage3() == processed / name
    (processed / name).unlink()
    with pytest.raises(FileNotFoundError):
        v.find_stage3()


def test_stage3_codes_include_vl_in_delivery_order() -> None:
    assert list(v.STAGE3_SCENARIOS) == ["HL", "ML", "LN", "VL", "HL-CTAP", "ML-CTAP", "VL-CTAP"]
    assert v.STAGE3_SCENARIOS["VL"] == "SSP1 - Very Low Emissions"
    assert v.STAGE3_STYLES["VL"][0] == v.STAGE3_STYLES["VL-CTAP"][0] != v.STAGE3_STYLES["LN"][0]


def test_stage_menu_switches_the_menus_and_keeps_the_stage2_choice(tmp_path: Path) -> None:
    ensembles = v.load_stage3(stage3_file(tmp_path / "t.csv"))
    assert v.GmtViewer(table(), headless=True).stage.options == (v.STAGE2,)  # no Stage 3 without ensembles
    app = v.GmtViewer(table(), headless=True, ensembles=ensembles)
    app.select(esm="A", scenario="ssp119", measure="GMST (land and ocean)")
    assert app.select(stage=v.STAGE3) == ["LN", "HL-CTAP"]
    assert app.esm.options == (v.FAIR,) and app.esm.disabled and app.measure.options == (v.GSAT_MEASURE,)
    assert len(app.ax.collections) == 2 and app.ax.get_ylabel() == "GSAT anomaly (K)"
    assert app.select(scenario="HL-CTAP") == ["HL-CTAP"] and app.ax.get_legend() is not None
    app.stage.value = v.STAGE2  # the menu callback restores the last Stage 2 choice
    assert (app.esm.value, app.scenario.value, app.measure.value) == ("A", "ssp119", "GMST (land and ocean)")
    assert not app.esm.disabled and app.ax.get_ylabel() == "GMST anomaly (K)"


def test_stage2_reads_the_gsat_input_of_the_shared_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / v.STAGE2_FOLDER
    folder.mkdir(parents=True)
    path = folder / "FASTMIP_phase3_input_ESM_GSAT_lowess21_v2026-11-09.csv"
    gsat = table()
    gsat = gsat[gsat["variable"] == v.GMST].assign(variable=v.FAIR_GSAT)
    gsat.to_csv(path, index=False)
    monkeypatch.setenv(v.FASTMIP_ROOT_VAR, str(tmp_path))
    assert v.find_stage2() == path
    app = v.GmtViewer(v.load_master(path), headless=True)
    assert app.measure.options == ("GSAT",) and app.draw() == ["esm-flat10-zec", "ssp119"]
    assert app.ax.get_ylabel() == "GSAT anomaly (K)"


def test_every_stage3_code_has_a_style() -> None:
    assert set(v.STAGE3_SCENARIOS) == set(v.STAGE3_STYLES)


def test_notebook_menus_do_not_depend_on_the_backend() -> None:
    """Regression: matplotlib 3.10 reports ipympl as "widget", so a test of the backend name hid the menus."""
    text = (Path(__file__).resolve().parents[1] / "scripts" / "build_gmt_master_notebook.py").read_text()
    assert "v.GmtViewer(TABLE, headless=STATIC, ensembles=ENSEMBLES)" in text and "get_backend" not in text
