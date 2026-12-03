"""File names and folder layout."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from conftest import raw_file
from fastmip import paths
from fastmip.esm import config, naming
from fastmip.esm.config import DataRoots
from fastmip.esm.search import manifest_path


def test_parse_cmip_name_with_time_range() -> None:
    n = naming.parse_cmip_name("tas_Amon_CanESM5_esm-1pct-brch-1000PgC_r1i1p2f1_gn_191101-201012.nc")
    assert n is not None
    assert (n.variable, n.table, n.model, n.experiment, n.member, n.grid) == (
        "tas", "Amon", "CanESM5", "esm-1pct-brch-1000PgC", "r1i1p2f1", "gn")
    assert (n.start_year, n.end_year) == (1911, 2010)


def test_parse_cmip_name_without_time_range_and_hyphenated_model() -> None:
    n = naming.parse_cmip_name("od550aer_AERmon_MPI-ESM1-2-LR_ssp534-over_r10i1p1f1_gr1.nc")
    assert n is not None and n.model == "MPI-ESM1-2-LR" and n.grid == "gr1" and n.start_year is None


@pytest.mark.parametrize("name", [
    "tas_mon_CanESM5_1pctCO2_r1i1p1f1_native.nc",       # merged cmip6-ng style
    "tas_Amon_CanESM5_1pctCO2_r1i1p1f1_gn_185001-200012.nc.part",
    "manifest_all.csv",
    "tas_Amon_CanESM5_1pctCO2_i1p1f1_gn_185001-200012.nc",
])
def test_parse_cmip_name_rejects_other_files(name: str) -> None:
    assert naming.parse_cmip_name(name) is None


def test_split_member_and_physics() -> None:
    assert naming.split_member("r10i1p2f1") == ("r10", "i1p2f1")
    assert naming.physics_of("r1i1p2f1") == "p2"
    assert naming.physics_of("i1p1f1") == "p1"
    with pytest.raises(ValueError):
        naming.split_member("i1p1f1")


def test_processed_paths_follow_local_convention() -> None:
    root = DataRoots.under("/data")
    assert naming.processed_path(root, "tas", "ann", "g025", "CanESM5", "1pctCO2", "i1p1f1", "ensmean") == Path(
        "/data/processed/ESM/CanESM5/tas/ann/g025/1pctCO2/tas_ann_CanESM5_1pctCO2_i1p1f1_ensmean_g025.nc")
    assert naming.processed_path(root, "tas", "ann", "AR6", "CanESM5", "piControl", "r1i1p2f1", "member") == Path(
        "/data/processed/ESM/CanESM5/tas/ann/AR6/piControl/tas_ann_CanESM5_piControl_r1i1p2f1_member_AR6.nc")
    assert naming.processed_path(root, "tas", "ann", "g025", "CanESM5", "historical", "r22i1p1f1", "member",
                                 anomaly=True) == Path(
        "/data/processed/ESM_anom/CanESM5/tas/ann/g025/historical/"
        "tas_ann_CanESM5_historical_r22i1p1f1_member_anom_g025.nc")
    assert naming.processed_path(root, "pr", "mon", "g025", "CanESM5", "esm-1pct-brch-1000PgC", "r1i1p2f1",
                                 "member") == Path(
        "/data/processed/ESM/CanESM5/pr/mon/g025/esm-1pct-brch-1000PgC/"
        "pr_mon_CanESM5_esm-1pct-brch-1000PgC_r1i1p2f1_member_g025.nc")


def test_merged_native_file_sits_next_to_its_sources() -> None:
    assert naming.merged_native_path(DataRoots.under("/data"), "CanESM5", "1pctCO2", "r1i1p2f1", "tas") == Path(
        "/data/raw/CanESM5/1pctCO2/r1i1p2f1/tas/merged/tas_mon_CanESM5_1pctCO2_r1i1p2f1_native.nc")


def test_bookkeeping_files_stay_inside_raw_and_processed() -> None:
    """Regression: the draft wrote manifest.csv and runs.csv into the work root."""
    root = DataRoots.under("/data")
    assert manifest_path(root, "x").is_relative_to(root.raw)
    assert naming.runs_table_path(root).is_relative_to(root.processed)
    assert naming.validation_dir(root).is_relative_to(root.processed)


def test_raw_and_processed_roots_are_independent() -> None:
    """The two trees may sit on different filesystems: no path joins one root to the other."""
    roots = DataRoots(Path("/disk-a/raw"), Path("/disk-b/processed"))
    assert naming.raw_dir(roots, "CanESM5", "1pctCO2", "r1i1p2f1", "tas") == Path("/disk-a/raw/CanESM5/1pctCO2/r1i1p2f1/tas")
    assert manifest_path(roots, "x") == Path("/disk-a/raw/manifests/manifest_x.csv")
    assert naming.runs_table_path(roots) == Path("/disk-b/processed/runs.csv")
    assert naming.validation_dir(roots) == Path("/disk-b/processed/validation")
    assert naming.processed_path(roots, "tas", "ann", "g025", "CanESM5", "piControl", "r1i1p1f1", "member").is_relative_to(
        Path("/disk-b/processed/ESM"))


def test_roots_come_from_argument_then_environment_then_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAW_ROOT", raising=False)
    monkeypatch.delenv("PROCESSED_ROOT", raising=False)
    assert DataRoots.from_env() == DataRoots(config.DEFAULT_RAW_ROOT, config.DEFAULT_PROCESSED_ROOT)
    monkeypatch.setenv("RAW_ROOT", "/env/raw")
    monkeypatch.setenv("PROCESSED_ROOT", "/env/processed")
    assert DataRoots.from_env() == DataRoots(Path("/env/raw"), Path("/env/processed"))
    assert DataRoots.from_env(raw="/arg/raw") == DataRoots(Path("/arg/raw"), Path("/env/processed"))


def _unset(monkeypatch: pytest.MonkeyPatch, *keys: str) -> None:
    """Remove keys from the environment; monkeypatch also removes them again after the test."""
    for key in keys:
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)


def test_load_local_env_keeps_variables_already_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A .env file fills unset variables only; comments, `export` and outer quotes are handled."""
    env = tmp_path / ".env"
    env.write_text("# local roots\n\nexport FASTMIP_T_RAW='/x/raw'\nFASTMIP_T_SET=\"/from/file\"\nnot a pair\n"
                   "FASTMIP_T_HOME=~/mesmer\n")
    _unset(monkeypatch, "FASTMIP_T_RAW", "FASTMIP_T_HOME")
    monkeypatch.setenv("FASTMIP_T_SET", "/from/shell")
    assert paths.load_local_env(env) == {"FASTMIP_T_RAW": "/x/raw", "FASTMIP_T_SET": "/from/file",
                                         "FASTMIP_T_HOME": "~/mesmer"}
    assert (os.environ["FASTMIP_T_RAW"], os.environ["FASTMIP_T_SET"], os.environ["FASTMIP_T_HOME"]) == (
        "/x/raw", "/from/shell", "~/mesmer")
    assert paths.load_local_env(tmp_path / "missing.env") == {}


def test_load_local_env_is_off_under_pytest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a path, PYTEST_CURRENT_TEST or FASTMIP_NO_DOTENV=1 stop the automatic read of REPO_ROOT/.env."""
    (tmp_path / ".env").write_text("FASTMIP_T_AUTO=/from/file\n")
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    _unset(monkeypatch, "FASTMIP_T_AUTO", "FASTMIP_NO_DOTENV")
    assert "PYTEST_CURRENT_TEST" in os.environ
    assert paths.load_local_env() == {} and "FASTMIP_T_AUTO" not in os.environ
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    monkeypatch.setenv("FASTMIP_NO_DOTENV", "1")
    assert paths.load_local_env() == {} and "FASTMIP_T_AUTO" not in os.environ
    monkeypatch.delenv("FASTMIP_NO_DOTENV")
    assert paths.load_local_env() == {"FASTMIP_T_AUTO": "/from/file"}  # control: with neither, the file loads
    assert os.environ["FASTMIP_T_AUTO"] == "/from/file"


def test_portable_path_is_relative_to_the_root_that_holds_the_file() -> None:
    roots = DataRoots(Path("/disk-a/raw"), Path("/disk-b/processed"))
    assert naming.portable_path("/disk-a/raw/CanESM5/x.nc", roots) == "$RAW_ROOT/CanESM5/x.nc"
    assert naming.portable_path(Path("/disk-b/processed/ESM/a.nc"), roots) == "$PROCESSED_ROOT/ESM/a.nc"
    outside = "/cmip6ng/tas/ann/g025/f.nc"
    assert naming.portable_path(outside, roots) == outside
    assert naming.portable_path(outside, None) == outside


def test_raw_files_ignores_merged_partial_and_misplaced_files(data_root: DataRoots) -> None:
    good = raw_file(data_root, n_months=12)
    merged = naming.merged_native_path(data_root, "CanESM5", "esm-1pct-brch-1000PgC", "r1i1p2f1", "tas")
    merged.parent.mkdir(parents=True)
    merged.write_bytes(b"x")
    (good.parent / (good.name + ".part")).write_bytes(b"x")
    misplaced = good.parent.parent.parent / "r2i1p2f1" / "tas" / good.name  # member folder != file name
    misplaced.parent.mkdir(parents=True)
    misplaced.write_bytes(b"x")
    (data_root.raw / "manifests").mkdir()
    (data_root.raw / "manifests" / "manifest_x.csv").write_text("")
    assert naming.raw_files(data_root) == {("CanESM5", "esm-1pct-brch-1000PgC", "r1i1p2f1", "tas"): [good]}


def test_raw_files_skips_redundant_files(data_root: DataRoots, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = data_root.raw / "M" / "e" / "r1i1p1f1" / "tas"
    folder.mkdir(parents=True)
    kept = folder / "tas_Amon_M_e_r1i1p1f1_gn_185001-189912.nc"
    skipped = folder / "tas_Amon_M_e_r1i1p1f1_gn_185001-185012.nc"
    kept.touch()
    skipped.touch()
    monkeypatch.setattr(config, "REDUNDANT_FILES", frozenset({skipped.name}))
    assert naming.raw_files(data_root) == {("M", "e", "r1i1p1f1", "tas"): [kept]}


def test_raw_files_accepts_files_from_outside_esgf(data_root: DataRoots) -> None:
    f = raw_file(data_root, model="UKESM1-0-LL", exp="esm-flat10", member="r1i1p1f2", n_months=12)
    assert naming.raw_files(data_root) == {("UKESM1-0-LL", "esm-flat10", "r1i1p1f2", "tas"): [f]}
