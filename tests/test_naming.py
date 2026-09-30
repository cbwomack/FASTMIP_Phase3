"""File names and folder layout."""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import raw_file
from fastmip_esm import naming
from fastmip_esm.search import manifest_path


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
    root = Path("/data")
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
    assert naming.merged_native_path(Path("/data"), "CanESM5", "1pctCO2", "r1i1p2f1", "tas") == Path(
        "/data/raw/CanESM5/1pctCO2/r1i1p2f1/tas/merged/tas_mon_CanESM5_1pctCO2_r1i1p2f1_native.nc")


def test_bookkeeping_files_stay_inside_raw_and_processed() -> None:
    """Regression: the draft wrote manifest.csv and runs.csv into the work root."""
    root = Path("/data")
    assert manifest_path(root, "x").is_relative_to(root / "raw")
    assert naming.runs_table_path(root).is_relative_to(root / "processed")
    assert naming.validation_dir(root).is_relative_to(root / "processed")


def test_raw_files_ignores_merged_partial_and_misplaced_files(data_root: Path) -> None:
    good = raw_file(data_root, n_months=12)
    merged = naming.merged_native_path(data_root, "CanESM5", "esm-1pct-brch-1000PgC", "r1i1p2f1", "tas")
    merged.parent.mkdir(parents=True)
    merged.write_bytes(b"x")
    (good.parent / (good.name + ".part")).write_bytes(b"x")
    misplaced = good.parent.parent.parent / "r2i1p2f1" / "tas" / good.name  # member folder != file name
    misplaced.parent.mkdir(parents=True)
    misplaced.write_bytes(b"x")
    (data_root / "raw" / "manifests").mkdir()
    (data_root / "raw" / "manifests" / "manifest_x.csv").write_text("")
    assert naming.raw_files(data_root) == {("CanESM5", "esm-1pct-brch-1000PgC", "r1i1p2f1", "tas"): [good]}


def test_raw_files_accepts_files_from_outside_esgf(data_root: Path) -> None:
    f = raw_file(data_root, model="UKESM1-0-LL", exp="esm-flat10", member="r1i1p1f2", n_months=12)
    assert naming.raw_files(data_root) == {("UKESM1-0-LL", "esm-flat10", "r1i1p1f2", "tas"): [f]}
