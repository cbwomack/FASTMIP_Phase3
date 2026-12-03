"""Branch metadata (`inspect`) and physics-variant pairing."""

from __future__ import annotations

import csv
from pathlib import Path

from conftest import BRANCH, raw_file
from fastmip.esm import branches
from fastmip.esm.config import DataRoots


def test_read_branch_attrs_as_strings(data_root: DataRoots) -> None:
    f = raw_file(data_root, n_months=12, attrs=BRANCH)
    attrs = branches.read_branch_attrs(f)
    assert attrs["parent_experiment_id"] == "1pctCO2"
    assert attrs["parent_variant_label"] == "r1i1p2f1"
    assert attrs["branch_time_in_parent"] == "22265.0"
    assert attrs["branch_method"] == "standard"


def test_missing_branch_attrs_are_empty(data_root: DataRoots) -> None:
    attrs = branches.read_branch_attrs(raw_file(data_root, n_months=12))
    assert set(attrs) == set(branches.BRANCH_ATTRS) and set(attrs.values()) == {""}


def test_inspect_runs_one_row_per_run(data_root: DataRoots) -> None:
    raw_file(data_root, variable="tas", n_months=12, attrs=BRANCH)
    raw_file(data_root, variable="pr", n_months=12, attrs=BRANCH)
    raw_file(data_root, exp="piControl", member="r1i1p2f1", n_months=12)
    rows = branches.inspect_runs(data_root)
    assert [(r["experiment"], r["variables"]) for r in rows] == [
        ("esm-1pct-brch-1000PgC", "pr tas"), ("piControl", "tas")]
    assert rows[0]["branch_time_in_parent"] == "22265.0"


def test_inspect_runs_empty_tree(data_root: DataRoots) -> None:
    """Regression: the draft indexed rows[0] and crashed on an empty raw tree."""
    assert branches.inspect_runs(data_root) == []


def _rows(*runs: tuple[str, str, str]) -> list[dict[str, str]]:
    return [{"model": "CanESM5", "experiment": e, "member": m, "parent_experiment_id": pe,
             "parent_variant_label": pv} for e, m, (pe, pv) in
            [(e, m, (p.split(":") if p else ("", ""))) for e, m, p in runs]]


def test_check_physics_accepts_matching_variants() -> None:
    rows = _rows(("esm-1pct-brch-1000PgC", "r1i1p2f1", "1pctCO2:r1i1p2f1"),
                 ("1pctCO2", "r1i1p2f1", "piControl:r1i1p2f1"), ("piControl", "r1i1p2f1", ""),
                 ("esm-piControl", "r1i1p2f1", ""))
    assert branches.check_physics(rows) == []


def test_check_physics_flags_every_mismatch() -> None:
    rows = _rows(("esm-1pct-brch-1000PgC", "r1i1p2f1", "1pctCO2:r1i1p1f1"),
                 ("1pctCO2", "r1i1p1f1", ""), ("piControl", "r1i1p1f1", ""))
    issues = branches.check_physics(rows)
    assert len(issues) == 4
    assert any("parent_variant_label r1i1p1f1" in i for i in issues)
    assert any("no 1pctCO2 run with physics p2" in i for i in issues)
    assert any("no piControl run with physics p2" in i for i in issues)
    assert any("no esm-piControl run with physics p2" in i for i in issues)


def test_check_physics_accepts_esm_1pctco2_parent_and_flags_missing_parent_run() -> None:
    """CanESM5 branches name esm-1pctCO2, which is not published; MPI-ESM1-2-LR has it."""
    rows = _rows(("esm-1pct-brch-750PgC", "r1i1p2f1", "esm-1pctCO2:r1i1p2f1"))
    extra = {("CanESM5", "1pctCO2"): {"i1p2f1"}, ("CanESM5", "piControl"): {"r1i1p2f1"},
             ("CanESM5", "esm-piControl"): {"r1i1p2f1"}}
    assert branches.check_physics(rows, extra) == [
        "CanESM5 esm-1pct-brch-750PgC r1i1p2f1: parent run esm-1pctCO2 r1i1p2f1 is not available"]
    extra[("CanESM5", "esm-1pctCO2")] = {"r1i1p2f1"}
    assert branches.check_physics(rows, extra) == []


def test_check_physics_flags_unknown_parent_experiment() -> None:
    rows = _rows(("esm-1pct-brch-750PgC", "r1i1p2f1", "historical:r1i1p2f1"),
                 ("historical", "r1i1p2f1", ""), ("1pctCO2", "r1i1p2f1", ""), ("piControl", "r1i1p2f1", ""),
                 ("esm-piControl", "r1i1p2f1", ""))
    assert branches.check_physics(rows) == [
        "CanESM5 esm-1pct-brch-750PgC r1i1p2f1: parent_experiment_id is historical, not one of 1pctCO2, esm-1pctCO2"]


def test_processed_labels(data_root: DataRoots) -> None:
    d = data_root.processed / "ESM/CanESM5/tas/ann/g025/1pctCO2"
    d.mkdir(parents=True)
    (d / "tas_ann_CanESM5_1pctCO2_i1p2f1_ensmean_g025.nc").write_bytes(b"")
    (d / "tas_ann_CanESM5_1pctCO2_r3i1p1f1_member_g025.nc").write_bytes(b"")
    assert branches.processed_labels(data_root, "CanESM5", "1pctCO2") == {"i1p2f1", "r3i1p1f1"}
    assert branches.processed_labels(data_root, "CanESM5", "piControl") == set()


def test_runs_table_round_trip(tmp_path: Path) -> None:
    rows = [{"model": "M", "experiment": "e", "member": "r1i1p1f1", "variables": "tas",
             **{a: "" for a in branches.BRANCH_ATTRS}, "note": ""}]
    path = tmp_path / "processed/runs.csv"
    branches.write_runs_table(path, rows)
    with open(path) as f:
        assert list(csv.DictReader(f)) == rows


def test_branch_summary() -> None:
    s = branches.branch_summary(["r1i1p2f1"], [{"parent_experiment_id": "1pctCO2",
                                                "parent_variant_label": "r1i1p2f1",
                                                "branch_time_in_parent": "22265.0",
                                                "parent_time_units": "days since 1850-01-01"}])
    assert s == "r1i1p2f1: 1pctCO2 r1i1p2f1 at 22265.0 days since 1850-01-01"


def test_check_physics_covers_every_run_with_a_parent() -> None:
    """Regression: CanESM5 ssp119 r21i1p1f1 names historical r21i1p2f1 as parent; only branches were checked."""
    rows = _rows(("ssp119", "r21i1p1f1", "historical:r21i1p2f1"), ("ssp119", "r1i1p1f1", "historical:r1i1p1f1"))
    assert branches.check_physics(rows) == [
        "CanESM5 ssp119 r21i1p1f1: parent_variant_label r21i1p2f1 has another physics index"]


def test_branch_attrs_note_flags_wrong_experiment_and_shifted_time(data_root: DataRoots) -> None:
    """flat10 archive: ACCESS-ESM1-5 files name another experiment; MPI-ESM1-2-LR files were time-shifted."""
    good = raw_file(data_root, exp="esm-flat10", member="r1i1p1f1", n_months=12,
                    attrs={"experiment_id": "esm-flat10_cdr"})
    assert branches.branch_attrs_note(good, "esm-flat10-cdr") == ""
    wrong = raw_file(data_root, exp="esm-flat10", member="r2i1p1f1", n_months=12,
                     attrs={"experiment_id": "esm-1pct-brch-2000PgC"})
    assert "experiment_id=esm-1pct-brch-2000PgC" in branches.branch_attrs_note(wrong, "esm-flat10")
    shifted = raw_file(data_root, exp="esm-flat10", member="r3i1p1f1", n_months=12,
                       attrs={"experiment_id": "esm-flat10", "history": "cdo -shifttime,-1849years in.nc out.nc"})
    assert "shifted" in branches.branch_attrs_note(shifted, "esm-flat10")
