"""Command-line interface of every step, offline."""

from __future__ import annotations

import csv
import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

from conftest import BRANCH, FakeServer, needs_cdo, raw_file, roots_args, solr_doc, write_cmip_file
from fastmip.esm import cli, ensemble, search
from fastmip.esm.config import DataRoots
from fastmip.esm.cdo import cdo

REPO = Path(__file__).resolve().parents[1]


def run(*argv: str) -> int:
    return cli.main(list(argv))


def fake_search_all(docs_by_exp: dict[str, list[dict[str, Any]]]) -> Any:
    calls: list[tuple[list[str], list[str], list[str]]] = []

    def search_all(models: list[str], experiments: list[str], variables: list[str], *a: Any, **k: Any) -> list:
        calls.append((list(models), list(experiments), list(variables)))
        return [d for e in experiments for d in docs_by_exp.get(e, []) if d["variable_id"][0] in variables]

    search_all.calls = calls  # type: ignore[attr-defined]
    return search_all


def test_search_writes_manifest_availability_and_ssp585_fill(data_root: DataRoots, monkeypatch: pytest.MonkeyPatch,
                                                             capsys: pytest.CaptureFixture[str]) -> None:
    def od(exp: str, span: str, member: str = "r1i1p1f1") -> dict[str, Any]:
        return solr_doc(f"od550aer_AERmon_CanESM5_{exp}_{member}_gn_{span}.nc", exp=exp, member=member,
                        variable="od550aer", table="AERmon")

    docs = {
        "esm-1pct-brch-1000PgC": [solr_doc("tas_Amon_CanESM5_esm-1pct-brch-1000PgC_r1i1p2f1_gn_191101-201012.nc")],
        "ssp534-over": [od("ssp534-over", "204001-210012")],
        "ssp585": [od("ssp585", "201501-210012"), od("ssp585", "201501-210012", "r9i1p1f1")],
    }
    fake = fake_search_all(docs)
    monkeypatch.setattr(search, "search_all", fake)
    assert run("search", *roots_args(data_root), "--models", "CanESM5") == 0

    assert (["CanESM5"], ["ssp585"], ["od550aer"]) in fake.calls
    rows = search.read_manifest(data_root.raw / "manifests/manifest_all_CanESM5.csv")
    assert sorted((r["experiment_id"], r["variant_label"]) for r in rows) == [
        ("esm-1pct-brch-1000PgC", "r1i1p2f1"), ("ssp534-over", "r1i1p1f1"), ("ssp585", "r1i1p1f1")]
    with open(data_root.raw / "manifests/availability_all_CanESM5.csv") as f:
        table = list(csv.DictReader(f))
    assert {"model": "CanESM5", "experiment": "ssp119", "variable": "od550aer", "members": "0",
            "per_variant": ""} in table
    assert any(t["experiment"] == "ssp585" and t["members"] == "1" for t in table)
    out = capsys.readouterr().out
    assert "3 files, 3 runs" in out and "| CanESM5 | esm-1pct-brch-1000PgC | tas | 1 | i1p2f1:1 |" in out


def test_search_with_explicit_ssp585_skips_the_fill_query(data_root: DataRoots, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: an explicit ssp585 was queried twice and its rows appeared twice in the manifest."""
    doc = solr_doc("od550aer_AERmon_CanESM5_ssp585_r1i1p1f1_gn_201501-210012.nc", exp="ssp585",
                   member="r1i1p1f1", variable="od550aer", table="AERmon")
    over = solr_doc("od550aer_AERmon_CanESM5_ssp534-over_r1i1p1f1_gn_204001-210012.nc", exp="ssp534-over",
                    member="r1i1p1f1", variable="od550aer", table="AERmon")
    fake = fake_search_all({"ssp585": [doc], "ssp534-over": [over]})
    monkeypatch.setattr(search, "search_all", fake)
    assert run("search", *roots_args(data_root), "--scope", "aod", "--models", "CanESM5",
               "--experiments", "ssp534-over", "ssp585", "--tag", "x") == 0
    assert len(fake.calls) == 1
    rows = search.read_manifest(search.manifest_path(data_root, "x"))
    assert sorted(r["experiment_id"] for r in rows) == ["ssp534-over", "ssp585"]


def _manifest(root: Path, body: bytes) -> dict[str, Any]:
    row = {"source_id": "CanESM5", "experiment_id": "1pctCO2", "variant_label": "r1i1p2f1",
           "variable_id": "tas", "table_id": "Amon", "grid_label": "gn", "version": "20190429",
           "title": "tas_Amon_CanESM5_1pctCO2_r1i1p2f1_gn_185001-200012.nc", "size": len(body),
           "checksum": hashlib.sha256(body).hexdigest(), "checksum_type": "SHA256", "urls": "https://x/f.nc"}
    search.write_manifest(search.manifest_path(root, "t"), [row])
    return row


def test_download_dry_run_reports_size_and_fetches_nothing(data_root: DataRoots,
                                                            capsys: pytest.CaptureFixture[str]) -> None:
    _manifest(data_root, b"x" * 2_000_000)
    assert run("download", *roots_args(data_root), "--tag", "t", "--dry-run") == 0
    out = capsys.readouterr().out
    assert "1 files in manifest, 1 to fetch (0.00 GB)" in out and "1pctCO2" in out
    assert not (data_root.raw / "CanESM5").exists()


def test_download_skips_excluded_runs(data_root: DataRoots, capsys: pytest.CaptureFixture[str]) -> None:
    row = _manifest(data_root, b"x" * 10)
    excluded = dict(row, source_id="MPI-ESM1-2-LR", experiment_id="historical", variant_label="r1i2000p1f1")
    search.write_manifest(search.manifest_path(data_root, "t"), [row, excluded])
    assert run("download", *roots_args(data_root), "--tag", "t", "--dry-run") == 0
    assert "1 files in manifest, 1 to fetch" in capsys.readouterr().out


def test_download_refuses_large_download_without_approval(data_root: DataRoots) -> None:
    _manifest(data_root, b"x" * 2_000_000)
    assert run("download", *roots_args(data_root), "--tag", "t", "--max-gb", "0.001") == 2
    assert not (data_root.raw / "CanESM5").exists()


def test_download_fetches_with_approval(data_root: DataRoots, monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    body = b"x" * 2_000_000
    row = _manifest(data_root, body)
    monkeypatch.setattr(requests, "get", FakeServer({"https://x/f.nc": body}))
    args = ("download", *roots_args(data_root), "--tag", "t", "-j", "1")
    assert run(*args, "--max-gb", "0.001", "--allow-large") == 0
    dest = data_root.raw / "CanESM5/1pctCO2/r1i1p2f1/tas" / row["title"]
    assert dest.read_bytes() == body


def test_download_returns_error_on_failure(data_root: DataRoots, monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    _manifest(data_root, b"x" * 10)
    monkeypatch.setattr(requests, "get", FakeServer({}))
    assert run("download", *roots_args(data_root), "--tag", "t", "-j", "1") == 1
    assert (data_root.raw / "manifests/failed_t.txt").exists()


def _cmip6ng_annual(root: Path, member: str, value: float) -> Path:
    """Write a cmip6-ng-style annual g025 file with a CF time axis."""
    import cftime

    path = root / "tas/ann/g025" / f"tas_ann_CanESM5_1pctCO2_{member}_g025.nc"
    path.parent.mkdir(parents=True, exist_ok=True)
    da = xr.DataArray(np.full((3, 4, 8), value, "float32"), dims=("time", "lat", "lon"),
                      coords={"time": [cftime.DatetimeNoLeap(y, 7, 2) for y in (1850, 1851, 1852)],
                              "lat": np.linspace(-67.5, 67.5, 4), "lon": np.arange(8) * 45.0 + 22.5},
                      attrs={"units": "K"})
    xr.Dataset({"tas": da}).to_netcdf(path)
    return path


def test_validate_format_check(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ng = tmp_path / "cmip6-ng"
    paths = (_cmip6ng_annual(ng, "r1i1p1f1", 1.0), _cmip6ng_annual(ng, "r2i1p1f1", 3.0))
    group = ensemble.Group(variable="tas", model="CanESM5", scenario="1pctCO2", label="i1p1f1", paths=paths,
                           members=("r1i1p1f1", "r2i1p1f1"), per_member=False, archives=("cmip6-ng",) * 2,
                           source_archive=str(ng))
    existing = tmp_path / "tas_ann_CanESM5_1pctCO2_i1p1f1_ensmean_g025.nc"
    ensemble.write(ensemble.ensemble_mean(group), existing, "tas")
    cache = str(tmp_path / "cache")
    assert run("validate", "--format-check", str(existing), "--regionmask-cache", cache) == 0
    assert "0 differences" in capsys.readouterr().out

    ds = xr.open_dataset(existing).load()
    ds["tas"] = ds["tas"] + 1
    ds.attrs["title"] = "changed"
    changed = tmp_path / "changed" / existing.name
    changed.parent.mkdir()
    ensemble.write(ds, changed, "tas")
    assert run("validate", "--format-check", str(changed), "--regionmask-cache", cache) == 1
    out = capsys.readouterr().out
    assert "tas data: max |diff| 1.000e+00" in out and "global attribute title" in out


@needs_cdo
def test_validate_methods_finds_the_method_used_by_the_reference(tmp_path: Path, capsys: Any) -> None:
    ng = tmp_path / "cmip6-ng"
    src = write_cmip_file(ng / "tas/mon/native/tas_mon_CanESM5_1pctCO2_r1i1p1f1_native.nc", n_months=24,
                          nlat=25, nlon=50,
                          values=lambda i, la, lo: 250 + 40 * np.cos(np.deg2rad(la)) * np.cos(np.deg2rad(lo))
                          + i % 12)
    ref = ng / "tas/ann/g025/tas_ann_CanESM5_1pctCO2_r1i1p1f1_g025.nc"
    ref.parent.mkdir(parents=True)
    grid = tmp_path / "g.txt"
    grid.write_text(cli.config.DEFAULT_G025)
    cdo("yearmonmean", f"-remapcon2,{grid}", str(src), str(ref))
    data = DataRoots.under(tmp_path / "data")
    assert run("validate", *roots_args(data), "--ref-root", str(ng), "--model", "CanESM5",
               "--exp", "1pctCO2", "--member", "r1i1p1f1") == 0
    out = capsys.readouterr().out
    assert "best: remapcon2 + yearmonmean" in out
    with open(data.processed / "validation/methods_tas_CanESM5_1pctCO2_r1i1p1f1.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6 and float(rows[0]["max_abs_diff"]) == 0.0


def test_validate_needs_a_run(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        run("validate", *roots_args(DataRoots.under(tmp_path)), "--model", "CanESM5")


@needs_cdo
@pytest.mark.parametrize("jobs", ["1", "2"])
def test_process_cli(data_root: DataRoots, monkeypatch: pytest.MonkeyPatch, offline_regions: Any, jobs: str) -> None:
    monkeypatch.setattr(cli, "DEFAULT_GRID_REF", data_root.raw / "missing.nc")
    raw_file(data_root, exp="esm-piControl", n_months=12, values=280.0)
    raw_file(data_root, n_months=12, values=282.0, attrs=BRANCH)
    raw_file(data_root, variable="pr", n_months=12, values=1e-5)
    args = ("process", *roots_args(data_root), "-j", jobs, "--regionmask-cache", str(data_root.raw / "c"))
    assert run(*args, "--variables", "tas") == 0
    anom = data_root.processed / ("ESM_anom/CanESM5/tas/ann/g025/esm-1pct-brch-1000PgC/"
                        "tas_ann_CanESM5_esm-1pct-brch-1000PgC_r1i1p2f1_member_anom_g025.nc")
    with xr.open_dataset(anom) as ds:
        assert float(ds["tas"].mean()) == pytest.approx(2.0, abs=1e-4)
    assert not (data_root.processed / "ESM/CanESM5/pr").exists()
    assert run(*args) == 0
    assert (data_root.processed / "ESM/CanESM5/pr/ann/g025").exists()


@needs_cdo
def test_process_cli_without_runs(data_root: DataRoots, offline_regions: Any, capsys: Any) -> None:
    assert run("process", *roots_args(data_root), "--regionmask-cache", str(data_root.raw / "c")) == 0
    assert "No raw runs" in capsys.readouterr().out


def test_inspect_cli(data_root: DataRoots, capsys: pytest.CaptureFixture[str]) -> None:
    assert run("inspect", *roots_args(data_root)) == 0
    assert "No raw runs" in capsys.readouterr().out
    raw_file(data_root, n_months=12, attrs=BRANCH)
    raw_file(data_root, exp="1pctCO2", member="r1i1p1f1", n_months=12)
    assert run("inspect", *roots_args(data_root)) == 0
    out = capsys.readouterr().out
    assert "4 physics-variant issues" in out
    assert "parent run 1pctCO2 r1i1p2f1 is not available" in out
    assert "no 1pctCO2 run with physics p2" in out and "no piControl run with physics p2" in out
    assert "no esm-piControl run with physics p2" in out
    with open(data_root.processed / "runs.csv") as f:
        rows = list(csv.DictReader(f))
    assert [r["experiment"] for r in rows] == ["1pctCO2", "esm-1pct-brch-1000PgC"]
    assert rows[1]["branch_time_in_parent"] == "22265.0"


def test_module_runs_the_cli() -> None:
    out = subprocess.run([sys.executable, "-m", "fastmip.esm", "--help"], cwd=REPO,
                         capture_output=True, text=True, check=True).stdout
    assert "{search,download,validate,process,import-cmip6ng,flat10-search,flat10-import,flat10-annual,regions,inspect}" in out
