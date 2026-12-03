"""flat10-MIP: table of contents, selection, staging paths and import into raw/."""

from __future__ import annotations

import csv
from pathlib import Path

import cftime
import numpy as np
import pytest
import xarray as xr

from conftest import roots_args, write_cmip_file
from fastmip.esm import cli, download, flat10, search
from fastmip.esm.config import DataRoots
from fastmip.esm.naming import raw_files

BASE = "https://data.archive.sigma2.no/dataset/x/download/flat_10"
ARCHIVE = "/archive_public/x/flat_10"


def toc_line(rel: str, size: int = 100, md5: str = "abc") -> str:
    return f"{BASE}/{rel} | s3://archive-ro/x/flat_10/{rel} | {ARCHIVE}/{rel} | application/x-hdf | {size} | 2024 | {md5}"


TOC = "\n".join([
    "http_url | s3_url | filename | format | size (bytes) | modified_date | fixity (md5)",
    "-" * 40,
    toc_line("ACCESS-ESM1-5/flat10/tas_Amon_ACCESS-ESM1-5_flat10_r1i1p1f2_gn_010101-020012.nc"),
    toc_line("ACCESS-ESM1-5/flat10_cdr/pr_Amon_ACCESS-ESM1-5_flat10_cdr_r1i1p1f3_gn_020101-030012.nc"),
    toc_line("ACCESS-ESM1-5/flat10/cLitter_Lmon_ACCESS-ESM1-5_flat10_r1i1p1f2_gn_010101-020012.nc"),
    toc_line("ACCESS-ESM1-5/flat10/areacella_fx_ACCESS-ESM1-5_flat10_r1i1p1f2_gn.nc"),
    toc_line("MPI-ESM1-2-LR/flat10_zec/flat10_zec_tas_MPI-ESM1-2-LR.nc"),
    toc_line("MPI-ESM1-2-LR/esm-piControl/esm-piControl_tas_MPI-ESM1-2-LR.nc"),
    toc_line("CESM2/flat10/b.e21.B1850.f09_g17.FLAT10-esm.001.cam.h0.ts.allyears.tas.nc"),
    toc_line("UKESM1.2/FLAT10/Amon/tas/tas_Amon_eUKESM1-1-ice-N96ORCA1_flat10_r2i1p1f1_gn_185001-194912.nc"),
])


def test_parse_toc_skips_header_and_keeps_paths_below_archive_root() -> None:
    entries = flat10.parse_toc(TOC)
    assert len(entries) == 8
    assert entries[0].path == "ACCESS-ESM1-5/flat10/tas_Amon_ACCESS-ESM1-5_flat10_r1i1p1f2_gn_010101-020012.nc"
    assert entries[0].size == 100 and entries[0].md5 == "abc" and entries[0].url.startswith("https://")


def test_variable_and_member_of_archive_names() -> None:
    assert flat10.variable_of("ACCESS-ESM1-5", "flat10_cdr",
                              "pr_Amon_ACCESS-ESM1-5_flat10_cdr_r1i1p1f3_gn_020101-030012.nc") == "pr"
    assert flat10.variable_of("MPI-ESM1-2-LR", "flat10_zec", "flat10_zec_tas_MPI-ESM1-2-LR.nc") == "tas"
    assert flat10.variable_of("ACCESS-ESM1-5", "flat10", "areacella_fx_ACCESS-ESM1-5_flat10_r1i1p1f2_gn.nc") is None
    assert flat10.member_of("pr_Amon_ACCESS-ESM1-5_flat10_cdr_r1i1p1f3_gn_020101-030012.nc") == "r1i1p1f3"
    assert flat10.member_of("flat10_zec_tas_MPI-ESM1-2-LR.nc") == ""


def test_select_maps_to_cmip7_names_and_staging_paths() -> None:
    rows = flat10.select(flat10.parse_toc(TOC))
    assert [(r["source_id"], r["experiment_id"], r["variable_id"], r["variant_label"]) for r in rows] == [
        ("ACCESS-ESM1-5", "esm-flat10", "tas", "r1i1p1f2"),
        ("ACCESS-ESM1-5", "esm-flat10-cdr", "pr", "r1i1p1f3"),
        ("MPI-ESM1-2-LR", "esm-flat10-zec", "tas", ""),
    ]  # no Lmon/fx files, no archive esm-piControl, no other models
    assert rows[2]["dest"] == "_sources/flat10/MPI-ESM1-2-LR/flat10_zec/flat10_zec_tas_MPI-ESM1-2-LR.nc"
    assert rows[0]["checksum_type"] == "md5"


NEW_MODELS = ("CESM2", "CNRM-ESM2-1", "GFDL-ESM4", "GISS_E2.1", "NorESM2-LM", "UKESM1.2")
NEW_TOC = "\n".join([
    "http_url | s3_url | filename | format | size (bytes) | modified_date | fixity (md5)",
    "-" * 40,
    toc_line("CESM2/flat10/b.e21.B1850.f09_g17.FLAT10-esm.001.cam.h0.ts.allyears.tas.nc"),
    toc_line("CESM2/flat10/b.e21.B1850.f09_g17.FLAT10-esm.001.cam.h0.ts.allyears.amoc.nc"),
    toc_line("CESM2/globalmean/b.e21.B1850.f09_g17.FLAT10-esm.001.cam.h0.ts.allyears.tas.nc"),
    toc_line("CNRM-ESM2-1/flat10-cdr/flat10-cdr_tas_Amon_CNRM-ESM2-1.nc"),
    toc_line("CNRM-ESM2-1/esm-piControl/esm-piControl_tas_Amon_CNRM-ESM2-1.nc"),
    toc_line("GFDL-ESM4/flat10-zec/pr_Amon_GFDL-ESM4_flat10-zec_r1i1p1f1_gr_010101-010512.nc"),
    toc_line("GISS_E2.1/Flat10cdr/tas_Ayr_GISSE21obio12_flat10cdr_1950_2200.nc"),
    toc_line("NorESM2-LM/flat10_cdr/tas_Amon_NorESM2-LM_flat10_cdr_r1i1p1f1_gn_195001-195912.nc"),
    toc_line("UKESM1.2/FLAT10/dg403_flat10_1p5m_temperature_K.nc"),
    toc_line("UKESM1.2/FLAT10CDR/dh493_flat10cdr_precipitation_kg_m2_s.nc"),
    toc_line("UKESM1.2/FLAT10/Amon/tas/tas_Amon_eUKESM1-1-ice-N96ORCA1_flat10_r2i1p1f1_gn_185001-194912.nc"),
])


def test_registry_maps_new_models_to_canonical_facets() -> None:
    rows = flat10.select(flat10.parse_toc(NEW_TOC), NEW_MODELS)
    got = {(r["source_id"], r["experiment_id"], r["variable_id"], r["variant_label"], r["grid_label"], r["table_id"])
           for r in rows}
    assert got == {
        ("CESM2", "esm-flat10", "tas", "r1i1p1f1", "gn", "Amon"),
        ("CNRM-ESM2-1", "esm-flat10-cdr", "tas", "r1i1p2f2", "gr", "Amon"),
        ("CNRM-ESM2-1", "esm-piControl", "tas", "r1i1p2f2", "gr", "Amon"),
        ("GFDL-ESM4", "esm-flat10-zec", "pr", "r1i1p1f1", "gr", "Amon"),
        ("GISS-E2-1-obio12", "esm-flat10-cdr", "tas", "r1i1p1f1", "gn", "Ayr"),
        ("NorESM2-LM", "esm-flat10-cdr", "tas", "r1i1p1f1", "gn", "Amon"),
        ("UKESM1-2", "esm-flat10", "tas", "r1i1p1f2", "gn", "Ayr"),
        ("UKESM1-2", "esm-flat10-cdr", "pr", "r1i1p1f2", "gn", "Ayr"),
    }  # no amoc, no CESM2 globalmean folder, no 5-part UKESM path
    assert all("_" not in r["source_id"] for r in rows)
    assert next(r for r in rows if r["source_id"] == "UKESM1-2" and r["variable_id"] == "tas")["dest"] == \
        "_sources/flat10/UKESM1.2/FLAT10/dg403_flat10_1p5m_temperature_K.nc"


def test_default_selection_keeps_only_the_first_two_models() -> None:
    assert flat10.select(flat10.parse_toc(NEW_TOC)) == []


def test_cli_new_models_need_their_own_tag(data_root: DataRoots, monkeypatch: pytest.MonkeyPatch,
                                           capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(flat10, "fetch_toc", lambda get=None: NEW_TOC)
    assert cli.main(["flat10-search", *roots_args(data_root), "--models", "CESM2"]) == 2
    assert not search.manifest_path(data_root, "flat10").exists()
    assert cli.main(["flat10-search", *roots_args(data_root), "--models", "CESM2", "--tag", "new"]) == 0
    assert search.manifest_path(data_root, "new").exists() and not search.manifest_path(data_root, "flat10").exists()


def test_annual_files_are_left_for_the_annual_step(data_root: DataRoots) -> None:
    path = data_root.raw / "_sources/flat10/GISS_E2.1/Flat10/tas_Ayr_GISSE21obio12_flat10_1850_2050.nc"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not read")
    row = {"source_id": "GISS-E2-1-obio12", "experiment_id": "esm-flat10", "variable_id": "tas", "table_id": "Ayr",
           "variant_label": "r1i1p1f1", "grid_label": "gn", "dest": "_sources/flat10/GISS_E2.1/Flat10/tas_Ayr_GISSE21obio12_flat10_1850_2050.nc"}
    assert flat10.import_file(data_root, row)["status"] == "annual"
    assert not (data_root.raw / "GISS-E2-1-obio12").exists()


def test_cam_h0_copy_moves_time_stamps_to_mid_month(tmp_path: Path) -> None:
    source, target = tmp_path / "h0.nc", tmp_path / "out" / "h0.nc"
    bnds = np.array([[0.0, 31.0], [31.0, 59.0]])
    xr.Dataset({"tas": (("time", "lat", "lon"), np.full((2, 2, 2), 280.0, dtype="float32"), {"units": "K"}),
                "time_bnds": (("time", "nbnd"), bnds)},
               coords={"time": ("time", [31.0, 59.0], {"units": "days since 0001-01-01 00:00:00", "calendar": "noleap"}),
                       "lat": [-45.0, 45.0], "lon": [0.0, 180.0]}).to_netcdf(source)
    flat10.normalize_cam_h0(source, target)
    with xr.open_dataset(target, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True)) as ds:
        assert [(t.month, t.day) for t in ds["time"].values] == [(1, 16), (2, 15)] and "time_bnds" not in ds
    facets = flat10.file_facets(target)
    assert facets["start"] == "000101" and facets["end"] == "000102"


def test_file_facets_reads_hours_since_units(tmp_path: Path) -> None:
    path = tmp_path / "h.nc"
    t = [24.0 * (30 * m + 15) for m in range(3)]
    xr.Dataset({"tas": ("time", np.zeros(3))}, coords={"time": ("time", t, {"units": "hours since 1850-01-01", "calendar": "360_day"})}).to_netcdf(path)
    assert flat10.file_facets(path)["start"] == "185001"


def _write_annual(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset({"air_temperature": (("time", "latitude", "longitude"), np.full((3, 2, 4), 280.0, dtype="float32"), {"units": "K"})},
               coords={"time": [cftime.Datetime360Day(y, 6, 1) for y in (1851, 1852, 1853)],
                       "latitude": [-45.0, 45.0], "longitude": [0.0, 90.0, 180.0, 270.0]}).to_netcdf(path)
    return path


def test_annual_dataset_renames_um_variables_and_labels_years(tmp_path: Path) -> None:
    ds = flat10.annual_dataset(_write_annual(tmp_path / "um.nc"), "tas")
    assert ds["tas"].dims == ("time", "lat", "lon") and [t.year for t in ds["time"].values] == [1851, 1852, 1853]
    with pytest.raises(ValueError, match="holds no pr"):
        flat10.annual_dataset(_write_annual(tmp_path / "um2.nc"), "pr")


def test_annual_dataset_reads_a_numeric_year_axis(tmp_path: Path) -> None:
    path = tmp_path / "giss.nc"
    xr.Dataset({"tas": (("year", "lat", "lon"), np.zeros((2, 2, 4), dtype="float32"))},
               coords={"year": [1850.0, 1851.0], "lat": [-45.0, 45.0], "lon": [-90.0, 0.0, 90.0, 180.0]}).to_netcdf(path)
    assert [t.year for t in flat10.annual_dataset(path, "tas")["time"].values] == [1850, 1851]


def test_manifest_dest_column_sets_the_download_path(tmp_path: Path) -> None:
    rows = flat10.select(flat10.parse_toc(TOC))
    path = search.manifest_path(DataRoots.under(tmp_path), "flat10")
    search.write_manifest(path, rows)
    back = search.read_manifest(path)
    assert download.raw_path(DataRoots.under(tmp_path), back[2]) == \
        tmp_path / "raw/_sources/flat10/MPI-ESM1-2-LR/flat10_zec/flat10_zec_tas_MPI-ESM1-2-LR.nc"
    esgf = dict(back[0], dest="")
    assert download.raw_path(DataRoots.under(tmp_path), esgf).parent == tmp_path / "raw/ACCESS-ESM1-5/esm-flat10/r1i1p1f2/tas"


def staged(roots: DataRoots, rel: str, member: str = "r1i1p1f1", grid: str = "gn", **kw: object) -> Path:
    """Write a staged archive file with CMIP attributes."""
    attrs = {"variant_label": member, "grid_label": grid} if member else {"grid_label": grid}
    return write_cmip_file(roots.raw / flat10.STAGING / rel, attrs=attrs, **kw)


def mpi_row(rel: str = "MPI-ESM1-2-LR/flat10_zec/flat10_zec_tas_MPI-ESM1-2-LR.nc") -> dict[str, str]:
    return {"source_id": "MPI-ESM1-2-LR", "experiment_id": "esm-flat10-zec", "variant_label": "",
            "variable_id": "tas", "dest": str(flat10.STAGING / rel)}


def test_import_links_files_under_cmip_names(data_root: DataRoots) -> None:
    src = staged(data_root, "MPI-ESM1-2-LR/flat10_zec/flat10_zec_tas_MPI-ESM1-2-LR.nc", start=(101, 1), n_months=24,
                 units="days since 1850-01-01", calendar="proleptic_gregorian")
    result = flat10.import_file(data_root, mpi_row())
    assert result["status"] == "linked"
    assert not Path(result["target"]).is_absolute()  # the log stores paths relative to the raw root
    target = data_root.raw / result["target"]
    assert target.name == "tas_Amon_MPI-ESM1-2-LR_esm-flat10-zec_r1i1p1f1_gn_010101-010212.nc"
    assert target.parent == data_root.raw / "MPI-ESM1-2-LR/esm-flat10-zec/r1i1p1f1/tas"
    assert target.samefile(src)
    assert list(raw_files(data_root)) == [("MPI-ESM1-2-LR", "esm-flat10-zec", "r1i1p1f1", "tas")]
    assert flat10.import_file(data_root, mpi_row())["status"] == "exists"


def test_import_accepts_a_second_staged_file_of_the_same_run(data_root: DataRoots) -> None:
    rows = []
    for start, name in [((201, 1), "a_020101-020112.nc"), ((202, 1), "b_020201-020212.nc")]:
        rel = f"ACCESS-ESM1-5/flat10_cdr/tas_Amon_ACCESS-ESM1-5_flat10_cdr_r1i1p1f3_gn_{name[2:]}"
        staged(data_root, rel, member="r1i1p1f3", start=start, n_months=12)
        rows.append({"source_id": "ACCESS-ESM1-5", "experiment_id": "esm-flat10-cdr", "variant_label": "r1i1p1f3",
                     "variable_id": "tas", "dest": str(flat10.STAGING / rel)})
    assert [flat10.import_file(data_root, r)["status"] for r in rows] == ["linked", "linked"]


def test_import_reports_problems_instead_of_guessing(data_root: DataRoots) -> None:
    assert flat10.import_file(data_root, mpi_row())["status"] == "missing"
    staged(data_root, "MPI-ESM1-2-LR/flat10_zec/flat10_zec_tas_MPI-ESM1-2-LR.nc", member="", n_months=12)
    assert flat10.import_file(data_root, mpi_row())["status"] == "no member"
    rel = "ACCESS-ESM1-5/flat10/tas_Amon_ACCESS-ESM1-5_flat10_r1i1p1f2_gn_010101-010112.nc"
    staged(data_root, rel, member="r9i1p1f2", n_months=12)
    row = {"source_id": "ACCESS-ESM1-5", "experiment_id": "esm-flat10", "variant_label": "r1i1p1f2",
           "variable_id": "tas", "dest": str(flat10.STAGING / rel)}
    assert flat10.import_file(data_root, row)["status"] == "member mismatch"


def test_import_does_not_mix_with_esgf_files(data_root: DataRoots) -> None:
    esgf = data_root.raw / "MPI-ESM1-2-LR/esm-flat10-zec/r1i1p1f1/tas/tas_Amon_MPI-ESM1-2-LR_esm-flat10-zec_r1i1p1f1_gn_185001-185012.nc"
    write_cmip_file(esgf, n_months=12)
    staged(data_root, "MPI-ESM1-2-LR/flat10_zec/flat10_zec_tas_MPI-ESM1-2-LR.nc", n_months=12)
    assert flat10.import_file(data_root, mpi_row())["status"] == "conflict"


def test_file_facets_rejects_non_monthly_files(tmp_path: Path) -> None:
    import netCDF4

    path = tmp_path / "annual.nc"
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("time", 3)
        t = nc.createVariable("time", "f8", ("time",))
        t.units, t.calendar = "days since 1850-01-01", "365_day"
        t[:] = [182.5, 547.5, 912.5]
    with pytest.raises(ValueError, match="not monthly"):
        flat10.file_facets(path)


def test_cli_flat10_search_and_import(data_root: DataRoots, monkeypatch: pytest.MonkeyPatch,
                                      capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(flat10, "fetch_toc", lambda get=None: TOC)
    assert cli.main(["flat10-search", *roots_args(data_root)]) == 0
    rows = search.read_manifest(search.manifest_path(data_root, "flat10"))
    assert len(rows) == 3 and "3 files" in capsys.readouterr().out
    staged(data_root, "MPI-ESM1-2-LR/flat10_zec/flat10_zec_tas_MPI-ESM1-2-LR.nc", n_months=12)
    # Two of three files are not downloaded, so the import reports them and fails.
    assert cli.main(["flat10-import", *roots_args(data_root)]) == 1
    with open(flat10.import_log_path(data_root)) as f:
        log = list(csv.DictReader(f))
    assert sorted(r["status"] for r in log) == ["linked", "missing", "missing"]
