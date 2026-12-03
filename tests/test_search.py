"""ESGF search: parsing, pagination, deduplication, overshoot fill, availability."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from conftest import FakeResponse, solr_doc, solr_page
from fastmip.esm import config, search
from fastmip.esm.config import DataRoots

T1 = "tas_Amon_CanESM5_esm-1pct-brch-1000PgC_r1i1p2f1_gn_191101-201012.nc"
NODE = config.IndexNode("https://index.example/esg-search/search")
BRIDGE = config.IndexNode("https://bridge.example/esgf-1-5-bridge", supports_fields=False)


def test_first_and_http_urls() -> None:
    assert search.first(["a", "b"]) == "a"
    assert search.first([]) == ""
    assert search.first(5) == 5
    urls = ["https://x/f.nc|application/netcdf|HTTPServer", "gsiftp://x/f.nc|application/gridftp|GridFTP",
            "https://x/f.nc.html|application/opendap-html|OPENDAP", "broken"]
    assert search.http_urls(urls) == ["https://x/f.nc"]
    assert search.http_urls(None) == []


def test_dataset_version_ignores_file_level_version() -> None:
    """Regression: DKRZ reports version "1" and CEDA "20190429" for one file."""
    dkrz = solr_doc(T1, node="esgf3.dkrz.de", file_version="1")
    ceda = solr_doc(T1, node="esgf.ceda.ac.uk")
    assert search.dataset_version(dkrz) == search.dataset_version(ceda) == 20190429


def test_dataset_version_fallbacks() -> None:
    assert search.dataset_version({"instance_id": "CMIP6.X.v20200101"}) == 20200101
    assert search.dataset_version({"version": "v20210101"}) == 20210101
    assert search.dataset_version({"version": "1"}) == 0


def test_esgf_search_paginates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search, "PAGE_SIZE", 2)
    docs = [solr_doc(f"tas_Amon_M_e_r{i}i1p1f1_gn_185001-185012.nc") for i in range(5)]
    calls: list[dict[str, Any]] = []

    def get(url: str, params: dict[str, Any], timeout: float) -> FakeResponse:
        calls.append(params)
        o = params["offset"]
        return FakeResponse(payload=solr_page(docs[o:o + params["limit"]], num_found=5))

    out = search.esgf_search(NODE, get, source_id="M")
    assert [d["title"] for d in out] == [d["title"] for d in docs]
    assert [c["offset"] for c in calls] == [0, 2, 4]
    assert all(c["source_id"] == "M" and c["distrib"] == "true" and c["latest"] == "true" for c in calls)


def test_esgf_search_stops_on_empty_page() -> None:
    def get(url: str, params: dict[str, Any], timeout: float) -> FakeResponse:
        docs = [solr_doc(T1)] if params["offset"] == 0 else []
        return FakeResponse(payload=solr_page(docs, num_found=10_000))

    assert len(search.esgf_search(NODE, get)) == 1


def test_bridge_node_gets_no_fields_parameter() -> None:
    """Regression: the ORNL bridge rejects `fields` with HTTP 422."""
    seen: list[dict[str, Any]] = []

    def get(url: str, params: dict[str, Any], timeout: float) -> FakeResponse:
        seen.append(params)
        return FakeResponse(payload=solr_page([]))

    search.esgf_search(BRIDGE, get)
    search.esgf_search(NODE, get)
    assert "fields" not in seen[0]
    assert "fields" in seen[1]


def test_search_all_uses_table_per_variable_and_survives_dead_node() -> None:
    """Regression: the draft searched every variable in Amon, so od550aer (AERmon) was never found."""
    seen: list[tuple[str, dict[str, Any]]] = []

    def get(url: str, params: dict[str, Any], timeout: float) -> FakeResponse:
        seen.append((url, params))
        if "dead" in url:
            return FakeResponse(500)
        return FakeResponse(payload=solr_page([solr_doc(T1)]))

    dead = config.IndexNode("https://dead.example/search")
    docs = search.search_all(["CanESM5"], ["ssp119"], ["od550aer", "tas"], [dead, NODE], get, log=lambda s: None)
    tables = {p["variable_id"]: p["table_id"] for _, p in seen}
    assert tables == {"od550aer": "AERmon", "tas": "Amon"}
    assert len(docs) == 2


def test_dedupe_merges_replicas_across_nodes() -> None:
    docs = [solr_doc(T1, node="esgf.ceda.ac.uk"), solr_doc(T1, node="esgf3.dkrz.de", file_version="1"),
            solr_doc(T1, node="esgf.ceda.ac.uk")]  # duplicate from a second index node
    rows = search.dedupe(docs)
    assert len(rows) == 1
    assert rows[0]["urls"].split() == ["https://esgf.ceda.ac.uk/thredds/fileServer/" + T1,
                                       "https://esgf3.dkrz.de/thredds/fileServer/" + T1]
    assert rows[0]["version"] == "20190429"
    assert rows[0]["table_id"] == "Amon"


def test_dedupe_prefers_grid_and_newest_version() -> None:
    old = solr_doc(T1, version="20190101")
    new = solr_doc(T1.replace("191101-201012", "191101-196012"), version="20200101", node="n2")
    other_grid = solr_doc(T1.replace("_gn_", "_gr_"), version="20250101", grid="gr")
    rows = search.dedupe([old, new, other_grid])
    assert [r["title"] for r in rows] == [T1.replace("191101-201012", "191101-196012")]
    assert rows[0]["grid_label"] == "gn" and rows[0]["version"] == "20200101"


def test_dedupe_keeps_only_replicas_with_the_majority_checksum() -> None:
    docs = [solr_doc(T1, node="a", checksum="good"), solr_doc(T1, node="b", checksum="good"),
            solr_doc(T1, node="c", checksum="bad")]
    (row,) = search.dedupe(docs)
    assert row["checksum"] == "good"
    assert "https://c/" not in row["urls"]


def test_dedupe_separates_tables() -> None:
    a = solr_doc(T1)
    b = solr_doc(T1.replace("Amon", "Lmon"), table="Lmon")
    assert len(search.dedupe([a, b])) == 2


def _row(exp: str, member: str, title: str, var: str = "od550aer", model: str = "CanESM5") -> dict[str, Any]:
    return {"source_id": model, "experiment_id": exp, "variant_label": member, "variable_id": var, "title": title}


def test_overshoot_fill_keeps_ssp585_gap_files_of_overshoot_members_only() -> None:
    rows = [_row("ssp534-over", "r1i1p1f1", "od550aer_AERmon_CanESM5_ssp534-over_r1i1p1f1_gn_204001-210012.nc")]
    fill = [
        _row("ssp585", "r1i1p1f1", "od550aer_AERmon_CanESM5_ssp585_r1i1p1f1_gn_201501-210012.nc"),
        _row("ssp585", "r2i1p1f1", "od550aer_AERmon_CanESM5_ssp585_r2i1p1f1_gn_201501-210012.nc"),
    ]
    assert search.overshoot_fill_rows(rows, fill) == [fill[0]]
    assert search.late_overshoot_models(rows) == ["CanESM5"]


def test_overshoot_fill_selects_files_that_overlap_the_gap() -> None:
    rows = [_row("ssp534-over", "r1i1p1f1", "od550aer_AERmon_M_ssp534-over_r1i1p1f1_gn_204001-204912.nc",
                 model="M")]
    fill = [_row("ssp585", "r1i1p1f1", f"od550aer_AERmon_M_ssp585_r1i1p1f1_gn_{a}01-{b}12.nc", model="M")
            for a, b in [(2015, 2024), (2025, 2039), (2040, 2049)]]
    assert search.overshoot_fill_rows(rows, fill) == fill[:2]


def test_overshoot_fill_is_empty_when_overshoot_starts_in_2015() -> None:
    rows = [_row("ssp534-over", "r1i1p1f1", "od550aer_AERmon_M_ssp534-over_r1i1p1f1_gn_201501-210012.nc",
                 model="M")]
    fill = [_row("ssp585", "r1i1p1f1", "od550aer_AERmon_M_ssp585_r1i1p1f1_gn_201501-210012.nc", model="M")]
    assert search.overshoot_fill_rows(rows, fill) == []
    assert search.late_overshoot_models(rows) == []


def test_availability_counts_members_per_variant_and_lists_gaps() -> None:
    rows = [_row("1pctCO2", m, f"t{m}", var="tas") for m in ("r1i1p1f1", "r2i1p1f1", "r1i1p2f1")]
    rows.append(_row("1pctCO2", "r1i1p1f1", "second file", var="tas"))
    table = search.availability(rows, ["CanESM5"], ["1pctCO2", "piControl"], ["tas"])
    assert table[0] == {"model": "CanESM5", "experiment": "1pctCO2", "variable": "tas", "members": 3,
                        "per_variant": "i1p1f1:2 i1p2f1:1"}
    assert table[1]["members"] == 0
    md = search.availability_markdown(table)
    assert "| CanESM5 | piControl | tas | 0 | — |" in md


def test_manifest_round_trip(tmp_path: Path) -> None:
    rows = search.dedupe([solr_doc(T1)])
    path = search.manifest_path(DataRoots.under(tmp_path), "t")
    search.write_manifest(path, rows)
    back = search.read_manifest(path)
    assert back[0]["title"] == T1 and back[0]["size"] == "100" and back[0]["table_id"] == "Amon"
    assert list(back[0]) == search.MANIFEST_FIELDS


def test_drop_excluded_removes_listed_runs() -> None:
    rows = [_row("historical", "r1i2000p1f1", "a", model="MPI-ESM1-2-LR"),
            _row("historical", "r1i1p1f1", "b", model="MPI-ESM1-2-LR")]
    assert search.drop_excluded(rows) == [rows[1]]


def test_overshoot_fill_uses_other_forcing_index_when_label_is_missing() -> None:
    """Regression: ACCESS-ESM1-5 ssp534-over r10i1p1f2 branches from ssp585 r10i1p1f1 and got no fill."""
    over = [_row("ssp534-over", m, f"od550aer_AERmon_A_ssp534-over_{m}_gn_204101-210012.nc", model="A")
            for m in ("r1i1p1f1", "r10i1p1f2")]
    fill = [_row("ssp585", m, f"od550aer_AERmon_A_ssp585_{m}_gn_201501-210012.nc", model="A")
            for m in ("r1i1p1f1", "r10i1p1f1", "r11i1p1f1")]
    assert [r["variant_label"] for r in search.overshoot_fill_rows(over, fill)] == ["r1i1p1f1", "r10i1p1f1"]


def test_overshoot_fill_prefers_exact_label() -> None:
    over = [_row("ssp534-over", "r1i1p1f2", "od550aer_AERmon_A_ssp534-over_r1i1p1f2_gn_204101-210012.nc",
                 model="A")]
    fill = [_row("ssp585", m, f"od550aer_AERmon_A_ssp585_{m}_gn_201501-210012.nc", model="A")
            for m in ("r1i1p1f1", "r1i1p1f2")]
    assert [r["variant_label"] for r in search.overshoot_fill_rows(over, fill)] == ["r1i1p1f2"]
