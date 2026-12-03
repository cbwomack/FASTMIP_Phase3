"""Download: size and checksum checks, resume, replica fallback, failure reporting."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from conftest import FakeServer
from fastmip.esm import download
from fastmip.esm.config import DataRoots

BODY = bytes(range(256)) * 40  # 10240 bytes
TITLE = "tas_Amon_CanESM5_1pctCO2_r1i1p2f1_gn_185001-200012.nc"


def row(urls: list[str], body: bytes = BODY, checksum: str | None = None, size: int | None = None,
        ctype: str = "SHA256") -> dict[str, Any]:
    """Return a manifest row as read back from CSV (all strings)."""
    return {"source_id": "CanESM5", "experiment_id": "1pctCO2", "variant_label": "r1i1p2f1",
            "variable_id": "tas", "title": TITLE,
            "size": str(len(body) if size is None else size),
            "checksum": hashlib.sha256(body).hexdigest() if checksum is None else checksum,
            "checksum_type": ctype, "urls": " ".join(urls)}


def test_raw_path_layout(tmp_path: Path) -> None:
    assert download.raw_path(DataRoots.under(tmp_path), row([])) == tmp_path / "raw/CanESM5/1pctCO2/r1i1p2f1/tas" / TITLE


def test_verify_checks_size_then_checksum(tmp_path: Path) -> None:
    f = tmp_path / "f"
    f.write_bytes(BODY)
    assert download.verify(f, row([]))
    assert not download.verify(f, row([], size=len(BODY) + 1))
    assert not download.verify(f, row([], checksum="0" * 64))
    assert download.verify(f, row([], checksum=hashlib.sha256(BODY).hexdigest().upper()))
    assert download.verify(f, row([], checksum=""))            # no checksum: size only
    assert download.verify(f, row([], checksum="x", ctype="UNKNOWN"))  # unknown type: size only


def test_fetch_downloads_and_then_uses_cache(tmp_path: Path) -> None:
    server = FakeServer({"u1": BODY})
    r = row(["u1"])
    assert download.fetch(r, DataRoots.under(tmp_path), server) == "ok"
    assert download.raw_path(DataRoots.under(tmp_path), r).read_bytes() == BODY
    assert download.fetch(r, DataRoots.under(tmp_path), server) == "cached"
    assert len(server.calls) == 1


def test_fetch_resumes_partial_file(tmp_path: Path) -> None:
    r = row(["u1"])
    dest = download.raw_path(DataRoots.under(tmp_path), r)
    dest.parent.mkdir(parents=True)
    download.part_path(dest).write_bytes(BODY[:4000])
    server = FakeServer({"u1": BODY})
    assert download.fetch(r, DataRoots.under(tmp_path), server) == "ok"
    assert server.calls[0][1] == {"Range": "bytes=4000-"}
    assert dest.read_bytes() == BODY
    assert not download.part_path(dest).exists()


def test_fetch_restarts_when_server_ignores_range(tmp_path: Path) -> None:
    r = row(["u1"])
    dest = download.raw_path(DataRoots.under(tmp_path), r)
    dest.parent.mkdir(parents=True)
    download.part_path(dest).write_bytes(BODY[:4000])
    assert download.fetch(r, DataRoots.under(tmp_path), FakeServer({"u1": BODY}, honour_range=False)) == "ok"
    assert dest.read_bytes() == BODY


def test_fetch_complete_partial_needs_no_request(tmp_path: Path) -> None:
    r = row(["u1"])
    dest = download.raw_path(DataRoots.under(tmp_path), r)
    dest.parent.mkdir(parents=True)
    download.part_path(dest).write_bytes(BODY)
    server = FakeServer({"u1": BODY})
    assert download.fetch(r, DataRoots.under(tmp_path), server) == "ok"
    assert server.calls == []


def test_fetch_416_with_complete_partial_and_unknown_size(tmp_path: Path) -> None:
    r = row(["u1"], size=0)
    dest = download.raw_path(DataRoots.under(tmp_path), r)
    dest.parent.mkdir(parents=True)
    download.part_path(dest).write_bytes(BODY)
    assert download.fetch(r, DataRoots.under(tmp_path), FakeServer({"u1": BODY})) == "ok"
    assert dest.read_bytes() == BODY


def test_fetch_416_without_partial_falls_back(tmp_path: Path) -> None:
    """HTTP 416 without a partial file moves on to the next replica."""
    server = FakeServer({"u2": BODY}, status={"u1": 416})
    assert download.fetch(row(["u1", "u2"]), DataRoots.under(tmp_path), server) == "ok"


def test_fetch_falls_back_to_next_replica_and_resumes(tmp_path: Path) -> None:
    server = FakeServer({"u1": BODY, "u2": BODY}, broken={"u1": 3000})
    r = row(["u1", "u2"])
    assert download.fetch(r, DataRoots.under(tmp_path), server) == "ok"
    assert [c[0] for c in server.calls] == ["u1", "u2"]
    assert server.calls[1][1] == {"Range": "bytes=3000-"}
    assert download.raw_path(DataRoots.under(tmp_path), r).read_bytes() == BODY


def test_fetch_discards_corrupt_replica(tmp_path: Path) -> None:
    corrupt = BODY[:-1] + b"\x00"
    server = FakeServer({"u1": corrupt, "u2": BODY})
    assert download.fetch(row(["u1", "u2"]), DataRoots.under(tmp_path), server) == "ok"


def test_fetch_reports_failure(tmp_path: Path) -> None:
    status = download.fetch(row(["u1"]), DataRoots.under(tmp_path), FakeServer({}))
    assert status.startswith("FAILED") and "u1" in status
    assert download.fetch(row([]), DataRoots.under(tmp_path), FakeServer({})) == "FAILED no HTTPServer URL"


def test_download_all_writes_and_clears_failure_list(tmp_path: Path) -> None:
    failed = tmp_path / "raw/manifests/failed_t.txt"
    good, bad = row(["u1"]), dict(row(["nowhere"]), title=TITLE.replace("r1i1p2f1", "r2i1p2f1"))
    out = download.download_all([good, bad], DataRoots.under(tmp_path), 2, failed, FakeServer({"u1": BODY}), log=lambda s: None)
    assert [t for t, _ in out] == [bad["title"]]
    assert bad["title"] in failed.read_text()
    assert download.download_all([good], DataRoots.under(tmp_path), 1, failed, FakeServer({"u1": BODY}), log=lambda s: None) == []
    assert not failed.exists()


def test_remaining_bytes(tmp_path: Path) -> None:
    r = row(["u1"])
    assert download.remaining_bytes(DataRoots.under(tmp_path), r) == len(BODY)
    dest = download.raw_path(DataRoots.under(tmp_path), r)
    dest.parent.mkdir(parents=True)
    download.part_path(dest).write_bytes(BODY[:1000])
    assert download.remaining_bytes(DataRoots.under(tmp_path), r) == len(BODY) - 1000
    dest.write_bytes(BODY)
    assert download.remaining_bytes(DataRoots.under(tmp_path), r) == 0
