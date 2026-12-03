"""Step 2: parallel, resumable, checksum-verified download of a manifest."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .config import DataRoots
from .naming import manifest_dir, raw_dir

Row = dict[str, Any]


def raw_path(roots: DataRoots, row: Row) -> Path:
    """Return {model}/{exp}/{member}/{var}/{title} below the raw root for a manifest row.

    A row with a `dest` value (a path relative to the raw root, used for files from
    outside ESGF that need an import step) goes there instead.
    """
    if row.get("dest"):
        return roots.raw / row["dest"]
    return raw_dir(roots, row["source_id"], row["experiment_id"], row["variant_label"],
                   row["variable_id"]) / row["title"]


def part_path(dest: Path) -> Path:
    """Return the partial-download path of a destination file."""
    return dest.with_suffix(dest.suffix + ".part")


def verify(path: Path, row: Row) -> bool:
    """Check the size and, if the manifest has one, the checksum of a file."""
    size = int(row["size"] or 0)
    if size and path.stat().st_size != size:
        return False
    ctype = (row["checksum_type"] or "").lower()
    if not row["checksum"] or ctype not in hashlib.algorithms_available:
        return True
    h = hashlib.new(ctype)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest() == row["checksum"].lower()


def remaining_bytes(roots: DataRoots, row: Row) -> int:
    """Return the bytes still to fetch for one row, from file sizes only (no checksum)."""
    size = int(row["size"] or 0)
    dest = raw_path(roots, row)
    if dest.exists() and (not size or dest.stat().st_size == size):
        return 0
    part = part_path(dest)
    done = part.stat().st_size if part.exists() else 0
    return max(size - done, 0) if done <= size else size


def fetch(row: Row, roots: DataRoots, get: Callable[..., Any] | None = None) -> str:
    """Download one file, resuming a partial file and falling back to the next replica.

    Return "cached", "ok" or "FAILED <reason>". A partial file stays on
    disk after a network error, so the next replica or run resumes it.
    """
    if get is None:
        import requests
        get = requests.get

    dest = raw_path(roots, row)
    if dest.exists() and verify(dest, row):
        return "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = part_path(dest)
    size = int(row["size"] or 0)
    last = "no HTTPServer URL"
    for url in row["urls"].split():
        try:
            offset = part.stat().st_size if part.exists() else 0
            if size and offset > size:
                part.unlink()
                offset = 0
            if not (size and offset == size):
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                with get(url, headers=headers, stream=True, timeout=(30, 300)) as r:
                    if r.status_code == 416 and not part.exists():
                        last = f"{url}: HTTP 416 without a partial file"
                        continue
                    if r.status_code != 416:  # 416 with a partial file: already complete
                        r.raise_for_status()
                        mode = "ab" if r.status_code == 206 and offset else "wb"
                        with open(part, mode) as f:
                            for chunk in r.iter_content(1 << 20):
                                f.write(chunk)
            if verify(part, row):
                part.replace(dest)
                return "ok"
            part.unlink()
            last = f"checksum or size mismatch from {url}"
        except Exception as e:
            last = f"{url}: {e}"
    return f"FAILED {last}"


def download_all(
    rows: Sequence[Row],
    roots: DataRoots,
    jobs: int,
    failed_path: Path,
    get: Callable[..., Any] | None = None,
    log: Callable[[str], None] = print,
) -> list[tuple[str, str]]:
    """Fetch every row in parallel; write failures to failed_path and return them."""
    failed: list[tuple[str, str]] = []
    with ThreadPoolExecutor(jobs) as pool:
        futures = {pool.submit(fetch, r, roots, get): r for r in rows}
        for i, fut in enumerate(as_completed(futures), 1):
            status = fut.result()
            row = futures[fut]
            if status.startswith("FAILED"):
                failed.append((row["title"], status))
            log(f"[{i}/{len(rows)}] {status:8.8s} {row['title']}")
    if failed:
        failed_path.parent.mkdir(parents=True, exist_ok=True)
        with open(failed_path, "w") as f:
            for title, status in failed:
                f.write(f"{title}\t{status}\n")
        log(f"\n{len(failed)} failures -> {failed_path}; rerun to retry")
    elif failed_path.exists():
        failed_path.unlink()
    return failed


def failed_path_for(roots: DataRoots, tag: str) -> Path:
    """Return the failure list of one manifest tag."""
    return manifest_dir(roots) / f"failed_{tag}.txt"
