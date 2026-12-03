"""Step 1: query ESGF and write a manifest with one row per file."""

from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from . import config
from .config import DataRoots
from .naming import manifest_dir, parse_cmip_name, split_member

MANIFEST_FIELDS: list[str] = [
    "source_id", "experiment_id", "variant_label", "variable_id", "table_id",
    "grid_label", "version", "title", "size", "checksum", "checksum_type", "urls",
    "dest",  # empty for ESGF files; a path relative to raw/ for staged files (flat10)
]
SEARCH_FIELDS = ("instance_id,dataset_id,title,url,checksum,checksum_type,size,"
                 "source_id,experiment_id,variant_label,variable_id,table_id,"
                 "grid_label,version,data_node")
PAGE_SIZE = 500
_VERSION_RE = re.compile(r"\.v(\d{8})(?=[.|]|$)")

Doc = dict[str, Any]
Row = dict[str, Any]


def first(value: Any) -> Any:
    """Return the first element of a Solr list field, or the value itself."""
    if isinstance(value, list):
        return value[0] if value else ""
    return value


def http_urls(url_field: Iterable[str] | None) -> list[str]:
    """Pick the HTTPServer entries from an ESGF 'url|mime|service' list."""
    out = []
    for entry in url_field or []:
        parts = entry.split("|")
        if len(parts) == 3 and parts[2] == "HTTPServer":
            out.append(parts[0])
    return out


def dataset_version(doc: Doc) -> int:
    """Return the dataset version (20190429) of a file record.

    The file-level `version` field differs between replicas of one file
    (DKRZ reports "1", CEDA "20190429"), so the dataset id comes first.
    """
    for key in ("dataset_id", "instance_id"):
        match = _VERSION_RE.search(str(first(doc.get(key, ""))))
        if match:
            return int(match[1])
    version = str(first(doc.get("version", ""))).lstrip("v")
    return int(version) if len(version) == 8 and version.isdigit() else 0


def esgf_search(node: config.IndexNode, get: Callable[..., Any] | None = None, **facets: str) -> list[Doc]:
    """Return every file record for the facets from one index node, over all pages."""
    if get is None:
        import requests
        get = requests.get

    params: dict[str, Any] = {
        "project": "CMIP6", "type": "File", "latest": "true",
        "distrib": "true", "format": "application/solr+json",
        "limit": PAGE_SIZE, "offset": 0,
    }
    if node.supports_fields:
        params["fields"] = SEARCH_FIELDS
    params.update(facets)
    docs: list[Doc] = []
    while True:
        r = get(node.url, params=dict(params), timeout=node.timeout)
        r.raise_for_status()
        resp = r.json()["response"]
        page = resp["docs"]
        docs.extend(page)
        params["offset"] += params["limit"]
        # An empty page ends the loop even if numFound is inconsistent across shards.
        if not page or params["offset"] >= int(resp["numFound"]):
            return docs


def dedupe(docs: Iterable[Doc], grid_preference: Sequence[str] = config.GRID_PREFERENCE) -> list[Row]:
    """Keep one record per file: preferred grid, newest version, all replicas.

    Replicas of one file that disagree on the checksum are split; the
    checksum that most replicas report wins, and only its URLs are kept.
    """
    grouped: dict[tuple[str, ...], list[Doc]] = defaultdict(list)
    for d in docs:
        key = (first(d["source_id"]), first(d["experiment_id"]), first(d["variant_label"]),
               first(d["variable_id"]), first(d.get("table_id", "")))
        grouped[key].append(d)

    rows = []
    for key, group in grouped.items():
        grids = {first(d.get("grid_label", "")) for d in group}
        grid = next((g for g in grid_preference if g in grids), sorted(grids)[0])
        group = [d for d in group if first(d.get("grid_label", "")) == grid]
        newest = max(dataset_version(d) for d in group)
        group = [d for d in group if dataset_version(d) == newest]

        by_title: dict[str, list[Doc]] = defaultdict(list)
        for d in group:
            by_title[first(d["title"])].append(d)
        for title, replicas in by_title.items():
            by_checksum: dict[str, list[Doc]] = defaultdict(list)
            for d in replicas:
                by_checksum[str(first(d.get("checksum", "")))].append(d)
            checksum = max(by_checksum, key=lambda c: (len(by_checksum[c]), c != ""))
            agreeing = by_checksum[checksum]
            urls: list[str] = []
            for d in agreeing:
                for u in http_urls(d.get("url")):
                    if u not in urls:
                        urls.append(u)
            ref = agreeing[0]
            rows.append({
                "source_id": key[0], "experiment_id": key[1],
                "variant_label": key[2], "variable_id": key[3], "table_id": key[4],
                "grid_label": grid, "version": str(newest), "title": title,
                "size": int(first(ref.get("size", 0)) or 0),
                "checksum": checksum,
                "checksum_type": first(ref.get("checksum_type", "")),
                "urls": " ".join(urls),
            })
    return sort_rows(rows)


def drop_excluded(rows: Iterable[Row]) -> list[Row]:
    """Remove the rows of runs in config.EXCLUDED_RUNS."""
    return [r for r in rows if not config.is_excluded(r["source_id"], r["experiment_id"], r["variant_label"])]


def sort_rows(rows: Iterable[Row]) -> list[Row]:
    """Sort manifest rows by run and file name."""
    return sorted(rows, key=lambda r: (r["source_id"], r["experiment_id"], r["variant_label"],
                                       r["variable_id"], r["title"]))


def search_all(
    models: Sequence[str],
    experiments: Sequence[str],
    variables: Sequence[str],
    nodes: Sequence[config.IndexNode] = config.INDEX_NODES,
    get: Callable[..., Any] | None = None,
    log: Callable[[str], None] = print,
) -> list[Doc]:
    """Query every node for every (model, experiment, variable) and return all raw records."""
    docs: list[Doc] = []
    for model in models:
        for exp in experiments:
            for var in variables:
                found: set[str] = set()
                for node in nodes:
                    try:
                        hits = esgf_search(node, get, source_id=model, experiment_id=exp,
                                           variable_id=var, table_id=config.TABLES[var])
                    except Exception as e:  # node down or API change
                        print(f"  ! {node.url}: {e}", file=sys.stderr)
                        continue
                    docs.extend(hits)
                    found.update(first(h.get("title", "")) for h in hits)
                log(f"{model:15s} {exp:24s} {var:9s} {len(found):5d} files")
    return docs


def overshoot_starts(rows: Iterable[Row]) -> dict[tuple[str, str, str], int]:
    """Return the first year of ssp534-over per (model, member, variable), from the file names."""
    starts: dict[tuple[str, str, str], int] = {}
    for r in rows:
        if r["experiment_id"] != config.OVERSHOOT:
            continue
        name = parse_cmip_name(r["title"])
        if name is None or name.start_year is None:
            continue
        key = (r["source_id"], r["variant_label"], r["variable_id"])
        starts[key] = min(starts.get(key, name.start_year), name.start_year)
    return starts


def late_overshoot_models(rows: Iterable[Row], years: tuple[int, int] = config.OVERSHOOT_FILL_YEARS) -> list[str]:
    """Return the models with an ssp534-over run that starts after years[0] (typically in 2040)."""
    return sorted({model for (model, _m, _v), start in overshoot_starts(rows).items() if start > years[0]})


def _without_forcing(member: str) -> str:
    """Return r10i1p1 for r10i1p1f2."""
    return re.sub(r"f\d+$", "", member)


def overshoot_fill_rows(rows: Sequence[Row], fill_rows: Sequence[Row],
                        years: tuple[int, int] = config.OVERSHOOT_FILL_YEARS) -> list[Row]:
    """Return the fill-scenario files that cover `years` for members whose overshoot run starts late.

    A model's ssp534-over that starts after years[0] needs ssp585 for the
    gap. Only the members and variables that ran ssp534-over are kept, and
    only the files that overlap the gap. The fill member has the same label;
    if none exists, it has the same r, i and p with another forcing index
    (ACCESS-ESM1-5 ssp534-over r10i1p1f2 branches from ssp585 r10i1p1f1).
    """
    starts = overshoot_starts(rows)
    exact = {(r["source_id"], r["variant_label"], r["variable_id"]) for r in fill_rows}
    same_rip: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for model, member, var in exact:
        same_rip[(model, _without_forcing(member), var)].add(member)

    # (model, fill member, variable) -> first overshoot year it must fill up to.
    wanted: dict[tuple[str, str, str], int] = {}
    for (model, member, var), start in starts.items():
        if (model, member, var) in exact:
            targets = {member}
        else:
            targets = same_rip.get((model, _without_forcing(member), var), set())
        for target in targets:
            key = (model, target, var)
            wanted[key] = min(wanted.get(key, start), start)

    kept = []
    for r in fill_rows:
        start = wanted.get((r["source_id"], r["variant_label"], r["variable_id"]))
        if start is None or start <= years[0]:
            continue
        name = parse_cmip_name(r["title"])
        if name is None or name.start_year is None or name.end_year is None:
            continue
        if name.start_year <= min(years[1], start - 1) and name.end_year >= years[0]:
            kept.append(r)
    return kept


def availability(rows: Iterable[Row], models: Sequence[str], experiments: Sequence[str],
                 variables: Sequence[str]) -> list[dict[str, Any]]:
    """Return one row per model x experiment x variable with member counts per variant."""
    members: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for r in rows:
        members[(r["source_id"], r["experiment_id"], r["variable_id"])].add(r["variant_label"])
    out = []
    for model in models:
        for exp in experiments:
            for var in variables:
                labels = members.get((model, exp, var), set())
                per_variant: dict[str, int] = defaultdict(int)
                for m in labels:
                    per_variant[split_member(m)[1]] += 1
                out.append({
                    "model": model, "experiment": exp, "variable": var, "members": len(labels),
                    "per_variant": " ".join(f"{v}:{n}" for v, n in sorted(per_variant.items())),
                })
    return out


def availability_markdown(table: Sequence[dict[str, Any]]) -> str:
    """Format an availability table as Markdown."""
    lines = ["| Model | Experiment | Variable | Members | Per variant |", "|---|---|---|---|---|"]
    for t in table:
        lines.append(f"| {t['model']} | {t['experiment']} | {t['variable']} | {t['members']} | "
                     f"{t['per_variant'] or '—'} |")
    return "\n".join(lines)


def manifest_path(roots: DataRoots, tag: str) -> Path:
    """Return the manifest file of one search tag."""
    return manifest_dir(roots) / f"manifest_{tag}.csv"


def write_manifest(path: Path, rows: Sequence[Row]) -> None:
    """Write manifest rows to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, restval="")
        w.writeheader()
        w.writerows(rows)


def read_manifest(path: Path) -> list[Row]:
    """Read manifest rows from a CSV file."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_availability(path: Path, table: Sequence[dict[str, Any]]) -> None:
    """Write an availability table to a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "experiment", "variable", "members", "per_variant"])
        w.writeheader()
        w.writerows(table)
