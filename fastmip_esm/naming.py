"""File names and folder layout of the raw and processed data."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

# {var}_{table}_{model}_{exp}_{member}_{grid}[_{start}-{end}].nc
CMIP_NAME_RE = re.compile(
    r"^(?P<variable>[^_]+)_(?P<table>[^_]+)_(?P<model>[^_]+)_(?P<experiment>[^_]+)_"
    r"(?P<member>r\d+i\d+p\d+f\d+)_(?P<grid>g[^_]+)"
    r"(?:_(?P<start>\d{4,})-(?P<end>\d{4,}))?\.nc$"
)
MEMBER_RE = re.compile(r"^(?P<realization>r\d+)(?P<variant>i\d+p(?P<physics>\d+)f\d+)$")


@dataclass(frozen=True)
class CmipName:
    """The facets of one CMIP6 file name."""

    variable: str
    table: str
    model: str
    experiment: str
    member: str
    grid: str
    start: str | None
    end: str | None

    @property
    def start_year(self) -> int | None:
        """Return the first year of the time range, if the name has one."""
        return int(self.start[:4]) if self.start else None

    @property
    def end_year(self) -> int | None:
        """Return the last year of the time range, if the name has one."""
        return int(self.end[:4]) if self.end else None


def parse_cmip_name(name: str) -> CmipName | None:
    """Return the facets of a CMIP6 file name, or None if the name does not match."""
    match = CMIP_NAME_RE.match(name)
    return CmipName(**match.groupdict()) if match else None


def split_member(member: str) -> tuple[str, str]:
    """Split r1i1p2f1 into ("r1", "i1p2f1")."""
    match = MEMBER_RE.match(member)
    if match is None:
        raise ValueError(f"Not a CMIP6 member label: {member!r}")
    return match["realization"], match["variant"]


def physics_of(label: str) -> str:
    """Return the physics index ("p2") of a member (r1i1p2f1) or variant (i1p2f1) label."""
    match = re.search(r"p(\d+)", label)
    if match is None:
        raise ValueError(f"No physics index in {label!r}")
    return f"p{match[1]}"


def raw_dir(root: Path, model: str, experiment: str, member: str, variable: str) -> Path:
    """Return raw/{model}/{exp}/{member}/{var}/ inside the data root."""
    return root / "raw" / model / experiment / member / variable


def merged_native_path(root: Path, model: str, experiment: str, member: str, variable: str) -> Path:
    """Return the merged monthly native file, next to its source files."""
    name = f"{variable}_mon_{model}_{experiment}_{member}_native.nc"
    return raw_dir(root, model, experiment, member, variable) / "merged" / name


def manifest_dir(root: Path) -> Path:
    """Return the folder for manifests, availability tables and failure lists."""
    return root / "raw" / "manifests"


def processed_path(
    root: Path,
    variable: str,
    freq: str,
    spatial: str,
    model: str,
    experiment: str,
    label: str,
    kind: str,
    anomaly: bool = False,
) -> Path:
    """Return a processed file path in the local convention.

    label is a member (r1i1p1f1) for kind "member" and a variant (i1p1f1)
    for kind "ensmean". Anomalies go to processed/ESM_anom.
    """
    tree = "ESM_anom" if anomaly else "ESM"
    tag = f"{kind}_anom" if anomaly else kind
    name = f"{variable}_{freq}_{model}_{experiment}_{label}_{tag}_{spatial}.nc"
    return root / "processed" / tree / model / variable / freq / spatial / experiment / name


def runs_table_path(root: Path) -> Path:
    """Return the branch table written by `inspect`."""
    return root / "processed" / "runs.csv"


def validation_dir(root: Path) -> Path:
    """Return the folder for `validate` results."""
    return root / "processed" / "validation"


def raw_files(root: Path) -> dict[tuple[str, str, str, str], list[Path]]:
    """Return {(model, exp, member, var): [files]} for every CMIP-named file in the raw tree.

    A file counts only if its name matches its folder, so merged files,
    partial downloads and manifests never enter. Files from outside ESGF
    (for example flat10MIP) enter the same way.
    """
    runs: dict[tuple[str, str, str, str], list[Path]] = {}
    for f in sorted((root / "raw").glob("*/*/*/*/*.nc")):
        model, exp, member, var = f.parts[-5:-1]
        name = parse_cmip_name(f.name)
        if name is None or (name.model, name.experiment, name.member, name.variable) != (model, exp, member, var):
            continue
        runs.setdefault((model, exp, member, var), []).append(f)
    return runs
