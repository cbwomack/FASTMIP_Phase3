"""Step 5 (`inspect`): branch metadata and physics-variant pairing of each run."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from . import config
from .config import DataRoots
from .naming import physics_of, processed_path, raw_files, split_member

BRANCH_ATTRS: tuple[str, ...] = (
    "parent_experiment_id", "parent_variant_label", "parent_time_units",
    "branch_time_in_parent", "branch_time_in_child", "branch_method",
)
RUN_FIELDS: list[str] = ["model", "experiment", "member", "variables", *BRANCH_ATTRS, "note"]
BRANCH_PREFIX = "esm-1pct-brch-"
BRANCH_PARENT = "1pctCO2"
BRANCH_PARENTS: tuple[str, ...] = (BRANCH_PARENT, "esm-1pctCO2")


def _plain(value: Any) -> str:
    """Return a netCDF attribute value as a plain string (numpy scalars and arrays included)."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list):
        value = value[0] if len(value) == 1 else " ".join(map(str, value))
    return str(value)


def read_branch_attrs(path: Path) -> dict[str, str]:
    """Return the branch attributes of one netCDF file; a missing attribute gives ""."""
    import netCDF4

    with netCDF4.Dataset(path) as nc:
        return {a: _plain(getattr(nc, a)) if a in nc.ncattrs() else "" for a in BRANCH_ATTRS}


def branch_attrs_note(path: Path, experiment: str) -> str:
    """Return why the branch attributes of a raw file cannot be trusted, or "" if they can.

    Two known cases (flat10-MIP archive, 2026-09-30): the file's experiment_id
    names another experiment (ACCESS-ESM1-5 flat10 files copy a template), or
    the time axis was shifted after publication (MPI-ESM1-2-LR: cdo
    -shifttime), so the branch times refer to another time axis.
    """
    import netCDF4

    with netCDF4.Dataset(path) as nc:
        file_exp = str(getattr(nc, "experiment_id", ""))
        history = str(getattr(nc, "history", ""))
    if file_exp and file_exp.replace("_", "-") != experiment:
        return f"branch attributes omitted: the source file names experiment_id={file_exp}, not {experiment}"
    if "shifttime" in history:
        return "branch attributes omitted: the time axis was shifted after publication (cdo -shifttime in history)"
    return ""


def raw_runs(roots: DataRoots) -> dict[tuple[str, str, str], dict[str, list[Path]]]:
    """Return {(model, exp, member): {var: [files]}} for every CMIP-named raw file."""
    runs: dict[tuple[str, str, str], dict[str, list[Path]]] = {}
    for (model, exp, member, var), files in raw_files(roots).items():
        runs.setdefault((model, exp, member), {})[var] = files
    return runs


def inspect_runs(roots: DataRoots) -> list[dict[str, str]]:
    """Return one row per raw run with its branch attributes, read from its first file."""
    rows = []
    for (model, exp, member), per_var in sorted(raw_runs(roots).items()):
        first_file = sorted(f for files in per_var.values() for f in files)[0]
        row = {"model": model, "experiment": exp, "member": member,
               "variables": " ".join(sorted(per_var))}
        row.update(read_branch_attrs(first_file))
        row["note"] = branch_attrs_note(first_file, exp)
        rows.append(row)
    return rows


def processed_labels(roots: DataRoots, model: str, experiment: str) -> set[str]:
    """Return the member and variant labels that exist for one run in processed/ESM (any variable)."""
    labels: set[str] = set()
    model_dir = roots.processed / "ESM" / model
    for var_dir in model_dir.glob("*"):
        directory = processed_path(roots, var_dir.name, "ann", "g025", model, experiment, "x", "member").parent
        for path in directory.glob("*.nc"):
            labels.add(path.name.split("_")[4])
    return labels


def check_physics(rows: Sequence[Mapping[str, str]],
                  extra_labels: Mapping[tuple[str, str], Iterable[str]] | None = None) -> list[str]:
    """Return the physics-variant and parent issues of runs, their parents and control runs.

    Every run with a parent_variant_label must share its physics index.
    Each esm-1pct-brch-* member also needs its named parent run (1pctCO2 or
    esm-1pctCO2), a 1pctCO2 run, a piControl and an esm-piControl of the same
    physics index. extra_labels adds labels (members or variants) that exist
    elsewhere, for example in processed/ESM, keyed by (model, experiment).
    """
    have: dict[tuple[str, str], set[str]] = {}
    for r in rows:
        have.setdefault((r["model"], r["experiment"]), set()).add(r["member"])
    for key, labels in (extra_labels or {}).items():
        have.setdefault(key, set()).update(labels)

    def physics_available(model: str, exp: str) -> set[str]:
        return {physics_of(label) for label in have.get((model, exp), set())}

    issues = []
    for r in rows:
        model, exp, member = r["model"], r["experiment"], r["member"]
        p = physics_of(member)
        parent_exp, parent_member = r.get("parent_experiment_id", ""), r.get("parent_variant_label", "")
        if parent_member and physics_of(parent_member) != p:
            issues.append(f"{model} {exp} {member}: parent_variant_label {parent_member} has another physics index")
        if not exp.startswith(BRANCH_PREFIX):
            continue
        if parent_exp and parent_exp not in BRANCH_PARENTS:
            issues.append(f"{model} {exp} {member}: parent_experiment_id is {parent_exp}, "
                          f"not one of {', '.join(BRANCH_PARENTS)}")
        if parent_exp and parent_member:
            labels = have.get((model, parent_exp), set())
            if parent_member not in labels and split_member(parent_member)[1] not in labels:
                issues.append(f"{model} {exp} {member}: parent run {parent_exp} {parent_member} is not available")
        for needed in (BRANCH_PARENT, config.CONTROL, config.ESM_CONTROL):
            if p not in physics_available(model, needed):
                issues.append(f"{model} {exp} {member}: no {needed} run with physics {p}")
    return issues


def write_runs_table(path: Path, rows: Sequence[Mapping[str, str]]) -> None:
    """Write the branch table as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=RUN_FIELDS)
        w.writeheader()
        w.writerows(rows)


def branch_summary(members: Sequence[str], attrs: Sequence[Mapping[str, str]]) -> str:
    """Return one line per member with its parent and branch time, for ensemble-mean files."""
    return "; ".join(
        f"{m}: {a.get('parent_experiment_id', '')} {a.get('parent_variant_label', '')} "
        f"at {a.get('branch_time_in_parent', '')} {a.get('parent_time_units', '')}".strip()
        for m, a in zip(members, attrs)
    )

