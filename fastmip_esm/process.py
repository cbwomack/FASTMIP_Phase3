"""Step 4: merge, regrid to g025, and write monthly and annual files in the local convention.

Per run (model, experiment, member, variable):

1. `cdo mergetime` of the raw files (monthly native). The merged file is
   temporary; with keep_merged it stays in raw/.../merged/. The `processing`
   attribute of each member file records the exact commands to rebuild it;
2. remap to the g025 grid (temporary file);
3. monthly member files, g025 and AR6, in processed/ESM/.../mon/;
4. annual member files from complete years only, in processed/ESM/.../ann/.

After all runs: ensemble means per variant (not piControl), and for the
variables in config.ANOMALY_VARIABLES the anomaly files in processed/ESM_anom.
Branches never join their parents; each member file holds its branch
attributes instead.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

from . import config, ensemble
from .branches import branch_attrs_note, branch_summary, read_branch_attrs
from .cdo import cdo, cdo_version
from .naming import merged_native_path, parse_cmip_name, processed_path, raw_files

RunKey = tuple[str, str, str, str]  # (model, experiment, member, variable)
SPATIAL: tuple[str, ...] = ("g025", "AR6")


def year_ranges(years: Iterable[int]) -> str:
    """Turn years into a CDO selyear argument: 1850/1900,1905."""
    ys = sorted(set(years))
    if not ys:
        return ""
    parts, start, prev = [], ys[0], ys[0]
    for y in ys[1:]:
        if y == prev + 1:
            prev = y
            continue
        parts.append(f"{start}/{prev}" if start != prev else f"{start}")
        start = prev = y
    parts.append(f"{start}/{prev}" if start != prev else f"{start}")
    return ",".join(parts)


def complete_years(years_per_step: Iterable[int]) -> list[int]:
    """Return the years with 12 monthly steps."""
    counts = Counter(years_per_step)
    return sorted(y for y, n in counts.items() if n == 12)


def years_in(path: Path) -> list[int]:
    """Return the calendar year of every time step of a netCDF file."""
    import cftime
    import netCDF4

    with netCDF4.Dataset(path) as nc:
        t = nc.variables["time"]
        dates = cftime.num2date(t[:], t.units, getattr(t, "calendar", "standard"))
    return [d.year for d in dates]


def check_overlap(files: Sequence[Path]) -> None:
    """Raise ValueError if the time ranges in the file names overlap (mergetime would fail)."""
    spans = []
    for f in files:
        name = parse_cmip_name(f.name)
        if name is not None and name.start and name.end:
            spans.append((name.start, name.end, f.name))
    spans.sort()
    for (_, end_a, a), (start_b, _, b) in zip(spans, spans[1:]):
        # Compare equal-length date strings only (YYYYMM with YYYYMM).
        if len(end_a) == len(start_b) and start_b <= end_a:
            raise ValueError(f"Overlapping input files: {a} and {b}. Remove one of them.")


def discover(root: Path, models: Sequence[str] | None = None, experiments: Sequence[str] | None = None,
             variables: Sequence[str] | None = None) -> dict[RunKey, list[Path]]:
    """Return the raw runs to process, optionally filtered; runs in config.EXCLUDED_RUNS never enter."""
    return {k: v for k, v in raw_files(root).items()
            if not config.is_excluded(k[0], k[1], k[2])
            and (models is None or k[0] in models)
            and (experiments is None or k[1] in experiments)
            and (variables is None or k[3] in variables)}


def _outputs(root: Path, key: RunKey, freq: str) -> dict[str, Path]:
    model, exp, member, var = key
    return {s: processed_path(root, var, freq, s, model, exp, member, "member") for s in SPATIAL}


def made_here(path: Path) -> bool:
    """Return True if this pipeline wrote the file (its history names fastmip_esm)."""
    import netCDF4

    with netCDF4.Dataset(path) as nc:
        return "fastmip_esm" in str(getattr(nc, "history", ""))


def needs_write(paths: Iterable[Path], overwrite: bool) -> bool:
    """Return True if the outputs must be written.

    A file from another producer (for example the cmip6-ng ensemble means
    of MESMER_Overshoot) is never replaced, even with overwrite.
    """
    existing = [p for p in paths if p.exists()]
    if any(not made_here(p) for p in existing):
        return False
    return overwrite or len(existing) < len(list(paths))


def _nonempty(attrs: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in attrs.items() if v != ""}


MERGE_OPTIONS: tuple[str, ...] = ("-f", "nc4", "-z", "zip_4")


def processing_recipe(files: Sequence[Path], remap: str, annual: str, grid_source: str,
                      years: str | None, version: str) -> str:
    """Return the exact CDO commands that produce a member's merged, monthly and annual files."""
    steps = [
        f"{version}",
        f"merged: cdo -s -O {' '.join(MERGE_OPTIONS)} mergetime {' '.join(str(f) for f in files)} merged.nc",
        f"grid: cdo -s griddes {grid_source} > g025.txt",
        f"monthly: cdo -s -O -{remap},g025.txt merged.nc mon.nc",
    ]
    if years:
        steps.append(f"annual: cdo -s -O {annual} -selyear,{years} mon.nc ann.nc")
    return "; ".join(steps)


def process_run(
    root: Path,
    key: RunKey,
    files: Sequence[Path],
    grid: Path,
    remap: str = config.DEFAULT_REMAP,
    annual: str = config.DEFAULT_ANNUAL,
    overwrite: bool = False,
    regions: Any = None,
    regionmask_cache: str | None = None,
    keep_merged: bool = False,
    grid_source: str = "fastmip_esm.config.DEFAULT_G025",
) -> str:
    """Process one run and return a status line. Existing outputs stay unless overwrite."""
    if regionmask_cache is not None:
        import regionmask
        regionmask.set_options(cache_dir=regionmask_cache)
    model, exp, member, var = key
    files = sorted(files)
    check_overlap(files)

    mon_out, ann_out = _outputs(root, key, "mon"), _outputs(root, key, "ann")
    need_mon = needs_write(mon_out.values(), overwrite)
    need_ann = needs_write(ann_out.values(), overwrite)
    kept = merged_native_path(root, model, exp, member, var)
    need_kept = keep_merged and (overwrite or not kept.exists()
                                 or kept.stat().st_mtime < max(f.stat().st_mtime for f in files))
    if not (need_mon or need_ann or need_kept):
        return "cached"

    status = []
    with tempfile.TemporaryDirectory(prefix="fastmip_") as tmpdir:
        merged = Path(tmpdir) / kept.name
        cdo(*MERGE_OPTIONS, "mergetime", *map(str, files), str(merged))
        if need_kept:
            kept.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(merged, kept.with_suffix(".nc.tmp"))
            os.replace(kept.with_suffix(".nc.tmp"), kept)
            status.append("merged")
        if not (need_mon or need_ann):
            return "ok " + " ".join(status)

        keep = complete_years(years_in(merged))
        note = branch_attrs_note(files[0], exp)
        branch = {"branch_attributes_note": note} if note else _nonempty(read_branch_attrs(files[0]))
        recipe = processing_recipe(files, remap, annual, grid_source,
                                   year_ranges(keep) if keep else None, cdo_version())
        group = ensemble.Group(
            variable=var, model=model, scenario=exp, label=member, paths=(), members=(member,),
            per_member=True, archives=(config.ESGF_ARCHIVE,),
            source_archive=f"{config.ESGF_ARCHIVE}: {root / 'raw'}",
            source_files=tuple(str(f) for f in files),
            extra_attrs={**branch, "processing": recipe},
        )
        mon = Path(tmpdir) / f"{var}_mon_{model}_{exp}_{member}_g025.nc"
        cdo(f"-{remap},{grid}", str(merged), str(mon))
        if need_mon:
            ds, time_encoding = ensemble.monthly_member(replace(group, paths=(mon,)))
            ensemble.write(ds, mon_out["g025"], var, time_encoding)
            ensemble.write(ensemble.ar6_mean(ds, var, regions), mon_out["AR6"], var, time_encoding)
            status.append("mon")
        if need_ann:
            if not keep:
                return " ".join(status + ["no complete years"])
            ann = Path(tmpdir) / f"{var}_ann_{model}_{exp}_{member}_g025.nc"
            cdo(annual, f"-selyear,{year_ranges(keep)}", str(mon), str(ann))
            ds = ensemble.ensemble_mean(replace(group, paths=(ann,)))
            ensemble.write(ds, ann_out["g025"], var)
            ensemble.write(ensemble.ar6_mean(ds, var, regions), ann_out["AR6"], var)
            status.append(f"ann {keep[0]}-{keep[-1]}")
        else:
            status.append("ann exists (kept)")
    return "ok " + " ".join(status)


def build_ensembles(root: Path, runs: Iterable[tuple[str, str, str]], overwrite: bool = False,
                    regions: Any = None, log: Callable[[str], None] = print) -> None:
    """Write the annual ensemble mean per variant of each (variable, model, experiment)."""
    for var, model, exp in sorted(set(runs)):
        if exp in config.PER_MEMBER_SCENARIOS:
            continue
        members = ensemble.member_files(root, var, model, exp)
        for variant, labels in ensemble.same_variant(list(members)).items():
            targets = {s: processed_path(root, var, "ann", s, model, exp, variant, "ensmean") for s in SPATIAL}
            if not needs_write(targets.values(), overwrite):
                log(f"ensmean {var} {model} {exp} {variant}: exists (kept)")
                continue
            paths = tuple(members[m] for m in labels)
            attrs = [read_branch_attrs(p) for p in paths]
            group = ensemble.Group(
                variable=var, model=model, scenario=exp, label=variant, paths=paths,
                members=tuple(labels), per_member=False,
                archives=tuple(ensemble.archive_label(p) for p in paths),
                source_archive=f"processed member files: {root / 'processed' / 'ESM'}",
                extra_attrs={"branch_info": branch_summary(labels, attrs)} if any(a["parent_experiment_id"] for a in attrs) else {},
            )
            ds = ensemble.ensemble_mean(group)
            ensemble.write(ds, targets["g025"], var)
            ensemble.write(ensemble.ar6_mean(ds, var, regions), targets["AR6"], var)
            log(f"ensmean {var} {model} {exp} {variant}: written ({len(paths)} members)")


def build_anomalies(root: Path, runs: Iterable[tuple[str, str, str]], overwrite: bool = False,
                    regions: Any = None, log: Callable[[str], None] = print) -> None:
    """Write the anomaly member and ensemble-mean files for the variables in config.ANOMALY_VARIABLES."""
    for var, model, exp in sorted(set(runs)):
        if var not in config.ANOMALY_VARIABLES:
            continue
        members = ensemble.member_files(root, var, model, exp)
        for variant, labels in ensemble.same_variant(list(members)).items():
            paths = tuple(members[m] for m in labels)
            group = ensemble.Group(
                variable=var, model=model, scenario=exp, label=variant, paths=paths,
                members=tuple(labels), per_member=False,
                archives=tuple(ensemble.archive_label(p) for p in paths),
                source_archive=f"processed member files: {root / 'processed' / 'ESM'}",
            )
            try:
                group = ensemble.with_baselines(group, root)
            except ValueError as error:
                log(f"anomaly {var} {model} {exp} {variant}: skipped ({error})")
                continue
            outputs = ensemble.per_member_groups(group)
            if exp not in config.PER_MEMBER_SCENARIOS:
                outputs.append(group)
            written = 0
            for g in outputs:
                targets = {s: processed_path(root, var, "ann", s, model, exp, g.label, g.kind, anomaly=True)
                           for s in SPATIAL}
                if not needs_write(targets.values(), overwrite):
                    continue
                ds = ensemble.ensemble_mean(g, anomaly=True)
                ensemble.write(ds, targets["g025"], var)
                ensemble.write(ensemble.ar6_mean(ds, var, regions), targets["AR6"], var)
                written += 1
            log(f"anomaly {var} {model} {exp} {variant}: written {written}/{len(outputs)}")


def process_all(
    root: Path,
    runs: dict[RunKey, list[Path]],
    grid: Path,
    remap: str = config.DEFAULT_REMAP,
    annual: str = config.DEFAULT_ANNUAL,
    jobs: int = 1,
    overwrite: bool = False,
    regions: Any = None,
    regionmask_cache: str | None = None,
    log: Callable[[str], None] = print,
    keep_merged: bool = False,
    grid_source: str = "fastmip_esm.config.DEFAULT_G025",
) -> dict[RunKey, str]:
    """Process every run, then the ensemble means and the anomalies; return the status per run."""
    results: dict[RunKey, str] = {}

    def record(key: RunKey, call: Callable[[], str]) -> None:
        try:
            status = call()
        except Exception as e:  # one failed run must not stop the others
            status = f"FAILED {type(e).__name__}: {e}"
        results[key] = status
        log(f"{' '.join(key):70s} {status}")

    if jobs <= 1:
        for key, files in sorted(runs.items()):
            record(key, lambda k=key, f=files: process_run(
                root, k, f, grid, remap, annual, overwrite, regions, regionmask_cache, keep_merged, grid_source))
    else:
        # netCDF4/HDF5 is not thread-safe, so runs go to separate processes.
        with ProcessPoolExecutor(jobs) as pool:
            futures = {pool.submit(process_run, root, key, files, grid, remap, annual, overwrite,
                                   regions, regionmask_cache, keep_merged, grid_source): key
                       for key, files in sorted(runs.items())}
            for fut in as_completed(futures):
                record(futures[fut], fut.result)

    touched = {(var, model, exp) for (model, exp, _member, var) in runs}
    build_ensembles(root, touched, overwrite, regions, log)
    build_anomalies(root, touched, overwrite, regions, log)
    return results
