"""Step 4: merge, regrid to g025, and write monthly and annual files in the local convention.

Per run (model, experiment, member, variable):

1. `cdo mergetime` of the raw files (monthly native). The merged file is
   temporary; with keep_merged it stays in raw/.../merged/. The `processing`
   attribute of each member file records the exact commands to rebuild it;
2. drop lat_bnds and lon_bnds from a temporary copy (see bounds.py), then
   remap to the g025 grid (temporary file);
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
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import xarray as xr

from . import bounds, config, ensemble
from .branches import branch_attrs_note, branch_summary, read_branch_attrs
from .cdo import cdo, cdo_version
from .config import DataRoots
from .naming import merged_native_path, parse_cmip_name, portable_path, processed_path, raw_files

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


def discover(roots: DataRoots, models: Sequence[str] | None = None, experiments: Sequence[str] | None = None,
             variables: Sequence[str] | None = None, only: Collection[RunKey] | None = None
             ) -> dict[RunKey, list[Path]]:
    """Return the raw runs to process, optionally filtered; runs in config.EXCLUDED_RUNS never enter.

    only restricts the runs to a set of keys, for example complete_runs of a manifest.
    """
    return {k: v for k, v in raw_files(roots).items()
            if not config.is_excluded(k[0], k[1], k[2])
            and (models is None or k[0] in models)
            and (experiments is None or k[1] in experiments)
            and (variables is None or k[3] in variables)
            and (only is None or k in only)}


def complete_runs(roots: DataRoots, rows: Iterable[Mapping[str, str]]) -> tuple[set[RunKey], set[RunKey]]:
    """Return (complete, incomplete) runs of a manifest: a run is complete when every file of it is on disk.

    A partial run (a failed download leaves a gap in time) must not enter
    the ensemble mean, so processing can skip it (process --complete-in).
    """
    from .download import remaining_bytes

    state: dict[RunKey, bool] = {}
    for row in rows:
        key = (row["source_id"], row["experiment_id"], row["variant_label"], row["variable_id"])
        state[key] = state.get(key, True) and remaining_bytes(roots, row) == 0
    return {k for k, ok in state.items() if ok}, {k for k, ok in state.items() if not ok}


def _outputs(roots: DataRoots, key: RunKey, freq: str) -> dict[str, Path]:
    model, exp, member, var = key
    return {s: processed_path(roots, var, freq, s, model, exp, member, "member") for s in SPATIAL}


def made_here(path: Path) -> bool:
    """Return True if this pipeline wrote the file (its history names fastmip_esm)."""
    import netCDF4

    with netCDF4.Dataset(path) as nc:
        return "fastmip_esm" in str(getattr(nc, "history", ""))


def needs_write(paths: Iterable[Path], overwrite: bool) -> bool:
    """Return True if the outputs must be written.

    A file from another producer (for example the cmip6-ng ensemble means
    written by the MESMER-O preprocessing) is never replaced, even with overwrite.
    """
    existing = [p for p in paths if p.exists()]
    if any(not made_here(p) for p in existing):
        return False
    return overwrite or len(existing) < len(list(paths))


def _nonempty(attrs: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in attrs.items() if v != ""}


MERGE_OPTIONS: tuple[str, ...] = ("-f", "nc4", "-z", "zip_4")


def bounds_step(dropped: Sequence[str] | None) -> str:
    """Return the recipe line for the grid-bounds step; None means the bounds were kept."""
    if dropped is None:
        return "grid bounds: kept (strip_bounds off); remap uses the bounds of the source file"
    if not dropped:
        return "grid bounds: none in merged.nc"
    return (f"grid bounds: dropped {','.join(dropped)} and the bounds attribute of lat and lon from merged.nc "
            f"before remapping (fastmip.esm.bounds.strip_grid_bounds), so the remap computes the cell bounds "
            f"from the cell centres as for the cmip6-ng native files")


def processing_recipe(files: Sequence[Path], remap: str, annual: str, grid_source: str,
                      years: str | None, version: str, dropped_bounds: Sequence[str] | None = (),
                      roots: DataRoots | None = None) -> str:
    """Return the exact CDO commands that produce a member's merged, monthly and annual files.

    Paths below a root appear as $RAW_ROOT/... (export the variable to rerun the commands).
    """
    steps = [
        f"{version}",
        f"merged: cdo -s -O {' '.join(MERGE_OPTIONS)} mergetime "
        f"{' '.join(portable_path(f, roots) for f in files)} merged.nc",
        bounds_step(dropped_bounds),
        f"grid: cdo -s griddes {grid_source} > g025.txt",
        f"monthly: cdo -s -O -{remap},g025.txt merged.nc mon.nc",
    ]
    if years:
        steps.append(f"annual: cdo -s -O {annual} -selyear,{years} mon.nc ann.nc")
    return "; ".join(steps)


def process_run(
    roots: DataRoots,
    key: RunKey,
    files: Sequence[Path],
    grid: Path,
    remap: str = config.DEFAULT_REMAP,
    annual: str = config.DEFAULT_ANNUAL,
    overwrite: bool = False,
    regions: Any = None,
    regionmask_cache: str | None = None,
    keep_merged: bool = False,
    grid_source: str = "fastmip.esm.config.DEFAULT_G025",
    strip_bounds: bool = True,
) -> str:
    """Process one run and return a status line. Existing outputs stay unless overwrite.

    With strip_bounds (default), the remap input has no lat/lon cell bounds.
    """
    if regionmask_cache is not None:
        import regionmask
        regionmask.set_options(cache_dir=regionmask_cache)
    model, exp, member, var = key
    files = sorted(files)
    check_overlap(files)

    mon_out, ann_out = _outputs(roots, key, "mon"), _outputs(roots, key, "ann")
    need_mon = needs_write(mon_out.values(), overwrite)
    need_ann = needs_write(ann_out.values(), overwrite)
    kept = merged_native_path(roots, model, exp, member, var)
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
        remap_input, dropped = merged, None
        if strip_bounds:
            remap_input = Path(tmpdir) / f"nobnds_{kept.name}"
            dropped = bounds.strip_grid_bounds(merged, remap_input)
            if not dropped:
                remap_input = merged
        recipe = processing_recipe(files, remap, annual, grid_source,
                                   year_ranges(keep) if keep else None, cdo_version(), dropped, roots)
        group = ensemble.Group(
            variable=var, model=model, scenario=exp, label=member, paths=(), members=(member,),
            per_member=True, archives=(config.ESGF_ARCHIVE,),
            source_archive=f"{config.ESGF_ARCHIVE}: ${config.RAW_ROOT_VAR}",
            source_files=tuple(portable_path(f, roots) for f in files),
            extra_attrs={**branch, "processing": recipe}, roots=roots,
        )
        mon = Path(tmpdir) / f"{var}_mon_{model}_{exp}_{member}_g025.nc"
        cdo(f"-{remap},{grid}", str(remap_input), str(mon))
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


def build_ensembles(roots: DataRoots, runs: Iterable[tuple[str, str, str]], overwrite: bool = False,
                    regions: Any = None, log: Callable[[str], None] = print) -> None:
    """Write the annual ensemble mean per variant of each (variable, model, experiment)."""
    for var, model, exp in sorted(set(runs)):
        if exp in config.PER_MEMBER_SCENARIOS:
            continue
        members = ensemble.member_files(roots, var, model, exp)
        for variant, labels in ensemble.same_variant(list(members)).items():
            targets = {s: processed_path(roots, var, "ann", s, model, exp, variant, "ensmean") for s in SPATIAL}
            if not needs_write(targets.values(), overwrite):
                log(f"ensmean {var} {model} {exp} {variant}: exists (kept)")
                continue
            paths = tuple(members[m] for m in labels)
            attrs = [read_branch_attrs(p) for p in paths]
            group = ensemble.Group(
                variable=var, model=model, scenario=exp, label=variant, paths=paths,
                members=tuple(labels), per_member=False,
                archives=tuple(ensemble.archive_label(p) for p in paths),
                source_archive=f"processed member files: ${config.PROCESSED_ROOT_VAR}/ESM",
                extra_attrs={"branch_info": branch_summary(labels, attrs)} if any(a["parent_experiment_id"] for a in attrs) else {},
                roots=roots,
            )
            ds = ensemble.ensemble_mean(group)
            ensemble.write(ds, targets["g025"], var)
            ensemble.write(ensemble.ar6_mean(ds, var, regions), targets["AR6"], var)
            log(f"ensmean {var} {model} {exp} {variant}: written ({len(paths)} members)")


def build_anomalies(roots: DataRoots, runs: Iterable[tuple[str, str, str]], overwrite: bool = False,
                    regions: Any = None, log: Callable[[str], None] = print) -> None:
    """Write the anomaly member and ensemble-mean files for the variables in config.ANOMALY_VARIABLES."""
    for var, model, exp in sorted(set(runs)):
        if var not in config.ANOMALY_VARIABLES:
            continue
        members = ensemble.member_files(roots, var, model, exp)
        for variant, labels in ensemble.same_variant(list(members)).items():
            paths = tuple(members[m] for m in labels)
            group = ensemble.Group(
                variable=var, model=model, scenario=exp, label=variant, paths=paths,
                members=tuple(labels), per_member=False,
                archives=tuple(ensemble.archive_label(p) for p in paths),
                source_archive=f"processed member files: ${config.PROCESSED_ROOT_VAR}/ESM",
                roots=roots,
            )
            try:
                group = ensemble.with_baselines(group, roots)
            except ValueError as error:
                log(f"anomaly {var} {model} {exp} {variant}: skipped ({error})")
                continue
            outputs = ensemble.per_member_groups(group)
            if exp not in config.PER_MEMBER_SCENARIOS:
                outputs.append(group)
            written = 0
            for g in outputs:
                targets = {s: processed_path(roots, var, "ann", s, model, exp, g.label, g.kind, anomaly=True)
                           for s in SPATIAL}
                if not needs_write(targets.values(), overwrite):
                    continue
                try:
                    ds = ensemble.ensemble_mean(g, anomaly=True)
                except ValueError as error:  # a baseline file shorter than the reference period
                    log(f"anomaly {var} {model} {exp} {g.label}: skipped ({error})")
                    continue
                ensemble.write(ds, targets["g025"], var)
                ensemble.write(ensemble.ar6_mean(ds, var, regions), targets["AR6"], var)
                written += 1
            log(f"anomaly {var} {model} {exp} {variant}: written {written}/{len(outputs)}")


def import_cmip6ng(roots: DataRoots, root: Path, model: str, experiment: str, variables: Sequence[str],
                   overwrite: bool = False, regions: Any = None, log: Callable[[str], None] = print) -> list[Path]:
    """Write processed member files from the annual g025 files of cmip6-ng, then the ensemble means and anomalies.

    For runs that ESGF no longer serves completely (decision 2026-10-08:
    MIROC6 hist-GHG tas and pr). The member files hold the cmip6-ng data
    unchanged (annual g025, plus the AR6 means) and record the archive, so
    they enter the ensemble mean and the anomaly step like processed ESGF
    members. Runs in config.EXCLUDED_RUNS never enter. Return the written files.
    """
    written = []
    touched = set()
    for var in variables:
        for path in sorted((root / var / "ann" / "g025").glob(f"{var}_ann_{model}_{experiment}_*_g025.nc")):
            member = path.name.split("_")[4]
            if config.is_excluded(model, experiment, member):
                continue
            touched.add((var, model, experiment))
            targets = {s: processed_path(roots, var, "ann", s, model, experiment, member, "member") for s in SPATIAL}
            if not needs_write(targets.values(), overwrite):
                log(f"{var} {model} {experiment} {member}: exists (kept)")
                continue
            group = ensemble.Group(
                variable=var, model=model, scenario=experiment, label=member, paths=(path,), members=(member,),
                per_member=True, archives=(config.CMIP6NG_ARCHIVE,),
                source_archive=f"{config.CMIP6NG_ARCHIVE}: {root}", roots=roots)
            ds = ensemble.ensemble_mean(group)
            ensemble.write(ds, targets["g025"], var)
            ensemble.write(ensemble.ar6_mean(ds, var, regions), targets["AR6"], var)
            written += list(targets.values())
            log(f"{var} {model} {experiment} {member}: written from cmip6-ng")
    build_ensembles(roots, touched, overwrite, regions, log)
    build_anomalies(roots, touched, overwrite, regions, log)
    return written


def import_annual(roots: DataRoots, rows: Iterable[Mapping[str, str]], grid: Path, remap: str = config.DEFAULT_REMAP,
                  overwrite: bool = False, regions: Any = None, log: Callable[[str], None] = print) -> list[Path]:
    """Write processed member files from the annual-only files of a flat10 manifest, then ensembles and anomalies.

    GISS and UKESM1.2 hold no monthly tas in the archive, so these rows
    skip the monthly and annual-mean steps of process_run. Return the written files.
    """
    from . import flat10

    written, touched = [], set()
    for row in rows:
        if row["table_id"] != flat10.ANNUAL_TABLE:
            continue
        model, exp, member, var = row["source_id"], row["experiment_id"], row["variant_label"], row["variable_id"]
        touched.add((var, model, exp))
        targets = {s: processed_path(roots, var, "ann", s, model, exp, member, "member") for s in SPATIAL}
        if not needs_write(targets.values(), overwrite):
            log(f"{var} {model} {exp} {member}: exists (kept)")
            continue
        source = roots.raw / row["dest"]
        with tempfile.TemporaryDirectory(prefix="fastmip_") as tmpdir:
            cf, ann = Path(tmpdir) / "cf.nc", Path(tmpdir) / "ann.nc"
            flat10.annual_dataset(source, var).to_netcdf(cf)
            cdo(f"-{remap},{grid}", str(cf), str(ann))
            group = ensemble.Group(
                variable=var, model=model, scenario=exp, label=member, paths=(ann,), members=(member,), per_member=True,
                archives=(config.FLAT10_ARCHIVE,), source_archive=f"{config.FLAT10_ARCHIVE}: ${config.RAW_ROOT_VAR}",
                source_files=(portable_path(source, roots),),
                extra_attrs={"processing": f"annual-only archive file: cdo -{remap} to g025"}, roots=roots)
            ds = ensemble.ensemble_mean(group)
            ensemble.write(ds, targets["g025"], var)
            ensemble.write(ensemble.ar6_mean(ds, var, regions), targets["AR6"], var)
        written += list(targets.values())
        log(f"{var} {model} {exp} {member}: written from annual file ({int(ds['year'][0])}-{int(ds['year'][-1])})")
    build_ensembles(roots, touched, overwrite, regions, log)
    build_anomalies(roots, touched, overwrite, regions, log)
    return written


def process_all(
    roots: DataRoots,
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
    grid_source: str = "fastmip.esm.config.DEFAULT_G025",
    strip_bounds: bool = True,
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
                roots, k, f, grid, remap, annual, overwrite, regions, regionmask_cache, keep_merged, grid_source, strip_bounds))
    else:
        # netCDF4/HDF5 is not thread-safe, so runs go to separate processes.
        with ProcessPoolExecutor(jobs) as pool:
            futures = {pool.submit(process_run, roots, key, files, grid, remap, annual, overwrite,
                                   regions, regionmask_cache, keep_merged, grid_source, strip_bounds): key
                       for key, files in sorted(runs.items())}
            for fut in as_completed(futures):
                record(futures[fut], fut.result)

    touched = {(var, model, exp) for (model, exp, _member, var) in runs}
    build_ensembles(roots, touched, overwrite, regions, log)
    build_anomalies(roots, touched, overwrite, regions, log)
    return results


def _masked_regions_one(source: Path, target: Path) -> str:
    """Write the land-ocean separated region means of one annual g025 file."""
    variable = source.name.split("_")[0]
    with xr.open_dataset(source) as ds:
        out = ensemble.masked_region_mean(ds, variable)
        out.attrs["history"] = f"{ds.attrs.get('history', '')}; {date.today().isoformat()}: fastmip_esm regions from {source.name}"
        ensemble.write(out, target, variable)
    return target.name


def write_masked_regions(roots: DataRoots, jobs: int = 8, overwrite: bool = False) -> tuple[int, int]:
    """Write an AR6LO file beside every annual AR6 file, from the matching g025 file; return (written, skipped).

    The AR6 files stay as they are (MESMER-O reads them).
    """
    pairs = []
    for tree in ("ESM", "ESM_anom"):
        for source in sorted((roots.processed / tree).glob("*/*/ann/g025/*/*_g025.nc")):
            target = source.parents[2] / ensemble.MASKED_SPATIAL / source.parent.name / source.name.replace("_g025.nc", f"_{ensemble.MASKED_SPATIAL}.nc")
            pairs.append((source, target))
    todo = [pair for pair in pairs if overwrite or not pair[1].exists()]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for future in as_completed([pool.submit(_masked_regions_one, *pair) for pair in todo]):
            future.result()
    return len(todo), len(pairs) - len(todo)
