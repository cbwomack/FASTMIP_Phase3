"""Command-line interface: search, download, validate, process, inspect.

Run the steps in order. Every step is resumable and skips finished work.

    python -m fastmip.esm search   --scope all --models CanESM5
    python -m fastmip.esm download --tag all_CanESM5 --dry-run
    python -m fastmip.esm download --tag all_CanESM5 -j 4
    python -m fastmip.esm validate --model CanESM5 --exp 1pctCO2 --member r1i1p1f1
    python -m fastmip.esm process  --models CanESM5 -j 4
    python -m fastmip.esm inspect
    python -m fastmip.esm flat10-search            # flat10-MIP (NIRD archive), then
    python -m fastmip.esm download --tag flat10    # and flat10-import, then process

Set the data location with --raw-root and --processed-root, or with the environment
variables RAW_ROOT and PROCESSED_ROOT.

Run `search` and `download` on a node with internet access, inside tmux or
screen. `validate` and `process` need the `cdo` binary. `process` reads any
CMIP-named files under {RAW_ROOT}/{model}/{exp}/{member}/{var}/, so files from
outside ESGF (for example flat10MIP) are processed the same way.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from fastmip import paths

from . import config

REPO_CACHE = paths.REGIONMASK_CACHE
DEFAULT_GRID_REF = config.CMIP6NG_ROOT / "tas" / "ann" / "g025" / "tas_ann_CanESM5_1pctCO2_r1i1p1f1_g025.nc"


def _roots(args: argparse.Namespace) -> config.DataRoots:
    """Return the raw and processed roots: --raw-root and --processed-root, else the environment, else the defaults."""
    return config.DataRoots.from_env(args.raw_root, args.processed_root)


def cmd_search(args: argparse.Namespace) -> int:
    """Query ESGF, write the manifest and the availability table."""
    from . import search

    roots = _roots(args)
    scopes = list(config.SCOPES) if args.scope == "all" else [args.scope]
    rows: list[dict] = []
    table: list[dict] = []
    for name in scopes:
        scope = config.SCOPES[name]
        experiments = args.experiments or list(scope.experiments)
        variables = args.variables or list(scope.variables)
        print(f"== scope {name}")
        found = search.drop_excluded(search.dedupe(search.search_all(args.models, experiments, variables)))
        # An explicit ssp585 request already holds every fill file.
        if config.OVERSHOOT in experiments and config.OVERSHOOT_FILL not in experiments:
            late = search.late_overshoot_models(found)
            fill = search.dedupe(search.search_all(late, [config.OVERSHOOT_FILL], variables)) if late else []
            fill = search.overshoot_fill_rows(found, fill)
            found += fill
            experiments = [*experiments, config.OVERSHOOT_FILL]
        rows += found
        table += search.availability(found, args.models, experiments, variables)

    rows = search.sort_rows(rows)
    tag = args.tag or f"{args.scope}_{'-'.join(args.models)}"
    path = search.manifest_path(roots, tag)
    search.write_manifest(path, rows)
    search.write_availability(path.with_name(f"availability_{tag}.csv"), table)

    runs = defaultdict(int)
    for r in rows:
        runs[(r["source_id"], r["experiment_id"], r["variant_label"], r["variable_id"])] += 1
    total = sum(int(r["size"]) for r in rows) / 1e9
    print(f"\n{len(rows)} files, {len(runs)} runs, {total:.2f} GB -> {path}\n")
    print(search.availability_markdown(table))
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    """Download the files of a manifest; --dry-run only reports the size."""
    from . import download, search

    roots = _roots(args)
    path = Path(args.manifest) if args.manifest else search.manifest_path(roots, args.tag)
    rows = search.drop_excluded(search.read_manifest(path))
    todo = [r for r in rows if download.remaining_bytes(roots, r) > 0]
    gb = sum(download.remaining_bytes(roots, r) for r in todo) / 1e9
    print(f"{len(rows)} files in manifest, {len(todo)} to fetch ({gb:.2f} GB)")
    per_run: dict[tuple[str, str, str], float] = defaultdict(float)
    for r in todo:
        per_run[(r["source_id"], r["experiment_id"], r["variable_id"])] += download.remaining_bytes(roots, r) / 1e9
    for (model, exp, var), size in sorted(per_run.items()):
        print(f"  {model:15s} {exp:24s} {var:9s} {size:8.2f} GB")
    if args.dry_run:
        return 0
    if gb > args.max_gb and not args.allow_large:
        print(f"Refused: {gb:.1f} GB exceeds --max-gb {args.max_gb:g}. Get approval, then add --allow-large.",
              file=sys.stderr)
        return 2
    tag = args.tag or path.stem.removeprefix("manifest_")
    failed = download.download_all(rows, roots, args.jobs, download.failed_path_for(roots, tag))
    return 1 if failed else 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Compare remap x annual methods against cmip6-ng, or check the format of an existing file."""
    from . import validate
    from .cdo import require_cdo
    from .naming import validation_dir

    if args.format_check:
        import regionmask
        regionmask.set_options(cache_dir=str(args.regionmask_cache))
        diffs = validate.format_check(Path(args.format_check))
        print(f"format check of {args.format_check}: {len(diffs)} differences (history ignored)")
        for d in diffs:
            print(f"  {d}")
        return 0 if not diffs else 1

    require_cdo()
    if not (args.model and args.exp and args.member):
        raise SystemExit("validate needs --model, --exp and --member (or --format-check)")
    rows = validate.compare_methods(Path(args.ref_root), args.var, args.model, args.exp, args.member)
    out = validation_dir(_roots(args)) / f"methods_{args.var}_{args.model}_{args.exp}_{args.member}.csv"
    validate.write_rows(out, rows)
    print(f"reference: cmip6-ng {args.var} {args.model} {args.exp} {args.member}")
    print(f"{'remap':10s} {'annual':12s} {'max |diff|':>12s} {'mean |diff|':>12s} {'max |dGMT|':>12s}")
    for r in rows:
        print(f"{r['remap']:10s} {r['annual']:12s} {r['max_abs_diff']:12.3e} {r['mean_abs_diff']:12.3e} "
              f"{r['max_abs_global_mean_diff']:12.3e}")
    print(f"best: {rows[0]['remap']} + {rows[0]['annual']} -> {out}")
    return 0


def cmd_process(args: argparse.Namespace) -> int:
    """Merge, regrid and aggregate every raw run in the local convention."""
    import regionmask

    from . import ensemble, process
    from .cdo import griddes, require_cdo

    require_cdo()
    regionmask.set_options(cache_dir=str(args.regionmask_cache))
    ensemble.default_regions()  # fetch the shapefile once, before the workers start

    roots = _roots(args)
    only = None
    if args.complete_in:
        from .search import manifest_path, read_manifest

        only, partial = process.complete_runs(roots, read_manifest(manifest_path(roots, args.complete_in)))
        for key in sorted(partial):
            print(f"skipped (incomplete in manifest_{args.complete_in}): {' '.join(key)}")
    runs = process.discover(roots, args.models, args.experiments, args.variables, only)
    if not runs:
        print("No raw runs match the selection.")
        return 0
    grid_ref = args.grid_ref if args.grid_ref else (DEFAULT_GRID_REF if DEFAULT_GRID_REF.exists() else None)
    with tempfile.TemporaryDirectory(prefix="fastmip_grid_") as tmp:
        grid = griddes(grid_ref, Path(tmp) / "g025.txt")
        results = process.process_all(roots, runs, grid, args.remap, args.annual, args.jobs,
                                      args.overwrite, None, str(args.regionmask_cache),
                                      keep_merged=args.keep_merged, strip_bounds=not args.keep_grid_bounds,
                                      grid_source=str(grid_ref) if grid_ref else "fastmip.esm.config.DEFAULT_G025")
    failed = [k for k, s in results.items() if s.startswith("FAILED")]
    print(f"{len(results)} runs, {len(failed)} failed")
    return 1 if failed else 0


def cmd_import_cmip6ng(args: argparse.Namespace) -> int:
    """Write processed member files of one model and experiment from the annual g025 files of cmip6-ng."""
    import regionmask

    from . import ensemble, process

    regionmask.set_options(cache_dir=str(args.regionmask_cache))
    ensemble.default_regions()
    roots = _roots(args)
    written = process.import_cmip6ng(roots, Path(args.cmip6ng_root), args.model, args.experiment, args.variables,
                                     args.overwrite)
    print(f"{len(written)} files written")
    return 0


def cmd_regions(args: argparse.Namespace) -> int:
    """Write the land-ocean separated region means (AR6LO) beside the AR6 files."""
    from . import process

    written, skipped = process.write_masked_regions(_roots(args), jobs=args.jobs, overwrite=args.overwrite)
    print(f"{written} files written, {skipped} already there")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    """Write the branch table and report physics-variant mismatches."""
    from . import branches
    from .naming import runs_table_path

    roots = _roots(args)
    rows = branches.inspect_runs(roots)
    if not rows:
        print(f"No raw runs under {roots.raw}.")
        return 0
    path = runs_table_path(roots)
    branches.write_runs_table(path, rows)
    for r in rows:
        print(f"{r['model']:15s} {r['experiment']:24s} {r['member']:12s} "
              f"<- {r['parent_experiment_id']} {r['parent_variant_label']} at {r['branch_time_in_parent']}")
    extra = {(m, e): branches.processed_labels(roots, m, e)
             for m in {r["model"] for r in rows}
             for e in (*branches.BRANCH_PARENTS, *config.CONTROLS)}
    issues = branches.check_physics(rows, extra)
    print(f"\n{len(issues)} physics-variant issues")
    for issue in issues:
        print(f"  ! {issue}")
    print(f"-> {path}")
    return 0


def cmd_flat10_search(args: argparse.Namespace) -> int:
    """Write a flat10 manifest from the archive table of contents."""
    from . import flat10, search

    if args.tag == flat10.TAG and set(args.models) != set(flat10.MODELS):
        print(f"Refused: --models differ from the default, so --tag {flat10.TAG} would replace "
              f"manifest_{flat10.TAG}.csv. Pass another --tag.", file=sys.stderr)
        return 2
    rows = flat10.select(flat10.parse_toc(flat10.fetch_toc()), args.models, args.variables)
    path = search.manifest_path(_roots(args), args.tag)
    search.write_manifest(path, rows)
    for r in rows:
        print(f"{r['source_id']:15s} {r['experiment_id']:16s} {r['variable_id']:4s} {r['title']}")
    print(f"\n{len(rows)} files, {sum(int(r['size']) for r in rows) / 1e9:.2f} GB -> {path}")
    print(f"Next: download --tag {args.tag} --dry-run, then flat10-import --tag {args.tag}.")
    return 0


def cmd_flat10_annual(args: argparse.Namespace) -> int:
    """Write processed member files from the annual-only files of a flat10 manifest."""
    import regionmask

    from . import ensemble, process, search
    from .cdo import griddes, require_cdo

    require_cdo()
    regionmask.set_options(cache_dir=str(args.regionmask_cache))
    ensemble.default_regions()
    roots = _roots(args)
    rows = search.read_manifest(search.manifest_path(roots, args.tag))
    grid_ref = DEFAULT_GRID_REF if DEFAULT_GRID_REF.exists() else None
    with tempfile.TemporaryDirectory(prefix="fastmip_grid_") as tmp:
        process.import_annual(roots, rows, griddes(grid_ref, Path(tmp) / "g025.txt"), overwrite=args.overwrite)
    return 0


def cmd_flat10_import(args: argparse.Namespace) -> int:
    """Link the staged flat10 files into the raw tree under CMIP names."""
    from . import flat10, search

    roots = _roots(args)
    rows = search.read_manifest(search.manifest_path(roots, args.tag))
    results = flat10.import_all(roots, rows, args.tag)
    for r in results:
        print(f"{r['status']:10s} {r['source']} -> {r['target']}")
    bad = [r for r in results if r["status"] not in ("linked", "exists", "annual")]
    print(f"\n{len(results)} files, {len(bad)} not imported -> {flat10.import_log_path(roots, args.tag)}")
    return 1 if bad else 0


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of all steps."""
    p = argparse.ArgumentParser(prog="fastmip.esm", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--raw-root", help=f"Raw tree (env {config.RAW_ROOT_VAR}; default {config.DEFAULT_RAW_ROOT}).")
        sp.add_argument("--processed-root",
                        help=f"Processed tree (env {config.PROCESSED_ROOT_VAR}; default {config.DEFAULT_PROCESSED_ROOT}).")

    s = sub.add_parser("search", help="Query ESGF and write a manifest.")
    common(s)
    s.add_argument("--scope", choices=[*config.SCOPES, "all"], default="all")
    s.add_argument("--models", nargs="+", default=list(config.MODELS))
    s.add_argument("--experiments", nargs="+", help="Override the experiments of the scope.")
    s.add_argument("--variables", nargs="+", help="Override the variables of the scope.")
    s.add_argument("--tag", help="Manifest name; default {scope}_{models}.")
    s.set_defaults(func=cmd_search)

    d = sub.add_parser("download", help="Download the files of a manifest.")
    common(d)
    src = d.add_mutually_exclusive_group(required=True)
    src.add_argument("--tag", help="Manifest tag from `search`.")
    src.add_argument("--manifest", help="Path to a manifest CSV.")
    d.add_argument("-j", "--jobs", type=int, default=4)
    d.add_argument("--dry-run", action="store_true")
    d.add_argument("--max-gb", type=float, default=config.MAX_DOWNLOAD_GB)
    d.add_argument("--allow-large", action="store_true", help="Allow a download above --max-gb.")
    d.set_defaults(func=cmd_download)

    v = sub.add_parser("validate", help="Choose remap/annual methods against cmip6-ng.")
    common(v)
    v.add_argument("--ref-root", default=str(config.CMIP6NG_ROOT))
    v.add_argument("--var", default="tas")
    v.add_argument("--model")
    v.add_argument("--exp")
    v.add_argument("--member")
    v.add_argument("--format-check", metavar="FILE",
                   help="Rebuild an existing processed file from its source files and compare.")
    v.add_argument("--regionmask-cache", default=REPO_CACHE)
    v.set_defaults(func=cmd_validate)

    r = sub.add_parser("process", help="Merge, regrid and aggregate the raw runs.")
    common(r)
    r.add_argument("--grid-ref", help=f"An existing g025 file; default {DEFAULT_GRID_REF}.")
    r.add_argument("--remap", default=config.DEFAULT_REMAP, choices=config.REMAP_METHODS)
    r.add_argument("--annual", default=config.DEFAULT_ANNUAL, choices=config.ANNUAL_METHODS)
    r.add_argument("--models", nargs="+")
    r.add_argument("--experiments", nargs="+")
    r.add_argument("--variables", nargs="+")
    r.add_argument("-j", "--jobs", type=int, default=4)
    r.add_argument("--overwrite", action="store_true")
    r.add_argument("--complete-in", metavar="TAG",
                   help="Process only the runs of manifest_TAG whose files are all on disk (skip partial runs).")
    r.add_argument("--keep-merged", action="store_true",
                   help="Keep the merged monthly native file in raw/.../merged/ (off by default).")
    r.add_argument("--keep-grid-bounds", action="store_true",
                   help="Keep lat_bnds and lon_bnds for the remap (default: drop them, as cmip6-ng native files have none).")
    r.add_argument("--regionmask-cache", default=REPO_CACHE)
    r.set_defaults(func=cmd_process)

    c = sub.add_parser("import-cmip6ng", help="Write processed member files from the annual g025 files of cmip6-ng.")
    common(c)
    c.add_argument("--model", required=True)
    c.add_argument("--experiment", required=True)
    c.add_argument("--variables", nargs="+", default=["tas", "pr"])
    c.add_argument("--cmip6ng-root", default=str(config.CMIP6NG_ROOT))
    c.add_argument("--overwrite", action="store_true")
    c.add_argument("--regionmask-cache", default=REPO_CACHE)
    c.set_defaults(func=cmd_import_cmip6ng)

    f = sub.add_parser("flat10-search", help="Write the flat10-MIP manifest from the NIRD archive.")
    common(f)
    f.add_argument("--models", nargs="+", default=["ACCESS-ESM1-5", "MPI-ESM1-2-LR"])
    f.add_argument("--variables", nargs="+", default=["tas", "pr"])
    f.add_argument("--tag", default="flat10", help="Manifest name; other --models need a new tag.")
    f.set_defaults(func=cmd_flat10_search)

    fi = sub.add_parser("flat10-import", help="Link downloaded flat10-MIP files into raw/ under CMIP names.")
    common(fi)
    fi.add_argument("--tag", default="flat10", help="Manifest tag from flat10-search.")
    fi.set_defaults(func=cmd_flat10_import)

    fa = sub.add_parser("flat10-annual", help="Process the annual-only flat10-MIP files of a manifest.")
    common(fa)
    fa.add_argument("--tag", required=True, help="Manifest tag from flat10-search.")
    fa.add_argument("--overwrite", action="store_true")
    fa.add_argument("--regionmask-cache", default=REPO_CACHE)
    fa.set_defaults(func=cmd_flat10_annual)

    g = sub.add_parser("regions", help="Write land-ocean separated region means (AR6LO) from the annual g025 files.")
    common(g)
    g.add_argument("-j", "--jobs", type=int, default=8)
    g.add_argument("--overwrite", action="store_true")
    g.set_defaults(func=cmd_regions)

    i = sub.add_parser("inspect", help="Write the branch table and check physics variants.")
    common(i)
    i.set_defaults(func=cmd_inspect)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the arguments and run one step."""
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)
