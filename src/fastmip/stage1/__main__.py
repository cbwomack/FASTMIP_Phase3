"""Command line of Stage 1: python -m fastmip.stage1 <step> --help."""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

from fastmip import paths
from fastmip.esm import config
from fastmip.stage1 import forms, inputs, surrogates

RESULTS = paths.RESULTS_STAGE1


def cmd_inventory(args: argparse.Namespace) -> int:
    """Write inventory.csv (ESM x run x variable) and inventory_pieces.csv (one row per chain piece)."""
    roots = config.DataRoots.from_env(args.raw_root, args.processed_root)
    table, pieces = inputs.inventory(roots, Path(args.cmip6ng))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "inventory.csv", index=False)
    pieces.to_csv(out / "inventory_pieces.csv", index=False)
    print(table[["esm", "run", "variable", "members", "years", "history_complete", "problems"]].to_string())
    return 0


def cmd_fit(args: argparse.Namespace) -> int:
    """Fit, score and save the forms of each requested run and variable; stop on a bad fit."""
    from fastmip.stage1 import stage

    roots = config.DataRoots.from_env(args.raw_root, args.processed_root)
    status = 0
    for run in args.runs:
        spec = inputs.find_run(args.esm, run)
        for variable in args.variables:
            t0 = time.time()
            sf = stage.fit_run(roots, spec, variable, n_boot=args.n_boot, n_jobs=args.jobs, lags=args.lags,
                               aod=args.aod, selection=args.selection, aod_kernel=args.aod_kernel,
                               fit_window=args.fit_window)
            quality = stage.quality(sf)
            pool = inputs.load_control(roots, spec, variable)
            t1 = time.time()
            result = stage.simulate(sf, pool, args.n_surrogates, args.jobs)
            if result is not None:
                print(f"  surrogates: {args.n_surrogates} in {time.time() - t1:.0f}s")
            tables = stage.score(sf, spec, pool, result)
            path = stage.save(sf, spec, tables, Path(args.out), result=result)
            taus = {f: [round(float(t), 2) for t in fit.taus] for f, fit in sf.fits.items()}
            print(f"{spec.esm} {run} {variable}: {time.time() - t0:.0f}s, taus {taus} -> {path}")
            print(quality.to_string(index=False))
            if quality["stop"].any():
                print("STOP: a form failed or is ill-conditioned at more than 10% of regions.")
                status = 3
    return status


def cmd_spread(args: argparse.Namespace) -> int:
    """Add the inter-ESM spread to the saved tables of every run (after all fits)."""
    from fastmip.stage1 import stage

    table = stage.add_inter_esm_spread(Path(args.out), variables=tuple(args.variables))
    if table.empty:
        print("No saved fits.")
        return 1
    glob = table[table.abbrev == "GLOBAL"]
    print(glob[["run", "variable", "n_esms", "esms", "n_blocks", "spread20", "spread20_raw"]].to_string(index=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of the Stage 1 command line."""
    parser = argparse.ArgumentParser(prog="fastmip.stage1")
    parser.add_argument("--raw-root")
    parser.add_argument("--processed-root")
    sub = parser.add_subparsers(dest="step", required=True)
    inv = sub.add_parser("inventory", help="Write the Stage 1 data inventory.")
    inv.add_argument("--cmip6ng", default=str(config.CMIP6NG_ROOT))
    inv.add_argument("--out", default=str(RESULTS))
    inv.set_defaults(func=cmd_inventory)
    fit = sub.add_parser("fit", help="Fit, score and save the Stage 1 forms of one ESM.")
    fit.add_argument("--esm", required=True)
    fit.add_argument("--runs", nargs="+", required=True)
    fit.add_argument("--variables", nargs="+", default=["tas"])
    fit.add_argument("--n-boot", type=int, default=200)
    fit.add_argument("--n-surrogates", type=int, default=surrogates.N_SURROGATES,
                     help="Surrogates per set (null and alternative; 0: skip). More than R / alpha for the FDR flags.")
    fit.add_argument("--lags", choices=forms.LAG_RULES, default=forms.LAGS,
                     help="Sign rule of the kernel amplitudes: free (default) or nonnegative (a_i >= 0).")
    fit.add_argument("--selection", choices=forms.SELECTIONS, default=forms.SELECTION,
                     help="Who selects the kernel terms: each region (default, shared tau) or the run (variant).")
    fit.add_argument("--aod", choices=("local", "global"), default="local",
                     help="AOD predictor: per AR6 region (default) or the global mean (variant).")
    fit.add_argument("--aod-kernel", choices=forms.AOD_KERNELS, default=forms.AOD_KERNEL,
                     help="Kernel of IRF+AOD: the tau and terms of IRF (default, strictly nested) or its own (variant).")
    fit.add_argument("--fit-window", choices=forms.FIT_WINDOWS, default=forms.FIT_WINDOW,
                     help="Regression rows: the scored years only (default) or the whole chain (variant).")
    fit.add_argument("-j", "--jobs", type=int, default=16)
    fit.add_argument("--out", default=str(RESULTS))
    fit.set_defaults(func=cmd_fit)
    spread = sub.add_parser("spread", help="Add the inter-ESM spread to the saved tables (run after all fits).")
    spread.add_argument("--variables", nargs="+", default=["tas", "pr"])
    spread.add_argument("--out", default=str(RESULTS))
    spread.set_defaults(func=cmd_spread)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one Stage 1 step."""
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
