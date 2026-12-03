"""Naive pattern-scaling baseline for Stage 2 and Stage 3, written with the group kit (TODO SUB-3, T-006).

Per grid cell, y(x, t) = b0(x) + b1(x) G~(t), with G~ the smoothed GSAT driver (Stage 2: the LOWESS
driver table; Stage 3: each FaIR member, LOWESS 21 yr). The coefficients are the form PS of the stored
MESMER-O fit file, at the fit index that the K2 draft uses (`mesmer_k2.choose_fit`). Every form of one
fit index is fitted on the same runs and weights, so the baseline has the K2 training pool and the K2
leave-one-scenario-out rule by construction: a Stage 2 scenario in the pool (ssp534-over, ssp119 where
ssp126 ends in 2100) is emulated by the fit that left it out; Stage 3 scenarios get the full pool.

Realisations, noise, pr rules and FaIR members are those of `mesmer_k2.draft_submission`: 200 per ESM,
one control-run draw each (the same seeds as the K2 draft, so the two differ only in the forced
response), negative pr set to 0, twins sharing members and seeds.

    uv run python -m fastmip.naive_ps submit --scenario ssp119 [--stage FaIR] [-n 200]
    uv run python -m fastmip.naive_ps scenarios --stage ESM|FaIR     print the scenarios of the spec
"""

from __future__ import annotations

import argparse

import pandas as pd

from fastmip import kit, mesmer_k2 as mk

FORM = "PS"
EMULATOR = "naive-PS"  # no underscore: the file names of the spec split on "_"
FOLDER = "naive_ps_baseline"
TRAINING = ("Naive pattern scaling, y = b0 + b1 * G~ per 2.5 degree cell: form PS of the MESMER-O fit file, fitted "
            "on the training pool of the MESMER-O K2 draft (historical, ssp126, ssp370, ssp585 to 2100 ensemble "
            "means per ESM, with ssp534-over and ssp119 added where ssp126 ends in 2100). A scenario in this pool "
            "is left out of the fit that emulates it. Variability: piControl of each ESM. Baseline, not a submission.")
CONFIG = mk.EmulatorConfig(FORM, EMULATOR, FOLDER, TRAINING)


def scenarios(stage: str) -> list[str]:
    """Return the scenarios of one stage in the kit spec."""
    return list(kit.load_spec()["scenarios"][stage])


def submit(scenario: str, stage: str = "ESM", n: int = mk.N_REALISATIONS, keep: bool = False) -> pd.DataFrame:
    """Write and check the kit files of one scenario; return the check table of mesmer_k2.draft_submission."""
    return mk.draft_submission(scenario, mk.VARIABLES, n, keep=keep, stage=stage, config=CONFIG)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    one = steps.add_parser("submit", help="write and check the kit files of one scenario")
    one.add_argument("--scenario", required=True)
    one.add_argument("--stage", default="ESM", choices=mk.STAGES)
    one.add_argument("-n", type=int, default=mk.N_REALISATIONS, help="realisations per ESM")
    listing = steps.add_parser("scenarios", help="print the scenarios of one stage")
    listing.add_argument("--stage", default="ESM", choices=mk.STAGES)
    args = parser.parse_args(argv)
    if args.step == "scenarios":
        print(" ".join(scenarios(args.stage)))
        return 0
    result = submit(args.scenario, args.stage, args.n)
    with pd.option_context("display.max_colwidth", 200, "display.width", 250):
        print(result.to_string(index=False))
    return int((~result["rule"].isin(["realisations", "written"])).any())  # any other row is a failure


if __name__ == "__main__":
    raise SystemExit(main())
