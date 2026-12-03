"""Command line of the Stage 2 analysis.

    uv run python -m fastmip.stage2 truth      [--truth-root DIR]
    uv run python -m fastmip.stage2 anchors    [--truth-root DIR] [--anchors-root DIR]
    uv run python -m fastmip.stage2 evaluate   [--emulator NAME=FOLDER ...] [--out DIR]
    uv run python -m fastmip.stage2 all
    uv run python -m fastmip.stage2 anchors-oos  [-j 8]   out-of-sample anchors and parity pair (fastmip.stage1.oos)
    uv run python -m fastmip.stage2 evaluate-oos           the anchor ladder (fastmip.stage2.oos_scoring)

`all` runs truth, anchors and evaluate only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fastmip.stage2 import anchors, pipeline, truth


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="FASTMIP Phase 3 Stage 2 analysis")
    parser.add_argument("step", choices=("truth", "anchors", "evaluate", "all", "anchors-oos", "evaluate-oos"))
    parser.add_argument("-j", "--jobs", type=int, default=8, help="anchors-oos: worker processes (at most 8)")
    parser.add_argument("--truth-root", type=Path, default=None, help="default: PROCESSED_ROOT/stage2_truth")
    parser.add_argument("--anchors-root", type=Path, default=pipeline.ANCHORS_ROOT)
    parser.add_argument("--emulator", action="append", default=[], help="extra emulator as NAME=FOLDER")
    parser.add_argument("--no-default", action="store_true", help="leave out the MESMER K2 draft")
    parser.add_argument("--out", type=Path, default=pipeline.RESULTS_STAGE2)
    args = parser.parse_args(argv)
    truth_root = args.truth_root or truth.default_root()
    show = lambda t: print(t.to_string(index=False, max_colwidth=60))
    if args.step in ("truth", "all"):
        show(truth.write_all(truth_root))
    if args.step in ("anchors", "all"):
        result = anchors.write_all(args.anchors_root, truth_root)
        args.out.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.out / "anchors_written.csv", index=False)
        show(result)
    if args.step in ("evaluate", "all"):
        emulators = ([] if args.no_default else pipeline.default_emulators()) + [pipeline.parse_emulator(e) for e in args.emulator]
        tables = pipeline.evaluate(emulators, truth_root, args.anchors_root, args.out)
        with pd.option_context("display.width", 250, "display.max_columns", 20, "display.float_format", "{:.2f}".format):
            print(tables["a1_summary"].query("group == 'all'").to_string(index=False))
    if args.step == "anchors-oos":
        from fastmip.stage1 import oos

        show(oos.write_all(args.anchors_root, truth_root, args.out, args.jobs)["anchors_oos_written"])
    if args.step == "evaluate-oos":
        from fastmip.stage2 import oos_scoring

        tables = oos_scoring.evaluate(truth_root, args.anchors_root, args.out)
        with pd.option_context("display.width", 250, "display.max_columns", 20, "display.float_format", "{:.2f}".format):
            print(tables["a1_oos_summary"].query("group == 'all'")[
                ["emulator", "esm", "scenario", "variable", "rmse_over_noise_median"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
