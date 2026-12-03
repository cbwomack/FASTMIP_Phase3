"""Build the master table of LOWESS-smoothed GMST and land-only GMT anomalies from the processed tree."""

from __future__ import annotations

import argparse
from datetime import date

from fastmip.esm.config import DataRoots
from fastmip.stage1 import gmt_master


def main() -> None:
    """Parse the arguments and write the table and its provenance file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", help="Raw tree (env RAW_ROOT).")
    parser.add_argument("--processed-root", help="Processed tree (env PROCESSED_ROOT).")
    parser.add_argument("--version", default=date.today().isoformat(), help="Version in the file name.")
    args = parser.parse_args()
    roots = DataRoots.from_env(args.raw_root, args.processed_root)
    print(gmt_master.build(roots, args.version))


if __name__ == "__main__":
    main()
