"""Write the FASTMIP Phase 3 input table (global GSAT only) from one version of the master table."""

from __future__ import annotations

import argparse

from fastmip.esm.config import DataRoots
from fastmip.stage1 import gmt_master, gmt_view


def main() -> None:
    """Parse the arguments and write the table and its provenance file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", help="Raw tree (env RAW_ROOT).")
    parser.add_argument("--processed-root", help="Processed tree (env PROCESSED_ROOT).")
    parser.add_argument("--version", help="Version of the master table (default: the newest).")
    args = parser.parse_args()
    roots = DataRoots.from_env(args.raw_root, args.processed_root)
    version = args.version or gmt_view.find_master(roots).stem.rsplit("_v", 1)[1]
    print(gmt_master.write_delivery(roots, version))


if __name__ == "__main__":
    main()
