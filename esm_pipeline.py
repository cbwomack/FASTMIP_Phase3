#!/usr/bin/env python
"""Shim for the FASTMIP Phase 3 ESM pipeline; the code lives in the fastmip_esm package.

    python esm_pipeline.py <search|download|validate|process|inspect> --help
"""

from fastmip_esm.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
