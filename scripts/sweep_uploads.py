"""Check new uploads in the FASTMIP upload folder and sort them into accepted/ and rejected/.

    uv run python scripts/sweep_uploads.py [--incoming DIR] [--quiet-minutes 30] [--apply]

The upload folder comes from --incoming or the environment variable FASTMIP_INCOMING. Without
--apply the script only prints what it would do. A file is checked once nothing in its folder has
changed for --quiet-minutes (an upload may still be running). Files move by rename to
<incoming>/../accepted/<same path> or <incoming>/../rejected/<same path>; a rejected file gets a
<name>.REPORT.txt beside it. Nothing is deleted and nothing is overwritten.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

from fastmip import kit


def quiet(folder: Path, minutes: float, now: float) -> bool:
    """Return True if no file in the folder changed during the last `minutes`."""
    newest = max((f.stat().st_mtime for f in folder.iterdir() if f.is_file()), default=0.0)
    return now - newest >= minutes * 60


def sweep(incoming: Path, spec: dict[str, Any], quiet_minutes: float = 30, apply: bool = False,
          now: float | None = None) -> list[tuple[Path, str, list[tuple[str, str]]]]:
    """Check each quiet .nc file below `incoming`; return (file, verdict, failures) and move files if `apply`."""
    checker = kit.load_checker()
    incoming = incoming.resolve()
    now = time.time() if now is None else now
    out = []
    for path in sorted(incoming.rglob("*.nc")):
        if not quiet(path.parent, quiet_minutes, now):
            out.append((path, "waiting", []))
            continue
        failures = checker.check_file(path, spec)
        verdict = "rejected" if failures else "accepted"
        out.append((path, verdict, failures))
        if not apply:
            continue
        target = incoming.parent / verdict / path.relative_to(incoming)
        if target.exists():
            out[-1] = (path, "kept (target exists)", failures)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        # rename only: no copy, so no extra disk space and no half-moved file
        if os.stat(target.parent).st_dev != os.stat(path).st_dev:
            raise RuntimeError(f"{target.parent} is on another file system than {path}; refusing to copy")
        path.rename(target)
        if failures:
            lines = [f"[{rule}] {message}" for rule, message in failures]
            report = [f"FASTMIP Phase 3 format check, spec {spec['spec_version']}", f"File: {path.relative_to(incoming)}",
                      "Rejected. Fix the points below, run fastmip_check.py, and upload again.", *lines]
            target.with_name(target.name + ".REPORT.txt").write_text("\n".join(report) + "\n")
    return out


def main() -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--incoming", type=Path, default=os.environ.get("FASTMIP_INCOMING"))
    parser.add_argument("--quiet-minutes", type=float, default=30)
    parser.add_argument("--apply", action="store_true", help="move the files (default: dry run)")
    args = parser.parse_args()
    if not args.incoming or not Path(args.incoming).is_dir():
        parser.error("give --incoming or set FASTMIP_INCOMING to the upload folder")
    results = sweep(Path(args.incoming), kit.load_spec(), args.quiet_minutes, args.apply)
    for path, verdict, failures in results:
        print(f"{verdict:9s} {path}" + "".join(f"\n            [{rule}] {message}" for rule, message in failures))
    counts = {v: sum(1 for _, verdict, _ in results if verdict == v) for v in sorted({r[1] for r in results})}
    print(("moved: " if args.apply else "dry run: ") + (", ".join(f"{n} {v}" for v, n in counts.items()) or "no files"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
