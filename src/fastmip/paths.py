"""Repository paths used by the internal code (results and caches; data roots are in fastmip.esm.config).

Importing this module loads the local `.env` file of the repository (see `load_local_env`).
"""

from __future__ import annotations

import os
from pathlib import Path


def find_repo_root() -> Path:
    """Return the repository root: env FASTMIP_REPO, else the first parent that holds pyproject.toml."""
    env = os.environ.get("FASTMIP_REPO")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("Repository root not found; set FASTMIP_REPO.")


REPO_ROOT: Path = find_repo_root()
RESULTS_STAGE1: Path = REPO_ROOT / "results" / "stage1"
REGIONMASK_CACHE: Path = REPO_ROOT / ".cache" / "regionmask"
GROUP_KIT: Path = REPO_ROOT / "group_kit"


def load_local_env(path: Path | None = None) -> dict[str, str]:
    """Read KEY=value lines from a `.env` file into os.environ without overriding variables already set.

    With path None the file is REPO_ROOT/.env, and nothing is read under pytest or with
    FASTMIP_NO_DOTENV=1, so tests see the generic defaults. Blank lines, `#` comments and an
    `export ` prefix are skipped; matching outer quotes are stripped. Values stay raw (no `~`
    expansion); the readers expand them. Returns the pairs parsed from the file.
    """
    if path is None:
        if "PYTEST_CURRENT_TEST" in os.environ or os.environ.get("FASTMIP_NO_DOTENV") == "1":
            return {}
        path = REPO_ROOT / ".env"
    if not path.is_file():
        return {}
    pairs: dict[str, str] = {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        pairs[key] = value
        os.environ.setdefault(key, value)
    return pairs


load_local_env()
