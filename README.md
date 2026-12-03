# FASTMIP Phase 3

FASTMIP Phase 3 evaluates how far regional climate emulators can be trusted when global warming peaks and then declines (overshoot) or levels off (stabilization). Most emulators are trained on scenarios in which warming only rises, so their behavior along these pathways is largely untested. The evaluation proceeds in three stages. Stage 1 trains and tests idealized emulators on the same Earth system model (ESM) simulations. Stage 2 drives the emulators of the participating groups with ESM global temperature and compares their output with the ESM simulations. Stage 3 drives the same emulators with FaIR scenarios for which no ESM simulation exists.

This repository serves two audiences. The folder `group_kit/` holds the self-contained tools that participating modeling groups use to write and check their submissions. The rest of the code, in `src/fastmip/` and `scripts/`, is the processing and evaluation pipeline of the coordinating team: it downloads and regrids ESM output, builds the driver tables, fits the idealized emulators of Stage 1, and scores the submitted emulators.

## Quick start for modeling groups

A participating group needs only the folder `group_kit/`, which does not depend on the rest of the repository. Its `README.md` lists the requested products, specifies the file format, and answers common questions. The kit provides three tools:

- `fastmip_postprocess.py` converts the realizations of an emulator into the statistics files, with the required names, folders, regions, and precipitation transform.
- `fastmip_check.py` tests a folder or a single file against the format rules in `spec.json` and prints one line for each problem it finds. An exit code of 0 means that every file passes. The same check runs on every upload.
- `fastmip_sanity_check.ipynb` plots the content of the files (global temperature against the driver, regional quantile series, and grid-cell maps) for an inspection by eye. A file that passes the format check can still hold wrong values, and the notebook supports this second look.

The two scripts require only NumPy, xarray, and netCDF4. The notebook also requires Matplotlib and ipywidgets.

## Repository layout

| Folder | Contents |
|---|---|
| `group_kit/` | Submission tools for the participating groups (see above). |
| `src/fastmip/` | The `fastmip` Python package: the ESM data pipeline (`esm`), the idealized emulators of Stage 1 (`stage1`), the scoring of Stage 2 (`stage2`), the submission reader (`ingest`), and the figure tools (`viz`). |
| `scripts/` | Command-line scripts that build the driver tables, the notebooks, and diagnostic tables. |
| `figures/scripts/` | One script per interactive figure. Each script writes a standalone HTML page into `figures/`. |
| `notebooks/` | Exploratory notebooks on the Stage 1 fits and the global temperature drivers, stored without outputs. |
| `tests/` | Unit tests. The tests in `tests/kit/` cover the group kit. |

The analysis scripts create a `results/` folder in the working copy when they run.

## Setup and configuration

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.13. The command `uv sync` creates the environment, and `uv run` executes a command inside it, for example `uv run fastmip-esm --help` or `uv run fastmip-stage1 --help`.

The code reads its data locations from environment variables. To set them, copy `.env.example` to `.env` and replace the placeholder paths. The package reads `.env` when it is first imported, and a variable that is already set in the shell takes precedence over the file. Without either, each location defaults to a folder below `data/` in the working directory.

| Variable | Location |
|---|---|
| `RAW_ROOT` | Raw ESM files downloaded from ESGF and flat10-MIP, with their manifests. |
| `PROCESSED_ROOT` | Regridded member files, ensemble means, anomalies, and derived tables. |
| `CMIP6NG_ROOT` | A read-only copy of the cmip6-ng archive (Brunner et al., 2020), used as a reference. |
| `FASTMIP_ROOT` | The shared FASTMIP folder that holds the Stage 2 and Stage 3 driver tables. |
| `MESMER_OVERSHOOT_ROOT` | A checkout of the MESMER-O code, which provides the package `overshoot_irf`. By default, the code looks for it in a sibling folder of this repository. |

The options `--raw-root` and `--processed-root` of the command-line tools override the first two variables. Processed netCDF files record their sources as `$RAW_ROOT/...` or `$PROCESSED_ROOT/...`, so the files remain valid when the data move.

## Tests

```bash
uv run pytest tests/kit/   # the group kit only
uv run pytest              # the full suite
```

The tests run offline: requests to ESGF are mocked, and the tests that need CDO are skipped when CDO is not installed. The tests ignore `.env`. If the MESMER-O checkout is not a sibling folder of this repository, set `MESMER_OVERSHOOT_ROOT` in the shell before running them.
