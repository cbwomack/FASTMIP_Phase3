# FASTMIP Phase 3: submission kit

This folder contains everything you need to write your submission files and to check them before upload. Groups store their raw model output in many different formats, so rather than doing this processing by hand, I recommend giving this README and `spec.json` to an LLM of your choice and asking it to adapt your output for `fastmip_postprocess.py`. You may also write the statistics files directly with your own code if you'd rather do that, provided that they pass `fastmip_check.py`.

| File | Purpose |
|---|---|
| `spec.json` | The format rules |
| `ar6_mask_g025.nc` | Land mask and region weights on the 2.5° grid |
| `fastmip_postprocess.py` | Turns your realisations into the statistics files |
| `fastmip_check.py` | Checks your files against the format rules |
| `fastmip_sanity_check.ipynb` | Plots the content of your files for a check by eye |
| `fastmip_sanity.py` | The code behind that notebook (`SanityChecker`) |

The scripts require only NumPy, xarray, and netCDF4 (`pip install numpy xarray netCDF4`). The notebook additionally requires `matplotlib` and `ipywidgets`.

## Write your files

```bash
python fastmip_postprocess.py --var tas --scenario ssp534-over --model MYEMU --stage ESM \
    --attrs attrs.json --out submission/ CanESM5=canesm5.nc MIROC6=miroc6.nc
```

The script takes one input file per ESM, holding your realisations on the 2.5° grid. For temperature, this file contains `tas(realisation, year, lat, lon)` as an anomaly in K. For precipitation, it contains `pr(realisation, year, lat, lon)` in mm/day together with `pr_clim(lat, lon)`, your reference climatology in mm/day. The file `attrs.json` holds the global attributes that should appear in your output files (question 8). From these inputs, the script writes the grid-cell and regional statistics files with the required names, folders, regions, and precipitation transform.

With `--stage FaIR`, the script also writes the across-ESM files. The realisations in each ESM file are then your FaIR members together with their variability draws, and each file needs the coordinate `fair_config(realisation)`, which gives the FaIR member label of each realisation. The script copies these labels into the global attribute `fair_config` (question 11). If the ESMs have different numbers of realisations, the by-ESM files record the count for each ESM in the coordinate `n_realisations(esm)` (question 10).

You may use your own code instead of this script, as long as the resulting files pass the check below.

## Check your files

```bash
python fastmip_check.py /path/to/<model_name>            # a folder, or one file
python fastmip_check.py /path/to/<model_name> --report report.txt
```

For each problem it finds, the script prints one line that names the file, the rule, the value it found, and the value it expects. An exit code of 0 means that every file passes. We will run the same script on every upload.

## What to deliver

By default, please deliver annual `tas` and `pr` for each ESM and experiment in your driver file. If you plan to submit monthly data, please let me know in advance and add a `month` dimension to your files, and I will adjust the checks accordingly.

| Product | File name | Variables and dimensions | Needed |
|---|---|---|---|
| Grid-cell statistics | `<var>_<scenario>_<model>_gridcell_quantiles-by-ESM.nc` | `<var>`(quantile, esm, year, lat, lon); `<var>_mean` and `<var>_std`(esm, year, lat, lon) | Yes |
| Regional statistics | `<var>_<scenario>_<model>_regional_quantiles-by-ESM.nc` | The same, with `region` in place of `lat`, `lon` | Yes |
| Statistics across ESMs | `..._gridcell_quantiles-across-ESM.nc`, `..._regional_quantiles-across-ESM.nc` | No `esm` dimension | FaIR-driven runs only |
| Selected realisations | `..._<level>_selected-realisations.nc` | `<var>`(esm, realisation, year, …) | Optional |
| Forced response | `..._<level>_forced.nc` | `<var>`(esm, year, …) | Optional, if your emulator separates it |

Files for ESM-driven runs go into the folder `<model_name>/<var_name>/<scenario_name>_ESM/`, and files for FaIR-driven runs go into `<model_name>/<var_name>/<scenario_name>_FaIR/`. The order of the dimensions is free, but their names are fixed.

- **Quantiles**: the coordinate `quantile` holds the 13 fractions 0.01, 0.025, 0.05, 0.10, 0.17, 0.33, 0.50, 0.67, 0.83, 0.90, 0.95, 0.975, 0.99.
- **Grid**: global, at 2.5° resolution, with `lat` from −88.75 to 88.75 (72 values) and `lon` from 1.25 to 358.75 (144 values), giving 72 x 144 cells. Please deliver every cell, over land and ocean alike.
- **Regions**: the coordinate `region` has 64 entries, listed in `spec.json`: the 46 AR6 land regions, the 15 AR6 ocean regions, and `GLOBAL`, `GLOBAL_LAND`, and `GLOBAL_OCEAN`. Land and ocean are kept apart, so a land region is the mean over its land cells only and an ocean region is the mean over its ocean cells only. The three regions that AR6 lists as both land and ocean (CAR, MED, SEA) therefore have a land entry and an ocean entry (`CAR_OCEAN`, `MED_OCEAN`, `SEA_OCEAN`). A cell counts as land if its land fraction exceeds 1/3. Each regional value is the weighted mean over the grid cells, using `weights(region, lat, lon)` from `ar6_mask_g025.nc`. Aggregate each realisation to the regions first and compute the statistics afterwards, because a regional quantile is not the mean of the grid-cell quantiles.
- **ESM names**: the coordinate `esm` spells each ESM as in the driver file (for example, `ACCESS-ESM1-5`).
- **Data type**: float32, compressed with zlib.
- **Missing values**: no value may be missing up to the last driver year of each ESM. The ESM runs of one experiment differ in length, but all ESMs still go into one file, and the values of each ESM after its last driver year are missing (NaN). `spec.json` lists this year for every ESM and experiment under `last_driver_year`, and the check uses it. The postprocessing script handles this for you.

## Questions and answers

1. **Which years?** The year columns of your driver file, stored as integers in a `year` coordinate, up to 2150 (up to 2300 for Tier 2A). The idealised runs (flat10, ZECMIP, esm-1pct-brch, 1pctCO2-cdr) use pseudo-calendar years that start in 1850. These are not calendar years: year 1850 is the first year of the run, and the run is baselined to the preindustrial control (question 2).
2. **Which baseline for tas?** The baseline of the driver. For scenario runs, this is 1850–1900. For idealised runs, it is the preindustrial control, so the driver starts near 0 K. The unit is `K`.
3. **Which ESMs for which experiment?** Only the ESM and experiment pairs in the driver file. Please do not emulate an ESM for an experiment that it did not run.
4. **Which driver for the ESM-driven runs?** The smoothed global temperature in the driver file. This file holds global GSAT only, with no regional, land, or ocean series and no other variable, so your emulator must add its own variability. Name the Stage 2 driver file and its version in the global attribute `ESM_input_version` (for example, `FASTMIP_phase3_input_ESM_GSAT_lowess21_v2026-11-09.csv`). The file also contains `esm-1pct-brch-2000PgC` for `ACCESS-ESM1-5` and `CanESM5`, which the earlier protocol list did not name; please emulate it in the same way as the other experiments.
5. **How is precipitation expressed?** As in Phase 2, as the log-ratio relative to your emulator's own climatology, `log10((pr + eps) / (pr_clim + eps))`, with units `1`. The base 10 and `eps = 0.1 mm/day` are fixed for all groups. For scenario runs, `pr_clim` is the 1850–1900 mean. For idealised runs, use the baseline method of your emulator and describe it in `reference_period`. For regions, first aggregate `pr` and `pr_clim` in mm/day (with area weights) and then take the log-ratio; do not average grid-cell log-ratios. Store `epsilon_mm_day` (0.1), `log_base` (10), and `reference_period` as attributes of the variable. Other values of the base or `eps`, anomalies, and absolute values in kg m-2 s-1 are rejected.
6. **Which scenarios are twins in the FaIR-driven runs?** `HL` pairs with `HL-CTAP`, `ML` with `ML-CTAP`, and `VL` with `VL-CTAP`; `LN` has no twin. Use the same FaIR members and the same random seeds for both runs of a pair, and list the members in the global attribute `fair_config` (question 11).
7. **Is the CMIP7 forcing the same as in Phase 2?** Yes. The global temperatures of `HL`, `ML`, `LN`, and `VL` are identical to those of Phase 2.
8. **Which global attributes?** Every file needs `emulator`, `emulator_version`, `author`, `date`, `n_realisations`, `reference_period`, and `training_declaration`, together with `ESM_input_version` for ESM-driven runs or `fair_input_version` for FaIR-driven runs. FaIR-driven files also need `fair_config` (question 11).
9. **What is the training declaration?** A single, mandatory text attribute. It states the ESMs, scenarios, and member counts that you used for training, validation, and testing, and whether the emulator has seen any overshoot, flat10, ZECMIP, or CDR run.
10. **How many realisations?** At least 200 per ESM and experiment, with the number stated in `n_realisations`. An emulator without internal variability states 1. If the count differs between ESMs, the global attribute gives the smallest count, and the by-ESM files add the integer coordinate `n_realisations(esm)` with the count of each ESM (each count is either 1 or at least 200). The postprocessing script writes both, and the check tests the coordinate whenever it is present.
11. **How do I document the FaIR members?** In the global attribute `fair_config` of every FaIR-driven file, both by-ESM and across-ESM. The attribute is text: the member labels from the `ensemble_member` column of the driver file, separated by commas, one per realisation and in realisation order (for example, `385,1926,2551`). The labels cannot be a coordinate in these files, because the statistics files have no realisation axis. If you use different members for different ESMs, write one block per ESM and separate the blocks with semicolons, as in `CanESM5: 385,1926; MIROC6: 12,7`. The across-ESM files carry the same text as the by-ESM files. An emulator without internal variability (`n_realisations` = 1) gives the one member it used or, if it is driven by a summary of the FaIR ensemble, the name of that series (for example, `median`). Labels must not contain a comma, semicolon, or colon. The check requires the attribute and at least `n_realisations` labels in each list. The postprocessing script writes the attribute from the `fair_config(realisation)` coordinate of your input files and stops if that coordinate is missing. In the optional `selected-realisations` files, you may also keep `fair_config` as a coordinate on the realisation axis.
12. **How do I look at the content of my files?** Open `fastmip_sanity_check.ipynb`, set `SUBMISSION_ROOT`, `MODEL_NAME`, `STAGE` (2 or 3), and `DRIVER_PATH` (the driver file of that stage) in its first code cell, and run all cells. The notebook prints a table of missing values, value ranges, first-year jumps, realisation counts, and FaIR member labels. It then plots your `GLOBAL` tas against the driver (for Stage 3, also the separation of the twin runs), the regional quantile series, and grid-cell maps. A file that passes the format check can still contain wrong values, and the notebook is meant for this second look. Its code is in `fastmip_sanity.py`, which reads `spec.json` and `ar6_mask_g025.nc` from its own folder, so please keep the three files together. The notebook finds this folder when it runs in the kit folder or in a folder above or below it; otherwise, set `FASTMIP_KIT_DIR`. Relative paths are looked up first in the folder where Jupyter runs and then in the kit folder. On a machine without a browser, set `FASTMIP_STATIC=1`. From a script, call `SanityChecker(root, model, stage, driver).show_contract()`, and likewise `show_driver_agreement()`, `show_regional_quantiles()`, and `show_gridcell_maps()`.
