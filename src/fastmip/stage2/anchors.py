"""The two Stage 1 anchors as regional statistics files that `fastmip.ingest` reads like any submission.

Pattern scaling (lower anchor) and the best idealized form (upper anchor: memory kernel on GMT with
aerosol optical depth where the run has it, else the memory kernel alone) are read from the Stage 1
fit files (`results/stage1/fits/<esm>_<run>_<var>.nc`, variable `fitted`). Both are fitted in sample
on the scored ESM run: they have no realisations, no quantiles and no grid-cell product, only the
regional mean. The year axis and, for pr, the reference climatology come from the truth file of the
same ESM and scenario, so the anchors and the truth differ only by the fit.

    <root>/<model>/<var>/<scenario>_ESM/<var>_<scenario>_<model>_regional_quantiles-by-ESM.nc
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from fastmip import ingest, paths
from fastmip.stage1 import forms
from fastmip.stage2 import truth as truth_mod

PATTERN_SCALING = "idealized-pattern-scaling"
BEST_FORM = "idealized-best-form"
LABELS: dict[str, str] = {PATTERN_SCALING: "Pattern scaling, in sample", BEST_FORM: "Best idealized form, in sample"}
FORM_TEXT: dict[str, str] = {forms.PS: "pattern scaling on GMT", forms.IRF: "memory kernel on GMT",
                             forms.IRF_AOD: "memory kernel on GMT with regional aerosol optical depth"}
FOLDER = "stage2_anchors"
NOTE = ("Stage 1 idealized emulator, fitted in sample on the scored ESM run itself. Mean only: no realisations, "
        "no quantiles, no std, no grid-cell product. Not an operational emulator.")


def best_form(form_names: list[str]) -> str:
    """Return the upper anchor of a fit file: IRF+AOD where it exists, else IRF (Stage 1 residual ceiling)."""
    return forms.IRF_AOD if forms.IRF_AOD in form_names else forms.IRF


def emulators(root: Path) -> tuple[ingest.Emulator, ingest.Emulator]:
    """Return the two anchors as emulators below root (pattern scaling, best form)."""
    return tuple(ingest.Emulator(name, root / name, LABELS[name], in_sample=True) for name in (PATTERN_SCALING, BEST_FORM))


def anchor_series(fit: xr.Dataset, truth: xr.Dataset, form: str) -> tuple[np.ndarray, np.ndarray, int]:
    """Return years, the fitted series (year, region) in the units of the spec, and the count of clipped values.

    The years move by the truth's year offset of the ESM. pr is clipped at 0 mm/day before the log ratio
    (pattern scaling can fall below 0 in dry regions).
    """
    esm, variable = fit.attrs["esm"], fit.attrs["variable"]
    t = truth.sel(esm=esm)
    years = fit["year"].values + int(t["year_offset"])
    values = fit["fitted"].sel(form=form).transpose("year", "region").values.astype(float)
    if list(fit["abbrevs"].values) != list(t["region"].values):
        raise ValueError(f"The regions of the {esm} fit differ from the truth.")
    keep = years <= int(truth["year"].max())  # the truth stops at the last year of the spec
    years, values = years[keep], values[keep]
    clipped = 0
    if variable == "pr":
        clipped = int((values < 0).sum())
        values = truth_mod.to_log_ratio(np.clip(values, 0.0, None), t["pr_clim"].values)
    return years, values, clipped


def write_all(root: Path, truth_root: Path, fits: Path = paths.RESULTS_STAGE1 / "fits") -> pd.DataFrame:
    """Write both anchors for every Stage 1 fit with a truth file; return one row per ESM, run, variable and anchor."""
    rows: list[dict] = []
    collected: dict[tuple[str, str, str], list[tuple[str, np.ndarray, np.ndarray, str]]] = {}
    for path in sorted(fits.glob("*.nc")):
        if path.stem.endswith("_surrogates"):
            continue
        with xr.open_dataset(path) as fit:
            fit = fit.load()
        esm, scenario, variable = fit.attrs["esm"], fit.attrs["run"], fit.attrs["variable"]
        truth = ingest.load_truth(truth_root, variable, scenario)
        if truth is None or esm not in truth["esm"].values:
            rows.append({"esm": esm, "scenario": scenario, "variable": variable, "error": "no truth"})
            continue
        best = best_form(list(fit["form"].values))
        for model, form in ((PATTERN_SCALING, forms.PS), (BEST_FORM, best)):
            years, values, clipped = anchor_series(fit, truth, form)
            collected.setdefault((model, scenario, variable), []).append((esm, years, values, form))
            rows.append({"esm": esm, "scenario": scenario, "variable": variable, "anchor": model, "form": form,
                         "first_year": int(years[0]), "last_year": int(years[-1]), "clipped_pr_values": clipped})
    attrs = {"emulator_kind": "idealized, in sample", "in_sample": 1, "n_realisations": 1, "note": NOTE,
             "source": "results/stage1/fits (fastmip.stage1)"}
    for (model, scenario, variable), items in collected.items():
        regions = ingest.load_truth(truth_root, variable, scenario)["region"].values
        write_statistics(root, model, variable, scenario, [(e, y, v, FORM_TEXT[f]) for e, y, v, f in items],
                         regions, attrs)
    return pd.DataFrame(rows)


def write_statistics(root: Path, model: str, variable: str, scenario: str,
                     items: list[tuple[str, np.ndarray, np.ndarray, str]], regions: np.ndarray, attrs: dict,
                     extra: dict[str, tuple[str, list[np.ndarray]]] | None = None,
                     source: str = "fastmip.stage2.anchors") -> Path:
    """Write the mean-only regional statistics file of one anchor, scenario and variable; return its path.

    items holds (esm, years, values (year, region) in the units of the spec, form text) per ESM, on the
    union of their years. extra adds float variables on the same axes, name -> (units, one array per item);
    `fastmip.ingest.load_regional` ignores them. attrs follow the emulator name in the global attributes.
    """
    years = np.unique(np.concatenate([y for _, y, _, _ in items]))

    def stack(arrays: list[np.ndarray]) -> np.ndarray:
        data = np.full((len(items), len(years), len(regions)), np.nan, dtype=np.float32)
        for i, ((_, y, _, _), v) in enumerate(zip(items, arrays)):
            data[i, np.searchsorted(years, y)] = v
        return data

    dims = ("esm", "year", "region")
    ds = xr.Dataset({f"{variable}_mean": (dims, stack([v for _, _, v, _ in items])),
                     "form": ("esm", [f for *_, f in items])},
                    coords={"esm": [e for e, *_ in items], "year": years.astype(np.int32), "region": regions})
    ds[f"{variable}_mean"].attrs = {"units": "K" if variable == "tas" else "1"}
    if variable == "pr":
        ds["pr_mean"].attrs |= {"epsilon_mm_day": truth_mod.EPSILON, "log_base": 10,
                                "reference_period": "the ESM reference climatology of the truth file (pr_clim)"}
    for name, (units, arrays) in (extra or {}).items():
        ds[name] = (dims, stack(arrays))
        ds[name].attrs = {"units": units}
    ds.attrs = {"emulator": model, **attrs, "history": f"{pd.Timestamp.today():%Y-%m-%d}: {source}"}
    path = ingest.statistics_path(ingest.Emulator(model, root / model), variable, scenario)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path, encoding={k: {"zlib": True, "complevel": 4} for k in (f"{variable}_mean", *(extra or {}))})
    return path
