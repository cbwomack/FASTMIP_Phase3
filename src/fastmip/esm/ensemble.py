"""Local-convention netCDF output: members, ensemble means, AR6 means and anomalies.

Ported from the MESMER-O preprocessing script (experiments/preprocess_ensemble_means.py),
which wrote the existing files in processed/ESM and processed/ESM_anom. Names,
dimensions, attributes and encodings follow that script, so new files sit next
to the old ones without a difference in format.
"""

from __future__ import annotations

import os
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from . import config
from .config import DataRoots
from .naming import portable_path, processed_path, split_member

_TIME_CODER = xr.coders.CFDatetimeCoder(use_cftime=True)
_KEEP_COORDS: tuple[str, ...] = ("year", "time", "lat", "lon")


@dataclass(frozen=True)
class Baseline:
    """The files and period whose time mean one member subtracts.

    period None means the full record. With several paths, the baseline is
    the mean of the per-file time means.
    """

    paths: tuple[Path, ...]
    period: tuple[int, int] | None
    kind: str
    description: str


@dataclass(frozen=True)
class Group:
    """The member files that form one ensemble mean, or one single member.

    label is the member (r1i1p1f1) for a per-member group, else the variant
    (i1p1f1). members, archives and baselines hold one entry per path.
    source_files overrides the provenance attribute, for example with the raw
    CMIP files of a member whose path is a temporary CDO output. With roots,
    paths below a root go into the attributes as $RAW_ROOT/... or $PROCESSED_ROOT/...
    """

    variable: str
    model: str
    scenario: str
    label: str
    paths: tuple[Path, ...]
    members: tuple[str, ...]
    per_member: bool
    archives: tuple[str, ...]
    source_archive: str
    baselines: tuple[Baseline, ...] | None = None
    source_files: tuple[str, ...] = ()
    extra_attrs: Mapping[str, str] = field(default_factory=dict)
    roots: DataRoots | None = None

    @property
    def kind(self) -> str:
        """Return the file-name tag: "member" or "ensmean"."""
        return "member" if self.per_member else "ensmean"


def _clean(da: xr.DataArray) -> xr.DataArray:
    """Drop every coordinate except year, time, lat and lon."""
    return da.drop_vars([c for c in da.coords if c not in _KEEP_COORDS])


def open_annual(path: Path, variable: str) -> xr.DataArray:
    """Open one annual file as a (year, lat, lon) DataArray.

    The input is a CF file with a time axis (CDO or cmip6-ng output) or a
    local-convention file with an integer year axis.
    """
    with xr.open_dataset(path, decode_times=_TIME_CODER) as ds:
        da = ds[variable].load()
    if "time" in da.dims:
        years = da["time"].dt.year.values
        da = da.assign_coords(time=years).rename(time="year")
    return _clean(da)


def open_monthly(path: Path, variable: str) -> tuple[xr.DataArray, dict[str, Any]]:
    """Open one monthly CF file; return the (time, lat, lon) data and the time encoding."""
    with xr.open_dataset(path, decode_times=_TIME_CODER) as ds:
        da = ds[variable].load()
        enc = {k: v for k, v in ds["time"].encoding.items() if k in ("units", "calendar")}
    da = _clean(da)
    # Drop references to variables that _clean removed (height, time_bnds).
    da.encoding = {}
    da["time"].attrs.pop("bounds", None)
    da["time"].encoding.pop("bounds", None)
    return da, enc


# Per worker process: one control file serves several groups.
_TIME_MEANS: dict[tuple[Path, str, tuple[int, int] | None], tuple[xr.DataArray, int]] = {}


def time_mean(path: Path, variable: str, period: tuple[int, int] | None) -> tuple[xr.DataArray, int]:
    """Return the (lat, lon) time mean of one annual file over period (or the full record) and its years.

    Raises ValueError when the file does not cover every year of period.
    """
    key = (path, variable, period)
    if key not in _TIME_MEANS:
        da = open_annual(path, variable)
        if period is not None:
            da = da.sel(year=slice(*period))
            expected = period[1] - period[0] + 1
            if da.sizes["year"] != expected:
                raise ValueError(f"{path.name} covers {da.sizes['year']} of the {expected} years {period}.")
        _TIME_MEANS[key] = (da.mean("year"), da.sizes["year"])
    return _TIME_MEANS[key]


def baseline_field(baseline: Baseline, variable: str) -> xr.DataArray:
    """Return the (lat, lon) field that one member subtracts: the length-weighted mean of the file means."""
    means = [time_mean(p, variable, baseline.period) for p in baseline.paths]
    total = sum(n for _, n in means)
    return sum((m * (n / total) for m, n in means[1:]), means[0][0] * (means[0][1] / total))


def _history() -> str:
    return f"{time.strftime('%Y-%m-%d')}: fastmip_esm (FASTMIP Phase 3 ESM pipeline)"


def _global_attrs(group: Group, anomaly: bool) -> dict[str, str]:
    what = "Single member" if group.per_member else "Ensemble mean"
    archives = list(dict.fromkeys(group.archives))
    attrs = {
        "title": f"{what} of {group.variable}{' anomaly' if anomaly else ''} for "
                 f"{group.model} {group.scenario} {group.label}",
        "source_id": group.model,
        "experiment_id": group.scenario,
        "variant": group.label[group.label.index("i"):],
        "members": ",".join(group.members),
        "source_files": ",".join(portable_path(p, group.roots) for p in (group.source_files or group.paths)),
        "source_archive": group.source_archive,
        "member_archives": ",".join(f"{m}:{a}" for m, a in zip(group.members, group.archives)),
        "citation": " ".join(config.CITATIONS.get(a, "") for a in archives).strip(),
        "history": _history(),
    }
    attrs.update(group.extra_attrs)
    return attrs


def ensemble_mean(group: Group, anomaly: bool = False) -> xr.Dataset:
    """Average the group's annual members, and count the members present each year.

    Members differ in record length, so the concat takes the union of years
    and the mean skips NaN. With anomaly, each member first subtracts its
    own baseline field.
    """
    arrays = [open_annual(path, group.variable) for path in group.paths]
    attrs = dict(arrays[0].attrs)
    if anomaly:
        if group.baselines is None:
            raise ValueError(f"Group {group.model} {group.scenario} {group.label} has no baselines.")
        arrays = [a - baseline_field(b, group.variable) for a, b in zip(arrays, group.baselines)]
        attrs["long_name"] = f"{attrs.get('long_name', group.variable)} anomaly"
    stacked = xr.concat(arrays, dim=pd.Index(list(group.members), name="member"), join="outer")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = stacked.mean("member", skipna=True)
    mean.attrs = attrs
    n_members = stacked.notnull().any(("lat", "lon")).sum("member").astype("int16")
    n_members.attrs["long_name"] = "number of ensemble members present in this year"

    ds = xr.Dataset({group.variable: mean, "n_members": n_members})
    ds.attrs = _global_attrs(group, anomaly)
    if anomaly:
        assert group.baselines is not None
        ds.attrs["anomaly_baselines"] = "; ".join(
            f"{m}: {b.description}" for m, b in zip(group.members, group.baselines)
        )
        ds.attrs["anomaly_baseline_files"] = ",".join(
            sorted({portable_path(p, group.roots) for b in group.baselines for p in b.paths}))
    return ds


def monthly_member(group: Group) -> tuple[xr.Dataset, dict[str, Any]]:
    """Return one monthly member as a local-convention dataset with a CF time axis, and its time encoding."""
    if not group.per_member or len(group.paths) != 1:
        raise ValueError("Monthly files hold single members only.")
    da, time_encoding = open_monthly(group.paths[0], group.variable)
    n_members = da.notnull().any(("lat", "lon")).astype("int16")
    n_members.attrs["long_name"] = "number of ensemble members present in this month"
    ds = xr.Dataset({group.variable: da, "n_members": n_members})
    ds.attrs = _global_attrs(group, anomaly=False)
    return ds, time_encoding


def default_regions() -> Any:
    """Return regionmask ar6.all (58 regions); the first call downloads the shapefile."""
    import regionmask

    return regionmask.defined_regions.ar6.all


def ar6_mean(ds: xr.Dataset, variable: str, regions: Any = None) -> xr.Dataset:
    """Average a gridded dataset over each region.

    Each cell weighs by its fractional overlap with the region times
    cos(latitude), the area of a regular lat-lon cell. regions defaults to
    regionmask ar6.all.
    """
    regions = regions if regions is not None else default_regions()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fraction = regions.mask_3D_frac_approx(ds.lon, ds.lat)
    weights = (fraction * np.cos(np.deg2rad(ds.lat))).fillna(0.0)
    regional = ds[variable].weighted(weights).mean(("lat", "lon"), keep_attrs=True)
    regional = regional.drop_vars(
        [c for c in regional.coords if c not in ("year", "time", "region", "abbrevs", "names")])

    out = xr.Dataset({variable: regional, "n_members": ds["n_members"]})
    out.attrs = {**ds.attrs, "regions": regions.name,
                 "region_weighting": "fractional overlap (mask_3D_frac_approx) x cos(lat)"}
    return out


MASKED_SPATIAL = "AR6LO"  # folder and file tag of the land-ocean separated region means


def masked_region_mean(ds: xr.Dataset, variable: str, mask: xr.Dataset | None = None) -> xr.Dataset:
    """Average a gridded dataset over the land-ocean separated regions of the group kit mask.

    Land regions use land cells only and ocean regions ocean cells only (61 entries; the
    global means of the mask are left out). Same layout as ar6_mean.
    """
    from fastmip import kit

    mask = mask if mask is not None else kit.load_mask()
    keep = ~mask["region"].str.startswith("GLOBAL")
    weights = mask["weights"].isel(region=keep.values)
    if not (np.allclose(ds.lat, mask.lat) and np.allclose(ds.lon, mask.lon)):
        raise ValueError("grid differs from the mask grid")
    weights = weights.assign_coords(lat=ds.lat.values, lon=ds.lon.values)
    regional = ds[variable].weighted(weights).mean(("lat", "lon"), keep_attrs=True)
    regional = regional.assign_coords(abbrevs=("region", weights["region"].values), names=("region", weights["region_name"].values),
                                      region=np.arange(weights.sizes["region"]))
    regional = regional.drop_vars([c for c in regional.coords if c not in ("year", "time", "region", "abbrevs", "names")])
    out = xr.Dataset({variable: regional} | ({"n_members": ds["n_members"]} if "n_members" in ds else {}))
    out.attrs = {**ds.attrs, "regions": "AR6 reference regions, land and ocean separated (group_kit mask)",
                 "region_weighting": f"{mask.attrs['land_rule']}; {mask.attrs['region_rule']}; x cos(lat)"}
    return out


def write(ds: xr.Dataset, path: Path, variable: str, time_encoding: Mapping[str, Any] | None = None) -> None:
    """Write through a temp file and rename, so a crash leaves no partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".nc.tmp")
    encoding: dict[str, dict[str, Any]] = {variable: {"dtype": "float32", "zlib": True, "complevel": 4}}
    if time_encoding and "time" in ds.coords:
        encoding["time"] = {**time_encoding, "dtype": "float64"}
    ds.to_netcdf(tmp, encoding=encoding)
    os.replace(tmp, path)


# --------------------------------------------------------------------------
# Anomaly baselines, found in the processed tree
# --------------------------------------------------------------------------


def member_files(roots: DataRoots, variable: str, model: str, scenario: str) -> dict[str, Path]:
    """Return {member: path} of the annual g025 member files of one scenario."""
    directory = processed_path(roots, variable, "ann", "g025", model, scenario, "x", "member").parent
    out = {}
    for path in sorted(directory.glob(f"{variable}_ann_{model}_{scenario}_*_member_g025.nc")):
        out[path.name.split("_")[4]] = path
    return out


def archive_label(path: Path) -> str:
    """Return "cmip6-ng" or "ESGF" from the provenance attributes of a processed file."""
    with xr.open_dataset(path, decode_times=False) as ds:
        sources = str(ds.attrs.get("source_files", ""))
    return config.CMIP6NG_ARCHIVE if "cmip6-Next_Generation" in sources else config.ESGF_ARCHIVE


def baseline_for(roots: DataRoots, variable: str, model: str, scenario: str, member: str,
                 reference: tuple[int, int] = config.REFERENCE_PERIOD) -> Baseline:
    """Choose the anomaly baseline of one member, with the rules of the existing ESM_anom files.

    - piControl and esm-piControl: their own full-record mean;
    - historical and SSPs: the member's own historical over reference, else
      the mean of the historical members of its variant, else the historical
      member of the same realization with another forcing index. esm-hist
      and esm-ssp* follow the same rule with esm-hist (config.historical_for);
    - DAMIP runs: hist-X its own hist-X over reference, ssp245-X the hist-X
      member of its realization (config.damip_parent), else the mean of the
      hist-X members of its variant;
    - idealized runs (abrupt-*, 1pctCO2, esm-1pctCO2, esm-1pct-brch-*): the
      full-record mean of the control members of the same variant. The
      control is esm-piControl for emission-driven runs (esm-*), else
      piControl. With several members, each member's mean weighs by its
      number of years. A model in config.CONTROL_SOURCES takes the control
      of the other model version named there. A model in
      config.EARLY_BASELINES takes the first years of its own member of the
      experiment named there.
    """
    realization, variant = split_member(member)
    start, end = reference

    if scenario in config.CONTROLS:
        own = member_files(roots, variable, model, scenario).get(member)
        if own is None:
            raise ValueError(f"No {scenario} {member} file for {model} {variable}.")
        return Baseline((own,), None, f"own {scenario}",
                        f"own {scenario} full-record mean ({archive_label(own)})")

    parent = config.damip_parent(scenario)
    if parent is not None:  # before the SSP rule: ssp245-GHG descends from hist-GHG, not historical
        runs = {m: p for m, p in member_files(roots, variable, model, parent).items()
                if split_member(m)[1] == variant}
        if member in runs:
            return Baseline((runs[member],), reference, f"own {parent}",
                            f"own {parent} {member} {start}-{end} ({archive_label(runs[member])})")
        if runs:
            paths = tuple(runs.values())
            return Baseline(paths, reference, f"{parent} variant mean",
                            f"{parent} {variant} mean of {len(paths)} members {start}-{end} "
                            f"({archive_label(paths[0])})")
        raise ValueError(f"No {parent} {variant} baseline for {model} {scenario} {member}.")

    history = config.historical_for(scenario)
    if history is not None:
        hist = {m: p for m, p in member_files(roots, variable, model, history).items()
                if split_member(m)[1] == variant}
        if member in hist:
            path = hist[member]
            return Baseline((path,), reference, f"own {history}",
                            f"own {history} {member} {start}-{end} ({archive_label(path)})")
        if hist:
            paths = tuple(hist.values())
            return Baseline(paths, reference, f"{history} variant mean",
                            f"{history} {variant} mean of {len(paths)} members {start}-{end} "
                            f"({archive_label(paths[0])})")
        # Same realization, i and p, other forcing index: the ancestor of ACCESS-ESM1-5
        # ssp534-over f2 (< ssp585 f1 < historical f1).
        ancestors = {m: p for m, p in member_files(roots, variable, model, history).items()
                     if split_member(m)[0] == realization
                     and _without_forcing(split_member(m)[1]) == _without_forcing(variant)}
        if len(ancestors) == 1:
            (parent, path), = ancestors.items()
            return Baseline((path,), reference, f"own {history}",
                            f"own-realization {history} {parent} {start}-{end}, forcing index differs "
                            f"from {variant} ({archive_label(path)})")
        raise ValueError(f"No {history} {variant} baseline for {model} {scenario} {member}.")

    if config.IDEALIZED_RE.match(scenario):
        early = config.EARLY_BASELINES.get(model)
        if early is not None:
            path = member_files(roots, variable, model, early.experiment).get(member)
            if path is None:
                raise ValueError(f"No {early.experiment} {member} as baseline for {model} {scenario}.")
            first = int(open_annual(path, variable)["year"][0])
            period = (first, first + early.years - 1)
            return Baseline((path,), period, f"first {early.years} years of own {early.experiment}",
                            f"own {early.experiment} {member} {period[0]}-{period[1]}, no control of this model "
                            f"version ({archive_label(path)})")
        name = config.control_for(scenario)
        source = config.CONTROL_SOURCES.get(model)
        if source is not None:
            borrowed = tuple(p for m, p in member_files(roots, variable, source.model, name).items()
                             if split_member(m)[1] == source.variant)
            if not borrowed:
                raise ValueError(f"No {name} {source.variant} of {source.model} as baseline for {model} {scenario}.")
            return Baseline(borrowed, None, f"{name} of {source.model}",
                            f"{name} {source.variant} of {source.model}, another model version, full-record mean of "
                            f"{len(borrowed)} members ({archive_label(borrowed[0])})")
        runs = member_files(roots, variable, model, name)
        control = tuple(p for m, p in runs.items() if split_member(m)[1] == variant)
        label, note = variant, ""
        if not control:
            # Same i and p, other forcing index (ACCESS-ESM1-5 flat10 f2/f3 vs esm-piControl f1).
            same_ip = {m: p for m, p in runs.items() if _without_forcing(split_member(m)[1]) == _without_forcing(variant)}
            control = tuple(same_ip.values())
            if control:
                label = ",".join(sorted({split_member(m)[1] for m in same_ip}))
                note = f", forcing index differs from {variant}"
        if control:
            weighting = ", length-weighted" if len(control) > 1 else ""
            return Baseline(control, None, f"{name} variant mean",
                            f"{name} {label} full-record mean of {len(control)} members{weighting}{note} "
                            f"({archive_label(control[0])})")
        raise ValueError(f"No {name} {variant} baseline for {model} {scenario} {member}.")

    raise ValueError(f"No anomaly rule for scenario {scenario}.")


def _without_forcing(variant: str) -> str:
    """Return i1p1 for i1p1f2."""
    return variant.rsplit("f", 1)[0]


def with_baselines(group: Group, roots: DataRoots) -> Group:
    """Return the group with one baseline per member; raise ValueError if one is missing."""
    baselines = tuple(baseline_for(roots, group.variable, group.model, group.scenario, m)
                      for m in group.members)
    return replace(group, baselines=baselines, roots=roots)


def per_member_groups(group: Group) -> list[Group]:
    """Split an ensemble group into single-member groups."""
    return [
        replace(group, label=member, paths=(group.paths[i],), members=(member,), per_member=True,
                archives=(group.archives[i],), source_files=(),
                baselines=None if group.baselines is None else (group.baselines[i],))
        for i, member in enumerate(group.members)
    ]


def same_variant(members: Sequence[str]) -> dict[str, list[str]]:
    """Group member labels by variant."""
    out: dict[str, list[str]] = {}
    for m in sorted(members, key=lambda m: (split_member(m)[1], int(split_member(m)[0][1:]))):
        out.setdefault(split_member(m)[1], []).append(m)
    return out
