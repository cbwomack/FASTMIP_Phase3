"""Write group_kit/ar6_mask_g025.nc: land mask and region weights on the 2.5 degree grid.

Land: Natural Earth 1:110m land fraction above 1/3 (the MESMER rule), Antarctica included.
Regions: a cell belongs to the AR6 region that holds its centre. Land regions keep their land
cells, ocean regions their ocean cells. CAR, MED and SEA have a land entry and an ocean entry.

    uv run python scripts/build_group_mask.py
"""

from __future__ import annotations

import numpy as np
import regionmask
import xarray as xr

from fastmip import kit, paths

LAND_FRACTION_MIN = 1 / 3
OCEAN_SUFFIX = "_OCEAN"


def build() -> xr.Dataset:
    """Return the mask dataset: land, land_fraction and weights(region, lat, lon)."""
    grid = kit.load_spec()["grid"]
    lat = xr.DataArray(grid["lat_first"] + grid["step"] * np.arange(grid["n_lat"]), dims="lat", name="lat")
    lon = xr.DataArray(grid["lon_first"] + grid["step"] * np.arange(grid["n_lon"]), dims="lon", name="lon")
    regionmask.set_options(cache_dir=str(paths.REGIONMASK_CACHE))
    fraction = regionmask.defined_regions.natural_earth_v5_0_0.land_110.mask_3D_frac_approx(lon, lat).squeeze(drop=True)
    land = (fraction > LAND_FRACTION_MIN).values
    ar6 = regionmask.defined_regions.ar6
    number = ar6.all.mask(lon, lat).values  # region number of the cell centre, NaN outside every region
    index = {abbrev: i for i, abbrev in zip(ar6.all.numbers, ar6.all.abbrevs)}
    both = set(ar6.land.abbrevs) & set(ar6.ocean.abbrevs)
    long_name = dict(zip(ar6.all.abbrevs, ar6.all.names))
    names: list[str] = []
    long_names: list[str] = []
    masks: list[np.ndarray] = []
    for abbrevs, surface, suffix in ((ar6.land.abbrevs, land, ""), (ar6.ocean.abbrevs, ~land, OCEAN_SUFFIX)):
        for abbrev in abbrevs:
            names.append(abbrev + (suffix if abbrev in both else ""))
            masks.append((number == index[abbrev]) & surface)
            long_names.append(long_name[abbrev] + (" (ocean part)" if abbrev in both and suffix else ""))
    names += ["GLOBAL", "GLOBAL_LAND", "GLOBAL_OCEAN"]
    masks += [np.ones_like(land), land, ~land]
    long_names += ["Global", "Global land", "Global ocean"]
    area = np.cos(np.deg2rad(lat.values))[:, None]
    weights = np.stack(masks).astype("float32") * area.astype("float32")
    return xr.Dataset(
        {
            "weights": (("region", "lat", "lon"), weights, {"long_name": "cell weight in the region mean (cos(lat) inside, 0 outside)"}),
            "land": (("lat", "lon"), land.astype("int8"), {"long_name": "1 = land cell, 0 = ocean cell"}),
            "land_fraction": (("lat", "lon"), fraction.values.astype("float32"), {"units": "1"}),
        },
        coords={"region": names, "region_name": ("region", long_names), "lat": lat.values, "lon": lon.values},
        attrs={
            "title": "FASTMIP Phase 3 land mask and region weights, 2.5 degree grid",
            "land_rule": "Natural Earth v5.0.0 1:110m land fraction > 1/3 (regionmask mask_3D_frac_approx)",
            "region_rule": "AR6 reference region of the cell centre; land regions: land cells; ocean regions: ocean cells; "
                           "CAR, MED, SEA: land entry and <name>_OCEAN entry",
            "regionmask_version": regionmask.__version__,
        },
    )


def main() -> None:
    """Build the mask, check it against the region list of the spec, write it."""
    ds = build()
    expected = kit.load_spec()["regions"]
    if list(ds["region"].values) != expected:
        raise SystemExit(f"region list differs from spec.json: {sorted(set(ds['region'].values) ^ set(expected))}")
    target = paths.GROUP_KIT / kit.load_spec()["mask_file"]
    ds.to_netcdf(target, encoding={name: {"zlib": True, "complevel": 4} for name in ds.data_vars})
    cells = (ds["weights"] > 0).sum(("lat", "lon"))
    print(f"wrote {target}: {ds.sizes['region']} regions, {int(ds['land'].sum())} land cells, "
          f"smallest regions {dict(zip(cells.sortby(cells)['region'].values[:4].tolist(), cells.sortby(cells).values[:4].tolist()))}")


if __name__ == "__main__":
    main()
