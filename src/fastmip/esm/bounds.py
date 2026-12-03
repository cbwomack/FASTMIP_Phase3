"""Drop the lat/lon cell bounds of a netCDF file before conservative regridding.

CDO remapcon2 uses the cell bounds of the source grid when the file holds
them, and computes the bounds from the cell centres otherwise. ESGF files
hold lat_bnds and lon_bnds; the cmip6-ng native files do not. The two inputs
give regridded fields that differ by up to 1% (CanESM5, MIROC-ES2L), so
`process` removes the bounds and every archive gives the same g025 field.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

BLOCK_STEPS = 240  # time steps copied at once, to bound memory


def bounds_variables(nc: Any) -> list[str]:
    """Return the names of the latitude and longitude bounds variables of an open netCDF4 dataset."""
    names = []
    for var in nc.variables.values():
        if getattr(var, "standard_name", "") in ("latitude", "longitude") or var.name in ("lat", "lon"):
            bnds = getattr(var, "bounds", None)
            if bnds and bnds in nc.variables:
                names.append(str(bnds))
    return sorted(set(names))


def strip_grid_bounds(src: Path, dst: Path) -> list[str]:
    """Write a copy of src without lat/lon bounds to dst; return the dropped variable names.

    The copy keeps all other variables, attributes, dimensions, chunking and
    compression, and copies the stored values unchanged (no mask or scale
    step). The `bounds` attribute of lat and lon goes too. If src has no
    lat/lon bounds, dst is not written and the list is empty.
    """
    import netCDF4

    with netCDF4.Dataset(src) as nin:
        drop = bounds_variables(nin)
        if not drop:
            return []
        nin.set_auto_maskandscale(False)
        with netCDF4.Dataset(dst, "w", format="NETCDF4") as out:
            out.set_auto_maskandscale(False)
            out.setncatts({k: nin.getncattr(k) for k in nin.ncattrs()})
            for name, dim in nin.dimensions.items():
                out.createDimension(name, None if dim.isunlimited() else len(dim))
            for name, var in nin.variables.items():
                if name in drop:
                    continue
                attrs = {k: var.getncattr(k) for k in var.ncattrs()}
                fill = attrs.pop("_FillValue", None)
                if attrs.get("bounds") in drop:
                    del attrs["bounds"]
                chunks = var.chunking()
                new = out.createVariable(
                    name, var.dtype, var.dimensions, fill_value=fill,
                    chunksizes=chunks if isinstance(chunks, list) else None,
                    **{k: v for k, v in var.filters().items() if k in ("zlib", "complevel", "shuffle")},
                )
                new.set_auto_maskandscale(False)
                new.setncatts(attrs)
                _copy_values(var, new)
    return drop


def _copy_values(src: Any, dst: Any) -> None:
    """Copy the stored values of one variable, in blocks along its first dimension."""
    src.set_auto_maskandscale(False)
    if not src.dimensions or src.shape[0] <= BLOCK_STEPS:
        dst[...] = src[...]
        return
    for start in range(0, src.shape[0], BLOCK_STEPS):
        stop = min(start + BLOCK_STEPS, src.shape[0])  # explicit stop: an unlimited dimension has no end to clip to
        dst[start:stop, ...] = src[start:stop, ...]
