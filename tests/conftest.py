"""Shared fixtures: synthetic CMIP files, a fake ESGF/HTTP layer, tiny regions, a CDO marker."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

# Collection imports fastmip before PYTEST_CURRENT_TEST exists; keep the local .env out of every test.
os.environ.setdefault("FASTMIP_NO_DOTENV", "1")

import cftime
import netCDF4
import numpy as np
import pytest

from fastmip import _mesmer  # noqa: F401  (overshoot_irf on sys.path)

from fastmip.esm.config import DataRoots

needs_cdo = pytest.mark.skipif(shutil.which("cdo") is None, reason="cdo is not installed")

BRANCH = {
    "parent_experiment_id": "1pctCO2",
    "parent_variant_label": "r1i1p2f1",
    "parent_time_units": "days since 1850-01-01",
    "branch_time_in_parent": 22265.0,
    "branch_time_in_child": 22265.0,
    "branch_method": "standard",
}


def regular_grid(nlat: int, nlon: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cell-centre latitudes and longitudes of a regular global grid."""
    dlat, dlon = 180.0 / nlat, 360.0 / nlon
    return -90 + dlat * (np.arange(nlat) + 0.5), dlon * (np.arange(nlon) + 0.5)


def write_cmip_file(
    path: Path,
    variable: str = "tas",
    start: tuple[int, int] = (1850, 1),
    n_months: int = 24,
    nlat: int = 18,
    nlon: int = 36,
    values: float | Callable[[int, np.ndarray, np.ndarray], np.ndarray] = 280.0,
    attrs: dict[str, Any] | None = None,
    calendar: str = "365_day",
    units: str = "days since 1850-01-01",
    grid_bounds: bool = True,
    lat_bounds_shift: float = 0.0,
) -> Path:
    """Write a small CMIP-like monthly file with time bounds, lat/lon bounds and global attributes.

    values is a constant or a function (month index, lat2d, lon2d) -> field.
    grid_bounds=False leaves out lat_bnds and lon_bnds (like a cmip6-ng native file); lat_bounds_shift
    moves the latitude bounds off the cell centres, so a remap that uses them gives another field.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lat, lon = regular_grid(nlat, nlon)
    dlat, dlon = 180.0 / nlat, 360.0 / nlon
    year, month = start
    dates, bounds = [], []
    for _ in range(n_months):
        nxt = (year + month // 12, month % 12 + 1)
        lo = cftime.datetime(year, month, 1, calendar=calendar)
        hi = cftime.datetime(*nxt, 1, calendar=calendar)
        bounds.append(cftime.date2num([lo, hi], units, calendar))
        dates.append((bounds[-1][0] + bounds[-1][1]) / 2)
        year, month = nxt
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")

    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("time", None)
        nc.createDimension("lat", nlat)
        nc.createDimension("lon", nlon)
        nc.createDimension("bnds", 2)
        t = nc.createVariable("time", "f8", ("time",))
        t.units, t.calendar, t.bounds, t.standard_name, t.axis = units, calendar, "time_bnds", "time", "T"
        t[:] = dates
        nc.createVariable("time_bnds", "f8", ("time", "bnds"))[:] = np.array(bounds)
        la = nc.createVariable("lat", "f8", ("lat",))
        la.units, la.standard_name, la.axis = "degrees_north", "latitude", "Y"
        la[:] = lat
        lo_ = nc.createVariable("lon", "f8", ("lon",))
        lo_.units, lo_.standard_name, lo_.axis = "degrees_east", "longitude", "X"
        lo_[:] = lon
        if grid_bounds:
            la.bounds, lo_.bounds = "lat_bnds", "lon_bnds"
            lat_bnds = np.clip(np.stack([lat - dlat / 2, lat + dlat / 2], 1) + lat_bounds_shift, -90, 90)
            nc.createVariable("lat_bnds", "f8", ("lat", "bnds"))[:] = lat_bnds
            nc.createVariable("lon_bnds", "f8", ("lon", "bnds"))[:] = np.stack([lon - dlon / 2, lon + dlon / 2], 1)
        v = nc.createVariable(variable, "f4", ("time", "lat", "lon"), fill_value=np.float32(1e20))
        v.standard_name = {"tas": "air_temperature", "pr": "precipitation_flux"}.get(variable, variable)
        v.long_name = {"tas": "Near-Surface Air Temperature", "pr": "Precipitation"}.get(variable, variable)
        v.units = {"tas": "K", "pr": "kg m-2 s-1"}.get(variable, "1")
        v.cell_methods = "area: time: mean"
        if variable == "tas":
            h = nc.createVariable("height", "f8", ())
            h.units, h.standard_name, h.axis = "m", "height", "Z"
            h.assignValue(2.0)
            v.coordinates = "height"
        v[:] = np.stack([values(i, lat2d, lon2d) if callable(values) else np.full((nlat, nlon), values)
                         for i in range(n_months)])
        for key, value in (attrs or {}).items():
            nc.setncattr(key, value)
    return path


def raw_file(roots: DataRoots, model: str = "CanESM5", exp: str = "esm-1pct-brch-1000PgC",
             member: str = "r1i1p2f1", variable: str = "tas", start: tuple[int, int] = (1850, 1),
             n_months: int = 24, **kwargs: Any) -> Path:
    """Write a CMIP-named raw file into {raw root}/{model}/{exp}/{member}/{var}/."""
    y0, m0 = start
    last = (y0 * 12 + m0 - 1) + n_months - 1
    y1, m1 = divmod(last, 12)
    table = "AERmon" if variable == "od550aer" else "Amon"
    name = f"{variable}_{table}_{model}_{exp}_{member}_gn_{y0:04d}{m0:02d}-{y1:04d}{m1 + 1:02d}.nc"
    path = roots.raw / model / exp / member / variable / name
    attrs = {"source_id": model, "experiment_id": exp, "variant_label": member, **kwargs.pop("attrs", {})}
    return write_cmip_file(path, variable, start, n_months, attrs=attrs, **kwargs)


@pytest.fixture
def data_root(tmp_path: Path) -> DataRoots:
    """Return empty raw and processed trees (two sibling directories, as the two roots of a real run)."""
    roots = DataRoots.under(tmp_path)
    roots.raw.mkdir()
    roots.processed.mkdir()
    return roots


def roots_args(roots: DataRoots) -> list[str]:
    """Return the command-line arguments that select the roots of a test."""
    return ["--raw-root", str(roots.raw), "--processed-root", str(roots.processed)]


@pytest.fixture
def tiny_regions() -> Any:
    """Return two regions (west and east tropics) instead of the 58 AR6 regions."""
    import regionmask

    outlines = [np.array([[0, -30], [180, -30], [180, 30], [0, 30]]),
                np.array([[180, -30], [360, -30], [360, 30], [180, 30]])]
    return regionmask.Regions(outlines, names=["West", "East"], abbrevs=["W", "E"], name="test regions")


@pytest.fixture
def offline_regions(monkeypatch: pytest.MonkeyPatch, tiny_regions: Any) -> Any:
    """Replace the AR6 download by the tiny regions everywhere."""
    from fastmip.esm import ensemble

    monkeypatch.setattr(ensemble, "default_regions", lambda: tiny_regions)
    return tiny_regions


class FakeResponse:
    """A minimal stand-in for requests.Response, usable as a context manager."""

    def __init__(self, status_code: int = 200, payload: Any = None, body: bytes = b"",
                 fail_after: int | None = None) -> None:
        self.status_code = status_code
        self._payload = payload
        self._body = body
        self._fail_after = fail_after

    def json(self) -> Any:
        """Return the JSON payload."""
        return json.loads(json.dumps(self._payload))

    def raise_for_status(self) -> None:
        """Raise for 4xx/5xx codes, as requests does."""
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size: int) -> Iterator[bytes]:
        """Yield the body in chunks; optionally break the connection after fail_after bytes."""
        sent = 0
        for i in range(0, len(self._body), chunk_size):
            chunk = self._body[i:i + chunk_size]
            if self._fail_after is not None and sent + len(chunk) > self._fail_after:
                yield chunk[: self._fail_after - sent]
                raise ConnectionError("connection reset")
            sent += len(chunk)
            yield chunk

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class FakeServer:
    """Serve file bodies by URL with HTTP Range support, and record every request."""

    def __init__(self, files: dict[str, bytes], honour_range: bool = True,
                 broken: dict[str, int] | None = None, status: dict[str, int] | None = None) -> None:
        self.files = files
        self.honour_range = honour_range
        self.broken = broken or {}
        self.status = status or {}
        self.calls: list[tuple[str, dict[str, str]]] = []

    def __call__(self, url: str, headers: dict[str, str] | None = None, **_: Any) -> FakeResponse:
        headers = headers or {}
        self.calls.append((url, dict(headers)))
        if url in self.status:
            return FakeResponse(self.status[url])
        if url not in self.files:
            raise ConnectionError(f"cannot reach {url}")
        body = self.files[url]
        rng = headers.get("Range")
        if rng and self.honour_range:
            start = int(rng.split("=")[1].rstrip("-"))
            if start >= len(body):
                return FakeResponse(416)
            return FakeResponse(206, body=body[start:], fail_after=self.broken.get(url))
        return FakeResponse(200, body=body, fail_after=self.broken.get(url))


def solr_doc(title: str, node: str = "esgf.ceda.ac.uk", version: str = "20190429",
             file_version: str | None = None, grid: str = "gn", checksum: str = "abc",
             size: int = 100, model: str = "CanESM5", exp: str = "esm-1pct-brch-1000PgC",
             member: str = "r1i1p2f1", variable: str = "tas", table: str = "Amon") -> dict[str, Any]:
    """Return one ESGF Solr file record as the index nodes deliver it."""
    dataset = f"CMIP6.C4MIP.CCCma.{model}.{exp}.{member}.{table}.{variable}.{grid}.v{version}"
    return {
        "title": title, "data_node": node,
        "dataset_id": f"{dataset}|{node}", "instance_id": f"{dataset}.{title}",
        "version": file_version if file_version is not None else version,
        "source_id": [model], "experiment_id": [exp], "variant_label": [member],
        "variable_id": [variable], "table_id": [table], "grid_label": [grid],
        "checksum": [checksum], "checksum_type": ["SHA256"], "size": size,
        "url": [f"https://{node}/thredds/fileServer/{title}|application/netcdf|HTTPServer",
                f"https://{node}/thredds/dodsC/{title}.html|application/opendap-html|OPENDAP"],
    }


def solr_page(docs: list[dict[str, Any]], num_found: int | None = None) -> dict[str, Any]:
    """Wrap records in a Solr JSON response."""
    return {"response": {"numFound": len(docs) if num_found is None else num_found, "docs": docs}}
