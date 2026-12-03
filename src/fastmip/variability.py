"""Local variability on the 2.5° grid, close to the MESMER local variability module (TODO MES-5).

A second arm beside the control-run draws of `fastmip.mesmer_k2.control_noise`. Method (after
Beusch et al. 2020, as implemented in the `mesmer` package; written here because `mesmer` needs newer
pins than this project):

- Training residuals: ESM members minus the ensemble mean of their experiment and variant, annual, on
  all 10,368 cells. Every forced experiment with at least two member files at g025 enters (historical,
  esm-hist, SSPs, DAMIP, idealized runs); control runs do not. Single-member runs carry no residual
  about their own mean and drop out. A deviation from the mean of n members is scaled by
  sqrt(n / (n - 1)), so its variance is unbiased. tas in K, pr in mm/day.
- Variance per cell: log sd^2 = alpha + beta x (Gaussian maximum likelihood on the squared deviations,
  n - 1 degrees of freedom per year). x is the LOWESS (21 yr) GMT of the experiment's ensemble mean
  ("gmt"), or for pr the log ratio ln((P + 0.1) / (P_clim + 0.1)) of its smoothed ensemble-mean pr
  ("pr_mean"). Guard: x is clamped to the 1-99 % range of the training x, so the sd stays flat beyond
  it. "fixed": the pooled across-member variance.
- Structure: residuals divided by the gmt sd; lag-1 autocorrelation phi per cell (pooled over members);
  empirical correlation localized with Gaspari-Cohn on chordal distance (support twice the radius; the
  radius by k-fold cross-validation of the Gaussian log-likelihood, folds by member, global minimum over a
  grid from 1000 km to no localization); innovation
  covariance (1 - phi_i phi_j) R_loc,ij (MESMER's adjust_covariance_ar1).
- Draws: a unit-variance AR(1) with these innovations (burn-in), times the sd of the chosen model.
  `noise` returns (n_years, cells) like `mesmer_k2.control_noise`; `scaled_control_noise` is the
  control draw times the gmt sd ratio (the cheap middle arm).

    uv run python -m fastmip.variability fit [--esm NAME ...] [--variables tas pr]
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.linalg import solve_triangular

from fastmip import _mesmer  # noqa: F401  (overshoot_irf on sys.path)
from fastmip import mesmer_k2, paths
from fastmip.esm import config
from fastmip.esm.config import DataRoots
from fastmip.esm.naming import split_member
from fastmip.stage1 import gmt_view, inputs
from fastmip.stage2 import truth

from overshoot_irf import paths as mesmer_paths  # noqa: E402
from overshoot_irf.diagnostics.hysteresis import lowess  # noqa: E402

FOLDER = "variability_arms"
TABLES: Path = paths.REPO_ROOT / "results" / FOLDER
EARTH_RADIUS_KM = 6371.0
RADII_KM: tuple[float, ...] = (*(float(r) for r in range(1000, 8001, 500)), 10000.0, 12000.0, 15000.0, 20000.0,
                               np.inf)  # inf: no localization
K_FOLDS = 5
MAX_TEST_SAMPLES = 4000  # per fold; caps the cost of the triangular solves
PHI_RANGE: tuple[float, float] = (-0.9, 0.98)  # as overshoot_irf.emulator_grid.ar1_noise
BURN_IN = 100
CLAMP_QUANTILES: tuple[float, float] = (0.01, 0.99)
PR_EPSILON = 0.1  # mm/day; the kit's log-ratio offset
SCALE_MODELS: dict[str, tuple[str, ...]] = {"tas": ("gmt",), "pr": ("gmt", "pr_mean")}
ALL = "all"


# Training data ---------------------------------------------------------------------------------


@dataclass
class Training:
    """Across-member residuals of one ESM and variable on the g025 grid.

    Rows are (group, year) pairs of one experiment and variant; samples are member-years.
    residuals (sample, cell) are unbiased deviations; sq (row, cell) the sum of squared raw deviations
    with dof = n - 1; gmt (row,) the LOWESS GMT; pr_x (row, cell) the pr log-ratio predictor (pr only).
    """

    esm: str
    variable: str
    lat: np.ndarray
    lon: np.ndarray
    rows: pd.DataFrame
    sq: np.ndarray
    residuals: np.ndarray
    sample_row: np.ndarray
    sample_seq: np.ndarray
    pr_x: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def sample_year(self) -> np.ndarray:
        """Return the year of every sample."""
        return self.rows["year"].to_numpy()[self.sample_row]


def _tree_members(roots: DataRoots, esm: str, variable: str, anomaly: bool) -> dict[tuple[str, str], list[Path]]:
    """Return the g025 member files of one tree, by (experiment, variant); control runs left out."""
    tree = "ESM_anom" if anomaly else "ESM"
    base = roots.processed / tree / esm / variable / "ann" / "g025"
    found: dict[tuple[str, str], list[Path]] = {}
    for folder in sorted(base.glob("*")) if base.exists() else []:
        if folder.name in config.CONTROLS:
            continue
        for path in sorted(folder.glob(f"{variable}_ann_{esm}_{folder.name}_*_member*_g025.nc")):
            member = path.name[len(f"{variable}_ann_{esm}_{folder.name}_"):].split("_")[0]
            if config.is_excluded(esm, folder.name, member):
                continue
            found.setdefault((folder.name, split_member(member)[1]), []).append(path)
    return found


def member_files(roots: DataRoots, esm: str, variable: str) -> dict[tuple[str, str], list[Path]]:
    """Return the member files with at least two members per (experiment, variant).

    tas: the anomaly tree (the units of the truth members) where it holds two or more members, else the
    absolute tree; member minus ensemble mean differs between the two only by the per-member baseline.
    pr: the absolute tree.
    """
    groups = _tree_members(roots, esm, variable, anomaly=False)
    if variable in config.ANOMALY_VARIABLES:
        anomalies = _tree_members(roots, esm, variable, anomaly=True)
        groups = {k: anomalies[k] if len(anomalies.get(k, [])) >= 2 else groups.get(k, [])
                  for k in {**groups, **anomalies}}
    return {k: v for k, v in sorted(groups.items()) if len(v) >= 2}


def _read(path: Path, variable: str, lat: np.ndarray | None, lon: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return years, values (year, cell) in display units, lat and lon of one g025 file."""
    with xr.open_dataset(path) as ds:
        da = ds[variable].transpose("year", "lat", "lon")
        if lat is not None and not (np.allclose(da.lat, lat) and np.allclose(da.lon, lon)):
            raise ValueError(f"The grid of {path.name} differs from the training grid.")
        values = da.values.reshape(da.sizes["year"], -1).astype(np.float32) * inputs.UNIT_FACTOR[variable]
        return ds["year"].values.astype(int), values, da.lat.values, da.lon.values


def global_mean(field_: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Return the cos-latitude weighted global mean of a (year, cell) field on a full lat-major grid."""
    return mesmer_k2.global_mean(field_, lat)


def group_gmt(roots: DataRoots, esm: str, experiment: str, variant: str, years: np.ndarray) -> np.ndarray | None:
    """Return the LOWESS (21 yr) global mean tas anomaly of the ensemble-mean file of one group on years.

    The anomaly tree carries the project's baselines (1850-1900 of historical for scenario runs, the
    control mean for idealized runs), as the Stage 2 driver does. None without a file.
    """
    path = inputs.regional_path(roots, "tas", esm, experiment, variant, "g025")
    if not path.exists():
        return None
    with xr.open_dataset(path) as ds:
        da = ds["tas"].transpose("year", "lat", "lon")
        g = global_mean(da.values.reshape(da.sizes["year"], -1).astype(float), da.lat.values)
        file_years = ds["year"].values.astype(int)
    smooth = pd.Series(lowess(g, mesmer_k2.ef.WINDOW), index=file_years)
    return smooth.reindex(years).to_numpy(float)


def pr_reference(roots: DataRoots, esm: str) -> np.ndarray:
    """Return the 1850-1900 mean of the historical (else esm-hist) ensemble-mean pr (cell,) in mm/day."""
    for experiment in (config.HISTORICAL, config.ESM_HISTORICAL):
        folder = roots.processed / "ESM" / esm / "pr" / "ann" / "g025" / experiment
        files = sorted(folder.glob(f"pr_ann_{esm}_{experiment}_*_ensmean_g025.nc"))
        files = sorted(files, key=lambda p: "i1p1f1" not in p.name)
        if files:
            years, values, _, _ = _read(files[0], "pr", None, None)
            keep = (years >= truth.BASELINE[0]) & (years <= truth.BASELINE[1])
            return values[keep].mean(0).astype(float)
    raise FileNotFoundError(f"No historical pr ensemble mean at g025 for {esm}.")


def load_training(roots: DataRoots, esm: str, variable: str, verbose: bool = False) -> Training:
    """Return the across-member residuals of every group with at least two members (see the module docstring)."""
    groups = member_files(roots, esm, variable)
    lat = lon = None
    rows, sqs, residuals, sample_row, sample_seq, pr_xs, notes = [], [], [], [], [], [], []
    clim = pr_reference(roots, esm) if variable == "pr" else None
    seq = 0
    for (experiment, variant), paths in groups.items():
        series = {}
        for path in paths:
            years, values, lat, lon = _read(path, variable, lat, lon)
            series[path] = (years, values)
        years = np.unique(np.concatenate([y for y, _ in series.values()]))
        stack = np.full((len(series), len(years), len(lat) * len(lon)), np.nan, np.float32)
        for i, (y, v) in enumerate(series.values()):
            stack[i, np.searchsorted(years, y)] = v
        finite = np.isfinite(stack).all(2)
        n = finite.sum(0)
        use = n >= 2
        gmt = group_gmt(roots, esm, experiment, variant, years)
        if gmt is None:
            notes.append(f"{experiment} {variant}: no tas ensemble mean at g025 for the GMT; left out")
            continue
        use &= np.isfinite(gmt)
        if not use.any():
            continue
        mean = (np.where(finite[..., None], stack, 0).sum(0) / np.maximum(n, 1)[:, None]).astype(np.float32)
        dev = stack - mean[None]  # NaN where the member has no value
        first_row = sum(len(r) for r in rows)
        idx = np.flatnonzero(use)
        rows.append(pd.DataFrame({"experiment": experiment, "variant": variant, "year": years[idx],
                                  "n": n[idx], "gmt": gmt[idx]}))
        sqs.append(np.nansum(dev[:, idx] ** 2, axis=0).astype(np.float32))
        scale = np.sqrt(n / np.maximum(n - 1, 1)).astype(np.float32)
        for m in range(len(stack)):
            ok = finite[m, idx]
            residuals.append(dev[m, idx[ok]] * scale[idx[ok], None])
            sample_row.append(first_row + np.flatnonzero(ok))
            sample_seq.append(np.full(ok.sum(), seq))
            seq += 1
        if variable == "pr":
            smooth = lowess(mean.T.astype(float), mesmer_k2.ef.WINDOW).T  # per cell, over the group's years
            pr_xs.append(np.log((np.clip(smooth[idx], 0, None) + PR_EPSILON) / (clim + PR_EPSILON)).astype(np.float32))
        if verbose:
            print(f"  {esm} {variable} {experiment} {variant}: {len(stack)} members, {len(idx)} years", flush=True)
    if not rows:
        raise ValueError(f"No multi-member training data for {esm} {variable}.")
    return Training(esm, variable, lat, lon, pd.concat(rows, ignore_index=True), np.concatenate(sqs),
                    np.concatenate(residuals).astype(np.float32), np.concatenate(sample_row),
                    np.concatenate(sample_seq), np.concatenate(pr_xs) if pr_xs else None, notes)


def scored_segments(roots: DataRoots, esm: str, scenario: str, variable: str) -> list[tuple[str, int, int]]:
    """Return the (experiment, first year, last year) of the scored pieces of one Stage 2 chain."""
    run = inputs.load_run(roots, truth.find_spec(esm, scenario), variable, with_aod=False)
    return [(name, start, end) for name, start, end in run.segments if name not in truth.UNSCORED_PIECES]


def held_out_rows(rows: pd.DataFrame, segments: list[tuple[str, int, int]]) -> np.ndarray:
    """Return the rows (bool) that fall in the scored segments: same experiment (any variant) and year."""
    out = np.zeros(len(rows), bool)
    for experiment, start, end in segments:
        out |= (rows["experiment"].to_numpy() == experiment) & rows["year"].between(start, end).to_numpy()
    return out


# Variance model --------------------------------------------------------------------------------


@dataclass(frozen=True)
class ScaleModel:
    """log sd^2 = alpha + beta x per cell, with x clamped to [low, high] (scalar or per cell)."""

    predictor: str
    alpha: np.ndarray
    beta: np.ndarray
    low: np.ndarray
    high: np.ndarray

    def sd(self, x: np.ndarray) -> np.ndarray:
        """Return the sd for x of shape (year, 1) or (year, cell)."""
        return np.exp(0.5 * (self.alpha + self.beta * np.clip(x, self.low, self.high)))

    def ratio(self, x: np.ndarray, reference: float = 0.0) -> np.ndarray:
        """Return sd(x) / sd(reference): the change of sd from the reference state (x = 0: preindustrial)."""
        ref = np.clip(np.full_like(self.alpha, reference), self.low, self.high)
        return np.exp(0.5 * self.beta * (np.clip(x, self.low, self.high) - ref))


def fit_log_variance(sq: np.ndarray, dof: np.ndarray, x: np.ndarray, iterations: int = 100,
                     tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    """Return alpha, beta (cell,) of log sd^2 = alpha + beta x by Gaussian maximum likelihood.

    sq (row, cell) holds sums of squared deviations with dof (row,) degrees of freedom; x is (row,) or
    (row, cell). The negative log-likelihood sum(dof u + sq exp(-u)), u = alpha + beta x, is convex;
    Newton steps from beta = 0. A cell whose x has no spread keeps beta = 0.
    """
    sq = np.asarray(sq, float)
    dof = np.asarray(dof, float)[:, None]
    x = np.asarray(x, float)
    x = np.broadcast_to(x[:, None] if x.ndim == 1 else x, sq.shape)
    alpha = np.log(np.maximum(sq.sum(0), 1e-30) / dof.sum())
    beta = np.zeros_like(alpha)
    spread = x.max(0) - x.min(0) > 1e-9
    for _ in range(iterations):
        e = sq * np.exp(-(alpha + beta * x))
        g0, g1 = (dof - e).sum(0), ((dof - e) * x).sum(0)
        h00, h01, h11 = e.sum(0), (e * x).sum(0), (e * x * x).sum(0)
        det = h00 * h11 - h01 ** 2
        ok = spread & (det > 1e-12 * np.maximum(h00 * h11, 1e-30))
        da = np.where(ok, (h11 * g0 - h01 * g1) / np.where(ok, det, 1), g0 / np.maximum(h00, 1e-30))
        db = np.where(ok, (h00 * g1 - h01 * g0) / np.where(ok, det, 1), 0.0)
        step = np.maximum(np.abs(da), np.abs(db))
        damp = np.where(step > 1.0, 1.0 / step, 1.0)  # keep exp(-u) finite on the first steps
        alpha, beta = alpha - damp * da, beta - damp * db
        if step.max() < tol:
            break
    return alpha, beta


def weighted_quantiles(x: np.ndarray, w: np.ndarray, qs: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Return the weighted quantiles of x along axis 0 (x is (row,) or (row, cell))."""
    x2 = x[:, None] if x.ndim == 1 else x
    order = np.argsort(x2, axis=0)
    xs = np.take_along_axis(x2, order, 0)
    cw = np.cumsum(np.asarray(w, float)[order], axis=0)
    cw /= cw[-1]
    out = [np.take_along_axis(xs, np.argmax(cw >= q, axis=0)[None], 0)[0] for q in qs]
    return (out[0][0], out[1][0]) if x.ndim == 1 else (out[0], out[1])


def fit_scale(sq: np.ndarray, dof: np.ndarray, x: np.ndarray, predictor: str) -> ScaleModel:
    """Return the scale model of one predictor, with the clamp range of the training x."""
    alpha, beta = fit_log_variance(sq, dof, x)
    low, high = weighted_quantiles(x, dof, CLAMP_QUANTILES)
    return ScaleModel(predictor, alpha, beta, np.broadcast_to(low, alpha.shape).copy(),
                      np.broadcast_to(high, alpha.shape).copy())


# Spatial structure -----------------------------------------------------------------------------


def chordal_distance(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Return the chordal distance (km) between all cells of a full lat-major grid, (cell, cell) float32.

    Chordal (straight-line) distance keeps Gaspari-Cohn positive definite (it is defined in R^3); it
    differs from the great-circle distance by under 5 % below 3000 km.
    """
    la, lo = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing="ij")
    xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1).reshape(-1, 3)
    d2 = np.clip(2.0 - 2.0 * (xyz @ xyz.T), 0, None)
    return (EARTH_RADIUS_KM * np.sqrt(d2)).astype(np.float32)


def gaspari_cohn(r: np.ndarray) -> np.ndarray:
    """Return the Gaspari-Cohn (1999) fifth-order taper of r = distance / radius; 1 at 0, 0 from r = 2."""
    r = np.abs(np.asarray(r, float))
    out = np.zeros_like(r)
    a = r <= 1
    b = (r > 1) & (r < 2)
    ra = r[a]
    out[a] = 1 + ra * ra * (-5 / 3 + ra * (5 / 8 + ra * (1 / 2 - ra / 4)))  # Horner form
    rb = r[b]
    out[b] = 4 + rb * (-5 + rb * (5 / 3 + rb * (5 / 8 + rb * (-1 / 2 + rb / 12)))) - 2 / (3 * rb)
    return out


def taper(distance: np.ndarray, radius: float) -> np.ndarray:
    """Return the Gaspari-Cohn taper of distance (km) at the radius; radius inf gives all ones (no localization)."""
    if np.isinf(radius):
        return np.ones_like(distance)
    return gaspari_cohn(distance / radius)


def correlation(cross: np.ndarray) -> np.ndarray:
    """Return the correlation matrix from a cross-product matrix of zero-mean data."""
    d = np.sqrt(np.clip(np.diag(cross), 1e-30, None))
    return cross / d[:, None] / d[None, :]


def localize(corr: np.ndarray, distance: np.ndarray, radius: float) -> np.ndarray:
    """Return corr tapered elementwise by Gaspari-Cohn at the radius (km); positive semi-definite if corr is."""
    return corr * taper(distance, radius)


def innovation_covariance(corr_loc: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Return the AR(1) innovation covariance (1 - phi_i phi_j) C_ij that keeps C as the stationary covariance."""
    return corr_loc * (1.0 - np.outer(phi, phi))


def cholesky_psd(cov: np.ndarray, floor: float = 1e-8,
                 jitters: tuple[float, ...] = (0.0, 1e-6, 1e-5, 1e-4)) -> tuple[np.ndarray, float]:
    """Return a lower Cholesky factor and the share of variance changed to make cov positive definite.

    Tries the factorization with a growing diagonal jitter (relative to the mean variance; near-collinear
    polar cells make the localized correlation singular to rounding); then eigenvalues below floor times
    their mean are raised to that floor and the diagonal restored.
    """
    scale = float(np.mean(np.diag(cov)))
    for jitter in jitters:
        try:
            if jitter == 0.0:
                return np.linalg.cholesky(cov), 0.0
            return np.linalg.cholesky(cov + jitter * scale * np.eye(len(cov))), jitter
        except np.linalg.LinAlgError:
            continue
    else:
        w, v = np.linalg.eigh(cov)
        clipped = np.clip(w, floor * w.mean(), None)
        fixed = (v * clipped) @ v.T
        d = np.sqrt(np.diag(cov) / np.diag(fixed))
        fixed = fixed * d[:, None] * d[None, :]
        return np.linalg.cholesky(fixed), float((clipped - w).sum() / w.sum())


def ar1_phi(z: np.ndarray, seq: np.ndarray, year: np.ndarray) -> np.ndarray:
    """Return the lag-1 autocorrelation per cell, pooled over consecutive years of the same member."""
    pair = (seq[1:] == seq[:-1]) & (year[1:] == year[:-1] + 1)
    a, b = z[:-1][pair].astype(float), z[1:][pair].astype(float)
    phi = (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))
    return np.clip(phi, *PHI_RANGE)


def _fold_nll(parts: list[tuple[np.ndarray, np.ndarray]], distance: np.ndarray, radius: float) -> tuple[float, float]:
    """Return the fold mean of the test negative log-likelihood per sample at the radius, and the largest repair."""
    weight = taper(distance, radius)
    nll, repair = 0.0, 0.0
    for corr, test in parts:
        chol, fix = cholesky_psd(corr * weight)
        y = solve_triangular(chol, test.T, lower=True, check_finite=False)
        nll += 0.5 * float((y ** 2).sum()) / len(test) + float(np.log(np.diag(chol)).sum())
        repair = max(repair, fix)
    return nll / len(parts), repair


def cv_radius(z: np.ndarray, seq: np.ndarray, distance: np.ndarray, radii: tuple[float, ...] = RADII_KM,
              k: int = K_FOLDS, seed: int = 0, early_stop: bool = False) -> pd.DataFrame:
    """Return the k-fold cross-validated negative log-likelihood per radius (rows in the order tried).

    Folds are whole members, so the test years are not neighbours of training years of the same member.
    By default every radius is evaluated and the caller takes the global minimum; early_stop=True stops,
    as in MESMER, at the first radius whose likelihood is worse than the one before (that row is kept).
    repair_max is the largest cholesky_psd repair over the folds (0: no fold needed one); where it is
    positive the fold correlation was singular and the likelihood depends on the repair.
    """
    rng = np.random.default_rng(seed)
    ids = np.unique(seq)
    fold_of = dict(zip(rng.permutation(ids), np.arange(len(ids)) % k))
    fold = np.array([fold_of[s] for s in seq])
    total = (z.T @ z).astype(float)
    parts = []
    for f in range(k):
        zk = z[fold == f]
        cross_k = (zk.T @ zk).astype(float)
        test = zk[rng.permutation(len(zk))[:MAX_TEST_SAMPLES]].astype(float)
        parts.append((correlation(total - cross_k), test))
    rows: list[dict[str, float]] = []
    for radius in radii:
        nll, repair = _fold_nll(parts, distance, radius)
        rows.append({"radius_km": float(radius), "nll_per_sample": nll, "repair_max": repair})
        if early_stop and len(rows) > 1 and rows[-1]["nll_per_sample"] > rows[-2]["nll_per_sample"]:
            break
    return pd.DataFrame(rows, columns=["radius_km", "nll_per_sample", "repair_max"])


# Fit, storage and draws ------------------------------------------------------------------------


@dataclass
class VariabilityFit:
    """One fitted variability arm of one ESM and variable (name: the left-out scenario, or ALL)."""

    esm: str
    variable: str
    name: str
    lat: np.ndarray
    lon: np.ndarray
    phi: np.ndarray
    sd_fixed: np.ndarray
    scale: dict[str, ScaleModel]
    radius_km: float
    chol: np.ndarray | None
    info: dict[str, object] = field(default_factory=dict)

    def sd(self, model: str, x: np.ndarray | None = None) -> np.ndarray:
        """Return the sd (cell,) for "fixed", or (year, cell) for a scale model and its predictor x."""
        if model == "fixed":
            return self.sd_fixed
        x = np.asarray(x, float)
        return self.scale[model].sd(x[:, None] if x.ndim == 1 else x)


def standardize(training: Training, keep_samples: np.ndarray, scale: ScaleModel, chunk: int = 4096) -> np.ndarray:
    """Return the kept residuals divided by the gmt sd of their row (sample, cell) float32, in chunks."""
    sd_rows = scale.sd(training.rows["gmt"].to_numpy()[:, None]).astype(np.float32)
    index = np.flatnonzero(keep_samples)
    out = np.empty((len(index), training.residuals.shape[1]), np.float32)
    for start in range(0, len(index), chunk):
        part = index[start:start + chunk]
        out[start:start + len(part)] = training.residuals[part] / sd_rows[training.sample_row[part]]
    return out


def fit(training: Training, keep_rows: np.ndarray | None = None, radius_km: float | None = None,
        distance: np.ndarray | None = None, name: str = ALL) -> tuple[VariabilityFit, pd.DataFrame]:
    """Fit the arm on the kept rows; return the fit and the cross-validation table (empty with a given radius)."""
    t0 = time.time()
    keep_rows = np.ones(len(training.rows), bool) if keep_rows is None else keep_rows
    dof = (training.rows["n"].to_numpy() - 1)[keep_rows]
    sq = training.sq[keep_rows]
    gmt = training.rows["gmt"].to_numpy()[keep_rows]
    scale = {"gmt": fit_scale(sq, dof, gmt, "gmt")}
    if training.variable == "pr" and training.pr_x is not None:
        scale["pr_mean"] = fit_scale(sq, dof, training.pr_x[keep_rows], "pr_mean")
    sd_fixed = np.sqrt(sq.sum(0, dtype=float) / dof.sum())
    keep_samples = keep_rows[training.sample_row]
    seq, year = training.sample_seq[keep_samples], training.sample_year[keep_samples]
    z = standardize(training, keep_samples, scale["gmt"])
    phi = ar1_phi(z, seq, year)
    distance = chordal_distance(training.lat, training.lon) if distance is None else distance
    cv = pd.DataFrame()
    if radius_km is None:
        cv = cv_radius(z, seq, distance)
        radius_km = float(cv.loc[cv["nll_per_sample"].idxmin(), "radius_km"])
    corr = correlation((z.T @ z).astype(float))
    chol, clipped = cholesky_psd(innovation_covariance(localize(corr, distance, radius_km), phi))
    info = {"n_samples": int(keep_samples.sum()), "n_rows": int(keep_rows.sum()),
            "n_members": int(len(np.unique(seq))), "eig_clipped_share": clipped,
            "gmt_low": float(scale["gmt"].low[0]), "gmt_high": float(scale["gmt"].high[0]),
            "experiments": sorted(set(training.rows["experiment"][keep_rows])), "seconds": round(time.time() - t0, 1)}
    return VariabilityFit(training.esm, training.variable, name, training.lat, training.lon, phi, sd_fixed, scale,
                          radius_km, chol.astype(np.float32), info), cv


def standard_ar1(fit_: VariabilityFit, n_years: int, rng: np.random.Generator, n: int = 1,
                 burn_in: int = BURN_IN) -> np.ndarray:
    """Return n unit-variance AR(1) draws (n, n_years, cell) with the fit's phi and innovation covariance."""
    if fit_.chol is None:
        raise ValueError("The fit holds no innovation covariance (loaded without it).")
    cells = len(fit_.phi)
    steps = n_years + burn_in
    nu = (rng.standard_normal((n * steps, cells), dtype=np.float32) @ fit_.chol.T).reshape(n, steps, cells)
    phi = fit_.phi.astype(np.float32)
    x = np.empty_like(nu)
    x[:, 0] = nu[:, 0] / np.sqrt(1 - phi ** 2)
    for t in range(1, steps):
        x[:, t] = phi * x[:, t - 1] + nu[:, t]
    return x[:, burn_in:]


def noise(fit_: VariabilityFit, n_years: int, rng: np.random.Generator, model: str = "gmt",
          x: np.ndarray | None = None) -> np.ndarray:
    """Return one draw (n_years, cell) in the variable's units, as mesmer_k2.control_noise does.

    model "fixed" ignores x; "gmt" takes the driver GMT (n_years,); "pr_mean" the forced pr log ratio
    ln((P + 0.1) / (P_clim + 0.1)) (n_years, cell).
    """
    return standard_ar1(fit_, n_years, rng)[0] * fit_.sd(model, x)


def scaled_control_noise(eofs: mesmer_k2.hg.ControlEOFs, fit_: VariabilityFit, n_years: int,
                         rng: np.random.Generator, gmt: np.ndarray) -> np.ndarray:
    """Return a control draw (n_years, cell) times the gmt sd ratio of the fit against GMT = 0."""
    return mesmer_k2.control_noise(eofs, n_years, rng) * fit_.scale["gmt"].ratio(np.asarray(gmt, float)[:, None])


def fit_folder(esm: str, root: Path | None = None) -> Path:
    """Return the folder of the stored fits of one ESM."""
    return (root or mesmer_paths.RESULTS_ROOT / FOLDER) / esm


def fit_path(esm: str, variable: str, name: str, root: Path | None = None) -> Path:
    """Return the parameter file of one fit."""
    return fit_folder(esm, root) / f"{variable}_{name}.npz"


def save_fit(fit_: VariabilityFit, root: Path | None = None, with_chol: bool = False) -> Path:
    """Write the parameters of a fit (npz); with_chol also writes the innovation Cholesky factor (.npy, 430 MB)."""
    path = fit_path(fit_.esm, fit_.variable, fit_.name, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"lat": fit_.lat, "lon": fit_.lon, "phi": fit_.phi, "sd_fixed": fit_.sd_fixed,
              "radius_km": np.array(fit_.radius_km)}
    for key, m in fit_.scale.items():
        arrays |= {f"{key}_{part}": getattr(m, part) for part in ("alpha", "beta", "low", "high")}
    np.savez_compressed(path, info=np.array(json.dumps(fit_.info | {"scale_models": list(fit_.scale)})), **arrays)
    if with_chol and fit_.chol is not None:
        np.save(path.with_suffix(".chol.npy"), fit_.chol)
    return path


def load_fit(esm: str, variable: str, name: str, root: Path | None = None) -> VariabilityFit:
    """Read a stored fit; the Cholesky factor is attached when its file exists."""
    path = fit_path(esm, variable, name, root)
    with np.load(path) as z:
        info = json.loads(str(z["info"]))
        scale = {k: ScaleModel(k, *(z[f"{k}_{p}"] for p in ("alpha", "beta", "low", "high"))) for k in info["scale_models"]}
        chol_path = path.with_suffix(".chol.npy")
        chol = np.load(chol_path) if chol_path.exists() else None
        return VariabilityFit(esm, variable, name, z["lat"], z["lon"], z["phi"], z["sd_fixed"], scale,
                              float(z["radius_km"]), chol, info)


@dataclass
class EsmFits:
    """The fits of one ESM and variable: by scored scenario (left out where it holds training rows) and ALL."""

    fits: dict[str, VariabilityFit]
    held: dict[str, np.ndarray]
    summary: pd.DataFrame
    cv: pd.DataFrame


def fit_esm(roots: DataRoots, training: Training, scenarios: list[str], verbose: bool = True) -> EsmFits:
    """Fit the arm on all training data (radius by cross-validation) and once per scored scenario left out.

    A left-out fit reuses the radius of the full fit. A scenario whose scored segments hold no training
    rows gets the full fit. held maps each scenario to its left-out rows of the training table.
    """
    esm, variable = training.esm, training.variable
    distance = chordal_distance(training.lat, training.lon)
    full, cv = fit(training, distance=distance)
    fits, held_rows = {ALL: full}, {}
    summary = [{"esm": esm, "variable": variable, "fit": ALL, "used_for": ALL, "left_out_rows": 0, **_summary(full)}]
    for scenario in scenarios:
        held = held_out_rows(training.rows, scored_segments(roots, esm, scenario, variable))
        held_rows[scenario] = held
        if not held.any():
            fits[scenario] = full
            summary.append({"esm": esm, "variable": variable, "fit": ALL, "used_for": scenario, "left_out_rows": 0})
            continue
        fits[scenario], _ = fit(training, ~held, full.radius_km, distance, scenario)
        summary.append({"esm": esm, "variable": variable, "fit": scenario, "used_for": scenario,
                        "left_out_rows": int(held.sum()), **_summary(fits[scenario])})
        if verbose:
            print(f"  {esm} {variable}: left out {scenario} ({int(held.sum())} rows)", flush=True)
    cv.insert(0, "variable", variable)
    cv.insert(0, "esm", esm)
    return EsmFits(fits, held_rows, pd.DataFrame(summary).assign(notes="; ".join(training.notes)), cv)


def save_all(result: EsmFits, root: Path | None = None) -> list[Path]:
    """Write every distinct fit; only the full fit (ALL) keeps its Cholesky factor (the left-out ones refit fast)."""
    return [save_fit(f, root, with_chol=f.name == ALL) for f in {id(f): f for f in result.fits.values()}.values()]


def _summary(f: VariabilityFit) -> dict[str, object]:
    """Return the summary columns of one fit."""
    out = {k: v for k, v in f.info.items() if k != "experiments"}
    out |= {"experiments": " ".join(f.info["experiments"]), "radius_km": f.radius_km,
            "phi_median": float(np.median(f.phi)), "phi_q90": float(np.quantile(f.phi, 0.9)),
            "sd_fixed_median": float(np.median(f.sd_fixed))}
    for key, m in f.scale.items():
        out |= {f"{key}_beta_median": float(np.median(m.beta)), f"{key}_beta_q10": float(np.quantile(m.beta, 0.1)),
                f"{key}_beta_q90": float(np.quantile(m.beta, 0.9))}
    return out


def main(argv: list[str] | None = None) -> int:
    """Command line entry point: fit and store every ESM and variable."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    step = steps.add_parser("fit", help="fit the arm per ESM and variable, with one left-out fit per scored scenario")
    step.add_argument("--esm", nargs="+", default=list(mesmer_k2.ESMS))
    step.add_argument("--variables", nargs="+", default=list(mesmer_k2.VARIABLES))
    step.add_argument("--table-out", type=Path, default=None, help="folder of the summary tables")
    args = parser.parse_args(argv)
    roots = DataRoots.from_env()
    table = gmt_view.load_master(gmt_view.find_stage2())
    summaries, cvs = [], []
    for esm in args.esm:
        for variable in args.variables:
            result = fit_esm(roots, load_training(roots, esm, variable), gmt_view.scenario_names(table, esm))
            save_all(result)
            summaries.append(result.summary)
            cvs.append(result.cv)
    out = args.table_out or TABLES
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(summaries).to_csv(out / "fits.csv", index=False)
    pd.concat(cvs).to_csv(out / "cv_radius.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
