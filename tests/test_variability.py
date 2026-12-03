"""Tests of fastmip.variability on small synthetic fields (no data files)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fastmip import variability as va

LAT = np.array([-60.0, -20.0, 20.0, 60.0])
LON = np.array([0.0, 60.0, 120.0, 180.0, 240.0, 300.0])
CELLS = len(LAT) * len(LON)


def synthetic_fit(phi: float = 0.6, radius: float = 4000.0) -> va.VariabilityFit:
    """Return a fit with a Gaspari-Cohn correlation and one phi on the small grid."""
    distance = va.chordal_distance(LAT, LON)
    corr = va.gaspari_cohn(distance / radius)
    phis = np.full(CELLS, phi)
    chol, _ = va.cholesky_psd(va.innovation_covariance(corr, phis))
    scale = va.ScaleModel("gmt", np.zeros(CELLS), np.full(CELLS, 0.4), np.full(CELLS, -1.0), np.full(CELLS, 3.0))
    return va.VariabilityFit("ESM", "tas", va.ALL, LAT, LON, phis, np.ones(CELLS), {"gmt": scale}, radius,
                             chol.astype(np.float32))


def test_gaspari_cohn_shape() -> None:
    """The taper is 1 at 0, continuous at r = 1 and 0 from r = 2."""
    r = np.array([0.0, 1 - 1e-9, 1 + 1e-9, 2.0, 2.5])
    g = va.gaspari_cohn(r)
    assert g[0] == pytest.approx(1.0)
    assert g[1] == pytest.approx(g[2], abs=1e-6)
    assert g[3] == pytest.approx(0.0, abs=1e-12) and g[4] == 0.0


def test_localization_is_positive_semidefinite() -> None:
    """A rank-deficient sample correlation becomes positive semi-definite and full rank after localization."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((10, CELLS))  # 10 samples, 24 cells: rank 10
    corr = va.correlation(x.T @ x)
    loc = va.localize(corr, va.chordal_distance(LAT, LON), 3000.0)
    eig = np.linalg.eigvalsh(loc)
    assert eig.min() > -1e-10
    assert np.allclose(np.diag(loc), 1.0)
    assert np.linalg.eigvalsh(corr).min() < 1e-8 < eig.min()


def test_ar1_coefficient_and_variance_recovered() -> None:
    """Long draws have unit variance and the fit's lag-1 autocorrelation; ar1_phi recovers it."""
    f = synthetic_fit(phi=0.6)
    z = va.standard_ar1(f, 4000, np.random.default_rng(2), n=2)
    assert z.var(axis=(0, 1)).mean() == pytest.approx(1.0, abs=0.05)
    flat = z.reshape(-1, CELLS)
    seq = np.repeat([0, 1], 4000)
    year = np.tile(np.arange(4000), 2)
    assert va.ar1_phi(flat, seq, year).mean() == pytest.approx(0.6, abs=0.03)
    # neighbouring cells keep the localized correlation
    corr = np.corrcoef(flat.T)
    target = va.gaspari_cohn(va.chordal_distance(LAT, LON) / f.radius_km)
    assert np.abs(corr - target).max() < 0.08


def test_variance_scaling_recovered() -> None:
    """fit_log_variance recovers alpha and beta from grouped squared deviations."""
    rng = np.random.default_rng(3)
    alpha, beta = np.array([-1.0, 0.5, 0.0]), np.array([0.3, -0.2, 0.0])
    x = np.linspace(-0.5, 4.0, 400)
    n = 10
    sd = np.exp(0.5 * (alpha[None] + beta[None] * x[:, None]))
    members = rng.standard_normal((n, len(x), 3)) * sd[None]
    dev = members - members.mean(0)
    a, b = va.fit_log_variance((dev ** 2).sum(0), np.full(len(x), n - 1), x)
    assert np.allclose(a, alpha, atol=0.05) and np.allclose(b, beta, atol=0.03)
    model = va.fit_scale((dev ** 2).sum(0), np.full(len(x), n - 1), x, "gmt")
    assert model.sd(np.array([[10.0]]))[0] == pytest.approx(model.sd(np.array([[model.high[0]]]))[0])  # clamp


def test_draws_reproducible_with_seed() -> None:
    """The same seed gives the same draw; another seed does not. noise scales with the gmt model."""
    f = synthetic_fit()
    gmt = np.linspace(0, 2, 30)
    one = va.noise(f, 30, np.random.default_rng(7), "gmt", gmt)
    two = va.noise(f, 30, np.random.default_rng(7), "gmt", gmt)
    other = va.noise(f, 30, np.random.default_rng(8), "gmt", gmt)
    assert one.shape == (30, CELLS)
    assert np.array_equal(one, two) and not np.allclose(one, other)
    fixed = va.noise(f, 30, np.random.default_rng(7), "fixed")
    assert np.allclose(one / fixed, f.scale["gmt"].sd(gmt[:, None]), rtol=1e-5)


def test_fit_end_to_end_on_synthetic_training() -> None:
    """fit() on members drawn from a known arm returns phi, sd and slope close to the truth."""
    truth = synthetic_fit(phi=0.5)
    rng = np.random.default_rng(4)
    n_members, n_years = 6, 300
    gmt = np.linspace(0, 3, n_years)
    draws = va.standard_ar1(truth, n_years, rng, n=n_members) * truth.sd("gmt", gmt)[None]
    mean = draws.mean(0)
    dev = draws - mean[None]
    rows = pd.DataFrame({"experiment": "x", "variant": "v", "year": np.arange(n_years), "n": n_members, "gmt": gmt})
    scale = np.sqrt(n_members / (n_members - 1))
    training = va.Training("ESM", "tas", LAT, LON, rows, (dev ** 2).sum(0).astype(np.float32),
                           (dev * scale).reshape(-1, CELLS).astype(np.float32), np.tile(np.arange(n_years), n_members),
                           np.repeat(np.arange(n_members), n_years))
    fitted, cv = va.fit(training, radius_km=None)
    assert len(cv) >= 2
    assert np.median(fitted.phi) == pytest.approx(0.5, abs=0.08)
    assert np.median(fitted.scale["gmt"].beta) == pytest.approx(0.4, abs=0.08)
    held = va.held_out_rows(rows, [("x", 0, 99)])
    left, _ = va.fit(training, ~held, radius_km=fitted.radius_km, name="left")
    assert left.info["n_rows"] == n_years - 100


def samples(n_members: int, n_years: int, seed: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Return white-noise samples (member-year, cell) on the small grid and their member index."""
    z = np.random.default_rng(seed).standard_normal((n_members * n_years, CELLS)).astype(np.float32)
    return z, np.repeat(np.arange(n_members), n_years)


def test_cv_radius_full_grid_finds_global_minimum(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default search passes a local minimum and finds the global one; early_stop halts after the local one."""
    curve = {1000.0: 3.0, 2000.0: 2.0, 3000.0: 2.5, 4000.0: 1.0, 5000.0: 1.5}
    monkeypatch.setattr(va, "_fold_nll", lambda parts, distance, radius: (curve[radius], 0.0))
    z, seq = samples(5, 20)
    distance = va.chordal_distance(LAT, LON)
    radii = tuple(curve)
    full = va.cv_radius(z, seq, distance, radii)
    assert list(full.columns) == ["radius_km", "nll_per_sample", "repair_max"]
    assert full["radius_km"].tolist() == list(radii)
    assert full.loc[full["nll_per_sample"].idxmin(), "radius_km"] == 4000.0
    early = va.cv_radius(z, seq, distance, radii, early_stop=True)
    assert early["radius_km"].tolist() == [1000.0, 2000.0, 3000.0]
    assert early.loc[early["nll_per_sample"].idxmin(), "radius_km"] == 2000.0


def test_cv_radius_real_evaluation_over_default_radii() -> None:
    """The real evaluation runs on every default radius, inf included, without warnings; no repair at full rank."""
    z, seq = samples(10, 100)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cv = va.cv_radius(z, seq, va.chordal_distance(LAT, LON))
    assert cv["radius_km"].tolist() == list(va.RADII_KM) and np.isinf(cv["radius_km"].iloc[-1])
    assert np.isfinite(cv["nll_per_sample"]).all()
    assert (cv["repair_max"] == 0.0).all()


def test_infinite_radius_is_no_localization() -> None:
    """At radius inf the taper is all ones, localize returns corr and cholesky_psd handles both ranks, warning-free."""
    distance = va.chordal_distance(LAT, LON)
    rng = np.random.default_rng(6)
    full = va.correlation((x := rng.standard_normal((200, CELLS))).T @ x)
    low = va.correlation((y := rng.standard_normal((10, CELLS))).T @ y)  # rank 10 of 24
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.array_equal(va.taper(distance, np.inf), np.ones_like(distance))
        assert np.array_equal(va.localize(full, distance, np.inf), full)
        chol, repair = va.cholesky_psd(va.localize(full, distance, np.inf))
        assert repair == 0.0 and np.allclose(chol @ chol.T, full)
        chol, repair = va.cholesky_psd(va.localize(low, distance, np.inf))
        assert np.isfinite(chol).all() and repair > 0.0
        z, seq = samples(5, 3)  # 12 training samples per fold for 24 cells
        cv = va.cv_radius(z, seq, distance, (1000.0, np.inf))
    assert cv["repair_max"].iloc[0] == 0.0 < cv["repair_max"].iloc[1]  # 1000 km tapers to the identity here


def test_save_load_infinite_radius(tmp_path: Path) -> None:
    """A fit with radius inf survives the save and load round trip."""
    f = synthetic_fit()
    f.radius_km = np.inf
    va.save_fit(f, root=tmp_path)
    loaded = va.load_fit(f.esm, f.variable, f.name, root=tmp_path)
    assert np.isinf(loaded.radius_km) and np.array_equal(loaded.phi, f.phi)
