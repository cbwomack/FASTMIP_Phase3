"""Expected annual pr of MESMER-M-TP driven by an annual tas field (TODO MES-3, option a).

Runs in a Python environment that has the MESMER development version with the MESMER-M-TP classes
(mesmer 0.0.post1.dev402+g32f11c0, the version that wrote the trained parameters). It imports nothing
from `fastmip`: `scripts/compare_pr_modules.py emulate` writes the job file and starts this script with
that interpreter.

Chain per ESM (Phase 2 recipe of `emulate_FASTMIP_MESMERMTP.py`):
1. MESMER-M: monthly tas = harmonic model of the annual tas (+ in the Monte Carlo arm the monthly
   AR(1) variability, Yeo-Johnson inverted with lambdas from the annual tas).
2. MESMER-M-TP: neighbourhood PCA predictors of the monthly tas, gamma GLM mean mu.
3. Expected monthly pr = mu * c, where c = E[exp(residual)] of the PCA-KDE residual model. The KDE draws
   every component independently from a Gaussian mixture, so c has a closed form (`residual_factor`).
   The soft clip at 1.1 x the training maximum is left out.
4. Annual pr = unweighted mean of the 12 months (as in Phase 2).

Arms: "det" feeds the annual tas forced response alone. "mc" feeds N realizations of annual tas
(forced response + K2 control-run draws, prepared by the caller) with MESMER-M monthly variability; the
mean over realizations is the forced response of the delivered ensemble.

    <mesmer python> scripts/_mtp_forced.py --jobs <jobs.json> --esm CanESM5 [--threads 3]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np


def cap_threads(n: int) -> None:
    """Cap the joblib workers of this process (the mesmer LOWESS asks for every core); the caller sets BLAS threads."""
    import joblib

    original = joblib.Parallel.__init__

    def capped(self, n_jobs=None, *args, **kwargs):
        if n_jobs in (None, -1):
            n_jobs = n
        return original(self, n_jobs=n_jobs, *args, **kwargs)

    joblib.Parallel.__init__ = capped


def source_fingerprint() -> dict[str, str]:
    """Return the mesmer version and a hash of the source files used (the install is editable)."""
    import mesmer

    root = Path(mesmer.__file__).parent
    files = ["stats/_mtp_predictors.py", "stats/_glm.py", "stats/_xarray_pca.py", "stats/_kernel_density.py",
             "stats/_harmonic_model.py", "stats/_power_transformer.py", "stats/_auto_regression.py",
             "stats/_smoothing.py", "geospatial.py"]
    digest = hashlib.sha256()
    for f in files:
        digest.update((root / f).read_bytes())
    return {"mesmer_version": getattr(mesmer, "__version__", "unknown"), "mesmer_source": str(root),
            "mesmer_source_sha256": digest.hexdigest()[:16]}


def residual_factor(pca, kde) -> np.ndarray:
    """Return c (gridcell, month) = E[exp(r)] of the residual model r = mean + sum_c s_c w_c.

    Each score s_c is drawn independently: an atom of component c plus N(0, h^2). Hence
    log E[exp(r)] = mean + sum_c [log mean_i exp(w_c a_ic) + w_c^2 h^2 / 2].
    """
    comps = pca.params["components_"].transpose("month", "component", "gridcell").values  # (M, C, G)
    mean = pca.params["mean_"].transpose("month", "gridcell").values  # (M, G)
    atoms = kde.params["atoms"].transpose("year", "component", "month").values  # (I, C, M)
    h = float(kde.params.attrs["bandwidth"])
    out = np.empty(mean.shape)
    for m in range(comps.shape[0]):
        log_c = mean[m] + 0.5 * h ** 2 * (comps[m] ** 2).sum(0)
        for c in range(comps.shape[1]):
            t = np.outer(atoms[:, c, m], comps[m, c])  # (I, G)
            top = t.max(0)
            log_c += top + np.log(np.exp(t - top).mean(0))
        out[m] = log_c
    return np.exp(out).T


def cholesky_or_eigh(cov: np.ndarray) -> np.ndarray:
    """Return a factor A with A A^T = cov: Cholesky, or the eigen factor with negative eigenvalues set to 0."""
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        w, v = np.linalg.eigh(cov)
        return v * np.sqrt(np.clip(w, 0.0, None))


def monthly_time(years: np.ndarray):
    """Return the yearly (1 July) and monthly cftime coordinates of a run."""
    import cftime
    import xarray as xr

    ty = [cftime.DatetimeNoLeap(int(y), 7, 1) for y in years]
    tm = [cftime.DatetimeNoLeap(int(y), m, 1) for y in years for m in range(1, 13)]
    return ty, xr.DataArray(tm, dims="time", coords={"time": tm})


class Chain:
    """The trained MESMER-M and MESMER-M-TP modules of one ESM."""

    def __init__(self, mesmer_m_dir: Path, mtp_dir: Path):
        import xarray as xr
        from mesmer.stats import GammaGLM, GaussianKDE, HarmonicModel, LocalTemperaturePredictors, SklearnXarrayPCA

        def one(folder: Path, module: str) -> xr.Dataset:
            (path,) = sorted(folder.glob(f"params_{module}_*.nc"))
            return xr.open_dataset(path).load()

        h = one(mesmer_m_dir, "harmonic-model")
        self.training_m = sorted(set(h["scenario"].values.astype(str)))
        self.harmonic = HarmonicModel.from_params(h[["coeffs", "selected_order"]])
        self.m_lat, self.m_lon = h["lat"].values, h["lon"].values
        self.local_var = one(mesmer_m_dir, "local-variability")[["slope", "intercept"]]
        self.chol = [cholesky_or_eigh(c) for c in
                     one(mesmer_m_dir, "covariance")["localized_covariance"].transpose("month", ...).values]
        self.lambdas = one(mesmer_m_dir, "power-transformer")["lambda_coeffs"]
        aux = one(mtp_dir, "auxiliary")
        self.lat, self.lon = aux["lat"].values, aux["lon"].values
        self.training_max = aux["training_max"].transpose("gridcell", "month").values
        self.predictors = LocalTemperaturePredictors.from_params(one(mtp_dir, "predictors"))
        self.glm = GammaGLM.from_params(one(mtp_dir, "glm"))
        self.c = residual_factor(SklearnXarrayPCA.from_params(one(mtp_dir, "residual-pca")),
                                 GaussianKDE.from_params(one(mtp_dir, "residual-kde")))
        key = {k: i for i, k in enumerate(zip(np.round(self.m_lat, 4), np.round((self.m_lon + 180) % 360 - 180, 4)))}
        self.index = np.array([key[k] for k in zip(np.round(self.lat, 4), np.round(self.lon, 4))])

    def draw_monthly(self, years: np.ndarray, n: int, seed: int, buffer: int = 20) -> np.ndarray:
        """Return n draws (n, time, MESMER-M cell) of the transformed monthly AR(1) variability.

        Same process as mesmer `draw_auto_regression_monthly` (innovations with the localized covariance
        of each month, buffer of 20 years as in Phase 2), with the Cholesky factors taken once at load:
        the OpenBLAS Cholesky of that environment segfaults after the LOWESS worker pool has started.
        """
        rng = np.random.default_rng(seed)
        slope, intercept = self.local_var["slope"].values, self.local_var["intercept"].values  # (12, cell)
        n_steps, n_cells = len(years) + buffer, slope.shape[1]
        out = np.empty((n, n_steps, 12, n_cells))
        for m in range(12):
            z = rng.standard_normal((n * n_steps, n_cells))
            out[:, :, m, :] = (z @ self.chol[m].T).reshape(n, n_steps, n_cells)
        out = out.reshape(n, n_steps * 12, n_cells)
        for t in range(1, n_steps * 12):
            month = t % 12
            out[:, t] = intercept[month] + slope[month] * out[:, t - 1] + out[:, t]
        return out[:, buffer * 12:]

    def monthly_tas(self, annual: np.ndarray, years: np.ndarray, resid: np.ndarray | None) -> np.ndarray:
        """Return monthly tas (time, MESMER-M cell) from annual tas (year, MESMER-M cell).

        resid is one transformed variability draw (time, cell), Yeo-Johnson inverted with lambdas from the
        annual tas; None gives the harmonic model alone.
        """
        import xarray as xr
        from mesmer.stats import YeoJohnsonTransformer

        ty, tm = monthly_time(years)
        ann = xr.DataArray(annual, dims=("time", "gridcell"), coords={"time": ty})
        mon = self.harmonic.predict(ann, tm).transpose("time", "gridcell")
        if resid is None:
            return mon.values
        resid_da = xr.DataArray(resid, dims=("time", "gridcell"), coords={"time": tm["time"]})
        inv = YeoJohnsonTransformer("logistic").inverse_transform(ann, resid_da, self.lambdas)["inverted"]
        return mon.values + inv.transpose("time", "gridcell").values

    def expected_pr(self, monthly: np.ndarray) -> tuple[np.ndarray, float]:
        """Return the expected annual pr (year, M-TP cell) of monthly tas (time, MESMER-M cell), and the share
        of cell-months where mu exceeds the training maximum."""
        import xarray as xr

        n_years = monthly.shape[0] // 12
        arr = monthly[:, self.index].reshape(n_years, 12, -1).transpose(0, 2, 1)
        tas = xr.DataArray(arr, dims=("year", "gridcell", "month"),
                           coords={"year": np.arange(n_years), "month": np.arange(1, 13),
                                   "gridcell": np.arange(arr.shape[1]), "lat": ("gridcell", self.lat),
                                   "lon": ("gridcell", self.lon)})
        mu = self.glm.predict(self.predictors.transform(tas)).transpose("year", "gridcell", "month").values
        above = float((mu > self.training_max[None]).mean())
        return (mu * self.c[None]).mean(2), above


def run_esm(esm: str, job: dict, n_threads: int) -> None:
    """Write the det and mc expected pr of every scenario of one ESM, and its zero-tas climatology."""
    import xarray as xr

    cap_threads(n_threads)
    started = time.time()
    chain = Chain(Path(job["mesmer_m_dir"]), Path(job["mtp_dir"]))
    out = Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    attrs = {"esm": esm, "mesmer_m_params": job["mesmer_m_dir"], "mtp_params": job["mtp_dir"],
             "mesmer_m_training": ",".join(chain.training_m), "created": datetime.date.today().isoformat(),
             **source_fingerprint(),
             "method": "expected pr = gamma GLM mean x closed-form E[exp(residual)]; soft clip left out; "
                       "annual = unweighted mean of 12 months"}
    print(f"[{esm}] loaded in {time.time() - started:.0f} s; MESMER-M training {chain.training_m}", flush=True)
    coords = {"cell": np.arange(len(chain.lat)), "lat": ("cell", chain.lat), "lon": ("cell", chain.lon)}
    for item in job["scenarios"]:
        t0 = time.time()
        with xr.open_dataset(item["tas"]) as ds:
            tas = ds["tas"].load()
        years = tas["year"].values
        lat = xr.DataArray(chain.m_lat, dims="gridcell")
        lon = xr.DataArray(chain.m_lon, dims="gridcell")
        annual = tas.sel(lat=lat, lon=lon).transpose("year", "gridcell").values.astype(float)
        if item["scenario"] == "zero":
            annual = np.zeros((int(item["years"]), annual.shape[1]))
            years = np.arange(1850, 1850 + len(annual))
        det, above_det = chain.expected_pr(chain.monthly_tas(annual, years, None))
        noise = np.load(item["noise"]) if item.get("noise") else None
        n = 0 if noise is None else len(noise)
        mc = np.empty((n, *det.shape), np.float32)
        above_mc = []
        draws = chain.draw_monthly(years, n, int(item["seed"])) if n else None
        for k in range(n):
            mc[k], a = chain.expected_pr(chain.monthly_tas(annual + noise[k][: len(annual)], years, draws[k]))
            above_mc.append(a)
        del draws
        ds = xr.Dataset({"pr_det": (("year", "cell"), det.astype(np.float32)),
                         "pr_mc": (("realisation", "year", "cell"), mc),
                         "c": (("cell", "month"), chain.c.astype(np.float32))},
                        coords={"year": years, "month": np.arange(1, 13), "realisation": np.arange(n), **coords},
                        attrs={**attrs, "scenario": item["scenario"], "tas_input": item["tas"],
                               "mu_above_training_max_det": above_det,
                               "mu_above_training_max_mc": float(np.mean(above_mc)) if above_mc else np.nan,
                               "units": "mm/day", "seed": int(item["seed"])})
        tmp = out / f".{item['scenario']}.nc.part"
        ds.to_netcdf(tmp, encoding={"pr_mc": {"zlib": True, "complevel": 3}})
        tmp.rename(out / f"{item['scenario']}.nc")
        print(f"[{esm}] {item['scenario']}: {len(years)} years, {n} realisations, {time.time() - t0:.0f} s", flush=True)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", required=True, type=Path)
    parser.add_argument("--esm", required=True)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args(argv)
    jobs = json.loads(args.jobs.read_text())
    run_esm(args.esm, jobs[args.esm], args.threads)
    return 0


if __name__ == "__main__":
    sys.exit(main())
