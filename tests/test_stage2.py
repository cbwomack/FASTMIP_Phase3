"""Tests of the Stage 2 analysis (fastmip.ingest, fastmip.stage2) on small synthetic inputs; no data on disk."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from fastmip import ingest, kit
from fastmip.stage1 import metrics as s1_metrics
from fastmip.stage2 import anchors, metrics, pipeline, registry, truth

REGIONS = np.array(["GIC", "NWN", "NEN"])
YEARS = np.arange(2000, 2060)
QUANTILES = kit.load_spec()["quantiles"]


def test_pr_log_ratio_round_trip_and_spec_rule() -> None:
    pr = np.array([[0.0, 0.05, 3.2], [12.0, 0.3, 1.0]])
    clim = np.array([0.2, 0.05, 2.5])
    assert np.allclose(truth.from_log_ratio(truth.to_log_ratio(pr, clim), clim), pr)
    assert truth.to_log_ratio(clim, clim) == pytest.approx(np.zeros(3))
    fixed = kit.load_spec()["variables"]["pr"]["fixed_attributes"]
    assert truth.EPSILON == fixed["epsilon_mm_day"] and fixed["log_base"] == 10


def test_exact_emulator_has_zero_error() -> None:
    rng = np.random.default_rng(0)
    t = rng.normal(size=(40, 3))
    s = metrics.error_scores(t, t.copy(), np.ones(40, bool), np.ones(3), np.ones(40, int))
    assert np.all(s["rmse"] == 0) and np.all(s["bias"] == 0) and np.all(s["rmse_over_noise"] == 0)


def test_noise_floor_uses_the_harmonic_mean_member_count() -> None:
    n = np.array([1, 1, 4, 4])
    floor = metrics.noise_floor(np.array([2.0]), n, np.ones(4, bool))
    assert floor == pytest.approx(2.0 / np.sqrt(1.6))  # harmonic mean of 1, 1, 4, 4 is 1.6
    assert metrics.noise_floor(np.array([2.0]), n, np.array([False, False, True, True])) == pytest.approx(1.0)


def test_error_scores_need_enough_years() -> None:
    mask = np.zeros(40, bool)
    mask[:metrics.MIN_GROUP_YEARS - 1] = True
    s = metrics.error_scores(np.zeros((40, 2)), np.ones((40, 2)), mask, np.ones(2), np.ones(40, int))
    assert np.isnan(s["rmse"]).all()


def test_anchor_position_is_zero_at_pattern_scaling_and_one_at_the_best_form() -> None:
    mse_ps, mse_best = np.array([4.0, 2.0, 1.0, 3.0]), np.array([1.0, 1.0, 1.5, 1.0])
    eligible = np.array([True, True, True, False])
    assert metrics.anchor_position(mse_ps, mse_ps, mse_best, eligible)[:2] == pytest.approx([0.0, 0.0])
    assert metrics.anchor_position(mse_ps, mse_best, mse_best, eligible)[:2] == pytest.approx([1.0, 1.0])
    s = metrics.anchor_position(mse_ps, mse_ps, mse_best, eligible)
    assert np.isnan(s[2]) and np.isnan(s[3])  # best form worse than pattern scaling; not eligible


def test_band_of_known_width_gives_known_coverage() -> None:
    values = np.tile(np.arange(100.0)[:, None], (1, 2))
    low, high = np.full((100, 2), 10.0), np.full((100, 2), 89.0)
    share, count = metrics.coverage(values, low, high, np.ones(100, bool))
    assert share == pytest.approx([0.8, 0.8]) and np.all(count == 100)
    members = np.stack([values, np.full_like(values, np.nan)])  # a second member with no data
    share, count = metrics.coverage(members, low, high, np.arange(100) < 50)
    assert share == pytest.approx([0.8, 0.8]) and np.all(count == 50)


def test_gaussian_band_covers_the_nominal_share() -> None:
    rng = np.random.default_rng(1)
    values = rng.normal(size=(20000, 1))
    z = 1.6448536269514722  # 95 % quantile of the standard normal
    share, _ = metrics.coverage(values, np.full_like(values, -z), np.full_like(values, z), np.ones(20000, bool))
    assert share[0] == pytest.approx(metrics.NOMINAL_COVERAGE, abs=0.01)


def test_descriptors_of_a_peak_and_decline() -> None:
    years = np.arange(2000, 2011)
    gmt = np.array([0, 1, 2, 3, 4, 5, 4, 3, 2, 3, 3], float)
    d = truth.descriptors(years, gmt)
    assert d["peak_gmt"] == 5 and d["peak_year"] == 2005 and d["drawdown"] == 3 and d["trough_year"] == 2008
    assert d["decline_rate"] == pytest.approx(10.0)
    assert np.isnan(truth.descriptors(years, years - 2000.0)["decline_rate"])


def test_registry_entries_point_to_written_tables() -> None:
    for m in registry.REGISTRY.values():
        assert m.table in {"a1_regions", "a2_regions", "a5_regions"} and m.step in {"A1", "A2", "A5"}


# --- end to end on synthetic files -------------------------------------------------------------


def synthetic_truth(rng: np.random.Generator) -> tuple[xr.Dataset, np.ndarray]:
    """Return a truth dataset of one ESM (three regions, 60 years, one member) and its forced response."""
    forced = np.linspace(0, 2, len(YEARS))[:, None] * np.array([1.0, 1.5, 0.5])
    regime = np.where(YEARS < 2030, 1, 2).astype(np.int8)
    pair = truth.PairTruth("ESM-A", "synthetic", "tas", "SSP", YEARS, REGIONS, forced + rng.normal(0, 0.3, forced.shape),
                           np.ones(len(YEARS), int), np.ones(len(YEARS), bool), regime, np.full(3, 0.3),
                           forced[:, 0], forced[:, 0], 0, 1, 500, truth.descriptors(YEARS, forced[:, 0]))
    return truth.to_dataset([pair], "tas", "synthetic"), forced


def write_statistics(folder: Path, mean: np.ndarray, years: np.ndarray, sd: float | None = None) -> ingest.Emulator:
    """Write one regional statistics file in the submission layout; quantiles from a normal band of sd."""
    emulator = ingest.Emulator(folder.name, folder)
    data = {"tas_mean": (("esm", "year", "region"), mean[None].astype(np.float32))}
    if sd is not None:
        from scipy.stats import norm

        q = np.array([mean + norm.ppf(p) * sd for p in QUANTILES])[:, None]
        data |= {"tas": (("quantile", "esm", "year", "region"), q.astype(np.float32)),
                 "tas_std": (("esm", "year", "region"), np.full((1, *mean.shape), sd, np.float32))}
    ds = xr.Dataset(data, coords={"quantile": QUANTILES, "esm": ["ESM-A"], "year": years, "region": REGIONS},
                    attrs={"n_realisations": 200 if sd is not None else 1})
    path = ingest.statistics_path(emulator, "tas", "synthetic")
    path.parent.mkdir(parents=True)
    ds.to_netcdf(path)
    return emulator


def test_reader_aligns_years_and_drops_missing_values(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    t, forced = synthetic_truth(rng)
    years = np.arange(1990, 2060)  # starts before the truth
    mean = np.vstack([np.zeros((10, 3)), forced])
    mean[-5:] = np.nan  # missing after the last driver year
    emulator = write_statistics(tmp_path / "EMU", mean, years, sd=0.3)
    assert ingest.available(emulator) == [("tas", "synthetic")]
    a = ingest.align(t, ingest.load_regional(emulator, "tas", "synthetic"), "ESM-A", "tas", "synthetic")
    assert a.years[0] == 2000 and a.years[-1] == 2054 and list(a.regions) == list(REGIONS)
    assert np.allclose(a.high - a.low, 2 * 1.6448536 * 0.3, atol=1e-5)
    assert ingest.align(t, ingest.load_regional(emulator, "tas", "synthetic"), "ESM-A", "tas", "synthetic",
                        last_year=2040).years[-1] == 2040


def test_pipeline_scores_truth_anchors_and_an_emulator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(3)
    t, forced = synthetic_truth(rng)
    truth_root = tmp_path / "truth"
    path = ingest.truth_path(truth_root, "tas", "synthetic")
    path.parent.mkdir(parents=True)
    t.to_netcdf(path)
    observed = t["tas_mean"].sel(esm="ESM-A").values
    ps = forced + np.array([0.4, -0.3, 0.2])  # a worse fit than the best form
    best = forced + 0.05
    root = tmp_path / "anchors"
    write_statistics(root / anchors.PATTERN_SCALING, ps, YEARS)
    write_statistics(root / anchors.BEST_FORM, best, YEARS)
    exact = write_statistics(tmp_path / "EXACT", observed, YEARS, sd=0.3)
    like_ps = write_statistics(tmp_path / "LIKE-PS", ps, YEARS)
    like_best = write_statistics(tmp_path / "LIKE-BEST", best, YEARS)
    detectable = {g: {r: s1_metrics.DETECT_A for r in REGIONS} for g in metrics.GROUPS}
    monkeypatch.setattr(pipeline, "stage1_classes", lambda *args: detectable)
    tables = pipeline.evaluate([exact, like_ps, like_best], truth_root, root, out=None)
    a1 = tables["a1_regions"].query("group == 'all'").set_index("emulator")
    assert np.allclose(a1.loc["EXACT", "rmse"], 0.0, atol=1e-6)  # files are float32
    a2 = tables["a2_regions"].query("group == 'all'").set_index("emulator")
    assert np.allclose(a2.loc["LIKE-PS", "s"], 0.0, atol=1e-6) and np.allclose(a2.loc["LIKE-BEST", "s"], 1.0, atol=1e-6)
    assert set(tables["a2_regions"]["group"]) == {"all", "ramp_up", "recovery", "stabilization"}
    a5 = tables["a5_summary"].query("group == 'all'")
    assert list(a5["emulator"]) == ["EXACT"] and a5["coverage_pooled"].iloc[0] == pytest.approx(1.0)
    summary = tables["a1_summary"].query("group == 'all' and emulator == 'LIKE-PS'")
    assert summary["n_regions"].iloc[0] == 3


# --- member statistics and member coverage -----------------------------------------------------


def test_member_statistics_respect_the_minimum_member_count() -> None:
    rng = np.random.default_rng(4)
    members = rng.normal(size=(30, 4, 2))
    members[truth.MIN_MEMBERS_SD - 1:, 0] = np.nan  # year 0: one member too few for the sd
    members[truth.MIN_MEMBERS_QUANTILES:, 1] = np.nan  # year 1: exactly the quantile minimum
    sd, q = truth.member_statistics(members, QUANTILES)
    assert np.isnan(sd[0]).all() and np.isnan(q[:, 0]).all()
    assert sd[1] == pytest.approx(members[: truth.MIN_MEMBERS_QUANTILES, 1].std(0, ddof=1))
    assert q[:, 1] == pytest.approx(np.quantile(members[: truth.MIN_MEMBERS_QUANTILES, 1], QUANTILES, axis=0))
    assert np.isfinite(q[:, 2:]).all() and np.all(np.diff(q[:, 2], axis=0) >= 0)


def test_recentre_moves_the_member_mean_and_keeps_an_unbiased_spread() -> None:
    rng = np.random.default_rng(5)
    members = rng.normal(3.0, 2.0, size=(10, 4000, 1))
    out = metrics.recentre(members, np.zeros((4000, 1)))
    assert np.allclose(out.mean(0), 0.0)
    assert out.var(0, ddof=0).mean() == pytest.approx(4.0, rel=0.03)  # unbiased: sigma^2, not sigma^2 (n-1)/n


def member_truth(rng: np.random.Generator, n: int, sd: float) -> tuple[xr.Dataset, np.ndarray]:
    """Return a truth dataset of one ESM with n members of white noise (sd) about a forced response."""
    forced = np.linspace(0, 2, len(YEARS))[:, None] * np.array([1.0, 1.5, 0.5])
    members = forced[None] + rng.normal(0, sd, (n, *forced.shape))
    pair = truth.PairTruth("ESM-A", "synthetic", "tas", "SSP", YEARS, REGIONS, members.mean(0),
                           np.full(len(YEARS), n), np.ones(len(YEARS), bool), np.ones(len(YEARS), np.int8),
                           np.full(3, sd), forced[:, 0], forced[:, 0], 0, 1, 500, truth.descriptors(YEARS, forced[:, 0]),
                           members=members, member_labels=[f"r{i + 1}" for i in range(n)])
    return truth.to_dataset([pair], "tas", "synthetic"), forced


def test_truth_file_holds_members_quantiles_and_sd(tmp_path: Path) -> None:
    rng = np.random.default_rng(6)
    t, _ = member_truth(rng, 25, 0.3)
    assert t["tas_members"].dims == ("esm", "member", "year", "region") and t.sizes["member"] == 25
    assert list(t["member_id"].values[0][:2]) == ["r1", "r2"]
    assert t["tas"].dims == ("quantile", "esm", "year", "region") and np.isfinite(t["tas"]).all()
    assert float(t["tas_std"].mean()) == pytest.approx(0.3, rel=0.05)
    path = tmp_path / "t.nc"
    t.to_netcdf(path)
    back = xr.open_dataset(path)
    a = ingest.align(back, back.rename(tas_mean="mean"), "ESM-A", "tas", "synthetic")
    assert a.members.shape == (25, len(YEARS), 3)


def test_member_coverage_of_a_band_from_the_true_spread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(7)
    sd = 0.3
    t, forced = member_truth(rng, 50, sd)
    truth_root = tmp_path / "truth"
    path = ingest.truth_path(truth_root, "tas", "synthetic")
    path.parent.mkdir(parents=True)
    t.to_netcdf(path)
    root = tmp_path / "anchors"
    write_statistics(root / anchors.PATTERN_SCALING, forced + 0.2, YEARS)
    write_statistics(root / anchors.BEST_FORM, forced, YEARS)
    exact = write_statistics(tmp_path / "EXACT", forced, YEARS, sd=sd)
    shifted = write_statistics(tmp_path / "SHIFTED", forced + 2 * sd, YEARS, sd=sd)
    monkeypatch.setattr(pipeline, "stage1_classes", lambda *args: {})
    a5 = pipeline.evaluate([exact, shifted], truth_root, root, out=None)["a5_summary"].query("group == 'all'")
    a5 = a5.set_index("emulator")
    assert a5.loc["EXACT", "coverage_members_pooled"] == pytest.approx(0.90, abs=0.02)
    assert a5.loc["EXACT", "n_member_values"] == 50 * len(YEARS) * 3 and np.isnan(a5.loc["EXACT", "coverage_pooled"])
    # A forced-response error lowers the member coverage; recentring on the emulator mean removes it.
    assert a5.loc["SHIFTED", "coverage_members_pooled"] < 0.5
    assert a5.loc["SHIFTED", "coverage_members_recentred_pooled"] == pytest.approx(0.90, abs=0.02)


# --- Monte Carlo debiasing of A1 and A2 --------------------------------------------------------


def aligned(truth_: np.ndarray, mean: np.ndarray, std: np.ndarray | None = None) -> ingest.Aligned:
    """Return an aligned pair of one ESM with one member per year, unit control sd and one regime."""
    n_years, n_regions = truth_.shape
    return ingest.Aligned("ESM-A", "synthetic", "tas", np.arange(n_years), np.array([f"R{i}" for i in range(n_regions)]),
                          truth_, mean, np.ones(n_years, int), np.ones(n_years, bool), np.ones(n_years, np.int8),
                          np.ones(n_regions), std=std)


def draws(rng: np.random.Generator, error: float, sd: float, n_real: int, n_years: int = 20,
          n_draws: int = 4000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return truth, kit mean and kit std (fastmip_postprocess.statistics); each region column is one independent draw.

    The forced response is truth + error, so its true MSE is error^2; the n_real realisations add white noise of sd.
    """
    truth_ = np.linspace(0, 2, n_years)[:, None] * np.ones(n_draws)
    sample = (truth_ + error + rng.normal(0, sd, (n_real, n_years, n_draws))).astype(np.float32)
    _, mean, std = kit.load_postprocess().statistics(sample, QUANTILES)
    return truth_, np.asarray(mean, float), np.asarray(std, float)


EMU = ingest.Emulator("EMU", Path("EMU"))
A1_PAIRS = {f"rmse_over_noise_debiased_{s}": f"rmse_over_noise_{s}" for s in ("median", "q25", "q75", "pooled")}
A1_PAIRS["share_above_noise_debiased"] = "share_above_noise"
A2_PAIRS = {"s_debiased_median": "s_median", "s_debiased_q25": "s_q25", "s_debiased_q75": "s_q75",
            "share_below_ps_debiased": "share_below_ps", "share_above_best_debiased": "share_above_best",
            "s_raw_debiased_median": "s_raw_median"}


def test_debiasing_changes_nothing_without_std_or_with_one_realisation() -> None:
    rng = np.random.default_rng(10)
    t = rng.normal(size=(30, 3))
    mean, std = t + rng.normal(0, 0.3, t.shape), np.full(t.shape, 0.3)
    ps, best = aligned(t, t + 0.5), aligned(t, t + 0.1)
    classes = {g: {"R0": s1_metrics.DETECT_A, "R1": s1_metrics.DETECT_A} for g in metrics.GROUPS}
    for a, n_real in ((aligned(t, mean), 50), (aligned(t, mean, std), 1)):
        a1 = pipeline.a1_frame(EMU, a, "SSP", n_real)
        assert a1["mse_debiased"].equals(a1["mse"]) and (a1.query("group == 'all'")["mse_mc"] == 0).all()
        assert a1["rmse_over_noise_debiased"].equals(a1["rmse_over_noise"]) and a1["sampling_over_noise"].isna().all()
        a2 = pipeline.a2_frame(EMU, a, ps, best, "SSP", classes, n_real)
        assert a2["s"].notna().any() and a2["s_debiased"].equals(a2["s"]) and a2["s_raw_debiased"].equals(a2["s_raw"])
        out = pipeline.summarize(a1, a2, pd.DataFrame(), pd.Series(1.0, index=a.regions))
        for table, pairs in (("a1_summary", A1_PAIRS), ("a2_summary", A2_PAIRS)):
            row = out[table].query("group == 'all'").iloc[0]
            assert all(row[d] == row[r] for d, r in pairs.items()), table


def test_signed_debiased_mse_recovers_the_forced_response_error() -> None:
    rng = np.random.default_rng(11)
    sd, n_real = 0.5, 10
    for error in (0.3, 0.0):  # 0.0: an exact forced response, where single draws go negative
        t, mean, std = draws(rng, error, sd, n_real)
        mask = np.ones(len(t), bool)
        mc = metrics.mc_variance(std, n_real, mask, t.shape[1])
        s = metrics.error_scores(t, mean, mask, np.ones(t.shape[1]), np.ones(len(t), int), mc)
        assert mc.mean() == pytest.approx(sd ** 2 / n_real, rel=0.01)
        assert s["mse"].mean() == pytest.approx(error ** 2 + sd ** 2 / n_real, abs=1e-3)  # raw: high by sd^2 / R
        assert s["mse_debiased"].mean() == pytest.approx(error ** 2, abs=1e-3)
    negative = s["mse_debiased"] < 0
    assert negative.mean() > 0.2
    assert np.mean(s["rmse_over_noise_debiased"] ** 2) > 2e-3  # clipped per draw (noise_sd 1): biased upward


def test_debiased_ratio_clips_only_at_the_sqrt() -> None:
    rng = np.random.default_rng(14)
    sd, n_real = 0.5, 10
    t, mean, std = draws(rng, 0.0, sd, n_real, n_draws=200)
    rows = pipeline.a1_frame(EMU, aligned(t, mean, std), "SSP", n_real).query("group == 'all'")
    negative = rows["mse_debiased"] < 0
    assert negative.any() and (rows.loc[negative, "rmse_over_noise_debiased"] == 0).all()
    assert np.allclose(rows["mse_debiased"], rows["mse"] - rows["mse_mc"])
    assert np.allclose(rows["sampling_over_noise"], np.sqrt(rows["mse_mc"]) / rows["noise_sd"])
    weights = pd.Series(1.0, index=rows["region"])
    summary = pipeline.summarize(rows, pd.DataFrame(), pd.DataFrame(), weights)["a1_summary"].iloc[0]
    signed = max(rows["mse_debiased"].mean(), 0.0) / np.mean(rows["noise_sd"] ** 2)
    assert summary["rmse_over_noise_debiased_pooled"] == pytest.approx(np.sqrt(signed))


def test_pooled_ratio_pools_signed_values_and_clamps_only_before_the_sqrt() -> None:
    noise, w = np.ones(2), np.ones(2)
    signed = np.array([-0.5, 1.0])
    assert metrics.pooled_ratio(signed, noise, w) == pytest.approx(np.sqrt(0.25))
    assert metrics.pooled_ratio(np.clip(signed, 0, None), noise, w) == pytest.approx(np.sqrt(0.5))  # differs
    assert metrics.pooled_ratio(np.array([-0.5, -0.1]), noise, w) == 0.0
    assert metrics.pooled_ratio(np.array([0.5, 1.0]), noise, np.array([3.0, 1.0])) == pytest.approx(np.sqrt(0.625))


def test_debiased_anchor_position_recovers_the_true_position() -> None:
    rng = np.random.default_rng(12)
    sd, n_real, e_ps, e_best = 0.6, 4, 0.4, 0.1
    gap, mc = e_ps ** 2 - e_best ** 2, sd ** 2 / n_real
    classes = {g: {f"R{i}": s1_metrics.DETECT_A for i in range(4000)} for g in metrics.GROUPS}
    for s_true in (0.5, 1.0):  # 1.0: the forced response equals the best form
        t, mean, std = draws(rng, np.sqrt(e_ps ** 2 - s_true * gap), sd, n_real)
        a2 = pipeline.a2_frame(EMU, aligned(t, mean, std), aligned(t, t + e_ps), aligned(t, t + e_best), "SSP",
                               classes, n_real).query("group == 'all'")
        assert a2["s_debiased"].mean() == pytest.approx(s_true, abs=0.02)
        assert a2["s"].mean() == pytest.approx(s_true - mc / gap, abs=0.02)
        assert a2["s_raw_debiased"].equals(a2["s_debiased"])  # every region eligible
    assert (a2["mse_emulator_debiased"] < 0).mean() > 0.2


def test_kit_mean_and_std_come_from_the_same_sample_on_the_scored_scale() -> None:
    rng = np.random.default_rng(13)
    pp = kit.load_postprocess()
    rule = kit.load_spec()["variables"]["pr"]["fixed_attributes"]
    weights = rng.uniform(0.1, 1, (2, 4, 5))
    clim = rng.uniform(0.5, 4, (4, 5)).astype(np.float32)
    pr = rng.gamma(2.0, 1.5, (6, 3, 4, 5)).astype(np.float32)  # realisation, year, lat, lon
    sample = pp.log_ratio(pp.region_mean(pr, weights), pp.region_mean(clim, weights), rule)  # as postprocess
    _, mean, std = pp.statistics(sample, QUANTILES)
    assert mean == pytest.approx(sample.mean(0), rel=1e-6) and std == pytest.approx(sample.std(0, ddof=1), rel=1e-5)
    log_of_mean = pp.log_ratio(pp.region_mean(pr.mean(0), weights), pp.region_mean(clim, weights), rule)
    assert not np.allclose(mean, log_of_mean, atol=1e-4)  # the estimand is the expected log ratio
    # std^2 / n is the variance of that mean: independent years stand in for repeated draws
    n_real = 5
    _, mean, std = pp.statistics(rng.normal(0, 0.7, (n_real, 40000, 1)), QUANTILES)
    assert np.var(mean, ddof=1) == pytest.approx(np.mean(std.astype(float) ** 2) / n_real, rel=0.03)


# --- T-004: out-of-sample idealized anchors ------------------------------------------------------

POOL = ("historical", "ssp126", "ssp370", "ssp585", "ssp534-over", "ssp119")


def _runs(*names: str) -> list:
    """Return stand-in runs of which only `.name` is read."""
    from types import SimpleNamespace

    return [SimpleNamespace(name=n) for n in names]


def test_fold_check_rejects_the_scored_scenario_and_its_left_out_pieces() -> None:
    """check_fold raises on the scored run or a leave_out piece and passes a clean fold."""
    from fastmip import mesmer_arms as ma
    from fastmip.stage1 import oos

    with pytest.raises(ValueError, match="Leak"):
        oos.check_fold(_runs("historical", "ssp585"), "ssp585")
    for scenario in ma.LEAVE_OUT_EXTRA:
        for piece in ma.leave_out(scenario):
            with pytest.raises(ValueError, match="Leak"):
                oos.check_fold(_runs("historical", piece), scenario)
    oos.check_fold(_runs("historical", "ssp126"), "ssp585")


def test_training_fold_raises_on_an_injected_leak_and_returns_a_clean_fold() -> None:
    """training_fold raises when the training callable leaks the scored run and returns a clean list as is."""
    from fastmip.stage1 import oos

    clean = _runs("historical", "ssp126", "ssp370")
    with pytest.raises(ValueError, match="Leak"):
        oos.training_fold(None, "ssp585", "tas", training=lambda *a: (_runs("ssp585", "ssp126"), []))
    runs, missing = oos.training_fold(None, "ssp585", "tas", training=lambda *a: (clean, ["x"]))
    assert runs is clean and missing == ["x"]


def test_real_training_runs_leave_out_each_pool_scenario(monkeypatch: pytest.MonkeyPatch) -> None:
    """mesmer_arms.training_runs (arm A1) drops the scored pool scenario from its own fold."""
    from types import SimpleNamespace

    from fastmip import mesmer_arms as ma
    from fastmip.stage1 import oos

    monkeypatch.setattr(ma.ef, "training_set", lambda data, *a: (_runs(*POOL), ""))
    data = SimpleNamespace(model="FAKE")
    for scenario in ("ssp126", "ssp370", "ssp585", "ssp534-over", "ssp119"):
        runs, missing = oos.training_fold(data, scenario, "tas")
        names = {r.name for r in runs}
        assert scenario not in names and names == set(POOL) - {scenario} and missing == []


def test_memory_start_first_holds_a_constant_driver_and_matches_a_long_prehistory() -> None:
    """filtered(..., "first") keeps a constant at its value and equals a zero start after a long constant past."""
    from fastmip.stage1 import forms

    g = np.full(50, 1.3)
    assert np.allclose(forms.filtered(g, 30.0, "first"), 1.3)
    assert not np.allclose(forms.filtered(g, 30.0, "zero"), 1.3)
    ramp = 0.8 + np.linspace(0, 2, 80) + 0.1 * np.sin(np.arange(80))
    for tau in (3.0, 30.0):
        long = forms.filtered(np.concatenate([np.full(2000, ramp[0]), ramp]), tau, "zero")[-len(ramp):]
        assert np.allclose(forms.filtered(ramp, tau, "first"), long, atol=1e-10)


def _irf_truth(g: np.ndarray) -> np.ndarray:
    """Return a known memory response (year, 3) to g: a G + b filtered(G, 30, first) + c per region."""
    from fastmip.stage1 import forms

    a, b, c = np.array([0.5, 1.0, -0.2]), np.array([1.0, 0.4, 0.9]), np.array([0.1, -0.3, 0.0])
    return np.outer(g, a) + np.outer(forms.filtered(g, 30.0, "first"), b) + c


def test_pooled_fit_recovers_a_known_memory_response_and_ignores_zero_weight_rows() -> None:
    """fit_pooled on two pieces with nonzero starts predicts a third driver; a zero-weight piece changes nothing."""
    from fastmip.stage1 import forms, oos

    t = np.arange(120)
    g1 = 0.6 + 0.03 * t
    g2 = 0.9 + 2.5 * np.sin(np.pi * t / 120)
    parts = [oos.Piece("a", g1, _irf_truth(g1), np.ones(len(t))),
             oos.Piece("b", g2, _irf_truth(g2), np.full(len(t), 0.5))]
    weights = np.full(3, 1 / 3)
    fit = oos.fit_pooled(forms.IRF, parts, weights)
    g3 = 1.1 + np.minimum(0.04 * t, 3.0) - np.maximum(0, 0.03 * (t - 80))
    assert np.allclose(forms.evaluate(fit, g3, start="first"), _irf_truth(g3), atol=1e-3)
    junk = oos.Piece("junk", g1[::-1] + 5.0, np.full((len(t), 3), 40.0), np.zeros(len(t)))
    fit_junk = oos.fit_pooled(forms.IRF, [*parts, junk], weights)
    assert np.allclose(forms.evaluate(fit_junk, g3, start="first"), forms.evaluate(fit, g3, start="first"),
                       atol=1e-8)


def test_oos_anchor_files_load_with_ingest_and_carry_in_sample_zero(tmp_path: Path) -> None:
    """write_statistics files of an -oos anchor load through ingest, with in_sample 0 and the pr extras."""
    from fastmip.stage1 import oos

    emus = oos.emulators(tmp_path)
    assert not emus[oos.PS_OOS].in_sample and not emus[oos.MEM_OOS].in_sample
    assert emus[oos.PS_GMT].in_sample and emus[oos.MEM_GMT].in_sample
    attrs = {"in_sample": 0, "n_realisations": 1}
    rng = np.random.default_rng(4)
    for variable in ("tas", "pr"):
        values = rng.normal(0, 1, (len(YEARS), len(REGIONS)))
        extra = None if variable == "tas" else {"pr_mm_day": ("mm/day", [values + 3]),
                                                "pr_mean_kit_reference": ("1", [values / 10])}
        anchors.write_statistics(tmp_path, oos.PS_OOS, variable, "synthetic",
                                 [("ESM-A", YEARS, values, "PS")], REGIONS, attrs, extra)
        ds = ingest.load_regional(emus[oos.PS_OOS], variable, "synthetic")
        assert ds is not None and ds.attrs["in_sample"] == 0
        assert np.allclose(ds["mean"].sel(esm="ESM-A").values, values, atol=1e-6)  # float32 file
        assert list(ds["region"].values) == list(REGIONS) and list(ds["year"].values) == list(YEARS)


def test_to_spec_clips_negative_pr_before_the_log_ratio() -> None:
    """to_spec clips pr below 0 mm/day before the log ratio, counts the clips, and passes tas through."""
    from fastmip.stage1 import oos

    clim = np.array([2.0, 1.0])
    values = np.array([[-0.5, 1.0], [2.0, -1e-3]])
    out, clipped = oos.to_spec(values, "pr", clim)
    assert clipped == 2
    assert np.allclose(out, truth.to_log_ratio(np.array([[0.0, 1.0], [2.0, 0.0]]), clim))
    tas, n = oos.to_spec(values, "tas", None)
    assert tas is values and n == 0


# --- T-006: pr climatology of idealized chains, per-ESM realisation counts --------------------------


def _fake_chain(monkeypatch: pytest.MonkeyPatch, esm: str, scenario: str) -> tuple[np.ndarray, list[str]]:
    """Patch the loaders of truth.build_pair with a 100-year chain from 1850; return the forced pr and a call log."""
    from types import SimpleNamespace

    from fastmip.stage1 import gmt_view, inputs

    spec = truth.find_spec(esm, scenario)
    years = np.arange(1850, 1950)
    pr = 2.0 + np.linspace(0.0, 1.0, len(years))[:, None] * np.ones((1, len(REGIONS)))  # a forced ramp from 1850
    g = np.linspace(0.0, 2.0, len(years))
    run = inputs.RunData(esm, scenario, "pr", years, g, pr, np.ones(len(years), int), np.ones(len(years), int),
                         [(spec.pieces[0].experiment, 1850, 1949)], REGIONS, REGIONS)
    calls: list[str] = []
    monkeypatch.setattr(truth.inputs, "load_run", lambda *a, **k: run)
    monkeypatch.setattr(gmt_view, "series", lambda *a: (years, g))
    monkeypatch.setattr(truth.inputs, "load_control",
                        lambda *a: SimpleNamespace(members=["r1"], regional=[np.zeros((50, len(REGIONS)))]))
    monkeypatch.setattr(truth.metrics, "annual_sd", lambda pool: np.full(len(REGIONS), 0.1))
    monkeypatch.setattr(truth, "load_members", lambda *a: (pr[None], ["r1"], []))
    monkeypatch.setattr(truth, "control_climatology", lambda *a: calls.append("control") or np.full(len(REGIONS), 2.0))
    return pr, calls


def test_idealized_chain_from_1850_takes_the_control_climatology(monkeypatch: pytest.MonkeyPatch) -> None:
    """An idealized 1pctCO2 chain starting in 1850 (offset 0) uses the control mean, not the 1850-1900 ramp mean."""
    pr, calls = _fake_chain(monkeypatch, "CanESM5", "1pctCO2-cdr")
    pair = truth.build_pair(None, pd.DataFrame(), "CanESM5", "1pctCO2-cdr", "pr", 2300)
    assert pair.year_offset == 0 and calls == ["control"]
    assert np.allclose(pair.clim, 2.0) and not np.allclose(pair.clim, pr[:51].mean(0))
    assert "piControl mean" in pair.notes[-1] or "esm-piControl mean" in pair.notes[-1]


def test_scenario_chain_keeps_the_1850_1900_climatology(monkeypatch: pytest.MonkeyPatch) -> None:
    """A chain that opens with historical keeps the ensemble mean of 1850-1900 and never reads the control mean."""
    pr, calls = _fake_chain(monkeypatch, "CanESM5", "ssp534-over")
    pair = truth.build_pair(None, pd.DataFrame(), "CanESM5", "ssp534-over", "pr", 2300)
    assert calls == [] and np.allclose(pair.clim, pr[:51].mean(0))
    assert pair.notes[-1] == "pr_clim: ensemble mean 1850-1900"


def _two_esm_file(folder: Path, means: dict[str, np.ndarray], sd: float | None = None,
                  counts: dict[str, int] | None = None) -> ingest.Emulator:
    """Write a regional tas statistics file of several ESMs; counts adds the coordinate n_realisations(esm)."""
    emulator = ingest.Emulator(folder.name, folder)
    esms = list(means)
    mean = np.stack([means[e] for e in esms])
    data = {"tas_mean": (("esm", "year", "region"), mean.astype(np.float32))}
    if sd is not None:
        data["tas_std"] = (("esm", "year", "region"), np.full(mean.shape, sd, np.float32))
    coords: dict[str, object] = {"esm": esms, "year": YEARS, "region": REGIONS}
    if counts is not None:
        coords["n_realisations"] = ("esm", np.array([counts[e] for e in esms], np.int32))
    attrs = {"n_realisations": min(counts.values()) if counts else (200 if sd is not None else 1)}
    path = ingest.statistics_path(emulator, "tas", "synthetic")
    path.parent.mkdir(parents=True)
    xr.Dataset(data, coords=coords, attrs=attrs).to_netcdf(path)
    return emulator


def test_unequal_realisation_counts_reach_the_debiasing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """200 and 400 realisations per ESM: each ESM's MC variance is std^2 / its own count, in A1 and in A2."""
    rng = np.random.default_rng(5)
    forced = np.linspace(0, 2, len(YEARS))[:, None] * np.array([1.0, 1.5, 0.5])
    pairs = [truth.PairTruth(esm, "synthetic", "tas", "SSP", YEARS, REGIONS, forced + rng.normal(0, 0.3, forced.shape),
                             np.ones(len(YEARS), int), np.ones(len(YEARS), bool), np.ones(len(YEARS), np.int8),
                             np.full(3, 0.3), forced[:, 0], forced[:, 0], 0, 1, 500, truth.descriptors(YEARS, forced[:, 0]))
             for esm in ("ESM-A", "ESM-B")]
    truth_root = tmp_path / "truth"
    path = ingest.truth_path(truth_root, "tas", "synthetic")
    path.parent.mkdir(parents=True)
    truth.to_dataset(pairs, "tas", "synthetic").to_netcdf(path)
    root = tmp_path / "anchors"
    _two_esm_file(root / anchors.PATTERN_SCALING, {"ESM-A": forced + 0.4, "ESM-B": forced + 0.4})
    _two_esm_file(root / anchors.BEST_FORM, {"ESM-A": forced + 0.05, "ESM-B": forced + 0.05})
    counts = {"ESM-A": 200, "ESM-B": 400}
    emulator = _two_esm_file(tmp_path / "EMU", {"ESM-A": forced + 0.2, "ESM-B": forced + 0.2}, sd=0.5, counts=counts)
    ds = ingest.load_regional(emulator, "tas", "synthetic")
    assert {e: ingest.realisations_for(ds, e) for e in counts} == counts
    assert ingest.realisations_for(ds.drop_vars("n_realisations"), "ESM-B") == 200  # fallback: the attribute
    detectable = {g: {r: s1_metrics.DETECT_A for r in REGIONS} for g in metrics.GROUPS}
    monkeypatch.setattr(pipeline, "stage1_classes", lambda *args: detectable)
    tables = pipeline.evaluate([emulator], truth_root, root, out=None)
    a1 = tables["a1_regions"].query("group == 'all' and emulator == 'EMU'")
    for esm, n in counts.items():
        rows = a1[a1["esm"] == esm]
        assert np.allclose(rows["sampling_over_noise"] * rows["noise_sd"], np.sqrt(0.25 / n), rtol=1e-5)
        a2 = tables["a2_regions"].query("group == 'all' and esm == @esm")
        assert np.allclose(a2["mse_emulator"] - a2["mse_emulator_debiased"], 0.25 / n, rtol=1e-5)
