"""Tests of fastmip.mesmer_arms: arm composition, leave-out rules, piece weights and the paired comparison (synthetic)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fastmip import mesmer_arms as ma
from overshoot_irf import emulator_forms as ef


def run(name: str, first: int, last: int, cells: int = 3) -> ef.Run:
    """Return a synthetic run with a linear warming and a zero target."""
    years = np.arange(first, last + 1)
    return ef.Run(name, years, np.linspace(0.0, 2.0, len(years)), np.zeros((len(years), cells)),
                  np.ones(len(years), int), "i1p1f1")


def esm_data(cooling: bool = False, with_cdr: bool = True) -> ef.ESMData:
    """Return synthetic ESM data: protocol SSPs, ssp434, held-out runs and the abrupt-4xCO2 training copy."""
    ssps = [run("ssp126", 1850, 2300 if cooling else 2100), run("ssp370", 1850, 2100), run("ssp585", 1850, 2100)]
    for r in ssps:
        r.weight = np.where(r.years <= ef.HISTORICAL_LAST_YEAR, 1 / 3, 1.0)
    tests = {name: run(name, 1850, 2100) for name in ("ssp534-over", "ssp119", "ssp245")}
    tests |= {"1pctCO2": run("1pctCO2", 1850, 1999), "abrupt-4xCO2": run("abrupt-4xCO2", 1850, 1999)}
    if with_cdr:
        tests[ef.CDR_TEST] = run(ef.CDR_TEST, 1850, 2129)
    for name, first in ef.TESTS.items():
        if name in tests:
            tests[name].score = tests[name].years >= first if first else np.ones(len(tests[name].years), bool)
    idealized = {"abrupt-4xCO2": ef.with_weight(tests["abrupt-4xCO2"], np.ones(150))}
    return ef.ESMData("X", "i1p1f1", ssps, tests, idealized, None, [run("ssp434", 1850, 2100)])


def piece(data: ef.ESMData, name: str, variable: str) -> ef.Run | None:
    """pool_piece with a fixed 1pctCO2-cdr branch year (no files)."""
    return ma.pool_piece(data, name, variable, branch=lambda *_: 1990)


def names(data: ef.ESMData, arm: str, scored: str) -> tuple[list[str], list[str]]:
    """Return the training run names and the missing pieces of one arm and scored scenario."""
    runs, missing = ma.training_runs(data, ma.ARMS[arm], scored, "tas", piece)
    return [r.name for r in runs], missing


def test_arm1_is_the_mesmer_emulator_set_with_the_scored_run_left_out() -> None:
    data = esm_data()
    assert names(data, "A1", "ssp119")[0] == ["ssp126", "ssp370", "ssp585", "ssp534-over"]
    assert names(data, "A1", "esm-flat10")[0] == ["ssp126", "ssp370", "ssp585", "ssp534-over", "ssp119"]
    assert names(esm_data(cooling=True), "A1", "esm-flat10")[0] == ["ssp126", "ssp370", "ssp585"]


def test_arms_are_nested_and_record_missing_pieces() -> None:
    data = esm_data()
    a2, missing2 = names(data, "A2", "esm-flat10")
    a3, _ = names(data, "A3", "esm-flat10")
    a4, missing4 = names(data, "A4", "esm-flat10")
    assert set(a2) < set(a3) < set(a4)
    assert {"abrupt-4xCO2", "1pctCO2"} <= set(a2) and ef.CDR_TEST in a3 and {"ssp245", "ssp434"} <= set(a4)
    assert missing2 == ["abrupt-2xCO2"] and "ssp460" in missing4


def test_cooling_runs_enter_arm3_even_with_a_cooling_run_in_the_protocol() -> None:
    a3, _ = names(esm_data(cooling=True), "A3", "esm-flat10")
    assert {"ssp534-over", "ssp119", ef.CDR_TEST} <= set(a3)


def test_scored_1pctco2_cdr_also_drops_1pctco2() -> None:
    a4, _ = names(esm_data(), "A4", ef.CDR_TEST)
    assert ef.CDR_TEST not in a4 and "1pctCO2" not in a4 and "abrupt-4xCO2" in a4
    a4, _ = names(esm_data(), "A4", "ssp245")
    assert "ssp245" not in a4 and "1pctCO2" in a4


def test_added_pieces_weigh_zero_on_years_that_the_set_already_holds() -> None:
    data = esm_data()
    assert piece(data, "ssp434", "tas").weight[data.extra_ssps[0].years <= 2014].sum() == 0
    cdr = piece(data, ef.CDR_TEST, "tas")
    assert np.array_equal(cdr.weight > 0, cdr.years >= 1990)
    over = piece(data, "ssp534-over", "tas")
    assert np.array_equal(over.weight > 0, over.years >= 2040)
    assert piece(data, "1pctCO2", "tas").weight.min() == 1.0
    assert piece(esm_data(with_cdr=False), ef.CDR_TEST, "tas") is None


def test_get_arm_reads_the_gate_off_suffix() -> None:
    arm = ma.get_arm("A3-gateoff")
    assert arm.gate_off and arm.added == ma.ARMS["A3"].added and arm.key == "A3-gateoff"
    assert not ma.get_arm("A1").gate_off


def test_paired_change_of_identical_arms_is_zero_and_identical() -> None:
    rng = np.random.default_rng(1)
    obs, draws, w = rng.random(4), rng.random((50, 4)), np.ones(4)
    out = ma.paired_change(obs, obs, draws, draws, w)
    assert out["delta"] == 0 and out["noise_sd"] == 0 and out["regions_worse"] == 0
    assert ma.verdict(out["delta"], out["noise_sd"]) == "identical"


def test_paired_change_weights_regions_by_area() -> None:
    draws = np.zeros((10, 2))
    out = ma.paired_change(np.array([1.0, 0.0]), np.zeros(2), draws, draws, np.array([3.0, 1.0]))
    assert out["delta"] == pytest.approx(0.75)


def test_verdict_uses_the_noise_sd() -> None:
    assert ma.verdict(0.3, 0.1) == "worse beyond the noise"
    assert ma.verdict(0.1, 0.1) == "within the noise"
    assert ma.verdict(-0.3, 0.1) == "better beyond the noise"


def test_score_draws_without_noise_equal_the_observed_score() -> None:
    err = np.array([[1.0, 2.0], [1.0, 2.0], [-1.0, -2.0]])
    groups, floor = {"all": np.ones(3, bool)}, {"all": np.array([1.0, 2.0])}
    obs, draws = ma.score_draws(err, np.zeros((5, 3, 2)), groups, floor)
    assert np.allclose(obs["all"], [1.0, 1.0]) and np.allclose(draws["all"], 1.0)


def test_family_table_averages_runs_and_veto_flags_any_worse_family() -> None:
    base = {"reference": "A1", "esm": "E", "variable": "tas", "group": "all", "members": 1.0,
            "regions_worse": 0, "regions_better": 0, "score_ref": 1.0, "score_arm": 1.0}
    runs = pd.DataFrame([{**base, "arm": "A2", "scenario": "esm-flat10", "family": "flat10", "delta": 0.3, "noise_sd": 0.1},
                         {**base, "arm": "A2", "scenario": "esm-flat10-zec", "family": "flat10", "delta": 0.1, "noise_sd": 0.1},
                         {**base, "arm": "A2", "scenario": "ssp119", "family": "ssp119", "delta": -0.5, "noise_sd": 0.1}])
    families = ma.family_table(runs)
    flat = families[families["family"] == "flat10"].iloc[0]
    assert flat["delta"] == pytest.approx(0.2) and flat["noise_sd"] == pytest.approx(0.1)
    assert flat["verdict"] == "within the noise"
    veto = ma.veto_table(families)
    assert not veto["vetoed"].any() and veto["better"].max() == 1
    runs.loc[1, "delta"] = 0.5
    assert ma.veto_table(ma.family_table(runs))["vetoed"].all()


def k2_fit() -> ef.FormFit:
    """Return a small K2 fit with two timescales, three cells and the gate open in two."""
    coef = np.array([[0.1, 0.2, 0.3], [1.0, 1.5, 2.0], [5.0, -4.0, 3.0], [0.5, 0.2, -0.3]])
    return ef.FormFit("K2", np.array([1.0, 40.0]), np.zeros(3), coef, coef[:2] * 0.9, np.array([True, True, False]))


def test_forced_field_follows_the_memory_start() -> None:
    fit, years = k2_fit(), np.arange(1850, 1900)
    gmt = np.linspace(0.3, 1.5, len(years))
    run = ma.mk.driver_run("x", years, gmt, 3)
    first = ma.forced_field(fit, "x", years, gmt, 3)
    zero = ma.forced_field(fit, "x", years, gmt, 3, "zero")
    assert np.allclose(first, fit.predict(run) + ma.mk.start_transient(fit, gmt))
    assert np.array_equal(zero, fit.predict(run)) and not np.allclose(first, zero)
    gmt0 = gmt - gmt[0]  # a driver that starts at 0: both starts give the same field
    assert np.array_equal(ma.forced_field(fit, "x", years, gmt0, 3), ma.forced_field(fit, "x", years, gmt0, 3, "zero"))


def test_memory_attrs_default_to_first_and_reject_other_starts() -> None:
    attrs = ma.memory_attrs()
    assert ma.mk.MEMORY_START == "first" and attrs["memory_start"] == "first"
    assert attrs["memory_start_note"] == ma.mk.MEMORY_START_NOTE["first"]
    assert ma.memory_attrs("zero")["memory_start"] == "zero"
    with pytest.raises(ValueError):
        ma.memory_attrs("warm")
    with pytest.raises(ValueError):
        ma.forced_field(k2_fit(), "x", np.arange(3), np.ones(3), 3, "warm")
    with pytest.raises(ValueError):
        ma.fit_job("CanESM5", "tas", ["A1"], memory_start="warm")  # fails before any data is read


def test_cli_memory_start_option() -> None:
    parser = ma.build_parser()
    base = ["fit", "--esm", "CanESM5", "--variable", "tas"]
    assert parser.parse_args(base).memory_start == ma.mk.MEMORY_START
    assert parser.parse_args(base + ["--memory-start", "zero"]).memory_start == "zero"
    assert parser.parse_args(["fit-all", "--memory-start", "first"]).memory_start == "first"
    with pytest.raises(SystemExit):
        parser.parse_args(base + ["--memory-start", "warm"])


def test_log_rows_appends_the_memory_start_to_an_old_job_log(tmp_path) -> None:
    pd.DataFrame([{"kind": "job", "esm": "X", "variable": "tas", "minutes": 1.0}]).to_csv(tmp_path / "jobs.csv",
                                                                                       index=False)
    ma.log_rows([{"kind": "job", "esm": "Y", "variable": "tas", "memory_start": "first", "minutes": 2.0}], tmp_path)
    log = pd.read_csv(tmp_path / "jobs.csv")
    assert list(log["esm"]) == ["X", "Y"] and log["memory_start"].isna().tolist() == [True, False]
