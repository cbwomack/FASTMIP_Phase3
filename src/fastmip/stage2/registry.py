"""The Stage 2 metric registry: one description of every metric in the tables of `results/stage2/`.

For each metric: key, label, units ("variable": K for tas, 1 for the pr log ratio; "variable^2": its square),
the direction of a better value, the analysis step (A1, A2, A5), the table and column, the
reference value of a good score, how the summary table aggregates the regions, and a description. Entries
whose method is not settled carry a `provisional` note; the list of open choices is PROVISIONAL.
"""

from __future__ import annotations

from dataclasses import dataclass

HIGHER, LOWER, TARGET = "higher", "lower", "closer to the reference"


@dataclass(frozen=True)
class Metric:
    """The description of one Stage 2 metric (see the module docstring)."""

    key: str
    label: str
    units: str
    direction: str
    step: str
    table: str
    column: str
    reference: float | None
    aggregate: str
    description: str = ""
    provisional: str = ""


_NOISE = ("control-run noise of the ESM ensemble mean: the annual sd of the detrended control run (members pooled) "
          "over the square root of the harmonic mean member count in the group")
PROVISIONAL: dict[str, str] = {
    "pr_units": "pr is scored as the log10 ratio of the spec (epsilon 0.1 mm/day), not in mm/day. Truth and anchors "
                "use the ESM's reference climatology, each emulator its own, so a climatology bias of the emulator "
                "drops out. The one-off check of the K2 draft scored pr in mm/day.",
    "pr_reference_idealized": "For idealized runs, the ESM's pr reference is its control-run mean (all members and years).",
    "noise_floor": "The noise floor is the control-run sd. Where variability changes with warming (TODO S1-13), a score "
                   "above 1 is partly a yardstick effect; quote the best idealized form beside it.",
    "pr_noise": "The control sd of the pr log ratio is taken at the reference state (control anomalies placed on pr_clim).",
    "regimes": "Regimes come from the ESM's annual global mean tas, smoothed over 11 years (MESMER-O overshoot_regimes, "
               "the Stage 1 rule), on the whole chain; idealized runs get the same rule. A run that never falls has "
               "only ramp-up years.",
    "a2_eligibility": "A region enters A2 when Stage 1 detects the gain of the best form over pattern scaling in that group "
                      "(class 'detectable, A better'; Benjamini-Hochberg at 0.1). For pr, Stage 1 tests the gain in mm/day "
                      "while s is computed on the log ratio. The column stage1_class allows the looser rule "
                      "(detectable or 'not detectable, resolvable').",
    "emulator_mean": "The emulator mean is the delivered <var>_mean, so it holds the sampling error of the realisation "
                     "mean (std / sqrt(n_realisations)). The tables carry the raw scores and, as *_debiased, the scores "
                     "with that variance (mse_mc = mean std^2 / n_realisations) removed from the emulator MSE. This "
                     "assumes independent realisations and a std with ddof = 1 on the scored scale (the kit computes "
                     "mean and std from the same sample; for pr after the log ratio). The per-region ratio clips the "
                     "signed value at 0 before the sqrt, so it is biased upward where that value is near or below 0; "
                     "the pooled ratio and s_debiased use the signed values.",
    "coverage_members": "coverage uses the ESM years with one member; coverage_members the member-years of the years with "
                        "at least 5 members (metrics.MANY_MEMBERS). Years with 2 to 4 members enter neither.",
    "member_statistics": "The truth files hold the across-member sd from 5 members and the member quantiles from 20 "
                         "members (truth.MIN_MEMBERS_SD, MIN_MEMBERS_QUANTILES); the 1, 2.5, 97.5 and 99 % quantiles "
                         "lie on or near the extreme members below 50 members.",
}

_m = Metric
REGISTRY: dict[str, Metric] = {m.key: m for m in (
    _m("bias", "mean error of the emulator mean", "variable", TARGET, "A1", "a1_regions", "bias", 0.0,
       "median over regions", "Mean of emulator minus ESM ensemble mean over the years of the group."),
    _m("rmse", "RMSE of the emulator mean", "variable", LOWER, "A1", "a1_regions", "rmse", None,
       "median over regions", "Root-mean-square error against the ESM ensemble mean over the years of the group."),
    _m("noise_sd", "control-run noise of the ESM mean", "variable", LOWER, "A1", "a1_regions", "noise_sd", None,
       "median over regions", _NOISE + ".", PROVISIONAL["noise_floor"]),
    _m("rmse_over_noise", "RMSE over control-run noise", "1", LOWER, "A1", "a1_regions", "rmse_over_noise", 1.0,
       "median over regions; pooled: sqrt(area-weighted MSE / area-weighted noise^2)",
       "1 is the score of an emulator equal to the forced response. In-sample forms can fall below 1. "
       "Runs with one member have a large floor, so every form scores near 1 there.", PROVISIONAL["noise_floor"]),
    _m("bias_over_noise", "bias over control-run noise", "1", TARGET, "A1", "a1_regions", "bias_over_noise", 0.0,
       "median of the absolute value over regions",
       "Uses the annual noise floor; for white noise an exact emulator has |bias| / noise near 1 / sqrt(years)."),
    _m("anchor_position", "position between the idealized anchors", "1", HIGHER, "A2", "a2_regions", "s", 1.0,
       "median over eligible regions",
       "s = (MSE_ps - MSE_emu) / (MSE_ps - MSE_best) on common years. 0: pattern scaling, fitted in sample; "
       "1: the best idealized form, fitted in sample. An emulator can exceed 1.", PROVISIONAL["a2_eligibility"]),
    _m("mse_debiased", "MSE of the emulator mean less its sampling variance", "variable^2", LOWER, "A1", "a1_regions",
       "mse_debiased", None, "signed; pooled with area weights in rmse_over_noise_debiased_pooled",
       "mse - mse_mc, mse_mc = mean(std^2) / n_realisations. Unbiased for the mean over years of (E[realisation on "
       "the scored scale] - ESM ensemble mean)^2; for pr that is the expected log ratio, not the log of the expected "
       "pr. Kept signed: a negative value means the error is below what the sampling of the mean alone explains.",
       PROVISIONAL["emulator_mean"]),
    _m("rmse_over_noise_debiased", "debiased RMSE over control-run noise", "1", LOWER, "A1", "a1_regions",
       "rmse_over_noise_debiased", 1.0,
       "median over regions; pooled: sqrt(max(area-weighted signed mse_debiased, 0) / area-weighted noise^2)",
       "sqrt(max(mse_debiased, 0)) / noise_sd: rmse_over_noise without the sampling error of the emulator mean. "
       "The clip at 0 is applied only here, right before the sqrt; the pooled value pools the signed MSE first.",
       PROVISIONAL["emulator_mean"]),
    _m("anchor_position_debiased", "debiased position between the idealized anchors", "1", HIGHER, "A2", "a2_regions",
       "s_debiased", 1.0, "median over eligible regions",
       "s with the emulator's signed mse_debiased in place of its MSE (MSE_ps and MSE_best unchanged: the anchors "
       "are deterministic). Unbiased in the numerator; a value above 1 can come from a negative signed MSE.",
       PROVISIONAL["emulator_mean"]),
    _m("coverage", "share of ESM values inside the 5-95 % band", "1", TARGET, "A5", "a5_regions", "coverage",
       0.90, "median over regions; pooled: all region-years together",
       "Single-member years. Nominal 0.90. Below: the band is too narrow or off-centre; above: too wide.",
       PROVISIONAL["coverage_members"]),
    _m("coverage_members", "share of ESM member-years inside the 5-95 % band", "1", TARGET, "A5", "a5_regions",
       "coverage_members", 0.90, "median over regions; pooled: all member-years together",
       "Years with many members: every member value of the year is tested against the band of that year. "
       "Nominal 0.90. The members share one forced response, so a forced-response error lowers it for all of them.",
       PROVISIONAL["coverage_members"]),
    _m("coverage_members_recentred", "share of recentred ESM member-years inside the 5-95 % band", "1", TARGET, "A5",
       "a5_regions", "coverage_members_recentred", 0.90, "median over regions; pooled: all member-years together",
       "As coverage_members, with each year's members moved so that their mean is the emulator mean (deviations "
       "scaled by sqrt(n / (n - 1))). The forced-response error drops out; the score tests the band width against "
       "the ESM's own internal variability in that year.",
       PROVISIONAL["coverage_members"]),
)}


def get(key: str) -> Metric:
    """Return one metric, or raise KeyError with the known keys."""
    if key not in REGISTRY:
        raise KeyError(f"Unknown metric {key!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[key]
