"""The Stage 1 metric registry: one description of every metric, shared by the outputs and the viewer.

A new metric needs one entry here and a column in a metric table; the
viewer needs no change. For each metric the registry records:

- key, label, units ("variable" is K for tas and mm day-1 for pr; "1" has none);
- direction: "higher" or "lower" is better;
- kind: "single" (one configuration, for example RMSE) or "pairwise"
  (a configuration A against a configuration B, for example the debiased
  gain, the detectability or the MDE);
- scope: "regime" (the table has a group column: all years and each
  overshoot regime) or "all" (all years only);
- table and column: where the values are (results/stage1/metrics/{tag}_{table}.csv);
- global_rule: how the GLOBAL row aggregates the regions (the tables hold
  it as region = R, abbrev GLOBAL). MSE-based metrics aggregate the
  area-weighted MSE first and derive the skill, gain or RMSE from it.

Pairwise metrics are stored for the canonical orientation (richer form
A against simpler form B; for forms that are not nested, A = IRF and
B = PS+AOD). `pair_lookup` maps any ordered pair of forms to the stored
comparison and says whether the value changes sign. The configuration
table of the viewer scores a pairwise metric of each form against PS.
"""

from __future__ import annotations

from dataclasses import dataclass

from fastmip.stage1 import attribution, forms

SINGLE, PAIRWISE = "single", "pairwise"
REGIME, ALL = "regime", "all"
HIGHER, LOWER = "higher", "lower"
BEST = "best"  # the fixed configuration of the residual ceiling: IRF+AOD where it exists, else IRF
REFERENCE = forms.PS  # configuration against which pairwise metrics score a single form
REGIMES: tuple[str, ...] = ("ramp_up", "recovery", "stabilization")
GROUPS: tuple[str, ...] = ("all", *REGIMES)


@dataclass(frozen=True)
class Metric:
    """The description of one metric (see the module docstring)."""

    key: str
    label: str
    units: str
    direction: str
    kind: str
    scope: str
    table: str
    column: str
    global_rule: str
    fixed_form: str | None = None
    antisymmetric: bool = False  # pairwise: the value changes sign when A and B swap
    categorical: bool = False
    secondary: bool = False
    description: str = ""

    @property
    def diverging(self) -> bool:
        """Return True when the colour scale of a map is symmetric around zero."""
        return self.antisymmetric


def _m(*args, **kwargs) -> Metric:
    return Metric(*args, **kwargs)


_MSE = "sqrt of the area-weighted MSE"
REGISTRY: dict[str, Metric] = {m.key: m for m in (
    # single: the ceiling skill of each form
    _m("rmse", "RMSE against the ESM ensemble mean (in sample)", "variable", LOWER, SINGLE, REGIME, "errors", "rmse",
       _MSE, description="Ceiling error of one form: fitted and tested on the same ensemble mean."),
    _m("skill_vs_ps", "skill against PS (1 - MSE / MSE_PS)", "1", HIGHER, SINGLE, REGIME, "errors", "skill_vs_ps",
       "1 - area-weighted MSE / area-weighted MSE of PS (not the mean of regional skills)",
       description="Ceiling skill of one form against pattern scaling."),
    _m("d_rmse_vs_ps", "RMSE minus RMSE of PS", "variable", LOWER, SINGLE, REGIME, "errors", "d_rmse_vs_ps",
       "GLOBAL RMSE of the form minus GLOBAL RMSE of PS"),
    _m("rmse_over_sigma20", "RMSE over sigma_20", "1", LOWER, SINGLE, REGIME, "errors", "rmse_over_sigma20",
       "GLOBAL RMSE over the root-mean-square sigma_20 (area-weighted)",
       description="Error relative to the sd of 20-year control means (the relevance scale)."),
    _m("enr_noise", "error-to-noise ratio (RMSE over the noise of the target)", "1", LOWER, SINGLE, REGIME, "errors",
       "enr_noise", "GLOBAL RMSE over the root-mean-square noise sd (area-weighted)",
       description="1 is the noise floor of the ensemble mean: the RMSE of a perfect emulator. "
                   "Noise sd = annual control sd / sqrt(harmonic mean of the member count)."),
    _m("residual_ceiling", "residual ceiling (RMSE of the best form)", "variable", LOWER, SINGLE, REGIME, "ceiling",
       "rmse", _MSE, fixed_form=BEST,
       description="Error left after IRF+AOD (IRF on CO2-only runs): the irreducible error of GMT(+AOD)-driven emulators."),
    _m("residual_ceiling_over_noise", "residual ceiling over the noise of the target", "1", LOWER, SINGLE, REGIME,
       "ceiling", "enr_noise", "GLOBAL ceiling RMSE over the root-mean-square noise sd", fixed_form=BEST),
    _m("rmse_over_spread", "RMSE over the inter-ESM spread", "1", LOWER, SINGLE, REGIME, "errors",
       "rmse_over_spread", "GLOBAL RMSE over the root-mean-square inter-ESM spread (area-weighted)",
       description="Error relative to how much the ESMs disagree on this run (sd across ESMs of 20-year means, "
                   "debiased for internal variability). NaN for runs with one ESM."),
    _m("hyst_rmse", "hysteresis error at matched GMT", "variable", LOWER, SINGLE, ALL, "hyst", "hyst_rmse",
       "root-mean-square of the regional hysteresis errors (area-weighted)", secondary=True,
       description="MESMER-O paired-crossing error on 11-year means; a secondary diagnostic."),
    # pairwise: a class difference between configuration A and B
    _m("gain", "gain of A over B (1 - MSE_A / MSE_B)", "1", HIGHER, PAIRWISE, REGIME, "pairwise", "gain",
       "1 - area-weighted MSE_A / area-weighted MSE_B", antisymmetric=True),
    _m("delta_rmse", "RMSE of A minus RMSE of B", "variable", LOWER, PAIRWISE, REGIME, "pairwise", "delta_rmse",
       "GLOBAL RMSE_A minus GLOBAL RMSE_B", antisymmetric=True),
    _m("gain_debiased", "debiased gain (observed minus the gain of noise)", "1", HIGHER, PAIRWISE, REGIME,
       "pairwise", "gain_debiased", "GLOBAL gain minus the mean GLOBAL gain of the null surrogates",
       antisymmetric=True,
       description="Removes the gain that overfitting noise alone produces (null surrogates: the simpler form plus noise)."),
    _m("effect_E", "effect E (debiased gain in units of the variable)", "variable", HIGHER, PAIRWISE, REGIME,
       "pairwise", "effect_E", "sqrt(max(GLOBAL debiased gain, 0) x GLOBAL MSE_B)", antisymmetric=True),
    _m("gain_debiased_abs", "debiased gain, null subtracted in absolute units", "1", HIGHER, PAIRWISE, REGIME,
       "pairwise", "gain_debiased_abs", "(GLOBAL MSE_B - MSE_A minus the mean of the same difference in the null surrogates) / MSE_B",
       antisymmetric=True,
       description="As the debiased gain, but the null is an MSE difference. It does not shrink where the error of B exceeds the noise."),
    _m("effect_E_abs", "effect E from the absolute debiasing", "variable", HIGHER, PAIRWISE, REGIME,
       "pairwise", "effect_E_abs", "sqrt(max(GLOBAL MSE difference minus its null mean, 0))", antisymmetric=True),
    _m("effect_over_sigma20", "effect E over sigma_20", "1", HIGHER, PAIRWISE, REGIME, "pairwise",
       "effect_over_sigma20", "GLOBAL E over the root-mean-square sigma_20", antisymmetric=True),
    _m("effect_over_spread", "effect E over the inter-ESM spread", "1", HIGHER, PAIRWISE, REGIME, "pairwise",
       "effect_over_spread", "GLOBAL E over the root-mean-square inter-ESM spread", antisymmetric=True),
    _m("p_value", "detectability: p-value that A is better than noise gives", "1", LOWER, PAIRWISE, REGIME,
       "pairwise", "p_a", "p-value of the GLOBAL gain against the GLOBAL null",
       description="Surrogate p-value (1 + #{null >= observed}) / (1 + S). Benjamini-Hochberg across regions "
                   "(det_a, det_b) is descriptive."),
    _m("power", "power at the observed class difference", "1", HIGHER, PAIRWISE, REGIME, "pairwise", "power",
       "power of the GLOBAL gain"),
    _m("mde", "minimum detectable effect", "variable", LOWER, PAIRWISE, REGIME, "pairwise", "mde",
       "MDE of the GLOBAL gain (the GLOBAL class difference and E)",
       description="Smallest class difference (RMS, units of the variable) detected with power 0.8 at level 0.05. "
                   "Set against sigma_20."),
    _m("mde_over_sigma20", "minimum detectable effect over sigma_20", "1", LOWER, PAIRWISE, REGIME, "pairwise",
       "mde_over_sigma20", "GLOBAL MDE over the root-mean-square sigma_20"),
    _m("mde_over_spread", "minimum detectable effect over the inter-ESM spread", "1", LOWER, PAIRWISE, REGIME,
       "pairwise", "mde_over_spread", "GLOBAL MDE over the root-mean-square inter-ESM spread"),
    _m("resolution", "detectability class (A better / B better / resolvable / not resolvable)", "", HIGHER,
       PAIRWISE, REGIME, "pairwise", "resolution", "class of the GLOBAL row", categorical=True),
)}


def metrics_of(kind: str | None = None, include_secondary: bool = True) -> list[Metric]:
    """Return the registered metrics, optionally of one kind."""
    return [m for m in REGISTRY.values()
            if (kind is None or m.kind == kind) and (include_secondary or not m.secondary)]


def get(key: str) -> Metric:
    """Return one metric, or raise KeyError with the known keys."""
    if key not in REGISTRY:
        raise KeyError(f"Unknown metric {key!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[key]


def groups_of(metric: Metric) -> tuple[str, ...]:
    """Return the groups (regimes) in which the metric has values."""
    return GROUPS if metric.scope == REGIME else ("all",)


def pair_lookup(a: str, b: str) -> tuple[str, int] | None:
    """Return (stored comparison name, sign) for the ordered pair (A, B), or None when none is stored.

    sign is -1 when the stored comparison is B against A, so that
    antisymmetric metrics flip sign and the detectability classes swap.
    """
    for name, c in attribution.COMPARISONS.items():
        if (c.a, c.b) == (a, b):
            return name, 1
        if (c.a, c.b) == (b, a):
            return name, -1
    return None


def units_label(metric: Metric, variable_units: str) -> str:
    """Return the units of a metric for a variable: K or mm day-1 for "variable"; "" for a dimensionless metric."""
    return variable_units if metric.units == "variable" else ""
