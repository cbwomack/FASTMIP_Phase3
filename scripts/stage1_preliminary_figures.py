"""Write the preliminary Stage 1 figures (idealized emulators) and their captions from the saved results.

Each figure goes to {out}/{name}.png (200 dpi) and .pdf; CAPTIONS_technical.md
holds one technical caption per figure, with the numbers computed from the
same tables, so a rerun after a method change (for example the debiasing)
keeps figures and numbers consistent. CAPTIONS.md in the same folder is the
hand-written plain-language companion; the script never writes it, so check
its numbers against CAPTIONS_technical.md after a rerun. The script reads
results only; it never fits.

    MPLBACKEND=Agg PYTHONPATH=$PWD uv run python scripts/stage1_preliminary_figures.py
    ... --results results/stage1/pilot --out results/stage1/pilot/figures
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from fastmip.stage1 import forms, inputs, metrics, plots, viewer

DEFAULT_OUT = viewer.RESULTS / "figures" / "preliminary"
# Gain differences below this count as ties in the caption counts (round-off where a region keeps no kernel term).
TIE_TOL = 1e-9
# Worked example: a CO2-only run (region chosen by plots.showcase_region) and an SSP run.
CASES: tuple[tuple[str, str, str, str | None], ...] = (("ACCESS-ESM1-5", "esm-flat10-cdr", "tas", None),
                                                       ("MIROC6", "ssp119", "tas", "ARO"))
CAVEAT_DEBIAS = ("Preliminary: the debiased gain subtracts the null gain in relative units, which over-corrects "
                 "where the error of PS exceeds the noise (open decision 1); the debiased gain, E, p-values and MDE "
                 "will change if the debiasing moves to absolute ΔMSE.")


def span(values, digits: int = 2) -> str:
    """Return 'lo–hi' of the finite values, or 'n/a'."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not v.size:
        return "n/a"
    lo, hi = (f"{x:.{digits}f}".replace(f"-{0:.{digits}f}", f"{0:.{digits}f}") for x in (v.min(), v.max()))
    return f"{lo}–{hi}"


def first_fit(results: viewer.Results, kind: str = "fit") -> xr.Dataset:
    """Return the fit (or surrogate, kind 'null') file of the first main run that has one."""
    for row in plots.run_rows(results):
        for variable in plots.VARIABLES:
            ds = results.fit(row.esm, row.run, variable) if kind == "fit" else results.null(row.esm, row.run, variable)
            if ds is not None:
                return ds
    raise FileNotFoundError(f"no {kind} file in {results.folder}")


def n_regions(results: viewer.Results) -> int:
    """Return the number of regional entries of the fits (GLOBAL not counted)."""
    return int(first_fit(results).sizes["region"])


def n_surrogates(results: viewer.Results) -> int:
    """Return the number of surrogates per set, as saved in the surrogate files."""
    return int(first_fit(results, "null").attrs["n_surrogates"])


def global_rows(results: viewer.Results, rows, variable: str, comparison: str = plots.MEMORY) -> list:
    """Return the GLOBAL pairwise row of each run (None where missing)."""
    out = []
    for row in rows:
        t = plots.pair_frame(results, row, variable, comparison)
        t = t[t.abbrev == metrics.GLOBAL] if len(t) else t
        out.append(t.iloc[0] if len(t) else None)
    return out


def member_history(results: viewer.Results, rows) -> str:
    """Return the member count per period of the runs whose count changes over the scored years."""
    out = []
    for row in rows:
        if len(row.members) < 2:
            continue
        ds = next(d for d in (results.fit(row.esm, row.run, v) for v in plots.VARIABLES) if d is not None)
        out.append(f"{row.run}, {plots.short(row.esm)}: "
                   + ", ".join(f"{n} in {a}–{b}" for a, b, n in plots.member_periods(ds)))
    return "; ".join(out)


def caption_gain(results: viewer.Results) -> str:
    """Caption of Fig 1 with the gain and null ranges per family and variable."""
    rows = plots.run_rows(results)
    parts = []
    for variable in plots.VARIABLES:
        for family, name in ((inputs.CO2, "CO2-only"), (inputs.SSP, "SSP")):
            sub = [r for r in rows if r.family == family]
            g = [x for x in global_rows(results, sub, variable) if x is not None]
            if not g:
                continue
            det = sum(x.p_a <= plots.DETECT_LEVEL for x in g)
            parts.append(f"{variable} {name}: observed {span([x.gain for x in g])}, null mean "
                         f"{span([x.null_mean for x in g])}, debiased {span([x.gain_debiased for x in g])}; "
                         f"p ≤ {plots.DETECT_LEVEL:.2f} in {det} of {len(g)} runs")
    return ("**Fig. 1. Memory gain against the gain of noise.** GLOBAL gain of IRF over PS (1 − MSE_IRF/MSE_PS, "
            f"area-weighted MSE, scored years) for each main run. Grey bar: 5–95% of the {n_surrogates(results)} "
            "null surrogates "
            "(truth = PS driven by the 21-yr LOWESS of GMT, plus phase-randomised control noise at the run's member "
            "count; both forms refitted). Tick: null mean, the gain that overfitting noise alone gives. Dot: "
            "observed gain, filled where the surrogate p-value is ≤ 0.10. The connector is the debiased gain. "
            "Upper block: CO2-only runs; lower block: SSP runs, scored from 2015. Row labels: experiment, ESM and "
            "the member count of the scored years, one number per period in time order ("
            + member_history(results, rows) + "). " + "; ".join(parts) + ". " + CAVEAT_DEBIAS)


def caption_budget(results: viewer.Results) -> str:
    """Caption of Fig 2 with the not-resolvable counts per family."""
    rows = plots.run_rows(results)
    parts = []
    for variable in plots.VARIABLES:
        counts = plots.class_counts(results, rows, variable)
        for family, name in ((inputs.CO2, "CO2-only"), (inputs.SSP, "SSP")):
            sel = [r.label for r in rows if r.family == family]
            c = counts.loc[sel]
            parts.append(f"{variable} {name}: detectable {span(c[metrics.DETECT_A], 0)}, not resolvable "
                         f"{span(c[metrics.UNRESOLVABLE], 0)} regions per run")
    return (f"**Fig. 2. Detectability budget of the {n_regions(results)} AR6 regions (IRF vs PS, scored years).** "
            "Detectable "
            "(orange): Benjamini–Hochberg flag at FDR 0.10 (descriptive). Not detected, resolvable (beige): the "
            "minimum detectable effect (power 0.8, level 0.05, from the alternative surrogates with IRF as truth) "
            "is ≤ σ20, the sd of 20-year control means, so a relevant difference would have been found. Not "
            "resolvable (grey): MDE > σ20. No term kept (blue, the PS colour): the per-region BIC keeps no "
            "exponential term, so IRF = PS. Upper block: CO2-only runs; lower block: SSP runs. "
            + "; ".join(parts) + ". " + CAVEAT_DEBIAS)


def caption_maps(results: viewer.Results) -> str:
    """Caption of Fig 3 with the ESM counts per region, the effect sizes and the grouping limitation."""
    rows = plots.run_rows(results)
    family = plots.ESM_FAMILY
    name = family if family else "main"
    counted = [r for r in rows if family is None or r.family == family]
    esms = sorted({r.esm for r in counted}, key=lambda e: plots.ESM_ORDER.index(e) if e in plots.ESM_ORDER else 99)
    per_esm = {e: [r.run for r in counted if r.esm == e] for e in esms}
    others = sorted({plots.short(r.esm) for r in rows if family and r.family != family})
    starts = [r.members[0] for r in counted]
    falling: dict[str, list[str]] = {}
    for r in counted:
        if r.members[-1] < r.members[0]:
            falling.setdefault(r.run, []).append(plots.short(r.esm))
    parts = []
    for variable in plots.VARIABLES:
        d = plots.memory_by_region(results, variable)
        n_esms = int(d.n_esms.max())
        counts = d.n_esm.value_counts()
        top = ", ".join(d.index[d.n_esm == n_esms])
        parts.append(f"{variable}: regions with 0, 1, …, {n_esms} ESMs: "
                     + "/".join(str(int(counts.get(k, 0))) for k in range(n_esms + 1))
                     + f"; all {n_esms} ESMs in {top or 'none'}; median E/σ20 ≥ 0.5 in {int((d.effect >= 0.5).sum())} "
                     f"and ≥ 1 in {int((d.effect >= 1).sum())} regions")
    edges = ", ".join(f"{x:g}" for x in plots.EFFECT_LEVELS)
    def listed(items: list[str]) -> str:
        return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]

    scope = (f"Only the {name} runs count, because every ESM ran them; the CO2-only runs come from "
             f"{listed(others)} only (Figs. 1, 2). " if others else "")
    return (f"**Fig. 3. Where memory matters.** Left: the number of ESMs (of {len(per_esm)}) that detect the IRF gain "
            f"over PS in a region: an ESM counts when the region is flagged (Benjamini–Hochberg, FDR 0.10) in at least "
            f"{plots.ESM_SHARE:.0%} of its {name} runs. " + scope + f"{name} runs per ESM: "
            + ", ".join(f"{plots.short(e)} {len(runs)} ({', '.join(runs)})" for e, runs in per_esm.items())
            + f"; the rule counts each ESM once. Right: median over all {len(rows)} main runs (CO2-only and SSP; "
            f"CanESM5 ZECMIP left out) of the effect E = sqrt(max(debiased gain, 0) · MSE_PS), relative to σ20, in "
            f"the bins {edges} and above. " + "; ".join(parts) + f". **Limitation:** the {name} runs still differ in "
            f"member count ({min(starts)} to {max(starts)} members at the start"
            + "".join(f"; in {run}, {listed(e)} fall to fewer members later" for run, e in falling.items())
            + "), and an ESM with one run is judged on one scenario. Detection depends on the member count, so the "
            "left maps show where memory is detectable more than how large it is, and an ESM with few members "
            f"counts less often. The right maps pool experiments with {min(n for r in rows for n in r.members)} to "
            f"{max(n for r in rows for n in r.members)} members. E/σ20 is large in the tropical "
            "regions partly because their σ20 is small. " + CAVEAT_DEBIAS)


def caption_overlap(results: viewer.Results) -> str:
    """Caption of Fig 4 with the order effect on the GLOBAL aerosol gain and the share of regions below 1:1."""
    rows = plots.aod_rows(results)
    parts, below, total, negative = [], 0, 0, 0
    fit_files = [ds for row in rows if (ds := results.fit(row.esm, row.run, "tas")) is not None]
    kernels = {str(ds.attrs.get("aod_kernel", "own")) for ds in fit_files}  # files before 2026-10-13: own kernel
    windows = {str(ds.attrs.get("fit_window", "chain")) for ds in fit_files}
    if windows == {"scored"} and kernels == {"irf"}:
        why = ("The forms are fitted on the scored years only (the kernel still uses all of GMT) and IRF+AOD reuses the "
               "τ and per-region terms of IRF, so no gain of a nested pair can be negative in these years. ")
    elif kernels == {"irf"}:
        why = ("Regional gains can be negative only because the forms are fitted on the whole chain but scored on the "
               "scored years only (SSP: from 2015): IRF+AOD reuses the τ and per-region terms of IRF, "
               "so it strictly contains IRF and PS+AOD. ")
    else:
        why = ("Regional gains can be negative for two reasons: the forms are fitted on the whole chain but scored on "
               "the scored years only (SSP: from 2015), and IRF+AOD refits its own τ and per-region term selection, "
               "so it does not strictly contain IRF. ")
    for row in rows:
        f = plots.order_values(results, row, "tas", "forcing")
        m = plots.order_values(results, row, "tas", "memory")
        if len(f) and len(m):
            parts.append(f"{row.run}, {plots.short(row.esm)}: aerosol {f.order_1.iloc[0]:.2f} → {f.order_2.iloc[0]:.2f}, "
                         f"memory {m.order_1.iloc[0]:.2f} → {m.order_2.iloc[0]:.2f}")
        for variable in plots.VARIABLES:
            r = plots.order_values(results, row, variable, "forcing", regional=True)
            ok = np.isfinite(r.order_1) & np.isfinite(r.order_2)
            below += int((r.order_2[ok] < r.order_1[ok] - TIE_TOL).sum())
            negative += int((r.order_2[ok] < -TIE_TOL).sum())
            total += int(ok.sum())
    scenarios = list(dict.fromkeys(r.run for r in rows))
    letters = iter("cdefghij")
    panels = "; ".join(f"{', '.join(next(letters) for _ in scenarios)}: {v} ({', '.join(scenarios)})"
                       for v in plots.VARIABLES)
    return ("**Fig. 4. Memory and aerosols explain an overlapping part of the SSP response.** a, b: GLOBAL in-sample "
            "gain of each effect when it is added first (dark) or second (light), for the main SSP runs with "
            "od550aer (MIROC6 has none). Memory: IRF vs PS, then IRF+AOD vs PS+AOD. Aerosol (local ΔAOD): PS+AOD vs "
            f"PS, then IRF+AOD vs IRF. {panels}: the regional aerosol gain added second against added first, one "
            "point per region and run; points below the dashed 1:1 line lose part of their aerosol gain once the "
            "kernel is in the form. Raw gains (not debiased). " + why + "GLOBAL tas, first → second: "
            + "; ".join(parts)
            + f". Regions below 1:1 (tas and pr): {below} of {total}; aerosol gain added second below 0: {negative} "
            "(differences below 1e-9 count as ties: where a region keeps no kernel term, both gains are equal).")


def caption_ceiling(results: viewer.Results) -> str:
    """Caption of Fig 5 with the GLOBAL error-to-noise ranges and the spread ratios."""
    rows = plots.run_rows(results)
    parts = []
    for variable in plots.VARIABLES:
        for family, name in ((inputs.CO2, "CO2-only"), (inputs.SSP, "SSP")):
            enr, spread = [], []
            for row in (r for r in rows if r.family == family):
                for kind, out in (("enr", enr), ("spread", spread)):
                    t = plots.ceiling_values(results, row, variable, kind)
                    g = t[t.abbrev == metrics.GLOBAL].value if len(t) else []
                    out.extend(g)
            parts.append(f"{variable} {name}: RMSE/noise {span(enr)}, RMSE/spread {span(spread)}")
    return ("**Fig. 5. Residual ceiling: the error left after the best form** (IRF+AOD where it exists, else IRF; "
            f"in sample, scored years). Per run: box, 25–75% of the {n_regions(results)} AR6 regions; whiskers, "
            "5–95%; tick, median; "
            "dots, the regions outside 5–95%; diamond, GLOBAL. Upper block: CO2-only runs; lower block: SSP runs. "
            "a, b: RMSE over the noise sd of the target, σ1/sqrt(n_eff), with σ1 the "
            "interannual sd of the detrended control and n_eff the harmonic mean of the member count; 1 is the "
            "error of a perfect emulator of the ensemble mean. c, d: RMSE over the inter-ESM spread (sd across "
            "ESMs of 20-year means of the same experiment, debiased for internal variability; log scale; none for "
            "runs of one ESM, one difference only for the 2-ESM experiments). GLOBAL values: " + "; ".join(parts)
            + ". Values below 1 in a, b occur because the forced runs vary less than the detrended control. In the "
            "single-member CO2-only runs the RMSE is mostly noise, so c, d compare noise with the spread there.")


def caption_example(results: viewer.Results) -> str:
    """Caption of Fig 6 with the chosen regions and their gains."""
    parts, band = [], "historical"
    for esm, run, variable, abbrev in CASES:
        ds = results.fit(esm, run, variable)
        if ds is not None and "scored" in ds and not ds.scored.values.all():
            band = f"historical, {viewer.unscored_note(ds)}; its GMT still feeds the kernel"
        abbrev = abbrev or plots.showcase_region(results, esm, run, variable)
        t = results.rows("pairwise", esm, run, variable)
        t = t[(t.comparison == plots.MEMORY) & (t.group == "all") & (t.abbrev == abbrev)]
        f = results.rows("fit", esm, run, variable)
        f = f[(f.form == forms.IRF) & (f.abbrev == abbrev)]
        if len(t) and len(f):
            x, a0 = t.iloc[0], float(f.a0.iloc[0])
            parts.append(f"{run}, {plots.short(esm)}, {abbrev} ({results.region_names.get(abbrev, abbrev)}): gain "
                         f"{x.gain:.2f}, debiased {x.gain_debiased:.2f}, E/σ20 {x.effect_over_sigma20:.2f}, "
                         f"a0 = {a0:.2f} ({'leads' if a0 > 1 else 'lags'} GMT)")
    return ("**Fig. 6. What the impulse response adds, in two regions.** Top: GMT (annual and 11-yr mean); middle: "
            f"the regional ESM ensemble mean with the PS and IRF fits (grey band: {band}; dotted lines: joins of "
            "the chain); bottom left: the regional variable against GMT (11-yr means), dashed after the peak of "
            "GMT; bottom right: the fitted IRF kernel w(k); w(0) holds the instantaneous amplitude a0 plus the "
            "k = 0 part of each exponential, and negative lags (a0 > 1) make the region lead GMT. The CO2-only "
            "region is the BH-flagged region with the largest E/σ20 of its run. " + "; ".join(parts) + ".")


def caption_timescales(results: viewer.Results) -> str:
    """Caption of Fig S1 with the identified timescales and the lead/lag counts."""
    rows = plots.run_rows(results)
    tau = results.table("tau")
    keys = {(r.esm, r.run) for r in rows}
    tau = tau[(tau.form == forms.IRF) & np.array([k in keys for k in zip(tau.esm, tau.run)])]
    ident = plots.flags(tau.identified)
    per_decade = ", ".join(f"{lo:g}–{hi:g} yr: {int(ident[(tau.decade == str(d)).to_numpy()].sum())} of "
                           f"{int((tau.decade == str(d)).sum())}" for d in forms.DECADES for lo, hi in [d])
    lead = {v: np.array([plots.lead_lag_counts(results, r, v) for r in rows]) for v in plots.VARIABLES}
    # :g keeps half-integer medians (.0f rounds 29.5 up but 22.5 down).
    leads = "; ".join(f"{v}: median {np.median(c[:, 0]):g} leading and {np.median(c[:, 1]):g} lagging regions"
                      for v, c in lead.items())
    return ("**Fig. S1. Shared timescales and the sign of the regional memory.** a, b: the three shared τ of each "
            "main run (one per decade), with the 5–95% range of a 200-sample region bootstrap; filled where "
            "identified (not within 0.02 of a decade edge in log10, bootstrap range < 0.9 of the decade). Identified "
            f"(tas and pr): {per_decade}. c, d: regions whose kernel leads GMT (dark orange; a0 > 1, negative lag "
            "amplitudes), lags GMT (orange; a0 ≤ 1), or keeps no exponential term (blue; IRF = PS, as in Fig. 2); "
            f"{leads}. Upper block: CO2-only runs; lower block: SSP runs. a0 > 1 is a simple indicator: mixed-sign "
            "kernels exist. "
            "The lag-only (a_i ≥ 0) variant is not on disk, so no comparison with it is shown.")


FIGURES: dict[str, tuple[Callable, Callable]] = {
    "fig1_gain_vs_noise": (plots.fig_gain_vs_noise, caption_gain),
    "fig2_detectability_budget": (plots.fig_detectability_budget, caption_budget),
    "fig3_memory_maps": (plots.fig_memory_maps, caption_maps),
    "fig4_memory_aerosol_overlap": (plots.fig_memory_aerosol_overlap, caption_overlap),
    "fig5_residual_ceiling": (plots.fig_residual_ceiling, caption_ceiling),
    "fig6_worked_example": (lambda r: plots.fig_worked_example(r, CASES), caption_example),
    "figS1_timescales": (plots.fig_timescales, caption_timescales),
}


def main(argv: list[str] | None = None) -> None:
    """Write every figure (PNG and PDF) and CAPTIONS_technical.md."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=viewer.RESULTS, help="Stage 1 results folder")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder of the figures")
    parser.add_argument("--only", nargs="*", default=None, help="figure names to write (default: all)")
    args = parser.parse_args(argv)
    results = viewer.load_results(args.results)
    args.out.mkdir(parents=True, exist_ok=True)
    captions = [f"# Stage 1 preliminary figures: technical captions\n\nResults: `{args.results}`. Written by "
                "`scripts/stage1_preliminary_figures.py`; the numbers below come from the same tables as the figures.\n"]
    for name, (make, caption) in FIGURES.items():
        if args.only and name not in args.only:
            continue
        fig = make(results)
        for ext in ("png", "pdf"):
            fig.savefig(args.out / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        text = caption(results)
        captions.append(f"## {name}\n\n![{name}]({name}.png)\n\n{text}\n")
        print(f"{name}: written\n  {text}\n")
    if not args.only:
        (args.out / "CAPTIONS_technical.md").write_text("\n".join(captions))


if __name__ == "__main__":
    main()
