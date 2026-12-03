"""The four Stage 1 reference forms, with timescales shared by all regions and amplitudes per region.

    PS        T(x,t) = b0(x) + b1(x) G(t)
    PS+AOD    T(x,t) = b0(x) + b1(x) G(t) + b2(x) dAOD(x,t)
    IRF       T(x,t) = b0(x) + b1(x) sum_k w(x,k) G(t-k)
    IRF+AOD   IRF + b2(x) dAOD(x,t)

    w(x,k) = a0(x) delta(k) + sum_i a_i(x) exp(-k/tau_i) / S(tau_i),   sum_i a_i = 1

S(tau) = 1 / (1 - exp(-1/tau)) is the discrete sum of exp(-k/tau) over
k >= 0, so sum_k w = 1 and b1 is the equilibrium slope.

For fixed tau the model is linear. With c_i = b1 a_i, each region solves

    T = b0 + b2 dAOD + sum_i c_i G_i,   G_0 = G,   G_i = filter(G, tau_i)

The amplitudes are signed by default (LAGS = "free", decision 2026-10-08):
the c_i are ordinary least squares, so a negative lag amplitude lets a
region respond faster than G (a0 > 1), as a region that leads G must.
LAGS = "nonnegative" keeps the first Stage 1 constraint a_i >= 0 (all c_i
of the sign of b1), solved by exact non-negative least squares over the
column subsets (at most four columns), for both signs. In both cases the
intercept and b2 are free: they are projected out first (Frisch-Waugh).
The optimizer then searches only log10 tau, against the area-weighted
residual summed over all regions.

Term selection (SELECTION, decision 2026-10-08):

- "region" (main): the run fits one tau per decade, with all terms in
  every region. Each region then keeps the subset of these terms (the
  empty subset is PS) with its own lowest BIC, N ln(SSE/N) + k ln N.
  The tau stay shared; a region that drops a term has a_i = 0.
- "run" (variant): each decade subset gets its own tau fit, and the
  lowest run BIC picks one subset for all regions.

IRF+AOD (AOD_KERNEL, decision 2026-10-13): "irf" (main) reuses the tau and
the per-region terms of the IRF fit and solves only the linear part with
dAOD added (fit_nested), so IRF+AOD strictly contains IRF and PS+AOD;
"own" (variant) fits its own tau and terms.

Fit window (FIT_WINDOWS, decision 2026-10-13): the regression uses only
the scored years ("scored", main; fit_mask) or every year of the chain
("chain", variant, the rule before 2026-10-13).
The kernel columns always come from the whole G, so the years before
the window still feed the memory terms, and the fitted series covers
every year.

Memory start (MEMORY_STARTS): "zero" (Stage 1) takes G = 0 before the
first year, as a chain from preindustrial allows; "first" holds G at its
first value before the series, S(-1) = G(0), as the MESMER-O K2 draft
predicts (fastmip.mesmer_k2.start_transient). Pooled fits over several
training pieces (fastmip.stage1.oos) pass their own kernel block
(`columns`), one block per piece from that piece's whole driver, and
optional row weights (weighted least squares).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

PS, PS_AOD, IRF, IRF_AOD = "PS", "PS+AOD", "IRF", "IRF+AOD"
FORMS: tuple[str, ...] = (PS, PS_AOD, IRF, IRF_AOD)
# Each tau lies in its own decade (years), as in METEOR.
DECADES: tuple[tuple[float, float], ...] = ((1.0, 10.0), (10.0, 100.0), (100.0, 1000.0))
# Starting points per decade, as log10 offsets into the decade: 5x10^i (METEOR), 2x10^i, 8x10^i.
START_OFFSETS: tuple[float, ...] = (np.log10(5.0), np.log10(2.0), np.log10(8.0))
N_RANDOM_STARTS = 3
# A tau closer than this (log10 units) to a decade edge sits on its bound.
BOUND_TOL = 0.02
# A bootstrap 5-95% range wider than this share of the decade (log10) covers the decade.
COVER_SHARE = 0.9
# Ill-conditioned design: condition number above this.
MAX_COND = 1e8
# Sign rule of the kernel amplitudes: "free" (signed lags, the default) or "nonnegative" (a_i >= 0).
LAG_RULES: tuple[str, ...] = ("free", "nonnegative")
LAGS = "free"
# Who selects the kernel terms: each region (main) or the run (one subset for all regions).
SELECTIONS: tuple[str, ...] = ("region", "run")
SELECTION = "region"
# Kernel of IRF+AOD: the tau and per-region terms of IRF ("irf", main, decision 2026-10-13), so IRF+AOD strictly
# contains IRF and PS+AOD; or its own tau and term selection ("own", variant, the rule before 2026-10-13).
AOD_KERNELS: tuple[str, ...] = ("irf", "own")
AOD_KERNEL = "irf"
# Rows of the regression: the scored years only ("scored", main, decision 2026-10-13: the in-sample ceiling of the
# scored years) or every year of the chain ("chain", variant).
FIT_WINDOWS: tuple[str, ...] = ("scored", "chain")
FIT_WINDOW = "scored"
# A region SSE below this share of its target variance is round-off; ties then go to the smaller subset.
SSE_FLOOR = 1e-12
# Value of G before the first year: 0 ("zero", Stage 1) or G(0) ("first", the MESMER-O K2 draft prediction).
MEMORY_STARTS: tuple[str, ...] = ("zero", "first")


def discrete_norm(tau: float) -> float:
    """Return S(tau) = sum_{k>=0} exp(-k/tau) = 1 / (1 - exp(-1/tau))."""
    return 1.0 / (1.0 - np.exp(-1.0 / tau))


def filtered(g: np.ndarray, tau: float, start: str = "zero") -> np.ndarray:
    """Return sum_{k>=0} exp(-k/tau) g(t-k) / S(tau), with g = 0 ("zero") or g = g(0) ("first") before the first year."""
    if start not in MEMORY_STARTS:
        raise ValueError(f"Unknown memory start {start!r}; use one of {MEMORY_STARTS}.")
    g = np.asarray(g, dtype=float)
    if start == "first":  # the kernel sums to 1, so a driver held at g(0) forever filters to g(0)
        return filtered(g - g[0], tau) + g[0]
    r = np.exp(-1.0 / tau)
    return lfilter([1.0], [1.0, -r], g) / discrete_norm(tau)


def kernel_columns(g: np.ndarray, taus: Sequence[float], start: str = "zero") -> np.ndarray:
    """Return the shared kernel block (year, 1 + len(taus)): G, then each filtered G (memory start: filtered)."""
    return np.column_stack([np.asarray(g, dtype=float)] + [filtered(g, t, start) for t in taus])


def kernel_weights(amplitudes: np.ndarray, taus: Sequence[float], n_lags: int) -> np.ndarray:
    """Return w(k), k = 0..n_lags-1, of one region: a0 delta(k) + sum_i a_i exp(-k/tau_i) / S(tau_i)."""
    k = np.arange(n_lags)
    w = np.zeros(n_lags)
    w[0] = amplitudes[0]
    for a, tau in zip(amplitudes[1:], taus):
        w += a * np.exp(-k / tau) / discrete_norm(tau)
    return w


@dataclass
class LinearSolution:
    """Per-region solution of the linear part at fixed tau (R regions, q kernel columns, p free columns)."""

    coef: np.ndarray  # (R, q): c_i = b1 a_i (one sign per region under the nonnegative rule)
    free: np.ndarray  # (R, p): intercept, then b2 when present
    sse: np.ndarray  # (R,)
    cond: np.ndarray  # (R,) condition number of the full design

    @property
    def beta1(self) -> np.ndarray:
        """Return the equilibrium slope b1 = sum_i c_i."""
        return self.coef.sum(axis=1)

    @property
    def amplitudes(self) -> np.ndarray:
        """Return a_i = c_i / b1 (sum 1); NaN where b1 = 0."""
        b1 = self.beta1
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(b1[:, None] != 0, self.coef / b1[:, None], np.nan)


def _free_design(n_years: int, n_regions: int, aod: np.ndarray | None) -> np.ndarray:
    """Return the free columns per region (R, year, p): the intercept, and dAOD when given."""
    ones = np.ones((n_regions, n_years, 1))
    if aod is None:
        return ones
    aod = np.asarray(aod, dtype=float)
    if aod.ndim == 1:
        aod = np.repeat(aod[:, None], n_regions, axis=1)
    return np.concatenate([ones, aod.T[:, :, None]], axis=2)


def _project_out(F: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Return M minus its projection on the columns of F, per region. F (R, N, p); M (R, N, m).

    The basis comes from an SVD with a rank cutoff, so a zero column (dAOD = 0) adds nothing.
    """
    U, s, _ = np.linalg.svd(F, full_matrices=False)
    keep = s > s.max(axis=1, keepdims=True) * max(F.shape[1:]) * np.finfo(float).eps
    Q = U * keep[:, None, :]
    return M - Q @ (np.swapaxes(Q, 1, 2) @ M)


def _subsets(q: int) -> list[tuple[int, ...]]:
    return [s for n in range(1, q + 1) for s in itertools.combinations(range(q), n)]


def solve_linear(X: np.ndarray, Y: np.ndarray, aod: np.ndarray | None = None, lags: str | None = None,
                 row_weights: np.ndarray | None = None) -> LinearSolution:
    """Solve every region's linear part at fixed tau.

    X is the shared kernel block (year, q); Y is the target (year, R); aod
    is local dAOD (year, R), global dAOD (year,), or None. With lags
    "free" the kernel coefficients are ordinary least squares; with
    "nonnegative" they share one sign per region and come from exact
    non-negative least squares over all column subsets. None means LAGS.
    row_weights (year,) makes it weighted least squares; sse is then the weighted SSE.
    """
    lags = LAGS if lags is None else lags
    if lags not in LAG_RULES:
        raise ValueError(f"Unknown lag rule {lags!r}; use one of {LAG_RULES}.")
    n_years, n_regions = Y.shape
    q = X.shape[1]
    F = _free_design(n_years, n_regions, aod)
    if row_weights is not None:  # every row, the intercept column included, times sqrt(w)
        sw = np.sqrt(np.asarray(row_weights, dtype=float))
        X, Y, F = X * sw[:, None], Y * sw[:, None], F * sw[None, :, None]
    Xs = np.broadcast_to(X, (n_regions, n_years, q))
    Xr = _project_out(F, Xs)  # (R, N, q)
    yr = _project_out(F, Y.T[:, :, None])[:, :, 0]  # (R, N)
    gram = np.swapaxes(Xr, 1, 2) @ Xr  # (R, q, q)
    b = np.einsum("rnq,rn->rq", Xr, yr)
    yy = np.einsum("rn,rn->r", yr, yr)

    if lags == "free":
        best_coef = np.einsum("rij,rj->ri", np.linalg.pinv(gram, hermitian=True), b)
        return _finish(X, Y, F, Xs, best_coef)

    best_sse = yy.copy()
    best_coef = np.zeros((n_regions, q))
    for subset in _subsets(q):
        idx = np.array(subset)
        g_sub = gram[:, idx[:, None], idx[None, :]]
        inv = np.linalg.pinv(g_sub, hermitian=True)
        for sign in (1.0, -1.0):
            c = sign * np.einsum("rij,rj->ri", inv, b[:, idx])  # coefficients of sign * X
            feasible = np.all(c >= -1e-12 * np.maximum(1.0, np.abs(c).max(axis=1, keepdims=True)), axis=1)
            c = np.clip(c, 0.0, None)
            coef = np.zeros((n_regions, q))
            coef[:, idx] = sign * c
            resid_quad = np.einsum("ri,rij,rj->r", coef, gram, coef) - 2 * np.einsum("ri,ri->r", coef, b)
            sse = yy + resid_quad
            better = feasible & (sse < best_sse - 1e-14 * np.maximum(yy, 1e-300))
            best_sse = np.where(better, sse, best_sse)
            best_coef = np.where(better[:, None], coef, best_coef)
    return _finish(X, Y, F, Xs, best_coef)


def _finish(X: np.ndarray, Y: np.ndarray, F: np.ndarray, Xs: np.ndarray, best_coef: np.ndarray) -> LinearSolution:
    """Return the solution: the free columns given the kernel coefficients, the SSE and the conditioning."""
    n_regions = Y.shape[1]
    rest = Y.T - np.einsum("nq,rq->rn", X, best_coef)  # (R, N)
    free = np.stack([np.linalg.lstsq(F[r], rest[r], rcond=None)[0] for r in range(n_regions)])
    full = np.concatenate([F, Xs], axis=2)
    cond = np.linalg.cond(full)
    sse = np.einsum("rn,rn->r", rest - np.einsum("rnp,rp->rn", F, free), rest - np.einsum("rnp,rp->rn", F, free))
    return LinearSolution(best_coef, free, sse, cond)


def predict(X: np.ndarray, sol: LinearSolution, aod: np.ndarray | None, n_regions: int) -> np.ndarray:
    """Return the fitted series (year, R) of one solution."""
    F = _free_design(X.shape[0], n_regions, aod)
    return (np.einsum("nq,rq->rn", X, sol.coef) + np.einsum("rnp,rp->rn", F, sol.free)).T


@dataclass
class FormFit:
    """One form fitted to one run: shared timescales, per-region parameters and diagnostics."""

    form: str
    decades: tuple[int, ...]  # decade index of each shared tau (0, 1, 2)
    taus: np.ndarray  # (m,)
    beta0: np.ndarray  # (R,)
    beta1: np.ndarray  # (R,)
    beta2: np.ndarray  # (R,), NaN without AOD
    amplitudes: np.ndarray  # (R, 3 + 1): a0, then a per decade (NaN for decades not used)
    fitted: np.ndarray  # (year, R)
    sse: np.ndarray  # (R,)
    cond: np.ndarray  # (R,)
    bic: float  # run BIC, shared tau counted once
    k_run: int
    candidates: list[dict] = field(default_factory=list)  # BIC of every decade subset tried
    kernel_coef: np.ndarray | None = None  # (R, 3 + 1): c = b1 a, as amplitudes (exact also where b1 = 0)
    lags: str = LAGS  # sign rule of the amplitudes
    selection: str = SELECTION  # who selects the kernel terms
    selected: np.ndarray | None = None  # (R, 3): True where the region keeps the term of the decade
    nested_in: str | None = None  # the form whose tau and kept terms this fit reuses (fit_nested)
    fit_mask: np.ndarray | None = None  # (year,) bool: the rows of the regression; None means every year

    @property
    def n_regions(self) -> int:
        """Return the region count."""
        return len(self.beta0)

    @property
    def k_region(self) -> np.ndarray:
        """Return the parameter count of each region (R,): free columns, b1 and the kept amplitudes beyond a0."""
        n_free = 2 if self.form in (PS_AOD, IRF_AOD) else 1
        kept = self.selected.sum(axis=1) if self.selected is not None else np.zeros(self.n_regions, int)
        return n_free + 1 + kept


def run_bic(sse: np.ndarray, n_years: int, k_per_region: int | np.ndarray, n_shared: int) -> tuple[float, int]:
    """Return the BIC of one run and its parameter count.

    Every region has its own residual variance; the shared timescales
    count once for the run: BIC = sum_r N ln(SSE_r / N) + k ln(N R),
    k = n_shared + sum_r k_r (k_per_region: one count for all, or one per region).
    """
    n_regions = len(sse)
    k = n_shared + int(np.sum(np.broadcast_to(k_per_region, (n_regions,))))
    with np.errstate(divide="ignore"):
        loglik_term = float(np.sum(n_years * np.log(np.maximum(sse, 1e-300) / n_years)))
    return loglik_term + k * np.log(n_years * n_regions), k


def _rows(a: np.ndarray | None, rows: np.ndarray | None) -> np.ndarray | None:
    """Return the regression rows (year axis first) of an array; None passes through."""
    return a if a is None or rows is None else a[rows]


Columns = Callable[[Sequence[float]], np.ndarray]


def _objective(log_taus: np.ndarray, g: np.ndarray, Y: np.ndarray, aod, weights: np.ndarray, lags: str,
               rows: np.ndarray | None = None, columns: Columns | None = None,
               row_weights: np.ndarray | None = None) -> float:
    taus = 10.0 ** np.asarray(log_taus)
    X = kernel_columns(g, taus) if columns is None else columns(taus)
    sol = solve_linear(_rows(X, rows), Y, aod, lags, row_weights)
    return float(weights @ sol.sse)


def _starts(decades: Sequence[int], rng: np.random.Generator) -> list[np.ndarray]:
    starts = [np.array([d + off for d in decades]) for off in START_OFFSETS]
    starts += [np.array([d + rng.uniform(0.05, 0.95) for d in decades]) for _ in range(N_RANDOM_STARTS)]
    return starts


def fit_taus(g: np.ndarray, Y: np.ndarray, weights: np.ndarray, decades: Sequence[int],
             aod: np.ndarray | None = None, starts: Sequence[np.ndarray] | None = None,
             seed: int = 0, lags: str | None = None, rows: np.ndarray | None = None,
             columns: Columns | None = None, row_weights: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Return the shared timescales (years) of one decade subset and the weighted residual.

    The search runs over log10 tau with L-BFGS-B, each tau inside its
    decade, from several starting points; the best result wins. rows
    selects the regression rows of the kernel columns (None: every
    year); Y and aod then hold these rows only. columns builds the kernel
    block from the taus (None: kernel_columns(g, taus)); row_weights (on
    the regression rows) makes the residual a weighted SSE.
    """
    lags = LAGS if lags is None else lags
    bounds = [(float(d), float(d + 1)) for d in decades]
    starts = starts if starts is not None else _starts(decades, np.random.default_rng(seed))
    best_x, best_f = None, np.inf
    for x0 in starts:
        res = minimize(_objective, np.asarray(x0, dtype=float),
                       args=(g, Y, aod, weights, lags, rows, columns, row_weights), method="L-BFGS-B", bounds=bounds)
        if np.isfinite(res.fun) and res.fun < best_f:
            best_x, best_f = np.asarray(res.x), float(res.fun)
    if best_x is None:
        raise RuntimeError("Every start of the tau search failed.")
    return 10.0 ** best_x, best_f


def _decade_subsets() -> list[tuple[int, ...]]:
    return [s for n in (1, 2, 3) for s in itertools.combinations(range(len(DECADES)), n)]


def select_terms(X: np.ndarray, Y: np.ndarray, aod: np.ndarray | None, lags: str,
                 n_free: int, row_weights: np.ndarray | None = None) -> tuple[LinearSolution, np.ndarray]:
    """Return the solution in which each region keeps its own subset of the kernel terms, and the kept terms.

    X is the shared kernel block (year, 1 + m): G, then the m filtered G.
    Every region tries all 2^m subsets of the filtered columns (G always
    stays; the empty subset is PS) and keeps the lowest region BIC,
    N ln(SSE/N) + k ln N with k = n_free + 1 + |subset|. Dropped columns
    get c = 0. kept is (R, m) bool. With row_weights, SSE is weighted and N is the sum of the weights.
    """
    n_rows, n_regions = Y.shape
    n_years = n_rows if row_weights is None else float(np.sum(row_weights))
    m = X.shape[1] - 1
    yc = Y - Y.mean(axis=0)
    floor = SSE_FLOOR * np.maximum(np.einsum("nr,nr->r", yc, yc), 1e-300)
    subsets = [s for n in range(m + 1) for s in itertools.combinations(range(m), n)]  # smaller first
    bics, sols = [], []
    for s in subsets:
        cols = [0, *(j + 1 for j in s)]
        sol = solve_linear(X[:, cols], Y, aod, lags, row_weights)
        coef = np.zeros((n_regions, m + 1))
        coef[:, cols] = sol.coef
        sols.append(LinearSolution(coef, sol.free, sol.sse, sol.cond))
        k = n_free + 1 + len(s)
        bics.append(n_years * np.log(np.maximum(sol.sse, floor) / n_years) + k * np.log(n_years))
    pick = np.argmin(np.stack(bics), axis=0)  # first minimum: the smaller subset wins a tie
    r = np.arange(n_regions)
    chosen = LinearSolution(np.stack([s.coef for s in sols])[pick, r], np.stack([s.free for s in sols])[pick, r],
                            np.stack([s.sse for s in sols])[pick, r], np.stack([s.cond for s in sols])[pick, r])
    kept = np.zeros((n_regions, m), dtype=bool)
    for i, s in enumerate(subsets):
        kept[np.ix_(pick == i, list(s))] = True
    return chosen, kept


def _form_fit(form: str, decades: tuple[int, ...], taus: np.ndarray, X: np.ndarray, sol: LinearSolution,
              kept: np.ndarray, aod: np.ndarray | None, bic: float, k: int, lags: str, selection: str) -> FormFit:
    """Return the FormFit of one solution; terms of decades the run does not use are NaN."""
    n_regions = sol.coef.shape[0]
    amps = np.full((n_regions, len(DECADES) + 1), np.nan)
    coef = np.full((n_regions, len(DECADES) + 1), np.nan)
    selected = np.zeros((n_regions, len(DECADES)), dtype=bool)
    amps[:, 0], coef[:, 0] = sol.amplitudes[:, 0], sol.coef[:, 0]
    for j, d in enumerate(decades):
        amps[:, d + 1], coef[:, d + 1] = sol.amplitudes[:, j + 1], sol.coef[:, j + 1]
        selected[:, d] = kept[:, j]
    beta2 = sol.free[:, 1] if form in (PS_AOD, IRF_AOD) else np.full(n_regions, np.nan)
    return FormFit(form, tuple(decades), taus, sol.free[:, 0], sol.beta1, beta2, amps,
                   predict(X, sol, aod, n_regions), sol.sse, sol.cond, bic, k,
                   kernel_coef=coef, lags=lags, selection=selection, selected=selected)


def fit_form(form: str, g: np.ndarray, Y: np.ndarray, weights: np.ndarray,
             aod: np.ndarray | None = None, seed: int = 0,
             decade_subsets: Sequence[tuple[int, ...]] | None = None, lags: str | None = None,
             selection: str | None = None, fit_mask: np.ndarray | None = None,
             columns: Columns | None = None, row_weights: np.ndarray | None = None) -> FormFit:
    """Fit one form to one run.

    g is G (year,), Y the target (year, R), weights the area weight of each
    region (sum 1), aod the dAOD for the AOD forms. decade_subsets are the
    candidate decade subsets of the IRF forms (None: all seven). selection
    (None means SELECTION):

    - "region": fit one tau per decade of the union of the subsets, with
      all terms, then let each region keep its own terms (select_terms);
    - "run": fit each subset (delta term plus 1, 2 or 3 exponentials) and
      keep the lowest run BIC for all regions.

    lags is the sign rule of the amplitudes (None means LAGS). fit_mask
    (year,) restricts the regression to its years; the kernel and the
    fitted series use every year. columns builds the kernel block (row,
    1 + m) from the taus in place of kernel_columns(g, taus), for a pooled
    fit over pieces with their own memory states (g is then unused, and
    Y, fit_mask and fitted are on the stacked rows). row_weights (row,)
    turns the regression into weighted least squares; BIC then counts
    N as the sum of the weights.
    """
    lags = LAGS if lags is None else lags
    selection = SELECTION if selection is None else selection
    if selection not in SELECTIONS:
        raise ValueError(f"Unknown selection {selection!r}; use one of {SELECTIONS}.")
    uses_aod = form in (PS_AOD, IRF_AOD)
    if uses_aod and aod is None:
        raise ValueError(f"{form} needs dAOD.")
    aod = aod if uses_aod else None
    block: Columns = (lambda taus: kernel_columns(g, taus)) if columns is None else columns
    rows = None if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    Ym, am = _rows(Y, rows), _rows(aod, rows)
    rw = None if row_weights is None else _rows(np.asarray(row_weights, dtype=float), rows)
    n_rows, n_regions = Ym.shape
    n_years = n_rows if rw is None else float(rw.sum())
    n_free = 2 if uses_aod else 1

    if form in (PS, PS_AOD):
        options = [()]
    else:
        options = list(decade_subsets) if decade_subsets is not None else _decade_subsets()
    if selection == "region":
        options = [tuple(sorted(set().union(*options)))]

    best: FormFit | None = None
    candidates = []
    for decades in options:
        taus = (fit_taus(g, Ym, weights, decades, am, seed=seed, lags=lags, rows=rows, columns=columns,
                         row_weights=rw)[0] if decades else np.array([]))
        X = block(taus)
        if selection == "region":
            sol, kept = select_terms(_rows(X, rows), Ym, am, lags, n_free, rw)
            k_region: int | np.ndarray = n_free + 1 + kept.sum(axis=1)
        else:
            sol = solve_linear(_rows(X, rows), Ym, am, lags, rw)
            kept = np.ones((n_regions, len(decades)), dtype=bool)
            # Per region: free columns, b1, and the amplitudes beyond a0 (sum_i a_i = 1 removes one).
            k_region = n_free + 1 + len(decades)
        bic, k = run_bic(sol.sse, n_years, k_region, len(decades))
        candidates.append({"decades": decades, "taus": taus.tolist(), "bic": bic,
                           "weighted_sse": float(weights @ sol.sse),
                           "regions_with_term": kept.sum(axis=0).tolist()})
        if best is None or bic < best.bic:
            best = _form_fit(form, decades, taus, X, sol, kept, aod, bic, k, lags, selection)
    best.candidates = candidates
    best.fit_mask = rows
    return best


def _solve_kept(X: np.ndarray, Y: np.ndarray, aod: np.ndarray | None, lags: str,
                kept: np.ndarray) -> LinearSolution:
    """Solve the linear part with each region's own kernel terms; X is G then the m filtered G, kept (R, m)."""
    n_regions, m = kept.shape
    coef = np.zeros((n_regions, m + 1))
    free = np.zeros((n_regions, 1 if aod is None else 2))
    sse, cond = np.zeros(n_regions), np.zeros(n_regions)
    for row in (np.unique(kept, axis=0) if m else np.zeros((1, 0), dtype=bool)):
        r = np.flatnonzero((kept == row).all(axis=1))
        cols = [0, *(j + 1 for j in np.flatnonzero(row))]
        a = aod[:, r] if aod is not None and np.ndim(aod) == 2 else aod
        sol = solve_linear(X[:, cols], Y[:, r], a, lags)
        coef[np.ix_(r, cols)] = sol.coef
        free[r], sse[r], cond[r] = sol.free, sol.sse, sol.cond
    return LinearSolution(coef, free, sse, cond)


def fit_nested(form: str, base: FormFit, g: np.ndarray, Y: np.ndarray, weights: np.ndarray,
               aod: np.ndarray | None = None) -> FormFit:
    """Fit a form with the tau and the per-region kernel terms of a fitted base form (AOD_KERNEL "irf").

    For IRF+AOD on the IRF fit: only the linear part is solved again, with
    the dAOD column added. In sample the result is then never worse than
    the base (IRF) or than PS+AOD, so the order-2 gains are those of a
    strictly nested pair. The tau are not fitted again. The regression
    uses the fit window of the base (FormFit.fit_mask).
    """
    uses_aod = form in (PS_AOD, IRF_AOD)
    if uses_aod and aod is None:
        raise ValueError(f"{form} needs dAOD.")
    aod = aod if uses_aod else None
    rows = base.fit_mask
    n_years = Y.shape[0] if rows is None else int(rows.sum())
    n_free = 2 if uses_aod else 1
    X = kernel_columns(g, base.taus)
    kept = base.selected[:, list(base.decades)]
    sol = _solve_kept(_rows(X, rows), _rows(Y, rows), _rows(aod, rows), base.lags, kept)
    bic, k = run_bic(sol.sse, n_years, n_free + 1 + kept.sum(axis=1), len(base.decades))
    fit = _form_fit(form, base.decades, base.taus, X, sol, kept, aod, bic, k, base.lags, base.selection)
    fit.nested_in, fit.fit_mask = base.form, rows
    fit.candidates = [{"decades": base.decades, "taus": base.taus.tolist(), "bic": bic,
                       "weighted_sse": float(weights @ sol.sse), "regions_with_term": kept.sum(axis=0).tolist(),
                       "nested_in": base.form}]
    return fit


def evaluate(fit: FormFit, g: np.ndarray, aod: np.ndarray | None = None, start: str = "zero") -> np.ndarray:
    """Return the series (year, R) of a fitted form, driven by another G (and dAOD for an AOD form).

    start is the memory start of the kernel columns (MEMORY_STARTS).
    """
    X = kernel_columns(g, fit.taus, start)
    cols = [0] + [d + 1 for d in fit.decades]
    coef = (fit.kernel_coef[:, cols] if fit.kernel_coef is not None
            else np.nan_to_num(fit.amplitudes[:, cols]) * fit.beta1[:, None])
    T = fit.beta0 + X @ coef.T
    if fit.form in (PS_AOD, IRF_AOD):
        aod = np.asarray(aod, dtype=float)
        T = T + (aod * fit.beta2 if aod.ndim == 2 else np.outer(aod, fit.beta2))
    return T


@dataclass
class TauUncertainty:
    """Bootstrap over regions of the shared timescales of one fit."""

    samples: np.ndarray  # (B, m)
    p05: np.ndarray
    p50: np.ndarray
    p95: np.ndarray
    at_bound: np.ndarray  # (m,) bool
    covers_decade: np.ndarray  # (m,) bool

    @property
    def identified(self) -> np.ndarray:
        """Return True per tau unless it sits on a bound or its spread covers its decade."""
        return ~(self.at_bound | self.covers_decade)


def _bootstrap_one(args) -> np.ndarray:
    g, Y, weights, decades, aod, start, seed, lags, rows = args
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, Y.shape[1], Y.shape[1])
    w = weights[idx] / weights[idx].sum()
    a = aod[:, idx] if aod is not None and np.ndim(aod) == 2 else aod
    starts = [np.log10(start)] + _starts(decades, rng)[:1]
    return fit_taus(g, Y[:, idx], w, decades, a, starts=starts, lags=lags, rows=rows)[0]


def bootstrap_taus(fit: FormFit, g: np.ndarray, Y: np.ndarray, weights: np.ndarray,
                   aod: np.ndarray | None = None, n_boot: int = 200, seed: int = 0,
                   n_jobs: int = 1) -> TauUncertainty | None:
    """Resample regions with replacement and refit the shared timescales of the chosen decades.

    Returns None for a form without timescales.
    """
    if not fit.decades:
        return None
    aod = aod if fit.form in (PS_AOD, IRF_AOD) else None
    rows = fit.fit_mask  # the fit window of the form
    tasks = [(g, _rows(Y, rows), weights, fit.decades, _rows(aod, rows), fit.taus, seed + b, fit.lags, rows)
             for b in range(n_boot)]
    if n_jobs > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(n_jobs) as pool:
            samples = np.array(list(pool.map(_bootstrap_one, tasks)))
    else:
        samples = np.array([_bootstrap_one(t) for t in tasks])
    logs = np.log10(samples)
    p05, p50, p95 = (np.percentile(logs, q, axis=0) for q in (5, 50, 95))
    lo = np.array([float(d) for d in fit.decades])
    log_tau = np.log10(fit.taus)
    at_bound = (log_tau - lo < BOUND_TOL) | (lo + 1 - log_tau < BOUND_TOL)
    covers = (p95 - p05) >= COVER_SHARE
    return TauUncertainty(samples, 10 ** p05, 10 ** p50, 10 ** p95, at_bound, covers)
