"""Stage 1 comparisons: what a richer form gains over a simpler one, for every pair of forms.

Stage 1 asks how good the best in-sample emulator of each class can be,
and whether the differences between classes are detectable against
internal variability. No gate selects regions: every form is fitted in
every region, and every pair is compared.

A comparison names a form A, a form B and the form that is the truth of
its surrogate null:

    IRF      vs PS         memory, order 1
    IRF+AOD  vs PS+AOD     memory, order 2
    PS+AOD   vs PS         forcing, order 1
    IRF+AOD  vs IRF        forcing, order 2
    IRF+AOD  vs PS         both effects together
    IRF      vs PS+AOD     memory against forcing (the forms are not nested)

The gain of A over B is 1 - MSE_A / MSE_B: positive when A is better. For
nested forms (B inside A) the null truth is B and the gain cannot be
negative in sample. For IRF vs PS+AOD the null truth is PS, the form both
contain, and the gain has either sign. CO2-only runs have the first
comparison only (the AOD forms do not exist there).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fastmip.stage1.forms import IRF, IRF_AOD, PS, PS_AOD

MEMORY, FORCING = "memory", "forcing"


@dataclass(frozen=True)
class Comparison:
    """Form A against form B, with the form that is the truth of the null surrogates."""

    name: str
    a: str
    b: str
    truth: str

    @property
    def nested(self) -> bool:
        """Return True when B is inside A (the null truth is B)."""
        return self.truth == self.b

    @property
    def forms(self) -> tuple[str, str]:
        """Return (A, B)."""
        return self.a, self.b


def _comparison(a: str, b: str, truth: str) -> tuple[str, Comparison]:
    return f"{a} vs {b}", Comparison(f"{a} vs {b}", a, b, truth)


COMPARISONS: dict[str, Comparison] = dict([
    _comparison(IRF, PS, PS),
    _comparison(PS_AOD, PS, PS),
    _comparison(IRF_AOD, PS, PS),
    _comparison(IRF_AOD, IRF, IRF),
    _comparison(IRF_AOD, PS_AOD, PS_AOD),
    _comparison(IRF, PS_AOD, PS),
])
# Both orders of each effect: (order 1, order 2) as comparison names.
ORDERS: dict[str, tuple[str, str]] = {
    MEMORY: (f"{IRF} vs {PS}", f"{IRF_AOD} vs {PS_AOD}"),
    FORCING: (f"{PS_AOD} vs {PS}", f"{IRF_AOD} vs {IRF}"),
}


def available(forms_present: Mapping[str, object] | set[str] | tuple[str, ...]) -> dict[str, Comparison]:
    """Return the comparisons whose two forms (and null truth) are all fitted."""
    present = set(forms_present)
    return {n: c for n, c in COMPARISONS.items() if {c.a, c.b, c.truth} <= present}


def gain(mse_a: np.ndarray, mse_b: np.ndarray) -> np.ndarray:
    """Return 1 - MSE_A / MSE_B, NaN where MSE_B is not positive."""
    mse_a, mse_b = np.asarray(mse_a, float), np.asarray(mse_b, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(mse_b > 0, 1.0 - mse_a / mse_b, np.nan)


def gains(mse: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """Return both orders of each effect and their mean per region from {form: MSE per region}.

    Columns: memory_1, memory_2, memory_avg, forcing_1, forcing_2,
    forcing_avg. A comparison with a form that is not in mse gives NaN.
    """
    n = len(next(iter(mse.values())))
    out = {}
    for effect, names in ORDERS.items():
        for i, name in enumerate(names, start=1):
            c = COMPARISONS[name]
            out[f"{effect}_{i}"] = gain(mse[c.a], mse[c.b]) if c.a in mse and c.b in mse else np.full(n, np.nan)
        pair = np.column_stack([out[f"{effect}_1"], out[f"{effect}_2"]])
        out[f"{effect}_avg"] = order_average(pair)
    return pd.DataFrame(out)


def order_average(pair: np.ndarray) -> np.ndarray:
    """Return the mean of the two orders, or the one order that exists (CO2-only runs); NaN if neither."""
    pair = np.asarray(pair, float)
    with np.errstate(all="ignore"):
        valid = np.isfinite(pair)
        total = np.where(valid, pair, 0.0).sum(axis=-1)
        count = valid.sum(axis=-1)
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def order_table(pairwise: pd.DataFrame, quantities: tuple[str, ...] = ("gain", "delta_rmse", "effect_E")) -> pd.DataFrame:
    """Return both orders and their mean for each effect, quantity, group and region of a pairwise table.

    Columns: effect, quantity, group, region, abbrev, order_1, order_2, average.
    """
    keys = ["group", "region", "abbrev"]
    rows = []
    for effect, (first, second) in ORDERS.items():
        for quantity in quantities:
            one = pairwise[pairwise.comparison == first].set_index(keys)[quantity].rename("order_1")
            two = pairwise[pairwise.comparison == second].set_index(keys)[quantity].rename("order_2")
            frame = pd.concat([one, two], axis=1)
            if frame.empty:
                continue
            frame["average"] = order_average(frame[["order_1", "order_2"]].to_numpy())
            rows.append(frame.reset_index().assign(effect=effect, quantity=quantity))
    cols = ["effect", "quantity", *keys, "order_1", "order_2", "average"]
    return pd.concat(rows, ignore_index=True)[cols] if rows else pd.DataFrame(columns=cols)
