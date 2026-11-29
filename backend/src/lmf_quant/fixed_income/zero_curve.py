"""Zero curves in business days / 252 (exponential), and pricing on a curve (pure).

Conventions
-----------
* Vertices: (tenor in business days, zero rate % a.a.). Discount factor
  DF(du) = (1 + z(du))^(-du/252).
* Interpolation: flat-forward (log DF linear in time between vertices).
* Short end (tenor below the first vertex): the first vertex's zero rate (flat), the usual
  market convention - it is reported as an assumption in every result that uses it.
* Long end: NOT extrapolated. A cash flow beyond the last vertex makes the price
  DATA NOT AVAILABLE.
* Bootstrapping of coupon bonds: a bond maturing beyond the last vertex adds one vertex at its
  maturity, solved so that the bond's flows discounted on the extended curve reproduce its
  price (its published rate). Intermediate coupons between the previous last vertex and the
  maturity are discounted by flat-forward interpolation to the new vertex.
* Spread (Z-spread): DF_s(du) = DF(du) x (1 + s)^(-du/252), s in decimal per year.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from lmf_quant.core.errors import DataUnavailableError

BUS = 252.0


@dataclass
class ZeroCurve:
    tenors: np.ndarray        # business days, ascending
    rates: np.ndarray         # % a.a.
    sources: list[str] = field(default_factory=list)

    def __post_init__(self):
        order = np.argsort(self.tenors)
        self.tenors = np.asarray(self.tenors, float)[order]
        self.rates = np.asarray(self.rates, float)[order]
        src = list(self.sources) + [""] * (len(order) - len(self.sources))
        self.sources = [src[i] for i in order]
        if len(self.tenors) == 0:
            raise DataUnavailableError("DATA NOT AVAILABLE: empty curve.")

    @property
    def max_tenor(self) -> float:
        return float(self.tenors[-1])

    def _log_df_nodes(self) -> tuple[np.ndarray, np.ndarray]:
        t = self.tenors / BUS
        return t, -t * np.log1p(self.rates / 100.0)

    def df(self, du: np.ndarray | float) -> np.ndarray:
        du = np.atleast_1d(np.asarray(du, float))
        if np.any(du > self.max_tenor + 1e-9):
            raise DataUnavailableError(
                f"DATA NOT AVAILABLE: cash flow at {int(du.max())} business days is beyond the curve's last "
                f"vertex ({int(self.max_tenor)}); the curve is not extrapolated.")
        t, ldf = self._log_df_nodes()
        tt = du / BUS
        out = np.empty_like(tt)
        short = du < self.tenors[0]
        out[short] = -tt[short] * math.log1p(self.rates[0] / 100.0)
        out[~short] = np.interp(tt[~short], t, ldf)
        return np.exp(out)

    def zero(self, du: np.ndarray | float) -> np.ndarray:
        du = np.atleast_1d(np.asarray(du, float))
        return (self.df(du) ** (-BUS / du) - 1.0) * 100.0

    def uses_short_end(self, du: np.ndarray) -> bool:
        return bool(np.any(np.asarray(du) < self.tenors[0]))

    def with_vertex(self, du: float, rate_pct: float, source: str = "") -> ZeroCurve:
        return ZeroCurve(np.append(self.tenors, du), np.append(self.rates, rate_pct), [*self.sources, source])


def pv(curve: ZeroCurve, du: np.ndarray, amounts: np.ndarray, spread: float = 0.0) -> float:
    du = np.asarray(du, float)
    return float(np.sum(np.asarray(amounts) * curve.df(du) * (1.0 + spread) ** (-du / BUS)))


def z_spread(curve: ZeroCurve, du: np.ndarray, amounts: np.ndarray, price: float) -> float:
    """Spread s (decimal per year) with pv(curve, flows, s) = price. Bisection (pv is monotone in s)."""
    lo, hi = -0.5, 5.0
    f_lo, f_hi = pv(curve, du, amounts, lo) - price, pv(curve, du, amounts, hi) - price
    if f_lo * f_hi > 0:
        raise DataUnavailableError("DATA NOT AVAILABLE: no spread in [-50%, 500%] reproduces the price.")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f_mid = pv(curve, du, amounts, mid) - price
        if abs(f_mid) < 1e-12 * max(1.0, price) or hi - lo < 1e-14:
            return mid
        if (f_mid > 0) == (f_lo > 0):
            lo, f_lo = mid, f_mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def bootstrap_vertex(curve: ZeroCurve, du: np.ndarray, amounts: np.ndarray, price: float,
                     source: str = "") -> ZeroCurve:
    """Add the vertex at the bond's last flow so the extended curve reprices the bond."""
    du = np.asarray(du, float)
    T = float(du.max())
    if T <= curve.max_tenor:
        return curve

    def err(rate_pct: float) -> float:
        return pv(curve.with_vertex(T, rate_pct), du, amounts) - price

    lo, hi = -50.0, 500.0
    e_lo, e_hi = err(lo), err(hi)
    if e_lo * e_hi > 0:
        raise DataUnavailableError(f"DATA NOT AVAILABLE: cannot bootstrap a vertex at {int(T)} business days.")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        e = err(mid)
        if abs(e) < 1e-10 * max(1.0, price) or hi - lo < 1e-12:
            break
        if (e > 0) == (e_lo > 0):
            lo, e_lo = mid, e
        else:
            hi = mid
    return curve.with_vertex(T, 0.5 * (lo + hi), source)
