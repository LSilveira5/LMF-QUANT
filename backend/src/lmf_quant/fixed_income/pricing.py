"""Fixed income pricing engine (independent of market data and of the backtest engine).

A priced instrument is reduced to a list of future cash flows with their time in years
t_i (on the instrument's day-count basis) and a compounding convention:

* ``exponential``  discount factor (1 + y)^(-t)          Brazil BUS/252 (t = du/252)
* ``periodic``     discount factor (1 + y/m)^(-m t)      US Treasuries (m = 2, t in years ACT/ACT)

Price <-> yield is solved exactly: price is monotone decreasing in yield, so a bracketing
bisection is guaranteed to converge; Newton steps (using the analytic derivative) accelerate
it and are only accepted inside the current bracket. Tolerance 1e-12 on the yield.

Risk measures (with P = sum PV_i, PV_i = CF_i * DF(t_i)):
* Macaulay duration  D = sum t_i PV_i / P                               (years)
* Modified duration  D_mod = -(dP/dy)/P = D / (1 + y)  or D / (1 + y/m)
* Convexity          C = (d2P/dy2)/P = sum t_i (t_i + 1) PV_i / (P (1+y)^2)             exponential
                                     = sum t_i (t_i + 1/m) PV_i / (P (1+y/m)^2)          periodic
* DV01               price change for a 1 bp decrease in yield, = D_mod * P * 1e-4 (first order)
Scenario analysis reprices fully (no duration approximation) and reports both.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

from lmf_quant.core.errors import ValidationError

Compounding = Literal["exponential", "periodic"]
YIELD_TOL = 1e-12
MAX_ITER = 200


@dataclass(frozen=True)
class FlowSet:
    times: np.ndarray        # years from settlement, > 0
    amounts: np.ndarray      # cash flow per unit (e.g. per 100 of face / per 1000 of face)
    compounding: Compounding = "exponential"
    frequency: int = 1       # periods per year for "periodic"

    def __post_init__(self):
        if len(self.times) != len(self.amounts) or len(self.times) == 0:
            raise ValidationError("Cash flow times and amounts must be non-empty and aligned.")
        if np.any(np.asarray(self.times) < 0):
            raise ValidationError("Cash flow times must be non-negative (only future flows).")


def discount_factors(fs: FlowSet, y: float) -> np.ndarray:
    t = np.asarray(fs.times, dtype=float)
    if fs.compounding == "exponential":
        if y <= -1:
            raise ValidationError("Yield must be greater than -100%.")
        return (1.0 + y) ** (-t)
    m = fs.frequency
    if y <= -m:
        raise ValidationError("Yield out of range for periodic compounding.")
    return (1.0 + y / m) ** (-m * t)


def price(fs: FlowSet, y: float) -> float:
    return float(np.sum(np.asarray(fs.amounts) * discount_factors(fs, y)))


def _dprice(fs: FlowSet, y: float) -> float:
    t, pv = np.asarray(fs.times), np.asarray(fs.amounts) * discount_factors(fs, y)
    base = 1.0 + y if fs.compounding == "exponential" else 1.0 + y / fs.frequency
    return float(-np.sum(t * pv) / base)


def yield_from_price(fs: FlowSet, target: float, lo: float = -0.99, hi: float = 10.0) -> float:
    """Solve price(fs, y) = target; raises if no solution in [lo, hi]."""
    if target <= 0:
        raise ValidationError("Price must be positive.")
    if fs.compounding == "periodic":
        lo = max(lo, -0.99 * fs.frequency)
    f_lo, f_hi = price(fs, lo) - target, price(fs, hi) - target
    if f_lo < 0 or f_hi > 0:
        raise ValidationError("Price is outside the range reachable by yields in [-99%, 1000%].")
    y = 0.1
    for _ in range(MAX_ITER):
        f = price(fs, y) - target
        if abs(f) < 1e-14 * max(1.0, target):
            return y
        if f > 0:
            lo = y
        else:
            hi = y
        d = _dprice(fs, y)
        y_new = y - f / d if d != 0 else (lo + hi) / 2
        if not (lo < y_new < hi):  # keep Newton inside the bracket, otherwise bisect
            y_new = (lo + hi) / 2
        if abs(y_new - y) < YIELD_TOL:
            return y_new
        y = y_new
    raise ValidationError("Yield solver did not converge.")


@dataclass
class RiskMeasures:
    price: float
    yield_: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float

    def to_dict(self) -> dict:
        d = asdict(self)
        d["yield"] = d.pop("yield_")
        return d


def risk_measures(fs: FlowSet, y: float) -> RiskMeasures:
    t = np.asarray(fs.times, dtype=float)
    pv = np.asarray(fs.amounts) * discount_factors(fs, y)
    p = float(pv.sum())
    mac = float(np.sum(t * pv) / p)
    if fs.compounding == "exponential":
        base = 1.0 + y
        conv = float(np.sum(t * (t + 1.0) * pv) / (p * base**2))
    else:
        m = fs.frequency
        base = 1.0 + y / m
        conv = float(np.sum(t * (t + 1.0 / m) * pv) / (p * base**2))
    mod = mac / base
    return RiskMeasures(p, y, mac, mod, conv, mod * p * 1e-4)


def scenarios(fs: FlowSet, y: float, shifts_bps=(-100, -50, -25, 0, 25, 50, 100)) -> list[dict]:
    """Full revaluation under parallel yield shifts, with the duration/convexity estimate."""
    rm = risk_measures(fs, y)
    out = []
    for bp in shifts_bps:
        dy = bp / 1e4
        p_new = price(fs, y + dy)
        approx = rm.price * (1 - rm.modified_duration * dy + 0.5 * rm.convexity * dy * dy)
        out.append({"shift_bps": bp, "yield": y + dy, "price": p_new, "change": p_new / rm.price - 1.0,
                    "duration_convexity_estimate": approx / rm.price - 1.0})
    return out


def truncate(x: float, decimals: int) -> float:
    """Truncation (not rounding), as used in Brazilian fixed income conventions."""
    f = 10.0**decimals
    return math.floor(x * f + 1e-9) / f
