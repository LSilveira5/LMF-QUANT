"""Discounted cash flow of the firm (FCFF), sensitivity, multiples, reverse DCF and Monte Carlo (pure NumPy).

Model (rule ``dcf_v1``), years t = 1..N from a base year 0:
    revenue_t = revenue_{t-1} x (1 + growth_t)
    ebit_t    = revenue_t x ebit_margin_t
    nopat_t   = ebit_t x (1 - tax_rate)                    (tax on EBIT; a loss year pays no tax: nopat = ebit)
    fcff_t    = nopat_t + da_pct x revenue_t - capex_pct x revenue_t - nwc_pct x (revenue_t - revenue_{t-1})
    PV        = sum fcff_t / (1 + wacc)^t                   (end-of-year cash flows; no mid-year adjustment)
Terminal value at year N, one of:
    gordon:    TV = fcff_N x (1 + g) / (wacc - g)           requires wacc > g; refused otherwise
    multiple:  TV = ebitda_N x exit_multiple                ebitda_N = ebit_N + da_pct x revenue_N
    EV        = PV + TV / (1 + wacc)^N
    equity    = EV - net_debt - minority_interest
    per share = equity / shares                              (only when shares > 0)

Conventions: all rates are decimals per year; money in the company's reporting currency; ``growth`` and
``ebit_margin`` are either one number (constant) or one number per projected year. The terminal year uses the last
year's ratios. Depreciation, capex and working capital are fractions of revenue: a deliberate simplification that the
answer states.

What is refused instead of computed: wacc <= g with the Gordon terminal value; non-positive base revenue; fewer than
1 or more than 30 years; a negative terminal cash flow under Gordon (the perpetuity of a negative flow is not a
valuation) - reported as a status, never hidden.

Monte Carlo: each draw samples the assumptions listed in ``dists`` (normal or triangular, optionally clipped) with a
seeded ``numpy.random.default_rng`` and runs the same model. Draws for which the model is refused (wacc <= g, negative
terminal flow) are COUNTED and reported, not replaced. The same seed and inputs give the same numbers.

References: Damodaran, "Investment Valuation" (FCFF and terminal value); Koller, Goedhart & Wessels, "Valuation".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

RULE = "dcf_v1"
MAX_YEARS = 30
MAX_DRAWS = 50_000


class DCFError(ValueError):
    """An assumption set that the model refuses (message is user-facing, in English)."""


@dataclass(frozen=True)
class Assumptions:
    revenue0: float                       # base-year revenue (last fiscal year or twelve months)
    years: int
    growth: tuple[float, ...]             # one per year
    ebit_margin: tuple[float, ...]        # one per year
    tax_rate: float
    da_pct: float                         # depreciation & amortization / revenue
    capex_pct: float                      # capex / revenue
    nwc_pct: float                        # change in working capital / change in revenue
    wacc: float
    terminal: str = "gordon"              # gordon | multiple
    terminal_growth: float | None = None
    exit_multiple: float | None = None
    net_debt: float = 0.0
    minority_interest: float = 0.0
    shares: float | None = None


def _path(x, years: int, name: str) -> tuple[float, ...]:
    if isinstance(x, (int, float)):
        return (float(x),) * years
    x = tuple(float(v) for v in x)
    if len(x) != years:
        raise DCFError(f"{name} needs one value or one value per projected year ({years}); got {len(x)}")
    return x


def assumptions(*, revenue0: float, years: int, growth, ebit_margin, tax_rate: float, da_pct: float, capex_pct: float,
                nwc_pct: float, wacc: float, terminal: str = "gordon", terminal_growth: float | None = None,
                exit_multiple: float | None = None, net_debt: float = 0.0, minority_interest: float = 0.0,
                shares: float | None = None) -> Assumptions:
    """Validated assumption set (raises ``DCFError`` with the reason)."""
    if not (1 <= int(years) <= MAX_YEARS):
        raise DCFError(f"years must be between 1 and {MAX_YEARS}")
    years = int(years)
    if not np.isfinite(revenue0) or revenue0 <= 0:
        raise DCFError("base revenue must be positive")
    g, m = _path(growth, years, "growth"), _path(ebit_margin, years, "ebit_margin")
    nums = {"tax_rate": tax_rate, "da_pct": da_pct, "capex_pct": capex_pct, "nwc_pct": nwc_pct, "wacc": wacc,
            "net_debt": net_debt, "minority_interest": minority_interest}
    for k, v in {**nums, **{f"growth[{i}]": v for i, v in enumerate(g)},
                 **{f"ebit_margin[{i}]": v for i, v in enumerate(m)}}.items():
        if not np.isfinite(v):
            raise DCFError(f"{k} is not a finite number")
    if any(v <= -1 for v in g):
        raise DCFError("a growth rate of -100% or less leaves no revenue")
    if not (0 <= tax_rate < 1):
        raise DCFError("tax_rate must be in [0, 1)")
    if da_pct < 0 or capex_pct < 0:
        raise DCFError("da_pct and capex_pct cannot be negative")
    if wacc <= -1:
        raise DCFError("wacc must be above -100%")
    if terminal == "gordon":
        if terminal_growth is None or not np.isfinite(terminal_growth):
            raise DCFError("the Gordon terminal value needs terminal_growth")
        if wacc <= terminal_growth:
            raise DCFError(f"wacc ({wacc:.2%}) must be above terminal growth ({terminal_growth:.2%}): the perpetuity "
                           "does not converge")
    elif terminal == "multiple":
        if exit_multiple is None or not np.isfinite(exit_multiple) or exit_multiple <= 0:
            raise DCFError("the exit-multiple terminal value needs a positive exit_multiple (EV / EBITDA)")
    else:
        raise DCFError("terminal must be 'gordon' or 'multiple'")
    if shares is not None and (not np.isfinite(shares) or shares <= 0):
        raise DCFError("shares must be positive when given")
    return Assumptions(float(revenue0), years, g, m, float(tax_rate), float(da_pct), float(capex_pct), float(nwc_pct),
                       float(wacc), terminal, None if terminal_growth is None else float(terminal_growth),
                       None if exit_multiple is None else float(exit_multiple), float(net_debt),
                       float(minority_interest), None if shares is None else float(shares))


@dataclass
class DCFResult:
    status: str                           # ok | refused
    reason: str | None = None
    years: list[dict] = field(default_factory=list)
    pv_explicit: float | None = None
    terminal_value: float | None = None
    pv_terminal: float | None = None
    enterprise_value: float | None = None
    equity_value: float | None = None
    value_per_share: float | None = None
    terminal_share: float | None = None   # PV of the terminal value / enterprise value

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def project(a: Assumptions) -> list[dict]:
    rows, prev = [], a.revenue0
    for t in range(1, a.years + 1):
        rev = prev * (1.0 + a.growth[t - 1])
        ebit = rev * a.ebit_margin[t - 1]
        tax = max(ebit, 0.0) * a.tax_rate
        da, capex, dnwc = a.da_pct * rev, a.capex_pct * rev, a.nwc_pct * (rev - prev)
        fcff = ebit - tax + da - capex - dnwc
        rows.append({"year": t, "revenue": rev, "growth": a.growth[t - 1], "ebit": ebit,
                     "ebit_margin": a.ebit_margin[t - 1], "tax": tax, "nopat": ebit - tax, "da": da,
                     "ebitda": ebit + da, "capex": capex, "delta_nwc": dnwc,
                     "fcff": fcff, "discount_factor": (1.0 + a.wacc) ** -t, "pv": fcff * (1.0 + a.wacc) ** -t})
        prev = rev
    return rows


def dcf(a: Assumptions) -> DCFResult:
    rows = project(a)
    last = rows[-1]
    if a.terminal == "gordon":
        if last["fcff"] <= 0:
            return DCFResult("refused", f"the last projected cash flow is {last['fcff']:,.0f} (not positive): a "
                             "perpetuity of it is not a valuation - extend the projection until the business generates "
                             "cash, or use the exit multiple", years=rows)
        tv = last["fcff"] * (1.0 + a.terminal_growth) / (a.wacc - a.terminal_growth)
    else:
        if last["ebitda"] <= 0:
            return DCFResult("refused", f"EBITDA of the last projected year is {last['ebitda']:,.0f} (not positive): "
                             "an exit multiple cannot be applied", years=rows)
        tv = last["ebitda"] * a.exit_multiple
    pv_exp = float(sum(r["pv"] for r in rows))
    pv_tv = tv * last["discount_factor"]
    ev = pv_exp + pv_tv
    equity = ev - a.net_debt - a.minority_interest
    return DCFResult("ok", None, rows, pv_exp, tv, pv_tv, ev, equity,
                     equity / a.shares if a.shares else None, pv_tv / ev if ev > 0 else None)


def _with(a: Assumptions, **kw) -> Assumptions:
    data = {**a.__dict__, **kw}
    return assumptions(**data)


def sensitivity(a: Assumptions, waccs: list[float], second: list[float]) -> dict:
    """Value per share (equity value when shares are unknown) on a grid of wacc x terminal growth (Gordon) or wacc x
    exit multiple. A cell the model refuses is ``None`` with nothing else implied."""
    key = "terminal_growth" if a.terminal == "gordon" else "exit_multiple"
    grid = []
    for w in waccs:
        row = []
        for s in second:
            try:
                r = dcf(_with(a, wacc=w, **{key: s}))
            except DCFError:
                row.append(None)
                continue
            row.append(None if r.status != "ok" else (r.value_per_share if a.shares else r.equity_value))
        grid.append(row)
    return {"rows": "wacc", "columns": key, "wacc": list(waccs), key: list(second), "values": grid,
            "measure": "value_per_share" if a.shares else "equity_value"}


def multiples_value(metric_value: float, multiple: float, kind: str, *, net_debt: float = 0.0,
                    minority_interest: float = 0.0, shares: float | None = None) -> dict:
    """Value implied by a multiple the user supplies. ``kind``: ``ev`` (EV / EBITDA, EV / EBIT, EV / revenue: enterprise
    value, then net debt and minorities come off) or ``equity`` (P / E, P / book: equity value directly)."""
    if kind not in ("ev", "equity"):
        raise DCFError("kind must be 'ev' or 'equity'")
    if not np.isfinite(multiple) or multiple <= 0:
        raise DCFError("the multiple must be positive")
    if not np.isfinite(metric_value) or metric_value <= 0:
        raise DCFError(f"the metric is {metric_value:,.0f} (not positive): a multiple of it is not a valuation")
    base = metric_value * multiple
    ev = base if kind == "ev" else None
    equity = base - net_debt - minority_interest if kind == "ev" else base
    return {"enterprise_value": ev, "equity_value": equity, "value_per_share": equity / shares if shares else None}


def implied_growth(a: Assumptions, target_equity: float, lo: float = -0.5, hi: float = 1.0, tol: float = 1e-7) -> dict:
    """Reverse DCF: the CONSTANT revenue growth over the projection that makes the equity value equal to
    ``target_equity`` (e.g. the market capitalization), every other assumption unchanged. Bisection on [lo, hi]; when
    the value is not bracketed the answer says so instead of extrapolating."""
    def f(g: float) -> float | None:
        r = dcf(_with(a, growth=g))
        return None if r.status != "ok" else r.equity_value - target_equity

    flo, fhi = f(lo), f(hi)
    if flo is None or fhi is None or flo * fhi > 0:
        return {"status": "not_found", "growth": None,
                "reason": f"no constant growth between {lo:.0%} and {hi:.0%} gives that value with the other "
                          "assumptions"}
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if fm is None:
            return {"status": "not_found", "growth": None, "reason": "the model is refused inside the search range"}
        if abs(hi - lo) < tol:
            break
        if flo * fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return {"status": "ok", "growth": 0.5 * (lo + hi), "reason": None}


@dataclass(frozen=True)
class Dist:
    kind: str                             # normal | triangular
    mean: float | None = None
    sd: float | None = None
    low: float | None = None
    mode: float | None = None
    high: float | None = None
    clip_low: float | None = None
    clip_high: float | None = None

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        if self.kind == "normal":
            if self.mean is None or self.sd is None or self.sd < 0:
                raise DCFError("a normal distribution needs mean and sd >= 0")
            x = rng.normal(self.mean, self.sd, n)
        elif self.kind == "triangular":
            if (None in (self.low, self.mode, self.high) or not (self.low <= self.mode <= self.high)
                    or self.low == self.high):
                raise DCFError("a triangular distribution needs low <= mode <= high with low < high")
            x = rng.triangular(self.low, self.mode, self.high, n)
        else:
            raise DCFError("distribution kind must be 'normal' or 'triangular'")
        if self.clip_low is not None or self.clip_high is not None:
            x = np.clip(x, self.clip_low, self.clip_high)
        return x


SAMPLED = ("growth", "ebit_margin", "wacc", "terminal_growth", "exit_multiple", "tax_rate", "capex_pct", "da_pct",
           "nwc_pct")
PERCENTILES = (5, 10, 25, 50, 75, 90, 95)


def monte_carlo(a: Assumptions, dists: dict[str, Dist], draws: int, seed: int, price: float | None = None) -> dict:
    """Distribution of the value (per share when shares are known, else equity) over ``draws`` samples of the
    assumptions in ``dists``. A sampled ``growth`` / ``ebit_margin`` is ONE number per draw, applied to every year."""
    if not (100 <= int(draws) <= MAX_DRAWS):
        raise DCFError(f"draws must be between 100 and {MAX_DRAWS}")
    unknown = [k for k in dists if k not in SAMPLED]
    if unknown:
        raise DCFError(f"cannot sample {unknown}; choose among {list(SAMPLED)}")
    if not dists:
        raise DCFError("give at least one assumption to sample")
    rng = np.random.default_rng(int(seed))
    samples = {k: dists[k].sample(rng, int(draws)) for k in sorted(dists)}      # sorted: order-independent of the dict
    values, refused = [], 0
    for i in range(int(draws)):
        try:
            r = dcf(_with(a, **{k: float(v[i]) for k, v in samples.items()}))
        except DCFError:
            refused += 1
            continue
        if r.status != "ok":
            refused += 1
            continue
        values.append(r.value_per_share if a.shares else r.equity_value)
    v = np.array(values, dtype=float)
    out = {"draws": int(draws), "seed": int(seed), "valid": int(len(v)), "refused": int(refused),
           "measure": "value_per_share" if a.shares else "equity_value", "sampled": sorted(dists),
           "mean": None, "sd": None, "percentiles": {}, "histogram": None, "prob_above_price": None}
    if len(v) < 2:
        out["reason"] = "almost every draw was refused by the model (wacc <= growth or a negative terminal cash flow)"
        return out
    out["mean"], out["sd"] = float(v.mean()), float(v.std(ddof=1))
    out["percentiles"] = {str(p): float(np.percentile(v, p)) for p in PERCENTILES}
    lo, hi = np.percentile(v, [1, 99])
    if hi > lo:
        counts, edges = np.histogram(v[(v >= lo) & (v <= hi)], bins=40)
        out["histogram"] = {"edges": [float(e) for e in edges], "counts": [int(c) for c in counts],
                            "note": "values between the 1st and 99th percentiles"}
    if price is not None and np.isfinite(price):
        out["prob_above_price"] = float((v > price).mean())
    return out
