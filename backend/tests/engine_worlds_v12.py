"""V12 final audit H1: random engine worlds that exercise EVERY feature of ``run_engine`` - splits as traded (share scale steps) with
cash in lieu of the fraction a split creates (whole shares), stock dividends (quantity factors), cash dividends with payment plans
(receivables), delistings (redemption at a value, a cash merger paid later), bond maturities, futures (multiplier, rolls, FX of the
margin, rules_v12 after-close settlement flags), executable quotes, shorts, leverage, financing / borrow / rebate, maintenance margin,
drift bands and groups, rebalance thresholds and schedules, the participation cap (ADV) and both slippage-side rules, both execution
timings, whole and fractional shares. SYNTHETIC numbers only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lmf_quant.backtest.engine import SLIPPAGE_SIDE_V0, SLIPPAGE_SIDE_V1, EngineInputs, EngineSettings
from lmf_quant.core.enums import ExecutionTiming


def rich_world(seed: int, T: int | None = None):
    """(EngineInputs, EngineSettings, after-close flags) of one world. The flags mark the margined symbols with a redemption (what
    ``BacktestRunner._redemptions_v12`` sets for a contract with a close on its last-trade-date bar)."""
    r = np.random.default_rng(77_000 + seed)
    T = T or int(r.integers(40, 150))
    N = int(r.integers(2, 6))
    idx = pd.bdate_range("2022-01-03", periods=T, tz="UTC")
    vol = r.uniform(0.004, 0.04, N)
    close = r.uniform(5, 300, N) * np.exp(np.cumsum(r.normal(0.0002, vol, (T, N)), axis=0))
    opn = close * np.exp(r.normal(0, 0.006, (T, N)))
    holes = r.random((T, N)) < r.uniform(0, 0.08)
    holes[0] = False
    close[holes], opn[holes] = np.nan, np.nan
    kind = ("futures", "bond", "split", "stock")
    roles = [str(r.choice(kind, p=[0.2, 0.15, 0.4, 0.25])) for _ in range(N)]
    roles[0] = "split"                               # every world has a stock that splits while held
    margined = np.array([x == "futures" for x in roles])
    mult = np.where(margined, r.choice([1.0, 10.0, 50.0]), 1.0)
    # splits as traded: the backtest price basis stays continuous, the share scale (backtest / traded price) steps at the split bar;
    # the cash-in-lieu ratio of that bar is the split ratio (whole shares pay the fraction it creates)
    scale = np.ones((T, N))
    lieu = np.full((T, N), np.nan)
    qf = np.ones((T, N))
    for j, role in enumerate(roles):
        if role == "split":
            for b in sorted(r.choice(np.arange(3, T - 2), int(r.integers(1, 3)), replace=False)):
                ratio = float(r.choice([1.5, 2.0, 3.0, 1.1, 0.5]))
                scale[b:, j] *= ratio
                lieu[b, j] = ratio
                close[b, j] = close[b, j] if np.isfinite(close[b, j]) else close[b - 1, j]
                opn[b, j] = opn[b, j] if np.isfinite(opn[b, j]) else close[b, j]
            if r.random() < 0.3:                       # a stock dividend the prices do not carry (with its in-lieu ratio)
                b = int(r.integers(3, T - 2))
                if np.isnan(lieu[b, j]):
                    qf[b, j] = 1.05
                    lieu[b, j] = 1.05
    income = np.where((r.random((T, N)) < 0.03) & ~margined, r.uniform(0.05, 2.0, (T, N)), 0.0)
    settle = {(int(t), int(j)): [(0.6, int(t)), (0.4, int(t) + int(r.integers(1, 8)))] for t, j in zip(*np.nonzero(income))
              if r.random() < 0.6}
    redemption, rv, pay = np.full(N, -1), np.full(N, np.nan), np.full(N, -1)
    for j, role in enumerate(roles):
        if role in ("bond", "futures") and r.random() < 0.7:
            redemption[j] = int(r.integers(T // 3, T))
            if role == "bond" and r.random() < 0.5:
                rv[j] = float(close[redemption[j] - 1, j] if np.isfinite(close[redemption[j] - 1, j]) else 100.0)
            if role == "futures":
                b = redemption[j]
                close[b, j] = close[b, j] if np.isfinite(close[b, j]) else close[b - 1, j] if np.isfinite(close[b - 1, j]) else 50.0
                close[b + 1:, j], opn[b + 1:, j] = np.nan, np.nan
        elif role == "stock" and r.random() < 0.3:     # a delisting: converted at its last bar, maybe a merger paid later
            last = int(r.integers(T // 2, T - 2))
            close[last + 1:, j], opn[last + 1:, j] = np.nan, np.nan
            redemption[j] = last
            if r.random() < 0.5:
                rv[j] = float(r.choice([0.0, close[last, j] * 1.2]))
                if r.random() < 0.5:
                    pay[j] = min(last + int(r.integers(1, 6)), T + 2)
    for j in np.flatnonzero(redemption >= 0):        # a redemption bar without a value has the instrument's close (as the runner)
        b = int(redemption[j])
        if not np.isfinite(close[b, j]):
            prev = close[:b, j][np.isfinite(close[:b, j])]
            close[b, j] = opn[b, j] = prev[-1] if len(prev) else 100.0
    after = margined & (redemption >= 0) & (r.random(N) < 0.7)
    roll = np.full((T, N), np.nan)
    for j in np.flatnonzero(margined & (redemption < 0)):
        for t in np.flatnonzero(r.random(T) < 0.05):
            if np.isfinite(close[t, j]):
                roll[t, j] = close[t, j] * (1 + r.normal(0.005, 0.01))
    fxc = fxe = None
    if margined.any() and r.random() < 0.6:
        fx = 5.0 * np.exp(np.cumsum(r.normal(0, 0.004, T)))
        fxc = np.where(margined, fx[:, None], 1.0)
        fxc = np.where(np.isfinite(close), fxc, np.nan)
        fxe = np.where(margined, np.r_[fx[0], fx[:-1]][:, None], 1.0) if r.random() < 0.5 else None
    bid = ask = None
    if any(x == "bond" for x in roles):
        bid, ask = np.full((T, N), np.nan), np.full((T, N), np.nan)
        for j in (j for j, x in enumerate(roles) if x == "bond"):
            bid[:, j], ask[:, j] = close[:, j] * 0.998, close[:, j] * 1.002
    lev = float(r.choice([1.0, 1.0, 1.5, 2.5]))
    W = np.zeros((T, N))
    cur = r.dirichlet(np.ones(N))
    for t in range(T):
        if t == 0 or r.random() < 0.12:
            cur = r.uniform(-0.5, 0.9, N) if lev > 1 and r.random() < 0.5 else r.dirichlet(np.ones(N)) * r.uniform(0.6, 1.0)
        W[t] = cur
    adv = maxp = None
    if r.random() < 0.5:
        adv = np.abs(r.normal(2e5, 1e5, (T, N))) * float(r.choice([0.01, 1.0, 100.0]))
        adv[r.random((T, N)) < 0.1] = np.nan
        maxp = float(r.choice([0.05, 0.2])) if r.random() < 0.7 else None
    rf = np.r_[0.0, np.full(T - 1, r.uniform(0, 0.0004))]
    groups, band = (), None
    if r.random() < 0.25:
        band = float(r.choice([0.05, 0.2]))
        groups = (((0, 1), 0.15),) if r.random() < 0.5 else ()
    inp = EngineInputs(idx, [f"S{j}" for j in range(N)], opn, close, W, rf, r.random(T) < 0.08 if r.random() < 0.3 else None,
                       bid=bid, ask=ask, income=income, redemption=redemption,
                       financing_per_bar=rf + 0.0001 if r.random() < 0.6 else None,
                       share_scale=scale, redemption_value=rv,
                       borrow_per_bar=np.r_[0.0, np.full(T - 1, 0.0001)] if r.random() < 0.6 else None,
                       multiplier=mult, margined=margined, roll_price=roll, fx_close=fxc, fx_exec=fxe,
                       income_settlement=settle or None, quantity_factor=qf if (qf != 1).any() else None, cash_in_lieu=lieu,
                       redemption_pay_bar=pay if (pay >= 0).any() else None, adv=adv)
    st = EngineSettings(initial_capital=float(r.choice([2e3, 1e5, 1e7])), commission=float(r.choice([0, 0.0005, 0.003])),
                        slippage=float(r.choice([0, 0.0005, 0.01])), fixed_fee=float(r.choice([0, 1.0])),
                        execution=ExecutionTiming.NEXT_OPEN if r.random() < 0.6 else ExecutionTiming.NEXT_CLOSE,
                        fractional_shares=bool(r.random() < 0.35), max_leverage=lev,
                        rebalance_threshold=0.02 if r.random() < 0.3 else None, interest_on_cash=bool(r.random() < 0.7),
                        full_rebalance_on_change=bool(r.random() < 0.75), short_rebate=float(r.choice([0, 0.5])),
                        maintenance_margin=float(r.choice([0.3, 0.9])) if r.random() < 0.2 else None,
                        drift_band=band, drift_groups=groups,
                        slippage_side=SLIPPAGE_SIDE_V1 if r.random() < 0.6 else SLIPPAGE_SIDE_V0, max_participation=maxp)
    return inp, st, after


def truncated(inp: EngineInputs, n: int) -> EngineInputs:
    """The same world with only its first ``n`` bars (per-bar arrays cut; per-symbol arrays and the payment plan kept; a
    redemption / pay bar beyond the cut simply never happens)."""
    kw = {}
    for name, v in inp.__dict__.items():
        if name == "index":
            kw[name] = v[:n]
        elif isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(inp.index) and name not in (
                "redemption", "multiplier", "margined", "redemption_value", "redemption_pay_bar"):
            kw[name] = v[:n]
        else:
            kw[name] = v
    return EngineInputs(**kw)
