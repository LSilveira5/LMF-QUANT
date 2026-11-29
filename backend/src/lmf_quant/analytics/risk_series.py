"""Ex-ante risk IN TIME of a stored backtest (B4.2b P6), next to what happened afterwards (pure; the database reads are in
``services.portfolio_risk``).

Forecast dates: the bars on which the run EXECUTED at least one order other than a futures roll (the rebalances that happened);
the forecast at bar t describes the book held at t's close. Everything at t uses ONLY the weights stored at t's close and the
returns of bars <= t, so a forecast never moves when anything after t changes (``tests``: truncation and corruption).

Returns of an asset = per-unit TOTAL return of the position carried from t-1 (audit MEDIUM-3), from the stored rows only:
    r_j,t = P_j,t x f_j,t / P_j,t-1 - 1,   P = market value / quantity,   f = (q_t - traded_t) / q_t-1
(traded = signed quantity of the orders executed at t). f is 1 unless the quantity changed WITHOUT an order (a rules_v7 stock
dividend applied to the quantity while the price drops: value continuous, so no fake -9.09%). Known only on bars where the run held
the asset on both bars (the warm-up before the start is not stored). On a futures roll bar the return is the OLD contract's (P_t x
roll_out reference / roll_in reference), so the switch between contracts is not a return. Where the stored price is NOT a
total return the point is not ok with the reason (never a silent fake return):
* a future in another currency (its "price" carries FX on the whole notional): excluded for the whole run (recorded metadata:
  data_snapshot.futures + the listing currency, known before the first bar);
* a bar whose return carries a flow the run does not store per bar (income paid in cash - cash_income dividends, coupons -,
  redemption, cash in lieu) is detected FROM THE ROWS UP TO THAT BAR ONLY (``unexplained_bars``): the bar's portfolio return minus
  the reconstructed asset contributions, trading costs and the cash carry rebuilt from the stored cash, the stored risk-free rate
  and the run's financing / borrow / rebate settings (the engine's step 1) leaves |u_t| > 1e-9; every asset HELD at the previous
  close is then marked for that bar, and a point whose window contains a marked bar of an asset it holds is not ok. So the value
  at t never depends on a row after t (truncation / corruption tests, unit and in the database).

Estimator: the risk report's (``risk.attribution.ex_ante``: covariance method of the run's ``risk`` settings over ``lookback``
returns ending at t, sigma_p, MCTR / CTR, parametric and historical VaR / ES). Beta and tracking error against the primary
benchmark (its stored curve): Sigma estimated JOINTLY on [held assets | benchmark] with the same estimator and window;
beta = w'S_ab / s_b^2, TE = sqrt(v' S v) x sqrt(periods per year) with v = [w, -1] - every benchmark figure comes from that ONE
joint matrix (a quadratic form of it: never negative). The volatility / CTR / VaR come from the assets-only estimate (exactly the
risk report's). For ``sample`` and ``ewma`` the joint S_aa IS the assets-only matrix (elementwise estimators); for ``ledoit_wolf``
the shrinkage target depends on the set of series, so the two S_aa differ slightly (audit L7, pinned by a test): the payload says
so in ``estimator``. No new estimator.

Realized: bars (t, next forecast date] (the end of the run for the last): annualized std (ddof 1) of the portfolio's bar returns
and of its returns minus the benchmark's, and the compounded return; null with fewer than 2 returns.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from lmf_quant.portfolio.covariance import CovarianceConfig, estimate
from lmf_quant.risk.attribution import ex_ante

ESTIMATOR = ("risk.attribution.ex_ante (the risk report's): covariance of the run's risk settings (portfolio/covariance.py) over "
             "'lookback' bar returns ending at the forecast date (inclusive), weights held at that close; beta / tracking error "
             "from ONE joint estimate on [held assets | benchmark] (same estimator and window; with ledoit_wolf its asset block "
             "differs slightly from the assets-only matrix of the volatility). Only returns up to the forecast date are read.")
PRICE_SOURCE = ("per-unit total return of each HELD position from the stored rows: market value / quantity, corrected for quantity "
                "changes without an order (stock dividends); returns only where the asset was held on both bars; on a futures roll "
                "bar the old contract. Assets whose stored price is not a total return (future in another currency, cash income, "
                "coupons, redemption) are excluded and the points holding them say so. The warm-up before the start is not stored.")
NOTE = ("Risco previsto em cada rebalanceamento (só com retornos até aquela data e os pesos daquele fechamento) ao lado do risco "
        "realizado até o rebalanceamento seguinte.")


def _f(v) -> float | None:
    if v is None:
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def asset_returns(qty: pd.DataFrame, mv: pd.DataFrame, roll_ratio: pd.DataFrame | None = None,
                  traded: pd.DataFrame | None = None) -> pd.DataFrame:
    """T x N per-unit total returns from stored positions (module notes). ``roll_ratio``: T x N roll_out ref / roll_in ref on roll
    bars (NaN elsewhere); ``traded``: T x N signed quantity of the orders executed at each bar (None = no quantity correction)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        px = (mv / qty).where(qty.abs() > 1e-12)
        px = px.where(np.isfinite(px) & (px > 0))
        end = px if roll_ratio is None else px * roll_ratio.reindex_like(px).fillna(1.0)
        if traded is not None:
            carried = qty - traded.reindex_like(qty).fillna(0.0)
            f = carried / qty.shift(1)
            end = end * f.where(np.isfinite(f) & (f > 0))
        return end / px.shift(1) - 1.0


UNEXPLAINED_TOL = 1e-9


def unexplained_bars(contrib: pd.DataFrame, costs_c: pd.Series, r: pd.Series, cash: pd.Series, rf: pd.Series,
                     mv: pd.DataFrame, futures: set[str], equity: pd.Series, initial_capital: float, interest_on_cash: bool,
                     financing_spread: float, short_borrow_rate: float, short_rebate: float) -> pd.Series:
    """Bool per bar (bars 1..T-1, like ``contrib``): the bar's return carries a flow the run does not store per bar (module
    notes). The carry is the engine's step 1 on the stored previous cash and short market value (futures excluded)."""
    idx = equity.index
    years = np.r_[0.0, np.asarray((idx[1:] - idx[:-1]) / pd.Timedelta(days=1), dtype=float) / 365.25]
    rfv = rf.reindex(idx).fillna(0.0).to_numpy(dtype=float)
    fin = (1.0 + rfv) * (1.0 + financing_spread) ** years - 1.0
    borrow = (1.0 + short_borrow_rate) ** years - 1.0
    spot = [s for s in mv.columns if s not in futures]
    short_mv = (-mv[spot].clip(upper=0.0).sum(axis=1)).shift(1).fillna(0.0).to_numpy(dtype=float)
    c0 = cash.shift(1).to_numpy(dtype=float, copy=True)
    c0[0] = initial_capital
    coll = np.minimum(np.maximum(c0, 0.0), short_mv)
    interest = np.where((c0 > 0) & interest_on_cash, (c0 - coll) * rfv + coll * rfv * short_rebate, 0.0)
    financing = np.where(c0 < 0, c0 * fin, 0.0)
    carry = pd.Series(interest + financing - short_mv * borrow, index=idx)
    prev = equity.shift(1)
    prev.iloc[0] = initial_capital
    u = r - contrib.sum(axis=1) - costs_c - (carry / prev).reindex(r.index)
    return ~(u.abs() <= UNEXPLAINED_TOL)


def forecast_dates(orders: pd.DataFrame, index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    if orders is None or not len(orders):
        return []
    trade = orders[~orders["side"].astype(str).str.contains("(roll_", regex=False)]
    ts = pd.DatetimeIndex(pd.to_datetime(trade["exec_ts"], utc=True)).unique().sort_values()
    return [t for t in ts if t in index]


def _realized(port: pd.Series, bench: pd.Series | None, ppy: float) -> dict:
    n = int(port.notna().sum())
    vol = _f(port.std(ddof=1) * math.sqrt(ppy)) if n >= 2 else None
    te = None
    if bench is not None and n >= 2:
        diff = (port - bench).dropna()
        te = _f(diff.std(ddof=1) * math.sqrt(ppy)) if len(diff) >= 2 and len(diff) == n else None
    return {"start": port.index[0].isoformat() if len(port) else None,
            "end": port.index[-1].isoformat() if len(port) else None, "bars": n,
            "volatility": vol, "tracking_error": te, "return": _f(np.prod(1.0 + port.dropna().to_numpy()) - 1.0) if n else None}


def _benchmark(w: pd.Series, window: pd.DataFrame, b: pd.Series, cov: CovarianceConfig, ppy: float) -> dict:
    held = w[w.abs() > 1e-12]
    if b.isna().any():
        return {"beta": None, "tracking_error": None,
                "benchmark_reason": "the benchmark curve has no stored value on some bars of the window"}
    x = np.column_stack([window[held.index].to_numpy(), b.to_numpy()])
    full = estimate(x, cov).matrix
    n = len(held)
    wa = held.to_numpy()
    s_ab = full[:n, n]
    s_bb = float(full[n, n])
    if s_bb <= 0:
        return {"beta": None, "tracking_error": None, "benchmark_reason": "zero benchmark variance in the window"}
    te2 = float(wa @ full[:n, :n] @ wa - 2.0 * wa @ s_ab + s_bb)
    return {"beta": _f(float(wa @ s_ab) / s_bb), "tracking_error": _f(math.sqrt(max(te2, 0.0)) * math.sqrt(ppy)),
            "benchmark_reason": None}


def series(weights: pd.DataFrame, returns: pd.DataFrame, equity: pd.Series, bench_equity: pd.Series | None,
           dates: list[pd.Timestamp], lookback: int, cov: CovarianceConfig, confidence: float, ppy: float,
           initial_capital: float, excluded: dict[str, str] | None = None,
           marked: pd.DataFrame | None = None) -> list[dict]:
    """One point per forecast date (module notes)."""
    index = equity.index
    prev = equity.shift(1)
    prev.iloc[0] = initial_capital
    port = equity / prev - 1.0
    bench_r = bench_equity.pct_change() if bench_equity is not None else None
    pos = [index.get_loc(t) for t in dates]
    out = []
    for k, p in enumerate(pos):
        t = index[p]
        w = weights.iloc[p]
        window = returns.iloc[max(1, p - lookback + 1): p + 1]
        # a fresh C-ordered copy: BLAS sums depend on the memory layout of the frame it came from - with it, the value at t
        # is the same bit for bit whatever happened to the rows after t
        window = pd.DataFrame(np.ascontiguousarray(window.to_numpy(dtype=float)), index=window.index, columns=window.columns)
        point: dict = {"date": t.isoformat(), "window_bars": len(window), "predicted": None}
        held_now = list(w.index[w.abs() > 1e-12])
        bad = sorted(s for s in held_now if s in (excluded or {}))
        flagged = {}
        if marked is not None and not bad:
            win = marked.reindex(index=window.index, columns=held_now).fillna(False)
            flagged = {s_: win.index[win[s_].to_numpy(dtype=bool)] for s_ in held_now if bool(win[s_].any())}
        if bad:
            ante = {"status": "DATA NOT AVAILABLE",
                    "reason": "retornos não reconstituíveis com o que o run gravou: "
                              + "; ".join(f"{s_} ({(excluded or {})[s_]})" for s_ in bad)}
        elif flagged:
            ante = {"status": "DATA NOT AVAILABLE",
                    "reason": "a janela tem barra(s) com fluxo que o run não grava por barra (proventos pagos em caixa, cupom, "
                              "resgate ou fração paga em dinheiro), então o preço gravado não é retorno total ali: "
                              + "; ".join(f"{s_} em {', '.join(str(d.date()) for d in ds[:3])}{' ...' if len(ds) > 3 else ''}"
                                          for s_, ds in sorted(flagged.items()))}
        elif len(window):
            ante = ex_ante(w, window, cov, confidence, ppy)
        else:
            ante = {"status": "DATA NOT AVAILABLE", "reason": "no stored return before this date"}
        if ante.get("status") == "ok" and len(window) < lookback:
            ante = {"status": "DATA NOT AVAILABLE",
                    "reason": f"only {len(window)} stored return bars up to {t.date()} for a {lookback}-bar window"}
        point["status"] = ante.get("status")
        point["reason"] = ante.get("reason")
        if ante.get("status") == "ok":
            pred = {"volatility": _f(ante["volatility"]), "var_parametric": _f(ante["var_parametric"]),
                    "var_historical": _f(ante["var_historical"]), "es_historical": _f(ante["es_historical"]),
                    "cash_weight": _f(ante["cash_weight"]),
                    "assets": [{"symbol": a["symbol"], "weight": _f(a["weight"]), "volatility": _f(a["volatility"]),
                                "ctr": _f(a["ctr"]), "risk_share": _f(a["risk_share"])} for a in ante["assets"]]}
            if bench_r is None:
                pred.update(beta=None, tracking_error=None, benchmark_reason="this backtest has no benchmark")
            else:
                pred.update(_benchmark(w, window, bench_r.iloc[max(1, p - lookback + 1): p + 1], cov, ppy))
            point["predicted"] = pred
        nxt = pos[k + 1] if k + 1 < len(pos) else len(index) - 1
        seg = port.iloc[p + 1: nxt + 1]
        point["realized"] = _realized(seg, bench_r.iloc[p + 1: nxt + 1] if bench_r is not None else None, ppy)
        out.append(point)
    return out


__all__ = ["asset_returns", "forecast_dates", "series", "unexplained_bars", "ESTIMATOR", "PRICE_SOURCE", "NOTE"]
