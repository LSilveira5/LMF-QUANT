"""Return attribution of a STORED backtest by group (B4.2b P6): per-bar contributions reconstructed from what the run stored,
group sums with the point-in-time labels, Carino linking, and the Brinson-Fachler decomposition (pure: pandas / NumPy in,
dicts out; the database reads are in ``services.portfolio_risk``).

Bar contributions (bars 1..T-1: the periods of the run's returns, as ``risk.attribution.contribution_returns``)
------------------------------------------------------------------------------------------------------------------
    c_j,t     = (MV_j,t - MV_j,t-1 - flow_j,t) / equity_t-1
    costs_t   = -(sum of commission + signed slippage of the orders executed at t) / equity_t-1
    other_t   = r_t - sum_j c_j,t - costs_t,      r_t = equity_t / equity_t-1 - 1   (equity_-1 = initial capital)

MV = the stored market value (weight x equity: market value, futures by notional), flow = signed quantity x reference price x
multiplier of the stored orders (roll legs included: their two legs carry the switch from the old contract's close to the new
one's, so the notional jump of a roll is not P&L). This IS the engine's per-asset P&L at reference prices (``backtest.engine``,
"Attribution") for every asset whose P&L has no input the run does not store per bar: price moves and trades of stocks / ETFs /
funds / crypto (converted to the portfolio currency or not), shorts (the borrow fee is carry), stock dividends applied to the
quantity, futures in the portfolio currency with their rolls. It is NOT for (audit MEDIUM-2): a future in ANOTHER currency (the
engine settles its daily P&L in the contract currency at each day's fixing; the stored notional is converted, so its change also
carries FX on the whole notional), income paid in cash (cash_income dividends, bond coupons), redemption proceeds, cash in lieu.
``separability`` keeps those assets out of the groups (no wrong number is shown): their P&L stays in ``other`` with the reason,
and the attribution says it is partial. costs = the engine's trading costs exactly (commission + signed slippage). ``other`` = cash
carry (interest, financing, borrow fee) + the non-separable assets' P&L + what the run does not store per bar: the components
always add up to r_t exactly. ``reconcile`` compares the separable assets with the run's own per-asset totals (risk report
ex-post) and ``other`` with the stored carry + the stored totals of the non-separable assets.

Linking (Carino 1999): k_t = ln(1 + r_t) / r_t (1 when r_t = 0), k = ln(1 + R) / R (1 when R = 0), R = prod(1 + r_t) - 1;
linked_x = sum_t x_t k_t / k. Since sum over components of x_t = r_t, sum of the linked values = sum_t ln(1 + r_t) / k = R exactly.
Undefined when some r_t <= -1 (ruin): then ``linked`` is null with the reason.

Brinson-Fachler per bar (groups g, portfolio weights w_g at the previous close and contributions C_g; benchmark b_g, D_g):
    R_g = C_g / w_g,  B_g = D_g / b_g,  B = sum_g D_g
    allocation_g = (w_g - b_g)(B_g - B),  selection_g = b_g (R_g - B_g),  interaction_g = (w_g - b_g)(R_g - B_g)
conventions: b_g = 0 -> B_g := B; w_g = 0 -> R_g := B_g; a contribution earned without a weight at the previous close
(bought and sold inside the bar) goes to ``residual``. With sum_g w_g = sum_g b_g = 1 (cash included as a group):
sum_g (A + S + I) + residual = R - B exactly. Linked over bars with Carino's active factor
k_t = (ln(1+R_t) - ln(1+B_t)) / (R_t - B_t) (1/(1+R_t) when equal), k likewise on the totals.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import pandas as pd

UNKNOWN = "unknown"
LINKING = ("Carino: k_t = ln(1+r_t)/r_t (1 quando r_t = 0), k = ln(1+R)/R; encadeado = soma_t c_t x k_t / k. Os valores "
           "encadeados de todos os componentes somam exatamente o retorno composto R; 'arithmetic' = soma_t c_t (somam a soma dos "
           "retornos das barras).")
TOLERANCE = "abs(diff) <= 1e-9 x max(1, |stored|)"
LINKING_UNDEFINED = ("há barra com retorno indefinido ou de -100% ou pior (ruína: patrimônio anterior <= 0): o encadeamento "
                     "logarítmico não é definido, os valores encadeados ficam vazios")


def _f(v) -> float | None:
    if v is None:
        return None
    v = float(v)
    if not math.isfinite(v):
        return None
    return 0.0 if v == 0 else v


def bar_contributions(mv: pd.DataFrame, flows: pd.DataFrame, costs: pd.Series, equity: pd.Series,
                      initial_capital: float) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """(c: T-1 x N, costs_c, other_c, r) over bars 1..T-1 (module notes). ``mv`` / ``flows``: T x N on the run's index."""
    prev_eq = equity.shift(1)
    prev_eq.iloc[0] = initial_capital
    prev_eq = prev_eq.where(prev_eq > 0)          # ruin (previous equity <= 0): the bar's returns are undefined (NaN -> null)
    mv_prev = mv.shift(1).fillna(0.0)
    c = (mv - mv_prev - flows.reindex_like(mv).fillna(0.0)).div(prev_eq, axis=0)
    r = equity / prev_eq - 1.0
    cc = -costs.reindex(equity.index).fillna(0.0) / prev_eq
    other = r - c.sum(axis=1) - cc
    return c.iloc[1:], cc.iloc[1:], other.iloc[1:], r.iloc[1:]


def carino(r: np.ndarray) -> tuple[np.ndarray, float] | None:
    """(k_t, k) or None when some r_t <= -1 or is undefined (ruin)."""
    r = np.asarray(r, dtype=float)
    if len(r) == 0 or not np.isfinite(r).all() or (r <= -1).any():
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        kt = np.where(r == 0, 1.0, np.log1p(r) / np.where(r == 0, 1.0, r))
    big = float(np.expm1(np.log1p(r).sum()))
    k = 1.0 if big == 0 else math.log1p(big) / big
    return kt, k


def link(parts: dict[str, np.ndarray], r: np.ndarray) -> dict[str, float | None]:
    f = carino(r)
    if f is None:
        return {k: None for k in parts}
    kt, k = f
    return {name: float((np.asarray(x, dtype=float) * kt).sum() / k) for name, x in parts.items()}


def group_series(c: pd.DataFrame, labels: pd.DataFrame) -> dict[str, np.ndarray]:
    """{group: bar contributions} with the label of each asset at each bar (NaN label = ``unknown``)."""
    lab = labels.reindex(index=c.index, columns=c.columns)
    vals = c.to_numpy(dtype=float)
    keys = np.vectorize(lambda v: v if isinstance(v, str) else UNKNOWN, otypes=[object])(lab.to_numpy(dtype=object)) \
        if lab.size else np.empty(lab.shape, dtype=object)
    out: dict[str, np.ndarray] = {}
    for g in sorted(set(keys.ravel())):
        out[g] = np.where(keys == g, vals, 0.0).sum(axis=1)
    return out


def group_members(c: pd.DataFrame, labels: pd.DataFrame, held: pd.DataFrame) -> dict[str, list[str]]:
    lab = labels.reindex(index=c.index, columns=c.columns)
    h = held.reindex(index=c.index, columns=c.columns).fillna(False).to_numpy(dtype=bool) | (c.to_numpy() != 0)
    out: dict[str, set] = {}
    for j, s in enumerate(c.columns):
        for i in np.flatnonzero(h[:, j]):
            v = lab.iat[i, j]
            out.setdefault(v if isinstance(v, str) else UNKNOWN, set()).add(s)
    return {k: sorted(v) for k, v in out.items()}


def _order(groups: Iterable[dict]) -> list[dict]:
    known = [g for g in groups if g["key"] != UNKNOWN]
    known.sort(key=lambda g: (-(abs(g["linked"]) if g["linked"] is not None else abs(g["arithmetic"] or 0.0)), g["key"]))
    return known + [g for g in groups if g["key"] == UNKNOWN]


def period_label(ts: pd.Timestamp, period: str) -> str:
    d = ts.tz_convert("UTC") if ts.tz is not None else ts
    if period == "M":
        return f"{d.year:04d}-{d.month:02d}"
    if period == "Q":
        return f"{d.year:04d}-Q{(d.month - 1) // 3 + 1}"
    return f"{d.year:04d}"


def attribution(c: pd.DataFrame, cc: pd.Series, other: pd.Series, r: pd.Series, labels: pd.DataFrame, held: pd.DataFrame,
                period: str) -> dict:
    """``total`` + ``periods`` blocks of ``GET /backtests/{id}/attribution`` (module notes)."""
    members = group_members(c, labels, held)
    gs = {k: v for k, v in group_series(c, labels).items() if k in members or np.any(v != 0)}
    rr = r.to_numpy(dtype=float)
    parts = {**{f"g:{k}": v for k, v in gs.items()}, "costs": cc.to_numpy(dtype=float), "other": other.to_numpy(dtype=float)}
    linked = link(parts, rr)
    big = float(np.prod(1.0 + rr) - 1.0) if len(rr) else 0.0
    groups = _order([{"key": k, "linked": _f(linked[f"g:{k}"]), "arithmetic": _f(v.sum()), "symbols": members.get(k, [])}
                     for k, v in gs.items()])
    sum_linked = None if any(v is None for v in linked.values()) else math.fsum(linked.values())
    total = {"start": c.index[0].isoformat() if len(c) else None, "end": c.index[-1].isoformat() if len(c) else None,
             "portfolio_return": _f(big), "sum_of_returns": _f(rr.sum()),
             "groups": groups,
             "costs": {"linked": _f(linked["costs"]), "arithmetic": _f(cc.sum())},
             "other": {"linked": _f(linked["other"]), "arithmetic": _f(other.sum())},
             "check": {"sum_linked": _f(sum_linked), "difference": _f(None if sum_linked is None else sum_linked - big),
                       "sum_arithmetic": _f(math.fsum(float(v.sum()) for v in parts.values())),
                       "linking_reason": None if sum_linked is not None else LINKING_UNDEFINED}}
    periods = []
    labels_p = np.array([period_label(t, period) for t in c.index])
    for lab in dict.fromkeys(labels_p):
        m = labels_p == lab
        sub = {k: v[m] for k, v in parts.items()}
        lk = link(sub, rr[m])
        periods.append({"label": lab, "start": c.index[m][0].isoformat(), "end": c.index[m][-1].isoformat(),
                        "portfolio_return": _f(np.prod(1.0 + rr[m]) - 1.0),
                        "groups": {k[2:]: _f(v) for k, v in lk.items() if k.startswith("g:")},
                        "costs": _f(lk["costs"]), "other": _f(lk["other"])})
    return {"total": total, "periods": periods}


def stored_totals(risk_full: dict | None) -> dict[str, float] | None:
    """{component: return_contribution} of the run's stored risk report (ex-post), None when the run stored none."""
    rows = ((risk_full or {}).get("ex_post") or {}).get("contributions")
    if not rows:
        return None
    return {str(r["component"]): float(r["return_contribution"]) for r in rows
            if isinstance(r, dict) and r.get("component") is not None and r.get("return_contribution") is not None}


def _same(mine: float, theirs: float) -> bool:
    return math.isfinite(mine) and abs(mine - theirs) <= 1e-9 * max(1.0, abs(theirs))


def separability(c: pd.DataFrame, totals: dict[str, float] | None, foreign_futures: dict[str, str],
                 unstored_inputs: bool) -> dict[str, str | None]:
    """{symbol: None (separable) | pt-BR reason}. An asset's bar contributions are shown only when they are the engine's per-asset
    P&L: (1) never a future in another currency (its daily P&L is settled in the contract currency at each day's fixing, which
    the run does not store per bar); (2) the sum of its reconstructed contributions must equal the run's own stored per-asset
    total (risk report ex-post) - it differs exactly by what the run does not store per bar (income paid in cash, coupons,
    redemption proceeds, cash in lieu); (3) without stored totals, only when the run recorded none of those inputs."""
    out: dict[str, str | None] = {}
    for s in c.columns:
        if s in foreign_futures:
            out[s] = foreign_futures[s]
        elif totals is not None and s in totals:
            mine = float(c[s].sum())
            out[s] = None if _same(mine, totals[s]) else (
                "o P&L deste ativo gravado pelo run inclui valores que o run não grava por barra (proventos pagos em caixa, "
                "cupons, resgate ou fração paga em dinheiro): a contribuição barra a barra não é separável")
        elif totals is not None and not (c[s].abs() > 0).any():
            out[s] = None                      # never held: nothing to separate
        elif totals is None and not unstored_inputs:
            out[s] = None
        else:
            out[s] = ("o run não gravou o P&L por ativo (relatório de risco) para conferir a reconstrução e registrou entradas que "
                      "não grava por barra (proventos em caixa, resgates): a contribuição não é separável")
    return out


def reconcile(c: pd.DataFrame, cc: pd.Series, other: pd.Series, risk_full: dict | None,
              non_separable: dict[str, str] | None = None) -> dict:
    """Per asset (and carry / costs): sum of the reconstructed contributions vs the run's stored ex-post totals."""
    rows = {}
    stored = {}
    for row in ((risk_full or {}).get("ex_post") or {}).get("contributions") or []:
        if isinstance(row, dict) and row.get("component") is not None:
            stored[str(row["component"])] = row.get("return_contribution")

    def one(mine: float, theirs) -> dict:
        if theirs is None:
            return {"reconstructed": _f(mine), "stored": None, "difference": None, "status": "not_recorded"}
        d = mine - float(theirs)
        ok = abs(d) <= 1e-9 * max(1.0, abs(float(theirs)))
        return {"reconstructed": _f(mine), "stored": _f(theirs), "difference": _f(d), "status": "ok" if ok else "different"}

    ns = non_separable or {}
    for s in c.columns:
        if s in ns:                            # no reconstructed number is shown for it (it would be wrong)
            rows[s] = {"reconstructed": None, "stored": _f(stored.get(s)), "difference": None, "status": "not_separable"}
        else:
            rows[s] = one(float(c[s].sum()), stored.get(s))
    # 'other' = carry + the non-separable assets' P&L: it reconciles with the stored carry + their stored totals
    expected = stored.get("cash_carry")
    if expected is not None and ns:
        missing = [s for s in ns if stored.get(s) is None]
        expected = None if missing else float(expected) + math.fsum(float(stored[s]) for s in ns)
    carry = one(float(other.sum()), expected)
    costs = one(float(cc.sum()), stored.get("trading_costs"))
    statuses = [v["status"] for v in [*rows.values(), carry, costs] if v["status"] in ("ok", "different")]
    return {"tolerance": TOLERANCE, "assets": rows, "other": carry, "costs": costs,
            "ok": (all(s == "ok" for s in statuses) if statuses else None)}


# --- Brinson-Fachler ------------------------------------------------------------------------------------------------------


def brinson_bar(wp: dict[str, float], cp: dict[str, float], wb: dict[str, float], cb: dict[str, float]) -> dict:
    """One bar (module notes). Weights and contributions per group; cash is a group like any other."""
    keys = sorted(set(wp) | set(cp) | set(wb) | set(cb))
    R = math.fsum(cp.values())
    B = math.fsum(cb.values())
    out, residual = {}, 0.0
    for g in keys:
        w, b = wp.get(g, 0.0), wb.get(g, 0.0)
        C, D = cp.get(g, 0.0), cb.get(g, 0.0)
        Bg = D / b if b != 0 else B
        if b == 0:
            residual -= D
        Rg = C / w if w != 0 else Bg
        if w == 0:
            residual += C
        out[g] = {"allocation": (w - b) * (Bg - B), "selection": b * (Rg - Bg), "interaction": (w - b) * (Rg - Bg)}
    return {"groups": out, "residual": residual, "portfolio_return": R, "benchmark_return": B}


def _active_k(r: float, b: float) -> float:
    if r <= -1 or b <= -1:
        raise ValueError("return <= -100%")
    if abs(r - b) < 1e-15:
        return 1.0 / (1.0 + r)
    return (math.log1p(r) - math.log1p(b)) / (r - b)


def brinson_linked(bars: list[dict]) -> dict:
    """Carino-linked Brinson over bars (each = ``brinson_bar`` output): sum of every linked effect + residual = R - B."""
    R = float(np.prod([1.0 + x["portfolio_return"] for x in bars]) - 1.0)
    B = float(np.prod([1.0 + x["benchmark_return"] for x in bars]) - 1.0)
    k = _active_k(R, B)
    tot: dict[str, dict[str, float]] = {}
    residual = 0.0
    for x in bars:
        kt = _active_k(x["portfolio_return"], x["benchmark_return"]) / k
        residual += x["residual"] * kt
        for g, e in x["groups"].items():
            t = tot.setdefault(g, {"allocation": 0.0, "selection": 0.0, "interaction": 0.0})
            for name in t:
                t[name] += e[name] * kt
    return {"portfolio_return": R, "benchmark_return": B, "active": R - B,
            "groups": [{"key": g, **v} for g, v in sorted(tot.items())], "residual": residual}


__all__ = ["bar_contributions", "carino", "link", "group_series", "attribution", "reconcile", "separability", "stored_totals",
           "brinson_bar", "brinson_linked",
           "period_label", "UNKNOWN", "LINKING", "TOLERANCE"]
