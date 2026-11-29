"""Liquidity and capacity (B4.2c, P4; execution rules rules_v11 ``participation_cap = adv_participation_v1``). Pure: pandas /
NumPy in, arrays and dicts out; the runner gathers the inputs, the engine applies the cap (``backtest.engine`` step 2).

ADV - the volume measure KNOWN at a decision
--------------------------------------------
ADV_j(t) = the mean, over the last ``lookback`` bars OF THE LISTING up to and including the decision bar t, of its financial
volume close-as-traded x volume x FX to the portfolio currency (the per-bar value of the universe criterion ``adv``; price x
volume is invariant to the provider's split adjustment). On a decision bar where the listing has no bar, the value at its last
bar before t (a stale bar is the last information known). UNKNOWN (NaN) when fewer than ``lookback`` bars of the listing are
loaded up to t, or when any bar of the window has an unknown volume: volume missing (NaN), a close-only bar, a backfilled span,
a session complemented from a secondary source (another basis, B4.2c audit L3), spliced history before its cut - never a zero,
never another basis. A recorded zero volume on a real bar is "no trade" and counts in the mean, EXCEPT when EVERY bar of the window
records zero (B4.2c audit H1): a window of zeros cannot tell "nothing traded" from "the source records no volume" (many sources
store 0 for not recorded), so its ADV is UNKNOWN too - the order is neither capped nor measured and is reported
(``orders_unmeasured_zero_volume``). A listing whose source never records volume is therefore never silently capped to zero.

Look-ahead: an order is decided at the close of t from bars <= t and executes at t+1; ``adv_at`` reads only the window of bars
<= t and eligibility (``exemption``) reads no bar at all, so the treatment of an order decided at t (capped or not, measured or not,
its limit) is identical whatever happens after t (truncation / corruption tests, tests/unit/test_liquidity_capacity.py and
tests/integration/test_capacity_runs.py). The volume of the execution bar is never used - it is not known when the order is sent.
The window is the listing's LOADED bars (the run's own warm-up, never extended by ``liquidity``, B4.2c audit M1): a decision whose
window is not covered is unmeasured and uncapped (reported).

Eligibility (``exemption``, static instrument facts only): asset class equity / etf / fund (the listing's registered class, recorded
in the run's dataset identity when ``liquidity`` is set) and not a future. Futures (contracts; a continuous series splices several
contracts' volumes), fixed income and synthetic rate assets (no traded volume), FX, crypto (provider volume units differ: base units
on one source, quote currency on another), indices, commodities and other classes are EXEMPT: never capped, never measured,
reported with the reason - no volume is ever invented. Daily bars only: on any other frequency nothing is measured (the engine has
no ADV) and the capacity is "not recorded" (B4.2c audit M2).

Cap and remainder (engine): |quantity| x fill x multiplier <= max_participation x ADV(t), whole shares truncated toward zero; after
the slippage-side rule, before the cash cut; forced liquidations are not capped. The unfilled remainder is DROPPED and reported
(no order book, no carry-over queue): the engine orders the symbol again only through its usual decisions.

Lot size: the platform has no lot / quantity-step data; none is invented (whole shares as today).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

RULE = "adv_participation_v1"
DEFAULT_ADV_LOOKBACK = 20            # bars, when the run has no ``liquidity`` (measurement only)
CAPACITY_WARNING_THRESHOLD = 0.10    # capacity_exceeded: a run without a cap trading above 10% of ADV in one order
ELIGIBLE_CLASSES = frozenset({"equity", "etf", "fund"})
CAPACITY_EXCEEDED_CODE = "capacity_exceeded"
CAPPED_CODE = "participation_capped"
EXEMPT_CODE = "participation_cap_exempt"
CAPACITY_WARNING_CODES = (CAPACITY_EXCEEDED_CODE, CAPPED_CODE, EXEMPT_CODE)
ADV_DEFINITION = ("ADV = média, nos últimos {L} pregões do próprio ativo até a barra de decisão (inclusive), do volume financeiro "
                  "(fechamento negociado x volume, na moeda da carteira); o volume da barra de execução nunca é usado. "
                  "Participação de uma ordem = valor executado / ADV da decisão.")
EXEMPT_REASONS = {
    "futures": "Futuro: volume em contratos (uma série contínua emenda contratos) - participação não avaliada.",
    "asset_class": "Classe de ativo sem volume negociado comparável (renda fixa, sintético, câmbio, cripto, índice, outros) - "
                   "participação não avaliada.",
}
FREQUENCY = "1d"                     # participation is defined on daily bars only
ELIGIBILITY_KEY = "liquidity:eligibility"   # audit M3: frame of the run (dataset_hash) + snapshot reference, only with liquidity


def financial_volume(close_traded: pd.Series, volume: pd.Series, fx: pd.Series | None = None,
                     unknown: pd.Series | None = None) -> pd.Series:
    """Per bar of the listing (its own index): close as traded x volume x FX to the portfolio currency. NaN where the volume is
    missing or ``unknown`` (bool mask on the same index) is True."""
    v = close_traded.astype(float) * volume.astype(float)
    if fx is not None:
        v = v * fx.reindex(v.index).astype(float)
    if unknown is not None:
        v = v.where(~unknown.reindex(v.index, fill_value=False).astype(bool))
    return v


def adv_window(fin_vol: pd.Series, lookback: int, decisions: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """(ADV, zero window) known at each decision instant, from the window of the listing's last ``lookback`` bars at its last bar
    <= t: the mean when every bar of the window is known and at least one is positive; NaN otherwise. ``zero window`` = True where
    every bar of the window is known and zero (that ADV is NaN: unknown, see the module notes). NaN / False before ``lookback``
    bars, when the window holds an unknown bar, and before the listing's first bar."""
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    s = fin_vol.sort_index()
    roll = s.rolling(lookback, min_periods=lookback)
    mean = roll.mean().to_numpy(dtype=float)
    top = roll.max().to_numpy(dtype=float)
    zero = np.isfinite(mean) & (top == 0.0)
    mean = np.where(zero, np.nan, mean)
    pos = s.index.searchsorted(decisions, side="right") - 1
    out, zw = np.full(len(decisions), np.nan), np.zeros(len(decisions), dtype=bool)
    ok = pos >= 0
    out[ok], zw[ok] = mean[pos[ok]], zero[pos[ok]]
    return out, zw


def adv_at(fin_vol: pd.Series, lookback: int, decisions: pd.DatetimeIndex) -> np.ndarray:
    """ADV known at each decision instant (``adv_window``, the zero-window flag dropped)."""
    return adv_window(fin_vol, lookback, decisions)[0]


def exemption(asset_class: str | None, margined: bool) -> str | None:
    """Why the cap cannot be evaluated for an asset (a key of ``EXEMPT_REASONS``), or None when it can. Static instrument facts
    only - never a bar (B4.2c audit H1: deciding it from the loaded volume read bars after the decision)."""
    if margined:
        return "futures"
    if (asset_class or "").lower() not in ELIGIBLE_CLASSES:
        return "asset_class"
    return None


def _f(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def capacity_record(records: list[dict], symbols: list[str], index: pd.DatetimeIndex, exempt: dict[str, str],
                    lookback: int, max_participation: float | None, side_undefined: int,
                    threshold: float = CAPACITY_WARNING_THRESHOLD, zero_window: np.ndarray | None = None) -> dict:
    """``data_snapshot.capacity`` of a rules_v11 run from the engine's per-order records (``EngineResult.liquidity``).
    ``zero_window``: T x N, the decision's window recorded only zeros (``adv_window``). An ORDER is a record that executed or was
    capped (to zero included); a buy the cash cut reduced to zero without a cap is no order and is not counted (audit L1)."""
    per: dict[str, dict] = {s: {"symbol": s, "status": "exempt" if s in exempt else "measured",
                                "reason": exempt.get(s), "reason_text": EXEMPT_REASONS.get(exempt.get(s)) if s in exempt else None,
                                "orders_measured": 0, "orders_unmeasured": 0, "orders_unmeasured_zero_volume": 0,
                                "orders_exempt": 0, "orders_capped": 0, "notional_intended": 0.0, "notional_not_executed": 0.0, "max_participation": None}
                            for s in symbols}
    worst = None
    totals = {"orders_measured": 0, "orders_unmeasured": 0, "orders_unmeasured_zero_volume": 0, "orders_exempt": 0,
              "orders_capped": 0, "orders_dropped_by_cap": 0}
    intended_sum = not_exec_sum = 0.0
    for r in records:
        if r["executed_qty"] <= 0.0 and not r["capped"]:
            continue                          # cut to zero by the cash cut, not by the cap: no order was stored
        sym = symbols[r["j"]]
        a = per[sym]
        if sym in exempt:
            a["orders_exempt"] += 1
            totals["orders_exempt"] += 1
            continue
        adv = _f(r["adv"])
        if adv is None:
            a["orders_unmeasured"] += 1
            totals["orders_unmeasured"] += 1
            if zero_window is not None and bool(zero_window[r["decided"], r["j"]]):
                a["orders_unmeasured_zero_volume"] += 1
                totals["orders_unmeasured_zero_volume"] += 1
            continue
        unit = r["fill"] * r["mult"]
        intended = r["intended_qty"] * unit
        executed = r["executed_qty"] * unit
        # what the CAP removed (a later cash cut of a buy is not capacity): intended - capped quantity, at the fill price
        not_exec = (r["intended_qty"] - min(r["intended_qty"], r["capped_qty"])) * unit if r["capped"] else 0.0
        a["orders_measured"] += 1
        totals["orders_measured"] += 1
        a["notional_intended"] += intended
        intended_sum += intended
        if r["capped"]:
            a["orders_capped"] += 1
            totals["orders_capped"] += 1
            a["notional_not_executed"] += not_exec
            not_exec_sum += not_exec
            if r["capped_qty"] <= 1e-12:
                totals["orders_dropped_by_cap"] += 1
        part = executed / adv if adv > 0 else (math.inf if executed > 0 else 0.0)
        if a["max_participation"] is None or part > a["max_participation"]:
            a["max_participation"] = part
        if worst is None or part > worst[0]:
            worst = (part, sym, r["decided"], r["i"])
    traded = [x for x in per.values() if x["orders_measured"] + x["orders_unmeasured"] + x["orders_exempt"] > 0]  # a universe
    assets = sorted(traded, key=lambda x: (-x["notional_not_executed"],                                       # lists only these
                                                 -x["max_participation"] if x["max_participation"] is not None else 1.0,
                                                 x["symbol"]))
    for x in assets:
        if x["max_participation"] is not None and not math.isfinite(x["max_participation"]):
            x["max_participation"] = None      # executed against a zero ADV: JSON has no infinity (stated in the warning)
    return {
        "rule": RULE, "slippage_side": "sized_side_v1", "adv_lookback": int(lookback),
        "adv_definition": ADV_DEFINITION.format(L=int(lookback)),
        "max_participation": max_participation, "warning_threshold": threshold, **totals,
        "notional_intended": intended_sum, "notional_not_executed": not_exec_sum,
        "share_not_executed": not_exec_sum / intended_sum if intended_sum > 0 else None,
        "max_participation_observed": None if worst is None else {
            "value": worst[0] if math.isfinite(worst[0]) else None, "symbol": worst[1],
            "decision_date": index[worst[2]].isoformat(), "execution_date": index[worst[3]].isoformat()},
        "orders_side_undefined": int(side_undefined),
        "assets": assets,
    }


NOT_RECORDED_REASON = ("Este backtest não gravou a capacidade (regras de execução anteriores a rules_v11, motor anterior a 0.17.0). "
                       "Ela não é reconstruída com o volume armazenado hoje: o volume que o run leu, a janela de aquecimento e as "
                       "isenções daquele run não foram gravados, então a reconstrução não seria exatamente reprodutível.")
NOT_DAILY_REASON = ("A participação no volume só é definida em barras diárias (1d); este backtest usa barras {freq}, então a "
                    "capacidade não foi medida.")


def capacity_report(backtest_id: str, data_snapshot: dict | None, warnings: list | None, engine_version: str | None,
                    frequency: str | None = None) -> dict:
    """``GET /backtests/{id}/capacity``: the recorded ``data_snapshot.capacity`` (rules_v11 daily runs) or "not_recorded" with
    ``reason_code`` ``rules_before_v11`` (never rebuilt from today's stored volume) / ``not_daily`` (participation is defined on
    daily bars only)."""
    snap = data_snapshot or {}
    rules = (snap.get("execution_rules") or {}).get("version") or "rules_v0"
    cap = snap.get("capacity")
    recorded = isinstance(cap, dict)
    code = None if recorded else ("not_daily" if (snap.get("execution_rules") or {}).get("participation_cap")
                                  and frequency not in (None, FREQUENCY) else "rules_before_v11")
    reason = None if recorded else (NOT_DAILY_REASON.format(freq=frequency) if code == "not_daily" else NOT_RECORDED_REASON)
    return {"backtest_id": backtest_id, "status": "recorded" if recorded else "not_recorded", "reason_code": code,
            "reason": reason, "execution_rules": rules, "engine_version": engine_version,
            "capacity": cap if recorded else None,
            "warnings": [w for w in (warnings or []) if isinstance(w, dict) and w.get("code") in CAPACITY_WARNING_CODES]}


def capacity_warnings(cap: dict) -> list[dict]:
    """The run's capacity warnings ({level, code, message}) from its ``capacity`` record."""
    out: list[dict] = []
    worst = cap.get("max_participation_observed")
    limit = cap.get("max_participation")
    thr = cap.get("warning_threshold", CAPACITY_WARNING_THRESHOLD)
    if limit is None and worst is not None and (worst["value"] is None or worst["value"] > thr):
        share = "an ADV of zero" if worst["value"] is None else f"{worst['value']:.1%} of its ADV"
        out.append({"level": "warning", "code": CAPACITY_EXCEEDED_CODE, "message": (
            f"Capacity: one order traded {share} ({worst['symbol']}, decided {worst['decision_date'][:10]}, executed "
            f"{worst['execution_date'][:10]}), above {thr:.0%} of the average daily financial volume over "
            f"{cap['adv_lookback']} bars, and no participation cap is set (liquidity.max_participation). The fills assume that "
            "volume was available at the reference price.")})
    if limit is not None and cap.get("orders_capped"):
        share = cap.get("share_not_executed") or 0.0
        dropped = cap.get("orders_dropped_by_cap") or 0
        zero = f" ({dropped} reduced to zero)" if dropped else ""
        out.append({"level": "info", "code": CAPPED_CODE, "message": (
            f"Participation cap {limit:.1%} of ADV ({cap['adv_lookback']} bars) bound {cap['orders_capped']} order(s){zero}: "
            f"{share:.2%} of the intended notional of the measured orders was not executed (dropped; the next rebalance "
            "re-targets).")})
    if limit is not None:
        exempt = [a for a in cap.get("assets", []) if a["status"] == "exempt"]
        unmeasured = cap.get("orders_unmeasured", 0)
        if exempt or unmeasured:
            parts = []
            if exempt:
                parts.append("exempt (never capped): " + ", ".join(f"{a['symbol']} ({a['reason']})" for a in exempt[:10])
                             + (" ..." if len(exempt) > 10 else ""))
            if unmeasured:
                names = [a["symbol"] for a in cap.get("assets", []) if a.get("orders_unmeasured")]
                zeros = cap.get("orders_unmeasured_zero_volume", 0)
                why = f"; {zeros} of them on a window recording only zero volume" if zeros else ""
                parts.append(f"{unmeasured} order(s) not capped because the ADV was unknown at the decision (window not "
                             f"covered or volume unknown{why}): {', '.join(names[:10])}{' ...' if len(names) > 10 else ''}")
            out.append({"level": "warning", "code": EXEMPT_CODE, "message": (
                "Participation cap not evaluated - " + "; ".join(parts) + ". Volume is never invented.")})
    return out
