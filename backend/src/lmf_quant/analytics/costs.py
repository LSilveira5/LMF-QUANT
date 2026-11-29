"""Costs and turnover detail of a stored backtest (B4.2a, P2). Pure: pandas in, dicts out; nothing is recomputed.

What the engine records (``backtest.engine.run_engine``) and therefore what can be detailed:

* every executed order (``backtest_orders``, in engine order = ``id`` order): ``commission`` (rate x notional + fixed fee) and
  ``slippage_cost`` (|quantity| x reference price x slippage x multiplier). A futures ROLL is two legs (``side`` "sell
  (roll_out)" / "buy (roll_in)") that each carry half of the roll cost as ``commission`` (commission AND slippage of both legs,
  recorded together) and 0 slippage: here it is the kind ``roll`` - never split again with today's settings;
* per bar: ``trading_costs`` (what reduced equity; not stored per bar) = the bar's orders' commission + EFFECTIVE slippage
  signed quantity x (fill - reference) x multiplier (multiplier from ``data_snapshot.futures``, 1 otherwise), rebuilt exactly from
  the stored fields; ``turnover`` (traded notional / previous equity, stored), ``equity`` (stored). The RECORDED ``slippage_cost``
  (|quantity| x reference x slippage x multiplier) equals the effective one except on an order filled on the favourable side of
  its reference: the engine picks the slippage side from the reference price and the quantity from the slipped price, and when
  their signs differ (a tiny order next to the target) equity gains the slippage while the record counts it as paid. Both are
  served (``totals`` = recorded kinds, reconciled with the stored totals; ``effective`` = equity impact, the basis of the drag);
* totals only (``data_snapshot.carry``): interest received on cash, financing paid on negative cash, borrow fees of shorts;
* a TAX ESTIMATE next to the pre-tax curve (``data_snapshot.tax``; never deducted from equity);
* no FX cost: conversions use the fixing, no spread is modelled or recorded.

Reconciliation with the run's stored totals (``strategy/full`` metrics written by ``analytics.performance.build_report`` from
the same orders): commission + roll = ``total_commission``, slippage = ``total_slippage``, orders = ``number_of_orders``.
Floating tolerance: |difference| <= 1e-9 x max(1, |recorded|) (the parts are summed separately, so the last bits may differ).

Cost drag (definition served with the payload): sum over the bars of (effective) trading_costs_t / equity_{t-1} (equity_{-1} = initial
capital) - the arithmetic return lost to the recorded trading costs; it equals minus the ``trading_costs`` return contribution
of the stored risk report (``risk.attribution.ex_post``), which is served as a cross-check. It is an ACCOUNTING decomposition:
without costs the cash, hence the size of every later order (target value = weight x equity), would differ, so no exact cheap
counterfactual exists and none is claimed.
"""

from __future__ import annotations

import math

import pandas as pd

TOLERANCE_TEXT = "abs(diff) <= 1e-9 x max(1, |recorded|)"
DRAG_DEFINITION = ("Cost drag = soma, em cada barra, dos custos de negociação que reduziram o patrimônio (comissão + slippage "
                   "efetivo + rolagem) divididos pelo patrimônio do fechamento anterior: a perda de retorno aritmético atribuída "
                   "aos custos.")
EFFECTIVE_NOTE = ("Slippage efetivo = quantidade com sinal x (preço executado - preço de referência) x multiplicador, o que a "
                  "execução custou ao patrimônio. Difere do slippage registrado (|quantidade| x referência x taxa) só nas ordens "
                  "executadas do lado favorável da referência: o motor escolhe o lado do slippage pelo preço de referência e a "
                  "quantidade pelo preço com slippage; quando os sinais divergem (ordem muito pequena perto do alvo) o patrimônio "
                  "ganha o slippage em vez de pagá-lo, mas o registro conta o valor positivo.")
DRAG_LIMITS = ("Decomposição contábil dos custos registrados; NÃO é um backtest refeito sem custos (sem custos o caixa e o "
               "tamanho das ordens seguintes seriam outros, então não existe contrafactual exato barato).")


def _f(v) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def is_roll(side: pd.Series) -> pd.Series:
    return side.astype(str).str.contains("(roll_", regex=False)


def _close(detailed: float, recorded) -> bool:
    return recorded is not None and abs(detailed - recorded) <= 1e-9 * max(1.0, abs(recorded))


def _risk_cross_check(risk_full: dict | None) -> float | None:
    for row in ((risk_full or {}).get("ex_post") or {}).get("contributions") or []:
        if isinstance(row, dict) and row.get("component") == "trading_costs":
            return _f(row.get("return_contribution"))
    return None


def cost_detail(orders: pd.DataFrame, equity: pd.Series, turnover: pd.Series, initial_capital: float,
                recorded: dict, risk_full: dict | None, snapshot: dict, years: float | None) -> dict:
    """``orders`` in engine order (columns of ``backtest_orders``); ``equity`` / ``turnover`` the stored timeseries columns;
    ``recorded`` the stored ``strategy/full`` metrics; ``risk_full`` the stored risk report; ``snapshot`` the run's
    ``data_snapshot``."""
    o = orders.reset_index(drop=True)
    roll = is_roll(o["side"]) if len(o) else pd.Series([], dtype=bool)
    mult = {s: float((v or {}).get("multiplier") or 1.0) for s, v in (snapshot.get("futures") or {}).items()}
    if len(o):
        sign = o["side"].astype(str).str.startswith("buy").map({True: 1.0, False: -1.0})
        # what the fill cost the equity (engine: delta x (fill - ref) x multiplier); negative = fill better than the reference
        effective = sign * o["quantity"] * (o["fill_price"] - o["ref_price"]) * o["symbol"].map(lambda s: mult.get(s, 1.0))
        o = o.assign(_roll=roll, _cost=o["commission"] + o["slippage_cost"], _eff=effective,
                     _cost_eff=o["commission"] + effective)
    commission = float(o.loc[~roll, "commission"].sum()) if len(o) else 0.0
    slippage = float(o["slippage_cost"].sum()) if len(o) else 0.0
    slippage_eff = float(o.loc[~roll, "_eff"].sum()) if len(o) else 0.0
    improved = int(((o["_eff"] < 0) & ~roll).sum()) if len(o) else 0
    roll_cost = float(o.loc[roll, "commission"].sum() + o.loc[roll, "slippage_cost"].sum()) if len(o) else 0.0
    trading = commission + slippage + roll_cost
    trading_eff = commission + slippage_eff + roll_cost

    prev = equity.shift(1)
    if len(prev):
        prev.iloc[0] = initial_capital
    rows, drag, excluded = [], 0.0, 0
    if len(o):
        for t, g in o.groupby("exec_ts", sort=True):
            r = g["_roll"]
            total = float(g["_cost"].sum())
            total_eff = float(g["_cost_eff"].sum())
            before = _f(prev.get(t)) if t in prev.index else None
            frac = total_eff / before if before is not None and before > 0 else None
            if frac is None:
                excluded += 1
            else:
                drag += frac
            rows.append({
                "date": pd.Timestamp(t).isoformat(),
                "signal_dates": sorted({pd.Timestamp(x).isoformat() for x in g["signal_ts"]}),
                "orders": int(len(g)), "buys": int((~r & g["side"].astype(str).str.startswith("buy")).sum()),
                "sells": int((~r & g["side"].astype(str).str.startswith("sell")).sum()), "rolls": int(r.sum()),
                "commission": float(g.loc[~r, "commission"].sum()), "slippage": float(g["slippage_cost"].sum()),
                "roll": float(g.loc[r, "commission"].sum() + g.loc[r, "slippage_cost"].sum()), "total": total,
                "slippage_effective": float(g.loc[~r, "_eff"].sum()), "total_effective": total_eff,
                "turnover": _f(turnover.get(t)) if t in turnover.index else None,
                "equity_before": before, "cost_fraction": frac})

    rec_c, rec_s = _f(recorded.get("total_commission")), _f(recorded.get("total_slippage"))
    rec_n = recorded.get("number_of_orders")
    rec_n = int(rec_n) if isinstance(rec_n, (int, float)) and not isinstance(rec_n, bool) else None
    # per kind: "not_recorded" when the run stored no total for it (never a failure), else equal within the tolerance or not
    status = {"commission": None if rec_c is None else _close(commission + roll_cost, rec_c),
              "slippage": None if rec_s is None else _close(slippage, rec_s),
              "orders": None if rec_n is None else rec_n == len(o)}
    checked = [v for v in status.values() if v is not None]
    ok = None if not checked else all(checked)

    def _st(k):
        return "not_recorded" if status[k] is None else "ok" if status[k] else "different"
    carry = snapshot.get("carry")
    tax = snapshot.get("tax")
    risk = _risk_cross_check(risk_full)
    yrs = _f(years)
    return _no_negative_zero({
        "totals": {"commission": commission, "slippage": slippage, "roll": roll_cost, "trading_costs": trading,
                   "orders": int(len(o)), "rebalances": len(rows), "turnover": float(turnover.sum()) if len(turnover) else 0.0,
                   "annual_turnover": _f(recorded.get("annual_turnover"))},
        "effective": {"slippage": slippage_eff, "trading_costs": trading_eff, "orders_filled_better_than_reference": improved,
                      "note": EFFECTIVE_NOTE},
        "recorded": {"total_commission": rec_c, "total_slippage": rec_s, "number_of_orders": rec_n,
                     "annual_turnover": _f(recorded.get("annual_turnover"))},
        "reconciliation": {
            "tolerance": TOLERANCE_TEXT,
            "commission": {"detailed": commission + roll_cost, "recorded": rec_c,
                           "difference": None if rec_c is None else commission + roll_cost - rec_c, "status": _st("commission")},
            "slippage": {"detailed": slippage, "recorded": rec_s, "difference": None if rec_s is None else slippage - rec_s,
                         "status": _st("slippage")},
            "orders": {"detailed": int(len(o)), "recorded": rec_n, "difference": None if rec_n is None else len(o) - rec_n,
                       "status": _st("orders")},
            "ok": ok},
        "carry": ({"status": "ok", "interest": _f(carry.get("interest")), "financing": _f(carry.get("financing")),
                   "borrow_fee": _f(carry.get("borrow_fee")),
                   "note": "Totais do período (+ recebido, - pago); o motor não grava estes valores por barra."}
                  if isinstance(carry, dict) else
                  {"status": "not_recorded", "interest": None, "financing": None, "borrow_fee": None,
                   "note": "Este backtest não gravou os totais de juros, financiamento e aluguel (versão anterior do motor)."}),
        "tax": ({"status": "estimate", "tax_on_gains": _f(tax.get("tax_on_gains")), "tax_on_income": _f(tax.get("tax_on_income")),
                 "note": "Estimativa apenas; a curva de patrimônio é antes de impostos (nada é deduzido)."}
                if isinstance(tax, dict) and tax.get("model") not in (None, "none") else
                {"status": "none", "tax_on_gains": None, "tax_on_income": None,
                 "note": "Nenhum modelo de imposto configurado: todos os resultados são antes de impostos."}
                if isinstance(tax, dict) else
                {"status": "not_recorded", "tax_on_gains": None, "tax_on_income": None,
                 "note": "Este backtest não gravou estimativa de imposto."}),
        "fx": {"status": "not_modelled",
               "note": "Conversões de moeda à taxa de fixing, sem spread: nenhum custo de câmbio é modelado ou registrado."},
        "cost_drag": {"value": drag, "annualized": drag / yrs if yrs else None, "years": yrs,
                      "of_initial_capital": trading_eff / initial_capital if initial_capital else None,
                      "bars_excluded": excluded,
                      "definition": DRAG_DEFINITION, "limits": DRAG_LIMITS,
                      "cross_check": {"risk_report": risk, "difference": None if risk is None else drag + risk}},
        "rebalances": rows,
    })


def _no_negative_zero(obj):
    """Copy with every -0.0 replaced by 0.0 (a sum of zero-slippage sells is -0.0; never serialized as such)."""
    if isinstance(obj, dict):
        return {k: _no_negative_zero(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_no_negative_zero(v) for v in obj]
    if isinstance(obj, float):
        return obj + 0.0
    return obj
