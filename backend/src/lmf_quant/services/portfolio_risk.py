"""Portfolio research over a STORED backtest, second wave (B4.2b P6): ex-ante risk in time and return attribution by group
(with the Brinson availability rule). Read-only: what the run stored (positions, orders, timeseries, its risk report,
data_snapshot) and the point-in-time attribute ledger as of the run's knowledge instant (``services.portfolio_research``) - nothing
of the run changes and nothing is reconstructed from today's market data. Math: ``analytics.risk_series`` and
``analytics.attribution_groups``."""

from __future__ import annotations

from uuid import UUID

import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from lmf_quant.analytics import attribution_groups as ag
from lmf_quant.analytics import risk_series as rs
from lmf_quant.database.models import Backtest, BacktestPosition
from lmf_quant.portfolio.covariance import CovarianceConfig
from lmf_quant.risk.report import RiskConfig
from lmf_quant.services import portfolio_research as pr

ATTRIBUTION_NOTE = ("Contribuição de cada grupo para o retorno da carteira, barra a barra (valor de mercado gravado e fluxos das "
                    "ordens), encadeada no tempo pelo método de Carino; custos e caixa ficam à parte e a soma é o retorno da "
                    "carteira. Só entram nos grupos os ativos cuja contribuição é exatamente o P&L do motor; os demais ficam em "
                    "'Caixa e outros' com o motivo.")


def _positions(session: Session, bt_id: UUID, index: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(quantity, market value, weight) T x N on the run's index (0 where nothing is stored)."""
    rows = session.execute(select(BacktestPosition.ts, BacktestPosition.symbol, BacktestPosition.quantity,
                                  BacktestPosition.market_value, BacktestPosition.weight)
                           .where(BacktestPosition.backtest_id == bt_id)).all()
    df = pd.DataFrame(rows, columns=["ts", "symbol", "quantity", "market_value", "weight"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    out = []
    for col in ("quantity", "market_value", "weight"):
        p = df.pivot(index="ts", columns="symbol", values=col).astype(float)
        out.append(p.reindex(index=index).fillna(0.0).sort_index(axis=1))
    return out[0], out[1], out[2]


def _multipliers(bt: Backtest) -> dict[str, float]:
    out = {}
    for sym, info in ((bt.data_snapshot or {}).get("futures") or {}).items():
        try:
            out[sym] = float((info or {}).get("multiplier"))
        except (TypeError, ValueError):
            continue
    return out


def _order_flows(orders: pd.DataFrame, index: pd.DatetimeIndex, symbols: list[str], mult: dict[str, float],
                 with_quantity: bool = False):
    """(flows T x N, costs T, roll ratio T x N[, traded quantity T x N]): signed quantity x reference x multiplier per exec bar;
    commission + signed slippage per exec bar (the engine's trading costs); roll_out / roll_in reference ratio on roll bars;
    the signed quantity traded per bar (roll legs cancel)."""
    flows = pd.DataFrame(0.0, index=index, columns=symbols)
    costs = pd.Series(0.0, index=index)
    ratio = pd.DataFrame(np.nan, index=index, columns=symbols)
    traded = pd.DataFrame(0.0, index=index, columns=symbols)
    if not len(orders):
        return (flows, costs, ratio, traded) if with_quantity else (flows, costs, ratio)
    rolls: dict[tuple, dict[str, float]] = {}
    for o in orders.itertuples(index=False):
        t = pd.Timestamp(o.exec_ts)
        if t not in index:
            continue
        side = str(o.side)
        sign = 1.0 if side.startswith("buy") else -1.0
        m = mult.get(o.symbol, 1.0)
        if o.symbol in flows.columns:
            flows.at[t, o.symbol] += sign * float(o.quantity) * float(o.ref_price) * m
            traded.at[t, o.symbol] += sign * float(o.quantity)
        costs.at[t] += float(o.commission) + sign * float(o.quantity) * (float(o.fill_price) - float(o.ref_price)) * m
        if "(roll_out)" in side:
            rolls.setdefault((t, o.symbol), {})["out"] = float(o.ref_price)
        elif "(roll_in)" in side:
            rolls.setdefault((t, o.symbol), {})["in"] = float(o.ref_price)
    for (t, sym), legs in rolls.items():
        if sym in ratio.columns and legs.get("out") and legs.get("in"):
            ratio.at[t, sym] = legs["out"] / legs["in"]
    return (flows, costs, ratio, traded) if with_quantity else (flows, costs, ratio)


def _records(bt: Backtest) -> dict[str, dict]:
    return {a["symbol"]: {"listing_id": (a.get("listing") or {}).get("listing_id"), "currency": a.get("currency")}
            for a in (bt.data_snapshot or {}).get("assets") or [] if isinstance(a, dict) and a.get("symbol")}


def _foreign_futures(bt: Backtest) -> dict[str, str]:
    """{future symbol: pt-BR reason} for futures whose P&L the stored rows cannot separate (another currency, or none recorded)."""
    cfg, snap = bt.config or {}, bt.data_snapshot or {}
    recs = _records(bt)
    out = {}
    for sym in (snap.get("futures") or {}):
        ccy = (recs.get(sym) or {}).get("currency")
        if not ccy:
            out[sym] = "futuro sem moeda gravada pelo run: não dá para saber se o ajuste diário passou por câmbio"
        elif ccy != cfg.get("currency"):
            out[sym] = (f"futuro em {ccy} numa carteira em {cfg.get('currency')}: o motor liquida o ajuste diário na moeda do "
                        "contrato e converte no câmbio do dia, que o run não grava por barra; o valor de mercado gravado é o "
                        "nocional convertido, que também oscila com o câmbio - a contribuição não é separável")
    return out


def _unstored_inputs(bt: Backtest) -> bool:
    snap = bt.data_snapshot or {}
    income = snap.get("income") or {}
    return ((income.get("mode") == "cash" and float(income.get("total_cash_income") or 0.0) != 0.0)
            or bool(snap.get("redemptions"))
            or bool((snap.get("corporate_events") or {}).get("cash_in_lieu_events")))


def _non_separable(bt: Backtest, c: pd.DataFrame, metrics: dict) -> dict[str, str]:
    sep = ag.separability(c, ag.stored_totals((metrics.get("risk") or {}).get("full")), _foreign_futures(bt),
                          _unstored_inputs(bt))
    return {k: v for k, v in sep.items() if v is not None}


def _stored(session: Session, bt: Backtest, ts: pd.DataFrame) -> bool:
    n = session.scalar(select(func.count()).select_from(BacktestPosition).where(BacktestPosition.backtest_id == bt.id))
    return bool(len(ts)) and bool(n)


def _risk_settings(bt: Backtest, lookback: int | None, confidence: float | None) -> tuple[RiskConfig, str]:
    raw = (bt.config or {}).get("risk")
    try:
        base = RiskConfig.model_validate(raw) if raw else RiskConfig()
    except Exception:                       # an old stored shape: the defaults, said in "source"
        base = RiskConfig()
    source = "run"
    if lookback is not None or confidence is not None:
        base = base.model_copy(update={k: v for k, v in (("lookback", lookback), ("confidence", confidence)) if v is not None})
        source = "query"
    return base, source


def ex_ante_series(session: Session, bt: Backtest, ts: pd.DataFrame, lookback: int | None = None,
                   confidence: float | None = None) -> dict:
    """``GET /backtests/{id}/risk/ex-ante``."""
    cfg = bt.config or {}
    risk, source = _risk_settings(bt, lookback, confidence)
    ppy = float(((bt.data_snapshot or {}).get("annualization") or {}).get("periods_per_year") or 252.0)
    bench_code = cfg.get("benchmark")
    base = {"backtest_id": str(bt.id),
            "settings": {"lookback": risk.lookback, "confidence": risk.confidence,
                         "covariance": risk.covariance.model_dump(), "periods_per_year": ppy, "source": source},
            "estimator": rs.ESTIMATOR, "price_source": rs.PRICE_SOURCE, "note": rs.NOTE}
    if not _stored(session, bt, ts):
        return {**base, "status": "not_recorded", "reason": "this backtest has no stored positions / timeseries",
                "benchmark": {"code": bench_code, "status": "absent", "reason": None}, "points": [], "excluded_assets": []}
    qty, mv, w = _positions(session, bt.id, ts.index)
    orders = pr._orders_frame(session, bt.id)
    flows, costs, ratio, traded = _order_flows(orders, ts.index, list(qty.columns), _multipliers(bt), with_quantity=True)
    returns = rs.asset_returns(qty, mv, ratio, traded)
    # audit MEDIUM-3, causal: foreign-currency futures excluded (metadata known before the first bar); bars whose return carries
    # a flow the run does not store per bar detected from the rows up to that bar and marked on the assets held before it
    cap = float(cfg.get("initial_capital") or ts["equity"].iloc[0])
    excluded = _foreign_futures(bt)
    c, cc, _, r = ag.bar_contributions(mv, flows, costs, ts["equity"], cap)
    futures = set(((bt.data_snapshot or {}).get("futures") or {}).keys())
    ub = rs.unexplained_bars(c, cc, r, ts["cash"], ts["risk_free"], mv, futures, ts["equity"], cap,
                             bool(cfg.get("interest_on_cash", True)), float(cfg.get("financing_spread") or 0.0),
                             float(cfg.get("short_borrow_rate") or 0.0), float(cfg.get("short_rebate") or 0.0))
    held_before = (qty.shift(1).fillna(0.0).abs() > 1e-12).reindex(ub.index)
    marked = held_before.mul(ub.astype(bool), axis=0).reindex(ts.index).fillna(False).astype(bool)
    bench = ts["benchmark_equity"] if "benchmark_equity" in ts.columns and ts["benchmark_equity"].notna().any() else None
    bstat = ({"code": bench_code, "status": "ok", "reason": None} if bench is not None else
             {"code": bench_code, "status": "absent",
              "reason": "this backtest has no benchmark" if not bench_code else "the run stored no benchmark curve"})
    points = rs.series(w, returns, ts["equity"], bench, rs.forecast_dates(orders, ts.index), risk.lookback,
                       risk.covariance if isinstance(risk.covariance, CovarianceConfig) else CovarianceConfig(),
                       risk.confidence, ppy, cap, excluded, marked)
    held = [k for k in sorted(excluded) if bool((w[k] != 0).any())]
    return {**base, "status": "ok", "reason": None, "benchmark": bstat, "points": points,
            "excluded_assets": [{"symbol": k, "reason": excluded[k]} for k in held]}


def brinson_availability(bt: Backtest) -> dict:
    code = (bt.config or {}).get("benchmark")
    if not code:
        return {"status": "not_available", "reason": "este backtest não tem benchmark"}
    return {"status": "not_available",
            "reason": f"o benchmark {code} é uma série única (índice / ativo / taxa): o run não registra constituintes nem pesos "
                      "por grupo, e eles não são inventados"}


def attribution(session: Session, bt: Backtest, ts: pd.DataFrame, metrics: dict, by: str = "asset_class",
                period: str = "M") -> dict:
    """``GET /backtests/{id}/attribution``."""
    cfg = bt.config or {}
    as_of, source = pr.knowledge_instant(bt)
    fallback = source == "created_at"
    base = {"backtest_id": str(bt.id), "dimension": by, "period": period,
            "linking": {"method": "carino", "definition": ag.LINKING},
            "classification": {"knowledge_instant": as_of.isoformat() if as_of is not None else None,
                               "knowledge_instant_source": source, "knowledge_instant_fallback": fallback,
                               "knowledge_instant_note": pr.FALLBACK_NOTE if fallback else None,
                               "visibility": pr.VISIBILITY, "rule": pr.RULES[by]},
            "brinson": brinson_availability(bt), "note": ATTRIBUTION_NOTE}
    if not _stored(session, bt, ts) or len(ts) < 2:
        return {**base, "status": "not_recorded", "reason": "this backtest has no stored positions / timeseries",
                "dimension_status": None, "dimension_reason": None, "partial": None, "non_separable": [], "total": None,
                "periods": [], "reconciliation": None}
    qty, mv, w = _positions(session, bt.id, ts.index)
    symbols = list(qty.columns)
    orders = pr._orders_frame(session, bt.id)
    flows, costs, _ = _order_flows(orders, ts.index, symbols, _multipliers(bt))
    c, cc, other, r = ag.bar_contributions(mv, flows, costs, ts["equity"], float(cfg.get("initial_capital") or 0.0))
    snap = bt.data_snapshot or {}
    records = _records(bt)
    # audit MEDIUM-2: only assets whose reconstruction IS the engine's P&L enter the groups; the others stay in 'other'
    ns = _non_separable(bt, c, metrics)
    sep_cols = [s_ for s_ in symbols if s_ not in ns]
    c_sep = c[sep_cols]
    other_sep = r - c_sep.sum(axis=1) - cc
    futures = set((snap.get("futures") or {}).keys())
    ids = sorted({int(v["listing_id"]) for s, v in records.items() if s in symbols and v["listing_id"] is not None})
    labels, why = pr._labels(ts.index, symbols, records, pr._ledger(session, ids, as_of), futures)
    lab = labels[by]
    held = w != 0
    dim_status, dim_reason = "ok", None
    if by == "sector" and not (lab.notna().to_numpy() & held.to_numpy()).any():
        dim_status = "absent"
        dim_reason = ("no held listing of this run has a point-in-time 'sector' row visible on any bar (as of the run's knowledge "
                      "instant): the dimension is not shown, never guessed")
    lab_sep = lab.reindex(columns=sep_cols)
    body = ag.attribution(c_sep, cc, other_sep, r, lab_sep if dim_status == "ok" else lab_sep.where(False),
                          held.reindex(columns=sep_cols), period)
    if dim_status != "ok":
        body["total"]["groups"] = []
        for p in body["periods"]:
            p["groups"] = {}
    unknown = next((g["symbols"] for g in body["total"]["groups"] if g["key"] == ag.UNKNOWN), [])
    held_ns = [s_ for s_ in sorted(ns) if bool((w[s_] != 0).any()) or bool((c[s_].fillna(0.0) != 0).any())]
    rec = ag.reconcile(c, cc, other_sep, (metrics.get("risk") or {}).get("full"), ns)
    rec["notes"] = _reconciliation_notes(snap, held_ns)
    body["total"]["other"]["includes_non_separable"] = bool(held_ns)
    return {**base, "status": "ok", "reason": None, "dimension_status": dim_status, "dimension_reason": dim_reason,
            "partial": bool(held_ns), "non_separable": [{"symbol": s_, "reason": ns[s_]} for s_ in held_ns],
            **body, "unknown_reasons": {s: why[by].get(s, "") for s in unknown}, "reconciliation": rec}


def _reconciliation_notes(snap: dict, non_separable: list[str]) -> list[str]:
    """pt-BR notes shown to the user: what is not separable and where its amount is."""
    notes = []
    if non_separable:
        verb = "não é separável" if len(non_separable) == 1 else "não são separáveis"
        notes.append(f"Atribuição parcial: {', '.join(non_separable)} {verb} barra a barra com o que o run gravou; o P&L "
                     "está na linha 'Caixa e outros' (motivo por ativo em 'non_separable') e a soma dos componentes continua "
                     "sendo o retorno da carteira.")
    income = snap.get("income") or {}
    if income.get("mode") == "cash" and float(income.get("total_cash_income") or 0.0) != 0.0:
        notes.append("Proventos pagos em caixa (price_adjustment cash_income) fazem parte do P&L do ativo, mas o run não os grava "
                     "por barra.")
    if snap.get("redemptions"):
        notes.append("Resgates de renda fixa no vencimento não são gravados por barra.")
    return notes


__all__ = ["ex_ante_series", "attribution", "brinson_availability"]
