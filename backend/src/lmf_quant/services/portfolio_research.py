"""Portfolio research over a STORED backtest (B4.2a): exposure history by group (P1), costs and turnover detail and the
orders page (P2). Read-only: only what the run stored and the point-in-time attribute ledger as of the run's knowledge instant
are read; nothing of the run changes.

Classification rule of the exposure (P1), per listing and bar
--------------------------------------------------------------
* knowledge instant K of the run: ``data_snapshot.event_knowledge.as_of``, else ``data_snapshot.universe.attributes_pit.as_of``
  (what a rerun reads, ``api.routers.backtests.rerun``), else the run's ``created_at`` (an upper bound: the run was stored after
  it ran). Ledger versions imported after K (``imported_at > K``) are never read.
* a version counts at bar t when it is valid on the date of t and KNOWN at the bar's stored timestamp (``attribute_pit``: known-at
  = ``available_at`` for an evidenced row, ``imported_at`` otherwise; the latest valid_from at its highest visible version; none
  after its valid_to). The stored timestamp of a daily bar is 00:00 UTC of the session date, earlier than the run's decision
  instant (the close): this reading can never look ahead; at worst a class shows one bar later than a decision could have known
  it. Rows the run read under ``attributes_pit_override`` are read strictly here (no assumption).
* asset_class: ``future`` for every listing the run margined as a future (``data_snapshot.futures``: recorded by the run); else the
  ledger attribute ``asset_class`` only - the register (``assets.asset_class``) has no history and is never read (the rules_v10
  policy). country: the ledger attribute ``listing_country`` only (never ``assets.market``). sector: the ledger attribute
  ``sector``; the dimension is absent unless a held listing has a visible sector row on some bar. currency: the trading currency
  the run recorded per listing (``data_snapshot.assets[].currency``) - exactly what the run used.
* a cell without a value is the group ``unknown`` (a number where a label is expected is not converted: unknown too).
"""

from __future__ import annotations

from uuid import UUID

import numpy as np
import pandas as pd
from sqlalchemy import false, func, select
from sqlalchemy.orm import Session

from lmf_quant.analytics import exposure as ex
from lmf_quant.analytics.costs import cost_detail, is_roll
from lmf_quant.data import attribute_pit as ap
from lmf_quant.database.models import AssetAttributeVersion, Backtest, BacktestOrder, BacktestPosition

DIMENSIONS = ("asset_class", "currency", "country", "sector")
LEDGER_ATTRIBUTE = {"asset_class": "asset_class", "country": "listing_country", "sector": "sector"}
RULES = {
    "asset_class": "future for a listing the run margined as a future (data_snapshot.futures); otherwise only the point-in-time rows of the "
                   "ledger attribute asset_class (asset_attribute_versions), valid on the bar's date and known at the bar's timestamp, "
                   "as of the run's knowledge instant. The register (assets.asset_class) has no history and is never read; no row = unknown.",
    "currency": "the listing trading currency the run recorded (data_snapshot.assets[].currency): the currency the price is quoted in. "
                "Not an FX-risk decomposition: an FX pair's economic exposure is to its base currency, and a future in another "
                "currency carries FX risk only on its daily P&L.",
    "country": "the LISTING country: only the point-in-time rows of the ledger attribute listing_country, valid on the bar's date and "
               "known at the bar's timestamp, as of the run's knowledge instant. The register (assets.market) is never read and nothing "
               "is derived from the venue; no row = unknown.",
    "sector": "only the point-in-time rows of the ledger attribute sector, valid on the bar's date and known at the bar's timestamp, as "
              "of the run's knowledge instant; no row = unknown.",
}
VISIBILITY = ("A ledger version counts at a bar only if it is valid on the bar's date AND known at the bar's stored timestamp (known-at "
              "= available_at for an evidenced row, imported_at otherwise) AND was imported by the run's knowledge instant. A daily "
              "bar's timestamp is 00:00 UTC of the session, before the close: the reading never looks ahead.")
NOTE = ("Exposição = peso armazenado de cada posição (exposição com sinal / patrimônio da barra; futuros pelo nocional). Em cada "
        "grupo: líquida = comprada - vendida, bruta = comprada + vendida. A soma dos grupos é a exposição do backtest; o caixa "
        "fica à parte.")
FALLBACK_NOTE = ("Instante de conhecimento substituto: este backtest não gravou event_knowledge.as_of nem universe.attributes_pit.as_of "
                 "(acontece com qualquer run sem conhecimento de eventos corporativos e sem critério de atributo no universo, não só "
                 "com runs antigos). Usa-se o created_at do backtest, um limite superior: linhas do livro importadas durante os "
                 "segundos da execução podem contar.")
ORDER_SORTS = ("seq", "exec_ts", "signal_ts", "symbol", "side", "quantity", "fill_price", "commission", "slippage_cost", "cost")


def knowledge_instant(bt: Backtest) -> tuple[pd.Timestamp | None, str]:
    snap = bt.data_snapshot or {}
    for source, value in (("event_knowledge.as_of", (snap.get("event_knowledge") or {}).get("as_of")),
                          ("universe.attributes_pit.as_of",
                           ((snap.get("universe") or {}).get("attributes_pit") or {}).get("as_of"))):
        if value:
            t = pd.Timestamp(value)
            return (t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")), source
    if bt.created_at is None:
        return None, "created_at"
    t = pd.Timestamp(bt.created_at)
    return (t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")), "created_at"


def _weights(session: Session, bt_id: UUID, index: pd.DatetimeIndex) -> pd.DataFrame:
    rows = session.execute(select(BacktestPosition.ts, BacktestPosition.symbol, BacktestPosition.weight)
                           .where(BacktestPosition.backtest_id == bt_id, BacktestPosition.weight != 0)).all()
    if not rows:
        return pd.DataFrame(index=index, dtype=float)
    df = pd.DataFrame(rows, columns=["ts", "symbol", "weight"]).pivot(index="ts", columns="symbol", values="weight")
    df.index = pd.DatetimeIndex(df.index).tz_convert("UTC")
    return df.reindex(index=index).fillna(0.0).sort_index(axis=1)


def _ledger(session: Session, listing_ids: list[int], as_of: pd.Timestamp | None) -> dict[int, pd.DataFrame]:
    if not listing_ids:
        return {}
    q = select(AssetAttributeVersion).where(AssetAttributeVersion.asset_id.in_(listing_ids),
                                            AssetAttributeVersion.attribute.in_(sorted(set(LEDGER_ATTRIBUTE.values()))))
    if as_of is not None:
        q = q.where(AssetAttributeVersion.imported_at <= as_of.to_pydatetime())
    rows = session.scalars(q.order_by(AssetAttributeVersion.asset_id, AssetAttributeVersion.attribute,
                                      AssetAttributeVersion.valid_from, AssetAttributeVersion.version)).all()
    by: dict[int, list] = {}
    for r in rows:
        by.setdefault(r.asset_id, []).append(r)
    return {k: ap.frame_of(v) for k, v in by.items()}


def _labels(index: pd.DatetimeIndex, symbols: list[str], records: dict[str, dict], ledger: dict[int, pd.DataFrame],
            futures: set[str]) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, str]]]:
    """{dimension: T x N labels}, {dimension: {symbol: why unknown}} (module notes)."""
    rows = {s: ledger[int(records[s]["listing_id"])] for s in symbols
            if records.get(s, {}).get("listing_id") is not None and int(records[s]["listing_id"]) in ledger}
    panels = ap.pit_panels(rows, index, index, symbols, set(LEDGER_ATTRIBUTE.values())) if rows else {}
    out, why = {}, {}
    for dim in DIMENSIONS:
        why[dim] = {}
        if dim == "currency":
            out[dim] = pd.DataFrame({s: [records.get(s, {}).get("currency") or np.nan] * len(index) for s in symbols},
                                    index=index, columns=symbols, dtype=object)
            for s in symbols:
                if not records.get(s, {}).get("currency"):
                    why[dim][s] = "the run did not record the listing's trading currency"
            continue
        attr = LEDGER_ATTRIBUTE[dim]
        panel = panels.get(attr)
        lab = (ap.text_cells(panel) if panel is not None
               else pd.DataFrame(np.nan, index=index, columns=symbols, dtype=object)).reindex(columns=symbols)
        lab = lab.astype(object)
        if dim == "asset_class":
            for s in symbols:
                if s in futures:
                    lab[s] = "future"
        elif dim == "country":
            lab = lab.map(lambda v: v.strip().upper() if isinstance(v, str) else v)
        for s in symbols:
            if dim == "asset_class" and s in futures:
                continue
            rec = records.get(s)
            if rec is None:
                why[dim][s] = "symbol not in the run's recorded assets"
            elif rec.get("listing_id") is None:
                why[dim][s] = "the run did not record a listing id for this symbol"
            elif panel is None or s not in rows or not (rows[s]["attribute"] == attr).any():
                why[dim][s] = f"no '{attr}' row in the attribute ledger as of the run's knowledge instant"
            else:
                why[dim][s] = f"no '{attr}' row valid and known on some bars (or a value that is not a text label)"
        out[dim] = lab
    return out, why


def exposure(session: Session, bt: Backtest, ts: pd.DataFrame, wanted: list[str] | None = None) -> dict:
    """``GET /backtests/{id}/exposure`` (``ts``: the stored timeseries, ``api.routers.backtests._timeseries``)."""
    dims = [d for d in DIMENSIONS if not wanted or d in wanted]
    cfg = bt.config or {}
    as_of, source = knowledge_instant(bt)
    fallback = source == "created_at"
    base = {"backtest_id": str(bt.id), "currency": cfg.get("currency"),
            "classification": {"knowledge_instant": as_of.isoformat() if as_of is not None else None,
                               "knowledge_instant_source": source, "knowledge_instant_fallback": fallback,
                               "knowledge_instant_note": FALLBACK_NOTE if fallback else None, "visibility": VISIBILITY},
            "note": NOTE}
    stored = session.scalar(select(func.count()).select_from(BacktestPosition).where(BacktestPosition.backtest_id == bt.id))
    if not len(ts) or not stored:
        return {**base, "status": "not_recorded", "reason": "this backtest has no stored positions / timeseries",
                "dates": [], "total": {"long": [], "short": [], "net": [], "gross": []}, "recorded": {"gross": [], "net": []},
                "cash": [], "receivable": None, "dimensions": {}, "reconciliation": None}
    weights = _weights(session, bt.id, ts.index)
    snap = bt.data_snapshot or {}
    records = {}
    for a in snap.get("assets") or []:
        if isinstance(a, dict) and a.get("symbol"):
            records[a["symbol"]] = {"listing_id": (a.get("listing") or {}).get("listing_id"), "currency": a.get("currency")}
    futures = set((snap.get("futures") or {}).keys())
    symbols = list(weights.columns)
    ids = sorted({int(r["listing_id"]) for s, r in records.items() if s in symbols and r["listing_id"] is not None})
    labels, why = _labels(ts.index, symbols, records, _ledger(session, ids, as_of), futures)
    dimensions = {}
    per_dim: dict[str, dict] = {}
    eq = ts["equity"].to_numpy(dtype=float)
    valid = np.isfinite(eq) & (eq > 0)          # equity <= 0: the run has no exposure there (stored null): a gap, never 0%
    for dim in dims:
        held = weights.to_numpy() != 0
        lab = labels[dim]
        if dim == "sector" and not (lab.notna().to_numpy() & held).any():
            dimensions[dim] = {"status": "absent", "reason": "no held listing of this run has a point-in-time 'sector' row visible "
                                                             "on any bar (as of the run's knowledge instant): the group is not shown, "
                                                             "never guessed"}
            continue
        g = ex.groups(weights, lab, valid)
        unknown_syms = next((d["symbols"] for d in g if d["key"] == ex.UNKNOWN), [])
        dimensions[dim] = {"status": "ok", "groups": g, "unknown_reasons": {s: why[dim].get(s, "") for s in unknown_syms},
                           "rule": RULES[dim]}
        per_dim[dim] = ex.reconcile(g, ts["gross_exposure"], ts["net_exposure"], len(ts))
    total = ex.totals(weights, valid)
    if not per_dim:                              # only absent dimensions asked: the totals themselves are reconciled
        per_dim["total"] = ex.reconcile([total], ts["gross_exposure"], ts["net_exposure"], len(ts))
    recon = ex.combine(per_dim)
    return {**base, "status": "ok", "reason": None, "dates": [t.isoformat() for t in ts.index],
            "total": total,
            "recorded": {"gross": ex.nullable(ts["gross_exposure"]), "net": ex.nullable(ts["net_exposure"])},
            "cash": ex.ratio(ts["cash"], ts["equity"]),
            "receivable": ex.ratio(ts["income_receivable"], ts["equity"]) if "income_receivable" in ts.columns else None,
            "dimensions": dimensions, "reconciliation": recon}


def _orders_frame(session: Session, bt_id: UUID) -> pd.DataFrame:
    cols = ["symbol", "signal_ts", "exec_ts", "side", "quantity", "ref_price", "fill_price", "commission", "slippage_cost"]
    rows = session.execute(select(*[getattr(BacktestOrder, c) for c in cols]).where(BacktestOrder.backtest_id == bt_id)
                           .order_by(BacktestOrder.id)).all()
    df = pd.DataFrame(rows, columns=cols)
    for c in ("signal_ts", "exec_ts"):
        df[c] = pd.to_datetime(df[c], utc=True)
    for c in ("quantity", "ref_price", "fill_price", "commission", "slippage_cost"):
        df[c] = df[c].astype(float)
    return df


def costs(session: Session, bt: Backtest, ts: pd.DataFrame, metrics: dict) -> dict:
    """``GET /backtests/{id}/costs`` (``metrics``: the stored metrics, ``api.routers.backtests._metrics``)."""
    cfg = bt.config or {}
    base = {"backtest_id": str(bt.id), "currency": cfg.get("currency"), "initial_capital": cfg.get("initial_capital")}
    if not len(ts):
        return {**base, "status": "not_recorded", "reason": "this backtest has no stored timeseries"}
    full = (metrics.get("strategy") or {}).get("full") or {}
    years = full.get("years")
    if years is None and len(ts) > 1:
        years = (ts.index[-1] - ts.index[0]).days / 365.25
    out = cost_detail(_orders_frame(session, bt.id), ts["equity"], ts["turnover"], float(cfg.get("initial_capital") or 0.0),
                      full, (metrics.get("risk") or {}).get("full"), bt.data_snapshot or {}, years)
    return {**base, "status": "ok", "reason": None, **out}


def orders_page(session: Session, bt: Backtest, offset: int, limit: int, sort: str, order: str, symbol: str | None) -> dict:
    """``GET /backtests/{id}/orders/page``: the stored orders, server-side paginated / sorted / filtered. ``seq`` = 1-based
    position in the engine's order list (rank of the row id inside the run: stable, not a database sequence value)."""
    # query 1 of 2: orders per symbol of the run (gives the filter's symbol list, the matched symbol and the total)
    counts = dict(session.execute(select(BacktestOrder.symbol, func.count()).where(BacktestOrder.backtest_id == bt.id)
                                  .group_by(BacktestOrder.symbol)).all())
    symbols = sorted(counts)
    matched = next((s for s in symbols if s.upper() == symbol.upper()), None) if symbol else None
    total = (counts.get(matched, 0) if symbol else sum(counts.values()))
    # query 2 of 2: the page (seq = rank of the row id over the WHOLE run, then the filter)
    seq = func.row_number().over(order_by=BacktestOrder.id).label("seq")
    base = select(BacktestOrder, seq).where(BacktestOrder.backtest_id == bt.id).subquery()
    o = base.c
    q = select(base)
    if symbol:
        q = q.where(o.symbol == matched) if matched is not None else q.where(false())
    key = (o.commission + o.slippage_cost) if sort == "cost" else getattr(o, sort)
    key = key.desc() if order == "desc" else key.asc()
    tie = o.seq.desc() if order == "desc" else o.seq.asc()
    rows = session.execute(q.order_by(key, tie).offset(offset).limit(limit)).mappings().all() if total else []
    items = []
    for r in rows:
        side = str(r["side"])
        reason = "roll_out" if "(roll_out)" in side else "roll_in" if "(roll_in)" in side else "rebalance"
        items.append({"seq": int(r["seq"]), "exec_ts": pd.Timestamp(r["exec_ts"]).tz_convert("UTC").isoformat(),
                      "signal_ts": pd.Timestamp(r["signal_ts"]).tz_convert("UTC").isoformat(), "symbol": r["symbol"],
                      "side": side.split(" ")[0], "reason": reason, "status": "filled",
                      "quantity": float(r["quantity"]), "ref_price": float(r["ref_price"]), "fill_price": float(r["fill_price"]),
                      "commission": float(r["commission"]), "slippage_cost": float(r["slippage_cost"]),
                      "cost": float(r["commission"]) + float(r["slippage_cost"])})
    return {"backtest_id": str(bt.id), "total": int(total or 0), "offset": offset, "limit": limit, "sort": sort, "order": order,
            "symbol": matched, "symbol_requested": symbol, "symbols": symbols, "items": items}


__all__ = ["exposure", "costs", "orders_page", "knowledge_instant", "ORDER_SORTS", "is_roll"]
