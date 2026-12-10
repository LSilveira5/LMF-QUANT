"""After-tax estimate of a stored backtest (v2.0): reads what the run recorded and applies ``tax.engine``."""

from __future__ import annotations

from uuid import UUID

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from lmf_quant.core.annualization import stored_periods_per_year
from lmf_quant.core.errors import DataUnavailableError, ValidationError
from lmf_quant.database.models import (
    Asset,
    Backtest,
    BacktestTimeseries,
    BacktestTrade,
    DataProvider,
    FixedIncomeTerms,
)
from lmf_quant.tax import engine
from lmf_quant.tax import rules as R


def classes_of(session: Session, symbols: list[str]) -> dict[str, str]:
    """symbol -> tax class, from the listing as registered today (active listing first)."""
    out: dict[str, str] = {}
    if not symbols:
        return out
    rows = session.execute(
        select(Asset.symbol, Asset.asset_class, Asset.instrument_type, Asset.listing_country, Asset.is_active,
               FixedIncomeTerms.instrument_type, DataProvider.code)
        .outerjoin(FixedIncomeTerms, FixedIncomeTerms.asset_id == Asset.id)
        .outerjoin(DataProvider, DataProvider.id == Asset.provider_id)
        .where(Asset.symbol.in_(symbols)).order_by(Asset.is_active, Asset.id)).all()
    for symbol, ac, it, country, _active, bond_type, provider in rows:      # active rows last: they win
        out[symbol] = R.tax_class(ac, it, country, bond_type, provider)
    return out


def backtest_tax(session: Session, bt: Backtest, profile: str, fund_type: str) -> dict:
    if bt.status != "completed":
        raise DataUnavailableError(f"DATA NOT AVAILABLE: the backtest is '{bt.status}'; taxes need a completed run")
    ts = session.execute(select(BacktestTimeseries.ts, BacktestTimeseries.equity)
                         .where(BacktestTimeseries.backtest_id == bt.id).order_by(BacktestTimeseries.ts)).all()
    if len(ts) < 2:
        raise DataUnavailableError("DATA NOT AVAILABLE: the backtest has no stored equity curve")
    equity = pd.Series([float(e) for _, e in ts], index=pd.DatetimeIndex([t for t, _ in ts]))
    trades = pd.DataFrame(_trades(session, bt.id),
                          columns=["symbol", "entry_ts", "exit_ts", "quantity", "exit_price", "pnl", "is_open"])
    classes = classes_of(session, sorted(set(trades["symbol"])))
    try:
        out = engine.estimate(trades, equity, classes, profile=profile, fund_type=fund_type,
                              periods_per_year=stored_periods_per_year(bt.config, bt.data_snapshot))
    except ValueError as e:
        raise ValidationError(str(e)) from None
    out["currency"] = (bt.config or {}).get("currency")
    if profile == "pf" and out["currency"] not in (None, "BRL"):
        out["notes"].append(f"Backtest em {out['currency']}: os limites de isenção (R$ 20 mil, R$ 35 mil) foram "
                            "comparados sem conversão de moeda.")
    return out


def _trades(session: Session, bt_id: UUID) -> list[tuple]:
    return session.execute(
        select(BacktestTrade.symbol, BacktestTrade.entry_ts, BacktestTrade.exit_ts, BacktestTrade.quantity,
               BacktestTrade.exit_price, BacktestTrade.pnl, BacktestTrade.is_open)
        .where(BacktestTrade.backtest_id == bt_id).order_by(BacktestTrade.exit_ts, BacktestTrade.id)).all()
