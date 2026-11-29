"""B4.2a portfolio research over a stored backtest (read-only, additive): exposure history by group (P1), costs and turnover
detail and the paginated orders (P2). Semantics in ``services.portfolio_research`` / ``analytics.exposure`` /
``analytics.costs`` and docs/API.md ("Portfolio research"). B4.2b (P6): ex-ante risk in time and return attribution by group
(``services.portfolio_risk``, ``analytics.risk_series``, ``analytics.attribution_groups``)."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from lmf_quant.api.routers.backtests import _get, _metrics, _timeseries
from lmf_quant.backtest import liquidity
from lmf_quant.database.session import get_session
from lmf_quant.services import portfolio_research as pr
from lmf_quant.services import portfolio_risk as prisk

router = APIRouter(prefix="/backtests", tags=["backtests"])

Dimension = Literal["asset_class", "currency", "country", "sector"]
OrderSort = Literal["seq", "exec_ts", "signal_ts", "symbol", "side", "quantity", "fill_price", "commission", "slippage_cost",
                    "cost"]


@router.get("/{backtest_id}/exposure")
def exposure(backtest_id: UUID, by: list[Dimension] | None = Query(None), session: Session = Depends(get_session)):
    """Gross / net (long / short) exposure per bar by asset class, currency, listing country and - only with point-in-time
    data - sector, from the stored positions; classification valid at each bar (point in time, as of the run's knowledge
    instant). The groups of each dimension add up to the run's stored gross / net exposure (``reconciliation``); cash apart."""
    bt = _get(session, backtest_id)
    return pr.exposure(session, bt, _timeseries(session, bt.id), list(by) if by else None)


@router.get("/{backtest_id}/costs")
def costs(backtest_id: UUID, session: Session = Depends(get_session)):
    """Commission, slippage and futures roll costs per rebalance date and in total, turnover, number of orders, recorded carry
    and tax estimate, and the cost drag (accounting decomposition of the recorded costs, definition and limits in the payload),
    reconciled with the run's stored totals."""
    bt = _get(session, backtest_id)
    return pr.costs(session, bt, _timeseries(session, bt.id), _metrics(session, bt.id))


@router.get("/{backtest_id}/capacity")
def capacity(backtest_id: UUID, session: Session = Depends(get_session)):
    """B4.2c (rules_v11): participation of the run's orders in the ADV known at each decision, the participation cap's effect
    (orders capped, share of the intended notional not executed, worst assets) and exemptions - the recorded
    ``data_snapshot.capacity``; ``not_recorded`` for older runs (never rebuilt from today's stored volume)."""
    bt = _get(session, backtest_id)
    return liquidity.capacity_report(str(bt.id), bt.data_snapshot, bt.warnings, bt.engine_version,
                                     (bt.config or {}).get("frequency", "1d"))


@router.get("/{backtest_id}/orders/page")
def orders_page(backtest_id: UUID, offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=500),
                sort: OrderSort = "exec_ts", order: Literal["asc", "desc"] = "asc",
                symbol: str | None = Query(None, min_length=1, max_length=50), session: Session = Depends(get_session)):
    """The stored orders, paginated server-side, sortable, filterable by symbol (``GET /backtests/{id}/orders`` unchanged)."""
    bt = _get(session, backtest_id)
    return pr.orders_page(session, bt, offset, limit, sort, order, symbol)


@router.get("/{backtest_id}/risk/ex-ante")
def ex_ante(backtest_id: UUID, lookback: int | None = Query(None, ge=20, le=5000),
            confidence: float | None = Query(None, ge=0.8, le=0.999), session: Session = Depends(get_session)):
    """B4.2b: predicted risk at each rebalance the run executed (volatility, VaR / ES, contributions, beta and tracking error vs
    the primary benchmark) from ONLY the stored weights at that close and the returns up to it, next to the realized risk until
    the next rebalance. Estimator = the risk report's; defaults = the run's risk settings."""
    bt = _get(session, backtest_id)
    return prisk.ex_ante_series(session, bt, _timeseries(session, bt.id), lookback, confidence)


@router.get("/{backtest_id}/attribution")
def attribution(backtest_id: UUID, by: Dimension = "asset_class", period: Literal["M", "Q", "A"] = "M",
                session: Session = Depends(get_session)):
    """B4.2b: contribution of each group (point-in-time class / currency / country / sector) to the portfolio return, per period
    and linked over time (Carino; the components add up to the compounded return), reconciled with the run's per-asset totals.
    Brinson needs a benchmark with known constituents: ``brinson`` says why it is not available."""
    bt = _get(session, backtest_id)
    return prisk.attribution(session, bt, _timeseries(session, bt.id), _metrics(session, bt.id), by, period)
