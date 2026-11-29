"""Dashboard summary: what the analyst needs on opening the platform, including data freshness.

Freshness is measured against the last COMPLETE session a daily source could have (yesterday,
skipping weekends): a daily asset or series is stale when its last stored observation is more
than ``grace`` business days behind it; monthly / quarterly series use calendar grace periods
that cover their publication lag. Nothing is downloaded here: the dashboard reports what is
stored, so a stale item means "update the data before trusting a new run on it".
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from lmf_quant.database.models import (
    Asset,
    Backtest,
    BacktestMetrics,
    DataSeries,
    Experiment,
    Job,
    PaperAccount,
    PriceBar,
)
from lmf_quant.paper.broker import State

DAILY_GRACE_BUSINESS_DAYS = 3
SERIES_GRACE_DAYS = {"D": 7, "W": 14, "M": 50, "Q": 130, "A": 400}


def last_complete_session(today: date) -> date:
    d = today - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def business_days_behind(last: date, reference: date) -> int:
    """Business days (Mon-Fri) after ``last`` up to ``reference``; 0 when up to date."""
    if last >= reference:
        return 0
    return int(np.busday_count(last + timedelta(days=1), reference + timedelta(days=1)))


def asset_staleness(last: date | None, today: date, grace: int = DAILY_GRACE_BUSINESS_DAYS) -> dict:
    ref = last_complete_session(today)
    if last is None:
        return {"stale": True, "behind_business_days": None, "reference": ref.isoformat()}
    behind = business_days_behind(last, ref)
    return {"stale": behind > grace, "behind_business_days": behind, "reference": ref.isoformat()}


def series_staleness(last: date | None, frequency: str, today: date) -> dict:
    grace = SERIES_GRACE_DAYS.get(frequency, 60)
    if last is None:
        return {"stale": True, "behind_days": None, "grace_days": grace}
    behind = (today - last).days
    return {"stale": behind > grace, "behind_days": behind, "grace_days": grace}


def summary(session: Session, today: date) -> dict:
    # backtests
    recent = session.scalars(select(Backtest).order_by(Backtest.created_at.desc()).limit(6)).all()
    heads = {}
    if recent:
        for m in session.scalars(select(BacktestMetrics).where(
                BacktestMetrics.backtest_id.in_([b.id for b in recent]), BacktestMetrics.scope == "strategy",
                BacktestMetrics.sample == "full")):
            heads[m.backtest_id] = m.metrics
    backtests = [{"id": str(b.id), "name": b.name or b.config.get("strategy"), "strategy": b.config.get("strategy"),
                  "assets": len(b.config.get("assets", [])), "created_at": b.created_at,
                  "cagr": heads.get(b.id, {}).get("cagr"), "sharpe": heads.get(b.id, {}).get("sharpe"),
                  "max_drawdown": heads.get(b.id, {}).get("max_drawdown"),
                  "warnings": sum(1 for w in b.warnings or [] if w.get("level") == "warning")} for b in recent]
    # paper
    ref = last_complete_session(today)
    papers = []
    for a in session.scalars(select(PaperAccount).order_by(PaperAccount.created_at.desc()).limit(10)):
        st = State.from_dict(a.state)
        last = a.last_bar.date() if a.last_bar else None
        papers.append({"id": str(a.id), "name": a.name, "status": a.status, "equity": st.equity(),
                       "return": st.equity() / a.initial_cash - 1.0 if a.initial_cash else None,
                       "last_bar": last, "behind_business_days": business_days_behind(last, ref) if last else None,
                       "pending_orders": len(st.pending)})
    # jobs
    active = session.scalars(select(Job).where(Job.status.in_(("queued", "running")))
                             .order_by(Job.created_at.desc()).limit(10)).all()
    week = datetime.now().astimezone() - timedelta(days=7)
    failed = session.scalars(select(Job).where(Job.status == "failed", Job.created_at >= week)
                             .order_by(Job.created_at.desc()).limit(5)).all()
    jobs = {"active": [{"id": str(j.id), "kind": j.kind, "name": j.name, "status": j.status, "progress": j.progress,
                        "message": j.message} for j in active],
            "failed_last_7_days": [{"id": str(j.id), "kind": j.kind, "name": j.name, "error": (j.error or "")[:300],
                                    "created_at": j.created_at} for j in failed]}
    exps = session.scalars(select(Experiment).order_by(Experiment.created_at.desc()).limit(5)).all()
    experiments = [{"id": str(e.id), "name": e.name, "study": e.study, "status": e.status, "created_at": e.created_at}
                   for e in exps]
    # data freshness: daily bars of active, non fixed-income assets; registered series with data
    last_bar = dict(session.execute(select(PriceBar.asset_id, func.max(PriceBar.ts)).where(PriceBar.frequency == "1d")
                                    .group_by(PriceBar.asset_id)).all())
    stale_assets, fresh = [], 0
    for a in session.scalars(select(Asset).where(Asset.is_active.is_(True), Asset.asset_class != "fixed_income")):
        if a.id not in last_bar:
            continue                                  # never downloaded: not a freshness problem
        st_ = asset_staleness(last_bar[a.id].date(), today)
        if st_["stale"]:
            stale_assets.append({"symbol": a.symbol, "last_bar": last_bar[a.id].date(), **st_})
        else:
            fresh += 1
    stale_series = []
    for s in session.scalars(select(DataSeries).where(DataSeries.last_observation.is_not(None))):
        st_ = series_staleness(s.last_observation, s.frequency, today)
        if st_["stale"]:
            stale_series.append({"code": s.code, "frequency": s.frequency, "last_observation": s.last_observation,
                                 **st_})
    stale_assets.sort(key=lambda x: -(x["behind_business_days"] or 0))
    stale_series.sort(key=lambda x: -(x["behind_days"] or 0))
    return {"today": today, "last_complete_session": ref,
            "counts": {"backtests": session.scalar(select(func.count()).select_from(Backtest)),
                       "experiments": session.scalar(select(func.count()).select_from(Experiment)),
                       "paper_accounts": session.scalar(select(func.count()).select_from(PaperAccount)),
                       "assets_with_data": len(last_bar)},
            "backtests": backtests, "paper": papers, "jobs": jobs, "experiments": experiments,
            "data": {"fresh_assets": fresh, "stale_assets": stale_assets[:50], "stale_assets_total": len(stale_assets),
                     "stale_series": stale_series[:50], "stale_series_total": len(stale_series),
                     "rule": f"daily assets: more than {DAILY_GRACE_BUSINESS_DAYS} business days behind the last "
                             f"complete session; series: {SERIES_GRACE_DAYS} calendar days by frequency"}}
