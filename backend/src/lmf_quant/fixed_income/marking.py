"""Mark-to-model price series for instruments without market quotes.

Model: on every date d with a stored zero curve, price = sum of the remaining cash flows
discounted on the curve of d plus a constant Z-spread s0 fixed at issue:

    s0 = Z-spread that reproduces, on the curve of the issue date, the price implied by the
         contracted issue yield (``issue_yield_pct``).

So the spread over the curve (credit/liquidity) stays constant and all price variation comes
from the curve. Holding to maturity therefore returns exactly the contracted yield (the model
price converges to the redemption value), whatever the curve did in between.

The series is stored as daily bars of the asset under the ``model`` provider:
close = model price (dirty, per bond), dividends = coupons on their payment dates, and a
final bar on the maturity date with the redemption value. The ingestion records the curve, the
spread and the method. Backtests warn that these are model values, not market prices.
Currently: Brazilian prefixed (PRE) instruments on BR_PRE.

Synthetic index-linked instruments (indexer CDI or IPCA, ``terms.metadata.synthetic``) are marked by ACCRUAL of the
published index instead (``mark_indexed``; method and point-in-time rules in ``fixed_income.synthetic``): same
storage (``model`` provider bars, an ingestion with the lineage, ``asset.metadata.model``), plus
``model.synthetic = True`` and the index series, its publication rule and a hash of the observations used.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import DataIngestion, PriceBar, YieldCurvePoint
from lmf_quant.fixed_income import service as fi
from lmf_quant.fixed_income import synthetic as syn
from lmf_quant.fixed_income.pricing import price
from lmf_quant.fixed_income.zero_curve import pv, z_spread

log = logging.getLogger(__name__)
SUPPORTED_INDEXERS = {"PRE"}            # curve-based marking; synthetic CDI / IPCA: ``mark_indexed``


def mark_to_model(session: Session, symbol: str) -> dict:
    asset, terms, inst = fi.load(session, symbol)
    meta = terms.metadata_ or {}
    if meta.get("synthetic"):
        return mark_indexed(session, symbol)
    issue, y_issue = terms.issue_date, meta.get("issue_yield_pct")
    if issue is None or y_issue is None:
        raise DataUnavailableError("DATA NOT AVAILABLE: mark-to-model needs the issue date and the contracted issue "
                                   "yield (issue_yield_pct).")
    if (inst.indexer or "PRE") not in SUPPORTED_INDEXERS or inst.country != "BR":
        raise DataUnavailableError(f"DATA NOT AVAILABLE: mark-to-model is implemented for Brazilian prefixed "
                                   f"instruments; {inst.indexer} is not supported yet.")
    code = fi.CURVE_FOR_INDEXER["PRE"]

    # spread fixed at issue
    curve_date, curve = fi.zero_curve_on(session, code, issue)
    if (issue - curve_date).days > fi.STALE_CURVE_DAYS:
        raise DataUnavailableError(f"DATA NOT AVAILABLE: no {code} curve within {fi.STALE_CURVE_DAYS} days before "
                                   f"the issue date {issue} (latest {curve_date}).")
    _, du, amounts, fs, _ = fi.flows_du(inst, issue)
    issue_price = price(fs, float(y_issue) / 100.0)
    s0 = z_spread(curve, du, amounts, issue_price)

    dates = session.scalars(select(YieldCurvePoint.date).distinct().where(
        YieldCurvePoint.curve_code == code, YieldCurvePoint.date >= issue,
        YieldCurvePoint.date < inst.maturity).order_by(YieldCurvePoint.date)).all()
    rows, missing, short_end, coupons = [], [], 0, {f.date: f.amount for f in inst.schedule() if f.kind == "coupon"}
    prev = issue
    for d in dates:
        try:
            cd, c = fi.zero_curve_on(session, code, d)
            _, du, amounts, _, _ = fi.flows_du(inst, d)
            value = pv(c, du, amounts, s0)
        except DataUnavailableError:
            missing.append(d)
            continue
        short_end += int(c.uses_short_end(du))
        div = sum(a for cdate, a in coupons.items() if prev < cdate <= d)
        rows.append((d, value, div))
        prev = d
    if not rows:
        raise DataUnavailableError(f"DATA NOT AVAILABLE: no {code} curve dates between {issue} and {inst.maturity}.")
    redemption = next(f.amount for f in inst.schedule() if f.kind == "principal")
    last_curve = session.scalar(select(YieldCurvePoint.date).where(YieldCurvePoint.curve_code == code)
                                .order_by(YieldCurvePoint.date.desc()).limit(1))
    if inst.maturity <= last_curve:
        rows.append((inst.maturity, redemption, sum(a for cdate, a in coupons.items() if prev < cdate <= inst.maturity)))

    idx = pd.DatetimeIndex([pd.Timestamp(r[0], tz="UTC") for r in rows], name="ts")
    close = np.array([r[1] for r in rows])
    bars = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "adj_close": np.nan,
                         "volume": np.nan, "dividends": [r[2] for r in rows], "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]

    model_provider = repo.get_provider(session, "model")
    session.execute(delete(PriceBar).where(PriceBar.asset_id == asset.id))
    session.execute(delete(DataIngestion).where(DataIngestion.asset_id == asset.id))
    repo.upsert_bars(session, asset.id, "1d", model_provider.id, bars)
    how = (f"mark-to-model: cash flows discounted on {code} (flat-forward, short end flat) + Z-spread "
           f"{s0 * 1e4:.2f} bp fixed at issue {issue} from issue yield {float(y_issue):.4f}% a.a.")
    session.add(DataIngestion(asset_id=asset.id, provider_code="model", frequency="1d", requested_start=rows[0][0],
                              requested_end=rows[-1][0], rows=len(rows), status="success", source_id=code,
                              finished_at=datetime.now(UTC), transformation=how))
    asset.provider_id, asset.provider_symbol = model_provider.id, asset.symbol
    asset.metadata_ = {**(asset.metadata_ or {}), "price_basis": "model", "executable_quotes": False,
                       "model": {"curve": code, "z_spread_bps": s0 * 1e4, "issue_date": issue.isoformat(),
                                 "issue_yield_pct": float(y_issue), "method": how}}
    session.flush()
    return {"symbol": asset.symbol, "curve": code, "z_spread_bps": s0 * 1e4, "bars": len(rows),
            "first": rows[0][0].isoformat(), "last": rows[-1][0].isoformat(),
            "bars_using_short_end_convention": short_end,
            "dates_without_price": [d.isoformat() for d in missing[:20]], "method": how}


def _store_model_bars(session: Session, asset, rows: list[tuple], source_id: str, how: str, model: dict) -> None:
    """Replace the asset's bars by the model bars ``rows`` = [(date, value, dividends)] and record the ingestion."""
    idx = pd.DatetimeIndex([pd.Timestamp(r[0], tz="UTC") for r in rows], name="ts")
    close = np.array([r[1] for r in rows])
    bars = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "adj_close": np.nan,
                         "volume": np.nan, "dividends": [r[2] for r in rows], "split_ratio": 1.0},
                        index=idx)[BAR_COLUMNS]
    model_provider = repo.get_provider(session, "model")
    session.execute(delete(PriceBar).where(PriceBar.asset_id == asset.id))
    session.execute(delete(DataIngestion).where(DataIngestion.asset_id == asset.id))
    repo.upsert_bars(session, asset.id, "1d", model_provider.id, bars)
    session.add(DataIngestion(asset_id=asset.id, provider_code="model", frequency="1d", requested_start=rows[0][0],
                              requested_end=rows[-1][0], rows=len(rows), status="success", source_id=source_id,
                              finished_at=datetime.now(UTC), transformation=how))
    asset.provider_id, asset.provider_symbol = model_provider.id, asset.symbol
    asset.metadata_ = {**(asset.metadata_ or {}), "price_basis": "model", "executable_quotes": False, "model": model}
    session.flush()


def mark_indexed(session: Session, symbol: str, today=None, *, cancel_check=None, stage_hook=None) -> dict:
    """Accrual series of a synthetic CDI / IPCA+ instrument from the BCB index published at each date
    (``fixed_income.synthetic``). Downloads the uncovered part of the index series first (live service).
    ``cancel_check`` / ``stage_hook``: those of the caller's data service (a backtest job's re-mark), handed to the index
    download (``MarketDataService.ensure_series``) - a cancel stops it, also while it waits for the series lock."""
    from lmf_quant.data.availability import publication_of
    from lmf_quant.data.service import MarketDataService

    asset, terms, inst = fi.load(session, symbol)
    t = syn.IndexedTerms.from_metadata(terms.metadata_ or {}, terms.issue_date, terms.maturity_date,
                                       terms.face_value)
    svc = MarketDataService(session, today=today) if today else MarketDataService(session)
    svc.cancel_check, svc.stage_hook = cancel_check, stage_hook
    if t.indexer == "PRE":
        return _mark_prefixed(session, asset, t, svc.today)
    code = syn.INDEX_SERIES[t.indexer]
    start = t.issue - timedelta(days=40 if t.indexer == "CDI" else 150)   # the last value published before issue
    end = min(t.maturity, svc.today)
    update = svc.ensure_series(code, start, end)       # a hole INSIDE the stored history raises ProviderError
    update_failed = update.get("update_failed")         # only the tail failed: the stored data stay usable
    obs = svc.load_series(code, start, end, ensure=False)["value"].sort_index()
    row = svc.data_series(code)
    pub = publication_of(row)
    series = syn.accrual(t, syn.bar_dates(t.issue, t.maturity, end), obs, pub)
    if series.stopped and update_failed:
        series.stopped += f" (index update failed: {update_failed})"
    if not series.dates:
        raise DataUnavailableError(f"DATA NOT AVAILABLE: no {code} observation published between the issue date "
                                   f"{t.issue} and {end} ({series.stopped or 'no business day'}).")
    redemption = None
    if series.dates[-1] == t.maturity and series.projected[-1]:
        redemption = syn.redemption_check(t, obs, series.values[-1], series.projected[-1])
    rows = [(d, v, 0.0) for d, v in zip(series.dates, series.values, strict=True)]
    used = series.observations_used
    unit = "business day(s)" if t.indexer == "CDI" else "month(s)"
    projection = ("each business day whose CDI is not yet published at the bar (by the rule) accrues at the last "
                  "published CDI; a CDI that should be published but is missing from the database stops the series"
                  if t.indexer == "CDI" else
                  "each month whose IPCA is not yet published at the bar (by the rule) uses the last published monthly "
                  "IPCA, pro rata in business days between 15ths (NOT the ANBIMA projection); replaced at "
                  "publication; an IPCA that should be published but is missing from the database stops the series")
    how = (f"synthetic accrual: {t.label} on {code} ({row.provider_code} SGS {row.source_id}, {row.unit}), "
           f"bullet, face {t.face:g}, issue {t.issue}; point in time at {syn.VALUATION_INSTANT} with publication "
           f"rule {pub.describe()}; projection: {projection}")
    model = {"synthetic": True, "method": how, "indexer": t.indexer, "rate_label": t.label,
             "issue_date": t.issue.isoformat(), "cdi_mode": t.cdi_mode, "cdi_pct": t.cdi_pct,
             "spread_pct": t.spread_pct, "valuation_instant": syn.VALUATION_INSTANT,
             "projection_rule": projection, "assumptions": list(syn.ASSUMPTIONS),
             "index_series": {"code": code, "provider": row.provider_code, "source_id": row.source_id,
                              "unit": row.unit, "publication": pub.record(),
                              "first_observation": obs.index[0].date().isoformat() if used else None,
                              "last_observation_used": obs.index[used - 1].date().isoformat() if used else None,
                              "observations_used": used, "observations_hash": syn.observations_hash(obs, used)},
             "bars_with_projection": int(sum(1 for p in series.projected if p)),
             "max_projected": f"{max(series.projected)} {unit}", "stopped": series.stopped,
             "redemption_projected": redemption, "index_update_failed": update_failed}
    _store_model_bars(session, asset, rows, code, how, model)
    return {"symbol": asset.symbol, "synthetic": True, "rate_label": t.label, "index": code, "bars": len(rows),
            "first": rows[0][0].isoformat(), "last": rows[-1][0].isoformat(),
            "matured": rows[-1][0] == t.maturity, "bars_with_projection": model["bars_with_projection"],
            "max_projected": model["max_projected"], "stopped": series.stopped,
            "redemption_projected": redemption, "index_update_failed": update_failed,
            "calendar_mismatches": [d.isoformat() for d in series.calendar_mismatches[:20]], "method": how}


def _mark_prefixed(session: Session, asset, t: syn.IndexedTerms, today) -> dict:
    """B4.2b: bars of a prefixed synthetic (``SYNTHETIC_PRE``, ``synthetic.pre_accrual``): business days from the issue to
    min(maturity, today). No index series, nothing published or projected; same storage and lineage keys as the CDI / IPCA+
    marks (``index_series`` None)."""
    end = min(t.maturity, today)
    series = syn.pre_accrual(t, syn.bar_dates(t.issue, t.maturity, end))
    if not series.dates:
        raise DataUnavailableError(f"DATA NOT AVAILABLE: no business day between the issue date {t.issue} and {end}.")
    rows = [(d, v, 0.0) for d, v in zip(series.dates, series.values, strict=True)]
    projection = "none: a prefixed rate needs no published index (every term is known at the issue date)"
    how = (f"synthetic accrual: {t.label} prefixed, exponential in national business days (BUS/252, calendar as known at "
           f"each bar), bullet, face {t.face:g}, issue {t.issue}; valued at {syn.VALUATION_INSTANT}; no index series")
    model = {"synthetic": True, "method": how, "indexer": "PRE", "rate_label": t.label, "issue_date": t.issue.isoformat(),
             "cdi_mode": None, "cdi_pct": None, "spread_pct": None, "rate_pct": t.rate_pct,
             "valuation_instant": syn.VALUATION_INSTANT, "projection_rule": projection,
             "assumptions": list(syn.ASSUMPTIONS), "index_series": None, "bars_with_projection": 0,
             "max_projected": "0 business day(s)", "stopped": None, "redemption_projected": None,
             "index_update_failed": None}
    _store_model_bars(session, asset, rows, "contract", how, model)
    return {"symbol": asset.symbol, "synthetic": True, "rate_label": t.label, "index": None, "bars": len(rows),
            "first": rows[0][0].isoformat(), "last": rows[-1][0].isoformat(), "matured": rows[-1][0] == t.maturity,
            "bars_with_projection": 0, "max_projected": "0 business day(s)", "stopped": None,
            "redemption_projected": None, "index_update_failed": None, "calendar_mismatches": [], "method": how}


def remark_all(session: Session) -> list[dict]:
    """Recompute every model-marked instrument (after the curves are rebuilt). One instrument failing (no data, the
    BCB unreachable, ...) is recorded as ``{"symbol", "error"}`` and the others continue; each mark runs in a
    savepoint, so a failure leaves that instrument's stored series as it was."""
    import httpx

    from lmf_quant.core.errors import LMFError
    from lmf_quant.database.models import Asset

    model = repo.get_provider(session, "model")
    out = []
    for a in session.scalars(select(Asset).where(Asset.provider_id == model.id)).all() if model else []:
        try:
            with session.begin_nested():
                out.append(mark_to_model(session, a.symbol))
        except (LMFError, httpx.HTTPError, OSError) as exc:
            log.warning("re-mark failed", extra={"symbol": a.symbol, "error": str(exc)})
            out.append({"symbol": a.symbol, "error": f"{type(exc).__name__}: {exc}"})
    return out
