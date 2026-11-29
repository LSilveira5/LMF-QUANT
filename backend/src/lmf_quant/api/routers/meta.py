from datetime import UTC, date, datetime

import pandas as pd
from fastapi import APIRouter, Depends
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from lmf_quant.api.schemas import ProviderOut
from lmf_quant.core.errors import NotFoundError
from lmf_quant.core.version import APP_VERSION, ENGINE_VERSION
from lmf_quant.data.registry import default_registry
from lmf_quant.data.series_quality import series_quality
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import (
    Asset,
    AssetSource,
    DataIngestion,
    DataProvider,
    DataQualityReport,
    PriceBar,
    SeriesObservation,
    SeriesRevision,
    SourceBar,
)
from lmf_quant.database.session import get_session

router = APIRouter(tags=["meta"])

BENCHMARK_CATEGORIES = {"rates", "inflation"}


@router.get("/health")
def health(session: Session = Depends(get_session)):
    session.execute(text("SELECT 1"))
    return {"status": "ok", "app_version": APP_VERSION, "engine_version": ENGINE_VERSION}


@router.get("/metrics/definitions")
def metric_definitions():
    """Formula, unit and annualization of every reported metric (shown when a metric is clicked)."""
    from lmf_quant.analytics.definitions import ALIASES, DEFINITIONS
    from lmf_quant.core.enums import Frequency

    return {"definitions": DEFINITIONS, "aliases": ALIASES,
            "periods_per_year": {f.value: f.periods_per_year for f in Frequency}}


@router.get("/dashboard")
def dashboard(session: Session = Depends(get_session)):
    """Recent work, running jobs, paper accounts and the freshness of the stored data."""
    from lmf_quant.data.service import _today
    from lmf_quant.services.dashboard import summary

    return summary(session, _today())


@router.get("/providers", response_model=list[ProviderOut])
def list_providers(session: Session = Depends(get_session)):
    from lmf_quant.data.licensing import license_info

    rows = session.scalars(select(DataProvider).order_by(DataProvider.code)).all()
    return [ProviderOut.model_validate(p).model_copy(update={"license": license_info(p.code)}) for p in rows]


@router.get("/providers/{code}/capabilities")
def provider_capabilities(code: str, session: Session = Depends(get_session)):
    p = repo.get_provider(session, code)
    if p is None:
        raise NotFoundError(f"Provider '{code}' not found")
    return p.capabilities


@router.get("/benchmarks")
def list_benchmarks(session: Session = Depends(get_session)):
    """Benchmarks are datasets: any registered asset, or a rate/inflation series that can be
    turned into a growth index. Nothing is hardcoded in the UI."""
    series = [{"code": s.code, "name": s.name, "type": "series", "currency": s.currency, "provider": s.provider_code,
               "unit": s.unit, "frequency": s.frequency, "suggested": s.code in ("CDI", "SELIC", "IPCA")}
              for s in repo.list_data_series(session)
              if s.category in BENCHMARK_CATEGORIES and s.unit in ("percent_per_business_day", "percent_per_year_act360",
                                                                     "percent_change", "index")]
    assets = [{"code": a.symbol, "name": a.name, "type": "asset", "currency": a.currency,
               "asset_class": a.asset_class, "suggested": bool((a.metadata_ or {}).get("benchmark"))}
              for a in session.scalars(select(Asset).order_by(Asset.symbol))]
    return sorted(series + assets, key=lambda b: (not b.get("suggested", False), b["type"], b["code"]))


@router.get("/data-sources")
def data_sources(session: Session = Depends(get_session)):
    """Every provider and every stored dataset with coverage, freshness and quality."""
    live = {p.code: p for p in default_registry().all()}
    providers = []
    for p in session.scalars(select(DataProvider).order_by(DataProvider.code)):
        impl = live.get(p.code)
        providers.append({"code": p.code, "name": p.name, "kinds": (p.capabilities or {}).get("kinds", []),
                          "requires_api_key": p.requires_api_key,
                          "configured": (impl.is_configured() if impl else p.code == "csv"),
                          "notes": p.notes})

    bar_stats = {r.asset_id: r for r in session.execute(
        select(PriceBar.asset_id, func.count().label("rows"), func.min(PriceBar.ts).label("first"),
               func.max(PriceBar.ts).label("last"), func.max(PriceBar.ingested_at).label("retrieved"))
        .group_by(PriceBar.asset_id)).all()}
    latest_q = {}
    for q in session.scalars(select(DataQualityReport).order_by(DataQualityReport.created_at)):
        latest_q[q.asset_id] = q
    datasets = []
    for a in session.scalars(select(Asset).order_by(Asset.symbol)):
        st = bar_stats.get(a.id)
        q = latest_q.get(a.id)
        datasets.append({"kind": "bars", "code": a.symbol, "name": a.name, "provider": a.provider.code if a.provider else None,
                         "source_id": a.provider_symbol, "role": "primary", "asset_class": a.asset_class, "frequency": "1d",
                         "currency": a.currency, "rows": st.rows if st else 0,
                         "first": st.first.date().isoformat() if st else None,
                         "last": st.last.date().isoformat() if st else None,
                         "last_retrieved_at": st.retrieved if st else None,
                         "quality": {"score": q.score, "completeness": q.report.get("completeness"),
                                     "alerts": q.report.get("alerts", [])} if q else None})
    names = {a.id: a for a in session.scalars(select(Asset))}
    for r in session.execute(
            select(SourceBar.asset_id, DataProvider.code, AssetSource.provider_symbol, AssetSource.alias,
                   func.count().label("rows"), func.min(SourceBar.ts).label("first"), func.max(SourceBar.ts).label("last"),
                   func.max(SourceBar.ingested_at).label("retrieved"))
            .join(DataProvider, DataProvider.id == SourceBar.provider_id)
            .join(AssetSource, (AssetSource.asset_id == SourceBar.asset_id) & (AssetSource.provider_id == SourceBar.provider_id))
            .group_by(SourceBar.asset_id, DataProvider.code, AssetSource.provider_symbol, AssetSource.alias)).all():
        a = names[r.asset_id]
        datasets.append({"kind": "bars", "code": a.symbol, "name": a.name, "provider": r.code, "source_id": r.provider_symbol,
                         "role": "secondary", "alias": r.alias, "asset_class": a.asset_class, "frequency": "1d",
                         "currency": a.currency, "rows": r.rows, "first": r.first.date().isoformat(),
                         "last": r.last.date().isoformat(), "last_retrieved_at": r.retrieved, "quality": None})
    counts = dict(session.execute(select(SeriesObservation.series_id, func.count()).group_by(SeriesObservation.series_id)).all())
    revs = dict(session.execute(select(SeriesRevision.series_id, func.count()).group_by(SeriesRevision.series_id)).all())
    today = datetime.now(UTC).date()
    for s in repo.list_data_series(session):
        obs = repo.load_series_observations(session, s.id, date(1900, 1, 1), today) if counts.get(s.id) else None
        q = series_quality(obs["value"] if obs is not None else pd.Series(dtype=float), s.frequency, s.unit, today,
                           revs.get(s.id, 0))
        datasets.append({"quality": {"score": q.score, "completeness": q.completeness, "fresh": q.fresh,
                                     "days_since_last": q.days_since_last, "alerts": q.warnings},
                         "kind": "series", "code": s.code, "name": s.name, "provider": s.provider_code,
                         "source_id": s.source_id, "category": s.category, "frequency": s.frequency,
                         "currency": s.currency, "unit": s.unit, "rows": counts.get(s.id, 0),
                         "first": s.first_observation, "last": s.last_observation,
                         "last_retrieved_at": s.last_retrieved_at, "revisions": revs.get(s.id, 0)})
    last_ingestions = session.scalar(select(func.max(DataIngestion.finished_at)))
    return {"providers": providers, "datasets": datasets, "last_ingestion_at": last_ingestions}
