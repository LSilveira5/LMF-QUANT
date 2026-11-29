"""Scalar series (macro, rates, FX): catalog, search, registration, observations, lineage."""

from datetime import date, timedelta

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from lmf_quant.core.errors import DataUnavailableError, NotFoundError, ValidationError
from lmf_quant.data.registry import default_registry
from lmf_quant.data.series import SeriesFrequency
from lmf_quant.data.series_quality import series_quality
from lmf_quant.data.service import MarketDataService, _today
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import DataIngestion, DataSeries, SeriesObservation, SeriesRevision
from lmf_quant.database.session import get_session

router = APIRouter(tags=["series"])


def series_out(r: DataSeries, obs_count: int | None = None) -> dict:
    return {"code": r.code, "provider": r.provider_code, "source_id": r.source_id, "name": r.name,
            "description": r.description, "unit": r.unit, "frequency": r.frequency, "currency": r.currency,
            "country": r.country, "category": r.category, "publication_lag_days": r.publication_lag_days,
            "period_based": r.period_based, "notes": r.notes, "metadata": r.metadata_,
            "first_observation": r.first_observation, "last_observation": r.last_observation,
            "last_retrieved_at": r.last_retrieved_at, "observations": obs_count, "registered": True}


class SeriesRegister(BaseModel):
    provider: str = Field(..., examples=["fred"])
    source_id: str = Field(..., examples=["DGS10"])
    code: str | None = Field(None, description="Platform code; defaults to PROVIDER:SOURCE_ID")


@router.get("/series")
def list_series(search: str | None = None, category: str | None = None, session: Session = Depends(get_session)):
    """Registered series; with ``search``, also matching series the providers offer but that are
    not registered yet (FRED text search requires LMF_FRED_API_KEY)."""
    counts = dict(session.execute(select(SeriesObservation.series_id, func.count()).group_by(SeriesObservation.series_id)).all())
    rows = [series_out(r, counts.get(r.id, 0)) for r in repo.list_data_series(session)]
    if category:
        rows = [r for r in rows if r["category"] == category]
    if not search:
        return rows
    q = search.lower()
    hits = [r for r in rows if q in r["code"].lower() or q in r["name"].lower() or q in (r["description"] or "").lower()
            or q == r["source_id"].lower()]
    known = {(r["provider"], r["source_id"]) for r in rows}
    for p in default_registry().series_providers():
        for info in p.search_series(search):
            if (info.provider, info.source_id) not in known:
                hits.append({**info.to_dict(), "registered": False})
                known.add((info.provider, info.source_id))
    return hits


@router.post("/series", status_code=201)
def register_series(body: SeriesRegister, session: Session = Depends(get_session)):
    """Register a series. Metadata comes from the provider; if the provider cannot describe it,
    it must at least return observations - nothing is registered from guesses."""
    provider = default_registry().get(body.provider)
    if not provider.supports_series:
        raise ValidationError(f"Provider '{body.provider}' does not provide series.")
    existing = session.scalar(select(DataSeries).where(DataSeries.provider_code == body.provider,
                                                       DataSeries.source_id == body.source_id))
    if existing:
        return series_out(existing)
    info = provider.series_info(body.source_id)
    if info is None:
        probe = provider.fetch_series(body.source_id, _today() - timedelta(days=3650), _today())
        if probe.empty:
            raise DataUnavailableError(f"{provider.name} returned no data for '{body.source_id}'.")
        freq = pd_infer_frequency(probe.index)
        row = DataSeries(code=(body.code or f"{body.provider}:{body.source_id}").upper(), provider_code=body.provider,
                         source_id=body.source_id, name=body.source_id, unit="unknown", frequency=freq,
                         category="other", metadata_={"metadata": "not provided by source; unit unknown"})
    else:
        row = DataSeries(code=(body.code or info.code).upper(), provider_code=info.provider, source_id=info.source_id,
                         name=info.name, description=info.description, unit=info.unit, frequency=info.frequency.value,
                         currency=info.currency, country=info.country, category=info.category,
                         publication_lag_days=info.publication_lag_days, period_based=info.period_based,
                         notes=info.notes, metadata_=info.extra or {})
    session.add(row)
    session.commit()
    return series_out(row)


def pd_infer_frequency(index) -> str:
    import pandas as pd

    gaps = pd.Series(pd.DatetimeIndex(index)).diff().dt.days.dropna()
    if gaps.empty:
        return SeriesFrequency.IRREGULAR.value
    med = float(gaps.median())
    for limit, f in ((4, "D"), (10, "W"), (40, "M"), (120, "Q"), (400, "A")):
        if med <= limit:
            return f
    return SeriesFrequency.IRREGULAR.value


def _row(session: Session, code: str) -> DataSeries:
    r = repo.get_data_series(session, code)
    if r is None:
        raise NotFoundError(f"Series '{code}' not found")
    return r


@router.get("/series/{code}")
def get_series(code: str, session: Session = Depends(get_session)):
    r = _row(session, code)
    ingestions = session.scalars(select(DataIngestion).where(DataIngestion.data_series_id == r.id)
                                 .order_by(DataIngestion.started_at.desc()).limit(50)).all()
    revisions = session.scalar(select(func.count()).select_from(SeriesRevision).where(SeriesRevision.series_id == r.id))
    n = session.scalar(select(func.count()).select_from(SeriesObservation).where(SeriesObservation.series_id == r.id))
    return {**series_out(r, n), "revisions": revisions,
            "lineage": [{"provider": i.provider_code, "source_id": i.source_id, "requested_start": i.requested_start,
                         "requested_end": i.requested_end, "rows": i.rows, "status": i.status,
                         "transformation": i.transformation, "retrieved_at": i.finished_at} for i in ingestions]}


@router.get("/series/{code}/observations")
def series_observations(code: str, start_date: date, end_date: date, refresh: bool = Query(True),
                        session: Session = Depends(get_session)):
    svc = MarketDataService(session)
    r = _row(session, code)
    df = svc.load_series(r.code, start_date, end_date, ensure=refresh)
    session.commit()
    revisions = session.scalar(select(func.count()).select_from(SeriesRevision).where(SeriesRevision.series_id == r.id))
    q = series_quality(df["value"], r.frequency, r.unit, svc.today, revisions)
    return {"series": series_out(r, len(df)), "quality": q.to_dict(),
            "data": [{"date": d.date().isoformat(), "value": float(v),
                      "period_end": pe.isoformat() if pe is not None and pe == pe else None,
                      "retrieved_at": ra} for d, v, pe, ra in zip(df.index, df["value"], df["period_end"],
                                                                  df["retrieved_at"], strict=True)]}
