from datetime import date, timedelta

from fastapi import APIRouter, Depends, Response
from sqlalchemy.orm import Session

from lmf_quant.api.schemas import AssetCreate, AssetOut, AssetUpdate
from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import AmbiguousSymbolError, NotFoundError, ValidationError
from lmf_quant.data.registry import default_registry
from lmf_quant.data.service import MarketDataService, _today
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset
from lmf_quant.database.session import get_session
from lmf_quant.services import instruments
from lmf_quant.services.assets import register_asset

router = APIRouter(prefix="/assets", tags=["assets"])


def to_out(a: Asset, session: Session | None = None, merged: bool = False) -> AssetOut:
    out = AssetOut.model_validate(a)
    out.provider_code = a.provider.code if a.provider else None
    out.is_benchmark = bool((a.metadata_ or {}).get("benchmark"))
    if session is not None:
        out.sources = [{"provider": r.provider.code, "provider_symbol": r.provider_symbol, "role": r.role,
                        "price_basis": r.price_basis, "alias": r.alias} for r in repo.asset_sources(session, a)
                       if r.role != "events"]   # events-only sources (data.events_only) are internal: not shown
    out.merged = merged
    out.synthetic = _synthetic(a, session)
    return out


def _synthetic(a: Asset, session: Session | None) -> dict | None:
    """B4.2b: label of a synthetic instrument (``fixed_income.synthetic.descriptor``); None for every other listing."""
    from lmf_quant.database.models import FixedIncomeTerms
    from lmf_quant.fixed_income.synthetic import descriptor

    if descriptor(a.metadata_) is None:
        return None
    terms = session.get(FixedIncomeTerms, a.id) if session is not None else None
    return descriptor(a.metadata_, terms.maturity_date if terms is not None else None)


@router.get("", response_model=list[AssetOut])
def list_assets(session: Session = Depends(get_session)):
    out = [to_out(a, session) for a in repo.list_assets(session)]
    session.commit()  # primary source rows created on demand for older assets
    return out


@router.get("/{symbol}", response_model=AssetOut)
def get_asset(symbol: str, session: Session = Depends(get_session)):
    a = repo.get_asset_by_symbol(session, symbol)
    if a is None:
        raise NotFoundError(f"Asset '{symbol}' not found")
    out = to_out(a, session)
    session.commit()
    return out


@router.get("/{symbol}/identity")
def identity(symbol: str, as_of: date | None = None, session: Session = Depends(get_session)):
    """Listing identity: security (ISIN, domicile, fund currency, classification with source), venue,
    calendar, trading currency and price scale, identifier history, other listings of the same
    security and provider symbols. ``symbol`` accepts TICKER, TICKER:MIC or a former ticker;
    ``as_of`` resolves the ticker HISTORICALLY on that date (the listing that carried it then; DATA NOT
    AVAILABLE when none did - no fallback to another time); without it, a current lookup. An ambiguous
    ticker is an error (422). A symbol no listing ever carried is 404, with or without ``as_of``."""
    try:
        a = repo.get_asset_by_symbol(session, symbol, as_of)
    except AmbiguousSymbolError:
        raise
    except ValidationError as exc:          # never registered (historical lookup): 404, the previous contract
        raise NotFoundError(f"Asset '{symbol}' not found") from exc
    if a is None:
        raise NotFoundError(f"Asset '{symbol}' not found")
    return instruments.identity(session, a)


@router.get("/{symbol}/crosscheck")
def crosscheck(symbol: str, start_date: date | None = None, end_date: date | None = None,
               download: bool = True, session: Session = Depends(get_session)):
    """Compare the asset's secondary sources with its primary source (same price basis).
    Downloads missing data of every source for the period unless ``download=false``."""
    a = repo.get_asset_by_symbol(session, symbol)
    if a is None:
        raise NotFoundError(f"Asset '{symbol}' not found")
    end = end_date or _today() - timedelta(days=1)
    start = start_date or end - timedelta(days=365)
    out = MarketDataService(session).crosscheck(a, Frequency.D1, start, end, download=download)
    session.commit()
    return out


@router.post("", response_model=AssetOut, status_code=201)
def create_asset(body: AssetCreate, response: Response, session: Session = Depends(get_session)):
    """Register an asset. Missing metadata is filled from the provider; the provider must
    confirm that the symbol exists (no asset is created from guesses).

    One asset per instrument: if the instrument is already registered (same symbol without
    provider suffix, same exchange and currency), the provider is ADDED AS A SOURCE of that
    asset (HTTP 200, ``merged: true``) instead of creating a duplicate. Secondary sources are
    used to cross-check and to fill sessions missing at the primary source."""
    asset, merged = register_asset(session, body, default_registry())
    session.commit()
    session.refresh(asset)
    if merged:
        response.status_code = 200
    return to_out(asset, session, merged=merged)


@router.patch("/{symbol}", response_model=AssetOut)
def update_asset(symbol: str, body: AssetUpdate, session: Session = Depends(get_session)):
    """Correct asset metadata. Price data is not touched."""
    a = repo.get_asset_by_symbol(session, symbol)
    if a is None:
        raise NotFoundError(f"Asset '{symbol}' not found")
    changes = body.model_dump(exclude_unset=True)
    if "benchmark" in changes:
        bench = repo.get_asset_by_symbol(session, changes.pop("benchmark") or "")
        a.default_benchmark_id = bench.id if bench else None
    if "asset_class" in changes and changes["asset_class"] is not None:
        changes["asset_class"] = changes["asset_class"].value
    for k, v in changes.items():
        setattr(a, k, v)
    session.commit()
    session.refresh(a)
    return to_out(a, session)
