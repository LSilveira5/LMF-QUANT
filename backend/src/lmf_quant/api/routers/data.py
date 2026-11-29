from datetime import UTC, date, datetime
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, UploadFile
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy.orm import Session

from lmf_quant.api.limits import read_upload
from lmf_quant.api.routers.assets import to_out
from lmf_quant.api.schemas import IngestRequest
from lmf_quant.config import get_settings
from lmf_quant.core.enums import AssetClass, Frequency, InstrumentType, PriceAdjustment
from lmf_quant.core.errors import NotFoundError, ValidationError
from lmf_quant.data.adjustments import apply_price_adjustment, split_adjust
from lmf_quant.data.calendars import listing_timezone, venue_info
from lmf_quant.data.csv_structured import CsvSpec, file_sha256, split_adjust_checked
from lmf_quant.data.normalization import normalize_bars
from lmf_quant.data.providers.csv_provider import parse_csv
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, DataIngestion
from lmf_quant.database.session import get_session
from lmf_quant.services.csv_import import import_structured_csv

router = APIRouter(prefix="/data", tags=["data"])


def _asset(session: Session, symbol: str) -> Asset:
    a = repo.get_asset_by_symbol(session, symbol)
    if a is None:
        raise NotFoundError(f"Asset '{symbol}' not found")
    return a


@router.post("/ingest")
def ingest(body: IngestRequest, session: Session = Depends(get_session)):
    """Download missing data for an asset (only the uncovered part of the period)."""
    asset = _asset(session, body.symbol)
    svc = MarketDataService(session)
    summary = svc.ensure_bars(asset, body.frequency, body.start_date, body.end_date)
    if body.frequency == Frequency.D1:     # audit rt8 H1: cross-venue copies are re-evaluated on every ingest (idempotent)
        svc.refresh_cross_venue_copy(asset)
    quality = svc.quality(asset, body.frequency, body.start_date, body.end_date)
    session.commit()
    return {"ingestion": summary.__dict__, "quality": quality.to_dict()}


@router.get("/prices/{symbol}")
def prices(symbol: str, start_date: date, end_date: date, frequency: Frequency = Frequency.D1,
           session: Session = Depends(get_session)):
    """Stored bars. ``close`` is the provider close; ``tr_close`` is our total-return series."""
    asset = _asset(session, symbol)
    bars = MarketDataService(session).load_bars(asset, frequency, start_date, end_date)
    tr = apply_price_adjustment(bars, PriceAdjustment.TOTAL_RETURN).bars["close"] if len(bars) else bars["close"]
    return {
        "symbol": asset.symbol, "frequency": frequency.value, "rows": len(bars),
        "price_scale": float(getattr(asset, "price_scale", 1.0) or 1.0),   # rt9 L10: prices are AS STORED; x price_scale = currency
        "columns": ["ts", "open", "high", "low", "close", "adj_close", "tr_close", "volume", "dividends", "split_ratio"],
        "data": [
            [ts.isoformat(), *(None if v != v else v for v in (r.open, r.high, r.low, r.close, r.adj_close)),
             float(tr.loc[ts]), None if r.volume != r.volume else r.volume, r.dividends, r.split_ratio]
            for ts, r in bars.iterrows()
        ],
    }


@router.get("/quality/{symbol}")
def quality(symbol: str, start_date: date, end_date: date, frequency: Frequency = Frequency.D1,
            session: Session = Depends(get_session)):
    asset = _asset(session, symbol)
    return MarketDataService(session).quality(asset, frequency, start_date, end_date).to_dict()


@router.post("/import/structured", status_code=201)
def import_structured(
    file: UploadFile = File(..., description="CSV of daily bars of ONE listing"),
    ticker: str = Form(...),
    venue: str = Form(..., description="Listing venue MIC (XNYS, XNAS, ARCX, BVMF...), not the data source"),
    currency: str = Form(..., description="Trading currency as quoted (USD, BRL, GBp...)"),
    instrument_type: InstrumentType = Form(...),
    source: str = Form(..., description="Where the file came from (terminal/export, who, when)"),
    spec: str | None = Form(None, description="JSON CsvSpec: column mapping, date format, timezone, "
                                              "delimiter, decimal, prices_split_adjusted"),
    name: str | None = Form(None),
    isin: str | None = Form(None, description="ISIN of the security (share class) this listing trades"),
    session: Session = Depends(get_session),
):
    """Import a CSV as a formal source of a listing (TICKER:VENUE): explicit column mapping, venue time
    zone, SHA-256 of the file in the lineage and in dataset snapshots, original file kept. Nothing is
    filled; differing overlaps with stored bars are rejected."""
    try:
        csv_spec = CsvSpec.model_validate_json(spec) if spec else CsvSpec()
    except PydanticValidationError as exc:
        raise ValidationError(f"Invalid spec: {exc.errors()[:3]}") from None
    content = read_upload(file, get_settings().upload_max_bytes)
    out = import_structured_csv(session, content, file.filename or "upload.csv", csv_spec, ticker=ticker,
                                venue=venue, currency=currency, instrument_type=instrument_type, source=source,
                                name=name, isin=isin or None)
    if out.get("rows_written"):
        asset = session.get(Asset, out["listing_id"])
        first, last = out["report"]["first"], out["report"]["last"]
        out["quality"] = MarketDataService(session).quality(asset, Frequency.D1, date.fromisoformat(first),
                                                            date.fromisoformat(last)).to_dict()
    session.commit()
    return out


@router.post("/import", status_code=201)
def import_csv(
    file: UploadFile = File(..., description="CSV with Date,Open,High,Low,Close,Volume"),
    symbol: str = Form(...),
    currency: str = Form(...),
    name: str | None = Form(None),
    asset_class: AssetClass = Form(AssetClass.EQUITY),
    exchange: str = Form(""),
    timezone: str | None = Form(None, description="Declared zone; default: the venue's. Unknown venue without it "
                                                  "is an error (never assumed UTC)."),
    decimal: str = Form("."),
    prices_split_adjusted: bool = Form(True, description="False if prices are raw and a Splits column is provided"),
    session: Session = Depends(get_session),
):
    """Create (or extend) a CSV-backed asset. Rows are never interpolated; rejected rows are returned."""
    symbol = symbol.strip().upper()
    content = read_upload(file, get_settings().upload_max_bytes)
    existing = repo.get_asset_by_symbol(session, symbol)
    if existing is not None and venue_info(existing.exchange) is None:     # unknown venue: its declared zone
        timezone = listing_timezone(existing.exchange, timezone or existing.timezone)
    else:
        timezone = listing_timezone(existing.exchange if existing is not None else exchange, timezone)
    parsed = parse_csv(content, Frequency.D1, timezone=timezone, decimal=decimal)
    bars, norm = normalize_bars(parsed.bars)
    if not prices_split_adjusted:
        bars = split_adjust_checked(bars, split_adjust)
    if bars.empty:
        raise ValidationError("No valid rows in the CSV.")
    csv_provider = repo.get_provider(session, "csv")
    asset = repo.get_asset_by_symbol(session, symbol)
    if asset is None:
        asset = Asset(symbol=symbol, name=name, asset_class=asset_class.value, currency=currency.upper(),
                      exchange=exchange, timezone=timezone, provider_id=csv_provider.id,
                      provider_symbol=file.filename)
        session.add(asset)
        session.flush()
    elif asset.provider_id != csv_provider.id:
        raise ValidationError(f"Asset '{symbol}' exists with another provider; choose a new symbol.")
    written = repo.upsert_bars(session, asset.id, Frequency.D1.value, csv_provider.id, bars)
    sha = file_sha256(content)                   # the file identifies the data in the lineage and snapshots
    root = Path(get_settings().data_dir) / "imports"
    root.mkdir(parents=True, exist_ok=True)
    if not (root / f"{sha}.csv").exists():
        (root / f"{sha}.csv").write_bytes(content)
    meta = dict(asset.metadata_ or {})
    meta["csv_sources"] = [*meta.get("csv_sources", []), {
        "sha256": sha, "filename": file.filename, "stored_as": f"imports/{sha}.csv", "source": "not stated",
        "schema_version": "legacy-aliases", "rows": len(bars), "first": bars.index[0].date().isoformat(),
        "last": bars.index[-1].date().isoformat(), "imported_at": datetime.now(UTC).isoformat()}]
    asset.metadata_ = meta
    session.add(DataIngestion(asset_id=asset.id, provider_code="csv", frequency="1d", source_id=f"sha256:{sha}",
                              requested_start=bars.index[0].date(), requested_end=bars.index[-1].date(),
                              rows=written, status="success"))
    session.flush()
    session.refresh(asset)
    q = MarketDataService(session).quality(asset, Frequency.D1, bars.index[0].date(), bars.index[-1].date())
    session.commit()
    return {"asset": to_out(asset), "rows_written": written, "normalization": norm.to_dict(),
            "rejected_rows": parsed.rejected_rows, "warnings": parsed.warnings, "quality": q.to_dict()}
