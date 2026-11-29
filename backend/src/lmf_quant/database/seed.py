"""Idempotent reference data: providers, rate series and common benchmark indices."""

from __future__ import annotations

from sqlalchemy.orm import Session

from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.data.registry import default_registry
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, DataProvider, DataSeries

CSV_NOTES = (
    "User-supplied files. Required columns Date,Open,High,Low,Close,Volume; optional "
    "Adj Close, Dividends, Splits. No gap filling or interpolation is performed."
)

BENCHMARK_INDICES = [
    # symbol, provider_symbol, name, currency, exchange, timezone
    ("IBOV", "^BVSP", "Ibovespa", "BRL", "BVMF", "America/Sao_Paulo"),
    ("SP500", "^GSPC", "S&P 500", "USD", "XNYS", "America/New_York"),
    ("NASDAQ", "^IXIC", "NASDAQ Composite", "USD", "XNAS", "America/New_York"),
]


def seed_reference_data(session: Session) -> None:
    for p in default_registry().all():
        row = repo.get_provider(session, p.code) or DataProvider(code=p.code)
        row.name = p.name
        row.requires_api_key = p.capabilities.requires_api_key or p.requires_key
        caps = p.capabilities.to_dict()
        caps["kinds"] = [k for k, ok in (("bars", p.supports_bars), ("series", p.supports_series),
                                         ("curves", getattr(p, "supports_curves", False))) if ok]
        row.capabilities = caps
        row.rate_limit_per_minute = p.capabilities.rate_limit_per_minute
        row.notes = p.capabilities.notes
        session.add(row)
        for info in p.series_catalog():
            ds = repo.get_data_series(session, info.code) or DataSeries(code=info.code)
            ds.provider_code, ds.source_id, ds.name = info.provider, info.source_id, info.name
            ds.description, ds.unit, ds.frequency = info.description, info.unit, info.frequency.value
            ds.currency, ds.country, ds.category = info.currency, info.country, info.category
            ds.publication_lag_days, ds.period_based, ds.notes = info.publication_lag_days, info.period_based, info.notes
            ds.metadata_ = info.extra or {}
            session.add(ds)

    csv = repo.get_provider(session, "csv") or DataProvider(code="csv")
    csv.name = "CSV import"
    csv.capabilities = {"frequencies": {f.value: {"source": f.value, "max_lookback_days": None}
                                        for f in (Frequency.D1,)}}
    csv.notes = CSV_NOTES
    session.add(csv)

    model = repo.get_provider(session, "model") or DataProvider(code="model")
    model.name = "Mark-to-model (curve + fixed spread)"
    model.capabilities = {"kinds": ["bars"], "frequencies": {"1d": {"source": "1d", "max_lookback_days": None}}}
    model.notes = ("Daily prices of instruments without market quotes, computed by discounting their cash flows on "
                   "a stored zero curve plus the Z-spread fixed at issue. Model values, not market prices.")
    session.add(model)

    session.flush()

    yahoo = repo.get_provider(session, "yahoo")
    for symbol, psym, name, ccy, mic, tz in BENCHMARK_INDICES:
        if repo.get_asset_by_symbol(session, symbol) is None:
            session.add(Asset(
                symbol=symbol, name=name, asset_class=AssetClass.INDEX.value, market=ccy[:2],
                currency=ccy, exchange=mic, timezone=tz, provider_id=yahoo.id,
                provider_symbol=psym, metadata_={"benchmark": True},
            ))
    session.flush()
