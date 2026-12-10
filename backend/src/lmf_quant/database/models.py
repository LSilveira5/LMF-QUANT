"""SQLAlchemy ORM models.

Design notes
------------
* New asset classes only need a new ``asset_class`` value plus ``metadata``; no schema change.
* ``price_bars`` stores both the provider close and ``adj_close`` so that raw and adjusted
  series are never confused. What "raw" means depends on the provider (Yahoo's close is
  already split-adjusted) and is documented per provider in ``data_providers.notes``.
* Backtests store the complete config JSON plus hashes of config and dataset so any run can
  be reproduced and verified.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    DDL,
    BigInteger,
    CheckConstraint,
    Date,
    DateTime,
    Double,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    event,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSONB, list[Any]: JSONB}


class DataProvider(Base):
    __tablename__ = "data_providers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(50), unique=True)
    name: Mapped[str] = mapped_column(String(200))
    requires_api_key: Mapped[bool] = mapped_column(default=False)
    capabilities: Mapped[dict[str, Any]] = mapped_column(default=dict)
    rate_limit_per_minute: Mapped[int | None]
    notes: Mapped[str | None] = mapped_column(Text)


class Security(Base):
    """The ECONOMIC instrument (a company's share class, a fund, a crypto asset, a bond). One
    security can have several listings (``assets``): e.g. an Irish-domiciled ETF listed on LSE in
    USD and on Euronext Amsterdam in EUR. ``isin`` is the CURRENT ISIN; its history is in
    ``asset_identifiers``. ``classification`` (ETF, FII, FIAGRO, FIP, FIDC, ...) is only filled
    from a named classification source (``classification_source``), never inferred."""

    __tablename__ = "securities"
    __table_args__ = (Index("uq_securities_isin", "isin", unique=True, postgresql_where=text("isin IS NOT NULL")),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    isin: Mapped[str | None] = mapped_column(String(12))
    name: Mapped[str | None] = mapped_column(String(200))
    classification: Mapped[str | None] = mapped_column(String(30))
    classification_source: Mapped[str | None] = mapped_column(String(200))
    domicile_country: Mapped[str | None] = mapped_column(String(2))
    fund_currency: Mapped[str | None] = mapped_column(String(10))   # base/fund currency; not the trading currency
    metadata_: Mapped[dict[str, Any]] = mapped_column("metadata", default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    # the ISSUER (legal entity) of the security (phase B); linked explicitly with its source, never inferred
    company_id: Mapped[int | None] = mapped_column(ForeignKey("companies.id"), index=True)
    company_link_source: Mapped[str | None] = mapped_column(String(200))


class Asset(Base):
    """A LISTING: one tradable line of a security on a venue, in a trading currency; ``id`` is the
    listing_id. ``symbol`` is the CURRENT ticker, not an identity (history in
    ``asset_identifiers``; resolution in ``repositories.resolve_symbol``). ``exchange`` is the
    venue (MIC, or a crypto venue code). ``currency`` is the TRADING currency: prices as delivered
    x ``price_scale`` are in that currency (0.01 for lines quoted in pence). ``calendar`` is the
    venue's trading calendar. ``listed_at`` / ``delisted_at`` are active_from / active_to; the
    status is active unless delisted (``is_active``). Only one ACTIVE listing per (ticker, venue)."""

    __tablename__ = "assets"
    __table_args__ = (Index("uq_assets_active_symbol_exchange", "symbol", "exchange", unique=True,
                            postgresql_where=text("is_active")),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(50), index=True)
    name: Mapped[str | None] = mapped_column(String(200))
    asset_class: Mapped[str] = mapped_column(String(30))
    market: Mapped[str | None] = mapped_column(String(50))
    currency: Mapped[str] = mapped_column(String(10))
    exchange: Mapped[str] = mapped_column(String(50), default="")
    timezone: Mapped[str] = mapped_column(String(50))   # never defaulted to UTC (D3): declared or the venue's
    provider_id: Mapped[int | None] = mapped_column(ForeignKey("data_providers.id"))
    provider_symbol: Mapped[str | None] = mapped_column(String(50))
    default_benchmark_id: Mapped[int | None] = mapped_column(ForeignKey("assets.id"))
    listed_at: Mapped[date | None] = mapped_column(Date)
    delisted_at: Mapped[date | None] = mapped_column(Date)
    is_active: Mapped[bool] = mapped_column(default=True)
    metadata_: Mapped[dict[str, Any]] = mapped_column("metadata", default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    security_id: Mapped[int | None] = mapped_column(ForeignKey("securities.id", ondelete="SET NULL"), index=True)
    instrument_type: Mapped[str | None] = mapped_column(String(30))
    instrument_type_source: Mapped[str | None] = mapped_column(String(200))
    listing_country: Mapped[str | None] = mapped_column(String(2))
    settlement_currency: Mapped[str | None] = mapped_column(String(10))
    price_scale: Mapped[float] = mapped_column(Double, default=1.0, server_default=text("1.0"))
    calendar: Mapped[str | None] = mapped_column(String(20))
    quote_unit: Mapped[str | None] = mapped_column(String(20))   # unit the price refers to: bbl, MMBtu, gal, t...

    provider: Mapped[DataProvider | None] = relationship()
    security: Mapped[Security | None] = relationship()


class FutureContract(Base):
    """Terms of an individual futures contract (1:1 with its listing). The listing's price is the
    screen price per ``quote_unit``; one contract is ``multiplier`` units (e.g. 1000 bbl), so the
    notional of a position is contracts x price x multiplier. ``last_trade_date`` is the last day it
    trades; ``expiration`` the exchange's expiration/final settlement date; ``first_notice_date``
    applies to physically delivered contracts. Every row names its ``source`` (contract specs)."""

    __tablename__ = "future_contracts"
    __table_args__ = (UniqueConstraint("underlying", "venue", "contract_month", name="uq_future_contract_month"),
                      CheckConstraint("multiplier > 0", name="ck_future_contracts_multiplier_positive"))

    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id", ondelete="CASCADE"), primary_key=True)
    underlying: Mapped[str] = mapped_column(String(20), index=True)       # root symbol, e.g. CL
    venue: Mapped[str] = mapped_column(String(20))
    contract_code: Mapped[str] = mapped_column(String(30))              # e.g. CLZ2025
    contract_month: Mapped[date] = mapped_column(Date)                  # first day of the delivery month
    last_trade_date: Mapped[date] = mapped_column(Date)
    expiration: Mapped[date] = mapped_column(Date)
    first_notice_date: Mapped[date | None] = mapped_column(Date)
    multiplier: Mapped[float] = mapped_column(Double)
    multiplier_unit: Mapped[str] = mapped_column(String(20))            # unit of one contract: bbl, MMBtu...
    settlement_type: Mapped[str | None] = mapped_column(String(10))     # physical | cash
    source: Mapped[str] = mapped_column(String(300))


class FundTerms(Base):
    """Fund metadata of a SECURITY (a fund share class), point in time: a row is valid from
    ``valid_from`` until the next row. Every field is optional - prices never depend on it - and
    every row names its ``source``. Domicile and fund (base) currency live on ``securities``; the
    trading currency of each line lives on its listing. The distribution policy belongs here (to the
    share class, which has its own ISIN), never to a listing. ``fund_group`` names the fund whose share
    classes (e.g. accumulating and distributing) hold the same portfolio."""

    __tablename__ = "fund_terms"

    security_id: Mapped[int] = mapped_column(ForeignKey("securities.id", ondelete="CASCADE"), primary_key=True)
    valid_from: Mapped[date] = mapped_column(Date, primary_key=True)
    fund_group: Mapped[str | None] = mapped_column(String(200), index=True)
    issuer: Mapped[str | None] = mapped_column(String(200))
    fund_manager: Mapped[str | None] = mapped_column(String(200))
    benchmark: Mapped[str | None] = mapped_column(String(200))
    ucits: Mapped[bool | None]
    distribution_policy: Mapped[str | None] = mapped_column(String(10))      # ACC | DIST
    distribution_frequency: Mapped[str | None] = mapped_column(String(20))
    replication_method: Mapped[str | None] = mapped_column(String(30))
    expense_ratio: Mapped[float | None] = mapped_column(Double)             # fraction per year (0.0014 = 0.14%)
    source: Mapped[str] = mapped_column(String(300))
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class AssetIdentifier(Base):
    """An identifier with its validity [valid_from, valid_to] (inclusive; None = open). TICKER and
    FIGI rows belong to a listing (``asset_id``), ISIN rows to a security (``security_id``). A
    ticker change keeps the listing_id; an ISIN change of the same security keeps the
    security_id; a different instrument re-using a ticker is a different listing."""

    __tablename__ = "asset_identifiers"
    __table_args__ = (CheckConstraint("(asset_id IS NULL) <> (security_id IS NULL)",
                                      name="ck_asset_identifiers_owner"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    asset_id: Mapped[int | None] = mapped_column(ForeignKey("assets.id", ondelete="CASCADE"), index=True)
    security_id: Mapped[int | None] = mapped_column(ForeignKey("securities.id", ondelete="CASCADE"), index=True)
    id_type: Mapped[str] = mapped_column(String(12))
    value: Mapped[str] = mapped_column(String(50), index=True)
    valid_from: Mapped[date | None] = mapped_column(Date)
    valid_to: Mapped[date | None] = mapped_column(Date)
    source: Mapped[str] = mapped_column(String(200))
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class PriceBar(Base):
    __tablename__ = "price_bars"

    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id", ondelete="CASCADE"), primary_key=True)
    frequency: Mapped[str] = mapped_column(String(5), primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    open: Mapped[float | None] = mapped_column(Double)
    high: Mapped[float | None] = mapped_column(Double)
    low: Mapped[float | None] = mapped_column(Double)
    close: Mapped[float] = mapped_column(Double)
    adj_close: Mapped[float | None] = mapped_column(Double)
    volume: Mapped[float | None] = mapped_column(Double)
    dividends: Mapped[float] = mapped_column(Double, default=0.0)
    split_ratio: Mapped[float] = mapped_column(Double, default=1.0)
    bid: Mapped[float | None] = mapped_column(Double)  # price a holder can sell at (when published)
    ask: Mapped[float | None] = mapped_column(Double)  # price a buyer pays (when published)
    open_interest: Mapped[float | None] = mapped_column(Double)   # futures: contracts open at the close
    provider_id: Mapped[int | None] = mapped_column(ForeignKey("data_providers.id"))
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class AssetSource(Base):
    """One provider that supplies prices for an asset. Exactly one source is ``primary`` (its
    bars live in ``price_bars`` and drive backtests); ``secondary`` sources are stored in
    ``source_bars`` and used to cross-check and to fill sessions missing in the primary.
    ``alias`` is the symbol under which this source was registered (e.g. PETR4.B3); using the
    alias in a backtest reads this source only."""

    __tablename__ = "asset_sources"
    __table_args__ = (UniqueConstraint("asset_id", "provider_id", name="uq_asset_sources_asset_provider"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id", ondelete="CASCADE"), index=True)
    provider_id: Mapped[int] = mapped_column(ForeignKey("data_providers.id"))
    provider_symbol: Mapped[str] = mapped_column(String(50))
    role: Mapped[str] = mapped_column(String(10))  # primary | secondary
    price_basis: Mapped[str] = mapped_column(String(30))  # provider | raw_unadjusted
    alias: Mapped[str | None] = mapped_column(String(50), unique=True)
    added_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    metadata_: Mapped[dict[str, Any]] = mapped_column("metadata", default=dict)

    provider: Mapped[DataProvider] = relationship()


class SourceBar(Base):
    """Bars of a secondary source, as delivered by that provider."""

    __tablename__ = "source_bars"

    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id", ondelete="CASCADE"), primary_key=True)
    provider_id: Mapped[int] = mapped_column(ForeignKey("data_providers.id"), primary_key=True)
    frequency: Mapped[str] = mapped_column(String(5), primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    open: Mapped[float | None] = mapped_column(Double)
    high: Mapped[float | None] = mapped_column(Double)
    low: Mapped[float | None] = mapped_column(Double)
    close: Mapped[float] = mapped_column(Double)
    adj_close: Mapped[float | None] = mapped_column(Double)
    volume: Mapped[float | None] = mapped_column(Double)
    dividends: Mapped[float] = mapped_column(Double, default=0.0)
    split_ratio: Mapped[float] = mapped_column(Double, default=1.0)
    bid: Mapped[float | None] = mapped_column(Double)
    ask: Mapped[float | None] = mapped_column(Double)
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


CORPORATE_ACTION_TYPES = ("cash_dividend", "split", "reverse_split", "bonus_issue", "stock_dividend", "rights_issue",
                          "capital_return", "spin_off", "merger", "reference_factor", "other")
# "marker" (migration a4c7e1d9b352, B3.6.6 phase 0): an ex-marker giving date and kind only (COTAHIST ESPECI)
CORPORATE_ACTION_ORIGINS = ("dataset", "embedded_bars", "derived", "user_csv", "marker")


def _sql_in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


class CorporateAction(Base):
    """Append-only LEDGER of corporate-action events of a LISTING (B3.6).

    One row = one VERSION of one event as one provider reported it. Rows are never updated in their content and never
    deleted (a listing with ledger rows cannot be deleted: FK RESTRICT): a changed event gets a NEW row and the
    previous one is closed (``superseded_at`` + ``superseded_by``); an event that disappears from a later download of
    the same window is closed WITHOUT a successor. The current ledger is ``superseded_at IS NULL``; "what the database
    knew at T" is
    ``first_seen_at <= T AND (superseded_at IS NULL OR superseded_at > T)``.

    The ledger is NOT an input of the backtest engine (the bars ``price_bars`` / ``source_bars`` keep their embedded
    ``dividends`` / ``split_ratio`` columns as the only numeric source until an explicit ``rules_v7``); invariant I1:
    it is never applied over bars already on the provider's basis. Three times are kept apart: economic
    (``ex_date`` / ``record_date`` / ``payment_date`` / ``effective_date``), knowledge (``announcement_date`` /
    ``announced_at`` / ``knowledge_basis``) and ingestion (``first_seen_at`` / ``superseded_at``).

    ``field_status`` says, per optional field, why it is (not) filled: ``provided`` (informado), ``missing`` (the
    source publishes the field but it was empty for this event - ausente), ``not_published`` (the source never
    publishes it - desconhecido), ``not_applicable`` (não aplicável to this action type) or ``derived`` (set by a
    documented rule, e.g. the listing currency for Alpaca cash dividends). Amounts: ``cash_amount`` per share held on
    the event (not split-adjusted), in ``cash_currency`` units; ``delivered_amount`` / ``delivered_basis`` keep the
    value exactly as the provider delivered it (e.g. Yahoo: split-adjusted as of the download) for audit."""

    __tablename__ = "corporate_actions"
    __table_args__ = (
        Index("uq_corporate_actions_current_event", "asset_id", "provider_id", "event_key", unique=True,
              postgresql_where=text("superseded_at IS NULL")),
        Index("ix_corporate_actions_asset_ex_date", "asset_id", "ex_date"),
        # migration f2b8d4a6c1e9 (audit 2026-10-17): the current ledger of a listing by date, the successor chain
        Index("ix_corporate_actions_current_asset_ex_date", "asset_id", "ex_date",
              postgresql_where=text("superseded_at IS NULL")),
        Index("ix_corporate_actions_superseded_by", "superseded_by",
              postgresql_where=text("superseded_by IS NOT NULL")),
        CheckConstraint("length(record_hash) = 64", name="ck_corporate_actions_record_hash_sha256"),
        CheckConstraint(_sql_in("origin", CORPORATE_ACTION_ORIGINS), name="ck_corporate_actions_origin"),
        CheckConstraint(_sql_in("action_type", CORPORATE_ACTION_TYPES), name="ck_corporate_actions_action_type"),
        CheckConstraint(_sql_in("status", ("announced", "implemented", "cancelled")),
                        name="ck_corporate_actions_status"),
        CheckConstraint(_sql_in("knowledge_basis", ("announcement", "ex_date_fallback")),
                        name="ck_corporate_actions_knowledge_basis"),
        CheckConstraint(_sql_in("tax_basis", ("gross", "net", "unknown")), name="ck_corporate_actions_tax_basis"),
        CheckConstraint("delivered_basis IS NULL OR " + _sql_in("delivered_basis", (
            "per_share_at_event", "split_adjusted_as_of_download")), name="ck_corporate_actions_delivered_basis"),
        CheckConstraint("cash_amount IS NULL OR cash_amount >= 0", name="ck_corporate_actions_cash_non_negative"),
        CheckConstraint("(ratio_new IS NULL OR ratio_new > 0) AND (ratio_old IS NULL OR ratio_old > 0)",
                        name="ck_corporate_actions_ratio_positive"),
        CheckConstraint("(rights_ratio IS NULL OR rights_ratio > 0) AND (rights_price IS NULL OR rights_price > 0)",
                        name="ck_corporate_actions_rights_positive"),
        CheckConstraint("superseded_by IS NULL OR superseded_at IS NOT NULL",
                        name="ck_corporate_actions_superseded_by_closed"),
        CheckConstraint("superseded_at IS NULL OR superseded_at >= first_seen_at",
                        name="ck_corporate_actions_superseded_after_seen"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    # RESTRICT (migration f2b8d4a6c1e9): the ledger is append-only - a listing with events is never deleted with them
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id", ondelete="RESTRICT"))
    security_id: Mapped[int | None] = mapped_column(ForeignKey("securities.id", ondelete="SET NULL"), index=True)
    provider_id: Mapped[int] = mapped_column(ForeignKey("data_providers.id"))
    origin: Mapped[str] = mapped_column(String(20))
    event_key: Mapped[str] = mapped_column(String(160))
    external_ids: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=text("'{}'::jsonb"))
    action_type: Mapped[str] = mapped_column(String(30))
    subtype: Mapped[str | None] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(15))
    ex_date: Mapped[date] = mapped_column(Date)
    record_date: Mapped[date | None] = mapped_column(Date)
    payment_date: Mapped[date | None] = mapped_column(Date)
    effective_date: Mapped[date | None] = mapped_column(Date)
    announcement_date: Mapped[date | None] = mapped_column(Date)
    source_last_cum_date: Mapped[date | None] = mapped_column(Date)
    announced_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    knowledge_basis: Mapped[str] = mapped_column(String(20))
    cash_amount: Mapped[float | None] = mapped_column(Double)
    cash_currency: Mapped[str | None] = mapped_column(String(10))
    tax_basis: Mapped[str] = mapped_column(String(10), default="unknown", server_default="unknown")
    ratio_new: Mapped[float | None] = mapped_column(Double)
    ratio_old: Mapped[float | None] = mapped_column(Double)
    rights_ratio: Mapped[float | None] = mapped_column(Double)
    rights_price: Mapped[float | None] = mapped_column(Double)
    delivered_amount: Mapped[float | None] = mapped_column(Double)
    delivered_basis: Mapped[str | None] = mapped_column(String(40))
    field_status: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=text("'{}'::jsonb"))
    unsupported_reason: Mapped[str | None] = mapped_column(Text)
    quality_flags: Mapped[list[Any]] = mapped_column(default=list, server_default=text("'[]'::jsonb"))
    payload: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=text("'{}'::jsonb"))
    lineage: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=text("'{}'::jsonb"))
    record_hash: Mapped[str] = mapped_column(String(64))
    ingestion_id: Mapped[int | None] = mapped_column(ForeignKey("data_ingestions.id", ondelete="SET NULL"),
                                                     index=True)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    superseded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    superseded_by: Mapped[int | None] = mapped_column(ForeignKey("corporate_actions.id", ondelete="SET NULL"))


class RateSeries(Base):
    __tablename__ = "rate_series"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(30), unique=True)
    name: Mapped[str] = mapped_column(String(200))
    source: Mapped[str] = mapped_column(String(50))
    source_id: Mapped[str | None] = mapped_column(String(50))
    unit: Mapped[str] = mapped_column(String(50))
    currency: Mapped[str] = mapped_column(String(10))


class RateObservation(Base):
    __tablename__ = "rate_observations"

    series_id: Mapped[int] = mapped_column(ForeignKey("rate_series.id", ondelete="CASCADE"), primary_key=True)
    date: Mapped[date] = mapped_column(Date, primary_key=True)
    value: Mapped[float] = mapped_column(Double)


class DataIngestion(Base):
    __tablename__ = "data_ingestions"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    asset_id: Mapped[int | None] = mapped_column(ForeignKey("assets.id", ondelete="CASCADE"))
    rate_series_id: Mapped[int | None] = mapped_column(ForeignKey("rate_series.id", ondelete="CASCADE"))
    data_series_id: Mapped[int | None] = mapped_column(ForeignKey("data_series.id", ondelete="CASCADE"))
    provider_code: Mapped[str] = mapped_column(String(50))
    source_id: Mapped[str | None] = mapped_column(String(100))
    transformation: Mapped[str | None] = mapped_column(Text)  # e.g. "future dates dropped: 23"
    frequency: Mapped[str] = mapped_column(String(5))
    requested_start: Mapped[date] = mapped_column(Date)
    requested_end: Mapped[date] = mapped_column(Date)
    rows: Mapped[int] = mapped_column(default=0)
    status: Mapped[str] = mapped_column(String(20))
    error: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class DataQualityReport(Base):
    __tablename__ = "data_quality_reports"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id", ondelete="CASCADE"), index=True)
    frequency: Mapped[str] = mapped_column(String(5))
    period_start: Mapped[date] = mapped_column(Date)
    period_end: Mapped[date] = mapped_column(Date)
    score: Mapped[float] = mapped_column(Double)
    report: Mapped[dict[str, Any]]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class StrategyRecord(Base):
    __tablename__ = "strategies"
    __table_args__ = (UniqueConstraint("code", "version", name="uq_strategies_code_version"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(50))
    version: Mapped[str] = mapped_column(String(20))
    name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str | None] = mapped_column(Text)
    param_schema: Mapped[dict[str, Any]]
    # registered implementation hash of (code, version): strategies.identity. A row not yet upgraded holds the hash of the
    # class text (Strategy.source_hash)
    source_hash: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Backtest(Base):
    __tablename__ = "backtests"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str | None] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(20))
    config: Mapped[dict[str, Any]]
    config_hash: Mapped[str] = mapped_column(String(64), index=True)
    strategy_id: Mapped[int | None] = mapped_column(ForeignKey("strategies.id"))
    app_version: Mapped[str] = mapped_column(String(20))
    engine_version: Mapped[str] = mapped_column(String(20))
    dataset_hash: Mapped[str | None] = mapped_column(String(64))
    data_snapshot: Mapped[dict[str, Any]] = mapped_column(default=dict)
    random_seed: Mapped[int | None]
    execution_model: Mapped[str] = mapped_column(String(30))
    warnings: Mapped[list[Any]] = mapped_column(default=list)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    duration_ms: Mapped[int | None]
    owner_id: Mapped[str | None] = mapped_column(String(200), index=True)     # B4.4 U6 (database/ownership.py); NULL = legacy

    strategy: Mapped[StrategyRecord | None] = relationship()


class BacktestMetrics(Base):
    __tablename__ = "backtest_metrics"

    backtest_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("backtests.id", ondelete="CASCADE"), primary_key=True)
    scope: Mapped[str] = mapped_column(String(20), primary_key=True)  # strategy|benchmark|relative|benchmarks
    sample: Mapped[str] = mapped_column(String(20), primary_key=True)  # full|in_sample|out_of_sample
    metrics: Mapped[dict[str, Any]]


class BacktestTimeseries(Base):
    __tablename__ = "backtest_timeseries"

    backtest_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("backtests.id", ondelete="CASCADE"), primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    equity: Mapped[float] = mapped_column(Double)
    cash: Mapped[float] = mapped_column(Double)
    gross_exposure: Mapped[float] = mapped_column(Double)
    net_exposure: Mapped[float] = mapped_column(Double)
    leverage: Mapped[float] = mapped_column(Double)
    drawdown: Mapped[float] = mapped_column(Double)
    benchmark_equity: Mapped[float | None] = mapped_column(Double)
    extra_benchmarks: Mapped[dict[str, Any] | None]   # {code: equity} of the config's extra_benchmarks
    turnover: Mapped[float] = mapped_column(Double, default=0.0)
    risk_free: Mapped[float] = mapped_column(Double, default=0.0, server_default="0")
    # rules_v7 (B3.6.5): income / merger receivable of the bar (equity = cash + positions + receivable); NULL before
    income_receivable: Mapped[float | None] = mapped_column(Double)


class BacktestPosition(Base):
    __tablename__ = "backtest_positions"

    backtest_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("backtests.id", ondelete="CASCADE"), primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    symbol: Mapped[str] = mapped_column(String(50), primary_key=True)
    quantity: Mapped[float] = mapped_column(Double)
    weight: Mapped[float] = mapped_column(Double)
    market_value: Mapped[float] = mapped_column(Double)


class BacktestOrder(Base):
    __tablename__ = "backtest_orders"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    backtest_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("backtests.id", ondelete="CASCADE"), index=True)
    symbol: Mapped[str] = mapped_column(String(50))
    signal_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    exec_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    side: Mapped[str] = mapped_column(String(20))     # buy | sell | "sell (roll_out)" / "buy (roll_in)" (futures)
    quantity: Mapped[float] = mapped_column(Double)
    ref_price: Mapped[float] = mapped_column(Double)
    fill_price: Mapped[float] = mapped_column(Double)
    commission: Mapped[float] = mapped_column(Double)
    slippage_cost: Mapped[float] = mapped_column(Double)


class BacktestTrade(Base):
    __tablename__ = "backtest_trades"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    backtest_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("backtests.id", ondelete="CASCADE"), index=True)
    symbol: Mapped[str] = mapped_column(String(50))
    direction: Mapped[str] = mapped_column(String(5))
    entry_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    exit_ts: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    quantity: Mapped[float] = mapped_column(Double)
    entry_price: Mapped[float] = mapped_column(Double)
    exit_price: Mapped[float | None] = mapped_column(Double)
    pnl: Mapped[float | None] = mapped_column(Double)
    return_pct: Mapped[float | None] = mapped_column(Double)
    fees: Mapped[float] = mapped_column(Double)
    holding_bars: Mapped[int | None]
    is_open: Mapped[bool] = mapped_column(default=False)


class DatasetSnapshot(Base):
    """Frozen external data used by one or more experiments. The id is the hash of the content
    (data/snapshots.py): experiments that used identical data share the same snapshot."""

    __tablename__ = "dataset_snapshots"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    storage_path: Mapped[str] = mapped_column(Text)
    items: Mapped[int] = mapped_column(Integer)
    bytes: Mapped[int] = mapped_column(BigInteger)
    manifest: Mapped[dict[str, Any]]
    # per listing: calendar used and the provider's original timezone; per continuous future: roll rule,
    # adjustment and rolls (multi-asset block 13). NULL for snapshots written before it.
    methodology: Mapped[dict[str, Any] | None]


class Experiment(Base):
    """A complete research run: specification (ResearchSpec), execution, data snapshot, results.

    ``resolved`` holds inputs fixed at run time that are not market data (the Monte Carlo seed
    when drawn, the number of combinations tried before for the cumulative Deflated Sharpe), so a
    reproduction uses the same values. ``reproduction`` holds the verdict of a reproduction."""

    __tablename__ = "experiments"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str | None] = mapped_column(String(200))
    notes: Mapped[str | None] = mapped_column(Text)
    spec: Mapped[dict[str, Any]]
    spec_hash: Mapped[str] = mapped_column(String(64), index=True)
    study: Mapped[str] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(12), index=True, default="draft")
    data_mode: Mapped[str] = mapped_column(String(10), default="live")      # live | snapshot
    job_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"))
    dataset_snapshot_id: Mapped[str | None] = mapped_column(ForeignKey("dataset_snapshots.id"), index=True)
    backtest_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("backtests.id", ondelete="SET NULL"))
    research_run_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("research_runs.id", ondelete="SET NULL"))
    reproduction_of: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("experiments.id", ondelete="SET NULL"))
    resolved: Mapped[dict[str, Any] | None]
    results: Mapped[dict[str, Any] | None]
    reproduction: Mapped[dict[str, Any] | None]
    error: Mapped[str | None] = mapped_column(Text)
    engine_version: Mapped[str] = mapped_column(String(20))
    app_version: Mapped[str] = mapped_column(String(20))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    owner_id: Mapped[str | None] = mapped_column(String(200), index=True)     # B4.4 U6 (database/ownership.py); NULL = legacy


class Job(Base):
    """Background work (research studies, data syncs) executed by a worker process.

    Lifecycle: queued -> running -> succeeded | failed | cancelled. A worker claims a queued job
    with SELECT ... FOR UPDATE SKIP LOCKED, reports progress and a heartbeat, and checks
    ``cancel_requested`` between units of work. A running job whose heartbeat is older than the
    stale timeout is failed by the next worker that starts (its process died)."""

    __tablename__ = "jobs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    kind: Mapped[str] = mapped_column(String(40), index=True)
    status: Mapped[str] = mapped_column(String(12), index=True, default="queued")
    name: Mapped[str | None] = mapped_column(String(200))
    params: Mapped[dict[str, Any]]
    progress: Mapped[float] = mapped_column(Double, default=0.0)
    message: Mapped[str | None] = mapped_column(Text)
    result: Mapped[dict[str, Any] | None]
    error: Mapped[str | None] = mapped_column(Text)
    cancel_requested: Mapped[bool] = mapped_column(default=False)
    worker: Mapped[str | None] = mapped_column(String(100))
    # "manual" (API) or "schedule" (worker scheduler); schedule_key "<task>:<UTC date>" is UNIQUE, so a task is
    # enqueued once per day even with several workers (jobs/schedule.py)
    origin: Mapped[str] = mapped_column(String(20), default="manual", server_default="manual")
    schedule_key: Mapped[str | None] = mapped_column(String(80), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    owner_id: Mapped[str | None] = mapped_column(String(200), index=True)     # B4.4 U6: the worker runs the job as this account


class ResearchCell(Base):
    """One parameter combination evaluated by a study (queryable across studies)."""

    __tablename__ = "research_cells"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    research_run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("research_runs.id", ondelete="CASCADE"), index=True)
    fold: Mapped[int | None] = mapped_column(Integer)          # walk-forward fold (None for sensitivity)
    strategy: Mapped[str] = mapped_column(String(50), index=True)
    params: Mapped[dict[str, Any]]
    config_hash: Mapped[str] = mapped_column(String(64), index=True)
    dataset_hash: Mapped[str | None] = mapped_column(String(64))
    valid: Mapped[bool]
    error: Mapped[str | None] = mapped_column(Text)
    metrics: Mapped[dict[str, Any] | None]
    in_sample: Mapped[dict[str, Any] | None]
    out_of_sample: Mapped[dict[str, Any] | None]
    engine_version: Mapped[str] = mapped_column(String(20))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ResearchRun(Base):
    """A robustness study (sensitivity, walk-forward, Monte Carlo) over a base configuration."""

    __tablename__ = "research_runs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    kind: Mapped[str] = mapped_column(String(30), index=True)
    name: Mapped[str | None] = mapped_column(String(200))
    base_config: Mapped[dict[str, Any]]
    study_params: Mapped[dict[str, Any]]
    result: Mapped[dict[str, Any]]
    engine_version: Mapped[str] = mapped_column(String(20))
    app_version: Mapped[str] = mapped_column(String(20))
    random_seed: Mapped[int | None]
    duration_ms: Mapped[int | None]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    owner_id: Mapped[str | None] = mapped_column(String(200), index=True)     # B4.4 U6 (database/ownership.py); NULL = legacy


class DataSeries(Base):
    """Catalog entry of a scalar time series (macro, rates, FX). See data.series for units."""

    __tablename__ = "data_series"
    __table_args__ = (UniqueConstraint("provider_code", "source_id", name="uq_data_series_source"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(60), unique=True)
    provider_code: Mapped[str] = mapped_column(String(50))
    source_id: Mapped[str] = mapped_column(String(100))
    name: Mapped[str] = mapped_column(String(300))
    description: Mapped[str | None] = mapped_column(Text)
    unit: Mapped[str] = mapped_column(String(50))
    frequency: Mapped[str] = mapped_column(String(5))
    currency: Mapped[str | None] = mapped_column(String(10))
    country: Mapped[str | None] = mapped_column(String(10))
    category: Mapped[str] = mapped_column(String(30), default="other")
    publication_lag_days: Mapped[int | None]
    period_based: Mapped[bool] = mapped_column(default=False)
    notes: Mapped[str | None] = mapped_column(Text)
    metadata_: Mapped[dict[str, Any]] = mapped_column("metadata", default=dict)
    first_observation: Mapped[date | None] = mapped_column(Date)
    last_observation: Mapped[date | None] = mapped_column(Date)
    last_retrieved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class SeriesObservation(Base):
    """Latest published value per observation date, with its lineage."""

    __tablename__ = "series_observations"

    series_id: Mapped[int] = mapped_column(ForeignKey("data_series.id", ondelete="CASCADE"), primary_key=True)
    date: Mapped[date] = mapped_column(Date, primary_key=True)
    value: Mapped[float] = mapped_column(Double)
    period_end: Mapped[date | None] = mapped_column(Date)
    retrieved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ingestion_id: Mapped[int | None] = mapped_column(ForeignKey("data_ingestions.id", ondelete="SET NULL"))


class SeriesRevision(Base):
    """A value that changed between two downloads (the provider revised it)."""

    __tablename__ = "series_revisions"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    series_id: Mapped[int] = mapped_column(ForeignKey("data_series.id", ondelete="CASCADE"), index=True)
    date: Mapped[date] = mapped_column(Date)
    old_value: Mapped[float] = mapped_column(Double)
    new_value: Mapped[float] = mapped_column(Double)
    old_retrieved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    detected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# --- fixed income ------------------------------------------------------------------------------

class FixedIncomeTerms(Base):
    """Contractual terms of a fixed income instrument (1:1 with assets)."""

    __tablename__ = "fixed_income_instruments"

    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id", ondelete="CASCADE"), primary_key=True)
    instrument_type: Mapped[str] = mapped_column(String(40), index=True)
    category: Mapped[str] = mapped_column(String(20))
    country: Mapped[str] = mapped_column(String(5))
    isin: Mapped[str | None] = mapped_column(String(12))
    issuer: Mapped[str | None] = mapped_column(String(200))
    issue_date: Mapped[date | None] = mapped_column(Date)
    maturity_date: Mapped[date] = mapped_column(Date, index=True)
    face_value: Mapped[float] = mapped_column(Double)
    coupon_rate: Mapped[float | None] = mapped_column(Double)
    coupon_frequency: Mapped[int] = mapped_column(default=0)
    indexer: Mapped[str] = mapped_column(String(10))
    spread: Mapped[float | None] = mapped_column(Double)
    day_count: Mapped[str] = mapped_column(String(10))
    quote_basis: Mapped[str] = mapped_column(String(20))
    pricing_supported: Mapped[bool] = mapped_column(default=True)
    notes: Mapped[str | None] = mapped_column(Text)
    metadata_: Mapped[dict[str, Any]] = mapped_column("metadata", default=dict)


class CashFlowRow(Base):
    """Generated contractual schedule (amounts in the instrument's quote basis)."""

    __tablename__ = "cash_flows"

    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id", ondelete="CASCADE"), primary_key=True)
    date: Mapped[date] = mapped_column(Date, primary_key=True)
    kind: Mapped[str] = mapped_column(String(15), primary_key=True)
    amount: Mapped[float] = mapped_column(Double)
    basis: Mapped[str] = mapped_column(String(20))
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    engine_version: Mapped[str] = mapped_column(String(20))


class FixedIncomeQuote(Base):
    """Rates and prices published for a bond on a date (e.g. Tesouro Direto buy/sell)."""

    __tablename__ = "fixed_income_quotes"

    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id", ondelete="CASCADE"), primary_key=True)
    date: Mapped[date] = mapped_column(Date, primary_key=True)
    bid_rate: Mapped[float | None] = mapped_column(Double)   # rate the holder sells at (percent)
    ask_rate: Mapped[float | None] = mapped_column(Double)   # rate the buyer pays (percent)
    bid_price: Mapped[float | None] = mapped_column(Double)
    ask_price: Mapped[float | None] = mapped_column(Double)
    reference_price: Mapped[float | None] = mapped_column(Double)
    provider_code: Mapped[str] = mapped_column(String(50))
    retrieved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class CurveDefinition(Base):
    __tablename__ = "curve_definitions"

    code: Mapped[str] = mapped_column(String(40), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    country: Mapped[str] = mapped_column(String(5))
    currency: Mapped[str] = mapped_column(String(5))
    rate_type: Mapped[str] = mapped_column(String(20))      # zero | par | real_zero
    compounding: Mapped[str] = mapped_column(String(30))    # exponential_bus252 | semiannual_bey
    tenor_basis: Mapped[str] = mapped_column(String(20))    # business_days | calendar_days
    provider_code: Mapped[str] = mapped_column(String(50))
    build_method: Mapped[str] = mapped_column(Text)
    notes: Mapped[str | None] = mapped_column(Text)


class YieldCurvePoint(Base):
    __tablename__ = "yield_curves"

    curve_code: Mapped[str] = mapped_column(ForeignKey("curve_definitions.code", ondelete="CASCADE"), primary_key=True)
    date: Mapped[date] = mapped_column(Date, primary_key=True)
    tenor_days: Mapped[int] = mapped_column(Integer, primary_key=True)
    tenor_label: Mapped[str | None] = mapped_column(String(10))
    tenor_years: Mapped[float] = mapped_column(Double)
    rate: Mapped[float] = mapped_column(Double)             # percent per year
    maturity_date: Mapped[date | None] = mapped_column(Date)
    source_asset_id: Mapped[int | None] = mapped_column(ForeignKey("assets.id", ondelete="SET NULL"))
    retrieved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AssetAttribute(Base):
    """Point-in-time attribute of an asset (sector, market cap, shares outstanding, ...).

    A value is known from ``valid_from`` on (use the date the information was PUBLISHED, not the
    reference period it describes) until the next row of the same attribute. Imported by the
    user with its source; the platform never fills these in."""

    __tablename__ = "asset_attributes"

    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id", ondelete="CASCADE"), primary_key=True)
    attribute: Mapped[str] = mapped_column(String(40), primary_key=True)
    valid_from: Mapped[date] = mapped_column(Date, primary_key=True)
    value_num: Mapped[float | None] = mapped_column(Double)
    value_text: Mapped[str | None] = mapped_column(String(200))
    source: Mapped[str] = mapped_column(String(200))
    imported_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class AssetAttributeVersion(Base):
    """Append-only, bitemporal ledger of imported attributes (rules_v10, ``data.attribute_pit``). A re-import that changes
    anything or a correction is a NEW ``version``; rows are never updated. ``AssetAttribute`` above stays the current value
    per key, the table runs of rules_v0..v9 read (overwritten by a re-import exactly as before)."""

    __tablename__ = "asset_attribute_versions"
    __table_args__ = (UniqueConstraint("asset_id", "attribute", "valid_from", "version", name="uq_asset_attribute_version"),
                      CheckConstraint("availability_status IN ('evidenced', 'declared', 'unknown')",
                                      name="ck_asset_attribute_availability_status"),
                      CheckConstraint("(availability_status = 'unknown') = (available_at IS NULL)",
                                      name="ck_asset_attribute_available_at"),
                      CheckConstraint("(availability_status = 'evidenced') = (availability_evidence IS NOT NULL)",
                                      name="ck_asset_attribute_evidence"),
                      CheckConstraint("valid_to IS NULL OR valid_to >= valid_from", name="ck_asset_attribute_valid_period"),
                      Index("ix_asset_attribute_versions_asset", "asset_id", "attribute"))

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id", ondelete="CASCADE"))
    attribute: Mapped[str] = mapped_column(String(40))
    valid_from: Mapped[date] = mapped_column(Date)                  # valid time: the period the value describes
    version: Mapped[int] = mapped_column(Integer)
    valid_to: Mapped[date | None] = mapped_column(Date)             # inclusive; None = until the next row
    value_num: Mapped[float | None] = mapped_column(Double)
    value_text: Mapped[str | None] = mapped_column(String(200))
    available_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))   # knowledge time: became public
    availability_status: Mapped[str] = mapped_column(String(12))    # evidenced | declared | unknown
    availability_evidence: Mapped[str | None] = mapped_column(String(500))
    source: Mapped[str] = mapped_column(String(200))
    source_kind: Mapped[str] = mapped_column(String(20))            # manual_import | derived | provider | legacy_import
    file_sha256: Mapped[str | None] = mapped_column(String(64))
    note: Mapped[str | None] = mapped_column(String(500))
    imported_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())   # system time


class UniverseMembership(Base):
    """Membership of an asset in a named set (index composition, custom list) over [start, end]."""

    __tablename__ = "universe_memberships"

    set_code: Mapped[str] = mapped_column(String(40), primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id", ondelete="CASCADE"), primary_key=True)
    start_date: Mapped[date] = mapped_column(Date, primary_key=True)
    end_date: Mapped[date | None] = mapped_column(Date)
    source: Mapped[str] = mapped_column(String(200))
    imported_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class PaperAccount(Base):
    """A paper-trading account: a strategy configuration traded bar by bar on simulated fills."""

    __tablename__ = "paper_accounts"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(200))
    config: Mapped[dict[str, Any]]                       # BacktestConfig (start_date = first bar traded)
    initial_cash: Mapped[float] = mapped_column(Double)
    status: Mapped[str] = mapped_column(String(12), default="active")      # active | paused | closed
    state: Mapped[dict[str, Any]]                        # paper/broker.State
    last_bar: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    next_seq: Mapped[int] = mapped_column(Integer, default=1)
    engine_version: Mapped[str] = mapped_column(String(20))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    owner_id: Mapped[str | None] = mapped_column(String(200), index=True)     # B4.4 U6 (database/ownership.py); NULL = legacy


class PaperEvent(Base):
    """Append-only log: every state change of an account, in order (``seq``)."""

    __tablename__ = "paper_events"

    account_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("paper_accounts.id", ondelete="CASCADE"),
                                                  primary_key=True)
    seq: Mapped[int] = mapped_column(Integer, primary_key=True)
    bar_ts: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    type: Mapped[str] = mapped_column(String(30), index=True)
    payload: Mapped[dict[str, Any]]
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class PaperOrder(Base):
    __tablename__ = "paper_orders"

    account_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("paper_accounts.id", ondelete="CASCADE"),
                                                  primary_key=True)
    order_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(50))
    source: Mapped[str] = mapped_column(String(12))              # strategy | manual
    kind: Mapped[str] = mapped_column(String(10))                # target | quantity
    target_value: Mapped[float | None] = mapped_column(Double)
    quantity: Mapped[float | None] = mapped_column(Double)
    limit_price: Mapped[float | None] = mapped_column(Double)
    tif: Mapped[str] = mapped_column(String(4))
    decided_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(String(12))              # pending|filled|cut|expired|rejected|cancelled|replaced|done
    filled_quantity: Mapped[float] = mapped_column(Double, default=0.0)
    fill_price: Mapped[float | None] = mapped_column(Double)
    closed_ts: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    reason: Mapped[str | None] = mapped_column(String(200))


class PaperFill(Base):
    __tablename__ = "paper_fills"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    account_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("paper_accounts.id", ondelete="CASCADE"), index=True)
    order_id: Mapped[int] = mapped_column(Integer)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    symbol: Mapped[str] = mapped_column(String(50))
    side: Mapped[str] = mapped_column(String(4))
    quantity: Mapped[float] = mapped_column(Double)
    ref_price: Mapped[float] = mapped_column(Double)
    fill_price: Mapped[float] = mapped_column(Double)
    commission: Mapped[float] = mapped_column(Double)
    slippage_cost: Mapped[float] = mapped_column(Double)
    source: Mapped[str] = mapped_column(String(12))


class PaperNav(Base):
    __tablename__ = "paper_nav"

    account_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("paper_accounts.id", ondelete="CASCADE"),
                                                  primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    cash: Mapped[float] = mapped_column(Double)
    equity: Mapped[float] = mapped_column(Double)
    positions: Mapped[dict[str, Any]]
    closes: Mapped[dict[str, Any]]                        # traded closes used for the valuation


@event.listens_for(Asset, "before_insert")
def _listing_defaults(mapper, connection, target: Asset) -> None:
    """Every listing gets an instrument type, and its venue's calendar and country, even when a
    creation path (CSV import, seed, fixed income sync) sets only the legacy fields. The source
    says it is the default of the asset class; nothing else is inferred."""
    from lmf_quant.core.enums import CLASS_TO_TYPE, AssetClass
    from lmf_quant.data.calendars import listing_timezone, venue_info

    if target.instrument_type is None:
        try:
            cls = AssetClass(target.asset_class)
        except ValueError:
            cls = AssetClass.OTHER
        target.instrument_type = CLASS_TO_TYPE[cls].value
        target.instrument_type_source = target.instrument_type_source or f"default of asset_class '{cls.value}'"
    venue = venue_info(target.exchange)
    # D3: the venue's zone (a declared one must agree with it), or a declared zone for an unknown venue, or an
    # explicit error - never an invented UTC
    target.timezone = listing_timezone(target.exchange, target.timezone)
    if venue is not None:
        if target.calendar is None:
            target.calendar = venue.calendar
        if target.listing_country is None:
            target.listing_country = venue.country
    if target.price_scale is None:
        target.price_scale = 1.0


# --- phase B: companies, regulatory filings and point-in-time fundamentals -----------------------

class Company(Base):
    """A LEGAL ENTITY (issuer), identified by its tax id (CNPJ in Brazil). Linked to the instrument
    master through ``securities.company_id``. Registrations with regulators (CVM code, later SEC CIK)
    are in ``company_registrations``: one entity can have several (e.g. a cancelled CVM registration
    and a later new one, each with its own code)."""

    __tablename__ = "companies"
    __table_args__ = (UniqueConstraint("tax_id_type", "tax_id", name="uq_company_tax_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    tax_id_type: Mapped[str] = mapped_column(String(10))          # CNPJ | EIN | CIK (US filer without EIN)
    tax_id: Mapped[str] = mapped_column(String(20))               # digits only
    country: Mapped[str | None] = mapped_column(String(2))        # NULL when the source does not state it
    legal_name: Mapped[str] = mapped_column(String(300))
    trade_name: Mapped[str | None] = mapped_column(String(300))
    source: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class CompanyRegistration(Base):
    """A registration of a company with a regulator (CVM: ``code`` = CD_CVM). The CVM register is a
    CURRENT snapshot: its dated fields (registration, status and category start, cancellation) are
    history; the other fields describe the state on ``retrieved_at`` only."""

    __tablename__ = "company_registrations"
    __table_args__ = (UniqueConstraint("regulator", "code", name="uq_registration_code"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    company_id: Mapped[int] = mapped_column(ForeignKey("companies.id", ondelete="CASCADE"), index=True)
    regulator: Mapped[str] = mapped_column(String(10))            # CVM
    code: Mapped[str] = mapped_column(String(20))                 # CD_CVM without leading zeros
    registration_date: Mapped[date | None] = mapped_column(Date)
    status: Mapped[str | None] = mapped_column(String(60))
    status_since: Mapped[date | None] = mapped_column(Date)
    cancel_date: Mapped[date | None] = mapped_column(Date)
    cancel_reason: Mapped[str | None] = mapped_column(String(200))
    category: Mapped[str | None] = mapped_column(String(40))
    category_since: Mapped[date | None] = mapped_column(Date)
    issuer_status: Mapped[str | None] = mapped_column(String(100))
    issuer_status_since: Mapped[date | None] = mapped_column(Date)
    sector: Mapped[str | None] = mapped_column(String(100))
    market_type: Mapped[str | None] = mapped_column(String(60))
    control: Mapped[str | None] = mapped_column(String(40))
    source: Mapped[str] = mapped_column(String(200))
    retrieved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class FundamentalIngestion(Base):
    """One regulatory file ingested (lineage): kept on disk by its SHA-256 under ``stored_as``."""

    __tablename__ = "fundamental_ingestions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    provider: Mapped[str] = mapped_column(String(20))              # cvm
    dataset: Mapped[str] = mapped_column(String(40))               # cad_cia_aberta | dfp | itr
    year: Mapped[int | None]
    filename: Mapped[str] = mapped_column(String(200))
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    stored_as: Mapped[str | None] = mapped_column(String(300))
    source_url: Mapped[str | None] = mapped_column(Text)
    bytes: Mapped[int] = mapped_column(BigInteger)
    report: Mapped[dict[str, Any]]
    retrieved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Filing(Base):
    """One VERSION of a regulatory document (CVM DFP / ITR). Append-only: a restatement is a new row
    (new version, own receipt date). ``filing_date`` = date the regulator received it (CVM DT_RECEB);
    ``availability_date`` = first date the platform lets a backtest use it (see fundamentals/pit.py).
    ``values_published``: the regulator's open data contains the statement values of THIS version
    (CVM publishes only the latest version's values; see docs)."""

    __tablename__ = "filings"
    __table_args__ = (UniqueConstraint("regulator", "document_id", name="uq_filing_document"),
                      Index("ix_filings_company_form_ref", "company_id", "form_type", "reference_date"))

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    company_id: Mapped[int] = mapped_column(ForeignKey("companies.id", ondelete="CASCADE"))
    regulator: Mapped[str] = mapped_column(String(10))
    form_type: Mapped[str] = mapped_column(String(10))             # DFP | ITR
    document_id: Mapped[str] = mapped_column(String(30))           # CVM ID_DOC
    version: Mapped[int]
    reference_date: Mapped[date] = mapped_column(Date)             # DT_REFER (report date)
    filing_date: Mapped[date] = mapped_column(Date)                # CVM DT_RECEB / SEC filingDate
    availability_date: Mapped[date] = mapped_column(Date)
    accepted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))   # SEC acceptanceDateTime (UTC)
    availability_basis: Mapped[str | None] = mapped_column(String(120))    # how availability_date was set
    filer_code: Mapped[str | None] = mapped_column(String(20))
    filer_name: Mapped[str | None] = mapped_column(String(300))
    link: Mapped[str | None] = mapped_column(Text)
    values_published: Mapped[bool] = mapped_column(default=False)
    ingestion_id: Mapped[int | None] = mapped_column(ForeignKey("fundamental_ingestions.id"))


class FundamentalFact(Base):
    """One reported value, with both time dimensions:
    * the FINANCIAL PERIOD it refers to - ``period_start`` .. ``period_end`` (``period_start`` NULL for a
      balance-sheet position at ``period_end``);
    * WHEN it became public - ``filing_date`` of the filing version that reported it, and
      ``availability_date`` (from which a backtest may use it).
    ``report_date`` is the document's reference date. ``comparative`` marks prior-period figures
    republished in a later document (CVM ORDEM_EXERC = PENULTIMO): the same period, known later,
    possibly restated. Values are in units of ``currency`` (the reported scale was applied)."""

    __tablename__ = "fundamental_facts"
    __table_args__ = (
        UniqueConstraint("filing_id", "statement", "scope", "account_code", "period_start", "period_end",
                         name="uq_fact_in_filing", postgresql_nulls_not_distinct=True),
        Index("ix_facts_company_account", "company_id", "account_code", "period_end"),
        Index("ix_facts_company_available", "company_id", "availability_date"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    filing_id: Mapped[int] = mapped_column(ForeignKey("filings.id", ondelete="CASCADE"), index=True)
    company_id: Mapped[int] = mapped_column(ForeignKey("companies.id", ondelete="CASCADE"))
    statement: Mapped[str] = mapped_column(String(10))             # BPA BPP DRE DFC_MI DFC_MD
    scope: Mapped[str] = mapped_column(String(3))                  # con | ind
    account_code: Mapped[str] = mapped_column(String(255))         # CVM CD_CONTA | XBRL tag (long names)
    account_name: Mapped[str] = mapped_column(String(300))
    fixed_account: Mapped[bool | None]
    period_start: Mapped[date | None] = mapped_column(Date)
    period_end: Mapped[date] = mapped_column(Date)
    comparative: Mapped[bool] = mapped_column(default=False)
    value: Mapped[float] = mapped_column(Double)
    currency: Mapped[str] = mapped_column(String(20))              # unit: BRL, USD, shares, USD/shares, pure
    reported_scale: Mapped[str] = mapped_column(String(10))
    report_date: Mapped[date] = mapped_column(Date)
    filing_date: Mapped[date] = mapped_column(Date)
    availability_date: Mapped[date] = mapped_column(Date)


# --- B3.6.4a: CVM IPE filing index and the knowledge layer of corporate-action events ---------------------------

KNOWLEDGE_BASES = ("cvm_ipe_decision_filing", "cvm_ipe_text_match", "b3_approved_on", "max_of_ipe_and_b3",
                   "provider_announcement", "ex_bar_open")
MATCH_CONFIDENCES = ("protocol", "window", "text")


class RegulatoryFiling(Base):
    """One row of a regulator's filing INDEX as delivered (CVM IPE ``ipe_cia_aberta_<year>.zip``; data.ipe). Never
    the event itself: "a document was filed by issuer ``cvm_code`` on ``delivered_on``" (a date, no time).

    APPEND-ONLY: a re-download never deletes nor edits a row. The key of a filing is (``source``, ``cvm_code``,
    ``num_protocolo``) - ``numProtocolo`` of the download link, present in every year; ``protocol_delivery``
    (``Protocolo_Entrega``) is empty in many years and is never a key. A row of a later file whose content differs for
    the same key is stored as ANOTHER row (``row_hash`` differs) and reported as a change by the ingestion; the
    current reading of a key is its latest ``first_seen_at``. ``ingestion_id``: the file (``fundamental_ingestions``,
    sha256) the row was first seen in."""

    __tablename__ = "regulatory_filing_index"
    __table_args__ = (
        UniqueConstraint("source", "cvm_code", "num_protocolo", "row_hash", name="uq_regulatory_filing_row"),
        Index("ix_regulatory_filing_issuer_delivered", "cvm_code", "delivered_on"),
        Index("ix_regulatory_filing_cnpj", "cnpj_digits"),
        CheckConstraint("length(row_hash) = 64", name="ck_regulatory_filing_row_hash_sha256"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    source: Mapped[str] = mapped_column(String(20))                # cvm_ipe
    cvm_code: Mapped[str] = mapped_column(String(20))              # Codigo_CVM without leading zeros
    num_protocolo: Mapped[int] = mapped_column(BigInteger)
    cnpj_digits: Mapped[str | None] = mapped_column(String(14))   # as filed (00000000000000 is shared: not a key)
    company_name: Mapped[str | None] = mapped_column(Text)
    reference_date: Mapped[date | None] = mapped_column(Date)      # Data_Referencia (dirty): never a knowledge date
    reference_date_raw: Mapped[str | None] = mapped_column(String(20))
    category: Mapped[str] = mapped_column(Text)
    type: Mapped[str | None] = mapped_column(Text)
    species: Mapped[str | None] = mapped_column(Text)
    subject: Mapped[str | None] = mapped_column(Text)
    delivered_on: Mapped[date] = mapped_column(Date)               # Data_Entrega (no time; weekends occur)
    presentation_type: Mapped[str | None] = mapped_column(String(5))   # AP / RE / RC
    protocol_delivery: Mapped[str | None] = mapped_column(String(60))
    version: Mapped[int | None]                                    # Versao (empty in the older files)
    link: Mapped[str] = mapped_column(Text)
    row_hash: Mapped[str] = mapped_column(String(64))
    file_year: Mapped[int | None]
    ingestion_id: Mapped[int | None] = mapped_column(ForeignKey("fundamental_ingestions.id"), index=True)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class RegulatoryFilingClass(Base):
    """The VERSIONED classification of a filing (``data.ipe.classify``): per topic its stage. A new rule version adds
    rows; old versions stay. ``topics``: {topic: stage}; ``excluded``: {topic: reason} (second-order notices such as
    fractions / auctions - never an event). Only filings with a topic (kept or excluded) get a row."""

    __tablename__ = "regulatory_filing_classes"
    __table_args__ = (UniqueConstraint("filing_id", "rule_version", name="uq_regulatory_filing_class"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    filing_id: Mapped[int] = mapped_column(ForeignKey("regulatory_filing_index.id", ondelete="RESTRICT"))
    rule_version: Mapped[str] = mapped_column(String(30))
    topic: Mapped[str | None] = mapped_column(String(20))         # primary topic (cash, bonus, split, ...)
    stage: Mapped[str | None] = mapped_column(String(20))         # stage of the primary topic
    topics: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=text("'{}'::jsonb"))
    excluded: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=text("'{}'::jsonb"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class CorporateActionKnowledge(Base):
    """KNOWLEDGE time of a ledger event (B3.6.4a; data.event_knowledge): when the market could know the event, as an
    append-only versioned row per event identity (``asset_id``, ``provider_id``, ``event_key`` - the identity of the
    ledger's current version, ``corporate_action_id``). Kept OUTSIDE the ledger on purpose: the ledger rows, their
    ``record_hash`` and the snapshots that store them stay byte-identical (no number of any run changes); the engine
    does not read this table before B3.6.5 (``rules_v7``).

    ``knowledge_basis`` (``KNOWLEDGE_BASES``): ``cvm_ipe_decision_filing`` (first decision filing of the matched
    announcement, delivered from 2022-10-07, IPE PASS/PARTIAL), ``cvm_ipe_text_match`` (the same before 2022-10-07,
    found by subject text only; flag ``ipe_text_only``), ``b3_approved_on`` / ``max_of_ipe_and_b3`` (B3 approval date:
    reserved, the B3 source is BLOCKED), ``provider_announcement`` (the provider's own announcement date, e.g. Sina),
    ``ex_bar_open`` (fallback: known with the ex-date bar). ``knowledge_at``: end of ``knowledge_date`` (24:00 UTC,
    the END_OF_DAY convention of data.availability) for a dated announcement, the open of the ex-date session for
    ``ex_bar_open``; ``usable_from``: the first session at whose OPEN the event may be used (the next session after
    ``knowledge_date``; the ex session for ``ex_bar_open``); never after the ex-date session. ``ex_bar_open_at``: the
    fallback instant, always kept, so a consumer can refuse a weaker basis. ``announcement_bound``: the earliest
    matched filing of ANY stage (a proposal included) - a lower bound of what the market knew, never ``knowledge_at``.
    ``first_seen_at`` is ingestion time, NEVER an announcement."""

    __tablename__ = "corporate_action_knowledge"
    __table_args__ = (
        Index("uq_corporate_action_knowledge_current", "asset_id", "provider_id", "event_key", unique=True,
              postgresql_where=text("superseded_at IS NULL")),
        Index("ix_corporate_action_knowledge_asset", "asset_id", "usable_from"),
        CheckConstraint(_sql_in("knowledge_basis", KNOWLEDGE_BASES), name="ck_ca_knowledge_basis"),
        CheckConstraint("match_confidence IS NULL OR " + _sql_in("match_confidence", MATCH_CONFIDENCES),
                        name="ck_ca_knowledge_match_confidence"),
        CheckConstraint("length(record_hash) = 64", name="ck_ca_knowledge_record_hash_sha256"),
        CheckConstraint("superseded_by IS NULL OR superseded_at IS NOT NULL", name="ck_ca_knowledge_superseded_by"),
        CheckConstraint("superseded_at IS NULL OR superseded_at >= first_seen_at", name="ck_ca_knowledge_superseded"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id", ondelete="RESTRICT"))
    provider_id: Mapped[int] = mapped_column(ForeignKey("data_providers.id"))
    event_key: Mapped[str] = mapped_column(String(160))
    corporate_action_id: Mapped[int] = mapped_column(ForeignKey("corporate_actions.id", ondelete="RESTRICT"),
                                                     index=True)
    ex_date: Mapped[date] = mapped_column(Date)
    rule_version: Mapped[str] = mapped_column(String(40))
    knowledge_basis: Mapped[str] = mapped_column(String(30))
    knowledge_date: Mapped[date | None] = mapped_column(Date)
    knowledge_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    usable_from: Mapped[date] = mapped_column(Date)
    usable_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    ex_bar_open_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    announcement_bound: Mapped[date | None] = mapped_column(Date)
    decision_filing_id: Mapped[int | None] = mapped_column(ForeignKey("regulatory_filing_index.id",
                                                                      ondelete="RESTRICT"))
    match_confidence: Mapped[str | None] = mapped_column(String(10))
    ambiguous: Mapped[bool] = mapped_column(default=False, server_default=text("false"))
    flags: Mapped[list[Any]] = mapped_column(default=list, server_default=text("'[]'::jsonb"))
    matches: Mapped[list[Any]] = mapped_column(default=list, server_default=text("'[]'::jsonb"))
    detail: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=text("'{}'::jsonb"))
    record_hash: Mapped[str] = mapped_column(String(64))
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    superseded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    superseded_by: Mapped[int | None] = mapped_column(ForeignKey("corporate_action_knowledge.id",
                                                                 ondelete="SET NULL"))


# B3.6.6 phase 1: reconciliation of the Brazilian Yahoo .SA events with the COTAHIST ESPECI ex-markers
RECONCILIATION_CLASSES = ("confirmed", "date_only", "date_shift", "not_covered", "unconfirmed",
                          "marker_without_yahoo")


class CorporateActionReconciliation(Base):
    """RECONCILIATION of a Brazilian provider event with the COTAHIST ESPECI ex-marker on its ex-date bar (B3.6.6 phase
    1; data.br_event_reconciliation), as an append-only versioned row per event identity (``asset_id``,
    ``provider_id``, ``event_key`` - the ledger identity of the reconciled event: a Yahoo ``embedded_bars`` event, or a
    COTAHIST ``marker`` event that no Yahoo event explains). Kept OUTSIDE the ledger on purpose, like
    ``corporate_action_knowledge``: the ledger rows, their ``record_hash``, the snapshots that store them and every
    number of every run stay byte-identical; only run WARNINGS read this table.

    ``reconciliation_class`` (``RECONCILIATION_CLASSES``): ``confirmed`` (a marker of the event's kind on its ex-date
    bar; ``evidence`` = ``onset`` when the kind is NEW on that bar, ``open_window`` when the window of that kind was
    already open - weaker), ``date_only`` (a marker of a code outside the official table, e.g. ``EX``, opens on the ex
    bar: the date is confirmed, the kind is not), ``date_shift`` (the compatible marker is on a NEIGHBOUR session),
    ``not_covered`` (no evidence either way: no COTAHIST source, archive not held, no bar that day),
    ``unconfirmed`` (a bar exists and carries no compatible marker - never rejected automatically), ``marker_without_
    yahoo`` (a marker onset with no provider event of its kind). ``derived_cash_amount``: cash per share HELD ON THE
    EX-DATE (the provider amount with the later splits / bonus issues undone, ``field_status`` ``derived``, formula in
    ``detail``); ``derived_ratio``: the split factor. Neither is an input of the engine."""

    __tablename__ = "corporate_action_reconciliation"
    __table_args__ = (
        Index("uq_corporate_action_reconciliation_current", "asset_id", "provider_id", "event_key", unique=True,
              postgresql_where=text("superseded_at IS NULL")),
        Index("ix_corporate_action_reconciliation_asset", "asset_id", "ex_date"),
        CheckConstraint(_sql_in("reconciliation_class", RECONCILIATION_CLASSES), name="ck_ca_reconciliation_class"),
        CheckConstraint("length(record_hash) = 64", name="ck_ca_reconciliation_record_hash_sha256"),
        CheckConstraint("superseded_by IS NULL OR superseded_at IS NOT NULL",
                        name="ck_ca_reconciliation_superseded_by"),
        CheckConstraint("superseded_at IS NULL OR superseded_at >= first_seen_at",
                        name="ck_ca_reconciliation_superseded"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id", ondelete="RESTRICT"))
    provider_id: Mapped[int] = mapped_column(ForeignKey("data_providers.id"))
    event_key: Mapped[str] = mapped_column(String(160))
    corporate_action_id: Mapped[int | None] = mapped_column(ForeignKey("corporate_actions.id", ondelete="RESTRICT"),
                                                            index=True)
    ex_date: Mapped[date] = mapped_column(Date)
    action_type: Mapped[str] = mapped_column(String(30))
    rule_version: Mapped[str] = mapped_column(String(40))
    reconciliation_class: Mapped[str] = mapped_column(String(30))
    evidence: Mapped[str | None] = mapped_column(String(40))
    marker_date: Mapped[date | None] = mapped_column(Date)
    marker_code: Mapped[str | None] = mapped_column(String(10))
    marker_especi: Mapped[str | None] = mapped_column(String(20))
    event_kind: Mapped[str | None] = mapped_column(String(30))
    provider_amount: Mapped[float | None] = mapped_column(Double)
    derived_cash_amount: Mapped[float | None] = mapped_column(Double)
    derived_ratio: Mapped[float | None] = mapped_column(Double)
    field_status: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=text("'{}'::jsonb"))
    flags: Mapped[list[Any]] = mapped_column(default=list, server_default=text("'[]'::jsonb"))
    detail: Mapped[dict[str, Any]] = mapped_column(default=dict, server_default=text("'{}'::jsonb"))
    record_hash: Mapped[str] = mapped_column(String(64))
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    superseded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    superseded_by: Mapped[int | None] = mapped_column(ForeignKey("corporate_action_reconciliation.id",
                                                                 ondelete="SET NULL"))


# --- B4.1.3b: the saved-strategy library ---------------------------------------------------------------------------------

# The guard that makes the table append-only IN THE DATABASE: no row is ever deleted and no column but ``archived_at`` ever
# changes. Created with the table (here for create_all, in the migration for upgrade); a test compares both definitions.
STRATEGY_DEFINITIONS_GUARD_FUNCTION = """
CREATE OR REPLACE FUNCTION strategy_definitions_guard() RETURNS trigger AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'strategy_definitions is append-only: a saved version is never deleted'
            USING ERRCODE = 'integrity_constraint_violation';
    END IF;
    IF (NEW.id, NEW.key, NEW.version, NEW.name, NEW.description, NEW.grammar_version, NEW.tree, NEW.definition_hash,
        NEW.parent_id, NEW.created_at)
       IS DISTINCT FROM
       (OLD.id, OLD.key, OLD.version, OLD.name, OLD.description, OLD.grammar_version, OLD.tree, OLD.definition_hash,
        OLD.parent_id, OLD.created_at) THEN
        RAISE EXCEPTION 'strategy_definitions is append-only: a saved version never changes (only archived_at does)'
            USING ERRCODE = 'integrity_constraint_violation';
    END IF;
    RETURN NEW;
END
$$ LANGUAGE plpgsql
"""
STRATEGY_DEFINITIONS_GUARD_TRIGGER = """
CREATE TRIGGER strategy_definitions_guard BEFORE UPDATE OR DELETE ON strategy_definitions
FOR EACH ROW EXECUTE FUNCTION strategy_definitions_guard()
"""


class StrategyDefinition(Base):
    """One saved VERSION of a RULE_BUILDER rule tree (the library of the Builder UI). Append-only: a save is a new row
    (``version`` = latest + 1 within ``key``, the stable id of one saved strategy, server-generated), nothing is updated or
    deleted - ``archived_at`` is the only mutable column and is set / cleared on every row of a key together (a database
    trigger enforces it). ``tree`` is the FROZEN canonical object of the tree (``strategies.rules.canonical``) and
    ``definition_hash`` its SHA-256, the value a run records in ``data_snapshot.strategy.definition_hash``. ``parent_id``:
    the version this one was edited from. A convenience only: a run carries its whole tree in ``config.parameters`` and
    nothing here enters any hash. No owner column yet (accounts come with the hosting phase)."""

    __tablename__ = "strategy_definitions"
    __table_args__ = (
        UniqueConstraint("key", "version", name="uq_strategy_definitions_key_version"),
        Index("ix_strategy_definitions_definition_hash", "definition_hash"),
        CheckConstraint("version >= 1", name="ck_strategy_definitions_version"),
        CheckConstraint("char_length(name) BETWEEN 1 AND 120", name="ck_strategy_definitions_name"),
        CheckConstraint("char_length(definition_hash) = 64", name="ck_strategy_definitions_hash"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    key: Mapped[str] = mapped_column(Text)
    version: Mapped[int] = mapped_column(Integer)
    name: Mapped[str] = mapped_column(String(120))
    description: Mapped[str] = mapped_column(Text, default="", server_default=text("''"))
    grammar_version: Mapped[int] = mapped_column(Integer)
    tree: Mapped[dict[str, Any]]
    definition_hash: Mapped[str] = mapped_column(String(64))
    parent_id: Mapped[int | None] = mapped_column(ForeignKey("strategy_definitions.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    archived_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # B4.4 U6 (database/ownership.py); NULL = legacy. Set on insert only; outside the guard trigger's tuple (never a hash)
    owner_id: Mapped[str | None] = mapped_column(String(200), index=True)


event.listen(StrategyDefinition.__table__, "after_create",
             DDL(STRATEGY_DEFINITIONS_GUARD_FUNCTION).execute_if(dialect="postgresql"))
event.listen(StrategyDefinition.__table__, "after_create",
             DDL(STRATEGY_DEFINITIONS_GUARD_TRIGGER).execute_if(dialect="postgresql"))


# --- B4.4 U3: research organisation (projects, tags, notes, favourites). Per account (owner_id, database/ownership.py).
# Objects are referenced by (object_type, object_id) text - polymorphic, no foreign key: deleting an object leaves its rows,
# every read skips rows whose object no longer exists. NOTHING here enters a hash, a snapshot or a reproduction.

ORG_OBJECT_TYPES = ("backtest", "research_run", "experiment", "strategy_definition")
_ORG_TYPE_CHECK = "object_type IN ('backtest', 'research_run', 'experiment', 'strategy_definition')"


class OrgProject(Base):
    __tablename__ = "org_projects"
    __table_args__ = (
        Index("uq_org_projects_owner_name", func.coalesce(text("owner_id"), text("''")), func.lower(text("name")), unique=True),
        CheckConstraint("char_length(name) BETWEEN 1 AND 120", name="ck_org_projects_name"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    owner_id: Mapped[str | None] = mapped_column(String(200), index=True)
    name: Mapped[str] = mapped_column(String(120))
    description: Mapped[str] = mapped_column(Text, default="", server_default=text("''"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class OrgProjectItem(Base):
    __tablename__ = "org_project_items"
    __table_args__ = (
        UniqueConstraint("project_id", "object_type", "object_id", name="uq_org_project_items"),
        Index("ix_org_project_items_object", "object_type", "object_id"),
        CheckConstraint(_ORG_TYPE_CHECK, name="ck_org_project_items_type"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    owner_id: Mapped[str | None] = mapped_column(String(200), index=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("org_projects.id", ondelete="CASCADE"), index=True)
    object_type: Mapped[str] = mapped_column(String(30))
    object_id: Mapped[str] = mapped_column(String(64))
    added_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class OrgTag(Base):
    __tablename__ = "org_tags"
    __table_args__ = (
        Index("uq_org_tags", func.coalesce(text("owner_id"), text("''")), text("object_type"), text("object_id"), text("tag"),
              unique=True),
        Index("ix_org_tags_tag", "tag"),
        CheckConstraint(_ORG_TYPE_CHECK, name="ck_org_tags_type"),
        CheckConstraint("char_length(tag) BETWEEN 1 AND 40", name="ck_org_tags_tag"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    owner_id: Mapped[str | None] = mapped_column(String(200), index=True)
    object_type: Mapped[str] = mapped_column(String(30))
    object_id: Mapped[str] = mapped_column(String(64))
    tag: Mapped[str] = mapped_column(String(40))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class OrgNote(Base):
    __tablename__ = "org_notes"
    __table_args__ = (
        Index("ix_org_notes_object", "object_type", "object_id"),
        CheckConstraint(_ORG_TYPE_CHECK, name="ck_org_notes_type"),
        CheckConstraint("kind IN ('note', 'decision')", name="ck_org_notes_kind"),
        CheckConstraint("char_length(body) BETWEEN 1 AND 10000", name="ck_org_notes_body"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    owner_id: Mapped[str | None] = mapped_column(String(200), index=True)
    object_type: Mapped[str] = mapped_column(String(30))
    object_id: Mapped[str] = mapped_column(String(64))
    kind: Mapped[str] = mapped_column(String(20), default="note", server_default=text("'note'"))
    body: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class OrgFavorite(Base):
    __tablename__ = "org_favorites"
    __table_args__ = (
        Index("uq_org_favorites", func.coalesce(text("owner_id"), text("''")), text("object_type"), text("object_id"),
              unique=True),
        CheckConstraint(_ORG_TYPE_CHECK, name="ck_org_favorites_type"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    owner_id: Mapped[str | None] = mapped_column(String(200), index=True)
    object_type: Mapped[str] = mapped_column(String(30))
    object_id: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


from lmf_quant.database import ownership as _ownership  # noqa: E402,F401  (registers the per-account session hooks; inert in AUTH_MODE=off)


class Covenant(Base):
    """A covenant rule typed by a user for an issuer (v2.0, ``credit/covenants.py``): ``metric operator threshold`` on a
    line of the company sheet. Owned (``owner_id``). The outcome is computed on request, never stored."""

    __tablename__ = "covenants"
    __table_args__ = (
        Index("ix_covenants_company_id", "company_id"),
        CheckConstraint("operator IN ('<=', '<', '>=', '>')", name="ck_covenants_operator"),
        CheckConstraint("basis IN ('latest', 'fy')", name="ck_covenants_basis"),
        CheckConstraint("char_length(name) BETWEEN 1 AND 120", name="ck_covenants_name"),
        CheckConstraint("char_length(note) <= 2000", name="ck_covenants_note"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    owner_id: Mapped[str | None] = mapped_column(String(200), index=True)
    company_id: Mapped[int] = mapped_column(ForeignKey("companies.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(120))
    metric: Mapped[str] = mapped_column(String(40))
    operator: Mapped[str] = mapped_column(String(2))
    threshold: Mapped[float] = mapped_column(Double)
    basis: Mapped[str] = mapped_column(String(10), default="latest", server_default=text("'latest'"))
    note: Mapped[str] = mapped_column(Text, default="", server_default=text("''"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
