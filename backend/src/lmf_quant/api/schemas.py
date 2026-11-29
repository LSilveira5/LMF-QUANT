"""Request/response models for the REST API."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from lmf_quant.core.enums import AssetClass, Frequency


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class ProviderOut(ORM):
    code: str
    name: str
    requires_api_key: bool
    capabilities: dict[str, Any]
    rate_limit_per_minute: int | None
    notes: str | None
    license: dict[str, Any] | None = Field(None, description="licence status of the source (data/licensing.py)")


class AssetCreate(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=50, examples=["PETR4"])
    provider: str | None = Field(None, examples=["yahoo"],
                                 description="Data provider. Omitted or null = AUTOMATIC: a licensed provider "
                                             "covering the instrument is preferred (crypto spot pair -> "
                                             "binance_public; when Binance is unreachable or does not list it: "
                                             "yahoo, the reason recorded in provider_choice.note); otherwise yahoo, "
                                             "the main source outside the licensed base (exploratory tier, policy "
                                             "2026-10-09). In automatic mode an EXISTING listing of the same "
                                             "instrument keeps its primary source and bars: the provider is at most "
                                             "added as a SECONDARY source (or nothing changes when it already is "
                                             "one). An explicit value is always used, and an explicit provider "
                                             "with corporate actions becomes the primary of an existing listing "
                                             "whose primary has none (its bars are kept as a secondary source).")
    provider_symbol: str | None = Field(None, examples=["PETR4.SA"],
                                        description="Symbol at the provider. Inferred when omitted.")
    name: str | None = None
    asset_class: AssetClass | None = None
    market: str | None = None
    currency: str | None = None
    exchange: str | None = None
    timezone: str | None = None
    listed_at: date | None = None
    benchmark: str | None = Field(None, description="Default benchmark symbol for this asset")
    confirm_kr_fund: bool = Field(False, description="Korea/Yahoo only: the user states that this .KS/.KQ symbol is "
                                                     "a REAL fund that Yahoo classifies as MUTUALFUND (otherwise "
                                                     "refused as the wrong-suffix phantom pattern). Lifts only that "
                                                     "rule; recorded in the listing metadata.")


class AssetUpdate(BaseModel):
    """Manual corrections of provider metadata (e.g. an ETF reported as equity)."""

    model_config = ConfigDict(extra="forbid")
    name: str | None = None
    asset_class: AssetClass | None = None
    market: str | None = None
    listed_at: date | None = None
    delisted_at: date | None = None
    benchmark: str | None = None


class AssetOut(ORM):
    id: int
    symbol: str
    name: str | None
    asset_class: str
    market: str | None
    currency: str
    exchange: str
    timezone: str
    provider_symbol: str | None
    provider_code: str | None = None
    listed_at: date | None
    delisted_at: date | None
    is_active: bool
    security_id: int | None = None
    instrument_type: str | None = None
    instrument_type_source: str | None = None
    listing_country: str | None = None
    settlement_currency: str | None = None
    price_scale: float = Field(1.0, description="prices as delivered x price_scale = prices in `currency`")
    calendar: str | None = None
    is_benchmark: bool = False
    sources: list[dict[str, Any]] = Field(default_factory=list,
                                          description="Providers of this asset: primary first, then secondary")
    merged: bool = Field(False, description="True when the request added a source to an existing asset")
    synthetic: dict[str, Any] | None = Field(
        None, description="B4.2b: a SYNTHETIC instrument (contractual accrual, not a traded security): {kind, indexer, "
                          "rate_label, issue_date, maturity}; null for every other listing")


class IngestRequest(BaseModel):
    symbol: str
    frequency: Frequency = Frequency.D1
    start_date: date
    end_date: date


class StrategyOut(BaseModel):
    code: str
    name: str
    version: str
    description: str
    param_schema: dict[str, Any]
    source_hash: str


class BacktestSummary(BaseModel):
    id: UUID
    name: str | None
    status: str
    strategy: str
    assets: list[str]
    start_date: date
    end_date: date
    frequency: str
    created_at: datetime | None
    engine_version: str
    duration_ms: int | None
    headline: dict[str, Any]
    data_tier_level: str | None = Field(
        None, description="'exploratory' (bars from a source with accepted licence risk, e.g. Yahoo - policy "
                          "2026-10-09) or 'standard'; None for a backtest without a data snapshot")


class BacktestDetail(BacktestSummary):
    config: dict[str, Any]
    config_hash: str
    dataset_hash: str | None
    app_version: str
    execution_model: str
    data_snapshot: dict[str, Any]
    warnings: list[dict[str, Any]]
    metrics: dict[str, dict[str, dict[str, Any]]]
    data_tier: dict[str, Any] | None = Field(
        None, description="Data tier (data/data_tier.py, version 1): tier, providers, exploratory_providers, "
                          "exploratory_symbols (assets; 'benchmark:CODE' / 'factor:CODE' for asset references), "
                          "reasons [{code, provider, message}], crosschecked, unreviewed_providers [{provider, "
                          "status}] (terms not reviewed: 'standard' is not 'licensed'), policy, derived (true when "
                          "computed at read time from an older snapshot)")
    source_licenses: list[dict[str, Any]] = Field(
        default_factory=list, description="Licence record of each source in data_tier.providers, summarised "
                                          "(services/provenance.source_license): status EXACTLY as recorded in "
                                          "data/licensing.py, confidence, review date, terms (cut). Informational.")


class CompareRequest(BaseModel):
    ids: list[UUID] = Field(..., min_length=1, max_length=20)
    sample: str = "full"


class ComparisonRequest(BaseModel):
    """B4.1.5 S5a: the stored backtests to compare (2 to 10, distinct; the first is the reference of the reasons)."""

    model_config = ConfigDict(extra="forbid")
    ids: list[UUID] = Field(..., min_length=2, max_length=10)


# --- B4.1.3b: the saved-strategy library (docs/API.md "Biblioteca de estratégias") -----------------------------------------

class StrategyDefinitionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    description: str | None = None
    tree: Any = Field(description="A rule tree RULE_BUILDER runs (grammar v1, docs/STRATEGY_RULES.md); stored canonical")


class StrategyDefinitionVersionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = None                      # omitted: the latest version's
    description: str | None = None               # omitted: the latest version's
    tree: Any
    parent_version: int | None = None            # omitted: the latest version


class FreeParameterBrief(BaseModel):
    name: str
    type: str
    default: int | float


class StrategyDefinitionSummary(BaseModel):
    key: str
    version: int
    versions: int
    name: str
    description: str
    definition_hash: str
    created_at: datetime
    archived: bool
    free_parameters: list[FreeParameterBrief]
    warnings_count: int


class StrategyVersionBrief(BaseModel):
    version: int
    name: str
    description: str
    definition_hash: str
    created_at: datetime
    parent_version: int | None


class StrategyDefinitionHistory(BaseModel):
    key: str
    archived: bool
    versions: list[StrategyVersionBrief]


class StrategyDefinitionVersion(BaseModel):
    key: str
    version: int
    name: str
    description: str
    definition_hash: str
    grammar_version: int
    created_at: datetime
    parent_version: int | None
    archived: bool
    tree: dict[str, Any]


class StrategyHashMatch(BaseModel):
    key: str
    version: int
    name: str
