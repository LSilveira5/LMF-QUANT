"""DataProvider abstraction and explicit capability architecture.

Every data source implements this single interface; the rest of the platform only talks to
``DataProvider`` (through the registry), never to a concrete source.

Capabilities are explicitly declared using composable capability dataclasses:
- MarketDataCapability
- SeriesCapability
- InstrumentReferenceCapability
- IdentifierMappingCapability
- CorporateActionsCapability
- FundamentalsCapability
- FixedIncomeCapability
- FuturesCapability

The service layer or callers verify capabilities via ``provider.supports(CapabilityClass)`` or
``provider.require_capability(...)``, which raises an explicit ``DataUnavailableError`` when
missing instead of returning silent empty structures. Bar requests are validated up front by
``DataProvider.check_availability`` (frequency + look-back), with a suggested alternative.

Legacy flat fields of ``ProviderCapabilities`` (``native_frequencies``, ``derived_frequencies``,
``asset_classes``, ``supplies_adjusted_close``, ``supplies_corporate_actions``) are still accepted
and folded into ``market_data``; afterwards they are mirrors of ``market_data``, so both spellings
read the same values. ``supplies_corporate_actions`` means "the bars carry split_ratio/dividends
event columns" (``MarketDataCapability.bars_include_events``); it does NOT mean a queryable
corporate-actions dataset (``CorporateActionsCapability``), which a provider must declare
explicitly. Providers declaring it (B3.6.1, 2026-10-17): ``alpaca`` (dataset /v1/corporate-actions), ``sina`` (the
分红配股 table) and ``tencent`` (through sina). Every source answers the SAME method,
``fetch_corporate_actions(provider_symbol, start, end)`` -> ``data.corporate_actions.CorporateActionBatch``: the
dataset of a declaring provider, the events embedded in the bars of a provider with ``embedded_corporate_actions``
(yahoo, origin ``embedded_bars``), DATA NOT AVAILABLE otherwise.
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from enum import Enum

import pandas as pd

from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.series import SeriesInfo


@dataclass(frozen=True)
class MarketDataCapability:
    # frequency -> maximum look-back in days from today (None = full history)
    native_frequencies: dict[Frequency, int | None] = field(default_factory=dict)
    # frequencies built by resampling a native one: target -> source (source must be native)
    derived_frequencies: dict[Frequency, Frequency] = field(default_factory=dict)
    asset_classes: tuple[AssetClass, ...] = ()
    supplies_adjusted_close: bool = False
    # the bars carry split_ratio / dividends event columns (Tesouro: coupons / redemption) embedded
    # in the price history. NOT a corporate-actions dataset (see CorporateActionsCapability).
    bars_include_events: bool = False

    def __post_init__(self):
        orphan = {t: s for t, s in self.derived_frequencies.items() if s not in self.native_frequencies}
        if orphan:
            raise ValueError(
                "derived_frequencies must resample a native frequency; not native: "
                + ", ".join(f"{t.value}<-{s.value}" for t, s in orphan.items()))


@dataclass(frozen=True)
class SeriesCapability:
    supported: bool = False


@dataclass(frozen=True)
class InstrumentReferenceCapability:
    supported: bool = False
    supported_identifiers: tuple[str, ...] = ()


@dataclass(frozen=True)
class IdentifierMappingCapability:
    supported: bool = False
    temporal_resolution: bool = False


@dataclass(frozen=True)
class CorporateActionsCapability:
    supported: bool = False
    actions_supported: tuple[str, ...] = ()


@dataclass(frozen=True)
class FundamentalsCapability:
    supported: bool = False
    point_in_time: bool = False


@dataclass(frozen=True)
class FixedIncomeCapability:
    supported: bool = False
    instruments_supported: tuple[str, ...] = ()


@dataclass(frozen=True)
class FuturesCapability:
    supported: bool = False
    individual_contracts: bool = False


_SUB_CAPABILITY_FIELDS = ("market_data", "series", "instrument_reference", "identifier_mapping",
                          "corporate_actions", "fundamentals", "fixed_income", "futures")


def _jsonable(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {(k.value if isinstance(k, Enum) else k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


@dataclass(frozen=True)
class ProviderCapabilities:
    market_data: MarketDataCapability | None = None
    series: SeriesCapability | None = None
    instrument_reference: InstrumentReferenceCapability | None = None
    identifier_mapping: IdentifierMappingCapability | None = None
    corporate_actions: CorporateActionsCapability | None = None
    fundamentals: FundamentalsCapability | None = None
    fixed_income: FixedIncomeCapability | None = None
    futures: FuturesCapability | None = None

    requires_api_key: bool = False
    rate_limit_per_minute: int | None = None
    notes: str = ""

    # --- legacy flat market fields: folded into / mirrored from ``market_data`` ---
    native_frequencies: dict[Frequency, int | None] = field(default_factory=dict)
    derived_frequencies: dict[Frequency, Frequency] = field(default_factory=dict)
    asset_classes: tuple[AssetClass, ...] = ()
    supplies_adjusted_close: bool = False
    supplies_corporate_actions: bool = False   # == market_data.bars_include_events

    def __post_init__(self):
        legacy = {
            "native_frequencies": self.native_frequencies,
            "derived_frequencies": self.derived_frequencies,
            "asset_classes": self.asset_classes,
            "supplies_adjusted_close": self.supplies_adjusted_close,
            "supplies_corporate_actions": self.supplies_corporate_actions,
        }
        md = self.market_data
        if md is None:
            if any(legacy.values()):
                object.__setattr__(self, "market_data", MarketDataCapability(
                    native_frequencies=self.native_frequencies,
                    derived_frequencies=self.derived_frequencies,
                    asset_classes=self.asset_classes,
                    supplies_adjusted_close=self.supplies_adjusted_close,
                    bars_include_events=self.supplies_corporate_actions,
                ))
            return
        mirror = {
            "native_frequencies": md.native_frequencies,
            "derived_frequencies": md.derived_frequencies,
            "asset_classes": md.asset_classes,
            "supplies_adjusted_close": md.supplies_adjusted_close,
            "supplies_corporate_actions": md.bars_include_events,
        }
        # a legacy field next to market_data is ambiguous unless it is the exact mirror
        # (which is what dataclasses.replace of an already-built instance passes back in)
        conflicting = [k for k, v in legacy.items() if v and v != mirror[k]]
        if conflicting:
            raise ValueError(
                "ProviderCapabilities: market_data given together with legacy market fields "
                f"{conflicting}; declare them only inside MarketDataCapability.")
        for k, v in mirror.items():
            object.__setattr__(self, k, v)

    def source_frequency(self, frequency: Frequency) -> Frequency | None:
        md = self.market_data
        if md is None:
            return None
        if frequency in md.native_frequencies:
            return frequency
        return md.derived_frequencies.get(frequency)

    def supported(self) -> list[Frequency]:
        return [f for f in Frequency if self.source_frequency(f) is not None]

    def max_lookback_days(self, frequency: Frequency) -> int | None:
        """Look-back (days) of the native frequency serving a SUPPORTED ``frequency`` (None = full)."""
        return self.market_data.native_frequencies[self.source_frequency(frequency)]

    def to_dict(self) -> dict:
        md = self.market_data or MarketDataCapability()
        return {
            "frequencies": {
                f.value: {
                    "source": self.source_frequency(f).value,
                    "max_lookback_days": self.max_lookback_days(f),
                }
                for f in self.supported()
            },
            "asset_classes": [a.value for a in md.asset_classes],
            "requires_api_key": self.requires_api_key,
            "rate_limit_per_minute": self.rate_limit_per_minute,
            "supplies_adjusted_close": md.supplies_adjusted_close,
            "supplies_corporate_actions": md.bars_include_events,
            "notes": self.notes,
            # composable sub-capabilities as declared on this object (JSON-safe). Series support of
            # legacy providers lives in DataProvider.supports_series (seed adds it under "kinds").
            "capabilities": {
                name: ({"declared": True, **_jsonable(asdict(cap))} if cap is not None
                       else {"declared": False})
                for name, cap in ((n, getattr(self, n)) for n in _SUB_CAPABILITY_FIELDS)
            },
        }


@dataclass(frozen=True)
class AssetInfo:
    provider_symbol: str
    name: str | None
    currency: str | None
    exchange: str | None
    timezone: str | None
    asset_class: AssetClass | None
    first_trade_date: date | None
    classification_source: str | None = None   # how the provider classified it (recorded with the listing)
    instrument_type: str | None = None         # the provider's raw instrument type (Yahoo instrumentType), if any


@dataclass(frozen=True)
class InstrumentReference:
    """A normalized provider reference; listing/security ids are optional until canonicalized."""

    identifier_type: str
    identifier_value: str
    owner_type: str
    security_id: int | None
    listing_id: int | None
    name: str | None
    classification: str | None
    classification_source: str | None
    valid_from: date | None
    valid_to: date | None
    source: str
    dataset: str
    retrieved_at: date | None
    raw_hash: str
    normalized_hash: str
    metadata: dict[str, object] = field(default_factory=dict)


class RateLimiter:
    """Minimal thread-safe limiter: at most ``per_minute`` calls in any 60 s window."""

    def __init__(self, per_minute: int | None):
        self.per_minute = per_minute
        self._calls: list[float] = []
        self._lock = threading.Lock()

    def acquire(self) -> None:
        if not self.per_minute:
            return
        with self._lock:
            now = time.monotonic()
            self._calls = [t for t in self._calls if now - t < 60.0]
            if len(self._calls) >= self.per_minute:
                time.sleep(60.0 - (now - self._calls[0]))
            self._calls.append(time.monotonic())


class DataProvider(ABC):
    code: str
    name: str

    @property
    @abstractmethod
    def capabilities(self) -> ProviderCapabilities: ...

    def supports(self, capability_cls: type) -> bool:
        """Whether this provider supports ``capability_cls``; an unknown class raises ValueError."""
        try:
            check = _SUPPORT_CHECKS[capability_cls]
        except (KeyError, TypeError):
            raise ValueError(f"Unknown capability class: {capability_cls!r}") from None
        return check(self)

    def require_capability(self, capability_cls: type, operation: str, symbol: str | None = None) -> None:
        if not self.supports(capability_cls):
            sym_part = f" for symbol '{symbol}'" if symbol else ""
            raise DataUnavailableError(
                f"DATA NOT AVAILABLE: Provider '{self.name}' ({self.code}) does not support capability "
                f"'{capability_cls.__name__}' required for operation '{operation}'{sym_part}."
            )

    # --- OHLCV bars ---------------------------------------------------------------------

    @property
    def supports_bars(self) -> bool:
        return self.supports(MarketDataCapability)

    def fetch_bars(
        self, provider_symbol: str, frequency: Frequency, start: date, end: date
    ) -> pd.DataFrame:
        """Return bars in [start, end] (inclusive) for a NATIVE frequency, in canonical
        format (see data.schema). May return an empty frame; must not fabricate rows."""
        self.require_capability(MarketDataCapability, "fetch_bars", provider_symbol)
        raise ProviderError(f"{self.name} does not provide OHLCV bars.")

    # --- corporate actions (B3.6.1) ------------------------------------------------------

    # True on a provider whose daily bars carry dividend / split events usable as corporate-action RECORDS (Yahoo):
    # ``fetch_corporate_actions`` then derives them from its bars (origin ``embedded_bars``). This is NOT a dataset:
    # ``supports(CorporateActionsCapability)`` stays False (``MarketDataCapability.bars_include_events`` is what the
    # bars carry; Tesouro's coupons are not corporate actions).
    embedded_corporate_actions: bool = False

    def fetch_corporate_actions(self, provider_symbol: str, start: date, end: date):
        """Corporate actions with EX-date in [start, end] as normalized ledger records
        (``data.corporate_actions.CorporateActionBatch``): the ONE method every source answers (B3.6.1).

        * a provider declaring ``CorporateActionsCapability`` serves its dataset and overrides this method (alpaca;
          sina; tencent through sina);
        * a provider with ``embedded_corporate_actions`` (yahoo) derives the records from its daily bars of [start,
          end] (``corporate_actions.embedded_records``): ``delivered_amount`` is the bar's value (split-adjusted as of
          the download); ``cash_amount`` (per share at the event) only when the download reaches the last 10 days -
          otherwise splits after ``end`` are unknown and it stays None (``field_status`` ``missing``), never guessed;
        * any other provider: ``DataUnavailableError`` (DATA NOT AVAILABLE) - never an empty batch.
        Transport / payload failures raise ``ProviderError`` (no fallback to another source)."""
        if self.supports(CorporateActionsCapability):
            raise ProviderError(f"{self.name} declares CorporateActionsCapability but does not implement "
                                "fetch_corporate_actions.")
        if not self.embedded_corporate_actions:
            self.require_capability(CorporateActionsCapability, "fetch_corporate_actions", provider_symbol)
        from lmf_quant.data.corporate_actions import CorporateActionBatch, embedded_records

        bars = self.fetch_bars(provider_symbol, Frequency.D1, start, end)
        recent = end >= date.today() - timedelta(days=10)
        records = embedded_records(bars, self.code, currency=bars.attrs.get("provider_currency"), price_scale=1.0,
                                   basis_complete=recent)
        return CorporateActionBatch(provider=self.code, provider_symbol=provider_symbol, origin="embedded_bars",
                                    window=(start, end), records=records,
                                    lineage={"provider": self.code, "derived_from": f"daily bars {start}..{end}",
                                             "split_basis_complete": recent})

    # --- scalar series ------------------------------------------------------------------

    @property
    def supports_series(self) -> bool:
        """Single source of truth for series support (also behind ``supports(SeriesCapability)``).

        Legacy providers override it with a class attribute (``supports_series = True``); new ones
        may declare ``ProviderCapabilities(series=SeriesCapability(supported=True))`` instead."""
        series = self.capabilities.series
        return bool(series and series.supported)

    requires_key: bool = False

    def is_configured(self) -> bool:
        """False when a required credential is missing (the provider is then disabled)."""
        return True

    def fetch_series(self, source_id: str, start: date, end: date) -> pd.DataFrame:
        """Observations in [start, end] as published: index = observation date (naive), column
        ``value`` (float) and optionally ``period_end``. Missing values are dropped, never
        filled. Must raise ProviderError on transport/API failures (never return a silent empty
        frame for an error)."""
        self.require_capability(SeriesCapability, "fetch_series", source_id)
        raise ProviderError(f"{self.name} does not provide time series.")

    def series_catalog(self) -> list[SeriesInfo]:
        """Documented series this provider exposes out of the box."""
        return []

    def series_info(self, source_id: str) -> SeriesInfo | None:
        return next((s for s in self.series_catalog() if s.source_id == str(source_id)), None)

    def search_series(self, query: str) -> list[SeriesInfo]:
        q = query.lower().strip()
        return [s for s in self.series_catalog()
                if q in s.code.lower() or q in s.name.lower() or q in s.description.lower()
                or q == s.source_id.lower()]

    # --- metadata / request validation ---------------------------------------------------

    def fetch_asset_info(self, provider_symbol: str) -> AssetInfo | None:
        return None

    def fetch_instrument_reference(
        self, identifier_type: str, identifier_value: str, as_of: date | None = None
    ) -> list[InstrumentReference]:
        """Return canonicalizable instrument references for a declared provider capability."""
        self.require_capability(InstrumentReferenceCapability, "fetch_instrument_reference", identifier_value)
        raise ProviderError(f"{self.name} does not provide instrument references.")

    def check_availability(
        self, frequency: Frequency, start: date, end: date, today: date | None = None
    ) -> Frequency:
        """Validate the request and return the native frequency to download.

        Raises DataUnavailableError with a suggestion when the provider cannot serve it.
        """
        caps = self.capabilities
        source = caps.source_frequency(frequency)
        if source is None:
            supported = ", ".join(f.value for f in caps.supported())
            raise DataUnavailableError(
                f"{self.name} does not provide {frequency.value} bars.",
                suggestion=f"Supported frequencies: {supported}.",
            )
        lookback = caps.market_data.native_frequencies[source]
        if lookback is not None:
            today = today or date.today()
            earliest = today - timedelta(days=lookback)
            if start < earliest:
                longer = [
                    f.value
                    for f in caps.supported()
                    if (lb := caps.max_lookback_days(f)) is None
                    or today - timedelta(days=lb) <= start
                ]
                raise DataUnavailableError(
                    f"{self.name} only keeps {frequency.value} bars for the last {lookback} days "
                    f"(earliest {earliest.isoformat()}); requested start {start.isoformat()}.",
                    suggestion=(
                        f"Use a start date on/after {earliest.isoformat()} or one of: "
                        f"{', '.join(longer)}."
                    ),
                    coverage_start=earliest,
                )
        if end < start:
            raise DataUnavailableError("End date is before start date.")
        return source


def _market_data_supported(p: DataProvider) -> bool:
    md = p.capabilities.market_data
    return bool(md and md.native_frequencies)


def _series_supported(p: DataProvider) -> bool:
    # supports_series is the single source of truth; a declared SeriesCapability must agree with it
    declared = p.capabilities.series
    if declared is not None and declared.supported != bool(p.supports_series):
        raise ValueError(
            f"Provider '{p.code}': supports_series={p.supports_series} contradicts "
            f"SeriesCapability(supported={declared.supported}).")
    return bool(p.supports_series)


def _declared(field_name: str) -> Callable[[DataProvider], bool]:
    def check(p: DataProvider) -> bool:
        cap = getattr(p.capabilities, field_name)
        return bool(cap and cap.supported)
    return check


_SUPPORT_CHECKS: dict[type, Callable[[DataProvider], bool]] = {
    MarketDataCapability: _market_data_supported,
    SeriesCapability: _series_supported,
    InstrumentReferenceCapability: _declared("instrument_reference"),
    IdentifierMappingCapability: _declared("identifier_mapping"),
    CorporateActionsCapability: _declared("corporate_actions"),
    FundamentalsCapability: _declared("fundamentals"),
    FixedIncomeCapability: _declared("fixed_income"),
    FuturesCapability: _declared("futures"),
}
