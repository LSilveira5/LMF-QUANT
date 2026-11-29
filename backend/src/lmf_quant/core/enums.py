"""Domain enumerations shared across layers."""

from __future__ import annotations

from enum import StrEnum

import pandas as pd


class Frequency(StrEnum):
    """Bar frequency.

    Month is ``1mo`` (not ``1M``) to avoid confusion with one minute (``1m``).
    """

    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    M30 = "30m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"
    W1 = "1w"
    MO1 = "1mo"

    @property
    def is_intraday(self) -> bool:
        return self in _INTRADAY

    @property
    def periods_per_year(self) -> float:
        """Annualization factor. Daily uses 252 trading days (B3 and US convention).

        Intraday factors assume a 6.5h session (US); they are approximations and are
        reported as such in the methodology.
        """
        return _PERIODS_PER_YEAR[self]

    @property
    def pandas_rule(self) -> str:
        return _PANDAS_RULE[self]

    @property
    def timedelta(self) -> pd.Timedelta | None:
        """Nominal bar length for intraday/daily frequencies; None for calendar-based ones."""
        return _TIMEDELTA.get(self)


_INTRADAY = {Frequency.M1, Frequency.M5, Frequency.M15, Frequency.M30, Frequency.H1, Frequency.H4}

_PERIODS_PER_YEAR = {
    Frequency.M1: 252 * 390,
    Frequency.M5: 252 * 78,
    Frequency.M15: 252 * 26,
    Frequency.M30: 252 * 13,
    Frequency.H1: 252 * 6.5,
    Frequency.H4: 252 * 6.5 / 4,
    Frequency.D1: 252,
    Frequency.W1: 52,
    Frequency.MO1: 12,
}

_PANDAS_RULE = {
    Frequency.M1: "1min",
    Frequency.M5: "5min",
    Frequency.M15: "15min",
    Frequency.M30: "30min",
    Frequency.H1: "1h",
    Frequency.H4: "4h",
    Frequency.D1: "1D",
    Frequency.W1: "W-FRI",
    Frequency.MO1: "ME",
}

_TIMEDELTA = {
    Frequency.M1: pd.Timedelta(minutes=1),
    Frequency.M5: pd.Timedelta(minutes=5),
    Frequency.M15: pd.Timedelta(minutes=15),
    Frequency.M30: pd.Timedelta(minutes=30),
    Frequency.H1: pd.Timedelta(hours=1),
    Frequency.H4: pd.Timedelta(hours=4),
    Frequency.D1: pd.Timedelta(days=1),
}


class AssetClass(StrEnum):
    EQUITY = "equity"
    ETF = "etf"
    INDEX = "index"
    FX = "fx"
    COMMODITY = "commodity"
    CRYPTO = "crypto"
    FIXED_INCOME = "fixed_income"
    FUND = "fund"
    FUTURE = "future"
    RATE = "rate"
    CASH = "cash"
    OTHER = "other"


class ResolutionStatus(StrEnum):
    """Outcome of resolving a symbol (ticker, TICKER:MIC, former ticker, source alias) to a listing
    (``repositories.resolve_symbol``, block B3.2.1).

    HISTORICAL operations (an ``as_of`` or a ``period`` is given; every backtest / research / universe path):

    * ``TEMPORAL_MATCH`` - exactly one listing carried the ticker on ``as_of`` / at some time in ``period``, by a
      validity with a KNOWN start;
    * ``UNBOUNDED`` - exactly one listing matched, but only through a validity whose start is unknown (no
      ``valid_from`` and no ``listed_at``), or through a source alias (``asset_sources`` has no validity): a
      match, but not point-in-time evidence;
    * ``AMBIGUOUS`` - two or more listings matched: AmbiguousSymbolError (never a pick);
    * ``UNRESOLVED`` - no listing matched: DataUnavailableError "DATA NOT AVAILABLE" (listings that carried the
      ticker OUTSIDE the period are named in the message, never used).

    CURRENT operations (neither ``as_of`` nor ``period``: API lookups to edit / inspect a registered asset,
    registration, imports of the platform's own data) - INTENTIONALLY_CURRENT, never used by backtest / research
    / universe:

    * ``CURRENT`` - a listing carries the ticker today;
    * ``EVER_CARRIED`` - no listing carries it today: the fallback to the only listing that EVER carried it;
    * ``UNBOUNDED`` - a source alias (no validity)."""

    TEMPORAL_MATCH = "TEMPORAL_MATCH"
    UNBOUNDED = "UNBOUNDED"
    AMBIGUOUS = "AMBIGUOUS"
    UNRESOLVED = "UNRESOLVED"
    CURRENT = "CURRENT"
    EVER_CARRIED = "EVER_CARRIED"


class InstrumentType(StrEnum):
    """What a LISTING trades (finer than ``AssetClass``). Spot, perpetual and dated futures are
    distinct types and are never mixed. ``FUND`` = a fund quota whose kind (ETF, FII, FIAGRO,
    FIP, FIDC...) has not been confirmed by a classification source; ``ETF`` is only set from a
    provider/registry classification, never inferred from a B3 BDI code alone."""

    STOCK = "STOCK"
    BDR = "BDR"
    ETF = "ETF"
    FUND = "FUND"
    INDEX = "INDEX"
    CRYPTO_SPOT = "CRYPTO_SPOT"
    CRYPTO_PERPETUAL = "CRYPTO_PERPETUAL"
    CRYPTO_FUTURE = "CRYPTO_FUTURE"
    COMMODITY_SPOT = "COMMODITY_SPOT"
    COMMODITY_FUTURE = "COMMODITY_FUTURE"
    BOND = "BOND"
    CASH = "CASH"
    FX = "FX"
    RATE = "RATE"
    OTHER = "OTHER"


# asset_class kept for compatibility: the economic exposure; dated futures are FUTURE.
TYPE_TO_CLASS: dict[InstrumentType, AssetClass] = {
    InstrumentType.STOCK: AssetClass.EQUITY, InstrumentType.BDR: AssetClass.EQUITY,
    InstrumentType.ETF: AssetClass.ETF, InstrumentType.FUND: AssetClass.FUND, InstrumentType.INDEX: AssetClass.INDEX,
    InstrumentType.CRYPTO_SPOT: AssetClass.CRYPTO, InstrumentType.CRYPTO_PERPETUAL: AssetClass.CRYPTO,
    InstrumentType.CRYPTO_FUTURE: AssetClass.FUTURE, InstrumentType.COMMODITY_SPOT: AssetClass.COMMODITY,
    InstrumentType.COMMODITY_FUTURE: AssetClass.FUTURE, InstrumentType.BOND: AssetClass.FIXED_INCOME,
    InstrumentType.CASH: AssetClass.CASH, InstrumentType.FX: AssetClass.FX, InstrumentType.RATE: AssetClass.RATE,
    InstrumentType.OTHER: AssetClass.OTHER,
}
CLASS_TO_TYPE: dict[AssetClass, InstrumentType] = {
    AssetClass.EQUITY: InstrumentType.STOCK, AssetClass.ETF: InstrumentType.ETF, AssetClass.FUND: InstrumentType.FUND,
    AssetClass.INDEX: InstrumentType.INDEX, AssetClass.FIXED_INCOME: InstrumentType.BOND,
    AssetClass.FX: InstrumentType.FX,
    AssetClass.RATE: InstrumentType.RATE, AssetClass.CRYPTO: InstrumentType.CRYPTO_SPOT,
    AssetClass.COMMODITY: InstrumentType.COMMODITY_SPOT, AssetClass.CASH: InstrumentType.CASH,
    AssetClass.FUTURE: InstrumentType.OTHER,   # a provider "future" is usually a rolled front month, not a contract
    AssetClass.OTHER: InstrumentType.OTHER,
}


class IdentifierType(StrEnum):
    """Identifier kinds kept with validity periods (``asset_identifiers``). TICKER, FIGI and MIC
    belong to a listing, ISIN to a security. Provider symbols live in ``asset_sources``. MIC rows
    record the history of a listing's venue code when the SAME venue changed its MIC
    (``instruments.change_mic``, rule MIC-1)."""

    TICKER = "TICKER"
    ISIN = "ISIN"
    FIGI = "FIGI"
    CUSIP = "CUSIP"
    SEDOL = "SEDOL"
    MIC = "MIC"
    OTHER = "OTHER"


class PriceAdjustment(StrEnum):
    """Which price series the backtest trades and marks to market on.

    TOTAL_RETURN: OHLC scaled by adj_close/close, so dividends are reinvested implicitly.
    SPLIT_ONLY: provider close as delivered (split-adjusted only); dividends are ignored,
    which understates returns of dividend-paying assets. A warning is always emitted.
    CASH_INCOME: provider prices as delivered; distributions (dividends, coupons) are paid to
    cash on the ex-date and NOT reinvested - price return and income are then separate.
    """

    TOTAL_RETURN = "total_return"
    SPLIT_ONLY = "split_only"
    CASH_INCOME = "cash_income"


class ExecutionTiming(StrEnum):
    """When a signal computed with information up to the close of bar T is filled."""

    NEXT_OPEN = "next_open"
    NEXT_CLOSE = "next_close"


class BacktestStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
