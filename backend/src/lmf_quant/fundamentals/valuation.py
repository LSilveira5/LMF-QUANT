"""ValuationMetricsCalculator (phase C, block 16): valuation multiples that cross market data and fundamentals.

On a date ``as_of`` two time domains meet: the LAST FUNDAMENTALS AVAILABLE on that date (point-in-time,
``fundamentals.pit``) and the MARKET on that date (the listing's last close on or before it). Nothing of either
domain dated after ``as_of`` is used.

* ``market_cap`` = shares outstanding x traded close.
  - Shares: the latest share count available on ``as_of`` (CVM capital composition: paid-in minus treasury;
    SEC cover page ``dei:EntityCommonStockSharesOutstanding``), carried to the price date by the splits
    between the count date and ``as_of``.
  - Price: the TRADED close (the provider-basis close x splits after that date, i.e. the price actually
    quoted on the day - split-adjusted history is un-adjusted, never re-estimated).
  - DATA NOT AVAILABLE (never an approximation) when: the price source reports no split events (e.g.
    COTAHIST raw prices: a split after the count date could not be seen); the share count is older than
    ``MAX_SHARE_COUNT_AGE_DAYS``; the company has several share classes (CVM preferred shares > 0 - one
    listing's price does not value the other class); the last close is older than ``MAX_PRICE_AGE_DAYS``;
    the listing and the fundamentals are in different currencies; the price history does not reach the count
    date.
* ``enterprise_value`` = market cap + net debt + minority interest (all at the latest balance sheet available;
  a SEC filer that reports no minority-interest tag contributes nothing, shown as "not reported").
* ``ev_ebitda`` = enterprise value / EBITDA (``basis`` ttm or fy); EBITDA <= 0: DATA NOT AVAILABLE.
* ``dividend_yield`` = cash dividends per share with ex-date in (as_of - 365 days, as_of] / close on as_of,
  both on the provider basis (the ratio is basis-free). Needs a price source that reports dividends (zero
  cannot be told from "not reported" otherwise) and a price history covering the whole window.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from lmf_quant.core.errors import ValidationError
from lmf_quant.fundamentals.normalization import MAPPING_VERSION, NormalizedMetric, normalized
from lmf_quant.fundamentals.pit import _check_as_of

VALUATION_METRICS = ("market_cap", "enterprise_value", "ev_ebitda", "dividend_yield")
MAX_SHARE_COUNT_AGE_DAYS = 200     # a quarterly filing plus its filing delay
MAX_PRICE_AGE_DAYS = 7
DIVIDEND_WINDOW_DAYS = 365
# providers whose bars carry split and dividend events (ProviderCapabilities.supplies_corporate_actions)
CORPORATE_ACTION_PROVIDERS = frozenset({"yahoo", "alpaca", "tesouro_direto"})


@dataclass
class ListingPrices:
    """What the calculator needs of a listing: provider-basis bars (close, dividends, split_ratio) and whether
    the source reports split / dividend events."""

    symbol: str
    currency: str
    provider: str | None
    bars: pd.DataFrame
    splits_known: bool
    dividends_known: bool
    coverage_note: str = ""


def corporate_action_coverage(provider: str | None, metadata: dict | None) -> tuple[bool, bool, str]:
    """(splits known, dividends known, note) for a listing's price source."""
    if provider in CORPORATE_ACTION_PROVIDERS:
        return True, True, f"{provider} reports splits and dividends"
    if provider == "csv":
        files = (metadata or {}).get("csv_sources") or []
        ca = [f.get("corporate_actions") for f in files]
        if files and all(c is not None for c in ca):
            both = all(c["splits"] and c["dividends"] for c in ca)
            return (all(c["splits"] for c in ca), all(c["dividends"] for c in ca),
                    "CSV: Splits / Dividends columns present in every imported file" if both
                    else "CSV: some file lacks a Splits or Dividends column")
        return False, False, "CSV imported without a record of its Splits / Dividends columns"
    return False, False, f"{provider or 'unknown source'} reports no split or dividend events"


@dataclass
class ValuationMetric:
    metric: str
    status: str
    as_of: date
    value: float | None = None
    unit: str | None = None
    basis: str | None = None
    price_date: date | None = None
    traded_close: float | None = None
    shares: float | None = None
    shares_date: date | None = None
    market_cap: float | None = None
    currency: str | None = None
    formula: str | None = None
    components: list[dict] = field(default_factory=list)
    mapping_version: str = MAPPING_VERSION
    reason: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class _NA(Exception):
    pass


def _na(metric, as_of, reason) -> ValuationMetric:
    return ValuationMetric(metric, "unavailable", as_of, reason=f"DATA NOT AVAILABLE: {reason}")


def _need(m: NormalizedMetric) -> NormalizedMetric:
    if m.status != "available":
        raise _NA((m.reason or m.metric).replace("DATA NOT AVAILABLE: ", ""))
    return m


def _bars_until(listing: ListingPrices, as_of: date) -> pd.DataFrame:
    b = listing.bars
    return b[b.index.date <= as_of]


def _price(listing: ListingPrices, as_of: date) -> tuple[date, float, float, float]:
    """(price date, provider-basis close, traded close, splits after that date) of the last close <= as_of."""
    b = _bars_until(listing, as_of)
    b = b[b["close"].notna()]
    if b.empty:
        raise _NA(f"{listing.symbol}: no close on or before {as_of}")
    ts = b.index[-1]
    if (as_of - ts.date()).days > MAX_PRICE_AGE_DAYS:
        raise _NA(f"{listing.symbol}: last close {ts.date()} is more than {MAX_PRICE_AGE_DAYS} days before {as_of}")
    splits = listing.bars["split_ratio"].replace(0.0, 1.0).fillna(1.0)
    after = float(np.prod(splits[splits.index > ts].to_numpy()))
    close = float(b["close"].iloc[-1])
    return ts.date(), close, close * after, after


def market_cap(facts: pd.DataFrame, listing: ListingPrices, as_of: date) -> ValuationMetric:
    as_of = _check_as_of(as_of)
    try:
        if not listing.splits_known:
            raise _NA(f"{listing.symbol}: {listing.coverage_note} - a split after the share-count date could not be "
                      "seen, so shares x price would be unreliable")
        sh = _need(normalized(facts, "shares_outstanding", as_of))
        if sh.regulator == "CVM":
            pref = _need(normalized(facts, "preferred_shares_outstanding", as_of))
            if pref.period_end != sh.period_end:
                raise _NA("share classes reported at different dates")
            if pref.value != 0:
                raise _NA(f"{pref.value:,.0f} preferred shares outstanding: several share classes - one listing's "
                          "price does not value the other class")
        d0 = sh.period_end
        if (as_of - d0).days > MAX_SHARE_COUNT_AGE_DAYS:
            raise _NA(f"latest share count available is from {d0}, older than {MAX_SHARE_COUNT_AGE_DAYS} days")
        if listing.bars.empty or listing.bars.index[0].date() > d0:
            raise _NA(f"{listing.symbol}: price history does not reach the share-count date {d0} (splits since then "
                      "unknown)")
        pdate, close, traded, after = _price(listing, as_of)
        splits = listing.bars["split_ratio"].replace(0.0, 1.0).fillna(1.0)
        between = splits[(splits.index.date > d0) & (splits.index.date <= pdate)]
        factor = float(np.prod(between.to_numpy()))
        shares = sh.value * factor
        mc = shares * traded
        comps = [{**c, "part": "shares_outstanding"} for c in sh.components]
        comps.append({"part": "price", "term": "traded_close", "source": listing.provider, "symbol": listing.symbol,
                      "date": pdate, "provider_basis_close": close, "splits_after_price_date": after,
                      "traded_close": traded, "unit": listing.currency})
        if len(between):
            comps.append({"part": "shares_outstanding", "term": "splits_since_count",
                          "events": [{"date": d.date(), "ratio": float(r)} for d, r in between.items()],
                          "factor": factor})
        return ValuationMetric("market_cap", "available", as_of, mc, listing.currency, None, pdate, traded, shares, d0,
                               mc, listing.currency, "shares_outstanding x split factor since count x traded close",
                               comps)
    except _NA as exc:
        return _na("market_cap", as_of, str(exc))


def valuation(facts: pd.DataFrame | None, listing: ListingPrices, metric: str, as_of: date,
              basis: str = "ttm") -> ValuationMetric:
    """One valuation metric of a listing on ``as_of`` (module notes)."""
    as_of = _check_as_of(as_of)
    if metric not in VALUATION_METRICS:
        raise ValidationError(f"Unknown valuation metric {metric!r}; one of {VALUATION_METRICS}")
    if metric == "dividend_yield":
        return dividend_yield(listing, as_of)
    if facts is None:
        return _na(metric, as_of, f"{listing.symbol}: no issuer linked to this listing's security")
    mc = market_cap(facts, listing, as_of)
    if metric == "market_cap" or mc.status != "available":
        return mc if metric == "market_cap" else _na(metric, as_of, mc.reason.replace("DATA NOT AVAILABLE: ", ""))
    try:
        nd = _need(normalized(facts, "net_debt", as_of))
        if nd.unit != listing.currency:
            raise _NA(f"fundamentals in {nd.unit}, listing quoted in {listing.currency}")
        mi = normalized(facts, "minority_interest", as_of)
        comps = [{**c, "part": "market_cap"} for c in mc.components] + [{**c, "part": "net_debt"}
                                                                          for c in nd.components]
        if mi.status == "available" and mi.period_end == nd.period_end:
            mi_value = mi.value
            comps += [{**c, "part": "minority_interest"} for c in mi.components]
        elif nd.regulator == "SEC" and mi.status != "available":
            mi_value = 0.0
            comps.append({"part": "minority_interest", "term": "minority_interest", "value": None,
                          "note": "not reported by the filer (optional term)"})
        else:
            raise _NA(f"minority interest not available at the net-debt date {nd.period_end}")
        ev = mc.market_cap + nd.value + mi_value
        base = dict(price_date=mc.price_date, traded_close=mc.traded_close, shares=mc.shares,
                    shares_date=mc.shares_date, market_cap=mc.market_cap, currency=listing.currency)
        if metric == "enterprise_value":
            return ValuationMetric("enterprise_value", "available", as_of, ev, listing.currency, None, **base,
                                   formula="market_cap + net_debt + minority_interest", components=comps)
        ebitda = _need(normalized(facts, "ebitda", as_of, basis=basis))
        if ebitda.value <= 0:
            raise _NA(f"EBITDA {ebitda.value:,.0f} <= 0: EV/EBITDA undefined")
        comps += [{**c, "part": "ebitda"} for c in ebitda.components]
        return ValuationMetric("ev_ebitda", "available", as_of, ev / ebitda.value, "ratio", basis, **base,
                               formula="(market_cap + net_debt + minority_interest) / ebitda", components=comps)
    except _NA as exc:
        return _na(metric, as_of, str(exc))


def dividend_yield(listing: ListingPrices, as_of: date) -> ValuationMetric:
    as_of = _check_as_of(as_of)
    try:
        if not listing.dividends_known:
            raise _NA(f"{listing.symbol}: {listing.coverage_note} - zero dividends cannot be told from 'not reported'")
        start = as_of - timedelta(days=DIVIDEND_WINDOW_DAYS)
        b = listing.bars
        if b.empty or b.index[0].date() > start + timedelta(days=MAX_PRICE_AGE_DAYS):
            raise _NA(f"{listing.symbol}: price history does not cover the {DIVIDEND_WINDOW_DAYS}-day window before "
                      f"{as_of}")
        pdate, close, traded, _ = _price(listing, as_of)
        w = b[(b.index.date > start) & (b.index.date <= as_of)]
        paid = w[w["dividends"] > 0]["dividends"]
        dps = float(paid.sum())
        comps = [{"part": "dividends", "ex_date": d.date(), "per_share_provider_basis": float(v), "source":
                  listing.provider} for d, v in paid.items()]
        comps.append({"part": "price", "date": pdate, "provider_basis_close": close, "source": listing.provider})
        return ValuationMetric("dividend_yield", "available", as_of, dps / close, "ratio", None, pdate, traded,
                               currency=listing.currency,
                               formula=f"cash dividends per share with ex-date in the last {DIVIDEND_WINDOW_DAYS} days"
                                       " / close (same price basis)", components=comps)
    except _NA as exc:
        return _na("dividend_yield", as_of, str(exc))
