"""Alpaca Market Data API (US stocks and ETFs), free plan: proof-of-concept automated US source.

Verified on 2026-09-24 in the official documentation (docs.alpaca.markets):
* ``GET https://data.alpaca.markets/v2/stocks/bars`` - params symbols, timeframe (1Day), start/end
  (YYYY-MM-DD, inclusive), adjustment (raw | split | dividend | spin-off | all), feed (sip | iex | otc |
  boats), limit (<= 10000), sort, page_token; response ``{"bars": {SYMBOL: [{t,o,h,l,c,v,n,vw}]},
  "next_page_token": ...}``.
* Daily bars aggregate the trades of the day "in New York": the bar timestamp is New York midnight in
  UTC (``2023-09-29T04:00:00Z`` in EDT, 05:00Z in EST). The session date is therefore the New York
  date of ``t``; any other time of day is rejected (never guessed).
* ``asof`` (default today) maps renamed symbols: META also returns FB's bars before 2022-06-09.
* ``GET https://data.alpaca.markets/v1/corporate-actions`` - types forward_split, reverse_split,
  cash_dividend, stock_dividend, spin_off, mergers...; filtered by PROCESS date; each action has
  ``ex_date``; splits carry ``new_rate``/``old_rate``, cash dividends ``rate`` per share.
* ``GET https://paper-api.alpaca.markets/v2/assets/{symbol}`` - ``exchange`` in AMEX, ARCA, BATS, NYSE,
  NASDAQ, NYSEARCA, OTC; ``class`` us_equity does NOT distinguish stocks from ETFs.
* Authentication: headers ``APCA-API-KEY-ID`` / ``APCA-API-SECRET-KEY`` (from env, never in code).

Limitations (decision 2026-09-24; feed sip supported 2026-10-15, NOT adopted)
* Free plan ("Basic"): history since 2016 only; requests before 2016-01-01 are DATA NOT AVAILABLE.
* Feed ``sip`` (supported, NOT adopted - see the terms below): consolidated CTA/UTP tape - prices and the
  CONSOLIDATED volume of all US exchanges. Observed 2026-10-15 with the LMF account (free plan): NVDA daily bars
  from 2016-01-04 (the first session of 2016). The free plan forbids querying the latest 15 minutes of SIP data
  (Alpaca docs: historical data "latest 15 minutes" limitation; observed: HTTP 403 "subscription does not permit
  querying recent SIP data" for an ``end`` of today's date or a timestamp 5 min ago, 200 for 16 min ago), so with
  ``sip`` the request ``end`` is capped at now - 16 min (``SIP_RECENT_LIMIT``).
* Feed ``iex``: prices and VOLUME of the IEX exchange only (a fraction of the consolidated volume); CONTINUOUS
  history only from 2020-07-27 (``IEX_FIRST_SESSION``). Observed on 2026-09-25 when loading 547 listings from 2016:
  523 start exactly on 2020-07-27 (the others were listed later); before it the feed returns only isolated bars (one
  bar in 2018 or 2019 for 19 symbols, a 2018-10..2019-10 block followed by a 9-month gap for IBKR). Such fragments
  would create false returns, so with ``iex`` requests before that date are DATA NOT AVAILABLE and earlier bars are
  dropped (noted in the lineage). This is an empirical observation of the data, not a documented Alpaca rule.
* IEX and SIP bars are DIFFERENT DATASETS (NVDA 2026-10-14: volume 119.4 M on sip vs 3.4 M on iex; prices may
  differ slightly): a series is never mixed. The feed is the provider's ``dataset_basis`` ("alpaca feed=<feed>"),
  written at the head of every ingestion's lineage; ``MarketDataService.ensure_bars`` deletes and re-downloads the
  WHOLE stored history of a listing whose stored ingestions were made with another feed.
* Only active and inactive assets Alpaca still lists; no survivorship-free universe.
* Prices are requested RAW and adjusted here from the official corporate-action records (splits back-
  adjusted, cash dividends on the ex-date), the same basis as the other providers. Stock dividends,
  spin-offs, mergers and unit splits are NOT applied: when present they are reported in the lineage. A dividend the
  source reports twice is applied once only when the pair was REVIEWED as a duplicate (``apply_reviews``,
  ``data.corporate_action_reviews``; actions basis v2, ``ACTIONS_BASIS``).
* Usage terms (read 2026-10-15, data/licensing.py): Alpaca Terms and Conditions and Customer Agreement section 30
  apply to all market data of the plan (personal and non-commercial use, no reproduction or distribution without
  written consent; NASDAQ OMX / NYSE subscriber agreements incorporated): status ``academic_use_assumed`` for iex.
  Alpaca's paper-trading page: a paper-only account is "only entitled to receive and make use of IEX market data" -
  so the switch to ``sip`` requested on 2026-10-16 was stopped pending a licence decision; the
  default feed stays ``iex`` (``LMF_ALPACA_FEED``).
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd

from lmf_quant.config import get_settings
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.adjustments import split_adjust
from lmf_quant.data.providers.base import (
    AssetInfo,
    CorporateActionsCapability,
    DataProvider,
    IdentifierMappingCapability,
    InstrumentReference,
    InstrumentReferenceCapability,
    ProviderCapabilities,
    RateLimiter,
)
from lmf_quant.data.schema import BAR_COLUMNS, empty_bars

log = logging.getLogger(__name__)

FIRST_DATE = date(2016, 1, 1)           # "Historical data timeframe: Since 2016" (Alpaca docs, free plan)
IEX_FIRST_SESSION = date(2020, 7, 27)   # first session of CONTINUOUS iex-feed history (observed, see notes)
# first date of continuous history per feed (coverage_start): sip observed from 2016-01-04, the first 2016 session
FEED_FIRST_DATE = {"iex": IEX_FIRST_SESSION, "sip": FIRST_DATE}
SIP_RECENT_LIMIT = timedelta(minutes=16)   # free plan: the latest 15 min of SIP data cannot be queried (+1 min margin)
NEW_YORK = "America/New_York"
# Alpaca exchange code -> ISO 10383 MIC of the LISTING exchange (not the data feed)
EXCHANGE_TO_MIC = {"NYSE": "XNYS", "NASDAQ": "XNAS", "ARCA": "ARCX", "NYSEARCA": "ARCX", "AMEX": "XASE",
                   "BATS": "BATS"}
# the corporate-actions API filters on PROCESS date (fetch_corporate_actions_raw): query window around the ex-dates,
# [start - 30 d, end + 120 d]. Bars AND ledger use that same answer since the actions basis v2 (``ACTIONS_BASIS``).
PROCESS_LAG_BEFORE = timedelta(days=30)
PROCESS_LAG_AFTER = timedelta(days=120)
# Corporate-actions part of the dataset basis (decision of the user 2026-10-18; ``dataset_basis``). The bars of
#   v1 (implicit, every download before 2026-10-18, lineage "alpaca feed=<feed>"): applied the actions with PROCESS
#      date in [start - 30 d, end + 30 d] (a dividend paid > 30 d after an ex-date near the end of a download was lost:
#      HRL 2026-10-13) and EVERY copy of a dividend the source reported twice (TDG 2025-09-02 180 = 2 x 90);
#   v2: apply what the ledger records - process date in [start - 30 d, end + 120 d] - and each REVIEWED duplicate once
#      (``data.corporate_action_reviews``, table ``REVIEW_TABLE``; unreviewed possible duplicates are still applied as
#      reported and warned). A new basis refreshes every stored Alpaca history in full (``MarketDataService``).
ACTIONS_BASIS = "actions=v2"
APPLIED_ACTIONS = ("forward_splits", "reverse_splits", "cash_dividends")
REPORTED_ACTIONS = ("stock_dividends", "spin_offs", "unit_splits", "cash_mergers", "stock_mergers",
                    "stock_and_cash_mergers", "redemptions", "worthless_removals", "rights_distributions",
                    "reorganizations", "capital_gains_distributions")


def session_dates(timestamps: list[str]) -> pd.DatetimeIndex:
    """Alpaca daily ``t`` (New York midnight in UTC) -> session date at 00:00 UTC (canonical)."""
    utc = pd.to_datetime(pd.Series(timestamps), utc=True)
    local = utc.dt.tz_convert(NEW_YORK)
    off = local[(local.dt.hour != 0) | (local.dt.minute != 0) | (local.dt.second != 0)]
    if len(off):
        raise ProviderError(f"Alpaca daily bar timestamp {off.iloc[0].isoformat()} is not New York midnight: "
                            "unknown session convention, bars not stored.")
    return pd.DatetimeIndex(local.dt.tz_localize(None).dt.normalize()).tz_localize("UTC").rename("ts")


def apply_reviews(actions: dict, symbol: str) -> tuple[dict, list[str]]:
    """The cash dividends the bars apply: every copy as the source reported it, EXCEPT the copy of a reviewed duplicate
    (``corporate_action_reviews.match``: the reviewed pair is in the answer, one copy matches ``not_applied``). Returns
    (actions, lineage notes); a review whose ex-date the answer covers but which does not apply drops nothing and is
    noted (the source changed: both copies applied, the ledger keeps the generic flag and runs warn)."""
    from lmf_quant.data import corporate_action_reviews as rvw

    items = list(actions.get("cash_dividends") or [])
    notes, drop = [], []
    for rv, _pair, not_applied in rvw.match("alpaca", symbol, items):
        if not_applied is None:
            notes.append(f"reviewed {rv.review_id} ({rvw.REVIEW_TABLE}): two legitimate distributions of {rv.rate:g}, "
                         "both applied")
            continue
        drop.append(id(not_applied))
        notes.append(f"reviewed duplicate {rv.review_id} ({rvw.REVIEW_TABLE}, {rv.pattern}): Alpaca action "
                     f"{not_applied.get('id')} NOT applied - the same {rv.rate:g} distribution is applied once")
    for rv in rvw.unmatched("alpaca", symbol, items):
        n = sum(1 for a in items if str(a.get("ex_date"))[:10] == rv.ex_date and rvw._same_rate(a.get("rate"), rv.rate))
        notes.append(f"review {rv.review_id} ({rvw.REVIEW_TABLE}) NOT applicable: the answer has {n} cop"
                     f"{'y' if n == 1 else 'ies'} of {rv.rate:g} on {rv.ex_date}, not the reviewed pair - every copy "
                     "applied as reported")
    if not drop:
        return actions, notes
    return {**actions, "cash_dividends": [a for a in items if id(a) not in drop]}, notes


def apply_actions(bars: pd.DataFrame, actions: dict) -> tuple[pd.DataFrame, list[str]]:
    """Raw bars + corporate actions -> canonical bars (split-adjusted prices, split ratio and cash
    dividend on the ex-date). Returns the notes to record in the lineage."""
    out, notes = bars.copy(), []
    days = {d.date(): d for d in out.index}
    for kind in ("forward_splits", "reverse_splits"):
        for a in actions.get(kind) or []:
            ex = date.fromisoformat(a["ex_date"])
            if ex not in days:
                notes.append(f"{kind[:-1]} with ex-date {ex} has no bar in the range: not applied")
                continue
            if not (a.get("old_rate") and a.get("new_rate")):
                notes.append(f"{kind[:-1]} on {ex} without rates: not applied")
                continue
            out.loc[days[ex], "split_ratio"] *= float(a["new_rate"]) / float(a["old_rate"])
    for a in actions.get("cash_dividends") or []:
        ex = date.fromisoformat(a["ex_date"])
        ccy = (a.get("currency") or "USD").upper()
        if ex not in days:
            notes.append(f"cash dividend with ex-date {ex} has no bar in the range: not applied")
            continue
        if ccy != "USD":
            notes.append(f"cash dividend on {ex} in {ccy}: not applied (bars are in USD)")
            continue
        out.loc[days[ex], "dividends"] += float(a["rate"])
    for kind in REPORTED_ACTIONS:
        for a in actions.get(kind) or []:
            when = a.get("ex_date") or a.get("effective_date") or a.get("process_date")
            notes.append(f"{kind[:-1]} on {when}: DATA NOT AVAILABLE as a price adjustment (not applied)")
    if (out["split_ratio"] != 1.0).any():
        out = split_adjust(out)
    return out, notes


class AlpacaProvider(DataProvider):
    code = "alpaca"
    name = "Alpaca Market Data (free plan)"
    requires_key = True

    def __init__(self, key_id: str | None = None, secret: str | None = None, feed: str | None = None,
                 timeout: float | None = None, rate_limit_per_minute: int = 150, licence_check: bool = True):
        s = get_settings()
        # an explicit argument (even "") wins over the environment
        self._key = key_id if key_id is not None else (
            s.alpaca_api_key_id.get_secret_value() if s.alpaca_api_key_id else None)
        self._secret = secret if secret is not None else (
            s.alpaca_api_secret_key.get_secret_value() if s.alpaca_api_secret_key else None)
        # an unsupported feed (otc, boats, a typo) is refused on use, not at registry construction
        self.feed = (feed or s.alpaca_feed or "").strip().lower()
        self._licence_check = licence_check      # tests of the feed mechanics only (no network) turn it off
        self.data_url, self.trading_url = s.alpaca_data_url.rstrip("/"), s.alpaca_trading_url.rstrip("/")
        self._timeout = timeout or s.http_timeout_seconds
        self._limiter = RateLimiter(rate_limit_per_minute)   # free plan: 200 calls/min (Alpaca docs)
        self._caps = ProviderCapabilities(
            corporate_actions=CorporateActionsCapability(
                supported=True,
                actions_supported=("splits", "dividends", "other"),
            ),
            instrument_reference=InstrumentReferenceCapability(
                supported=True,
                supported_identifiers=("symbol", "ticker", "cusip", "isin"),
            ),
            identifier_mapping=IdentifierMappingCapability(
                supported=True,
                temporal_resolution=False,
            ),
            native_frequencies={Frequency.D1: None},
            derived_frequencies={Frequency.W1: Frequency.D1, Frequency.MO1: Frequency.D1},
            asset_classes=(AssetClass.EQUITY, AssetClass.ETF), requires_api_key=True,
            rate_limit_per_minute=rate_limit_per_minute, supplies_adjusted_close=False,
            supplies_corporate_actions=True,
            notes=f"US stocks/ETFs since {FEED_FIRST_DATE.get(self.feed, 'n/a (unsupported feed)')}; feed "
                  f"'{self.feed}' (sip = consolidated CTA/UTP prices and volume, latest 15 min not queryable on the "
                  "free plan; iex = IEX prices and volume only, continuous from 2020-07-27); IEX and SIP series are "
                  "never mixed; raw prices adjusted from Alpaca corporate actions (splits, cash dividends); other "
                  "corporate actions reported, not applied. No survivorship-free coverage; identifiers are "
                  "current and source-provided where available, not historical permanent IDs.",
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def is_configured(self) -> bool:
        return bool(self._key and self._secret)

    @property
    def first_date(self) -> date:
        """First date with continuous history for the configured feed (the coverage start)."""
        self._require_feed()
        return FEED_FIRST_DATE[self.feed]

    def _require_feed(self) -> None:
        if self.feed not in FEED_FIRST_DATE:
            raise ProviderError(f"Alpaca feed {self.feed!r} is not supported: use one of {sorted(FEED_FIRST_DATE)} "
                                "(LMF_ALPACA_FEED).")
        if self._licence_check:
            # M5 (audit rt5): a feed whose licence decision is BLOCKED is refused, never silently used
            from lmf_quant.data.licensing import license_info

            state = ((license_info(self.code) or {}).get("feeds") or {}).get(self.feed, "")
            if state.upper().startswith("BLOCKED"):
                raise ProviderError(f"Alpaca feed {self.feed!r} is BLOCKED by the licence record "
                                    f"(data/licensing.py: {state}). Use LMF_ALPACA_FEED=iex, or record a licence "
                                    "decision for this feed first.")

    @property
    def dataset_basis(self) -> str:
        """Identity of the dataset the bars come from: stored bars of another basis are never extended with these
        (``MarketDataService.ensure_bars`` refreshes the whole history). Also the head of every provider note. Feed +
        corporate-actions basis (``ACTIONS_BASIS``): "alpaca feed=iex actions=v2" (before 2026-10-18: "alpaca feed=iex",
        actions v1)."""
        return f"alpaca feed={self.feed} {ACTIONS_BASIS}"

    def _now(self) -> datetime:
        return datetime.now(UTC)

    def _end_param(self, end: date) -> str:
        """``end`` as sent to the bars endpoint. A date is inclusive (the whole New York day); with sip on the free plan
        it is capped at now - 16 min, as a UTC timestamp, when that day ends later than the cap."""
        if self.feed != "sip":
            return end.isoformat()
        day_end = datetime.combine(end + timedelta(days=1), time(0), ZoneInfo(NEW_YORK)).astimezone(UTC)
        cap = self._now() - SIP_RECENT_LIMIT
        if day_end <= cap:
            return end.isoformat()
        return cap.strftime("%Y-%m-%dT%H:%M:%SZ")

    def check_availability(self, frequency, start, end, today=None):
        native = super().check_availability(frequency, start, end, today)
        if start < self.first_date:
            raise DataUnavailableError(
                f"DATA NOT AVAILABLE: Alpaca (feed {self.feed}) has no continuous history before {self.first_date}; "
                f"requested {start}.",
                suggestion=f"Start on/after {self.first_date} (mind the strategy warm-up), or import a CSV for "
                           "earlier history.",
                coverage_start=self.first_date)
        return native

    # --- HTTP ------------------------------------------------------------------------------

    def _get(self, url: str, params: dict) -> dict:
        if not self.is_configured():
            raise ProviderError("Alpaca credentials are not configured (LMF_ALPACA_API_KEY_ID / "
                                "LMF_ALPACA_API_SECRET_KEY).")
        self._require_feed()
        self._limiter.acquire()
        try:
            r = httpx.get(url, params=params, timeout=self._timeout,
                          headers={"APCA-API-KEY-ID": self._key, "APCA-API-SECRET-KEY": self._secret,
                                   "accept": "application/json"})
        except httpx.HTTPError as exc:
            raise ProviderError(f"Alpaca request failed: {exc}") from exc
        if r.status_code == 404:
            return {}
        if r.status_code != 200:
            raise ProviderError(f"Alpaca returned HTTP {r.status_code}: {r.text[:200]}")
        return r.json()

    def _pages(self, url: str, params: dict):
        token = None
        while True:
            page = self._get(url, {**params, **({"page_token": token} if token else {})})
            yield page
            token = page.get("next_page_token")
            if not token:
                return

    # --- DataProvider --------------------------------------------------------------------------

    def fetch_bars(self, provider_symbol: str, frequency: Frequency, start: date, end: date) -> pd.DataFrame:
        if frequency != Frequency.D1:
            raise ProviderError("Alpaca provider: daily bars only in this phase.")
        sym = provider_symbol.upper()
        rows: list[dict] = []
        for page in self._pages(f"{self.data_url}/v2/stocks/bars",
                                {"symbols": sym, "timeframe": "1Day", "start": start.isoformat(),
                                 "end": self._end_param(end), "adjustment": "raw", "feed": self.feed,
                                 "limit": 10000, "sort": "asc"}):
            rows += (page.get("bars") or {}).get(sym, [])
        if not rows:
            return empty_bars()
        bars = pd.DataFrame({"open": [r["o"] for r in rows], "high": [r["h"] for r in rows],
                             "low": [r["l"] for r in rows], "close": [r["c"] for r in rows],
                             "adj_close": np.nan, "volume": [float(r["v"]) for r in rows],
                             "dividends": 0.0, "split_ratio": 1.0},
                            index=session_dates([r["t"] for r in rows]))[BAR_COLUMNS]
        early = bars.index < pd.Timestamp(self.first_date, tz="UTC")
        dropped = int(early.sum())
        if dropped:
            bars = bars[~early]
        actions = self.fetch_corporate_actions_raw(sym, start, end)          # the ledger's window (basis v2)
        applied, reviewed = apply_reviews(actions, sym)                      # each reviewed duplicate once
        bars, notes = apply_actions(bars, applied)
        notes = reviewed + notes
        notes.insert(0, f"{self.dataset_basis}, adjustment=raw + corporate actions applied here")
        if dropped:
            notes.insert(1, f"{dropped} bar(s) before {self.first_date} dropped: feed {self.feed} history is not "
                            "continuous before it")
        bars.attrs["provider_note"] = "; ".join(notes)
        # B3.6.2: the records behind the adjustment, for the corporate-actions ledger (data.service)
        bars.attrs["corporate_action_batches"] = [self._batch(sym, start, end, actions)]
        return bars

    def _batch(self, symbol: str, start: date, end: date, actions: dict):
        from lmf_quant.data.corporate_actions import CorporateActionBatch, alpaca_records

        return CorporateActionBatch(
            provider=self.code, provider_symbol=symbol, origin="dataset", window=(start, end),
            # H1 (audit 2026-10-17): the query covered only these PROCESS dates - an event processed outside them
            # (or without a process date) is never judged disappeared by this batch
            process_window=(start - PROCESS_LAG_BEFORE, end + PROCESS_LAG_AFTER),
            records=alpaca_records(actions, symbol, self._now().date()),
            lineage={"provider": self.code, "endpoint": "/v1/corporate-actions", "symbol": symbol,
                     "ex_date_window": [start.isoformat(), end.isoformat()],
                     "process_date_window": [(start - PROCESS_LAG_BEFORE).isoformat(),
                                             (end + PROCESS_LAG_AFTER).isoformat()]})

    def fetch_corporate_actions(self, provider_symbol: str, start: date, end: date):
        """``DataProvider.fetch_corporate_actions`` (B3.6.1): every action with EX-date (mergers: effective date) in
        [start, end] as normalized ledger records (``corporate_actions.alpaca_records``; applied kinds and the ones
        only reported, with ``unsupported_reason``)."""
        sym = provider_symbol.upper()
        return self._batch(sym, start, end, self.fetch_corporate_actions_raw(sym, start, end))

    def fetch_corporate_actions_raw(self, symbol: str, start: date, end: date) -> dict:
        """Actions whose EX-date is in [start, end], as the API returns them ({kind: [records]}). The API filters by
        PROCESS date (verified 2026-10-17: AAPL's dividend ex 2020-08-07 / processed 2020-08-13 is returned for
        start=end=2020-08-13, not for 2020-08-07), and a cash dividend is processed on its payable date, up to 39 days
        after the ex-date in a sample of T, VZ, O, MO, XOM 2016-2026 (MO). The query window is therefore
        [start - 30 d, end + 120 d] (``PROCESS_LAG_*``; the +30 d the bars used before the actions basis v2 lost e.g.
        HRL's 2026-10-13 dividend, processed 2026-11-16) and filtered on ex-date here; the bars and the ledger read this
        same answer. Actions not processed yet but already announced are returned with a future process date."""
        out: dict[str, list] = {}
        for page in self._pages(f"{self.data_url}/v1/corporate-actions",
                                {"symbols": symbol, "start": (start - PROCESS_LAG_BEFORE).isoformat(),
                                 "end": (end + PROCESS_LAG_AFTER).isoformat(), "limit": 1000}):
            for kind, items in (page.get("corporate_actions") or page).items():
                if kind == "next_page_token" or not isinstance(items, list):
                    continue
                out.setdefault(kind, []).extend(items)
        keep = {}
        for kind, items in out.items():
            sel = []
            for a in items:
                when = a.get("ex_date") or a.get("effective_date")
                if when is None or start <= date.fromisoformat(when) <= end:
                    sel.append(a)
            keep[kind] = sel
        return keep

    def fetch_asset_info(self, provider_symbol: str) -> AssetInfo | None:
        a = self._get(f"{self.trading_url}/v2/assets/{provider_symbol.upper()}", {})
        if not a:
            return None
        if a.get("class") != "us_equity":
            raise ProviderError(f"Alpaca asset {provider_symbol} has class {a.get('class')!r}: only us_equity "
                                "is supported in this phase.")
        return AssetInfo(provider_symbol=a["symbol"], name=a.get("name"), currency="USD",
                         exchange=EXCHANGE_TO_MIC.get(a.get("exchange", ""), a.get("exchange")),
                         timezone=NEW_YORK,
                         asset_class=None,   # us_equity covers stocks AND ETFs: stated by the user
                         first_trade_date=None,
                         classification_source=f"alpaca: class=us_equity, exchange={a.get('exchange')}, "
                                               f"status={a.get('status')} (stock vs ETF not given)")

    def fetch_instrument_reference(
        self, identifier_type: str, identifier_value: str, as_of: date | None = None
    ) -> list[InstrumentReference]:
        self.require_capability(InstrumentReferenceCapability, "fetch_instrument_reference", identifier_value)
        kind = (identifier_type or "symbol").strip().lower()
        if kind not in {"symbol", "ticker", "cusip", "isin"}:
            raise DataUnavailableError(
                f"DATA NOT AVAILABLE: Alpaca supports only symbol/ticker/CUSIP/ISIN references, not '{identifier_type}'."
            )
        if as_of is not None:
            raise DataUnavailableError(
                "DATA NOT AVAILABLE: Alpaca identifier lookups are current-only and do not provide historical PIT resolution."
            )
        asset = self._get(f"{self.trading_url}/v2/assets/{identifier_value.upper()}", {})
        if not asset:
            raise DataUnavailableError(
                f"DATA NOT AVAILABLE: Alpaca has no current asset record for {identifier_type}={identifier_value}."
            )
        if asset.get("class") != "us_equity":
            raise DataUnavailableError(
                f"DATA NOT AVAILABLE: Alpaca asset {identifier_value} is class {asset.get('class')!r}, not a supported us_equity listing."
            )
        symbol = (asset.get("symbol") or identifier_value).upper()
        exchange = EXCHANGE_TO_MIC.get(asset.get("exchange", ""), asset.get("exchange"))
        metadata = {
            "exchange": exchange,
            "market": "NASDAQ/NYSE/AMEX/ARCA",
            "status": asset.get("status"),
            "locale": "US",
            "source": "alpaca",
            "venue": asset.get("exchange"),
            "ticker": symbol,
            "currency": "USD",
            "mic": exchange,
            "price_scale": 1,
        }
        normalized = {
            "identifier_type": kind.upper(),
            "identifier_value": identifier_value.upper(),
            "owner_type": "listing",
            "security_id": None,
            "listing_id": None,
            "name": asset.get("name"),
            "classification": "equity" if asset.get("class") == "us_equity" else "unknown",
            "classification_source": "alpaca: us_equity",
            "valid_from": None,
            "valid_to": None,
            "source": "alpaca",
            "dataset": "alpaca_us_equities",
            "retrieved_at": date.today(),
            "raw_hash": hashlib.sha256(json.dumps(asset, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "normalized_hash": hashlib.sha256(json.dumps({
                "identifier_type": kind.upper(),
                "identifier_value": identifier_value.upper(),
                "owner_type": "listing",
                "exchange": exchange,
                "currency": "USD",
                "ticker": symbol,
                "status": asset.get("status"),
            }, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "metadata": metadata,
        }
        return [InstrumentReference(**normalized)]
