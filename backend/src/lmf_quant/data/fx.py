"""Exchange rates from registered series, with lineage.

Every conversion names the series used (provider, source id), whether it was inverted, and
any cross leg. Routing (all series verified 2026-09-23):

  X/BRL, X in USD EUR JPY GBP CHF   BCB PTAX closing bulletin, sell rate   (<X>BRL_PTAX)
  USD/KRW  USD/JPY  USD/CHF         FRED H.10 (noon buying rates in New York)
  USD/CNY  USD/HKD                  FRED H.10 DEXCHUS / DEXHKUS (B3.5.4, first observation 1981-01-02; PTAX has no
                                    CNY or HKD - BCB Olinda Moedas, read 2026-10-09). CNY/BRL and HKD/BRL cross via
                                    USD (KRW-like). DEXCHUS is ONSHORE CNY: offshore RMB (CNH) is not an ISO 4217
                                    code and is rejected; HK RMB counters (XHKG listings in CNY) are converted with
                                    the onshore rate and warned (fx_onshore_proxy_for_offshore_rmb)
  USD/TWD                           FRED H.10 DEXTAUS (B3.5.6, same convention as DEXKOUS: TWD per 1 USD, noon buying rate
                                    in New York; the FRED CSV starts 1983-10-03). TWD/BRL crosses via USD on co-published
                                    dates only (KRW-like); the last H.10 observations lag (fx_stale_tail applies)
  USD/INR                           FRED H.10 DEXINUS (B3.5.7, same convention as DEXKOUS: INR per 1 USD, noon buying rate
                                    in New York; the FRED CSV starts 1973-01-02). INR/BRL crosses via USD on co-published
                                    dates only (KRW-like); the last H.10 observations lag (fx_stale_tail applies)
  USD/SEK  USD/NOK  USD/DKK         FRED H.10 DEXSDUS / DEXNOUS / DEXDNUS (B3.5.2 Europe, 2026-10-17, same convention as DEXKOUS:
                                    units per 1 USD, noon buying rate in New York; the FRED CSVs start 1971-01-04). SEK / NOK /
                                    DKK -> BRL cross via USD on co-published dates only (KRW-like); the last H.10 observations
                                    lag (fx_stale_tail applies)
  EUR/USD  GBP/USD                  FRED H.10 DEXUSEU / DEXUSUK (USD PER UNIT: the series are used as published, never inverted by
                                    mistake); EUR/BRL, GBP/BRL and CHF/BRL are BCB PTAX (direct), CHF/USD is FRED DEXSZUS
  inverse pairs                     1 / direct pair
  anything else                     cross via BRL, then via USD (e.g. KRW/BRL = KRW/USD x USD/BRL)

KRW is not quoted in PTAX, so KRW/BRL is always a cross of two sources with different
fixing times (New York noon vs Brasília ~13h); the lineage records this.

Stablecoins (F8, decision of the user: USDT and USDC only). They are distinct currencies, never USD:

  USDT/BRL  USDC/BRL                Binance spot daily close (BINANCE:<COIN>BRL; data.providers.binance_fx):
                                    an EXCHANGE PRICE, not an official fixing; fixing date = close date (the
                                    kline of UTC day D is dated D+1, so it is never used before it printed)
  coin/X, X in EUR JPY GBP CHF      cross via BRL with the PTAX, only on dates both were published (different
                                    fixing times: 00:00 UTC vs ~13h Brasília - stated in the lineage)
  USDT/USD                          Coinbase Exchange daily close (COINBASE:USDT-USD; data.providers.coinbase_public,
                                    decision 2026-10-15, accepted risk - EXPLORATORY): exchange price, fixing date =
                                    close date (candle of UTC day D dated D+1, 00:00 UTC)
  USDC/USD                          cross of two Coinbase closes: USDT-USD x 1/USDT-USDC (USDC-USD is not a Coinbase
                                    product - Coinbase converts USDC 1:1 off-book); same 00:00 UTC instant, only on
                                    dates both were published; never assumed to be 1
  coin/X, X in KRW CNY HKD          (only when no BRL route exists) cross via USD: coin/USD (Coinbase) x USD/X
                                    (FRED H.10), only on co-published dates
  A coin/USD rate is never derived through BRL. ROUTE PRIORITY (reproducibility): every pair that had a route before
  2026-10-15 keeps it (Binance via BRL comes first; USDT/USDC stays the Binance cross); the Coinbase legs only serve
  pairs that were DATA NOT AVAILABLE (coin/USD, coin/KRW/CNY/HKD). Without the Coinbase series registered they stay
  DATA NOT AVAILABLE.
  USDT/USDC                         cross via BRL of the two Binance closes (USDTBRL x 1/USDCBRL): both legs
                                    have the same 00:00 UTC fixing instant; no PTAX and no USD are involved
  other stablecoins (DAI, BUSD, EURC)  DATA NOT AVAILABLE

Cross legs are combined only on dates where both legs were published: nothing is filled in.

Fixing instants (``FIXING_TIME_UTC``; recorded in the lineage of every rate and leg as ``fixing_time_utc``). Each
fixing is dated by its publication date; its INSTANT is that date + the source's time of day (UTC), always the
conservative (latest) one:
  Binance daily close   00:00 UTC   the kline of UTC day D closes at 00:00 UTC of D+1 and is dated D+1
  Coinbase daily close  00:00 UTC   the candle of UTC day D closes at 00:00 UTC of D+1 and is dated D+1
  BCB PTAX closing      17:00 UTC   the closing bulletin is formed from the 10h-13h10 Brasilia windows and
                                    published after 13:10 Brasilia = 16:10 UTC (UTC-3; ~15:10 UTC in the
                                    Brazilian summer time that ended in 2019): 17:00 UTC bounds both
  FRED H.10             17:00 UTC   noon buying rates in New York = 16:00 UTC (EDT) or 17:00 UTC (EST)
A cross is valid at the instant of its LATEST leg (max of the legs' times).

Alignment to trading bars (``FXRate.as_of``):
  * by DATE (exchange-calendar listings, and any frequency other than daily): the last fixing dated on or before
    the bar date for bars and valuation, strictly before it for fills at the open. Unchanged since engine 0.3.0.
  * by INSTANT (24/7 listings with daily bars, ``utc_day_bars=True``): the bar of UTC day D is labelled at its open
    (00:00 UTC D) and closes at 00:00 UTC D+1. Bars and valuation use the last fixing whose instant is <= the bar
    close; fills at the open use the last fixing whose instant is <= the bar open. Equality is causal: a fixing at
    that exact instant is the closing price printed at that instant. Binance legs: the bar of D uses the close of
    D at the close and the close of D-1 at the open. PTAX/FRED legs (or crosses with them): the fixing of D+1
    (instant 17:00 UTC D+1) is after the close, so the bar of D uses the fixing of D at the close and of D-1 at the
    open - exactly the by-date result.
The maximum staleness (days between the bar date and the date of the fixing used, never negative) is reported.
Known gap OF THE LEGACY RULE (kept for reruns): an exchange-calendar venue closing before the PTAX/FRED fixing time
(e.g. Tokyo) uses the fixing of its bar date. New runs (``instant_v1``, engine 0.7.0) give it the previous fixing; see
docs/CURRENCY.md.

Availability rules (``data.availability``; an EXECUTION parameter ``rule``, never a config field):
  * ``by_date_v0`` (default of ``as_of``): exactly the two alignments above, preserved forever for reruns - including
    the by-date look-ahead of intraday bars and of venues closing before the fixing. The 24/7 instant branch is the
    particular case of ``availability.pit_align`` with instants (date + fixing time) vs (00:00 UTC D / D+1).
  * ``instant_v1``: the fixing available at the bar's INSTANT (``availability.bar_instants`` of the listing's
    calendar): last fixing with instant <= bar close for bars/valuation; < bar open for fills at the open (<= when
    every leg is equality-causal: the Binance 00:00 UTC close, ``EQUALITY_CAUSAL_FIXINGS``). A venue closing before
    the fixing gets the previous fixing (D1). Staleness: whole days between the bar instant and the instant of the
    fixing used. For 24/7 daily bars the values equal the 24/7 branch of ``by_date_v0``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from lmf_quant.core.currencies import STABLECOINS
from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data.availability import BY_DATE_V0, INSTANT_V1, check_rule, fixing_available_at, pit_align

SUPPORTED = ("BRL", "USD", "EUR", "JPY", "GBP", "CHF", "KRW", "CNY", "HKD", "TWD", "INR", "SEK", "NOK", "DKK")
DIRECT: dict[tuple[str, str], str] = {
    ("USD", "BRL"): "USDBRL_PTAX", ("EUR", "BRL"): "EURBRL_PTAX", ("JPY", "BRL"): "JPYBRL_PTAX",
    ("GBP", "BRL"): "GBPBRL_PTAX", ("CHF", "BRL"): "CHFBRL_PTAX",
    ("USD", "KRW"): "FRED:DEXKOUS", ("USD", "JPY"): "FRED:DEXJPUS", ("USD", "CHF"): "FRED:DEXSZUS",
    ("EUR", "USD"): "FRED:DEXUSEU", ("GBP", "USD"): "FRED:DEXUSUK",
    ("USD", "CNY"): "FRED:DEXCHUS", ("USD", "HKD"): "FRED:DEXHKUS",     # B3.5.4 (H.10, onshore CNY)
    ("USD", "TWD"): "FRED:DEXTAUS",                                     # B3.5.6 (H.10, like DEXKOUS)
    ("USD", "INR"): "FRED:DEXINUS",                                     # B3.5.7 (H.10, like DEXKOUS)
    ("USD", "SEK"): "FRED:DEXSDUS", ("USD", "NOK"): "FRED:DEXNOUS",     # B3.5.2 (H.10, like DEXKOUS)
    ("USD", "DKK"): "FRED:DEXDNUS",
}
PIVOTS = ("BRL", "USD")
# stablecoin legs (F8): exchange prices, never USD; only these coins are routed
STABLECOIN_DIRECT: dict[tuple[str, str], str] = {("USDT", "BRL"): "BINANCE:USDTBRL", ("USDC", "BRL"): "BINANCE:USDCBRL"}
STABLECOIN_NOTE = ("Stablecoin leg = exchange price (Binance spot daily close), not an official fixing; fixing date = "
                   "close date (00:00 UTC).")
# appended only when the route really has such a leg (a USDT/USDC route has no PTAX)
STABLECOIN_PTAX_NOTE = ("Crossed with BCB PTAX (closing bulletin, ~13h Brasilia, fixing instant taken as 17:00 UTC) "
                        "only on dates both were published.")
STABLECOIN_PAIR_NOTE = ("Cross of two Binance closes via BRL (same 00:00 UTC fixing instant), only on dates both were "
                        "published; no PTAX and no USD involved.")
# time of day (UTC) at which a fixing dated D is known - the conservative (latest) instant of each source
PTAX_FIXING_TIME = pd.Timedelta(hours=17)
FRED_H10_FIXING_TIME = pd.Timedelta(hours=17)
BINANCE_CLOSE_FIXING_TIME = pd.Timedelta(0)
# stablecoin/USD (decision 2026-10-15, accepted risk): Coinbase Exchange closes. Used ONLY for pairs without any
# earlier route (module notes): (coin, "USD") -> legs (series code, inverted). USDC-USD is not a Coinbase product:
# USD per USDC = (USD per USDT) / (USDC per USDT).
COINBASE_USDT_USD, COINBASE_USDT_USDC = "COINBASE:USDT-USD", "COINBASE:USDT-USDC"
STABLECOIN_USD: dict[tuple[str, str], list[tuple[str, bool]]] = {
    ("USDT", "USD"): [(COINBASE_USDT_USD, False)],
    ("USDC", "USD"): [(COINBASE_USDT_USD, False), (COINBASE_USDT_USDC, True)],
}
COINBASE_SERIES = (COINBASE_USDT_USD, COINBASE_USDT_USDC)
COINBASE_CLOSE_FIXING_TIME = pd.Timedelta(0)
COINBASE_NOTE = ("Stablecoin/USD leg = exchange price (Coinbase Exchange daily candle close, last trade before 00:00 "
                 "UTC), not an official fixing; fixing date = close date. EXPLORATORY source (coinbase_public): the "
                 "Coinbase terms forbid automated recording; the LMF accepted the risk for internal, academic, "
                 "non-commercial use (decision 2026-10-15) - raw data never redistributed.")
COINBASE_USDC_NOTE = ("USDC/USD has no Coinbase order book (Coinbase converts USDC and USD 1:1 off-book): derived as "
                      "USDT-USD / USDT-USDC, two Coinbase closes at the same 00:00 UTC instant, only on dates both "
                      "were published; the USDT-USDC tick (0.0001) bounds its precision.")
COINBASE_FIAT_NOTE = ("Crossed with FRED H.10 (noon New York, fixing instant 17:00 UTC) only on dates both were "
                      "published.")
FIXING_TIME_UTC: dict[str, pd.Timedelta] = {
    **{c: (PTAX_FIXING_TIME if c.endswith("_PTAX") else FRED_H10_FIXING_TIME) for c in DIRECT.values()},
    **{c: BINANCE_CLOSE_FIXING_TIME for c in STABLECOIN_DIRECT.values()},
    **{c: COINBASE_CLOSE_FIXING_TIME for c in COINBASE_SERIES},
}
# fixings printed at exactly their instant (a close at 00:00 UTC): equality with a bar open is causal (instant_v1)
EQUALITY_CAUSAL_FIXINGS = frozenset(STABLECOIN_DIRECT.values()) | frozenset(COINBASE_SERIES)


def _hhmm(t: pd.Timedelta | None) -> str | None:
    if t is None:
        return None
    m = int(t.total_seconds()) // 60
    return f"{m // 60:02d}:{m % 60:02d}"
# B3.5.4 decision a6 (2026-10-09): CNH is a market convention for offshore RMB, not an ISO 4217 code; no CNH series is
# registered and none is invented from the onshore CNY rate.
CNH_NOT_ISO = ("DATA NOT AVAILABLE: 'CNH' (offshore renminbi) is not an ISO 4217 currency code and no offshore RMB "
               "rate series is registered; the ISO code is CNY (onshore fixing FRED H.10 DEXCHUS). A CNH rate is never "
               "taken from the CNY rate.")
NO_STABLECOIN_USD = ("the only stablecoin/USD source is Coinbase (coinbase_public, accepted risk 2026-10-15) and its "
                     "series (COINBASE:USDT-USD, COINBASE:USDT-USDC) are not registered here (Kraken forbids automated "
                     "extraction, Gemini's terms could not be read - 2026-10-07); a stablecoin/USD rate is never "
                     "derived through BRL")


@dataclass
class FXRate:
    base: str
    quote: str
    series: pd.Series                 # quote currency per 1 unit of base, indexed by fixing date
    legs: list[dict] = field(default_factory=list)
    transformation: str = "identity"
    notes: list[str] = field(default_factory=list)
    # UTC time of day at which a fixing dated D is known (a cross: its latest leg); None = unknown (by-date only)
    fixing_time: pd.Timedelta | None = None
    # instant_v1: a fixing at exactly a bar's open may be used at that open (every leg in EQUALITY_CAUSAL_FIXINGS);
    # not part of the lineage (recorded snapshots stay byte-identical)
    equality_causal: bool = False

    @property
    def pair(self) -> str:
        return f"{self.base}/{self.quote}"

    def lineage(self) -> dict:
        s = self.series
        return {"pair": self.pair, "transformation": self.transformation, "legs": self.legs, "notes": self.notes,
                "fixing_time_utc": _hhmm(self.fixing_time),
                "observations": len(s), "first": s.index[0].date().isoformat() if len(s) else None,
                "last": s.index[-1].date().isoformat() if len(s) else None}

    def as_of(self, index: pd.DatetimeIndex, strictly_before: bool = False,
              utc_day_bars: bool = False, *, rule: str = BY_DATE_V0,
              at: pd.DatetimeIndex | None = None) -> tuple[pd.Series, int]:
        """Rate valid at each bar. Returns (aligned rates, NaN where no fixing is known yet; max staleness in days).

        ``rule=by_date_v0`` (default; unchanged behaviour):
        By date: last fixing dated <= bar date (< if ``strictly_before``, i.e. for fills at the open).
        By instant (``utc_day_bars``: 24/7 listing, daily bars labelled at their 00:00 UTC open): the fixing instant
        is its date + ``fixing_time``; the bar close is 00:00 UTC of the next day and the open 00:00 UTC of the bar
        date. Last fixing with instant <= bar close (<= bar open if ``strictly_before``): a fixing at exactly that
        instant is a close printed at that instant, so equality is causal.

        ``rule=instant_v1``: ``at`` = the bar instants (``availability.bar_instants``: close instants, or open
        instants with ``strictly_before``); see ``as_of_instants``."""
        check_rule(rule)
        if rule == INSTANT_V1:
            if utc_day_bars:
                raise ValueError("utc_day_bars is a by_date_v0 option; instant_v1 takes the bar instants (at=...).")
            if at is None:
                raise ValueError("instant_v1 needs the bar instants (at=availability.bar_instants(...)).")
            return self.as_of_instants(index, at, strictly_before=strictly_before)
        if at is not None:
            raise ValueError("bar instants (at=...) are an instant_v1 input; by_date_v0 aligns by date.")
        if self.base == self.quote:
            return pd.Series(1.0, index=index), 0
        days = index.tz_convert(None).normalize() if index.tz is not None else index.normalize()
        fix_days = self.series.index.as_unit("ns").to_numpy()
        if utc_day_bars:
            if self.fixing_time is None:
                raise ValueError(f"{self.pair}: no fixing time of day known; cannot align by instant.")
            # the instant rule as a particular case of pit_align: <= close (D+1 00:00), <= open (D 00:00)
            at_days = days if strictly_before else days + pd.Timedelta(days=1)
            pos = pit_align(self.series, fixing_available_at(self.series.index, self.fixing_time), at_days,
                            strictly_before=strictly_before, equality_causal=True).position
        else:
            pos = np.searchsorted(fix_days, days.as_unit("ns").to_numpy(),
                                  side="left" if strictly_before else "right") - 1
        known = pos >= 0
        safe = np.clip(pos, 0, None)
        vals = np.where(known, self.series.to_numpy()[safe], np.nan)
        lag = (days.as_unit("ns").to_numpy() - fix_days[safe]).astype("timedelta64[D]").astype(int)
        stale = np.where(known, np.maximum(lag, 0), 0)   # a close dated D+1 used for the bar of D is not stale
        return pd.Series(vals, index=index), int(stale.max()) if len(stale) else 0

    def as_of_instants(self, index: pd.DatetimeIndex, at: pd.DatetimeIndex,
                       strictly_before: bool = False) -> tuple[pd.Series, int]:
        """``instant_v1``: rate known at each bar instant ``at`` (UTC; one per bar of ``index``). Last fixing with
        instant (date + ``fixing_time``) <= ``at``; < ``at`` with ``strictly_before`` (fills at the open) unless the
        route is equality-causal. Returns (rates indexed by ``index``, NaN where none; max staleness in whole days
        between ``at`` and the instant of the fixing used)."""
        if len(at) != len(index):
            raise ValueError(f"{len(index)} bars but {len(at)} bar instants.")
        if self.base == self.quote:
            return pd.Series(1.0, index=index), 0
        if self.fixing_time is None:
            raise ValueError(f"{self.pair}: no fixing time of day known; cannot align by instant.")
        r = pit_align(self.series, fixing_available_at(self.series.index, self.fixing_time), at,
                      strictly_before=strictly_before, equality_causal=self.equality_causal, index=index)
        days = r.staleness.dropna().dt.days
        return r.values, int(days.max()) if len(days) else 0


class FXService:
    def __init__(self, data):  # data: MarketDataService (avoids an import cycle)
        self.data = data

    def _leg(self, code: str, inverted: bool, start: date, end: date) -> tuple[pd.Series, dict]:
        row = self.data.data_series(code)
        df = self.data.load_series(code, start, end)
        s = df["value"].dropna()
        s = s[s > 0]
        if inverted:
            s = 1.0 / s
        info = {"series": code, "provider": row.provider_code, "source_id": row.source_id, "inverted": inverted,
                "fixing_time_utc": _hhmm(FIXING_TIME_UTC[code]),
                "retrieved_at": None if df.empty else str(df["retrieved_at"].max())}
        return s, info

    def _route(self, base: str, quote: str) -> list[tuple[str, bool]] | None:
        for table in (DIRECT, STABLECOIN_DIRECT):
            if (base, quote) in table:
                return [(table[(base, quote)], False)]
            if (quote, base) in table:
                return [(table[(quote, base)], True)]
        # Coinbase stablecoin/USD legs: consulted only after every earlier table (a pair routed before 2026-10-15 never
        # reaches here) and only when their series are registered (otherwise: no route, as before)
        for (b, q), legs in STABLECOIN_USD.items():
            if (base, quote) in ((b, q), (q, b)):
                if any(self.data.find_series(code) is None for code, _ in legs):
                    return None
                return list(legs) if (base, quote) == (b, q) else [(code, not inv) for code, inv in legs]
        return None

    def rate(self, base: str, quote: str, start: date, end: date) -> FXRate:
        base, quote = base.upper(), quote.upper()
        routed_coins = {b for b, _ in STABLECOIN_DIRECT}
        for c in (base, quote):
            if c in STABLECOINS:
                ref = STABLECOINS[c]
                if c not in routed_coins:
                    raise DataUnavailableError(
                        f"DATA NOT AVAILABLE: {c} is a crypto monetary asset distinct from {ref} (it can "
                        f"depeg); no {c}/{ref} rate series is registered, and it is never treated as {ref}.")
                other = quote if c == base else base
                if other == ref and self._route(base, quote) is None:
                    raise DataUnavailableError(
                        f"DATA NOT AVAILABLE: {c} is a crypto monetary asset distinct from {ref} (it can depeg); "
                        f"{NO_STABLECOIN_USD}, and it is never treated as {ref}.")
            elif c == "CNH":
                raise DataUnavailableError(CNH_NOT_ISO)
            elif c not in SUPPORTED:
                raise DataUnavailableError(f"DATA NOT AVAILABLE: no registered FX source for {c}.")
        if base == quote:
            return FXRate(base, quote, pd.Series(dtype=float))
        legs = self._route(base, quote)
        if legs is None:
            for p in PIVOTS:
                if p in (base, quote):
                    continue
                a, b = self._route(base, p), self._route(p, quote)
                if a and b:
                    legs = a + b
                    break
        if legs is None:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: no FX route for {base}/{quote}.")
        series, infos = None, []
        for code, inv in legs:
            s, info = self._leg(code, inv, start, end)
            infos.append(info)
            series = s if series is None else (series * s).dropna()  # only dates where both legs exist
        if series is None or series.empty:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: no {base}/{quote} fixings between {start} and {end}.")
        fx = FXRate(base, quote, series.rename(f"{base}{quote}"), infos,
                    transformation=" x ".join(("1/" if i["inverted"] else "") + i["series"] for i in infos),
                    fixing_time=max(FIXING_TIME_UTC[code] for code, _ in legs),   # a cross: its latest leg
                    equality_causal=all(code in EQUALITY_CAUSAL_FIXINGS for code, _ in legs))
        coin_legs = [i for i in infos if i["series"] in STABLECOIN_DIRECT.values()]
        cb_legs = [i for i in infos if i["series"] in COINBASE_SERIES]
        if cb_legs:                             # only routes that did not exist before 2026-10-15
            fx.notes.append(COINBASE_NOTE)
            if any(i["series"] == COINBASE_USDT_USDC for i in cb_legs):
                fx.notes.append(COINBASE_USDC_NOTE)
            if any(i["series"].startswith("FRED:") for i in infos):
                fx.notes.append(COINBASE_FIAT_NOTE)
        elif coin_legs:
            fx.notes.append(STABLECOIN_NOTE)
            if any(i["series"].endswith("_PTAX") for i in infos):
                fx.notes.append(STABLECOIN_PTAX_NOTE)
            if len(coin_legs) > 1:
                fx.notes.append(STABLECOIN_PAIR_NOTE)
        elif len({i["provider"] for i in infos}) > 1:
            fx.notes.append("Cross of sources with different fixing times (BCB PTAX ~13h Brasília vs FRED H.10 "
                            "noon New York); combined only on dates both were published.")
        return fx
