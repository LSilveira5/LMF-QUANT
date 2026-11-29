"""Point-in-time availability by INSTANT (block "horarios de publicacao / PIT por instante", S1).

ONE rule: a value ``v`` with availability instant ``avail(v)`` may be used for a quantity dated at instant ``t`` only
if ``avail(v) <= t`` (strictly ``<`` for fills at a bar's open, except where equality is causal - a close printed
at exactly that instant, e.g. the Binance 00:00 UTC daily close).

Rules (an EXECUTION parameter - never a ``BacktestConfig`` field, so it never changes a config hash):

* ``by_date_v0`` - the legacy date-based alignment (``FXRate.as_of`` by date; 24/7 daily bars by instant through
  ``utc_day_bars``), preserved forever for reruns, INCLUDING its known intraday look-ahead (a fixing dated D is used
  by every intraday bar of D). Reruns of anything recorded without a rule use it.
* ``instant_v1`` - this module: every value carries an availability instant and every bar a close/open instant.

Scope: the information/decision path and the marking of converted prices. NOT interest accrual (risk-free / cash
rates accrue on the observation date) and NOT ex-post benchmarks/factors - an explicit decision of the block.

Availability instants (all UTC; every time of day is the LATEST of standard/summer time - conservative under DST):
* FX fixing dated D: D + ``FIXING_TIME_UTC[code]`` (``data.fx``); a cross: its latest leg.
* series observation dated D: per ``SERIES_PUBLICATION`` (exact code, else provider; documented evidence), else
  the series metadata ``publication_lag_days`` with the end of the day (24:00 UTC; ``time_assumed``) - a TYPICAL lag
  (``lag_typical`` -> warning ``publication_lag_typical``: an approximate catalog value, not a verified worst case),
  else the conservative default by frequency (``assumed`` -> warning ``publication_lag_assumed``; D2 "conservative
  default + warning", worst-case values decided 2026-10-09, audit M2):
    - D: basis ``next_observation``, end of the day - the value of D is usable only from the end of the day of the
      NEXT observation of the series (a Friday value of a business-day series: Monday 24:00 UTC, never on the
      weekend or a holiday); the last observation is never used. A calendar-day lag of 1 day would let a Friday
      value be used on Saturday although many daily publishers (NY Fed, ECB, BOJ, FRED/H.15) release it on the
      next business day;
    - W: 14 calendar days, end of the day (two weekly periods: covers releases such as H.8 - week ending Wednesday,
      published on the Friday of the following week = 9 days; a series published later must document its lag);
    - M: 65 days from the observation date (monthly series are dated at the reference-month start: covers the
      ~60-day releases such as PCE / personal income, end of M+1);
    - Q: 150 days from the quarter start (covers the ~120-day advance estimates with a margin);
    - A, IRR: no default - DATA NOT AVAILABLE.
  Basis ``calendar_days``: D + lag_days + time. Basis ``next_observation`` (publishers that release the value of
  business day t on their NEXT business day - NY Fed, ECB EST/YC, BOJ - and the daily default): the date of the next
  observation of the series + lag_days + time; the last observation has no known availability (NaT: never used).

Bar instants (``bar_instants``) come from the listing's trading calendar (``calendars.session_schedule``); without a
calendar the result is DATA NOT AVAILABLE - never a guessed session.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd

from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data.calendars import CONTINUOUS, calendar_span, listing_calendar, resolve_calendar, session_schedule

BY_DATE_V0 = "by_date_v0"
INSTANT_V1 = "instant_v1"
RULES = (BY_DATE_V0, INSTANT_V1)
DEFAULT_RULE_NEW_RUNS = INSTANT_V1     # new backtests/experiments (D6)
DEFAULT_RULE_LEGACY = BY_DATE_V0      # reruns of anything recorded without a rule (D6)

CALENDAR_DAYS = "calendar_days"
NEXT_OBSERVATION = "next_observation"
END_OF_DAY = pd.Timedelta(hours=24)
WARNING_ASSUMED = "publication_lag_assumed"
WARNING_TYPICAL = "publication_lag_typical"

# D2: conservative default lag (calendar days from the observation date) when nothing is documented (module notes;
# worst-case values, audit M2). Daily series have no calendar-day default: see ``DEFAULT_DAILY``.
DEFAULT_LAG_DAYS: dict[str, int] = {"W": 14, "M": 65, "Q": 150}


def check_rule(rule: str) -> str:
    if rule not in RULES:
        raise ValueError(f"unknown availability rule {rule!r}; expected one of {RULES}.")
    return rule


def hhmm(t: pd.Timedelta) -> str:
    """'HH:MM' of a time of day; the end of the day is '24:00'."""
    m = int(pd.Timedelta(t).total_seconds()) // 60
    return f"{m // 60:02d}:{m % 60:02d}"


def parse_hhmm(text: str) -> pd.Timedelta:
    """Inverse of ``hhmm``: 'HH:MM' -> time of day ('24:00' = the end of the day)."""
    h, m = str(text).split(":")
    return pd.Timedelta(hours=int(h), minutes=int(m))


def _utc_index(values) -> pd.DatetimeIndex:
    """Instants as a UTC DatetimeIndex (ns). Naive values are the platform convention (dates = 00:00 UTC)."""
    idx = pd.DatetimeIndex(values)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    return idx.as_unit("ns")


# --- publication table --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Publication:
    """When an observation dated D becomes known (see the module notes)."""
    lag_days: int
    time_utc: pd.Timedelta
    basis: str = CALENDAR_DAYS
    assumed: bool = False         # lag not documented: D2 default by frequency (warning publication_lag_assumed)
    time_assumed: bool = False    # time of day not documented: end of the day (24:00 UTC)
    evidence: str = ""
    lag_typical: bool = False     # lag from the catalog METADATA: typical/approximate (warning publication_lag_typical)

    def record(self) -> dict:
        """Entry of the availability table (hashed in run snapshots: no free text). ``lag_typical`` is part of the
        entry from engine 0.7.0 on; an entry recorded without it reads as False (``publication_from_record``)."""
        return {"basis": self.basis, "lag_days": self.lag_days, "time_utc": hhmm(self.time_utc),
                "assumed": self.assumed, "time_assumed": self.time_assumed, "lag_typical": self.lag_typical}

    def describe(self) -> str:
        """Human text of the rule (warnings)."""
        when = "end of the day (UTC)" if self.time_utc == END_OF_DAY else f"{hhmm(self.time_utc)} UTC"
        if self.basis == NEXT_OBSERVATION:
            lag = f" + {self.lag_days} days" if self.lag_days else ""
            return f"from the date of the next observation of the series{lag}, {when}"
        return f"{self.lag_days} days, {when}"


def _p(lag, hours, minutes=0, basis=CALENDAR_DAYS, *, time_assumed=False, evidence="") -> Publication:
    return Publication(lag, pd.Timedelta(hours=hours, minutes=minutes), basis, False, time_assumed, evidence)


_NYFED_REPO = ("NY Fed reference-rate pages (read 2026-10-07, data/providers/nyfed.py): published ~08:00 ET the next "
               "business day, revisable ~14:30 ET the same day -> 14:30 EST = 19:30 UTC (stored values may be the "
               "revised ones)")
_NYFED_UNSECURED = ("NY Fed (data/providers/nyfed.py): published ~09:00 ET the next business day and may be revised; "
                    "revision time not documented -> end of the publication day")
_ECB_YC = "ECB technical notes / Last-Modified 2026-10-07 (data/providers/ecb.py): 12:00 CE(S)T next TARGET day"
_BOJ = ("BOJ API manual I.4 (data/providers/boj.py): available ~08:50 JST the next business day 'or later' - no "
        "upper bound documented -> end of the day (UTC) of the next observation")

# Exact series codes. Times in UTC, the later of standard/summer time.
SERIES_PUBLICATION: dict[str, Publication] = {
    # BCB PTAX closing bulletin as a series: the FX fixing instant (data/fx.py FIXING_TIME_UTC)
    **{c: _p(0, 17, evidence="BCB PTAX closing bulletin after 13:10 Brasilia (data/fx.py): 17:00 UTC")
       for c in ("USDBRL_PTAX", "EURBRL_PTAX", "JPYBRL_PTAX", "GBPBRL_PTAX", "CHFBRL_PTAX")},
    # D4: FRED H.10 at its observation instant (noon New York, 17:00 UTC conservative), as in data/fx.py
    **{f"FRED:{c}": _p(0, 17, evidence="D4: H.10 noon buying rate at the observation instant (17:00 UTC)")
       for c in ("DEXBZUS", "DEXKOUS", "DEXJPUS", "DEXSZUS", "DEXUSEU", "DEXUSUK", "DEXCHUS", "DEXHKUS", "DEXTAUS", "DEXINUS",
                 "DEXSDUS", "DEXNOUS", "DEXDNUS")},
    # Binance closes: fixing dated D = close at 00:00 UTC of D (data/providers/binance_fx.py)
    "BINANCE:USDTBRL": _p(0, 0, evidence="Binance 1d kline close, dated at its 00:00 UTC close instant"),
    "BINANCE:USDCBRL": _p(0, 0, evidence="Binance 1d kline close, dated at its 00:00 UTC close instant"),
    # Coinbase closes (decision 2026-10-15): same convention (data/providers/coinbase_public.py)
    "COINBASE:USDT-USD": _p(0, 0, evidence="Coinbase Exchange daily candle close, dated at its 00:00 UTC close "
                                           "instant"),
    "COINBASE:USDT-USDC": _p(0, 0, evidence="Coinbase Exchange daily candle close, dated at its 00:00 UTC close "
                                            "instant"),
    # D3: IPCA / IGP-M - fixed documented lag (series metadata), end of the day
    "IPCA": _p(45, 24, evidence="D3: lag 45 days from the reference-month start (IBGE ~10th of M+1; bcb_sgs.py), end "
                                "of the day; historical worst case NOT verified against an IBGE release-date list"),
    "IGPM": _p(31, 24, evidence="D3: lag 31 days from the reference-month start (FGV releases near the end of the "
                                "reference month; bcb_sgs.py), end of the day; historical worst case NOT verified"),
    # Copom target: published ahead of its effective date (bcb_sgs.py drops future dates)
    "SELIC_META": _p(0, 0, evidence="BCB SGS 432 is published ahead of the effective date (bcb_sgs.py)"),
    # ECB (data/providers/ecb.py)
    **{f"ECB:EXR.D.{c}.EUR.SP00.A": _p(0, 15, evidence="ECB EXR: published ~16:00 CET the same TARGET day -> 15:00 "
                                                      "UTC (CET; 14:00 UTC in CEST)")
       for c in ("USD", "BRL", "JPY", "GBP", "CHF")},
    "ECB:FM.D.U2.EUR.4F.KR.DFR.LEV": _p(0, 0, evidence="key ECB rate: decided and announced before the effective "
                                                       "date (ecb.py)"),
    "ECB:FM.D.U2.EUR.4F.KR.MRR_FR.LEV": _p(0, 0, evidence="key ECB rate: decided and announced before the effective "
                                                          "date (ecb.py)"),
    "ECB:EST.B.EU000A2X2A25.WT": _p(0, 7, basis=NEXT_OBSERVATION,
                                    evidence="ECB: EUR STR of day t published ~08:00 CET the next TARGET day -> 07:00 "
                                             "UTC"),
    **{f"ECB:YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_{t}": _p(0, 11, basis=NEXT_OBSERVATION, evidence=_ECB_YC + " -> 11:00 UTC")
       for t in ("2Y", "5Y", "10Y")},
    # NY Fed (data/providers/nyfed.py)
    **{f"NYFED:{c}": _p(0, 19, 30, basis=NEXT_OBSERVATION, evidence=_NYFED_REPO) for c in ("SOFR", "BGCR", "TGCR")},
    **{f"NYFED:{c}": _p(0, 24, basis=NEXT_OBSERVATION, time_assumed=True, evidence=_NYFED_UNSECURED)
       for c in ("EFFR", "OBFR")},
    # BOJ daily market data (data/providers/boj.py)
    "BOJ:FM01.STRDCLUCON": _p(0, 24, basis=NEXT_OBSERVATION, time_assumed=True, evidence=_BOJ),
    "BOJ:FM08.FXERD04": _p(0, 24, basis=NEXT_OBSERVATION, time_assumed=True, evidence=_BOJ),
}

# Provider-level entries (every series of the provider), used when the code has no entry.
PROVIDER_PUBLICATION: dict[str, Publication] = {
    "cftc": _p(6, 20, 30, evidence="CFTC release schedule (cftc.py): 15:30 ET, usually Friday after the Tuesday as-of "
                                   "date, holiday-delayed to Monday -> as-of + 6 days, 20:30 UTC (EST). "
                                   "Extraordinary delays (e.g. government shutdowns) are NOT covered"),
}


# D2 default of a DAILY series without any documented lag (module notes): next observation, end of the day
DEFAULT_DAILY = Publication(0, END_OF_DAY, NEXT_OBSERVATION, True, True,
                            "D2 conservative default for frequency D: usable from the end of the day (UTC) of the "
                            "NEXT observation of the series (a Friday value: Monday 24:00); the last observation is "
                            "never used")


def _freq_code(frequency) -> str:
    return str(getattr(frequency, "value", frequency)).upper()


def series_publication(code: str, frequency, publication_lag_days: int | None = None,
                       provider: str | None = None) -> Publication:
    """Publication rule of a series (module notes): table by code, then by provider, then the metadata lag with the
    end of the day, then the D2 default by frequency. A frequency without a default (A, IRR) and no documented lag
    is DATA NOT AVAILABLE - never guessed."""
    if code in SERIES_PUBLICATION:
        return SERIES_PUBLICATION[code]
    if provider and provider in PROVIDER_PUBLICATION:
        return PROVIDER_PUBLICATION[provider]
    if publication_lag_days is not None:
        return Publication(int(publication_lag_days), END_OF_DAY, CALENDAR_DAYS, False, True,
                           "series metadata publication_lag_days (typical/approximate, not a verified worst case); "
                           "time of day not documented -> end of the day", lag_typical=True)
    f = _freq_code(frequency)
    if f == "D":
        return DEFAULT_DAILY
    if f not in DEFAULT_LAG_DAYS:
        raise DataUnavailableError(
            f"DATA NOT AVAILABLE: series {code} ({f}) has no documented publication lag and no conservative default "
            f"for its frequency; its availability instant is unknown.")
    return Publication(DEFAULT_LAG_DAYS[f], END_OF_DAY, CALENDAR_DAYS, True, True,
                       f"D2 conservative default for frequency {f}: {DEFAULT_LAG_DAYS[f]} days, end of the day")


def publication_from_record(record: dict) -> Publication:
    """The ``Publication`` of an entry of a RECORDED availability table (``Publication.record``): a snapshot replay
    applies the recorded lag/time/basis, never today's table."""
    return Publication(int(record["lag_days"]), parse_hhmm(record["time_utc"]), record["basis"],
                       bool(record.get("assumed")), bool(record.get("time_assumed")),
                       "recorded in the original run's availability table (snapshot replay)",
                       lag_typical=bool(record.get("lag_typical")))     # absent (tables before 0.7.0): False


def publication_of(series) -> Publication:
    """``series_publication`` of a ``SeriesInfo`` or a ``data_series`` row."""
    return series_publication(series.code, series.frequency, getattr(series, "publication_lag_days", None),
                              getattr(series, "provider_code", None) or getattr(series, "provider", None))


def fx_publication(code: str) -> Publication:
    """FX fixing series ``code`` (a leg of ``data.fx``): its fixing instant, same date."""
    from lmf_quant.data.fx import FIXING_TIME_UTC  # data.fx imports this module

    if code not in FIXING_TIME_UTC:
        raise DataUnavailableError(f"DATA NOT AVAILABLE: no fixing time of day recorded for FX series {code}.")
    return Publication(0, FIXING_TIME_UTC[code], CALENDAR_DAYS, False, False, "data.fx FIXING_TIME_UTC")


def available_at(observation_dates, publication: Publication) -> pd.DatetimeIndex:
    """Availability instant (UTC) of each observation (dates as published, ascending). ``next_observation``: the
    last observation has none (NaT - never usable)."""
    dates = _utc_index(observation_dates)
    offset = pd.Timedelta(days=publication.lag_days) + publication.time_utc
    if publication.basis == CALENDAR_DAYS:
        return dates + offset
    if publication.basis == NEXT_OBSERVATION:
        if len(dates) > 1 and not (np.diff(dates.asi8) > 0).all():
            raise ValueError("next_observation availability needs strictly increasing observation dates.")
        nxt = pd.DatetimeIndex(list(dates[1:]) + [pd.NaT]).as_unit("ns")
        nxt = nxt.tz_localize("UTC") if nxt.tz is None else nxt.tz_convert("UTC")
        return nxt + offset
    raise ValueError(f"unknown publication basis {publication.basis!r}.")


def fixing_available_at(fixing_dates, fixing_time: pd.Timedelta) -> pd.DatetimeIndex:
    """Instant of FX fixings dated ``fixing_dates`` with time of day ``fixing_time`` (a cross: its latest leg)."""
    return _utc_index(fixing_dates) + pd.Timedelta(fixing_time)


# --- alignment ----------------------------------------------------------------------------------------------------

class PitAligned(NamedTuple):
    values: pd.Series          # value usable at each instant; NaN where none is available yet (never filled)
    staleness: pd.Series       # instant - availability of the value used (Timedelta); NaT where none
    position: np.ndarray       # position in the input of the value used; -1 where none


def pit_align(values, avail_instants, at_instants, strictly_before: bool = False, equality_causal: bool = False,
              index=None) -> PitAligned:
    """Last value with ``avail <= at`` (one searchsorted).

    ``strictly_before`` (fills at the open): ``avail < at`` - unless ``equality_causal`` (a value printed at exactly
    that instant, e.g. a 00:00 UTC close), then ``avail <= at``. Without ``strictly_before`` equality is always
    allowed. ``avail_instants`` must be non-decreasing in input order (ties: the later input wins); NaT = never
    available. Nothing is filled: no available value -> NaN. Output indexed by ``index`` (default: the instants)."""
    vals = np.asarray(values.to_numpy() if isinstance(values, pd.Series) else values, dtype=float)
    avail = _utc_index(avail_instants)
    at = _utc_index(at_instants)
    if len(avail) != len(vals):
        raise ValueError(f"{len(vals)} values but {len(avail)} availability instants.")
    ok = ~avail.isna()
    src = np.flatnonzero(ok)
    a = avail.asi8[ok]
    if len(a) > 1 and (np.diff(a) < 0).any():
        raise ValueError("availability instants must be non-decreasing in input order.")
    side = "left" if (strictly_before and not equality_causal) else "right"
    k = np.searchsorted(a, at.asi8, side=side) - 1
    known = k >= 0
    pos = np.where(known, src[np.clip(k, 0, None)] if len(src) else -1, -1)
    out_index = at if index is None else index
    if len(out_index) != len(at):
        raise ValueError("index and at_instants differ in length.")
    got = np.where(known, vals[np.clip(pos, 0, None)] if len(vals) else np.nan, np.nan)
    used = np.where(known, a[np.clip(k, 0, None)] if len(a) else 0, 0)
    stale = pd.Series(pd.to_timedelta(np.where(known, at.asi8 - used, 0), unit="ns"), index=out_index).where(known)
    return PitAligned(pd.Series(got, index=out_index), stale, pos.astype(int))


# --- bar instants -------------------------------------------------------------------------------------------------

class BarInstants(NamedTuple):
    close: pd.DatetimeIndex    # instant at which the bar's close is known (valuation, signals)
    open: pd.DatetimeIndex     # instant of the bar's open (fills at the open)


def _calendar_code(calendar) -> str:
    if calendar is None or isinstance(calendar, str):
        code, basis = resolve_calendar(calendar)
    else:                                   # a listing: its stored calendar, else its venue's
        code, basis = listing_calendar(calendar)
    if not code:
        raise DataUnavailableError(f"DATA NOT AVAILABLE: no trading calendar ({basis}); bar instants are unknown.")
    return code


def _schedule(code: str, start: pd.Timestamp, end: pd.Timestamp, closures: frozenset[str] | None = None) -> pd.DataFrame:
    span = calendar_span(code)
    if span is not None:
        end = min(end, span[1].tz_localize(None))
    return session_schedule(code, start, max(start, end), closures)


def _missing(dates, what) -> DataUnavailableError:
    shown = ", ".join(str(d.date()) for d in dates[:5])
    return DataUnavailableError(f"DATA NOT AVAILABLE: {len(dates)} bar label(s) are not {what} of the trading "
                                f"calendar ({shown}{'...' if len(dates) > 5 else ''}); their instants are unknown.")


def bar_instants(index, calendar, frequency, closures: frozenset[str] | None = None) -> BarInstants:
    """(close instants, open instants) of bars labelled ``index`` on ``calendar`` (a listing, a calendar code or a
    venue code), all UTC.

    * daily, exchange calendar: the session's market close / open (``session_schedule``: DST and early closes);
    * daily, 24/7: open = label (00:00 UTC), close = label + 1 day;
    * intraday: open = label, close = label + bar length, capped at the next session close after the label (lunch
      breaks are not modelled);
    * weekly / monthly (labelled at their last session, ``data.resample``): close = close of that session; open =
      open of the FIRST calendar session of the period (W-FRI week / calendar month).
    No calendar, or a label that is not a session -> DataUnavailableError. ``closures``: calendars whose evidenced
    closures (``calendars.EVIDENCED_CLOSURES``) are not sessions (rules_v4); default None = the library calendar."""
    freq = Frequency(getattr(frequency, "value", frequency))
    code = _calendar_code(calendar)
    idx = _utc_index(index)
    if len(idx) == 0:
        return BarInstants(idx, idx)
    days = idx.normalize()
    if freq.is_intraday:
        start = days.min().tz_localize(None) - pd.Timedelta(days=1)
        end = days.max().tz_localize(None) + pd.Timedelta(days=7)
        span = calendar_span(code)
        if span is not None:
            start = max(start, span[0].tz_localize(None))
        sched = _schedule(code, start, end, closures)
        closes = _utc_index(sched["market_close"]).sort_values()
        k = np.searchsorted(closes.asi8, idx.asi8, side="right")
        cap = np.where(k < len(closes), closes.asi8[np.clip(k, 0, len(closes) - 1)] if len(closes) else 0,
                       np.iinfo(np.int64).max)
        close = np.minimum((idx + freq.timedelta).asi8, cap)
        return BarInstants(pd.DatetimeIndex(close, tz="UTC").as_unit("ns"), idx)
    if (idx != days).any():
        raise ValueError(f"{freq.value} bars must be labelled at 00:00 UTC of their session date.")
    if freq == Frequency.D1:
        sched = _schedule(code, days.min().tz_localize(None), days.max().tz_localize(None), closures)
        missing = days[~days.isin(sched.index)]
        if len(missing):
            raise _missing(missing, "sessions")
        s = sched.loc[days]
        return BarInstants(_utc_index(s["market_close"]), _utc_index(s["market_open"]))
    if freq not in (Frequency.W1, Frequency.MO1):
        raise ValueError(f"unsupported frequency {freq.value}.")
    periods = days.tz_localize(None).to_period("W-FRI" if freq == Frequency.W1 else "M")
    first_days = pd.DatetimeIndex(periods.start_time).normalize()
    sched = _schedule(code, first_days.min(), days.max().tz_localize(None), closures)
    missing = days[~days.isin(sched.index)]
    if len(missing):
        raise _missing(missing, "sessions")
    close = _utc_index(sched.loc[days, "market_close"])
    sess = sched.index
    k = np.searchsorted(sess.asi8, _utc_index(first_days).asi8, side="left")   # first session on/after period start
    first_open = _utc_index(sched["market_open"].iloc[k])                # k valid: the label is a session
    return BarInstants(close, first_open)


def is_continuous(calendar) -> bool:
    return _calendar_code(calendar) == CONTINUOUS


# --- availability table of a run ----------------------------------------------------------------------------------

def availability_table(rule: str, fx_codes: Iterable[str] = (), series: Iterable = ()) -> dict:
    """Effective availability table of a run (recorded by the snapshot as ``methodology:availability``): pure, sorted,
    JSON-serialisable.

    ``{"rule": "instant_v1",
       "fx": {"USDBRL_PTAX": {"time_utc": "17:00", "equality_causal": false}, ...},
       "series": {"IPCA": {"basis": "calendar_days", "lag_days": 45, "time_utc": "24:00", "assumed": false,
                           "time_assumed": false, "lag_typical": false}, ...}}``

    ``fx_codes``: FX leg series codes used (``FXRate.legs[i]["series"]``); ``series``: ``SeriesInfo`` / ``data_series``
    rows used on the decision path."""
    from lmf_quant.data.fx import EQUALITY_CAUSAL_FIXINGS

    check_rule(rule)
    fx = {c: {"time_utc": hhmm(fx_publication(c).time_utc), "equality_causal": c in EQUALITY_CAUSAL_FIXINGS}
          for c in sorted(set(fx_codes))}
    rows = {s.code: s for s in series}
    return {"rule": rule, "fx": fx, "series": {c: publication_of(rows[c]).record() for c in sorted(rows)}}


def assumed_series(table: dict) -> list[str]:
    """Series whose lag is the D2 default (each deserves a ``publication_lag_assumed`` warning)."""
    return [c for c, r in table.get("series", {}).items() if r.get("assumed")]


def typical_series(table: dict) -> list[str]:
    """Series whose lag is the TYPICAL catalog metadata lag (each deserves a ``publication_lag_typical`` warning)."""
    return [c for c, r in table.get("series", {}).items() if r.get("lag_typical")]
