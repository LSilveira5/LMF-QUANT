"""Synthetic index-linked (pós-fixado) instruments: CDI and IPCA+ accrual series, point in time (pure functions).

A SYNTHETIC instrument is a contract registered by its terms, not a traded security: its value is the contractual
accrual of the index ("marcação na curva do papel"), with no market price. Assumptions (shown in the API and as the
``synthetic_fixed_income`` backtest warning): no taxes or fees unless the backtest models them (``tax_model``,
commission), infinite liquidity at the accrual value, no credit event, bullet (principal + interest paid at maturity
only - periodic coupons are not supported), no mark-to-market of rate changes (an IPCA+ series has no real-rate
duration risk, a CDI series no spread risk).

Contracts (face F, issue date I, valuation date d)
--------------------------------------------------
* ``x% do CDI``         V(d) = F * prod_i (1 + x/100 * cdi_i)
* ``CDI + s% a.a.``     V(d) = F * prod_i (1 + cdi_i) * (1 + s/100)^(1/252)
  over the CDI observations i (BCB SGS 12, % per business day) with I <= date_i < d: the rate of day i is earned
  from i to the next business day (as the LFT VNA and ``MarketDataService.rate_growth``). No accrual on holidays
  (there is no CDI observation). No CETIP rounding/truncation of the daily factors.
* ``r% a.a.`` (B4.2b, ``SYNTHETIC_PRE``)  V(d) = F * (1 + r/100)^(du(I, d)/252): a prefixed rate accrued exponentially
  in national business days (BUS/252, calendar as known at d). No index: nothing is published, nothing is projected
  (every term is known at the issue date). Not the curve mark-to-model of a PRE bond (``fixed_income.marking``): no
  duration risk in the series.
* ``IPCA + s% a.a.``    V(d) = F * J(d) / J(I) * (1 + s/100)^(du(I, d)/252)
  J is the inflation index of the NTN-B VNA convention (``fixed_income.vna``): the IPCA of month m (BCB SGS 433,
  dated at the month start) accrues from the 15th of m to the 15th of m+1, pro rata in business days and
  exponentially: J(t) = J(15th_m) * (1 + ipca_m)^(du(15th_m, t) / du(15th_m, 15th_m+1)). du = Brazilian national
  business days (``calendar.BrazilCalendar`` as known at d).

Point in time (no look-ahead)
-----------------------------
The value of the bar dated d uses ONLY index observations already PUBLISHED at the bar's valuation instant
``valuation_instant(d)`` = 00:00 UTC of d. That is the close instant the backtest gives a listing without a trading
calendar (``BacktestRunner._fallback_instants``; synthetic instruments are OTC), so a bar never contains anything
published after the instant at which the backtest treats it as known. Publication instants come from the platform
rule (``data.availability``): CDI - the D2 default for daily series (usable from the end of the day, UTC, of the next
observation); IPCA - 45 days after the reference-month start, end of the day.

An index value the contract needs but that is not yet published at d is PROJECTED with the last published value:
* CDI: each business day after the last published observation (normally 1: the previous business day) accrues at
  the last published CDI;
* IPCA (decision 2026-10-15): each month whose IPCA is not yet published (normally the current month, plus the
  previous one until its publication) uses the LAST PUBLISHED monthly IPCA, pro rata as above - including the month
  of the issue date, so the base J(I) is itself re-estimated until that IPCA is published. The alternative of
  carrying the value of the last 15th (no pro rata) was rejected for these series: it moves a whole month of
  inflation into one day and leaves the series flat for a month. The projection is NOT ANBIMA's (that projection is
  not an available series, see ``fixed_income.vna``): it is marked as a projection in the lineage, and every later
  bar uses the published value once it is known (a jump at publication, never a revision of an earlier bar).
Each bar is a function of (terms, d, observations published at d): the series up to t is identical whatever the
final date or the later observations (tested by truncation).

Only values GENUINELY not yet published are projected (red-team rt7 M3): the EXPECTED publication instant of each
value comes from the rule and the national calendar (``next_observation`` = the next business day, never the next
row of the database). A value that should already be published at a bar but is missing from the database (failed or
delayed update, a hole) stops the series on the previous bar (``AccrualSeries.stopped``, DATA NOT AVAILABLE) - never
projected, never filled. ``MAX_PROJECTED_BUSINESS_DAYS`` / ``MAX_PROJECTED_MONTHS`` remain only as a safeguard.

The maturity bar is valued at 00:00 UTC of the maturity date too, so it contains projected values (CDI: the last
business day; IPCA under the 45-day rule: about two months) - ``redemption_check`` reports them with the ex-post
contractual value (lineage ``redemption_projected``; the bar is never changed).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

from lmf_quant.core.errors import DataUnavailableError, ValidationError
from lmf_quant.data.availability import CALENDAR_DAYS, NEXT_OBSERVATION, Publication
from lmf_quant.fixed_income.calendar import BrazilCalendar

SYNTHETIC_INDEXERS = ("CDI", "IPCA")                    # indexers that are ALWAYS synthetic (POST /fixed-income routing)
ACCRUAL_INDEXERS = (*SYNTHETIC_INDEXERS, "PRE")          # B4.2b: + the prefixed rate (instrument_type SYNTHETIC_PRE only)
PRE_RATE_RANGE = (-20.0, 100.0)                          # % a.a., open interval
INDEX_SERIES = {"CDI": "CDI", "IPCA": "IPCA"}           # platform series codes (BCB SGS 12 and 433)
CDI_MODES = ("percent", "spread")
MAX_PROJECTED_BUSINESS_DAYS = 5
MAX_PROJECTED_MONTHS = 2
VALUATION_INSTANT = "00:00 UTC of the bar date (close instant of a listing without a trading calendar)"
ASSUMPTIONS = ("synthetic contract, not a traded security: value = contractual accrual of the index",
               "no taxes or fees unless modelled by the backtest (tax_model, commission)",
               "infinite liquidity at the accrual value; no credit event",
               "bullet: principal and interest paid at maturity only",
               "no mark-to-market of rate changes (no duration / spread risk in the series)")
MINUS = "−"


def _br(x: float, decimals: int = 2) -> str:
    return f"{x:.{decimals}f}".replace(".", ",")


def _br_trim(x: float) -> str:
    s = f"{x:.4f}".rstrip("0").rstrip(".")
    return s.replace(".", ",")


def rate_label(indexer: str, *, cdi_mode: str | None = None, cdi_pct: float | None = None,
               spread_pct: float | None = None, rate_pct: float | None = None) -> str | None:
    """Rate as the paper is quoted: "110% do CDI", "CDI + 1,50% a.a.", "IPCA + 6,00% a.a.", "12,50% a.a."."""
    if indexer == "CDI" and cdi_mode == "percent" and cdi_pct is not None:
        return f"{_br_trim(cdi_pct)}% do CDI"
    if indexer in ("CDI", "IPCA") and spread_pct is not None:
        return f"{indexer} {MINUS if spread_pct < 0 else '+'} {_br(abs(spread_pct))}% a.a."
    if indexer == "PRE" and rate_pct is not None:
        return f"{MINUS if rate_pct < 0 else ''}{_br(abs(rate_pct))}% a.a."
    return None


@dataclass(frozen=True)
class IndexedTerms:
    """Terms of a synthetic index-linked bullet instrument (see the module notes)."""
    indexer: str                       # CDI | IPCA | PRE (B4.2b)
    issue: date
    maturity: date
    face: float = 1000.0
    cdi_mode: str | None = None        # CDI only: percent ("x% do CDI") | spread ("CDI + s% a.a.")
    cdi_pct: float | None = None       # percent mode: 110 = 110% do CDI
    spread_pct: float | None = None    # spread mode / IPCA: % a.a. over the index (exponential, BUS/252)
    rate_pct: float | None = None      # PRE only (B4.2b): the prefixed rate, % a.a. (exponential, BUS/252)

    def __post_init__(self):
        if self.indexer not in ACCRUAL_INDEXERS:
            raise ValidationError(f"Synthetic indexer must be one of {ACCRUAL_INDEXERS}, not {self.indexer!r}.")
        if self.maturity <= self.issue:
            raise ValidationError("Maturity must be after the issue date.")
        if self.face <= 0:
            raise ValidationError("Face value must be positive.")
        if self.indexer != "PRE" and self.rate_pct is not None:
            raise ValidationError("rate_pct applies to prefixed (PRE) synthetic instruments only.")
        if self.indexer == "PRE":
            lo, hi = PRE_RATE_RANGE
            if self.rate_pct is None or not lo < self.rate_pct < hi:
                raise ValidationError(f"Prefixed synthetic instruments need rate_pct (% a.a.) in ({lo:g}, {hi:g}).")
            if self.cdi_mode is not None or self.cdi_pct is not None or self.spread_pct is not None:
                raise ValidationError("cdi_mode / cdi_pct / spread_pct do not apply to a prefixed synthetic instrument.")
        elif self.indexer == "CDI":
            if self.cdi_mode not in CDI_MODES:
                raise ValidationError("CDI instruments need cdi_mode 'percent' (x% do CDI) or 'spread' (CDI + s).")
            if self.cdi_mode == "percent" and (self.cdi_pct is None or not 0 < self.cdi_pct <= 500
                                               or self.spread_pct is not None):
                raise ValidationError("cdi_mode 'percent' needs cdi_pct in (0, 500] (110 = 110% do CDI) and no "
                                      "spread_pct.")
            if self.cdi_mode == "spread" and (self.spread_pct is None or not -20 < self.spread_pct < 50
                                              or self.cdi_pct is not None):
                raise ValidationError("cdi_mode 'spread' needs spread_pct in (-20, 50) % a.a. and no cdi_pct.")
        else:
            if self.spread_pct is None or not -20 < self.spread_pct < 50:
                raise ValidationError("IPCA+ instruments need spread_pct (the real rate, % a.a.) in (-20, 50).")
            if self.cdi_mode is not None or self.cdi_pct is not None:
                raise ValidationError("cdi_mode / cdi_pct apply to CDI instruments only.")

    @property
    def label(self) -> str:
        return rate_label(self.indexer, cdi_mode=self.cdi_mode, cdi_pct=self.cdi_pct, spread_pct=self.spread_pct,
                          rate_pct=self.rate_pct)

    def metadata(self) -> dict:
        """What the terms row stores (``fixed_income_instruments.metadata``)."""
        out = {"synthetic": True, "indexer": self.indexer, "cdi_mode": self.cdi_mode, "cdi_pct": self.cdi_pct,
               "spread_pct": self.spread_pct, "rate_label": self.label, "coupons": "bullet"}
        if self.indexer == "PRE":                  # B4.2b: only then (CDI / IPCA terms rows keep their exact keys)
            out["rate_pct"] = self.rate_pct
        return out

    @classmethod
    def from_metadata(cls, meta: dict, issue: date | None, maturity: date, face: float) -> IndexedTerms:
        if not meta.get("synthetic") or issue is None:
            raise DataUnavailableError("DATA NOT AVAILABLE: not a synthetic index-linked instrument with an issue "
                                       "date.")
        return cls(meta["indexer"], issue, maturity, face, meta.get("cdi_mode"), meta.get("cdi_pct"),
                   meta.get("spread_pct"), meta.get("rate_pct"))


@dataclass
class AccrualSeries:
    """Bars of a synthetic instrument: one per date, with the projection each one contains."""
    dates: list[date] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    projected: list[int] = field(default_factory=list)     # CDI: business days; IPCA: months projected
    last_published: list[date] = field(default_factory=list)  # last index value published (by the rule) at each bar
    stopped: str | None = None                             # why the series ends before the requested end
    calendar_mismatches: list[date] = field(default_factory=list)  # CDI: observations on non-business days (ignored)
    observations_used: int = 0                             # leading observations up to the last one used


def valuation_instant(d: date) -> pd.Timestamp:
    """Instant at which the bar dated ``d`` is valued (module notes): 00:00 UTC of d."""
    return pd.Timestamp(d).tz_localize("UTC").as_unit("ns")


def bar_dates(issue: date, maturity: date, end: date) -> list[date]:
    """Brazilian business days in [issue, min(maturity, end)] (national calendar)."""
    cal = BrazilCalendar()
    last = min(maturity, end)
    out, d = [], issue
    while d <= last:
        if cal.is_business_day(d):
            out.append(d)
        d += timedelta(days=1)
    return out


def _dates(obs: pd.Series) -> np.ndarray:
    idx = pd.DatetimeIndex(obs.index)
    idx = idx.tz_convert(None) if idx.tz is not None else idx
    return idx.normalize().values.astype("datetime64[D]")


def _offset(pub: Publication) -> pd.Timedelta:
    return pd.Timedelta(days=pub.lag_days) + pd.Timedelta(pub.time_utc)


def cdi_daily_factor(rates_pct: np.ndarray, t: IndexedTerms) -> np.ndarray:
    r = np.asarray(rates_pct, dtype=float) / 100.0
    if t.cdi_mode == "percent":
        return 1.0 + r * (t.cdi_pct / 100.0)
    return (1.0 + r) * (1.0 + t.spread_pct / 100.0) ** (1.0 / 252.0)


def cdi_accrual(t: IndexedTerms, dates: list[date], cdi: pd.Series, pub: Publication) -> AccrualSeries:
    """Value of a CDI contract on each of ``dates`` (ascending) from the CDI observations (% per business day) and
    the series' publication rule ``pub``. See the module notes.

    The EXPECTED publication instant of the CDI of business day i comes from the rule and the national calendar
    (``next_observation``: the next business day, not the next row of the database), so it does not depend on what
    was downloaded: a value that should already be published at a bar but is missing from the database (update
    failed or delayed) stops the series there - it is never projected."""
    if t.indexer != "CDI":
        raise ValidationError("cdi_accrual needs a CDI instrument.")
    out = AccrualSeries()
    if not dates:
        return out
    cal = BrazilCalendar()
    obs_d = _dates(cdi)
    rates = dict(zip(obs_d.astype(object), np.asarray(cdi.to_numpy(), dtype=float), strict=True))
    lo = t.issue - timedelta(days=40)                      # the projection source of the first bars
    days = [d for d in (lo + timedelta(days=k) for k in range((max(dates) - lo).days)) if cal.is_business_day(d)]
    base = [cal.add_business_days(d, 1) for d in days] if pub.basis == NEXT_OBSERVATION else days
    exp_avail = np.array([(valuation_instant(b) + _offset(pub)).value for b in base], dtype=np.int64)
    f = np.array([cdi_daily_factor(np.array([rates[d]]), t)[0] if d in rates else np.nan for d in days])
    i0 = int(np.searchsorted(np.array(days, dtype="datetime64[D]"), np.datetime64(t.issue), side="left"))
    cum = np.cumprod(f[i0:])                               # sequential: identical on any prefix
    missing = np.concatenate([[0], np.cumsum(np.isnan(f[i0:]))])
    day_arr = np.array(days, dtype="datetime64[D]")
    used = None
    for d in dates:
        inst = valuation_instant(d)
        n_need = int(np.searchsorted(day_arr, np.datetime64(d), side="left"))   # business days < d
        p = min(int(np.searchsorted(exp_avail, inst.value, side="right")), n_need)
        if p == 0:
            out.stopped = f"DATA NOT AVAILABLE: no CDI published (by the rule) before {d}"
            break
        if p > i0 and missing[p - i0]:
            first = days[i0 + int(np.argmax(np.isnan(f[i0:p])))]
            out.stopped = (f"DATA NOT AVAILABLE: the CDI of {first} should be published at {inst} (rule: "
                           f"{pub.describe()}) but is missing from the database (update failed or delayed); the "
                           "series stops on the previous bar")
            break
        src = days[p - 1]
        if src not in rates:
            out.stopped = (f"DATA NOT AVAILABLE: the CDI of {src} (projection source at {d}) should be published but "
                           "is missing from the database (update failed or delayed)")
            break
        n_proj = n_need - max(p, i0)
        if n_proj > MAX_PROJECTED_BUSINESS_DAYS:
            out.stopped = (f"DATA NOT AVAILABLE: at {d} {n_proj} business days of CDI are not yet published "
                           f"(> {MAX_PROJECTED_BUSINESS_DAYS}); the series stops on the previous bar")
            break
        growth = float(cum[p - i0 - 1]) if p > i0 else 1.0
        if n_proj:
            growth *= float(f[p - 1]) ** n_proj
        out.dates.append(d)
        out.values.append(t.face * growth)
        out.projected.append(n_proj)
        out.last_published.append(src)
        used = src
    if used is not None:
        out.observations_used = int(np.searchsorted(obs_d, np.datetime64(used), side="right"))
        out.calendar_mismatches = [x for x in obs_d.astype(object)
                                   if t.issue <= x <= used and not cal.is_business_day(x)]
    return out


def _anchor(t: date) -> date:
    """The 15th on or before ``t`` (start of the IPCA accrual period containing t)."""
    if t.day >= 15:
        return t.replace(day=15)
    return (t.replace(day=1) - relativedelta(months=1)).replace(day=15)


def _frac(cal: BrazilCalendar, a: date, t: date) -> float:
    total = cal.business_days(a, a + relativedelta(months=1))
    return cal.business_days(a, t) / total if total else 0.0


def ipca_accrual(t: IndexedTerms, dates: list[date], ipca: pd.Series, pub: Publication) -> AccrualSeries:
    """Value of an IPCA+ contract on each of ``dates`` (ascending) from the monthly IPCA (% change, dated at the
    reference-month start) and the series' publication rule ``pub``. See the module notes. A month whose IPCA should
    already be published at a bar (expected instant from the rule) but is missing from the database stops the series
    there; only months genuinely not yet published are projected."""
    if t.indexer != "IPCA":
        raise ValidationError("ipca_accrual needs an IPCA instrument.")
    out = AccrualSeries()
    if not dates:
        return out
    months = [m.astype(object).replace(day=1) for m in _dates(ipca)]
    if len(set(months)) != len(months):
        raise ValidationError("IPCA observations must have one value per reference month.")
    value = dict(zip(months, np.asarray(ipca.to_numpy(), dtype=float), strict=True))

    def avail(m: date) -> pd.Timestamp:
        base = m + relativedelta(months=1) if pub.basis == NEXT_OBSERVATION else m
        return valuation_instant(base) + _offset(pub)

    a_issue = _anchor(t.issue)
    first_needed = a_issue.replace(day=1)
    used = None
    for d in dates:
        inst = valuation_instant(d)
        src = d.replace(day=1)
        while avail(src) > inst:                           # latest month published (by the rule) at d
            src -= relativedelta(months=1)
        a_d = _anchor(d)
        period, m = [], first_needed
        while m <= a_d.replace(day=1):
            period.append(m)
            m += relativedelta(months=1)
        lacking = [x for x in [*period, src] if avail(x) <= inst and x not in value]
        if lacking:
            out.stopped = (f"DATA NOT AVAILABLE: the IPCA of {min(lacking):%Y-%m} should be published at {inst} (rule: "
                           f"{pub.describe()}) but is missing from the database (update failed or delayed); the "
                           "series stops on the previous bar")
            break
        proj = float(value[src])
        rates = [float(value[x]) if avail(x) <= inst else proj for x in period]
        n_proj = sum(1 for x in period if avail(x) > inst)
        if n_proj > MAX_PROJECTED_MONTHS:
            out.stopped = (f"DATA NOT AVAILABLE: at {d} {n_proj} months of IPCA are not yet published "
                           f"(> {MAX_PROJECTED_MONTHS}); the series stops on the previous bar")
            break
        cal = BrazilCalendar(d)
        g = np.asarray(rates) / 100.0
        ratio = float(np.prod(1.0 + g[:-1])) if len(g) > 1 else 1.0
        ratio *= (1.0 + g[-1]) ** _frac(cal, a_d, d) / (1.0 + g[0]) ** _frac(cal, a_issue, t.issue)
        real = (1.0 + t.spread_pct / 100.0) ** (cal.business_days(t.issue, d) / 252.0)
        out.dates.append(d)
        out.values.append(t.face * ratio * real)
        out.projected.append(n_proj)
        out.last_published.append(src)
        used = max(used, src) if used else src
    if used is not None:
        out.observations_used = sum(1 for m in months if m <= used)
    return out


def pre_accrual(t: IndexedTerms, dates: list[date]) -> AccrualSeries:
    """Value of a prefixed (PRE) synthetic contract on each of ``dates``: F * (1 + r/100)^(du(I, d)/252), du = national
    business days in [I, d) with the calendar as KNOWN at d (as the real part of IPCA+). Nothing is published or projected:
    ``projected`` is 0 on every bar and ``last_published`` stays empty (no index)."""
    if t.indexer != "PRE":
        raise ValidationError("pre_accrual needs a prefixed (PRE) instrument.")
    out = AccrualSeries()
    for d in dates:
        du = BrazilCalendar(d).business_days(t.issue, d)
        out.dates.append(d)
        out.values.append(t.face * (1.0 + t.rate_pct / 100.0) ** (du / 252.0))
        out.projected.append(0)
    return out


def accrual(t: IndexedTerms, dates: list[date], obs: pd.Series | None, pub: Publication | None) -> AccrualSeries:
    if t.indexer == "PRE":
        return pre_accrual(t, dates)
    return (cdi_accrual if t.indexer == "CDI" else ipca_accrual)(t, dates, obs, pub)


EVERYTHING_PUBLISHED = Publication(0, pd.Timedelta(0), CALENDAR_DAYS, evidence="ex-post check: every value of the "
                                                                              "index dated before the bar is known")


def redemption_check(t: IndexedTerms, obs: pd.Series, pit_value: float, projected: int) -> dict:
    """Lineage of the redemption bar (``redemption_projected``): the point-in-time value at maturity contains
    ``projected`` index values not yet published at 00:00 UTC of the maturity date (CDI: normally the last business
    day; IPCA: normally the previous month and the maturity month, under the 45-day rule). When the index is known
    now, the ex-post contractual value and the difference are reported; the bar itself is never changed."""
    unit = "business day(s)" if t.indexer == "CDI" else "month(s)"
    out = {"projected": projected, "unit": unit, "point_in_time_value": pit_value, "ex_post_value": None,
           "difference": None}
    if not projected:
        return out
    ex = accrual(t, [t.maturity], obs, EVERYTHING_PUBLISHED)
    if ex.values:
        out["ex_post_value"] = ex.values[0]
        out["difference"] = pit_value / ex.values[0] - 1.0
    else:
        out["ex_post_status"] = "index values used at maturity not yet in the database"
    return out


def descriptor(asset_metadata: dict | None, maturity: date | None = None) -> dict | None:
    """B4.2b: the label of a SYNTHETIC listing wherever it appears (pickers, run records, benchmarks), from the listing's
    ``metadata.model`` written by ``marking.mark_indexed``; None for any other listing (a curve-marked PRE bond included)."""
    m = (asset_metadata or {}).get("model") or {}
    if (asset_metadata or {}).get("price_basis") != "model" or not m.get("synthetic"):
        return None
    return {"kind": "synthetic_accrual", "indexer": m.get("indexer"), "rate_label": m.get("rate_label"),
            "issue_date": m.get("issue_date"), **({"maturity": maturity.isoformat()} if maturity is not None else {})}


def observations_hash(obs: pd.Series, n: int) -> str:
    """sha256 of the first ``n`` observations (ISO date and repr of the value): lineage of the index data used."""
    h = hashlib.sha256()
    for d, v in zip(_dates(obs)[:n], np.asarray(obs.to_numpy(), dtype=float)[:n], strict=True):
        h.update(f"{d}:{float(v)!r};".encode())
    return h.hexdigest()
