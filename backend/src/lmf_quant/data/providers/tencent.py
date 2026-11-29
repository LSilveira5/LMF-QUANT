"""Tencent Finance (portal) - RAW daily bars of mainland A/B shares (SSE and SZSE), delisted names included,
adjusted HERE with Sina corporate-action events (``data/adjustments.py``: ``apply_ex_right_events``).

Status: EXPLORATORY source, licence ``accepted_risk_internal`` (decision 2026-10-11, data/licensing.py; Tencent's
terms body was NOT READ). Internal, academic, non-commercial use; no redistribution of raw data.

Endpoint (verified 2026-10-11 on live responses):
``proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get?_var=kline_day&param={sym},day,{from},{to},640,``
- the empty last field = NO adjustment (raw prices). Response: ``kline_day={"code":0,"msg":"","data":{sym:{"day":
[...], "qt": {...}, ...}}}``, decoded as strict JSON (no eval). The server returns at most 640 bars ENDING at ``to``
(it ignores ``from``); requests cover two calendar years (< 500 sessions), and a full 640-bar answer that does not reach
back to ``from`` raises (never a silently truncated series).

Row ``[date, open, close, high, low, volume, {event}, turnover %, amount, ...]``: note the order open, CLOSE, high,
low. ``amount`` is in units of 10,000 of the trading currency (万元). ``{event}`` is ``{}`` or Tencent's own
dividend text on ex-dates (``cqr`` = ex-date); used only to cross-check Sina's ex-dates.

Volume unit (the akshare bug, probe §6): Tencent reports LOTS of 100 shares for SSE/SZSE main-board, ChiNext and B
shares, but SHARES for the STAR Market (688xxx) - observed 2026-10-11: sh600000, sh600005, sz000001, sh900901 in
lots; sh688981 in shares. The unit is NOT inferred from the code prefix: it is VERIFIED ON EVERY ROW from the
row's own amount - the implied average price ``amount * 1e4 / shares`` must lie inside [low, high] (+-0.5%, +-1 tick)
under exactly one of the two hypotheses (lots, shares). A row where neither or both fit gets volume NaN (DATA NOT
AVAILABLE), counted in the lineage; nothing is guessed. (Early-1990s rows, e.g. sz000001 in 1991, often fail.)

Rows on a Saturday/Sunday (sz000001 has 53 Saturday bars in 1991, Sina has none) are dropped: no exchange calendar
the platform has includes them, and whether SZSE/SSE traded on Saturdays before the 5-day week (1995-05-01) is NOT
VERIFIED (no primary calendar source). They are never dropped silently: listed in the lineage and warned per run
(``cn_weekend_bars_dropped``, audit L1). Rows with non-positive prices or an inconsistent OHLC are
dropped and listed. Missing sessions are never filled.

Adjustment: raw bars are fetched from ``MARGIN_DAYS`` (30) calendar days BEFORE ``start`` (so an ex-date on the first
requested session has its previous close - audit C1) through TODAY (so every later bonus/rights event is in the split
basis, as with Yahoo's retroactive split adjustment), adjusted, and sliced to [start, end]. The data service
re-downloads the whole stored history when a download carries an adjustment (``retroactive_own_adjustment``). Events
come from ``sina``; each download re-checks our factor steps against Sina's own backward factor (quality check,
recorded; INCONCLUSIVE when nothing could be compared). The check is made BAR BY BAR (audit 2026-10-12): Sina's table
dates are mapped to the first raw bar on / after them and our steps on one bar are multiplied (several ex-dates inside
one suspension are applied in sequence, ``adjustments`` notes); relative tolerance 1e-6 (agreement) and 1e-3
(material: run warning). A Sina factor step on a bar with NO applied event of ours (e.g. the 2006 share-structure
reform of 600000, or a bar whose events are unsupported) is applied FROM SINA'S FACTOR as a derived adjustment (audit
H2b: leaving a false -23% day is worse), recorded in the lineage and warned per run
(``cn_adjustment_from_reference_factor``); on B-share listings it is reported, not applied. Before the 2026-10-12 fix
the check was keyed by date, so an event whose ex-date fell in a suspension was applied TWICE (event on the
resumption bar + its own Sina step "derived"), e.g. 300059 2015-04-16 (+54% instead of +10%). A short answer that does
not reach the requested start is accepted only at the series start (first date of Sina's factor table), otherwise
ProviderError (audit L2). Non-finite numbers are invalid rows (L3). Indices are not supported (equity code ranges only).
"""

from __future__ import annotations

import logging
import math
import re
from datetime import date, timedelta

import numpy as np
import pandas as pd

from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import ProviderError
from lmf_quant.data.adjustments import ExRightEvent, apply_ex_right_events, ex_right_factor_check
from lmf_quant.data.providers.base import (
    AssetInfo,
    CorporateActionsCapability,
    DataProvider,
    MarketDataCapability,
    ProviderCapabilities,
)
from lmf_quant.data.providers.cn_portal import (
    PortalClient,
    listing_currency,
    parse_js_assignment,
    portal_symbol,
    split_portal_symbol,
)
from lmf_quant.data.providers.sina import SinaProvider, check_equity_code, events_in_currency, merge_same_day
from lmf_quant.data.schema import BAR_COLUMNS, empty_bars

log = logging.getLogger(__name__)

URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"
MAX_BARS = 640
YEARS_PER_REQUEST = 2                  # <= ~490 sessions per request, below the 640-bar cap
# C1 (audit 2026-10-11): every download starts this many calendar days BEFORE the requested start, so the raw close
# before an ex-date on the first requested session is known and the event is applied (then sliced off)
MARGIN_DAYS = 30
SERIES_START_TOLERANCE_DAYS = 7        # first Tencent bar vs the first date of Sina's factor table (listing)
AMOUNT_UNIT = 1e4                      # amount column: 10,000 currency units (万元)
LOT = 100.0
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _tick(price: float) -> float:
    return 0.0011 if price < 10 else 0.011


def volume_in_shares(vol: float, amount: float, low: float, high: float) -> tuple[float, str]:
    """(volume in shares, unit) of one row, verified by its own amount; ('nan', 'unverified') when not decidable."""
    if vol == 0 and amount == 0:
        return 0.0, "zero"
    if not (vol > 0 and amount > 0 and low > 0 and high >= low):
        return float("nan"), "unverified"
    lo, hi = low * 0.995 - _tick(low), high * 1.005 + _tick(high)
    fits = [u for u, shares in (("lots", vol * LOT), ("shares", vol)) if lo <= amount * AMOUNT_UNIT / shares <= hi]
    if len(fits) != 1:
        return float("nan"), "unverified"
    return (vol * LOT if fits[0] == "lots" else vol), fits[0]


def parse_kline(text: str, psym: str) -> tuple[list[list], dict]:
    """(rows of the ``day`` array, ``qt`` record) of one response; an answer without the symbol or without ``day``
    (an instrument Tencent does not serve, e.g. Beijing 920xxx) gives no rows."""
    value = parse_js_assignment(text, r"kline_day", "tencent")
    if not isinstance(value, dict) or "code" not in value:
        raise ProviderError("tencent: unexpected payload (no 'code').")
    if value["code"] != 0:
        raise ProviderError(f"tencent: error code {value['code']} ({value.get('msg')!r}) for {psym}.")
    data = value.get("data")
    rec = data.get(psym) if isinstance(data, dict) else None
    if not isinstance(rec, dict):
        return [], {}
    day = rec.get("day")
    if day is None:
        return [], rec.get("qt") or {}
    if not isinstance(day, list):
        raise ProviderError("tencent: 'day' is not an array.")
    return day, rec.get("qt") or {}


def rows_to_raw(rows: list[list], a: date, b: date) -> tuple[pd.DataFrame, dict]:
    """Rows inside [a, b] -> raw bars (prices as traded, volume in shares) + a report of what was dropped / unverified
    and Tencent's own ex-dates."""
    recs, rep = [], {"weekend": [], "invalid": [], "volume_unverified": [], "units": {}, "tencent_ex_dates": []}
    for r in rows:
        if not (isinstance(r, list) and len(r) >= 9 and isinstance(r[0], str) and _DATE.match(r[0])):
            raise ProviderError(f"tencent: unexpected row {r!r}")
        day = date.fromisoformat(r[0])
        if not a <= day <= b:
            continue
        try:
            o, c, h, lo, vol, amt = (float(r[i]) for i in (1, 2, 3, 4, 5, 8))
        except (TypeError, ValueError):
            raise ProviderError(f"tencent: non-numeric field in row {r!r}") from None
        if isinstance(r[6], dict) and r[6].get("cqr"):
            rep["tencent_ex_dates"].append(str(r[6]["cqr"])[:10])
        if day.weekday() >= 5:
            rep["weekend"].append(r[0])
            continue
        if not all(math.isfinite(x) for x in (o, c, h, lo, vol, amt)) or min(o, c, h, lo) <= 0 \
                or h < max(o, c, lo) or lo > min(o, c):
            rep["invalid"].append(r[0])
            continue
        shares, unit = volume_in_shares(vol, amt, lo, h)
        rep["units"][unit] = rep["units"].get(unit, 0) + 1
        if unit == "unverified":
            rep["volume_unverified"].append(r[0])
        recs.append((pd.Timestamp(r[0], tz="UTC"), o, h, lo, c, shares))
    if not recs:
        return empty_bars(), rep
    idx = pd.DatetimeIndex([x[0] for x in recs], name="ts")
    df = pd.DataFrame({"open": [x[1] for x in recs], "high": [x[2] for x in recs], "low": [x[3] for x in recs],
                       "close": [x[4] for x in recs], "adj_close": np.nan, "volume": [x[5] for x in recs],
                       "dividends": 0.0, "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]
    if df.index.has_duplicates:
        raise ProviderError("tencent: duplicate dates in the answer.")
    return df.sort_index().astype("float64"), rep


# Policy C: Yahoo's cash per share and the cash Sina's factor step implies agree within 2% (observed 0.0%-0.7%: 300750
# 5.028 vs 5.015, 6.957 vs 6.906; 601318 1.2 vs 1.2000) and both differ from Sina's table by more than that
SPECIAL_DIVIDEND_AGREEMENT = 0.02


def yahoo_dividend_confirmer(psym: str, ex_dates: list[str]) -> tuple[dict[str, float | None], dict]:
    """Yahoo's cash dividend on each ex-date of an A share (``600000.SS`` / ``000001.SZ``), per share AS TRADED that day
    (Yahoo's amounts are split-adjusted to today: multiplied back by Yahoo's splits after the date). One request
    from the earliest date through today; Yahoo's own rate limit and licence caveats apply (exploratory source)."""
    from lmf_quant.data.providers.yahoo import YahooFinanceProvider

    code, venue = split_portal_symbol(psym)
    ysym = f"{code}.{'SS' if venue == 'XSHG' else 'SZ'}"
    lo = min(date.fromisoformat(d) for d in ex_dates) - timedelta(days=5)
    bars = YahooFinanceProvider(rate_limit_per_minute=10).fetch_bars(ysym, Frequency.D1, lo, date.today())
    out: dict[str, float | None] = {}
    if len(bars):
        days = _days(bars.index)
        split = bars["split_ratio"].fillna(1.0).replace(0.0, 1.0)
        for d in ex_dates:
            hit = days == d
            if not hit.any() or not bars["dividends"][hit].iloc[0] > 0:
                out[d] = None
                continue
            later = float(split[days > d].prod())
            out[d] = float(bars["dividends"][hit].iloc[0]) * later
    else:
        out = dict.fromkeys(ex_dates)
    return out, {"provider": "yahoo", "symbol": ysym, "from": lo.isoformat(), "rows": len(bars)}


def _days(index) -> np.ndarray:
    idx = pd.DatetimeIndex(index)
    idx = idx.tz_convert(None) if idx.tz is not None else idx
    return np.array([d.date().isoformat() for d in idx])


def _sample(items: list[str], n: int = 15) -> list[str]:
    return items[:n] + ([f"... (+{len(items) - n})"] if len(items) > n else [])


class TencentProvider(DataProvider):
    code = "tencent"
    name = "Tencent Finance (portal) - China A/B-share daily bars"
    # the platform's own adjustment is computed as of the download (later events rescale history): the data service
    # refreshes the stored history whenever a download carries an event (C1, data/service.py)
    retroactive_own_adjustment = True

    def __init__(self, client: PortalClient | None = None, events: SinaProvider | None = None,
                 check_factor: bool = True, today: date | None = None, dividend_confirmer=None):
        self._client = client
        self._events = events
        # (psym, [ex-dates]) -> ({ex_date: cash per share as traded that day, or None}, lineage); default: Yahoo
        self._confirmer = dividend_confirmer
        self.check_factor = check_factor
        self._today = today
        self._caps = ProviderCapabilities(
            market_data=MarketDataCapability(
                native_frequencies={Frequency.D1: None},
                derived_frequencies={Frequency.W1: Frequency.D1, Frequency.MO1: Frequency.D1},
                asset_classes=(AssetClass.EQUITY,), supplies_adjusted_close=False, bars_include_events=True),
            corporate_actions=CorporateActionsCapability(supported=True,
                                                         actions_supported=("bonus", "capitalisation",
                                                                            "cash_dividends", "rights")),
            rate_limit_per_minute=15,
            notes="Raw SSE/SZSE A/B-share daily bars from Tencent (delisted names included), volume unit verified per "
                  "row, adjusted by the platform from Sina events (bonus/capitalisation as splits, pre-tax cash on the "
                  "ex-date, rights by the validated ex-right formula); Sina's factor is a recorded quality check. "
                  "EXPLORATORY (accepted_risk_internal, decision 2026-10-11). Serial requests >= 4 s, honest "
                  "User-Agent, stop on refusal.")

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    @property
    def client(self) -> PortalClient:
        if self._client is None:
            self._client = PortalClient(self.code)
        return self._client

    @property
    def events(self) -> SinaProvider:
        if self._events is None:
            self._events = SinaProvider()
        return self._events

    @property
    def confirmer(self):
        return self._confirmer if self._confirmer is not None else yahoo_dividend_confirmer

    def _special_dividends(self, psym: str, events: list[ExRightEvent], applied: list[dict],
                           check: dict) -> tuple[list[ExRightEvent], list[dict]]:
        """Policy C (user decision 2026-10-12): a cash-only event whose step differs MATERIALLY from Sina's factor
        step on its own bar is replaced by the factor step (derived) when Yahoo - an independent source - CONFIRMS the
        cash amount Sina's step implies and contradicts Sina's dividend table (both within
        ``SPECIAL_DIVIDEND_AGREEMENT``): typically a special dividend Sina's table omits (300750 2024-04-30, 2026-04-22;
        601318 2018-06-07). Without a confirmation (Yahoo has no dividend that day, disagrees, or cannot be read) the
        table is kept and the material disagreement stays in the run warning. Returns (events, records)."""
        ref_of = {d["bar"]: d for d in check["disagreements"]}
        cands = []
        for b in check["material_disagreements"]:
            on_bar = [e for e in applied if e["bar"] == b]
            if (len(on_bar) != 1 or on_bar[0]["kind"] != "dividend" or on_bar[0]["bonus"] or on_bar[0]["rights"]
                    or not on_bar[0]["cash"] > 0 or b not in ref_of or ref_of[b]["reference_dates"] != [b]):
                continue
            e, step = on_bar[0], ref_of[b]["reference"]
            implied = e["prev_close"] * (1.0 - 1.0 / step)     # cash per share Sina's step implies (same P)
            cands.append({"bar": b, "ex_date": e["ex_date"], "table_cash": e["cash"], "implied_cash": implied,
                          "reference_step": step})
        if not cands:
            return events, []
        try:
            found, lin = self.confirmer(psym, [c["ex_date"] for c in cands])
        except ProviderError as exc:
            found, lin = {}, {"error": str(exc)}
        out = list(events)
        for c in cands:
            y = found.get(c["ex_date"])
            agree = y is not None and abs(y / c["implied_cash"] - 1.0) <= SPECIAL_DIVIDEND_AGREEMENT
            contradicts = y is not None and abs(c["table_cash"] / y - 1.0) > SPECIAL_DIVIDEND_AGREEMENT
            c.update(confirmer_cash=y, confirmer=lin, applied=bool(agree and contradicts))
            if c["applied"]:
                ex = pd.Timestamp(c["ex_date"])
                out = [e for e in out if not (e.ex_date == ex and e.kind == "dividend")]
                out.append(ExRightEvent(ex_date=ex, kind="reference_factor", factor_step=c["reference_step"]))
        return out, cands

    def today(self) -> date:
        return self._today or date.today()

    def _chunk(self, psym: str, a: date, b: date) -> tuple[list[list], dict, dict]:
        resp = self.client.get(URL, {"_var": "kline_day", "param": f"{psym},day,{a.isoformat()},{b.isoformat()},"
                                                                   f"{MAX_BARS},"})
        rows, qt = parse_kline(resp.content.decode("utf-8"), psym)
        if len(rows) >= MAX_BARS and rows and isinstance(rows[0], list) and str(rows[0][0]) > a.isoformat():
            raise ProviderError(f"tencent: {psym} answer capped at {MAX_BARS} bars before {a} - range not covered.")
        return rows, qt, resp.lineage()

    def fetch_raw(self, provider_symbol: str, start: date, end: date, require_from: date | None = None,
                  series_start: date | None = None) -> tuple[pd.DataFrame, dict]:
        """Raw bars in [start, end] (one request per two calendar years) and the parse report + lineage.

        L2 (audit): an answer whose earliest row (any row the server returned, before filtering) is AFTER
        ``require_from`` (default ``start``) is accepted only when that row is the series start (``series_start``:
        the first date of Sina's factor table = the listing, +-7 days); otherwise ProviderError - a short answer is
        never read as "no earlier history"."""
        psym = portal_symbol(provider_symbol)
        code, venue = split_portal_symbol(psym)
        check_equity_code(code, venue)
        require_from = require_from or start
        parts, lineage, earliest = [], [], None
        rep: dict = {"weekend": [], "invalid": [], "volume_unverified": [], "units": {}, "tencent_ex_dates": []}
        for year in range(start.year, end.year + 1, YEARS_PER_REQUEST):
            a, b = max(start, date(year, 1, 1)), min(end, date(year + YEARS_PER_REQUEST - 1, 12, 31))
            rows, _, lin = self._chunk(psym, a, b)
            lineage.append(lin)
            if rows:
                first_row = date.fromisoformat(str(rows[0][0]))
                earliest = first_row if earliest is None else min(earliest, first_row)
            df, r = rows_to_raw(rows, a, b)
            for k in ("weekend", "invalid", "volume_unverified", "tencent_ex_dates"):
                rep[k] += r[k]
            for u, n in r["units"].items():
                rep["units"][u] = rep["units"].get(u, 0) + n
            if len(df):
                parts.append(df)
        raw = pd.concat(parts).sort_index() if parts else empty_bars()
        if len(raw) and earliest is not None and earliest > require_from:
            at_start = series_start is not None and abs((earliest - series_start).days) <= SERIES_START_TOLERANCE_DAYS
            if not at_start:
                raise ProviderError(f"tencent: {psym} answer starts {earliest}, after the requested {require_from}, "
                                    "and "
                                    f"that is not the series start ({series_start or 'unknown'}) - history not "
                                    "covered; nothing returned.")
            rep["series_start"] = earliest.isoformat()
        return raw, {"requests": lineage, **rep}

    def fetch_bars(self, provider_symbol: str, frequency: Frequency, start: date, end: date) -> pd.DataFrame:
        """Canonical bars in [start, end]: raw Tencent bars from ``start - MARGIN_DAYS`` through TODAY, Sina events
        applied by the platform, sliced to [start, end]. ``attrs``: ``provider_lineage``, ``provider_note``,
        ``event_dates`` (every bar carrying an applied adjustment, whole download - read by the data service to
        refresh stored history) and ``cn_adjustment`` (summary kept in the listing's metadata for run warnings)."""
        if frequency != Frequency.D1:
            raise ProviderError("tencent: daily bars only.")
        psym = portal_symbol(provider_symbol)
        code, venue = split_portal_symbol(psym)
        check_equity_code(code, venue)
        currency = listing_currency(code, venue)
        through = max(end, self.today())                # later events must be in the split basis
        ref, ref_lin = (self.events.fetch_reference_factor(psym) if self.check_factor else ({}, None))
        ref_days = sorted(d for d in ref if d > "1900-01-01")
        series_start = date.fromisoformat(ref_days[0]) if ref_days else None
        raw, rep = self.fetch_raw(psym, start - timedelta(days=MARGIN_DAYS), through, require_from=start,
                                  series_start=series_start)
        lineage: dict = {"provider": self.code, "symbol": psym, "price_basis": "raw (tencent) + own ex-right "
                         "adjustment from sina events (data/adjustments.apply_ex_right_events)",
                         "bars": rep.pop("requests"), "fetched_from": (start - timedelta(days=MARGIN_DAYS)).isoformat(),
                         "fetched_through": through.isoformat()}
        notes = [f"tencent {psym}: raw bars + sina events adjusted by the platform (download from "
                 f"{MARGIN_DAYS} days before the requested start, through {through})"]
        summary: dict = {"provider": self.code, "downloaded": [(start - timedelta(days=MARGIN_DAYS)).isoformat(),
                                                               through.isoformat()],
                         "unsupported": [], "derived_from_reference_factor": [], "factor_check": None,
                         "weekend_dropped": rep["weekend"][:200], "volume_unverified": len(rep["volume_unverified"])}
        if raw.empty:
            lineage["parse"] = {k: _sample(v) if isinstance(v, list) else v for k, v in rep.items()}
            out = empty_bars()
            out.attrs.update(provider_lineage=lineage, provider_note="; ".join(notes + ["no bars served"]),
                             event_dates=[], cn_adjustment=summary)
            return out
        fetch_rows = getattr(self.events, "fetch_event_rows", None)
        if callable(fetch_rows):          # B3.6.2: the rows as published feed the ledger; the adjustment merges them
            rows, ev_lin = fetch_rows(psym)
            events = merge_same_day(rows)
        else:                             # an event source without rows (test doubles): the merged events
            events, ev_lin = self.events.fetch_events(psym)
            rows = list(events)
        events, dropped = events_in_currency(events, currency)
        # A shares: the ex-right reference price chained across one suspension is rounded to the 0.01 CNY tick; B shares
        # (USD / HKD ticks NOT VERIFIED here): not rounded
        tick = 0.01 if currency == "CNY" else None
        _, adj = apply_ex_right_events(raw, events, tick)
        first, last = raw.index[0].date().isoformat(), raw.index[-1].date().isoformat()
        derived_detail: dict = {}
        special: list[dict] = []
        if self.check_factor:
            # bar by bar (audit 2026-10-12): Sina's table dates are mapped to the first raw bar on / after them, so an
            # ex-date inside a suspension is compared on the resumption bar - never read as "a Sina step with no
            # event" and applied twice (event + derived step)
            first_check = ex_right_factor_check(adj["applied"], ref, start=first, end=last, bars=raw.index)
            missing = first_check["reference_steps_without_event_detail"]
            if missing and currency == "CNY":
                # H2(b): a Sina factor step on a bar with no applied event of ours (e.g. the 2005-07 share-structure
                # reform consideration, or a bar whose events are unsupported) is applied FROM THE REFERENCE FACTOR -
                # leaving a false -23% day is worse. Dated on its earliest table date (L3: ordered among the bar's
                # events, so a later cash event is not divided by it)
                events = events + [ExRightEvent(ex_date=pd.Timestamp(min(v["dates"])), kind="reference_factor",
                                                factor_step=v["step"]) for v in missing.values()]
                derived_detail.update(missing)
            elif missing:
                summary["unsupported"] += [{"ex_date": b,
                                            "why": "Sina factor step without a dividend-table event on a "
                                            f"{currency} listing: not applied (amount currency NOT VERIFIED)"}
                                           for b in missing]
            if currency == "CNY" and first_check["material_disagreements"]:
                events, special = self._special_dividends(psym, events, adj["applied"], first_check)
                derived_detail.update({s["bar"]: {"step": s["reference_step"], "dates": [s["ex_date"]],
                                                  "special_dividend": True} for s in special if s["applied"]})
            summary["derived_from_reference_factor"] = sorted(derived_detail)
            if derived_detail:
                notes.append("steps applied FROM SINA'S FACTOR (derived adjustment; no applied event of ours on the "
                             "bar, or a cash amount Sina's table understates and Yahoo confirms): "
                             f"{', '.join(_sample(sorted(derived_detail)))}")
        bars, adj = apply_ex_right_events(raw, events, tick)
        if self.check_factor:
            # the RECORDED check is the one of the final adjustment (derived steps included), so the lineage, the note
            # and the run warning never contradict each other (red team L5)
            check = ex_right_factor_check(adj["applied"], ref, start=first, end=last, bars=raw.index)
            lineage["factor_check"] = {"reference": {"provider": "sina", **(ref_lin or {})}, **check}
            summary["factor_check"] = {k: check.get(k) for k in ("compared", "max_abs_diff", "max_rel_diff",
                                                                 "within_tolerance", "tolerance", "materiality",
                                                                 "material_disagreements", "minor_disagreements",
                                                                 "note")}
            if check["material_disagreements"]:
                notes.append(f"FACTOR CHECK vs Sina FAILED: {len(check['material_disagreements'])} bar(s) differ by "
                             f"more than {check['materiality']:g} (relative; max {check['max_rel_diff']:.3g}): "
                             f"{', '.join(_sample(check['material_disagreements']))} - adjustment kept (own "
                             "formula); run warning")
                log.warning("tencent factor check failed", extra={"symbol": psym, "max": check["max_rel_diff"]})
            elif check["within_tolerance"] is False:
                notes.append(f"factor check vs Sina: {len(check['minor_disagreements'])} MINOR difference(s) "
                             f"between {check['tolerance']:g} and {check['materiality']:g} (relative; Sina's step "
                             "implies another previous close / cash amount) - adjustment kept (own formula)")
            elif check["within_tolerance"] is None:
                notes.append("FACTOR CHECK vs Sina INCONCLUSIVE: no applied event could be compared")
            if special:
                lineage["special_dividend_confirmation"] = special
        lineage["corporate_actions"] = {"provider": "sina", **ev_lin, "applied": adj["applied"],
                                        "unsupported": adj["unsupported"] + dropped,
                                        "outside_bars": adj["outside"]}
        lineage["derived_from_reference_factor"] = summary["derived_from_reference_factor"]
        if self.check_factor:
            lineage["derived_detail"] = derived_detail
        sina_ex = ({e["bar"] for e in adj["applied"]} | {e["ex_date"] for e in adj["applied"]}
                   | {e["ex_date"] for e in adj["unsupported"]})
        tx_ex = sorted(set(rep.pop("tencent_ex_dates")))
        lineage["ex_date_crosscheck"] = {
            "tencent_ex_dates_not_in_sina": _sample([d for d in tx_ex if d not in sina_ex and d >= first])}
        unsupported = adj["unsupported"] + dropped
        summary["unsupported"] = [{"ex_date": u["ex_date"], "why": u.get("why")} for u in unsupported] + \
            summary["unsupported"]
        if summary["unsupported"]:
            notes.append(f"{len(summary['unsupported'])} corporate action(s) NOT applied (unsupported / not "
                         "verified): " + ", ".join(u["ex_date"] for u in summary["unsupported"][:10]))
            log.warning("tencent unsupported corporate actions", extra={"symbol": psym,
                                                                        "events": summary["unsupported"][:10]})
        lineage["parse"] = {k: _sample(v) if isinstance(v, list) else v for k, v in rep.items()}
        for k, what in (("weekend", "weekend rows dropped (not sessions; pre-1995-05-01 Saturdays NOT VERIFIED)"),
                        ("invalid", "invalid OHLC rows dropped (non-finite / inconsistent)"),
                        ("volume_unverified", "rows with volume unit not verifiable (volume NaN)")):
            if rep[k]:
                notes.append(f"{len(rep[k])} {what}")
        out = bars[(bars.index >= pd.Timestamp(start, tz="UTC")) & (bars.index <= pd.Timestamp(end, tz="UTC"))]
        out = out.copy()
        out.attrs["provider_lineage"] = lineage
        out.attrs["provider_note"] = "; ".join(notes)
        out.attrs["unsupported_corporate_actions"] = unsupported
        out.attrs["event_dates"] = sorted(e["bar"] for e in adj["applied"])
        out.attrs["cn_adjustment"] = summary
        out.attrs["corporate_action_batches"] = self._batches(psym, currency, rows, unsupported, derived_detail,
                                                              ev_lin, (start - timedelta(days=MARGIN_DAYS), through))
        return out

    def _batches(self, psym: str, currency: str, rows: list[ExRightEvent], unsupported: list[dict],
                 derived_detail: dict, ev_lin: dict, window: tuple[date, date]) -> list:
        """B3.6.2: the ledger records of a download - Sina's rows as published (``dataset``; the events the own
        adjustment could not apply carry its reason as ``unsupported_reason``) and the steps applied FROM Sina's factor
        (``derived``, ``reference_factor``). Both are authoritative over the raw download's span ONLY (M2, audit
        2026-10-17): the reasons of the own adjustment depend on the bars downloaded, so an event outside the span is
        never revised by this download (its version stays stable whatever interval is downloaded)."""
        from lmf_quant.data.corporate_actions import CorporateActionBatch, derived_factor_records, sina_records

        why = {}
        for u in unsupported:
            why.setdefault(u["ex_date"], u.get("why") or "not applied by the own ex-right adjustment")
        lineage = {"provider": "sina", **{k: v for k, v in ev_lin.items() if k != "parse"}, "via": self.code}
        return [CorporateActionBatch(provider="sina", provider_symbol=psym, origin="dataset", window=window,
                                     records=sina_records(rows, psym, currency, not_applied=why), lineage=lineage),
                CorporateActionBatch(provider="sina", provider_symbol=psym, origin="derived", window=window,
                                     records=derived_factor_records(derived_detail),
                                     lineage={"provider": "sina", "source": "hfq factor steps applied by tencent",
                                              "via": self.code})]

    def fetch_corporate_actions(self, provider_symbol: str, start: date | None = None, end: date | None = None):
        """``DataProvider.fetch_corporate_actions`` (B3.6.1): the events of the listing come from ``sina``."""
        return self.events.fetch_corporate_actions(portal_symbol(provider_symbol), start, end)

    def fetch_asset_info(self, provider_symbol: str) -> AssetInfo | None:
        psym = portal_symbol(provider_symbol)
        code, venue = split_portal_symbol(psym)
        check_equity_code(code, venue)
        t = self.today()
        rows, qt, _ = self._chunk(psym, t - timedelta(days=20), t)
        q = qt.get(psym) if isinstance(qt, dict) else None
        name = q[1] if isinstance(q, list) and len(q) > 2 and str(q[2]) == code else None
        if name is None and not rows:
            return None
        return AssetInfo(provider_symbol=psym, name=name, currency=listing_currency(code, venue), exchange=venue,
                         timezone="Asia/Shanghai", asset_class=AssetClass.EQUITY, first_trade_date=None,
                         classification_source=f"tencent: equity code range of {venue} ({code}); A/B share class by "
                                               "code (900xxx SSE B in USD, 200xxx SZSE B in HKD)")
