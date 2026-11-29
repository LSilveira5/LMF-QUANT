"""Sina Finance (portal) - corporate-action events of mainland A/B shares, for the platform's OWN adjustment.

Status: EXPLORATORY source, licence ``accepted_risk_internal`` (decision 2026-10-11, data/licensing.py). Sina's
copyright notice forbids copying without written permission; the LMF accepted the risk for internal, academic,
non-commercial use, with no redistribution of raw data (derived results only).

What is used (verified 2026-10-11 on live responses):

* ``vip.stock.finance.sina.com.cn/corp/go.php/vISSUE_ShareBonus/stockid/{code}.phtml`` (GBK HTML). Table
  ``sharebonus_1`` (分红): 公告日期, 送股, 转增, 派息(税前) - all PER 10 SHARES -, 进度, 除权除息日, 股权登记日,
  红股上市日.
  Table ``sharebonus_2`` (配股): 公告日期, 配股方案 (per 10), 配股价格, 基准股本, 除权日, 股权登记日, ... The page title
  carries ``(code)``; it is checked against the request (the page is keyed by code only, without the exchange).
  Only rows with 进度 == 实施 (implemented) are events; 预案 / 不分配 / others are skipped and counted.
* ``finance.sina.com.cn/realstock/company/{sh|sz}{code}/hfq.js``: ``var <sym>hfq={"total":..,"data":[{"d","f"}]}``
  - Sina's backward adjustment factor. A QUALITY CHECK only (``adjustments.ex_right_factor_check``), never used to
  adjust.

Not used: Sina's daily bars. ``hisdata_klc2/klc_kl.js`` is an obfuscated payload that only Sina's own JavaScript
decodes (AKShare runs it in an embedded V8) - executing remote code is refused; the JSON ``getKLineData`` endpoint
returns only the most recent bars (``datalen`` above its cap returns ``null``, observed 2026-10-11). Raw bars come
from ``tencent``.

Units: cash per share is PRE-TAX (税前), in the currency Sina states for A shares (CNY). For B shares (SSE 900xxx in
USD, SZSE 200xxx in HKD) the currency of the published cash amount is NOT VERIFIED: their cash dividends are not
applied (reported); bonus ratios are currency-free and are applied.
"""

from __future__ import annotations

import logging
import re
from datetime import date

import pandas as pd

from lmf_quant.core.errors import ProviderError
from lmf_quant.data.adjustments import ExRightEvent
from lmf_quant.data.providers.base import (
    CorporateActionsCapability,
    DataProvider,
    ProviderCapabilities,
)
from lmf_quant.data.providers.cn_portal import (
    PortalClient,
    html_table_rows,
    listing_currency,
    parse_js_assignment,
    split_portal_symbol,
)

log = logging.getLogger(__name__)

BONUS_URL = "https://vip.stock.finance.sina.com.cn/corp/go.php/vISSUE_ShareBonus/stockid/{code}.phtml"
FACTOR_URL = "https://finance.sina.com.cn/realstock/company/{psym}/hfq.js"
IMPLEMENTED = "实施"
NO_DATA = "暂时没有数据"
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")
# equity code ranges per venue: Sina's page is keyed by code only, so an XSHG index code (000xxx) would return the
# XSHE stock of the same code - refused
# SSE: main board 600/601/603/605, STAR 688/689, B shares 900. SZSE: main board 000-003, B shares 200/201, ChiNext
# 300/301. NOT equities: SSE indices 000xxx, SZSE indices 399xxx (audit M1), funds, bonds.
EQUITY_PREFIXES = {"XSHG": ("600", "601", "603", "605", "688", "689", "900"),
                   "XSHE": ("000", "001", "002", "003", "200", "201", "300", "301")}


def _day(v: str) -> pd.Timestamp | None:
    v = (v or "").strip()
    return pd.Timestamp(v[:10]) if _DATE.match(v) else None


def _num(v: str, what: str, row: list[str]) -> float:
    try:
        return float((v or "").strip() or 0.0)
    except ValueError:
        raise ProviderError(f"sina: non-numeric {what} {v!r} in row {row}") from None


def check_equity_code(code: str, venue: str) -> None:
    if not code.startswith(EQUITY_PREFIXES.get(venue, ())):
        raise ProviderError(f"sina/tencent: {code}:{venue} is not an equity code of that exchange (indices and other "
                            "instruments are not supported: Sina keys corporate actions by code only).")


def parse_bonus_rows(html: str, code: str) -> tuple[list[ExRightEvent], dict]:
    """(implemented events ONE PER TABLE ROW, as published - not merged, duplicated rows kept -, parse report) from the
    分红配股 page: the input of the corporate-actions ledger (B3.6). Raises ProviderError when the page is not the one
    of ``code`` or its tables are missing."""
    title = re.search(r"<title>(.*?)</title>", html, re.S)
    if title is None or f"({code})" not in title.group(1):
        raise ProviderError(f"sina: the corporate-action page does not belong to {code} "
                            f"(title {title.group(1).strip()[:60] if title else None!r}).")
    report = {"dividend_rows": 0, "rights_rows": 0, "skipped": {}, "unsupported": []}
    events: list[ExRightEvent] = []
    for row in html_table_rows(html, "sharebonus_1", "sina"):
        if len(row) == 1 and NO_DATA in row[0]:
            continue
        if len(row) < 8:
            raise ProviderError(f"sina: unexpected dividend row {row}")
        report["dividend_rows"] += 1
        status = row[4]
        if status != IMPLEMENTED:
            report["skipped"][status] = report["skipped"].get(status, 0) + 1
            continue
        ex = _day(row[5])
        bonus = (_num(row[1], "送股", row) + _num(row[2], "转增", row)) / 10.0
        cash = _num(row[3], "派息", row) / 10.0
        if ex is None:
            report["unsupported"].append({"announced": row[0], "why": "implemented without an ex-date"})
            continue
        if bonus == 0 and cash == 0:
            continue
        events.append(ExRightEvent(ex_date=ex, bonus=bonus, cash=cash, record_date=_day(row[6]),
                                   announced=_day(row[0]), kind="dividend"))
    for row in html_table_rows(html, "sharebonus_2", "sina"):
        if len(row) == 1 and NO_DATA in row[0]:
            continue
        if len(row) < 6:
            raise ProviderError(f"sina: unexpected rights row {row}")
        report["rights_rows"] += 1
        ex = _day(row[4])
        ratio, price = _num(row[1], "配股方案", row) / 10.0, _num(row[2], "配股价格", row)
        if ex is None or ratio <= 0 or price <= 0:
            report["unsupported"].append({"announced": row[0], "why": "rights row without ex-date / ratio / price"})
            continue
        events.append(ExRightEvent(ex_date=ex, rights=ratio, rights_price=price, record_date=_day(row[5]),
                                   announced=_day(row[0]), kind="rights"))
    return events, report


def parse_bonus_page(html: str, code: str) -> tuple[list[ExRightEvent], dict]:
    """(implemented events, parse report) from the 分红配股 page, rows of one ex-date merged (``merge_same_day``) - the
    input of the own ex-right adjustment. Raises ProviderError when the page is not the one of ``code`` or its tables
    are missing."""
    rows, report = parse_bonus_rows(html, code)
    return merge_same_day(rows), report


def merge_same_day(events: list[ExRightEvent]) -> list[ExRightEvent]:
    """Events sharing an ex-date become one. Identical rows (same announcement, amounts and kind - a duplicated table
    row) count ONCE; distinct bonus/cash rows of one day are summed; a rights issue on the same day as a bonus/cash
    event stays combined so ``apply_ex_right_events`` reports it as unsupported; SEVERAL rights issues on one day are
    marked unsupported (their prices cannot be summed)."""
    seen, unique = set(), []
    for e in sorted(events, key=lambda x: x.ex_date):
        key = (e.ex_date, e.announced, e.record_date, e.bonus, e.cash, e.rights, e.rights_price, e.kind)
        if key not in seen:
            seen.add(key)
            unique.append(e)
    by_day: dict[pd.Timestamp, ExRightEvent] = {}
    for e in unique:
        prev = by_day.get(e.ex_date)
        if prev is None:
            by_day[e.ex_date] = e
            continue
        several_rights = bool(prev.rights and e.rights)
        by_day[e.ex_date] = ExRightEvent(
            ex_date=e.ex_date, bonus=prev.bonus + e.bonus, cash=prev.cash + e.cash,
            rights=prev.rights + e.rights, rights_price=e.rights_price or prev.rights_price,
            record_date=prev.record_date or e.record_date, announced=prev.announced or e.announced,
            kind="rights" if (prev.rights or e.rights) else "dividend",
            unsupported=prev.unsupported or e.unsupported or (
                "several rights issues on one ex-date (different prices): NOT applied" if several_rights else None))
    return list(by_day.values())


def parse_factor_js(text: str, psym: str) -> dict[str, float]:
    """Sina 'hfq' factor table {date: factor} (safe JSON decoding, no eval)."""
    value = parse_js_assignment(text, re.escape(psym) + "hfq", "sina hfq")
    data = value.get("data") if isinstance(value, dict) else None
    if not isinstance(data, list):
        raise ProviderError("sina hfq: no 'data' array.")
    out = {}
    for r in data:
        if not (isinstance(r, dict) and _DATE.match(str(r.get("d", "")))):
            raise ProviderError(f"sina hfq: unexpected row {r!r}")
        out[str(r["d"])[:10]] = float(r["f"])
    return out


class SinaProvider(DataProvider):
    """Corporate-action events (no bars). Used by ``tencent`` for the platform's own adjustment."""

    code = "sina"
    name = "Sina Finance (portal) - China corporate actions"

    def __init__(self, client: PortalClient | None = None):
        self._client = client
        self._caps = ProviderCapabilities(
            corporate_actions=CorporateActionsCapability(supported=True,
                                                         actions_supported=("bonus", "capitalisation", "cash_dividends",
                                                                            "rights")),
            rate_limit_per_minute=15,
            notes="Mainland A/B-share events per 10 shares (bonus, capitalisation, pre-tax cash, rights) for the "
                  "platform's own ex-right adjustment; Sina's backward factor used only as a quality check. "
                  "EXPLORATORY (accepted_risk_internal, decision 2026-10-11). No bars (obfuscated payload refused).")

    @property
    def client(self) -> PortalClient:
        if self._client is None:
            self._client = PortalClient(self.code)
        return self._client

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def fetch_event_rows(self, provider_symbol: str) -> tuple[list[ExRightEvent], dict]:
        """(events ONE PER TABLE ROW, lineage) of a listing (``sh600000`` / ``sz000001``): the rows as published
        (``parse_bonus_rows``); ``lineage["events"]`` counts the events after ``merge_same_day`` (as
        ``fetch_events``)."""
        code, venue = split_portal_symbol(provider_symbol)
        check_equity_code(code, venue)
        resp = self.client.get(BONUS_URL.format(code=code))
        try:
            html = resp.content.decode("gbk")
        except UnicodeDecodeError as exc:
            raise ProviderError(f"sina: corporate-action page of {code} is not GBK text ({exc}).") from None
        rows, report = parse_bonus_rows(html, code)
        return rows, {**resp.lineage(), "parse": report, "events": len(merge_same_day(rows)), "rows": len(rows)}

    def fetch_events(self, provider_symbol: str) -> tuple[list[ExRightEvent], dict]:
        """(events, lineage) of a listing (``sh600000`` / ``sz000001``), rows of one ex-date merged
        (``merge_same_day``): the input of the own ex-right adjustment."""
        rows, lineage = self.fetch_event_rows(provider_symbol)
        return merge_same_day(rows), lineage

    def fetch_corporate_actions(self, provider_symbol: str, start: date | None = None, end: date | None = None):
        """``DataProvider.fetch_corporate_actions`` (B3.6): Sina's implemented rows as normalized ledger records
        (``corporate_actions.sina_records``: bonus / capitalisation as ``bonus_issue``, pre-tax cash per OLD share as
        ``cash_dividend``, rights as ``rights_issue``; announcement date = 公告日期, knowledge basis ``announcement``),
        filtered on the ex-date. Sina publishes the WHOLE table, so the batch is authoritative over [start, end]."""
        from lmf_quant.data.corporate_actions import CorporateActionBatch, sina_records

        psym = provider_symbol.lower()
        code, venue = split_portal_symbol(psym)
        rows, lineage = self.fetch_event_rows(psym)
        records = [r for r in sina_records(rows, psym, listing_currency(code, venue))
                   if (start is None or r.ex_date is None or r.ex_date >= start)
                   and (end is None or r.ex_date is None or r.ex_date <= end)]
        return CorporateActionBatch(provider=self.code, provider_symbol=psym, origin="dataset", window=(start, end),
                                    records=records, lineage={"provider": self.code, **lineage})

    def fetch_reference_factor(self, provider_symbol: str) -> tuple[dict[str, float], dict]:
        psym = provider_symbol.lower()
        split_portal_symbol(psym)
        resp = self.client.get(FACTOR_URL.format(psym=psym))
        try:
            text = resp.content.decode("utf-8")
        except UnicodeDecodeError:
            text = resp.content.decode("gbk")
        return parse_factor_js(text, psym), resp.lineage()


def events_in_currency(events: list[ExRightEvent], currency: str) -> tuple[list[ExRightEvent], list[dict]]:
    """Cash and rights-price amounts are applied only for CNY listings (B shares: the currency of Sina's amounts is
    NOT VERIFIED): (events kept, amounts dropped as DATA NOT AVAILABLE). Bonus ratios are currency-free and kept."""
    if currency == "CNY":
        return events, []
    kept, dropped = [], []
    for e in events:
        if e.cash or e.rights:
            dropped.append({"ex_date": e.ex_date.date().isoformat(), "cash": e.cash, "rights": e.rights,
                            "rights_price": e.rights_price,
                            "why": f"{currency} listing: currency of Sina's cash / rights-price amount NOT VERIFIED - "
                                   "not applied (DATA NOT AVAILABLE)"})
        if e.bonus:
            kept.append(ExRightEvent(ex_date=e.ex_date, bonus=e.bonus, record_date=e.record_date,
                                     announced=e.announced, kind="dividend"))
    return kept, dropped
