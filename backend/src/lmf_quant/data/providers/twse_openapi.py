"""Taiwan Stock Exchange (TWSE) OpenAPI - OFFICIAL reference data and a forward, raw daily archive (B3.5.6).

Source: ``https://openapi.twse.com.tw/v1`` (Swagger 2.0, no account, no key). Terms: Open Government Data License,
version 1.0 (https://data.gov.tw/license): any purpose, sublicensing allowed, ATTRIBUTION is the single obligation
(failure to attribute voids the licence). Both datasets used here carry ``license: "1"`` in data.gov.tw's public
metadata (11549 STOCK_DAY_ALL, 18419 t187ap03_L, read 2026-10-16). Status ``permitted`` (data/licensing.py); bars are
tier ``standard`` (decision of the Architect, B3.5.6).

HARD RULES
----------
* ONLY ``openapi.twse.com.tw``. NEVER ``www.twse.com.tw`` (its ``/rwd`` report endpoints: the site terms forbid
  automated download "unless by a means that Taiwan Stock Exchange has agreed to" - R-TW1 pending) and never
  ``isin.twse.com.tw`` (host terms NOT VERIFIED). ``assert_openapi_url`` enforces it for every request.
* serial requests at least ``Settings.twse_min_interval_seconds`` (1 s) apart, in the process and across processes
  (Postgres advisory lock), an HONEST User-Agent naming its operator and contact, and STOP at any refusal: no retry, no
  header or route change.
* responses are parsed STRICTLY (exact field set of the daily file; required fields of the company master; every
  number a plain decimal string; every date one of the three formats the API mixes). An error object, an HTML page, an
  empty array, a collapsed row count or a Last-Modified that goes backwards is an error - never an empty frame.

Capabilities declared (exactly what the OpenAPI offers - nothing else):

* ``InstrumentReference``: the CURRENT list of TWSE-listed companies (``/opendata/t187ap03_L``: code, names, industry
  code, listing date). NO ISIN (the field does not exist in this dataset), no delisted names, no history.
* ``MarketData``: raw daily bars of the LATEST trading day only (``/exchangeReport/STOCK_DAY_ALL`` takes no date
  parameter; 0 query parameters on all 143 paths). It cannot backfill: the archive starts on the first run
  (``data/twse_archive.py``). Prices are RAW (a 1:4 split is a step: 0050 181.30 -> 47.57 in 2025) - never
  adjusted, never spliced with another provider's basis.

Date formats (mixed inside this one API): ROC 7 digits ``1151014`` (STOCK_DAY_ALL ``Date``, ``出表日期``), ROC with
slashes ``115/09/01`` (delisting list), AD 8 digits ``19620209`` (``上市日期``). ROC year + 1911.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

import httpx
import pandas as pd

from lmf_quant.config import get_settings
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.providers.base import (
    AssetInfo,
    DataProvider,
    InstrumentReference,
    InstrumentReferenceCapability,
    MarketDataCapability,
    ProviderCapabilities,
)
from lmf_quant.data.providers.cn_portal import PgAdvisoryThrottle, SerialThrottle
from lmf_quant.data.schema import BAR_COLUMNS, empty_bars

log = logging.getLogger(__name__)

HOST = "openapi.twse.com.tw"
BASE = f"https://{HOST}/v1"
DAILY_PATH = "/exchangeReport/STOCK_DAY_ALL"
COMPANIES_PATH = "/opendata/t187ap03_L"
ALLOWED_PREFIXES = ("/exchangeReport/", "/opendata/", "/holidaySchedule/", "/company/")
LICENSE_URL = "https://data.gov.tw/license"
TW_LOCK_KEY = 0x4C4D46545753   # 'LMFTWS': the Postgres advisory-lock key shared by every process calling the TWSE OpenAPI

# Attribution exhibit of the OGDL v1.0 (provider [year] dataset - this open data is released under the OGDL): carried by
# every artefact derived from these datasets (the archive manifest, the listing metadata, the lineage).
DATASET_TITLES = {"STOCK_DAY_ALL": "上市個股日成交資訊 (TWSE listed-stock daily trading)",
                  "t187ap03_L": "上市公司基本資料 (TWSE listed-company basic data)"}


def attribution(dataset: str, year: int | None = None) -> str:
    year = year or datetime.now(UTC).year
    return (f"Taiwan Stock Exchange (臺灣證券交易所) [{year}] OpenAPI dataset {dataset}: "
            f"{DATASET_TITLES.get(dataset, dataset)} - this open data is released under the Open Government Data "
            f"License, version 1.0 ({LICENSE_URL}).")


class TwseError(ProviderError):
    """Base of every error of this source. ``kind`` drives the per-capability fallback policy (``data/tw_policy.py``)."""

    kind = "error"


class TwseTransientError(TwseError):
    """The service is down, unreachable, rate-limited (429) or answered 5xx: the ONLY failures for which an explicit
    Yahoo fallback is ever allowed (and only where the capability policy says so)."""

    kind = "transient"


class TwseRefusal(TwseError):
    """Access or licence change: 401 / 403 / 418 / 451, a Cloudflare page, a forbidden host. STOP; never a fallback."""

    kind = "refusal"


class TwseSchemaError(TwseError):
    """The payload is not what the Swagger documents (renamed / missing / extra field, not JSON, not an array, a value
    that is not a plain number or a date of a known format). Never a fallback."""

    kind = "schema"


class TwseIntegrityError(TwseError):
    """Suspicious content: an empty array, a collapsed row count, a Last-Modified that goes backwards, several trading
    dates in one file, duplicate codes. Never a fallback."""

    kind = "integrity"


class TwseIdentityError(TwseError):
    """The instrument asked for is not the one served (unknown or ambiguous code, bad code shape). Never a fallback."""

    kind = "identity"


# --- dates ----------------------------------------------------------------------------------------------------------

_ROC7 = re.compile(r"^(\d{3})(\d{2})(\d{2})$")
_ROC_SLASH = re.compile(r"^(\d{2,3})/(\d{2})/(\d{2})$")
_AD8 = re.compile(r"^(\d{4})(\d{2})(\d{2})$")


def parse_twse_date(text: str, what: str = "date") -> date:
    """One of the three formats the API mixes -> a real date, else ``TwseSchemaError`` (never guessed).

    * ROC compact, 3-digit year + MMDD (``1151014`` = 2026-10-14; ``0991231`` = 2010-12-31),
    * ROC with slashes, 2-3 digit year (``115/09/01``, ``090/01/20`` = 2001-01-20),
    * AD compact (``19620209``).
    A 6-digit compact date (``991231``) and anything else is ambiguous and refused. The ROC year + 1911."""
    t = str(text).strip()
    m = _ROC7.match(t)
    roc = True
    if m is None:
        m = _ROC_SLASH.match(t)
    if m is None:
        m, roc = _AD8.match(t), False
    if m is None:
        raise TwseSchemaError(f"twse_openapi: {what} {text!r} is not a known date format (ROC 1151014, ROC 115/09/01 "
                              "or AD 19620209).")
    y, mo, d = (int(g) for g in m.groups())
    if roc:
        if y < 1:
            raise TwseSchemaError(f"twse_openapi: {what} {text!r}: ROC year 0 does not exist.")
        y += 1911
    try:
        return date(y, mo, d)
    except ValueError:
        raise TwseSchemaError(f"twse_openapi: {what} {text!r} is not a real calendar date.") from None


# --- HTTP -----------------------------------------------------------------------------------------------------------

def assert_openapi_url(url: str) -> None:
    """Only ``https://openapi.twse.com.tw/v1/<allowed prefix>...`` may be requested. ``www.twse.com.tw`` (report
    endpoints under /rwd) and ``isin.twse.com.tw`` are refused HERE, before any socket is opened."""
    p = urlsplit(url)
    if p.scheme != "https" or p.hostname != HOST or p.port not in (None, 443) or p.username or p.password:
        raise TwseRefusal(f"twse_openapi: {url!r} is not on {HOST}. Only the OpenAPI is called: the TWSE site terms "
                          "forbid automated download from www.twse.com.tw (R-TW1 pending) and the terms of "
                          "isin.twse.com.tw are NOT VERIFIED.")
    if not p.path.startswith("/v1/") or not p.path[3:].startswith(ALLOWED_PREFIXES) or p.query or p.fragment \
            or ".." in p.path:
        raise TwseRefusal(f"twse_openapi: path {p.path!r} is not an allowed OpenAPI dataset path "
                          f"({', '.join(ALLOWED_PREFIXES)}).")


@dataclass(frozen=True)
class TwseResponse:
    url: str
    content: bytes
    status: int
    retrieved_at: str
    sha256: str
    last_modified: str | None
    etag: str | None
    payload: list | None = None            # None until ``decode_payload`` (raw bytes are kept BEFORE any parse)

    def lineage(self) -> dict:
        return {"url": self.url, "sha256": self.sha256, "bytes": len(self.content), "retrieved_at": self.retrieved_at,
                "last_modified": self.last_modified, "etag": self.etag}


class TwseClient:
    """GET with the access rules of the module docstring. ``transport`` (an ``httpx`` transport) and ``throttle`` are
    injectable for tests."""

    def __init__(self, throttle: SerialThrottle | PgAdvisoryThrottle | None = None, timeout: float | None = None,
                 user_agent: str | None = None, transport: httpx.BaseTransport | None = None):
        s = get_settings()
        self.user_agent = (user_agent or s.twse_user_agent).strip()
        if not self.user_agent:
            raise TwseRefusal("twse_openapi: an honest User-Agent is required (twse_user_agent is empty).")
        self.throttle = throttle or _shared_throttle()
        self._timeout = timeout or s.http_timeout_seconds
        self._transport = transport

    def get_json(self, path: str) -> TwseResponse:
        """``get`` + ``decode_payload``: the parsed JSON array of objects."""
        return decode_payload(self.get(path))

    def get(self, path: str) -> TwseResponse:
        """The HTTP exchange only: status, content type, raw bytes, SHA-256 and headers - NOT parsed (``payload`` is
        None). The archive stores these bytes before anything is interpreted (audit rt7 M8)."""
        url = BASE + path
        assert_openapi_url(url)
        with self.throttle:
            try:
                with httpx.Client(timeout=self._timeout, transport=self._transport, follow_redirects=False) as c:
                    resp = c.get(url, headers={"User-Agent": self.user_agent, "Accept": "application/json"})
            except httpx.HTTPError as exc:
                raise TwseTransientError(f"twse_openapi: request failed ({type(exc).__name__}: {exc}) for {url}. "
                                         "Stopped - not retried.") from exc
        code = resp.status_code
        if code in (401, 403, 418, 451) or 300 <= code < 400:
            raise TwseRefusal(f"twse_openapi: HTTP {code} (refusal / block / redirect) for {url}. Stopped - not "
                              "retried, no header or route change. A refusal is an access or licence change: no "
                              "fallback to another source.")
        if code == 429 or code >= 500:
            raise TwseTransientError(f"twse_openapi: HTTP {code} for {url}. Stopped - not retried.")
        if code != 200:
            raise TwseSchemaError(f"twse_openapi: unexpected HTTP {code} for {url}.")
        body = resp.content
        ctype = resp.headers.get("content-type", "")
        if "json" not in ctype.lower():
            raise TwseRefusal(f"twse_openapi: content type {ctype!r} (not JSON) for {url}: a block or challenge page, "
                              "not data. Stopped.")
        return TwseResponse(url=url, content=body, status=code,
                            retrieved_at=datetime.now(UTC).isoformat(timespec="seconds"),
                            sha256=hashlib.sha256(body).hexdigest(), last_modified=resp.headers.get("last-modified"),
                            etag=resp.headers.get("etag"))


def decode_payload(resp: TwseResponse) -> TwseResponse:
    """``resp`` with its body parsed as strict JSON: an array of objects, else ``TwseSchemaError``."""
    try:
        payload = json.loads(resp.content.decode("utf-8-sig"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TwseSchemaError(f"twse_openapi: answer is not strict JSON ({exc}) for {resp.url}.") from None
    if not isinstance(payload, list) or not all(isinstance(r, dict) for r in payload):
        raise TwseSchemaError(f"twse_openapi: answer for {resp.url} is not an array of objects (an error object?): "
                              f"{str(payload)[:160]!r}")
    return replace(resp, payload=payload)


def _reject_constant(name: str):
    raise json.JSONDecodeError(f"non-finite constant {name} is not a value", name, 0)


_UNSET = object()
_SHARED: dict[str, PgAdvisoryThrottle] = {}
_SHARED_LOCK = threading.Lock()


def _shared_throttle() -> PgAdvisoryThrottle:
    with _SHARED_LOCK:
        if "tw" not in _SHARED:
            _SHARED["tw"] = PgAdvisoryThrottle(get_settings().twse_min_interval_seconds, key=TW_LOCK_KEY, label="TWSE")
        return _SHARED["tw"]


def http_date(text: str | None) -> datetime | None:
    if not text:
        return None
    try:
        return parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None


# --- daily file -----------------------------------------------------------------------------------------------------

DAILY_FIELDS = ("Date", "Code", "Name", "TradeVolume", "TradeValue", "OpeningPrice", "HighestPrice", "LowestPrice",
                "ClosingPrice", "Change", "Transaction")
_PRICE_FIELDS = ("OpeningPrice", "HighestPrice", "LowestPrice", "ClosingPrice")
_DEC = re.compile(r"^\d+(\.\d+)?$")
_SIGNED = re.compile(r"^[+-]?\d+(\.\d+)?$")
_INT = re.compile(r"^\d+$")
_CODE = re.compile(r"^[0-9A-Z]{4,6}$")        # alphanumeric: 2330, 0050, 00400A, 8349A - kept as text, never an integer
SNAPSHOT_COLUMNS = ["name", "open", "high", "low", "close", "volume", "value", "transactions", "change"]


@dataclass(frozen=True)
class DailySnapshot:
    """The parsed STOCK_DAY_ALL file: one trading day, RAW prices. ``bars`` is indexed by code (text) and holds only
    rows with a complete, consistent OHLC and a volume; everything else is in ``findings`` (never zero-filled)."""

    trade_date: date
    bars: pd.DataFrame
    findings: list[dict]
    row_count: int
    lineage: dict
    raw: bytes = field(default=b"", repr=False, compare=False)     # the official file exactly as received (archive)
    codes: frozenset = frozenset()                                 # every code present in the file (bar or not)

    def bar_frame(self, code: str) -> pd.DataFrame:
        """The canonical one-row bar frame of ``code`` (UTC session date), or an EMPTY frame when the code has no bar
        that day (a finding, not a zero)."""
        if code not in self.bars.index:
            return empty_bars()
        r = self.bars.loc[code]
        idx = pd.DatetimeIndex([pd.Timestamp(self.trade_date)], tz="UTC", name="ts")
        out = pd.DataFrame({"open": [r["open"]], "high": [r["high"]], "low": [r["low"]], "close": [r["close"]],
                            "adj_close": [float("nan")], "volume": [r["volume"]], "dividends": [0.0],
                            "split_ratio": [1.0]}, index=idx)[BAR_COLUMNS].astype("float64")
        out.attrs["provider_lineage"] = self.lineage
        return out


MAX_BAD_ROW_SHARE = 0.02      # lenient mode: more bad rows than this is schema drift of the whole file, not row noise


def _validate_daily_row(i: int, r: dict) -> tuple[str, date]:
    """(code, trade date) of one STOCK_DAY_ALL row, or ``TwseSchemaError`` naming what is wrong."""
    if set(r) != set(DAILY_FIELDS):
        raise TwseSchemaError(f"twse_openapi: STOCK_DAY_ALL row {i} fields differ from the documented set "
                              f"(missing {sorted(set(DAILY_FIELDS) - set(r))}, "
                              f"extra {sorted(set(r) - set(DAILY_FIELDS))}).")
    if not all(isinstance(v, str) for v in r.values()):
        raise TwseSchemaError(f"twse_openapi: STOCK_DAY_ALL row {i} has a non-string value (the API serves strings).")
    code = r["Code"].strip()
    if not _CODE.match(code):
        raise TwseSchemaError(f"twse_openapi: STOCK_DAY_ALL row {i}: code {r['Code']!r} is not 4-6 upper-case "
                              "alphanumeric characters.")
    day = parse_twse_date(r["Date"], f"STOCK_DAY_ALL Date (row {i})")
    for f in _PRICE_FIELDS:
        if r[f] != "" and not _DEC.match(r[f]):
            raise TwseSchemaError(f"twse_openapi: {code} {f}={r[f]!r} is not a plain decimal.")
    for f in ("TradeVolume", "TradeValue", "Transaction"):
        if r[f] != "" and not _INT.match(r[f]):
            raise TwseSchemaError(f"twse_openapi: {code} {f}={r[f]!r} is not a plain integer.")
    if r["Change"] != "" and not _SIGNED.match(r["Change"]):
        raise TwseSchemaError(f"twse_openapi: {code} Change={r['Change']!r} is not a signed decimal.")
    return code, day


def parse_daily(rows: list[dict], lineage: dict | None = None, lenient: bool = False) -> DailySnapshot:
    """STOCK_DAY_ALL rows -> ``DailySnapshot``. STRICT (default): every row has EXACTLY ``DAILY_FIELDS``; one trading
    date; no duplicate code; numbers are plain decimal strings - any violation raises. LENIENT (the archive, audit rt7
    M8): a row that violates a row-level rule becomes a FINDING (``row_schema`` / ``duplicate_code`` / ``other_date``)
    and the day continues; more than ``MAX_BAD_ROW_SHARE`` bad rows, no good row, or no majority date is a whole-file
    error (schema drift / integrity) and still raises."""
    if not rows:
        raise TwseIntegrityError("twse_openapi: STOCK_DAY_ALL is an empty array - suspiciously empty (a trading day "
                                 "has ~1,400 rows). Nothing stored; no fallback.")
    findings, valid = [], []
    seen: dict[str, int] = {}
    for i, r in enumerate(rows):
        try:
            code, day = _validate_daily_row(i, r)
        except TwseSchemaError as exc:
            if not lenient:
                raise
            findings.append({"code": str(r.get("Code", f"row{i}")).strip() or f"row{i}", "reason": "row_schema",
                             "detail": str(exc)[:240]})
            continue
        if code in seen:
            if not lenient:
                raise TwseIntegrityError(f"twse_openapi: STOCK_DAY_ALL lists code {code} twice.")
            findings.append({"code": code, "reason": "duplicate_code",
                             "detail": f"row {i} repeats code {code} (first seen at row {seen[code]}): the later row is ignored"})
            continue
        seen[code] = i
        valid.append((code, day, r))
    if lenient and (not valid or (len(rows) - len(valid)) > MAX_BAD_ROW_SHARE * len(rows)):
        raise TwseSchemaError(f"twse_openapi: STOCK_DAY_ALL has {len(rows) - len(valid)} unusable row(s) of {len(rows)} "
                              f"(> {MAX_BAD_ROW_SHARE:.0%}): schema drift, not row noise. First: "
                              f"{findings[0]['detail'] if findings else 'n/a'}")
    dates = {d for _, d, _ in valid}
    if len(dates) != 1:
        if not lenient:
            raise TwseIntegrityError(f"twse_openapi: STOCK_DAY_ALL carries {len(dates)} trading dates "
                                     f"({sorted(d.isoformat() for d in dates)[:3]}): one file is one day.")
        from collections import Counter

        top, n_top = Counter(d for _, d, _ in valid).most_common(1)[0]
        if len(valid) - n_top > MAX_BAD_ROW_SHARE * len(rows):
            raise TwseIntegrityError(f"twse_openapi: STOCK_DAY_ALL carries {len(dates)} trading dates with no clear "
                                     f"majority ({sorted(d.isoformat() for d in dates)[:3]}): one file is one day.")
        for c, d, _ in valid:
            if d != top:
                findings.append({"code": c, "reason": "other_date", "detail": f"row dated {d}, the file is {top}"})
        valid = [v for v in valid if v[1] == top]
        dates = {top}
    (trade_date,) = dates
    recs = [(c, r) for c, _, r in valid]
    out = []
    for code, r in recs:
        if any(r[f] == "" for f in _PRICE_FIELDS):
            findings.append({"code": code, "reason": "no_complete_ohlc", "detail": "an empty price field (suspended or "
                             "not traded that day, or an index-linked product without OHLC): no bar, never a zero"})
            continue
        o, h, lo, c = (float(r[f]) for f in _PRICE_FIELDS)
        if r["TradeVolume"] == "":
            findings.append({"code": code, "reason": "no_volume", "detail": "prices without a volume: no bar"})
            continue
        if not (0 < lo <= min(o, c) and max(o, c) <= h):
            findings.append({"code": code, "reason": "inconsistent_ohlc",
                             "detail": f"open {o}, high {h}, low {lo}, close {c}: no bar"})
            continue
        out.append({"code": code, "name": r["Name"].strip(), "open": o, "high": h, "low": lo, "close": c,
                    "volume": float(r["TradeVolume"]),
                    "value": float(r["TradeValue"]) if r["TradeValue"] != "" else float("nan"),
                    "transactions": float(r["Transaction"]) if r["Transaction"] != "" else float("nan"),
                    "change": float(r["Change"]) if r["Change"] != "" else float("nan")})
    bars = pd.DataFrame(out, columns=["code", *SNAPSHOT_COLUMNS]).set_index("code")
    lin = dict(lineage or {})
    lin.update({"provider": "twse_openapi", "dataset": "STOCK_DAY_ALL", "trade_date": trade_date.isoformat(),
                "rows": len(rows), "bars": len(bars), "findings": len(findings),
                "attribution": attribution("STOCK_DAY_ALL", trade_date.year), "licence": f"OGDL v1.0 {LICENSE_URL}"})
    return DailySnapshot(trade_date=trade_date, bars=bars, findings=findings, row_count=len(rows), lineage=lin,
                         codes=frozenset(c for c, _ in recs))


def check_snapshot_integrity(snap: DailySnapshot, previous_rows: int | None = None,
                             previous_last_modified: str | None = None, min_ratio: float = 0.9) -> None:
    """Integrity gates of a NEW file against the previous archived day (gate 9b): a row count below ``min_ratio`` of
    the previous day's, or a Last-Modified older than the previous file's, is an error (``TwseIntegrityError``)."""
    if previous_rows and snap.row_count < min_ratio * previous_rows:
        raise TwseIntegrityError(f"twse_openapi: STOCK_DAY_ALL has {snap.row_count} rows against {previous_rows} the "
                                 f"previous archived day (< {min_ratio:.0%}): suspicious collapse. Nothing stored; no "
                                 "fallback.")
    new_lm, old_lm = http_date(snap.lineage.get("last_modified")), http_date(previous_last_modified)
    if new_lm is not None and old_lm is not None and new_lm < old_lm:
        raise TwseIntegrityError(f"twse_openapi: Last-Modified {snap.lineage.get('last_modified')} is OLDER than the "
                                 f"previous file's ({previous_last_modified}): the service went backwards. Nothing stored.")


# --- company master -------------------------------------------------------------------------------------------------

COMPANY_REQUIRED = ("出表日期", "公司代號", "公司名稱", "公司簡稱", "產業別", "上市日期", "英文簡稱")
COMPANY_COLUMNS = ["code", "name_zh", "name_zh_full", "name_en", "industry_code", "listed_at", "report_date",
                   "foreign_registration", "is_depositary_receipt"]
DR_INDUSTRY = "91"      # 存託憑證 (TDR): codes of 6 digits, e.g. 910322; not a share of a Taiwanese company


def parse_companies(rows: list[dict], lineage: dict | None = None) -> pd.DataFrame:
    """t187ap03_L rows -> one row per listed company (frame with ``COMPANY_COLUMNS``). Required fields must exist
    (missing = schema drift); extra fields are tolerated and counted in the lineage. No ISIN: the dataset has none."""
    if not rows:
        raise TwseIntegrityError("twse_openapi: t187ap03_L is an empty array - suspiciously empty. Nothing registered.")
    extra: set[str] = set()
    out, seen = [], set()
    for i, r in enumerate(rows):
        missing = [f for f in COMPANY_REQUIRED if f not in r]
        if missing:
            raise TwseSchemaError(f"twse_openapi: t187ap03_L row {i} lacks {missing}: schema changed.")
        extra |= set(r) - set(COMPANY_REQUIRED)
        code = str(r["公司代號"]).strip()
        if not _CODE.match(code):
            raise TwseSchemaError(f"twse_openapi: t187ap03_L row {i}: company code {r['公司代號']!r} is not 4-6 "
                                  "upper-case alphanumeric characters.")
        if code in seen:
            raise TwseIntegrityError(f"twse_openapi: t187ap03_L lists company code {code} twice.")
        seen.add(code)
        industry = str(r["產業別"]).strip()
        if not re.fullmatch(r"\d{2}", industry):
            raise TwseSchemaError(f"twse_openapi: {code}: industry code {r['產業別']!r} is not 2 digits.")
        listed = parse_twse_date(r["上市日期"], f"上市日期 of {code}")
        if not _AD8.match(str(r["上市日期"]).strip()):
            raise TwseSchemaError(f"twse_openapi: {code}: 上市日期 {r['上市日期']!r} is not the AD 8-digit format.")
        foreign = str(r.get("外國企業註冊地國", "")).strip()
        out.append({"code": code, "name_zh": str(r["公司簡稱"]).strip(), "name_zh_full": str(r["公司名稱"]).strip(),
                    "name_en": str(r["英文簡稱"]).strip() or None, "industry_code": industry, "listed_at": listed,
                    "report_date": parse_twse_date(r["出表日期"], f"出表日期 of {code}"),
                    "foreign_registration": None if foreign in ("", "－", "-") else foreign,
                    "is_depositary_receipt": industry == DR_INDUSTRY})
    df = pd.DataFrame(out, columns=COMPANY_COLUMNS).sort_values("code").reset_index(drop=True)
    df = df.astype(object).where(df.notna(), None)          # an absent value is None (JSON-safe), never NaN
    lin = dict(lineage or {})
    lin.update({"provider": "twse_openapi", "dataset": "t187ap03_L", "rows": len(df),
                "extra_fields": len(extra), "attribution": attribution("t187ap03_L", int(df["report_date"].max().year)),
                "licence": f"OGDL v1.0 {LICENSE_URL}"})
    df.attrs["provider_lineage"] = lin
    return df


# --- provider -------------------------------------------------------------------------------------------------------

class TWSEOpenAPIProvider(DataProvider):
    code = "twse_openapi"
    name = "Taiwan Stock Exchange OpenAPI (official, OGDL v1.0)"

    snapshot_ttl_seconds = 900.0       # a cached latest-day file is re-requested after this (audit rt7 L1)

    def __init__(self, client: TwseClient | None = None, clock=time.monotonic):
        self._client = client
        self._clock = clock
        self._companies: pd.DataFrame | None = None
        self._companies_at: float | None = None
        self._snapshot: DailySnapshot | None = None
        self._snapshot_at: float | None = None
        self._last_good: tuple[int, str | None] | None = None   # (rows, Last-Modified) of the last accepted file
        self._caps = ProviderCapabilities(
            market_data=MarketDataCapability(native_frequencies={Frequency.D1: None},
                                             asset_classes=(AssetClass.EQUITY, AssetClass.ETF),
                                             supplies_adjusted_close=False, bars_include_events=False),
            instrument_reference=InstrumentReferenceCapability(supported=True, supported_identifiers=("TICKER",)),
            rate_limit_per_minute=60,
            notes="TWSE OpenAPI (Open Government Data License v1.0, attribution): current listed-company list (code, "
                  "names, industry, listing date; no ISIN, no delisted names) and RAW daily bars of the LATEST "
                  "trading day only (no date parameter: no history; the archive starts on its first run). Prices "
                  "are raw (a split is a step). Only openapi.twse.com.tw; serial requests >= 1 s; stops at any "
                  "refusal.")

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    @property
    def client(self) -> TwseClient:
        if self._client is None:
            self._client = TwseClient()
        return self._client

    # --- datasets ---
    def invalidate(self) -> None:
        """Forget the cached company list and latest-day file (the next call requests them again)."""
        self._companies = self._snapshot = self._companies_at = self._snapshot_at = None

    def _gate_state(self) -> tuple[int | None, str | None]:
        """Row count and Last-Modified of the previous accepted file for the integrity gates: this instance's last
        accepted file, else the newest archived manifest (``data/twse_archive``), else nothing."""
        if self._last_good is not None:
            return self._last_good
        try:
            from lmf_quant.data.twse_archive import archive_dir, previous_state

            prev = previous_state(archive_dir())
        except (OSError, ValueError, KeyError):
            prev = None
        return (prev["rows"], prev.get("last_modified")) if prev else (None, None)

    def fetch_snapshot(self, previous_rows=_UNSET, previous_last_modified=_UNSET) -> DailySnapshot:
        """The latest trading day (STOCK_DAY_ALL), parsed strictly and integrity-checked against the previous accepted
        file (row count not below 90%, Last-Modified not backwards): the gates also guard ``fetch_bars`` (rt7 L1)."""
        if previous_rows is _UNSET or previous_last_modified is _UNSET:
            rows, lm = self._gate_state()
            previous_rows = rows if previous_rows is _UNSET else previous_rows
            previous_last_modified = lm if previous_last_modified is _UNSET else previous_last_modified
        resp = self.client.get_json(DAILY_PATH)
        snap = replace(parse_daily(resp.payload, resp.lineage()), raw=resp.content)
        check_snapshot_integrity(snap, previous_rows, previous_last_modified)
        self._snapshot, self._snapshot_at = snap, self._clock()
        self._last_good = (snap.row_count, snap.lineage.get("last_modified"))
        return snap

    def _current_snapshot(self) -> DailySnapshot:
        if (self._snapshot is None or self._snapshot_at is None
                or self._clock() - self._snapshot_at > self.snapshot_ttl_seconds):
            return self.fetch_snapshot()
        return self._snapshot

    def fetch_companies(self) -> pd.DataFrame:
        """The current list of TWSE-listed companies (t187ap03_L); ``attrs['provider_lineage']`` has URL, SHA-256 and
        the attribution notice."""
        resp = self.client.get_json(COMPANIES_PATH)
        df = parse_companies(resp.payload, resp.lineage())
        self._companies, self._companies_at = df, self._clock()
        return df

    def _company(self, code: str) -> pd.Series:
        c = code.strip().upper()
        if not _CODE.match(c):
            raise TwseIdentityError(f"twse_openapi: {code!r} is not a TWSE code (4-6 upper-case alphanumeric "
                                    "characters, no .TW / .TWO suffix).")
        if self._companies is None or self._clock() - (self._companies_at or 0.0) > self.snapshot_ttl_seconds:
            self.fetch_companies()
        hit = self._companies[self._companies["code"] == c]
        if len(hit) != 1:
            raise TwseIdentityError(f"twse_openapi: code {c} is not in the TWSE listed-company list (ETFs, warrants and "
                                    "TPEx securities are not in this dataset).")
        return hit.iloc[0]

    # --- DataProvider ---
    def fetch_asset_info(self, provider_symbol: str) -> AssetInfo | None:
        try:
            r = self._company(provider_symbol)
        except TwseIdentityError:
            return None
        name = f"{r['name_zh']} ({r['name_en']})" if r["name_en"] else r["name_zh"]
        return AssetInfo(provider_symbol=r["code"], name=name, currency="TWD", exchange="XTAI",
                         timezone="Asia/Taipei", asset_class=AssetClass.EQUITY,
                         first_trade_date=None,        # the listing date is REFERENCE data, not a first-bar date
                         classification_source=f"twse_openapi: t187ap03_L industry code {r['industry_code']}",
                         instrument_type="STOCK")

    def fetch_bars(self, provider_symbol: str, frequency: Frequency, start: date, end: date) -> pd.DataFrame:
        """Raw bar of the LATEST trading day when it is the whole requested range; otherwise DATA NOT AVAILABLE (the
        OpenAPI has no history: it is never faked, never an empty frame that would be stored as 'covered')."""
        if frequency != Frequency.D1:
            raise DataUnavailableError("DATA NOT AVAILABLE: twse_openapi serves daily bars only.")
        snap = self._current_snapshot()
        if not (start == end == snap.trade_date):
            raise DataUnavailableError(
                f"DATA NOT AVAILABLE: twse_openapi serves only its latest trading day ({snap.trade_date}); "
                f"requested {start}..{end}. There is no historical endpoint: history before the archive's first run "
                "comes from another provider (never spliced across price bases).",
                suggestion="Use the daily archive (python -m lmf_quant.data.twse_archive) from now on.")
        code = provider_symbol.strip().upper()
        if not _CODE.match(code):
            raise TwseIdentityError(f"twse_openapi: {provider_symbol!r} is not a TWSE code (no .TW suffix).")
        if code not in snap.codes:
            # a code the official file does not list at all: NO coverage may be recorded for it (audit rt7 L3)
            raise DataUnavailableError(
                f"DATA NOT AVAILABLE: code {code} is not in the official STOCK_DAY_ALL file of {snap.trade_date} "
                "(suspended from the list, delisted, or not a TWSE security): no bar and no coverage recorded.")
        return snap.bar_frame(code)

    def fetch_instrument_reference(self, identifier_type: str, identifier_value: str, as_of: date | None = None
                                   ) -> list[InstrumentReference]:
        self.require_capability(InstrumentReferenceCapability, "fetch_instrument_reference", identifier_value)
        if identifier_type.upper() != "TICKER":
            raise TwseIdentityError("twse_openapi: only TICKER references exist (the dataset has no ISIN).")
        r = self._company(identifier_value)
        if as_of is not None and as_of < r["listed_at"]:
            return []           # not yet listed on that date: no reference (never extrapolated backwards)
        lin = self._companies.attrs.get("provider_lineage", {})
        norm = json.dumps({k: str(v) for k, v in r.to_dict().items()}, sort_keys=True, ensure_ascii=False)
        return [InstrumentReference(
            identifier_type="TICKER", identifier_value=r["code"], owner_type="listing", security_id=None,
            listing_id=None, name=r["name_zh"], classification=r["industry_code"],
            classification_source="twse_openapi t187ap03_L 產業別 (industry code as published; names not mapped)",
            valid_from=r["listed_at"], valid_to=None, source=self.code, dataset="t187ap03_L",
            retrieved_at=date.today(), raw_hash=str(lin.get("sha256", "")),
            normalized_hash=hashlib.sha256(norm.encode("utf-8")).hexdigest(),
            metadata={"name_zh_full": r["name_zh_full"], "name_en": r["name_en"], "venue": "XTAI",
                      "attribution": lin.get("attribution")})]
