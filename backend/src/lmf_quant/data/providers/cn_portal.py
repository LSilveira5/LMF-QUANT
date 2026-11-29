"""Shared HTTP client and safe parsers for the China web sources (B3.5.4, decision 2026-10-11).

Used by ``tencent`` (raw daily bars), ``sina`` (corporate actions + adjustment factor) and ``sse_reference`` (official
SSE listed / delisted lists). AKShare is NOT a dependency (it ``eval()``s Sina responses and transforms data
silently); these are thin clients written for the few endpoints adopted.

Access rules (decision 2026-10-11, same terms as the 2026-10-09 Yahoo policy):

* serial: ONE request at a time across every CN host, at least ``Settings.cn_portal_min_interval_seconds`` (4 s,
  floor enforced by the settings validator) apart - in the process (``SerialThrottle``, start to start) AND across
  processes (API, workers, CLI: ``PgAdvisoryThrottle`` holds the Postgres advisory lock ``CN_LOCK_KEY`` during each
  request and for the minimum interval after it, so another process can start only after that). Without a reachable
  database (unit tests, an offline CLI) it falls back to the in-process lock, logged once;
* an HONEST User-Agent naming the academic project (``Settings.cn_portal_user_agent``) - never a browser string;
* a refusal or block (HTTP 403 / 418 / 429 / 451 / 456 / 5xx, connection closed or reset, host unreachable) STOPS
  the operation with ``ProviderError``: no retry, no header / route / address-family change;
* every response is recorded for the lineage: URL (with its query), SHA-256 of the body, size and retrieval instant.

Parsers never execute remote text: JavaScript assignments are decoded with ``json.JSONDecoder.raw_decode`` (one JSON
value, the rest may only be whitespace, ``;`` or ``/* comments */``) and HTML tables with ``html.parser``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from html.parser import HTMLParser
from urllib.parse import urlencode

import httpx

from lmf_quant.config import get_settings
from lmf_quant.core.errors import ProviderError

log = logging.getLogger(__name__)

# HTTP statuses read as a refusal / block: the operation stops (never retried)
REFUSAL_STATUSES = frozenset({401, 403, 418, 429, 451, 456})


class SerialThrottle:
    """At most one request at a time, consecutive requests at least ``min_interval`` seconds apart (start to start).
    ``clock`` / ``sleep`` are injectable for tests."""

    def __init__(self, min_interval: float, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.min_interval = float(min_interval)
        self._clock, self._sleep = clock, sleep
        self._lock = threading.Lock()
        self._last: float | None = None

    def __enter__(self):
        self._lock.acquire()
        if self._last is not None:
            wait = self.min_interval - (self._clock() - self._last)
            if wait > 0:
                self._sleep(wait)
        self._last = self._clock()
        return self

    def __exit__(self, *exc):
        self._lock.release()
        return False


CN_LOCK_KEY = 0x4C4D46434E   # 'LMFCN': the Postgres advisory-lock key shared by every process using a CN source


class PgAdvisoryThrottle:
    """Cross-process serialization: ``pg_advisory_lock(CN_LOCK_KEY)`` is taken before a request and released
    ``min_interval`` seconds AFTER it ends, so no two processes request within the interval (end of one -> start of the
    next); the in-process ``SerialThrottle`` keeps the start-to-start rule inside one process. A database error when
    taking the lock falls back to the in-process lock only (logged once) - never to no lock."""

    def __init__(self, min_interval: float, engine_factory: Callable | None = None,
                 local: SerialThrottle | None = None, sleep: Callable[[float], None] = time.sleep,
                 key: int = CN_LOCK_KEY, label: str = "CN"):
        self.min_interval = float(min_interval)
        self.key, self.label = int(key), label      # advisory-lock key (one queue per source family)
        self.local = local or SerialThrottle(min_interval)
        self._engine_factory = engine_factory
        self._engine = None
        self._sleep = sleep
        self._conn = None
        self.fallback_logged = False

    def _engine_or_none(self):
        if self._engine is None:
            try:
                if self._engine_factory is None:
                    from lmf_quant.database.session import get_engine
                    self._engine_factory = get_engine
                self._engine = self._engine_factory()
            except Exception as exc:  # noqa: BLE001 - no database configured: in-process lock only
                self._note_fallback(exc)
        return self._engine

    def _note_fallback(self, exc: Exception) -> None:
        if not self.fallback_logged:
            log.warning(f"{self.label} throttle: database lock unavailable, in-process lock only",
                        extra={"error": repr(exc)})
            self.fallback_logged = True

    def __enter__(self):
        self.local.__enter__()
        engine = self._engine_or_none()
        if engine is not None:
            from sqlalchemy import text

            try:
                # AUTOCOMMIT (B4.1.0b corrective round, audit LOW-C): the session-level lock needs no transaction, so this
                # connection is never idle in transaction during the provider request and the interval sleep
                conn = engine.connect().execution_options(isolation_level="AUTOCOMMIT")
                conn.execute(text("SELECT pg_advisory_lock(:k)"), {"k": self.key})
                self._conn = conn
            except Exception as exc:  # noqa: BLE001 - database down: in-process lock only (logged)
                self._note_fallback(exc)
                self._conn = None
        return self

    def __exit__(self, *exc):
        try:
            conn, self._conn = self._conn, None
            if conn is not None:
                from sqlalchemy import text

                try:
                    self._sleep(self.min_interval)         # hold the lock: the next process waits the interval
                    conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": self.key})
                finally:
                    conn.close()
        finally:
            self.local.__exit__(*exc)
        return False


_SHARED: dict[str, object] = {}
_SHARED_LOCK = threading.Lock()


def shared_throttle() -> PgAdvisoryThrottle:
    """The throttle of every CN web source (one queue for all hosts, in the process and across processes)."""
    with _SHARED_LOCK:
        if "cn" not in _SHARED:
            _SHARED["cn"] = PgAdvisoryThrottle(get_settings().cn_portal_min_interval_seconds)
        return _SHARED["cn"]


@dataclass(frozen=True)
class PortalResponse:
    url: str
    content: bytes
    status: int
    retrieved_at: str
    sha256: str

    def lineage(self) -> dict:
        return {"url": self.url, "sha256": self.sha256, "bytes": len(self.content), "retrieved_at": self.retrieved_at}


class PortalClient:
    """GET with the CN access rules. ``transport`` (an ``httpx`` transport) is injectable for tests."""

    def __init__(self, source: str, throttle: SerialThrottle | PgAdvisoryThrottle | None = None,
                 timeout: float | None = None,
                 user_agent: str | None = None, transport: httpx.BaseTransport | None = None):
        s = get_settings()
        self.source = source
        self.throttle = throttle or shared_throttle()
        self.user_agent = (user_agent or s.cn_portal_user_agent).strip()
        if not self.user_agent:
            raise ProviderError(f"{source}: an honest User-Agent is required (cn_portal_user_agent is empty).")
        self._timeout = timeout or s.http_timeout_seconds
        self._transport = transport

    def get(self, url: str, params: dict | None = None, headers: dict | None = None) -> PortalResponse:
        full = f"{url}?{urlencode(params)}" if params else url
        hdrs = {"User-Agent": self.user_agent, **(headers or {})}
        with self.throttle:
            try:
                with httpx.Client(timeout=self._timeout, transport=self._transport, follow_redirects=False) as c:
                    resp = c.get(full, headers=hdrs)
            except httpx.HTTPError as exc:
                raise ProviderError(f"{self.source}: request refused or failed ({type(exc).__name__}: {exc}) for "
                                    f"{full}. Stopped - not retried, no header or route change (CN access rules, "
                                    "decision 2026-10-11).") from exc
        if resp.status_code in REFUSAL_STATUSES or resp.status_code >= 500:
            raise ProviderError(f"{self.source}: HTTP {resp.status_code} (refusal/block) for {full}. Stopped - not "
                                "retried, no header or route change (CN access rules, decision 2026-10-11).")
        if resp.status_code != 200:
            raise ProviderError(f"{self.source}: HTTP {resp.status_code} for {full}.")
        body = resp.content
        return PortalResponse(url=full, content=body, status=resp.status_code,
                              retrieved_at=datetime.now(UTC).isoformat(timespec="seconds"),
                              sha256=hashlib.sha256(body).hexdigest())


# --- safe parsers -------------------------------------------------------------------------------------------------

def _reject_constant(name: str):
    raise json.JSONDecodeError(f"non-finite constant {name} is not a value", name, 0)


_TRAILER = re.compile(r"\s*;?\s*(/\*.*?\*/\s*)*;?\s*", re.DOTALL)


def parse_js_assignment(text: str, var_pattern: str, source: str) -> object:
    """``var NAME = {json} ;  /* comment */`` -> the JSON value, NAME matching ``var_pattern`` (a regex, full match).
    Nothing is executed: the value must be strict JSON and only whitespace, ``;`` or comments may follow it."""
    m = re.match(r"\s*(?:var\s+)?([A-Za-z_$][\w$]*)\s*=\s*", text)
    if m is None or re.fullmatch(var_pattern, m.group(1)) is None:
        raise ProviderError(f"{source}: unexpected payload (no assignment to {var_pattern!r}): {text[:120]!r}")
    try:
        value, end = json.JSONDecoder(parse_constant=_reject_constant).raw_decode(text, m.end())
    except json.JSONDecodeError as exc:
        raise ProviderError(f"{source}: payload is not strict JSON ({exc.msg} at {exc.pos}).") from None
    rest = _TRAILER.fullmatch(text, end)
    if rest is None:
        raise ProviderError(f"{source}: unexpected content after the JSON value: {text[end:end + 80]!r}")
    return value


class _TableParser(HTMLParser):
    """Rows of the ``<tbody>`` of the table with a given id: list of rows, each a list of cell texts."""

    def __init__(self, table_id: str):
        super().__init__(convert_charrefs=True)
        self.table_id = table_id
        self.depth = 0            # nesting of <table> inside the wanted table (0 = outside)
        self.in_body = False
        self.rows: list[list[str]] = []
        self.found = False
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            if self.depth:
                self.depth += 1
            elif dict(attrs).get("id") == self.table_id:
                self.depth, self.found = 1, True
        elif self.depth == 1:
            if tag == "tbody":
                self.in_body = True
            elif tag == "tr" and self.in_body:
                self._row = []
            elif tag == "td" and self._row is not None:
                self._cell = []

    def handle_endtag(self, tag):
        if tag == "table" and self.depth:
            self.depth -= 1
        elif self.depth == 1:
            if tag == "td" and self._cell is not None and self._row is not None:
                self._row.append(" ".join("".join(self._cell).split()))
                self._cell = None
            elif tag == "tr" and self._row is not None:
                self.rows.append(self._row)
                self._row = None
            elif tag == "tbody":
                self.in_body = False

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def html_table_rows(html: str, table_id: str, source: str) -> list[list[str]]:
    """Body rows of ``<table id=table_id>``; a missing table is an unexpected payload (ProviderError)."""
    p = _TableParser(table_id)
    p.feed(html)
    p.close()
    if not p.found:
        raise ProviderError(f"{source}: table '{table_id}' not found in the page (layout changed?).")
    return p.rows


# --- codes ------------------------------------------------------------------------------------------------------------

VENUE_PREFIX = {"XSHG": "sh", "XSHE": "sz"}
PREFIX_VENUE = {v: k for k, v in VENUE_PREFIX.items()}
_CODE = re.compile(r"^\d{6}$")


def portal_symbol(symbol: str, exchange: str | None = None) -> str:
    """'600000' + XSHG -> 'sh600000'; '600000:XSHG' -> 'sh600000'; 'sh600000' unchanged. A bare code needs its
    venue: mainland codes are unique only WITHIN an exchange (000001 is the SSE Composite on XSHG and Ping An Bank
    on XSHE), so it is never guessed from the code's prefix."""
    s = symbol.strip()
    low = s.lower()
    if len(low) == 8 and low[:2] in PREFIX_VENUE and _CODE.match(low[2:]):
        return low
    code, _, mic = s.upper().partition(":")
    mic = mic or (exchange or "").strip().upper()
    if not _CODE.match(code):
        raise ProviderError(f"'{symbol}': a mainland code is 6 digits (e.g. 600000:XSHG or sh600000).")
    if mic not in VENUE_PREFIX:
        raise ProviderError(f"'{symbol}': the venue (XSHG or XSHE) is required - a 6-digit code is unique only within "
                            "one exchange; give TICKER:MIC (600000:XSHG) or the exchange.")
    return VENUE_PREFIX[mic] + code


def split_portal_symbol(psym: str) -> tuple[str, str]:
    """'sh600000' -> ('600000', 'XSHG')."""
    low = psym.strip().lower()
    if len(low) != 8 or low[:2] not in PREFIX_VENUE or not _CODE.match(low[2:]):
        raise ProviderError(f"'{psym}' is not a portal symbol (sh/sz + 6 digits).")
    return low[2:], PREFIX_VENUE[low[:2]]


def listing_currency(code: str, venue: str) -> str:
    """Trading currency by share class (gate 2.3, Yahoo probe 2026-10-09): SSE B shares (900xxx) USD, SZSE B shares
    (200xxx) HKD, A shares CNY."""
    if venue == "XSHG" and code.startswith("900"):
        return "USD"
    if venue == "XSHE" and code.startswith("200"):
        return "HKD"
    return "CNY"
