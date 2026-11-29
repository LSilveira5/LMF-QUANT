"""Shanghai Stock Exchange - OFFICIAL lists of listed and delisted companies (reference data, no prices).

Source: ``query.sse.com.cn/commonQuery.do`` with ``sqlId=COMMON_SSE_CP_GPJCTPZ_GPLB_GP_L`` (the query behind the
stock lists of www.sse.com.cn). The client sends ``Referer: https://www.sse.com.cn/`` - the header the SSE site itself
sends from the browser; KEPT by explicit project decision (2026-10-11, audit M5). It is not used to get
around a refusal: if the SSE refuses, the client stops (ProviderError, no retry, no header change).
``COMPANY_STATUS=3`` = delisted companies, ``2,4,5,7,8`` = listed (the status codes are SSE's; their individual
meaning is NOT VERIFIED and each row's ``STATE_CODE`` is kept as published). ``STOCK_TYPE`` 1 = main-board A share,
2 = B share, 8 = STAR Market.

Observed 2026-10-11: delisted 159 rows (= server ``total``), listed 2,361. Fields: ``A_STOCK_CODE``, ``B_STOCK_CODE``,
``COMPANY_CODE``, ``COMPANY_ABBR``, ``COMPANY_ABBR_EN``, ``FULL_NAME``, ``LIST_DATE``, ``DELIST_DATE`` (YYYYMMDD or
'-'), ``STOCK_TYPE``, ``LIST_BOARD``, ``STATE_CODE``... A company with A and B shares appears once per share class,
each with its own ``LIST_DATE``. No ISIN, no delisting reason. ``DELIST_DATE`` is the DELISTING date (AKShare
mislabels it 暂停上市日期, "suspension date"); the last trade can be earlier (600005: last Tencent bar 2017-01-23,
delisted 2017-02-14 - suspension before delisting, NOT VERIFIED).

Terms (SSE legal statement, read 2026-10-09): institutions may browse and download for non-commercial purposes; use
"for sale to others for profit" needs written permission. PARTIAL: whether automated retrieval into a shared
20-40-user database is covered is NOT VERIFIED - written confirmation pending.
Status ``academic_use_assumed`` (data/licensing.py). Exploratory reference only.

Paging: ``pageHelp.pageNo`` = ``beginPage`` = ``endPage`` = n, 500 rows per page; the answer is accepted only when
the rows of every page add up to the server's ``total`` with no duplicate (share code, type) - otherwise
ProviderError (a list is never half-read).
"""

from __future__ import annotations

import json
import math
from datetime import date

import pandas as pd

from lmf_quant.core.errors import ProviderError
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities
from lmf_quant.data.providers.cn_portal import PortalClient, listing_currency

URL = "https://query.sse.com.cn/commonQuery.do"
SQL_ID = "COMMON_SSE_CP_GPJCTPZ_GPLB_GP_L"
HEADERS = {"Referer": "https://www.sse.com.cn/"}
STATUS = {"delisted": "3", "listed": "2,4,5,7,8"}
STOCK_TYPES = "1,2,8"
BOARD = {"1": "main_a", "2": "b_share", "8": "star"}
PAGE_SIZE = 500
COLUMNS = ["code", "venue", "share_class", "board", "company_code", "name", "name_en", "full_name", "list_date",
           "delist_date", "state_code", "currency", "list_status"]


def _date(v) -> date | None:
    v = str(v or "").strip()
    if len(v) == 8 and v.isdigit():
        return date(int(v[:4]), int(v[4:6]), int(v[6:]))
    return None


def rows_to_frame(rows: list[dict], list_status: str) -> pd.DataFrame:
    """Server rows -> one row per LISTING (share class): ``code`` is the A code for types 1/8, the B code for 2."""
    out = []
    for r in rows:
        st = str(r.get("STOCK_TYPE", "")).strip()
        if st not in BOARD:
            raise ProviderError(f"sse_reference: unknown STOCK_TYPE {st!r} in {r.get('COMPANY_CODE')}")
        code = str(r.get("B_STOCK_CODE" if st == "2" else "A_STOCK_CODE", "")).strip()
        if len(code) != 6 or not code.isdigit():
            raise ProviderError(f"sse_reference: no share code for type {st} in row {r.get('COMPANY_CODE')}")
        listed = _date(r.get("LIST_DATE"))
        delisted = _date(r.get("DELIST_DATE"))
        if list_status == "delisted" and delisted is None:
            raise ProviderError(f"sse_reference: delisted row {code} without DELIST_DATE")
        if listed and delisted and delisted < listed:
            raise ProviderError(f"sse_reference: {code} delisted ({delisted}) before listing ({listed})")
        out.append({"code": code, "venue": "XSHG", "share_class": "B" if st == "2" else "A", "board": BOARD[st],
                    "company_code": str(r.get("COMPANY_CODE", "")).strip(), "name": r.get("COMPANY_ABBR"),
                    "name_en": r.get("COMPANY_ABBR_EN"), "full_name": r.get("FULL_NAME"), "list_date": listed,
                    "delist_date": delisted, "state_code": str(r.get("STATE_CODE", "")).strip(),
                    "currency": listing_currency(code, "XSHG"), "list_status": list_status})
    return pd.DataFrame(out, columns=COLUMNS)


class SSEReferenceProvider(DataProvider):
    code = "sse_reference"
    name = "Shanghai Stock Exchange - official listed / delisted company lists"

    def __init__(self, client: PortalClient | None = None):
        self._client = client
        # reference lists only: no bar / series / identifier-mapping capability is declared (``fetch_list``)
        self._caps = ProviderCapabilities(
            rate_limit_per_minute=15,
            notes="SSE official lists (code, name, share class/board, listing and DELISTING dates); reference only, "
                  "no prices, no ISIN. Terms PARTIAL (institutional non-commercial download allowed; automated "
                  "storage pending written confirmation R-CN1). Serial requests >= 4 s, honest User-Agent.")

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    @property
    def client(self) -> PortalClient:
        if self._client is None:
            self._client = PortalClient(self.code)
        return self._client

    def _page(self, status: str, page: int) -> tuple[dict, dict]:
        params = {"sqlId": SQL_ID, "isPagination": "true", "STOCK_CODE": "", "CSRC_CODE": "", "REG_PROVINCE": "",
                  "STOCK_TYPE": STOCK_TYPES, "COMPANY_STATUS": STATUS[status], "type": "inParams",
                  "pageHelp.cacheSize": "1", "pageHelp.beginPage": str(page), "pageHelp.pageSize": str(PAGE_SIZE),
                  "pageHelp.pageNo": str(page), "pageHelp.endPage": str(page)}
        resp = self.client.get(URL, params, HEADERS)
        try:
            body = json.loads(resp.content.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderError(f"sse_reference: answer is not JSON ({exc}).") from None
        ph = body.get("pageHelp") if isinstance(body, dict) else None
        if not isinstance(ph, dict) or not isinstance(ph.get("data"), list) or "total" not in ph:
            raise ProviderError("sse_reference: unexpected answer (no pageHelp.data / total).")
        return ph, resp.lineage()

    def fetch_list(self, status: str) -> pd.DataFrame:
        """``status``: ``listed`` or ``delisted``. Frame with ``COLUMNS``; ``attrs['provider_lineage']`` lists every
        page (URL, SHA-256)."""
        if status not in STATUS:
            raise ProviderError(f"sse_reference: status must be one of {sorted(STATUS)}")
        ph, lin = self._page(status, 1)
        total = int(ph["total"])
        rows, lineage = list(ph["data"]), [lin]
        for page in range(2, math.ceil(total / PAGE_SIZE) + 1):
            ph, lin = self._page(status, page)
            rows += ph["data"]
            lineage.append(lin)
        df = rows_to_frame(rows, status)
        if len(df) != total or df.duplicated(["code", "share_class"]).any():
            raise ProviderError(f"sse_reference: {status} list inconsistent - {len(df)} rows for server total {total} "
                                f"({int(df.duplicated(['code', 'share_class']).sum())} duplicates); not used.")
        df = df.sort_values(["code", "list_date"]).reset_index(drop=True)
        df.attrs["provider_lineage"] = {"provider": self.code, "dataset": f"sse_{status}_companies",
                                        "pages": lineage, "total": total}
        return df

    def fetch_all(self) -> pd.DataFrame:
        """Listed + delisted listings. A code present in both lists (reused code) raises: never resolved silently."""
        listed, delisted = self.fetch_list("listed"), self.fetch_list("delisted")
        both = set(listed["code"]) & set(delisted["code"])
        if both:
            raise ProviderError(f"sse_reference: code(s) in both the listed and the delisted list: {sorted(both)[:10]}"
                                " (reused code?) - resolve by hand; nothing registered.")
        out = pd.concat([listed, delisted], ignore_index=True).sort_values("code").reset_index(drop=True)
        out.attrs["provider_lineage"] = {"provider": self.code, "lists": [listed.attrs["provider_lineage"],
                                                                          delisted.attrs["provider_lineage"]]}
        return out
