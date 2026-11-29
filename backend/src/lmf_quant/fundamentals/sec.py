"""SEC EDGAR APIs (data.sec.gov): company master (submissions) and XBRL facts (companyfacts).

Verified on 2026-09-25 against sec.gov ("EDGAR Application Programming Interfaces", "Developer Resources",
"Accessing EDGAR Data") and the real responses for Apple (CIK 0000320193):

* No API key. Fair access: at most 10 requests per second per user, and a DECLARED user agent
  ("Sample Company Name AdminContact@<sample company domain>.com"). The platform requires
  ``LMF_SEC_USER_AGENT`` (no default) and spaces requests by ``LMF_SEC_MAX_REQUESTS_PER_SECOND`` (8).
* ``/submissions/CIK##########.json``: cik, name, ein, tickers, exchanges, sicDescription, category,
  fiscalYearEnd, stateOfIncorporation, formerNames and ``filings.recent`` - columnar arrays
  accessionNumber, filingDate, reportDate (may be empty), acceptanceDateTime, form, primaryDocument, ...
  for at least one year or 1,000 filings; older filings are in the pages listed in ``filings.files``
  (same columnar arrays, no wrapper).
* ``acceptanceDateTime`` ("2025-10-31T10:01:26.000Z") is UTC: the EDGAR index page of the same filing
  shows "Accepted 2025-10-31 06:01:26" (Eastern, EDT = UTC-4), and 2026-01-30T11:01:32Z shows 06:01:32
  (EST = UTC-5).
* ``/api/xbrl/companyfacts/CIK##########.json``: {cik, entityName, facts: {taxonomy: {tag: {label,
  description, units: {unit: [{start?, end, val, accn, fy, fp, form, filed, frame?}]}}}}}. One entry per
  (fact, accession): a figure repeated in later reports (comparatives) appears once per filing, each with
  its own ``filed`` date, and values of amended filings keep their own accession. Only non-custom
  taxonomies (us-gaap, ifrs-full, dei, srt) are included by the SEC.
* Units: "USD", "shares", "USD/shares" (numerator and denominator), "pure".
* Licence: SEC data are U.S. government works (public domain); access subject to the fair-access policy.
"""

from __future__ import annotations

import json
import threading
import time as _time
from dataclasses import dataclass, field
from datetime import UTC, date, datetime

import httpx
import pandas as pd

from lmf_quant.config import get_settings
from lmf_quant.core.errors import DataUnavailableError, ValidationError
from lmf_quant.fundamentals.base import DocumentRef, FilingRecord, ParsedFinancials, RawFile

BASE = "https://data.sec.gov"
LICENSE = "U.S. government work (public domain); SEC fair-access policy (declared user agent, <= 10 requests/s)"


def cik10(cik: str | int) -> str:
    s = str(cik).strip()
    if not s.isdigit() or len(s) > 10:
        raise ValidationError(f"Invalid CIK {cik!r}.")
    return s.zfill(10)


class RateLimiter:
    """Spaces requests so that at most ``per_second`` start in any second (thread-safe)."""

    def __init__(self, per_second: float, clock=_time.monotonic, sleep=_time.sleep):
        if not 0 < per_second <= 10:
            raise ValidationError("SEC requests per second must be in (0, 10] (SEC fair-access limit).")
        self.interval = 1.0 / per_second
        self._next = 0.0
        self._lock = threading.Lock()
        self._clock, self._sleep = clock, sleep

    def wait(self) -> None:
        with self._lock:
            now = self._clock()
            if now < self._next:
                self._sleep(self._next - now)
                now = self._next
            self._next = now + self.interval


_LIMITERS: dict[float, RateLimiter] = {}


def _shared_limiter(per_second: float) -> RateLimiter:
    """One limiter per process: the SEC limit is per user, whatever the number of provider objects."""
    if per_second not in _LIMITERS:
        _LIMITERS[per_second] = RateLimiter(per_second)
    return _LIMITERS[per_second]


@dataclass
class SecCompany:
    cik: str                         # without leading zeros
    name: str
    ein: str | None
    tickers: list[str] = field(default_factory=list)
    exchanges: list[str] = field(default_factory=list)
    sic_description: str | None = None
    category: str | None = None
    fiscal_year_end: str | None = None
    state_of_incorporation: str | None = None


class SECEdgarProvider:
    """Implements FundamentalDataProvider (XBRL facts) and DocumentProvider for the SEC; the company data
    (name, EIN, CIK, tickers) comes with each company's submissions - the SEC offers no whole register in these
    APIs, so it does not implement RegulatoryDataProvider. One company per request: ``fetch_company(cik)``
    returns a bundle with the submissions (and older pages when facts refer to them) and the companyfacts."""

    code = "sec"
    regulator = "SEC"
    forms = ("10-K", "10-Q", "20-F", "40-F", "6-K", "8-K")

    def __init__(self, user_agent: str | None = None, per_second: float | None = None,
                 client: httpx.Client | None = None, limiter: RateLimiter | None = None):
        s = get_settings()
        self.user_agent = (user_agent if user_agent is not None else s.sec_user_agent) or ""
        self._client = client
        self._limiter = limiter or _shared_limiter(per_second or s.sec_max_requests_per_second)
        self.requests = 0

    def _check_agent(self) -> None:
        ua = self.user_agent.strip()
        if not ua or "@" not in ua or " " not in ua:
            raise DataUnavailableError(
                "SEC EDGAR needs a declared user agent: set LMF_SEC_USER_AGENT to 'Organization contact@domain' "
                "(an institutional contact). No request was sent.")

    def _get_json(self, url: str) -> dict:
        self._check_agent()
        self._limiter.wait()
        headers = {"User-Agent": self.user_agent.strip(), "Accept-Encoding": "gzip, deflate"}
        try:
            r = (self._client.get(url, headers=headers) if self._client is not None
                 else httpx.get(url, headers=headers, timeout=60.0, follow_redirects=True))
        except httpx.HTTPError as exc:
            raise DataUnavailableError(f"SEC EDGAR unreachable ({url}): {exc}") from exc
        self.requests += 1
        if r.status_code == 404:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: {url} not found (unknown CIK or no XBRL facts).")
        if r.status_code in (403, 429):
            raise DataUnavailableError(f"SEC refused the request ({r.status_code}): check the declared user agent "
                                       "and the request rate. Not retried.")
        if r.status_code != 200:
            raise DataUnavailableError(f"SEC EDGAR returned HTTP {r.status_code} for {url}.")
        return r.json()

    def fetch_company(self, cik: str | int) -> RawFile:
        c = cik10(cik)
        subs = self._get_json(f"{BASE}/submissions/CIK{c}.json")
        facts = self._get_json(f"{BASE}/api/xbrl/companyfacts/CIK{c}.json")
        accns = {e["accn"] for tax in facts.get("facts", {}).values() for tag in tax.values()
                 for unit in tag.get("units", {}).values() for e in unit}
        known = set(subs.get("filings", {}).get("recent", {}).get("accessionNumber", []))
        pages = []
        for f in subs.get("filings", {}).get("files", []):
            if accns <= known:
                break
            page = self._get_json(f"{BASE}/submissions/{f['name']}")
            pages.append({"name": f["name"], "data": page})
            known |= set(page.get("accessionNumber", []))
        bundle = {"cik": c, "submissions": subs, "pages": pages, "companyfacts": facts}
        content = json.dumps(bundle, sort_keys=True, separators=(",", ":")).encode()
        return RawFile(f"sec_CIK{c}.json", content, f"{BASE}/api/xbrl/companyfacts/CIK{c}.json", datetime.now(UTC))

    # --- parsing ---------------------------------------------------------------------------------
    @staticmethod
    def parse_company(raw: RawFile) -> tuple[SecCompany, ParsedFinancials]:
        try:
            b = json.loads(raw.content)
            subs, facts = b["submissions"], b["companyfacts"]
        except (ValueError, KeyError) as exc:
            raise ValidationError(f"{raw.filename}: not an SEC company bundle.") from exc
        cik = str(int(subs.get("cik") or facts.get("cik")))
        ein = (subs.get("ein") or "").strip() or None
        company = SecCompany(cik=cik, name=subs.get("name") or facts.get("entityName") or cik, ein=ein,
                             tickers=list(subs.get("tickers") or []), exchanges=[e for e in subs.get("exchanges") or []
                                                                                if e],
                             sic_description=subs.get("sicDescription") or None, category=subs.get("category") or None,
                             fiscal_year_end=subs.get("fiscalYearEnd") or None,
                             state_of_incorporation=subs.get("stateOfIncorporation") or None)

        meta: dict[str, dict] = {}
        for cols in [subs.get("filings", {}).get("recent", {})] + [p["data"] for p in b.get("pages", [])]:
            n = len(cols.get("accessionNumber", []))
            for i in range(n):
                meta.setdefault(cols["accessionNumber"][i], {k: (cols.get(k) or [None] * n)[i] for k in
                                                             ("filingDate", "reportDate", "acceptanceDateTime",
                                                              "form", "primaryDocument")})

        rows, rejected = [], {}
        for tax, tags in facts.get("facts", {}).items():
            if len(tax) > 10:
                rejected["taxonomy exceeds canonical statement width"] = (
                    rejected.get("taxonomy exceeds canonical statement width", 0) + 1
                )
                continue
            for tag, d in tags.items():
                for unit, entries in d.get("units", {}).items():
                    for e in entries:
                        if "end" not in e or "val" not in e or "accn" not in e or "filed" not in e:
                            rejected["missing end/val/accn/filed"] = rejected.get("missing end/val/accn/filed", 0) + 1
                            continue
                        rows.append({"document_id": e["accn"], "statement": tax, "scope": "con", "account_code": tag,
                                     "account_name": (d.get("label") or tag)[:300], "fixed_account": None,
                                     "period_start": date.fromisoformat(e["start"]) if e.get("start") else None,
                                     "period_end": date.fromisoformat(e["end"]), "value": float(e["val"]),
                                     "currency": unit[:20], "reported_scale": "UNIT", "_form": e.get("form"),
                                     "_filed": e["filed"]})
        df = pd.DataFrame(rows)
        report = {"cik": cik, "facts_read": len(df), "rejected": rejected, "submission_pages": len(b.get("pages", []))}
        if df.empty:
            return company, ParsedFinancials([], df, report)

        k = ["document_id", "statement", "account_code", "period_start", "period_end"]
        dup = df.duplicated(k, keep=False)
        if dup.any():
            conflicting = df[dup].groupby(k, dropna=False)[["value", "currency"]].transform("nunique").max(axis=1) > 1
            bad = df[dup][conflicting].index
            if len(bad):
                rejected["same tag and period in one filing with different values or units (both rejected)"] = len(bad)
            before = len(df.drop(index=bad))
            df = df.drop(index=bad).drop_duplicates(k)
            report["identical_duplicates_dropped"] = before - len(df)

        filings = []
        no_meta = 0
        for accn, g in df.groupby("document_id", sort=True):
            m = meta.get(accn, {})
            if not m:
                no_meta += 1
            filed = date.fromisoformat(m.get("filingDate") or g["_filed"].iloc[0])
            acc = m.get("acceptanceDateTime")
            accepted = datetime.fromisoformat(acc.replace("Z", "+00:00")) if acc else None
            ref = m.get("reportDate") or None
            reference = date.fromisoformat(ref) if ref else max(g["period_end"])
            form = (m.get("form") or g["_form"].iloc[0] or "?")[:10]
            doc = m.get("primaryDocument")
            link = (f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn.replace('-', '')}/{doc}" if doc else
                    f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn.replace('-', '')}/{accn}-index.htm")
            filings.append(FilingRecord(tax_id=ein or cik, filer_code=cik, filer_name=company.name, form_type=form,
                                        document_id=accn, version=1, reference_date=reference, filing_date=filed,
                                        link=link, accepted_at=accepted, tax_id_type="EIN" if ein else "CIK"))
        ref_of = {f.document_id: f.reference_date for f in filings}
        df["comparative"] = [pe < ref_of[a] for pe, a in zip(df["period_end"], df["document_id"], strict=True)]
        report["filings"] = len(filings)
        report["filings_without_submission_metadata"] = no_meta
        return company, ParsedFinancials(filings, df.drop(columns=["_form", "_filed"]).reset_index(drop=True), report)

    def parse_financials(self, raw: RawFile, form: str | None = None) -> ParsedFinancials:
        return self.parse_company(raw)[1]

    def document_ref(self, filing) -> DocumentRef:
        return DocumentRef(link=filing.link, format="EDGAR filing (HTML / inline XBRL)",
                           note="primary document of the accession on sec.gov")
