"""SEC EDGAR provider (phase B, block 10B): parsing, availability rule, fair access (user agent, rate limit).
Synthetic JSON in the exact data.sec.gov layout (tests/sec_files.py); no network."""

from datetime import UTC, date, datetime

import httpx
import pytest

from lmf_quant.core.errors import DataUnavailableError, ValidationError
from lmf_quant.fundamentals.base import FundamentalDataProvider
from lmf_quant.fundamentals.pit import availability_for, is_period
from lmf_quant.fundamentals.sec import RateLimiter, SECEdgarProvider, cik10
from tests import sec_files as S


def test_sec_implements_the_fundamental_interface():
    assert isinstance(SECEdgarProvider(user_agent="x y@z"), FundamentalDataProvider)
    assert cik10(320193) == "0000320193"
    with pytest.raises(ValidationError):
        cik10("12a")


def test_parse_links_facts_to_filings_with_acceptance_time_and_comparatives():
    raw = S.bundle([S.filing("A-1", "10-K", "2026-02-20", "2025-12-31", "2026-02-20T15:00:00.000Z")],
                   {"Revenues": [S.fact(10.0, "2025-12-31", "A-1", "10-K", "2026-02-20", start="2025-01-01"),
                                 S.fact(9.0, "2024-12-31", "A-1", "10-K", "2026-02-20", start="2024-01-01"),
                                 S.fact(8.0, "2023-12-31", "B-0", "10-K", "2024-02-21", start="2023-01-01")]})
    info, p = SECEdgarProvider.parse_company(raw)
    assert (info.cik, info.ein, info.tickers) == ("9999999", "123456789", ["TSTX"])
    f = {x.document_id: x for x in p.filings}
    assert f["A-1"].accepted_at == datetime(2026, 2, 20, 15, 0, tzinfo=UTC) and f["A-1"].tax_id_type == "EIN"
    assert f["B-0"].accepted_at is None and f["B-0"].filing_date == date(2024, 2, 21)   # no submission metadata
    assert p.report["filings_without_submission_metadata"] == 1
    comp = dict(zip(p.facts["period_end"], p.facts["comparative"], strict=True))
    assert comp[date(2025, 12, 31)] is False and comp[date(2024, 12, 31)] is True


def test_sec_preserves_supported_taxonomy_namespaces():
    raw = S.bundle(
        [S.filing("A-1", "10-K", "2026-02-20", "2025-12-31", "2026-02-20T15:00:00.000Z")],
        {"CustomMetric": [S.fact(1.0, "2025-12-31", "A-1", "10-K", "2026-02-20")]},
    )
    data = __import__("json").loads(raw.content)
    data["companyfacts"]["facts"]["custom"] = {
        "CustomMetric": data["companyfacts"]["facts"]["us-gaap"]["CustomMetric"]
    }
    del data["companyfacts"]["facts"]["us-gaap"]
    raw.content = __import__("json").dumps(data).encode()
    _, parsed = SECEdgarProvider.parse_company(raw)
    assert parsed.facts.iloc[0]["statement"] == "custom"


def test_conflicting_duplicates_in_one_filing_are_rejected():
    raw = S.bundle([S.filing("A-1", "10-K", "2026-02-20", "2025-12-31", "2026-02-20T15:00:00.000Z")],
                   {"Assets": [S.fact(10.0, "2025-12-31", "A-1", "10-K", "2026-02-20"),
                               S.fact(11.0, "2025-12-31", "A-1", "10-K", "2026-02-20")],
                    "Liabilities": [S.fact(5.0, "2025-12-31", "A-1", "10-K", "2026-02-20"),
                                    S.fact(5.0, "2025-12-31", "A-1", "10-K", "2026-02-20")]})
    _, p = SECEdgarProvider.parse_company(raw)
    assert list(p.facts["account_code"]) == ["Liabilities"] and p.report["identical_duplicates_dropped"] == 1


@pytest.mark.parametrize("accepted,filed,expected,word", [
    (datetime(2026, 2, 20, 15, 0, tzinfo=UTC), date(2026, 2, 20), date(2026, 2, 20), "same"),     # 10:00 ET
    (datetime(2026, 2, 20, 20, 30, tzinfo=UTC), date(2026, 2, 20), date(2026, 2, 20), "same"),    # 15:30:00 ET: cutoff
    (datetime(2026, 2, 20, 20, 31, tzinfo=UTC), date(2026, 2, 20), date(2026, 2, 23), "next"),    # 15:31 ET
    (datetime(2026, 7, 31, 19, 30, tzinfo=UTC), date(2026, 7, 31), date(2026, 7, 31), "same"),    # 15:30 EDT
    (datetime(2026, 2, 21, 14, 0, tzinfo=UTC), date(2026, 2, 21), date(2026, 2, 23), "next"),     # Saturday
    (None, date(2026, 2, 20), date(2026, 2, 23), "next"),                                         # no timestamp
])
def test_sec_availability_rule(accepted, filed, expected, word):
    d, basis = availability_for("SEC", filed, accepted)
    assert d == expected and word in basis
    assert d >= filed


def test_one_second_after_the_cutoff_is_the_next_session():
    d, _ = availability_for("SEC", date(2026, 2, 20), datetime(2026, 2, 20, 20, 30, 1, tzinfo=UTC))
    assert d == date(2026, 2, 23)


def test_52_53_week_fiscal_years_are_annual():
    assert is_period(date(2024, 9, 29), date(2025, 9, 27), 12)       # Apple FY2025, 364 days
    assert is_period(date(2025, 3, 30), date(2025, 6, 28), 3)
    assert not is_period(date(2025, 1, 1), date(2025, 6, 30), 12)


def test_no_request_without_a_declared_user_agent():
    calls = []
    client = httpx.Client(transport=httpx.MockTransport(lambda r: calls.append(r) or httpx.Response(200, json={})))
    for ua in ("", "noemail", "a@b"):
        with pytest.raises(DataUnavailableError, match="LMF_SEC_USER_AGENT"):
            SECEdgarProvider(user_agent=ua, client=client).fetch_company(320193)
    assert calls == []


def test_requests_carry_the_user_agent_and_respect_the_rate_limit():
    seen, t = [], [0.0]
    sleeps = []

    def handler(r):
        seen.append((str(r.url), r.headers["User-Agent"], t[0]))
        if "companyfacts" in str(r.url):
            return httpx.Response(200, json={"cik": 320193, "entityName": "X", "facts": {}})
        return httpx.Response(200, json={"cik": "0000320193", "name": "X", "filings": {"recent": {}, "files": []}})

    def sleep(s):
        sleeps.append(s)
        t[0] += s

    limiter = RateLimiter(8.0, clock=lambda: t[0], sleep=sleep)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    p = SECEdgarProvider(user_agent="lmf-quant lmf@example.edu", client=client, limiter=limiter)
    for _ in range(3):
        p.fetch_company(320193)
    assert [u for u, _, _ in seen[:2]] == ["https://data.sec.gov/submissions/CIK0000320193.json",
                                           "https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json"]
    assert all(ua == "lmf-quant lmf@example.edu" for _, ua, _ in seen)
    starts = [ts for _, _, ts in seen]
    assert all(b - a >= 1 / 8 - 1e-12 for a, b in zip(starts, starts[1:], strict=False))    # <= 8 per second
    with pytest.raises(ValidationError):
        RateLimiter(11)
