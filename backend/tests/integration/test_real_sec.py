"""Opt-in SEC EDGAR smoke test. Run with ``pytest -m network``."""

import pytest

from lmf_quant.data.providers.sec import SECProvider

pytestmark = pytest.mark.network


def test_sec_company_facts_smoke():
    provider = SECProvider()
    raw = provider.fetch_company("320193")
    company, parsed = provider.parse_company(raw)
    assert company.cik == "320193"
    assert raw.source_url and "companyfacts" in raw.source_url
    assert parsed.facts is not None and not parsed.facts.empty
    assert parsed.filings
    assert all(f.document_id for f in parsed.filings)
