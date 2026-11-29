from __future__ import annotations

from datetime import date

import pytest

from lmf_quant.core.errors import ValidationError
from lmf_quant.data.providers.base import FundamentalsCapability
from lmf_quant.data.providers.sec import SECProvider
from tests import sec_files as S


def test_sec_provider_declares_pit_fundamentals_and_uses_cik():
    provider = SECProvider(user_agent="LMF Test test@example.edu")
    assert provider.code == "sec"
    assert provider.supports(FundamentalsCapability)
    assert provider.capabilities.fundamentals.point_in_time
    assert provider.supported_identifier("320193") == "0000320193"
    with pytest.raises(ValidationError):
        provider.supported_identifier("AAPL")


def test_sec_adapter_preserves_taxonomy_in_canonical_statement():
    provider = SECProvider(user_agent="LMF Test test@example.edu")
    raw = S.bundle(
        [S.filing("A-1", "10-K", "2024-02-15", "2023-12-31", "2024-02-15T14:00:00.000Z")],
        {"RevenueFromContractWithCustomerExcludingAssessedTax": [
            S.fact(10, "2023-12-31", "A-1", "10-K", "2024-02-15", start="2023-01-01")
        ]},
    )
    parsed = provider.parse_financials(raw)
    assert parsed.facts.iloc[0]["statement"] == "us-gaap"
    assert parsed.facts.iloc[0]["period_start"] == date(2023, 1, 1)
    assert parsed.facts.iloc[0]["period_end"] == date(2023, 12, 31)
    assert parsed.filings[0].document_id == "A-1"
