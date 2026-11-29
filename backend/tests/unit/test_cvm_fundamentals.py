from __future__ import annotations

from datetime import date

import pytest

from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data.providers.base import FundamentalsCapability
from lmf_quant.data.providers.cvm import CVMInstrumentReferenceProvider
from tests.cvm_files import filing, financials_zip, line


def test_cvm_fundamentals_capability_is_point_in_time():
    provider = CVMInstrumentReferenceProvider()
    capability = provider.capabilities.fundamentals
    assert provider.supports(FundamentalsCapability)
    assert capability is not None and capability.point_in_time


def test_provider_delegates_deterministic_dfp_parsing():
    provider = CVMInstrumentReferenceProvider()
    raw = financials_zip(
        2024,
        [filing(10, 1, "2024-12-31", "2025-03-20")],
        dre_con=[line("2024-12-31", 1, "3.01", "Receita líquida", 12, "2024-12-31", "2024-01-01")],
    )
    parsed = provider.parse_financials(raw, "DFP")
    fact = parsed.facts.iloc[0]
    assert parsed.filings[0].filing_date == date(2025, 3, 20)
    assert fact.period_start == date(2024, 1, 1)
    assert fact.period_end == date(2024, 12, 31)
    assert fact.value == 12_000
    assert fact.currency == "BRL"
    assert fact.reported_scale == "MIL"


def test_form_is_required_and_not_inferred():
    provider = CVMInstrumentReferenceProvider()
    with pytest.raises(DataUnavailableError, match="explicit form"):
        provider.parse_financials(financials_zip(2024, [filing(10, 1, "2024-12-31", "2025-03-20")]))
