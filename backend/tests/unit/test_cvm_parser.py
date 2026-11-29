"""CVM open-data parser (phase B, block 10A): layout, scaling, rejection of invalid rows. SYNTHETIC values."""

from datetime import date

import pytest

from lmf_quant.core.errors import ValidationError
from lmf_quant.fundamentals.base import FundamentalDataProvider, RegulatoryDataProvider
from lmf_quant.fundamentals.cvm import CVMOpenDataProvider, cnpj_digits, cvm_code
from lmf_quant.fundamentals.pit import availability_date
from tests.cvm_files import financials_zip, filing, line

CVM = CVMOpenDataProvider()


def test_cvm_implements_the_phase_b_interfaces():
    assert isinstance(CVM, RegulatoryDataProvider) and isinstance(CVM, FundamentalDataProvider)
    assert CVM.document_ref(type("F", (), {"link": "x"})()).link == "x"


def test_identifiers_are_normalized_and_validated():
    assert cnpj_digits("00.000.000/0001-91") == "00000000000191" and cvm_code("001023") == "1023"
    with pytest.raises(ValidationError):
        cnpj_digits("123")


def test_facts_are_scaled_linked_to_their_version_and_invalid_rows_rejected():
    raw = financials_zip(2025, [filing(1, 1, "2025-12-31", "2026-03-15")], dre_con=[
        line("2025-12-31", 1, "3.01", "Receita", 10.0, "2025-12-31", "2025-01-01"),                 # MIL
        line("2025-12-31", 1, "3.03", "Custo", -4.0, "2025-12-31", "2025-01-01", scale="UNIDADE"),
        line("2025-12-31", 1, "3.05", "EBIT", 1.0, "2025-12-31", "2025-01-01", scale="MILHAO"),     # unknown scale
        line("2025-12-31", 2, "3.01", "Receita", 11.0, "2025-12-31", "2025-01-01"),                 # no index row
        line("2025-12-31", 1, "3.07", "X", 1.0, "2025-12-31", "2025-01-01"),
        line("2025-12-31", 1, "3.07", "X", 2.0, "2025-12-31", "2025-01-01"),                         # conflicting dup
        line("2025-12-31", 1, "3.09", "Y", 3.0, "2025-12-31", "2025-01-01"),
        line("2025-12-31", 1, "3.09", "Y", 3.0, "2025-12-31", "2025-01-01"),                         # identical dup
    ])
    p = CVM.parse_financials(raw, "DFP")
    f = p.facts.set_index("account_code")
    assert f.loc["3.01", "value"] == 10_000.0 and f.loc["3.03", "value"] == -4.0
    assert set(f.index) == {"3.01", "3.03", "3.09"}
    rej = p.report["rejected"]["DRE_con"]
    assert rej["unknown ESCALA_MOEDA"] == 1 and rej["no index row for (CNPJ, DT_REFER, VERSAO)"] == 1
    assert rej["duplicate key with different values (both rejected)"] == 2
    assert p.report["identical_duplicates_dropped"] == 1
    assert p.filings[0].filing_date == date(2026, 3, 15) and p.filings[0].document_id == "1"


def test_availability_is_the_next_b3_session():
    assert availability_date(date(2026, 3, 13)) == date(2026, 3, 16)     # Friday -> Monday
    assert availability_date(date(2026, 3, 16)) == date(2026, 3, 17)
    assert availability_date(date(2025, 12, 23)) == date(2025, 12, 26)   # B3 has no session on 24-25 Dec
