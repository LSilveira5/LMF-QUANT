"""Opt-in CVM smoke test. Run with ``pytest -m network``."""

import pytest

from lmf_quant.data.providers.cvm import CVMInstrumentReferenceProvider

pytestmark = pytest.mark.network


def test_cvm_register_smoke():
    provider = CVMInstrumentReferenceProvider()
    raw = provider.fetch_register()
    records, report = provider.parse_register(raw)
    assert raw.source_url and raw.source_url.endswith("/cad_cia_aberta.csv")
    assert raw.content.startswith(b"CNPJ_CIA;")
    assert report["registrations"] > 0
    assert records[0].tax_id and records[0].code


def test_cvm_fca_valor_mobiliario_smoke():
    """FCA 2025: real layout, B3-shaped tickers present, rows only of the latest version of each document."""
    from datetime import date

    from lmf_quant.data.providers.cvm import usable_fca_documents

    provider = CVMInstrumentReferenceProvider()
    raw = provider.fetch_fca(2025)
    assert raw.source_url.endswith("/DOC/FCA/DADOS/fca_cia_aberta_2025.zip")
    parsed = provider.parse_fca(raw)
    r = parsed.report
    assert r["tickers_valid"] > 100 and r["rows_not_latest_version"] == 0 and not r["rejected"]
    assert {f.form_type for f in parsed.filings} == {"FCA"}
    usable = usable_fca_documents(parsed, date.today())
    assert usable and all(v["availability_date"] > v["filing_date"] for v in usable.values())
