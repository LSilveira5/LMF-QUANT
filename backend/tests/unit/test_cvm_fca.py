"""CVM FCA valor_mobiliario (block F1): parser on the real layout (synthetic values), point-in-time usability by
DT_RECEB and version, and the dataset licence entry."""

from __future__ import annotations

from datetime import date

import pytest

from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data.licensing import PROVIDER_LICENSES, dataset_license_info
from lmf_quant.data.providers.cvm import CVMInstrumentReferenceProvider, usable_fca_documents
from lmf_quant.fundamentals.cvm import FCA_COLUMNS, CVMOpenDataProvider, fca_url
from tests import cvm_files as C

# DT_RECEB 2025-05-30 (Friday) -> usable 2025-06-02; v2 received 2025-08-15 (Friday) -> usable 2025-08-18
V1 = C.filing(7001, 1, "2025-01-01", "2025-05-30", form="FCA")
V2 = C.filing(7002, 2, "2025-01-01", "2025-08-15", form="FCA")


def raw_v2_only_rows():
    """The real file publishes only the latest version's rows: index has v1 and v2, rows are v2's."""
    return C.fca_zip(2025, [V1, V2], [
        C.fca_security(7002, 2, "TSTB3", start="2010-01-04", end="2021-05-07", segment="Básico"),
        C.fca_security(7002, 2, "TSTB3", start="2021-05-10", segment="Novo Mercado"),
        C.fca_security(7002, 2, "TSTB4", kind="Ações Preferenciais"),
        C.fca_security(7002, 2, "", kind="Debêntures", market="Balcão Organizado"),
        C.fca_security(7002, 2, "N/A"),
        C.fca_security(7002, 2, "tstb11", kind="Units"),
    ])


def test_layout_matches_the_real_dictionary_and_url():
    assert tuple(C.FCA_VM_COLS) == FCA_COLUMNS
    assert fca_url(2025) == "https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/FCA/DADOS/fca_cia_aberta_2025.zip"


def test_parse_keeps_rows_as_filed_and_counts_non_tickers():
    p = CVMOpenDataProvider().parse_fca(raw_v2_only_rows())
    assert [f.form_type for f in p.filings] == ["FCA", "FCA"] and {f.version for f in p.filings} == {1, 2}
    r = p.report
    assert (r["rows"], r["securities"], r["tickers_valid"], r["tickers_blank"], r["tickers_not_b3_shaped"]) == (
        6, 6, 4, 1, 1)
    assert r["tickers_upper_cased"] == 1 and r["not_b3_shaped_samples"] == ["N/A"]
    assert r["rows_not_latest_version"] == 0
    tickers = [s.ticker for s in p.securities]
    assert tickers == ["TSTB3", "TSTB3", "TSTB4", None, None, "TSTB11"]
    seg = p.securities[0]
    assert (seg.trading_start, seg.trading_end, seg.segment) == (date(2010, 1, 4), date(2021, 5, 7), "Básico")
    assert seg.tax_id == "12345678000195" and seg.document_id == "7002"


def test_row_of_a_document_absent_from_the_index_is_rejected():
    raw = C.fca_zip(2025, [V1], [C.fca_security(9999, 1, "TSTB3")])
    p = CVMOpenDataProvider().parse_fca(raw)
    assert p.securities == [] and sum(p.report["rejected"].values()) == 1


def test_usable_documents_follow_receipt_date_and_latest_usable_version():
    p = CVMOpenDataProvider().parse_fca(raw_v2_only_rows())
    assert usable_fca_documents(p, date(2025, 5, 30)) == {}                       # receipt day: not yet
    assert set(usable_fca_documents(p, date(2025, 6, 2))) == {"7001"}             # v1 (its rows are not published)
    assert set(usable_fca_documents(p, date(2025, 8, 18))) == {"7002"}
    assert set(usable_fca_documents(p, None)) == {"7002"}


def test_traded_securities_point_in_time():
    prov = CVMInstrumentReferenceProvider()
    raw = raw_v2_only_rows()
    # before v2 is usable: the usable version is v1, whose rows the CVM no longer publishes -> not taken from v2
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE"):
        prov.parse_traded_securities(raw, "CNPJ", C.CNPJ, as_of=date(2025, 7, 1))
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE"):
        prov.parse_traded_securities(raw, "CNPJ", C.CNPJ, as_of=date(2025, 1, 2))
    refs = prov.parse_traded_securities(raw, "CVM_CODE", C.CODE, as_of=date(2025, 8, 18))
    assert [r.metadata["ticker"] for r in refs] == ["TSTB3", "TSTB3", "TSTB4", "TSTB11"]
    r = refs[0]
    assert r.owner_type == "security" and r.dataset == "fca_cia_aberta_valor_mobiliario"
    assert r.security_id is None and r.listing_id is None and r.classification is None
    assert r.metadata["version"] == 2 and r.metadata["filing_date"] == date(2025, 8, 15)
    assert r.metadata["availability_date"] == date(2025, 8, 18)
    assert (r.valid_from, r.valid_to) == (date(2010, 1, 4), date(2021, 5, 7))
    assert "isin" not in {k.lower() for k in r.metadata}


def test_register_category_is_not_an_instrument_classification():
    """CATEG_REG real values are 'Categoria A' / 'Categoria B' / blank: an issuer category, never 'etf'/'fund'."""
    prov = CVMInstrumentReferenceProvider()
    base = {"CNPJ_CIA": C.CNPJ, "DENOM_SOCIAL": C.NAME, "DT_REG": "2020-01-02", "SIT": "ATIVO", "CD_CVM": C.CODE}
    for categ in ("Categoria A", "ETF", ""):
        ref = prov.parse_instrument_reference(C.register([{**base, "CATEG_REG": categ}]), "CNPJ", C.CNPJ)[0]
        assert ref.classification is None and ref.classification_source is None
        assert ref.metadata["registration_category"] == (categ or None)


def test_fca_dataset_licence_is_recorded_separately():
    info = dataset_license_info("cvm", "fca_cia_aberta")
    assert info["confidence"] == "CONFIRMED" and info["checked"] == "2026-10-06"
    assert "ODbL" in info["license"] and info["source"].endswith("/dataset/cia_aberta-doc-fca")
    assert dataset_license_info("cvm", "fre_cia_aberta") is None
    assert PROVIDER_LICENSES["cvm"]["decision"].startswith("approved for the company register and DFP/ITR")


def test_cli_years_and_arguments():
    """A1: ``python -m lmf_quant.services.fundamentals fca --years ...`` argument parsing (no network, no DB)."""
    from lmf_quant.core.errors import ValidationError
    from lmf_quant.services.fundamentals import _parse_years, main

    assert _parse_years("2010-2012") == [2010, 2011, 2012]
    assert _parse_years("2024") == [2024]
    assert _parse_years("2020,2010-2011,2020") == [2010, 2011, 2020]
    for bad in ("2012-2010", "2009", "abc", "", "2010-x"):
        with pytest.raises(ValidationError):
            _parse_years(bad)
    for argv in (["fca"], ["dfp", "--years", "2010"], ["fca", "--years", "2009"],
                 ["fca", "--years", "2010", "--as-of", "2025-13-01"]):
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 2
