from __future__ import annotations

from datetime import date

import pytest

from lmf_quant.core.errors import AmbiguousSymbolError, DataUnavailableError
from lmf_quant.data.providers.base import (
    CorporateActionsCapability,
    FundamentalsCapability,
    InstrumentReferenceCapability,
)
from lmf_quant.data.providers.cvm import CVMInstrumentReferenceProvider
from lmf_quant.fundamentals.base import RegistrationRecord
from tests.cvm_files import register


def row(**overrides):
    value = {
        "CNPJ_CIA": "12.345.678/0001-95",
        "DENOM_SOCIAL": "EMPRESA TESTE S.A.",
        "DENOM_COMERC": "TESTE",
        "DT_REG": "2020-01-02",
        "DT_CANCEL": "",
        "MOTIVO_CANCEL": "",
        "SIT": "ATIVO",
        "DT_INI_SIT": "2020-01-02",
        "CD_CVM": "099999",
        "SETOR_ATIV": "Industrial",
        "TP_MERC": "BOLSA",
        "CATEG_REG": "Categoria A",   # real values: Categoria A / Categoria B / blank
        "DT_INI_CATEG": "2020-01-02",
        "SIT_EMISSOR": "ATIVO",
        "DT_INI_SIT_EMISSOR": "2020-01-02",
        "CONTROLE_ACIONARIO": "PRIVADO",
    }
    return {**value, **overrides}


def test_cvm_declares_only_instrument_reference():
    provider = CVMInstrumentReferenceProvider()
    assert provider.supports(InstrumentReferenceCapability)
    assert provider.capabilities.instrument_reference.supported_identifiers == ("CNPJ", "CVM_CODE")
    assert provider.supports(FundamentalsCapability)
    assert provider.capabilities.fundamentals.point_in_time
    assert not provider.supports(CorporateActionsCapability)


def test_parse_reference_normalizes_classification_and_hashes():
    provider = CVMInstrumentReferenceProvider()
    result = provider.parse_instrument_reference(
        register([row()]), "cnpj", "12.345.678/0001-95", as_of=date(2021, 1, 1)
    )
    reference = result[0]
    assert reference.owner_type == "company"
    assert reference.security_id is None and reference.listing_id is None
    # CATEG_REG is the issuer's registration category, not an instrument class (F1 fix of a dead ETF/fund map)
    assert reference.classification is None and reference.classification_source is None
    assert reference.metadata["registration_category"] == "Categoria A"
    assert reference.valid_from == date(2020, 1, 2)
    assert reference.raw_hash and reference.normalized_hash


def test_cvm_code_and_cnpj_are_distinct_identifiers():
    provider = CVMInstrumentReferenceProvider()
    by_cnpj = provider.parse_instrument_reference(register([row()]), "CNPJ", "12.345.678/0001-95")
    by_code = provider.parse_instrument_reference(register([row()]), "CVM_CODE", "099999")
    assert by_cnpj[0].identifier_type == "CNPJ"
    assert by_code[0].identifier_type == "CVM_CODE"


def test_pit_boundaries_and_expired_record():
    provider = CVMInstrumentReferenceProvider()
    raw = register([row(DT_CANCEL="2022-01-10")])
    assert provider.parse_instrument_reference(raw, "CNPJ", "12345678000195", date(2022, 1, 10))
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE"):
        provider.parse_instrument_reference(raw, "CNPJ", "12345678000195", date(2022, 1, 11))
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE"):
        provider.parse_instrument_reference(raw, "CNPJ", "12345678000195", date(2019, 12, 31))


def test_multiple_valid_records_are_ambiguous(monkeypatch):
    provider = CVMInstrumentReferenceProvider()
    records = [
        RegistrationRecord(
            tax_id="12345678000195", legal_name="A", trade_name=None, code="99999",
            registration_date=date(2020, 1, 1), status="ATIVO", status_since=None,
            cancel_date=None, cancel_reason=None, category="ETF", category_since=None,
            issuer_status=None, issuer_status_since=None, sector=None, market_type=None, control=None,
        ),
        RegistrationRecord(
            tax_id="98765432000110", legal_name="B", trade_name=None, code="99999",
            registration_date=date(2020, 1, 1), status="ATIVO", status_since=None,
            cancel_date=None, cancel_reason=None, category="ETF", category_since=None,
            issuer_status=None, issuer_status_since=None, sector=None, market_type=None, control=None,
        ),
    ]
    monkeypatch.setattr(provider._regulator, "parse_register", lambda _: (records, {}))
    raw = register([row()])
    with pytest.raises(AmbiguousSymbolError):
        provider.parse_instrument_reference(raw, "CVM_CODE", "99999")


def test_missing_listing_identifiers_are_not_invented():
    provider = CVMInstrumentReferenceProvider()
    with pytest.raises(DataUnavailableError):
        provider.parse_instrument_reference(register([row()]), "ISIN", "BRTEST123456")


def test_changed_content_changes_raw_hash():
    provider = CVMInstrumentReferenceProvider()
    first = provider.parse_instrument_reference(register([row()]), "CNPJ", "12345678000195")[0]
    second = provider.parse_instrument_reference(
        register([row(DENOM_SOCIAL="OUTRA EMPRESA")]), "CNPJ", "12345678000195"
    )[0]
    assert first.raw_hash != second.raw_hash
    assert first.normalized_hash != second.normalized_hash
