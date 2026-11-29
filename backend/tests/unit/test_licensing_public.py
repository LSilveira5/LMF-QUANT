"""Versão pública: o registro de licenças é mínimo (só situações). Estes testes fixam o que o código lê dele e que os
testes do registro completo cobriam (ver ``tests/public_skips.py``)."""

import pytest

from lmf_quant.core.errors import ValidationError
from lmf_quant.data import licensing
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry, default_registry


def test_minimal_registry_holds_statuses_only():
    allowed = {"permitted", "academic_use_assumed", "per_series", "not_reviewed", "user_supplied",
               "not_licensed_institutional", "accepted_risk_internal", "sandbox_only", "blocked"}
    for code, entry in licensing.PROVIDER_LICENSES.items():
        assert entry["status"] in allowed, code
        assert set(entry) <= {"status", "decided", "feeds", "checked", "terms"}, code
    assert licensing.license_info("unknown") is None and licensing.license_info(None) is None


def test_exploratory_and_blocked_statuses_drive_the_readers():
    for code in ("yahoo", "tencent", "sina", "coinbase_public"):
        assert licensing.is_accepted_risk(code) and licensing.is_exploratory_source(code)
    for code in ("b3_cotahist", "binance_public", "twse_openapi", "csv", None, "unknown"):
        assert not licensing.is_exploratory_source(code)
    assert licensing.is_blocked("b3_company_events") and not licensing.is_blocked("b3_cotahist")
    assert all(not licensing.is_blocked(p.code) for p in default_registry().all())

    class B3Events(DataProvider):
        code, name = "b3_company_events", "B3 listed companies"

        @property
        def capabilities(self):
            return ProviderCapabilities()

    with pytest.raises(ValidationError, match="BLOCKED"):
        ProviderRegistry([B3Events()])


def test_alpaca_sip_feed_stays_blocked_and_cvm_datasets_permitted():
    assert licensing.license_info("alpaca")["feeds"]["sip"].startswith("BLOCKED")
    for dataset in ("fca_cia_aberta", "ipe_cia_aberta"):
        info = licensing.dataset_license_info("cvm", dataset)
        assert info["status"] == "permitted" and "ODbL" in info["license"] and info["source"].startswith("https://")
    assert licensing.dataset_license_info("cvm", "fre_cia_aberta") is None
