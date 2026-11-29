from lmf_quant.data.licensing import (
    PROVIDER_LICENSES,
    is_accepted_risk,
    is_exploratory_source,
    is_not_licensed,
    license_info,
)


def test_cvm_ipe_dataset_licence_is_confirmed_and_scoped_to_the_index():
    from lmf_quant.data.licensing import dataset_license_info

    info = dataset_license_info("cvm", "ipe_cia_aberta")
    assert info["status"] == "permitted" and info["confidence"] == "CONFIRMED"
    assert "ODbL" in info["license"] and info["source"].endswith("/dataset/cia_aberta-doc-ipe")
    assert "NOT part of the dataset licence" in info["terms"] and "no PDF" in info["decision"]
    assert dataset_license_info("cvm", "fre_cia_aberta") is None   # a licence is not generalised to sibling datasets
    info["status"] = "x"                                            # a copy is returned
    assert dataset_license_info("cvm", "ipe_cia_aberta")["status"] == "permitted"


def test_yahoo_is_accepted_risk_and_others_are_recorded():
    """Policy 2026-10-09: Yahoo's terms stay restrictive; the LMF accepted the risk for internal academic use."""
    info = license_info("yahoo")
    assert info["status"] == "accepted_risk_internal" and info["checked"] == "2026-10-09"
    assert info["previous_status"] == "not_licensed_institutional"
    assert "<responsavel>" in info["accepted_by"] and "no redistribution" in info["decision"]
    assert is_accepted_risk("yahoo") and is_exploratory_source("yahoo") and not is_not_licensed("yahoo")
    assert not is_exploratory_source("b3_cotahist") and not is_exploratory_source("binance_public")
    assert not is_exploratory_source(None) and not is_accepted_risk("unknown")
    assert not is_not_licensed("b3_cotahist") and not is_not_licensed(None) and not is_not_licensed("unknown")
    info = license_info("b3_cotahist")
    assert info["status"] == "academic_use_assumed" and info["checked"] == "2026-09-24"
    assert license_info("unknown") is None


def test_every_entry_states_terms_and_decision():
    allowed = {"permitted", "academic_use_assumed", "per_series", "not_reviewed", "user_supplied",
               "not_licensed_institutional", "accepted_risk_internal", "sandbox_only", "blocked"}
    for code, e in PROVIDER_LICENSES.items():
        assert e["status"] in allowed and e["terms"] and e["decision"], code


def test_b3_company_events_is_blocked_and_never_registered():
    """B3.6.6 D1 / D5 (2026-10-18): B3's listed-companies endpoints are BLOCKED for automated use; the registry refuses
    any provider under that code."""
    import pytest

    from lmf_quant.core.errors import ValidationError
    from lmf_quant.data.licensing import is_blocked
    from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities
    from lmf_quant.data.registry import ProviderRegistry, default_registry

    info = license_info("b3_company_events")
    assert info["status"] == "blocked" and "D5" in info["decision"] and "R1" in info["terms"]
    assert is_blocked("b3_company_events") and not is_blocked("b3_cotahist") and not is_blocked(None)
    assert not is_exploratory_source("b3_company_events")
    assert all(not is_blocked(p.code) for p in default_registry().all())

    class B3Events(DataProvider):
        code, name = "b3_company_events", "B3 listed companies"

        @property
        def capabilities(self):
            return ProviderCapabilities()

    with pytest.raises(ValidationError, match="BLOCKED"):
        ProviderRegistry([B3Events()])
