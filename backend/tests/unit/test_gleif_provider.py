"""GLEIF provider (offline). Fixture: the real API record of Petrobras (2026-10-07, attributes trimmed to the fields
used). Other cases are built here and say so."""

import json
from pathlib import Path

import httpx
import pytest

from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.licensing import license_info
from lmf_quant.data.providers.base import IdentifierMappingCapability, MarketDataCapability, SeriesCapability
from lmf_quant.data.providers.gleif import GLEIFProvider, format_cnpj, lei_checksum_ok

FIX = Path(__file__).parents[1] / "fixtures" / "gleif" / "petrobras_cnpj.json"


def payload():
    return json.loads(FIX.read_text(encoding="utf-8"))


def answering(status, body, calls=None):
    prov = GLEIFProvider(rate_limit_per_minute=0)

    def get(url, params):
        if calls is not None:
            calls.append(dict(params))
        return httpx.Response(status, text=body) if isinstance(body, str) else httpx.Response(status, json=body)

    prov._get = get  # noqa: SLF001
    return prov


def test_lei_is_found_by_the_exact_formatted_cnpj_and_authority():
    calls = []
    recs = answering(200, payload(), calls).leis_for_cnpj("33000167000101")
    assert calls[0]["filter[entity.registeredAs]"] == "33.000.167/0001-01"
    assert [r.lei for r in recs] == ["5493000J801JZRCMFE49"]
    r = recs[0]
    assert r.registration_authority == "RA000681" and r.jurisdiction == "BR" and r.registration_status == "ISSUED"
    assert str(r.initial_registration) == "2013-05-27" and r.golden_copy == "2026-10-07T08:00:00Z"


def test_records_of_another_authority_or_jurisdiction_are_ignored():
    p = payload()
    p["data"][0]["attributes"]["entity"]["registeredAt"]["id"] = "RA999999"     # synthetic
    assert answering(200, p).leis_for_cnpj("33000167000101") == []
    p = payload()
    p["data"][0]["attributes"]["entity"]["jurisdiction"] = "US"                  # synthetic
    assert answering(200, p).leis_for_cnpj("33000167000101") == []


def test_errors_and_validation():
    for status, body, match in [(500, "x", "HTTP 500"), (200, "<html/>", "non-JSON"),
                                (200, {"data": [{}]}, "payload")]:
        with pytest.raises(ProviderError, match=match):
            answering(status, body).leis_for_cnpj("33000167000101")
    bad = payload()
    bad["data"][0]["attributes"]["lei"] = "5493000J801JZRCMFE48"                # synthetic: wrong check digits
    with pytest.raises(ProviderError, match="check digits"):
        answering(200, bad).leis_for_cnpj("33000167000101")
    many = payload()
    many["meta"]["pagination"]["total"] = 80                                     # synthetic: more than one page
    with pytest.raises(ProviderError, match="more than one page"):
        answering(200, many).leis_for_cnpj("33000167000101")
    with pytest.raises(DataUnavailableError):
        format_cnpj("33.000.167/0001-01")
    assert format_cnpj("33000167000101") == "33.000.167/0001-01"
    assert lei_checksum_ok("549300CTUU1RFXHQJE44") and not lei_checksum_ok("549300CTUU1RFXHQJE45")


def test_capability_and_licence():
    prov = GLEIFProvider()
    assert prov.supports(IdentifierMappingCapability)
    assert not prov.capabilities.identifier_mapping.temporal_resolution
    assert not prov.supports(SeriesCapability) and not prov.supports(MarketDataCapability)
    lic = license_info("gleif")
    assert lic["confidence"] == "CONFIRMED" and "CC0" in lic["terms"]
