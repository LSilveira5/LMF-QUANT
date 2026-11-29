"""OpenFIGI provider (offline). Answers below have the real v3 mapping shape observed on 2026-10-07 (IBM on XNYS:
one FIGI; PETR4 on BVMF: two FIGIs); descriptive fields trimmed."""

import httpx
import pytest

from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.licensing import license_info
from lmf_quant.data.providers.base import IdentifierMappingCapability, SeriesCapability
from lmf_quant.data.providers.openfigi import OpenFIGIProvider

IBM = [{"data": [{"figi": "BBG000BLNQ16", "ticker": "IBM", "exchCode": "UN", "compositeFIGI": "BBG000BLNNH6",
                  "securityType": "Common Stock"}]}]
PETR = [{"data": [{"figi": "BBG000BF4RP2", "ticker": "PETR4", "exchCode": "BS", "compositeFIGI": "BBG000BF4R45"},
                  {"figi": "BBG000BF4T78", "ticker": "PETR4", "exchCode": "BN", "compositeFIGI": "BBG000BF4R45"}]}]


def answering(status, body, calls=None, key=None):
    prov = OpenFIGIProvider(api_key=key or "")

    def post(jobs):
        if calls is not None:
            calls.append(jobs)
        return httpx.Response(status, text=body) if isinstance(body, str) else httpx.Response(status, json=body)

    prov._post = post  # noqa: SLF001
    return prov


def test_mapping_job_and_answers():
    calls = []
    out = answering(200, IBM, calls).map_isin_on_mic("us4592001014", "xnys")
    assert calls[0] == [{"idType": "ID_ISIN", "idValue": "US4592001014", "micCode": "XNYS"}]
    assert [m.figi for m in out] == ["BBG000BLNQ16"]
    assert [m.figi for m in answering(200, PETR).map_isin_on_mic("BRPETRACNPR6", "BVMF")] == ["BBG000BF4RP2",
                                                                                               "BBG000BF4T78"]
    assert answering(200, [{"warning": "No identifier found."}]).map_isin_on_mic("BRPETRACNPR6", "XNYS") == []


@pytest.mark.parametrize("status, body, match", [
    (429, "Too Many Requests", "HTTP 429"), (200, "<html/>", "unexpected"), (200, [], "unexpected"),
    (200, [{"error": "Invalid idValue format."}], "mapping error"), (200, [{"x": 1}], "unexpected"),
    (200, [{"data": [{"figi": "NOTAFIGI"}]}], "invalid FIGI"),
])
def test_errors_are_explicit(status, body, match):
    with pytest.raises(ProviderError, match=match):
        answering(status, body).map_isin_on_mic("US4592001014", "XNYS")


def test_inputs_validated_and_key_never_required():
    with pytest.raises(DataUnavailableError):
        OpenFIGIProvider(api_key="").map_isin_on_mic("IBM", "XNYS")
    with pytest.raises(DataUnavailableError):
        OpenFIGIProvider(api_key="").map_isin_on_mic("US4592001014", "NYSE1")
    prov = OpenFIGIProvider(api_key="")
    assert prov.is_configured() and prov.capabilities.rate_limit_per_minute == 25
    assert OpenFIGIProvider(api_key="k").capabilities.rate_limit_per_minute == 250


def test_key_header_only_when_configured(monkeypatch):
    import lmf_quant.data.providers.openfigi as mod

    seen = []
    monkeypatch.setattr(mod.httpx, "post", lambda url, json, headers, timeout: seen.append(headers) or
                        httpx.Response(200, json=IBM))
    OpenFIGIProvider(api_key="").map_isin_on_mic("US4592001014", "XNYS")
    OpenFIGIProvider(api_key="secret-key").map_isin_on_mic("US4592001014", "XNYS")
    assert "X-OPENFIGI-APIKEY" not in seen[0] and seen[1]["X-OPENFIGI-APIKEY"] == "secret-key"


def test_capability_and_licence():
    prov = OpenFIGIProvider(api_key="")
    assert prov.supports(IdentifierMappingCapability) and not prov.capabilities.identifier_mapping.temporal_resolution
    assert not prov.supports(SeriesCapability)
    lic = license_info("openfigi")
    assert lic["confidence"] == "CONFIRMED" and "public domain" in lic["terms"]
