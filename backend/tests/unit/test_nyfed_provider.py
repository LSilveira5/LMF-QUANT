"""New York Fed Markets Data API provider (offline). Fixtures: the first two records of real API answers
(2026-10-07; fields as published, JSON re-serialized). Other cases are built here and say so."""

import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.licensing import license_info
from lmf_quant.data.providers.base import MarketDataCapability, SeriesCapability
from lmf_quant.data.providers.nyfed import CATALOG, NYFedProvider

FIX = Path(__file__).parents[1] / "fixtures" / "nyfed"


def answering(status, body, calls=None):
    prov = NYFedProvider(rate_limit_per_minute=0)

    def get(url, params):
        if calls is not None:
            calls.append((url, dict(params)))
        if isinstance(body, str):
            return httpx.Response(status, text=body)
        return httpx.Response(status, json=body)

    prov._get = get  # noqa: SLF001
    return prov


def load(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def test_rates_are_parsed_sorted_and_unaltered():
    calls = []
    df = answering(200, load("sofr_search.json"), calls).fetch_series("SOFR", date(2024, 12, 30), date(2024, 12, 31))
    assert calls[0] == ("https://markets.newyorkfed.org/api/rates/secured/sofr/search.json",
                        {"startDate": "2024-12-30", "endDate": "2024-12-31"})
    assert df.index.strftime("%Y-%m-%d").tolist() == ["2024-12-30", "2024-12-31"]     # API is newest first
    assert df["value"].tolist() == [4.37, 4.49] and list(df.columns) == ["value"] and df.index.tz is None
    assert df.attrs["revised_values"] == 0 and "Terms of Use posted at newyorkfed.org" in df.attrs["notice"]
    effr = answering(200, load("effr_search.json")).fetch_series("EFFR", date(2024, 12, 23), date(2024, 12, 24))
    assert effr["value"].tolist() == [4.33, 4.33]


def test_empty_window_missing_value_and_revision_flag():
    assert answering(200, {"refRates": []}).fetch_series("SOFR", date(2024, 12, 25), date(2024, 12, 25)).empty
    body = load("effr_search.json")
    body["refRates"][0]["percentRate"] = None            # synthetic: an unpublished value is dropped, not filled
    body["refRates"][1]["revisionIndicator"] = "r"       # synthetic: a revised value is counted
    df = answering(200, body).fetch_series("EFFR", date(2024, 12, 23), date(2024, 12, 24))
    assert df.index.strftime("%Y-%m-%d").tolist() == ["2024-12-23"] and df.attrs["revised_values"] == 1


@pytest.mark.parametrize("status, body, match", [
    (400, "", "HTTP 400"), (503, "<html>down</html>", "HTTP 503"), (200, "<html>maintenance</html>", "unexpected"),
    (200, {"other": []}, "unexpected"), (200, {"refRates": {}}, "not a list"),
    (200, {"refRates": [{"effectiveDate": "2024-12-24", "type": "EFFR", "percentRate": 4.3}]}, "unexpected record"),
    (200, {"refRates": [{"effectiveDate": "2024-12-24", "type": "SOFR", "percentRate": "4.3"}]}, "non-numeric"),
    (200, {"refRates": [{"effectiveDate": "2024-12-24", "type": "SOFR", "percentRate": 4.3},
                        {"effectiveDate": "2024-12-24", "type": "SOFR", "percentRate": 4.3}]}, "duplicated"),
])
def test_errors_are_explicit(status, body, match):
    with pytest.raises(ProviderError, match=match):
        answering(status, body).fetch_series("SOFR", date(2024, 12, 20), date(2024, 12, 24))


def test_transport_failure_and_unknown_rate(monkeypatch):
    import lmf_quant.data.providers.nyfed as mod

    def boom(*a, **k):
        raise httpx.ConnectError("unreachable")

    monkeypatch.setattr(mod.httpx, "get", boom)
    with pytest.raises(ProviderError, match="request failed"):
        NYFedProvider(rate_limit_per_minute=0).fetch_series("SOFR", date(2024, 1, 1), date(2024, 1, 31))
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE"):
        NYFedProvider().fetch_series("ESTR", date(2024, 1, 1), date(2024, 1, 31))


def test_catalogue_capability_and_licence():
    assert {s.source_id for s in CATALOG} == {"SOFR", "BGCR", "TGCR", "EFFR", "OBFR"}
    for s in CATALOG:
        assert s.code == f"NYFED:{s.source_id}" and s.unit == "percent_per_year_act360" and s.is_accrual_rate
        assert s.publication_lag_days == 1 and s.extra["notice"] and s.extra["terms"].startswith("https://")
    prov = NYFedProvider()
    assert "DTCC" in prov.series_info("SOFR").notes and "DTCC" not in prov.series_info("EFFR").notes
    assert prov.supports(SeriesCapability) and not prov.supports(MarketDataCapability)
    lic = license_info("nyfed")
    assert lic["status"] == "permitted" and lic["confidence"] == "CONFIRMED" and lic["checked"] == "2026-10-07"
