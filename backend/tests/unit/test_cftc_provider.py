"""CFTC Commitments of Traders provider (offline). Fixture: a real SODA answer (2026-10-07, gold open interest,
December 2024). Other cases are built here and say so."""

import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.licensing import license_info
from lmf_quant.data.providers.base import MarketDataCapability, SeriesCapability
from lmf_quant.data.providers.cftc import CATALOG, CFTCProvider

FIX = Path(__file__).parents[1] / "fixtures" / "cftc" / "gold_oi_2024_12.json"
SID = "6dca-aqww/088691/open_interest_all"


def answering(status, body, calls=None):
    prov = CFTCProvider(rate_limit_per_minute=0)

    def get(url, params):
        if calls is not None:
            calls.append((url, dict(params)))
        return httpx.Response(status, text=body) if isinstance(body, str) else httpx.Response(status, json=body)

    prov._get = get  # noqa: SLF001
    return prov


def test_positions_are_parsed_as_published_on_the_as_of_date():
    calls = []
    df = answering(200, json.loads(FIX.read_text()), calls).fetch_series(SID, date(2024, 12, 1), date(2024, 12, 31))
    url, params = calls[0]
    assert url == "https://publicreporting.cftc.gov/resource/6dca-aqww.json"
    assert params["$select"] == "report_date_as_yyyy_mm_dd,open_interest_all"
    assert "cftc_contract_market_code='088691'" in params["$where"] and "2024-12-31T00:00:00" in params["$where"]
    assert df.index.strftime("%Y-%m-%d").tolist() == ["2024-12-03", "2024-12-10", "2024-12-17", "2024-12-24",
                                                       "2024-12-31"]                        # Tuesdays (as-of)
    assert df["value"].tolist() == [462040.0, 483346.0, 466571.0, 454646.0, 458584.0]
    assert "as_of + 6" in df.attrs["availability_rule"]


def test_missing_values_are_dropped_and_errors_are_explicit():
    rows = json.loads(FIX.read_text())
    del rows[1]["open_interest_all"]                         # synthetic: Socrata omits null columns
    assert len(answering(200, rows).fetch_series(SID, date(2024, 12, 1), date(2024, 12, 31))) == 4
    assert answering(200, []).fetch_series(SID, date(2024, 12, 1), date(2024, 12, 2)).empty
    for status, body, match in [(400, '{"message":"no-such-column"}', "HTTP 400"), (200, "<html/>", "unexpected"),
                                (200, {"a": 1}, "unexpected"), (200, [{"x": 1}], "unexpected record"),
                                (200, [{"report_date_as_yyyy_mm_dd": "2024-12-03T00:00:00.000",
                                        "open_interest_all": "n/a"}], "non-numeric"),
                                (200, [rows[0], rows[0]], "duplicated")]:
        with pytest.raises(ProviderError, match=match):
            answering(status, body).fetch_series(SID, date(2024, 12, 1), date(2024, 12, 31))


@pytest.mark.parametrize("sid", ["088691", "6dca-aqww/088691", "6dca-aqww/0886'1/open_interest_all",
                                 "6dca-aqww/088691/open interest", "x/088691/open_interest_all"])
def test_ids_are_validated_before_any_query(sid):
    with pytest.raises(DataUnavailableError):
        CFTCProvider().fetch_series(sid, date(2024, 1, 1), date(2024, 1, 31))


def test_catalogue_pit_metadata_capability_and_licence():
    assert len(CATALOG) == 15 and len({s.code for s in CATALOG}) == 15
    for s in CATALOG:
        assert s.code == s.code.upper() and len(s.code) <= 60 and s.publication_lag_days == 6
        assert s.frequency.value == "W" and s.unit == "contracts" and "CFTC" in s.extra["attribution"]
    prov = CFTCProvider()
    assert prov.supports(SeriesCapability) and not prov.supports(MarketDataCapability)
    lic = license_info("cftc")
    assert lic["status"] == "permitted" and lic["confidence"] == "CONFIRMED" and "public domain" in lic["terms"]
