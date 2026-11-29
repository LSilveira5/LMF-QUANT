"""US and Irish-domiciled ETFs (multi-asset blocks 5-6): fund terms on the security, trading currency
on the listing, one security with several listings, share classes of one fund.

Reference facts of the Vanguard FTSE All-World UCITS ETF were read on justETF on 2026-09-24:
* IE00BK5BQT80 = (USD) Accumulating: domicile Ireland, fund currency USD, TER 0.14%, physical
  (optimized sampling); lines include London (USD) VWRA, London (GBP) VWRP, Euronext Amsterdam
  (EUR) VWCE.
* IE00B3RBWM25 = (USD) Distributing (quarterly): lines include Euronext Amsterdam (EUR) VWRL.
So VWRA and VWRL are two SHARE CLASSES (two ISINs, two securities) of one fund - the distribution
policy is a property of the class, not of a listing. No prices are used here."""

from datetime import date

import pytest
from fastapi.testclient import TestClient

from lmf_quant.api import main as api_main
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.database.session import get_session
from tests.integration.test_api import _no_lifespan

pytestmark = pytest.mark.integration
SRC = "justETF fund profiles read 2026-09-24 (test reference data)"
ACC, DIST = "IE00BK5BQT80", "IE00B3RBWM25"
FUND = "Vanguard FTSE All-World UCITS ETF"


@pytest.fixture
def client(db_session):
    db_session.add(ProviderRow(code="csv", name="CSV import"))
    db_session.flush()
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan
    app.dependency_overrides[get_session] = lambda: (yield db_session)
    with TestClient(app) as c:
        yield c


def _security(c, isin, name):
    r = c.post("/securities", json={"isin": isin, "name": name, "domicile_country": "IE", "fund_currency": "USD",
                                     "classification": "ETF", "classification_source": SRC, "source": SRC})
    assert r.status_code == 201, r.text
    return r.json()["security_id"]


def _terms(c, sid, policy, **extra):
    body = {"valid_from": "2026-09-24", "source": SRC, "fund_group": FUND, "issuer": "Vanguard", "ucits": True,
            "benchmark": "FTSE All-World", "distribution_policy": policy, "replication_method": "PHYSICAL_SAMPLING",
            "expense_ratio": 0.0014, **extra}
    r = c.post(f"/securities/{sid}/fund-terms", json=body)
    assert r.status_code == 201, r.text
    return r.json()


def _listing(c, ticker, venue, ccy, isin):
    r = c.post("/listings", json={"ticker": ticker, "venue": venue, "currency": ccy, "instrument_type": "ETF",
                                   "isin": isin, "source": SRC})
    assert r.status_code == 201, r.text
    return r.json()


def test_one_irish_security_many_listings(client):
    c = client
    sid = _security(c, ACC, f"{FUND} (USD) Accumulating")
    _terms(c, sid, "ACC")
    vwra = _listing(c, "VWRA", "XLON", "USD", ACC)
    vwce = _listing(c, "VWCE", "XAMS", "EUR", ACC)
    vwrp = _listing(c, "VWRP", "XLON", "GBp", ACC)
    assert vwra["security"]["security_id"] == vwce["security"]["security_id"] == vwrp["security"]["security_id"] == sid
    # domicile is Ireland at the security; the listing venues are London and Amsterdam - no "Irish exchange"
    assert vwra["security"]["domicile_country"] == "IE" and vwra["security"]["fund_currency"] == "USD"
    assert (vwra["venue"], vwra["listing_country"], vwra["trading_currency"]) == ("XLON", "GB", "USD")
    assert (vwce["venue"], vwce["listing_country"], vwce["trading_currency"]) == ("XAMS", "NL", "EUR")
    assert (vwrp["trading_currency"], vwrp["price_scale"]) == ("GBP", 0.01)      # pence line
    # the API resolves each line, and a ticker shared by nothing else resolves without the MIC
    for key in ("VWRA:XLON", "VWCE:XAMS", "VWRA"):
        r = c.get(f"/assets/{key}/identity")
        assert r.status_code == 200 and r.json()["security"]["isin"] == ACC
    sec = c.get(f"/securities/by-isin/{ACC}").json()
    assert sorted(x["key"] for x in sec["listings"]) == ["VWCE:XAMS", "VWRA:XLON", "VWRP:XLON"]
    assert sec["fund_terms"]["distribution_policy"] == "ACC" and sec["fund_terms"]["expense_ratio"] == 0.0014


def test_accumulating_and_distributing_are_two_classes_of_one_fund(client):
    c = client
    acc = _security(c, ACC, f"{FUND} (USD) Accumulating")
    dist = _security(c, DIST, f"{FUND} (USD) Distributing")
    _terms(c, acc, "ACC")
    _terms(c, dist, "DIST", distribution_frequency="QUARTERLY")
    vwra = _listing(c, "VWRA", "XLON", "USD", ACC)
    vwrl = _listing(c, "VWRL", "XAMS", "EUR", DIST)
    assert vwra["security"]["security_id"] != vwrl["security"]["security_id"]      # different share classes
    assert vwra["security"]["fund_terms"]["distribution_policy"] == "ACC"
    assert vwrl["security"]["fund_terms"]["distribution_policy"] == "DIST"
    view = c.get(f"/securities/{acc}").json()
    assert view["share_classes_of_same_fund"] == [{"security_id": dist, "isin": DIST,
                                                  "name": f"{FUND} (USD) Distributing",
                                                  "distribution_policy": "DIST"}]


def test_fund_terms_are_optional_point_in_time_and_validated(client):
    c = client
    sid = _security(c, ACC, FUND)
    assert c.get(f"/securities/{sid}").json()["fund_terms"] is None          # no metadata needed for prices
    _terms(c, sid, "ACC", expense_ratio=0.0022, valid_from="2019-07-23")
    _terms(c, sid, "ACC")
    hist = c.get(f"/securities/{sid}").json()["fund_terms_history"]
    assert [(h["valid_from"], h["expense_ratio"]) for h in hist] == [("2019-07-23", 0.0022), ("2026-09-24", 0.0014)]
    assert c.post(f"/securities/{sid}/fund-terms", json={"valid_from": "2026-01-01", "source": SRC,
                                                        "expense_ratio": 14}).status_code == 422   # a fraction
    assert c.post(f"/securities/{sid}/fund-terms", json={"valid_from": "2026-01-01", "source": SRC,
                                                        "distribution_policy": "MONTHLY"}).status_code == 422
    assert c.post("/securities", json={"isin": ACC, "source": SRC}).json()["security_id"] == sid   # no duplicate


def test_us_etf_fund_currency_and_listing_currency_are_separate(client):
    c = client
    r = c.post("/securities", json={"name": "US ETF (synthetic)", "domicile_country": "US", "fund_currency": "USD",
                                     "source": "synthetic"})
    sid = r.json()["security_id"]
    c.post(f"/securities/{sid}/fund-terms", json={"valid_from": "2020-01-01", "source": "synthetic", "ucits": False,
                                                  "distribution_policy": "DIST", "issuer": "Issuer X"})
    line = c.post("/listings", json={"ticker": "ETFQ", "venue": "ARCX", "currency": "USD", "instrument_type": "ETF",
                                      "security_id": sid, "source": "synthetic"}).json()
    assert (line["venue"], line["calendar"], line["listing_country"]) == ("ARCX", "XNYS", "US")
    assert line["security"]["fund_terms"]["ucits"] is False


def test_csv_import_links_the_listing_to_its_security_by_isin(client):
    c = client
    sid = _security(c, ACC, FUND)
    csv = b"Date,Open,High,Low,Close,Volume\n2026-09-21,1,1,1,1,10\n2026-09-22,1,1,1,1,10\n"
    r = c.post("/data/import/structured", files={"file": ("vwra.csv", csv)},
               data={"ticker": "VWRA", "venue": "XLON", "currency": "USD", "instrument_type": "ETF",
                     "source": "synthetic test export", "isin": ACC})
    assert r.status_code == 201, r.text
    assert c.get("/assets/VWRA:XLON/identity").json()["security"]["security_id"] == sid
    # a listing registered first without prices takes the CSV as its source later
    _listing(c, "VWCE", "XAMS", "EUR", ACC)
    r = c.post("/data/import/structured", files={"file": ("vwce.csv", csv)},
               data={"ticker": "VWCE", "venue": "XAMS", "currency": "EUR", "instrument_type": "ETF",
                     "source": "synthetic test export"})
    assert r.status_code == 201 and r.json()["rows_written"] == 2
    assert date.fromisoformat(r.json()["report"]["last"]) == date(2026, 9, 22)
