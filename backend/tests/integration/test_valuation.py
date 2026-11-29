"""Phase C, block 16: valuation multiples crossing market data and point-in-time fundamentals. SYNTHETIC data."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.fundamentals import pit
from lmf_quant.fundamentals.cvm import CVMOpenDataProvider
from lmf_quant.fundamentals.sec import SECEdgarProvider
from lmf_quant.fundamentals.valuation import ListingPrices, corporate_action_coverage, valuation
from lmf_quant.fundamentals.view import FundamentalsView
from lmf_quant.services import fundamentals as svc
from tests import cvm_files as C
from tests.fundamentals_world import cvm_industrial, sec_filer

pytestmark = pytest.mark.integration
ACC = "0000777777-26-000010"
SPLIT = pd.Timestamp("2026-04-01", tz="UTC")


def us_prices(splits=True, dividends=True, start="2025-01-01") -> ListingPrices:
    """Raw price 100 until the 2:1 split of 2026-04-01, 50 after; stored on the provider basis (split-adjusted):
    50 throughout. Dividends 0.5 per share (provider basis) on 2025-06-02 and 2025-12-01."""
    idx = pd.bdate_range(start, "2026-09-30", tz="UTC")
    b = pd.DataFrame({"open": 50.0, "high": 50.0, "low": 50.0, "close": 50.0, "adj_close": np.nan, "volume": 1e6,
                      "dividends": 0.0, "split_ratio": 1.0}, index=idx)
    for d in ("2025-06-02", "2025-12-01"):
        if pd.Timestamp(d, tz="UTC") in b.index:
            b.loc[pd.Timestamp(d, tz="UTC"), "dividends"] = 0.5
    b.loc[SPLIT, "split_ratio"] = 2.0
    return ListingPrices("VALX:XNYS", "USD", "alpaca", b, splits, dividends, "test source")


@pytest.fixture
def sec_facts(db_session, tmp_path):
    raw = sec_filer("777777", "777777777", "VALCO INC", [dict(fy=2025, accepted="2026-02-20T15:00:00.000Z",
                    ebit=1_000.0, da=200.0, tax=200.0, pretax=800.0, equity=3_000.0, debt=2_000.0, cash=500.0)],
                    shares=[("2026-01-20", "2026-02-20", ACC, 1_000_000.0)])
    out = svc.ingest_sec_company(db_session, SECEdgarProvider(user_agent="lmf-quant t@example.org"), raw=raw,
                                 data_dir=str(tmp_path))
    return pit.load_company_facts(db_session, out["company_id"])


def test_market_cap_uses_the_traded_close_and_splits_since_the_share_count(sec_facts):
    L = us_prices()
    before = valuation(sec_facts, L, "market_cap", date(2026, 3, 2))           # before the split
    assert (before.shares, before.traded_close, before.value) == (1_000_000.0, 100.0, 100_000_000.0)
    after = valuation(sec_facts, L, "market_cap", date(2026, 5, 1))            # after the 2:1 split
    assert (after.shares, after.traded_close, after.value) == (2_000_000.0, 50.0, 100_000_000.0)
    assert any(c.get("term") == "splits_since_count" for c in after.components)
    assert after.shares_date == date(2026, 1, 20)
    src = {c.get("source_concept") for c in after.components}
    assert "EntityCommonStockSharesOutstanding" in src


def test_ev_ebitda_crosses_the_last_fundamentals_and_the_price_of_the_day(sec_facts):
    r = valuation(sec_facts, us_prices(), "ev_ebitda", date(2026, 3, 2))
    assert r.status == "available"
    assert r.value == pytest.approx((100_000_000.0 + (2_000.0 - 500.0)) / (1_000.0 + 200.0))
    parts = {c["part"] for c in r.components}
    assert parts == {"market_cap", "net_debt", "minority_interest", "ebitda"}
    assert any(c.get("note", "").startswith("not reported") for c in r.components if c["part"] == "minority_interest")
    ev = valuation(sec_facts, us_prices(), "enterprise_value", date(2026, 3, 2))
    assert ev.value == pytest.approx(100_000_000.0 + 1_500.0)


def test_no_value_before_the_filing_is_available(sec_facts):
    r = valuation(sec_facts, us_prices(), "ev_ebitda", date(2026, 2, 19))       # 10-K accepted 2026-02-20
    assert r.status == "unavailable" and "DATA NOT AVAILABLE" in r.reason


@pytest.mark.parametrize("prices,as_of,words", [
    (dict(splits=False), date(2026, 3, 2), "split"),                              # e.g. COTAHIST raw prices
    (dict(), date(2026, 9, 1), "older than 200 days"),                            # stale share count
    (dict(start="2026-02-02"), date(2026, 3, 2), "does not reach the share-count date"),
])
def test_unreliable_share_counts_are_data_not_available(sec_facts, prices, as_of, words):
    r = valuation(sec_facts, us_prices(**prices), "ev_ebitda", as_of)
    assert r.status == "unavailable" and words in r.reason and r.value is None


def test_dividend_yield(sec_facts):
    r = valuation(sec_facts, us_prices(), "dividend_yield", date(2026, 3, 2))
    assert r.value == pytest.approx(1.0 / 50.0) and len([c for c in r.components if c["part"] == "dividends"]) == 2
    assert valuation(None, us_prices(dividends=False), "dividend_yield", date(2026, 3, 2)).status == "unavailable"
    short = valuation(None, us_prices(start="2025-09-01"), "dividend_yield", date(2026, 3, 2))
    assert short.status == "unavailable" and "window" in short.reason


def _cvm_with_capital(db_session, tmp_path, pn):
    raw = cvm_industrial()
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw.content)) as zin, zipfile.ZipFile(buf, "w") as zout:
        for n in zin.namelist():
            zout.writestr(n, zin.read(n))
        zout.writestr("dfp_cia_aberta_composicao_capital_2025.csv",
                      C._csv(C.CAPITAL_COLS, [C.capital("2025-12-31", 1, 1_000_000, pn, on_treasury=50_000)]))
    raw.content = buf.getvalue()
    svc.ingest_financials(db_session, CVMOpenDataProvider(), raw, "DFP", data_dir=str(tmp_path))
    return pit.load_company_facts(db_session, svc.company_by_tax_id(db_session, "12345678000195").id)


def brl(prices: ListingPrices) -> ListingPrices:
    return ListingPrices("TSTB3:BVMF", "BRL", "csv", prices.bars, True, True, "test")


def test_cvm_single_class_market_cap_and_multi_class_refused(db_session, tmp_path):
    facts = _cvm_with_capital(db_session, tmp_path, pn=0)
    mc = valuation(facts, brl(us_prices()), "market_cap", date(2026, 4, 20))
    assert mc.status == "available" and mc.shares == pytest.approx(2 * 950_000)        # split on 2026-04-01
    assert {c.get("source_concept") for c in mc.components} >= {"QT_ACAO_TOTAL_CAP_INTEGR", "QT_ACAO_TOTAL_TESOURO"}
    usd = valuation(facts, us_prices(), "ev_ebitda", date(2026, 4, 20))
    assert usd.status == "unavailable" and "BRL" in usd.reason                          # currency mismatch


def test_cvm_multi_class_is_refused(db_session, tmp_path):
    facts = _cvm_with_capital(db_session, tmp_path, pn=400_000)
    r = valuation(facts, brl(us_prices()), "market_cap", date(2026, 4, 20))
    assert r.status == "unavailable" and "several share classes" in r.reason


def test_corporate_action_coverage():
    assert corporate_action_coverage("b3_cotahist", {})[:2] == (False, False)
    assert corporate_action_coverage("alpaca", {})[:2] == (True, True)
    ok = {"csv_sources": [{"corporate_actions": {"splits": True, "dividends": True}}]}
    assert corporate_action_coverage("csv", ok)[:2] == (True, True)
    assert corporate_action_coverage("csv", {"csv_sources": [{"sha256": "x"}]})[:2] == (False, False)   # older import


def test_view_refuses_look_ahead_and_logs_what_it_used(sec_facts):
    view = FundamentalsView({"VALX:XNYS": {"company_id": 1, "tax_id": "x", "tax_id_type": "EIN"}}, {1: sec_facts},
                            {"VALX:XNYS": us_prices()}, max_as_of=date(2026, 6, 30))
    assert view.value("VALX:XNYS", "roic", date(2026, 3, 2)) == pytest.approx(1_000 * 0.75 / (3_000 + 1_500))
    assert view.value("VALX:XNYS", "ev_ebitda", date(2026, 3, 2)) is not None
    with pytest.raises(Exception, match="Look-ahead refused"):
        view.value("VALX:XNYS", "roic", date(2026, 7, 1))
    fold = view.truncate(pd.Timestamp("2026-03-31", tz="UTC"))
    with pytest.raises(Exception, match="Look-ahead refused"):
        fold.value("VALX:XNYS", "roic", date(2026, 4, 1))
    photo = view.photo()
    assert [(p["metric"], p["as_of"]) for p in photo] == [("ev_ebitda", "2026-03-02"), ("roic", "2026-03-02")]
    assert all(p["sources"] for p in photo)
