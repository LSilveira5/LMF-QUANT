"""Registering a US listing through the Alpaca provider and ingesting its bars (no network: the
provider answers with canned pages shaped as in the Alpaca docs). SYNTHETIC values."""

import json
from datetime import date

import pandas as pd
import pytest
from sqlalchemy import select

from lmf_quant.api.schemas import AssetCreate
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import DataIngestion
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services.assets import register_asset
from tests.unit.test_alpaca import ACTIONS, BARS, FakeAlpaca

pytestmark = pytest.mark.integration


@pytest.fixture
def env(db_session):
    db_session.add(ProviderRow(code="alpaca", name="Alpaca"))
    db_session.flush()
    prov = FakeAlpaca(BARS, ACTIONS, asset={"symbol": "XYZ", "name": "XYZ Trust", "class": "us_equity",
                                             "exchange": "ARCA", "status": "active"})
    return db_session, ProviderRegistry([prov])


def test_listing_exchange_is_the_venue_and_alpaca_only_the_provider(env):
    s, reg = env
    a, merged = register_asset(s, AssetCreate(symbol="XYZ", provider="alpaca", asset_class=AssetClass.ETF), reg)
    assert not merged
    assert (a.exchange, a.calendar, a.listing_country, a.currency) == ("ARCX", "XNYS", "US", "USD")
    assert a.provider.code == "alpaca" and a.instrument_type == "ETF"
    assert a.instrument_type_source.startswith("user")        # Alpaca does not say stock vs ETF


def test_without_a_stated_type_the_listing_is_not_guessed(env):
    s, reg = env
    a, _ = register_asset(s, AssetCreate(symbol="XYZ", provider="alpaca"), reg)
    assert (a.asset_class, a.instrument_type) == ("other", "OTHER")
    assert "stock vs ETF not given" in a.instrument_type_source


def test_ingestion_records_feed_and_unapplied_actions(env):
    s, reg = env
    a, _ = register_asset(s, AssetCreate(symbol="XYZ", provider="alpaca", asset_class=AssetClass.ETF), reg)
    svc = MarketDataService(s, reg, today=date(2024, 6, 20))
    bars = svc.get_bars(a, Frequency.D1, date(2024, 6, 10), date(2024, 6, 14))
    assert len(bars) == 4 and bars.loc["2024-06-13", "split_ratio"].item() == 4.0
    ing = s.scalars(select(DataIngestion).where(DataIngestion.asset_id == a.id)).one()
    assert "feed=iex" in ing.transformation and "spin_off" in ing.transformation
    with pytest.raises(DataUnavailableError, match="2020-07-27"):     # iex feed: continuous only from then
        svc.get_bars(a, Frequency.D1, date(2015, 1, 2), date(2015, 3, 31))


# --- feed change iex -> sip (decision 2026-10-16): IEX and SIP bars are never mixed in one series -----------------

def _pages(volume):
    from tests.unit.test_alpaca import bar
    return {"0": {"bars": {"XYZ": [bar("2024-06-10T04:00:00Z", 100.0, volume),
                                   bar("2024-06-11T04:00:00Z", 101.0, volume),
                                   bar("2024-06-13T04:00:00Z", 102.0, volume)]}, "next_page_token": None}}


NO_ACTIONS = {"0": {"corporate_actions": {}, "next_page_token": None}}
ASSET = {"symbol": "XYZ", "name": "XYZ Corp", "class": "us_equity", "exchange": "NASDAQ", "status": "active"}


def _ingestions(s, asset_id):
    return s.scalars(select(DataIngestion).where(DataIngestion.asset_id == asset_id)
                     .order_by(DataIngestion.id)).all()


@pytest.mark.parametrize("legacy_lineage", [False, True])
def test_feed_change_refreshes_the_whole_history_on_the_new_feed(db_session, legacy_lineage):
    from lmf_quant.database import repositories as repo
    s = db_session
    s.add(ProviderRow(code="alpaca", name="Alpaca"))
    s.flush()
    iex = FakeAlpaca(_pages(1_000), NO_ACTIONS, asset=ASSET, feed="iex")
    a, _ = register_asset(s, AssetCreate(symbol="XYZ", provider="alpaca", asset_class=AssetClass.EQUITY),
                          ProviderRegistry([iex]))
    svc = MarketDataService(s, ProviderRegistry([iex]), today=date(2024, 6, 20))
    svc.ensure_bars(a, Frequency.D1, date(2024, 6, 10), date(2024, 6, 12))
    (ing,) = _ingestions(s, a.id)
    assert "dataset_basis=alpaca feed=iex" in ing.transformation
    if legacy_lineage:            # lineage written before the basis token (2026-09-24 .. 2026-10-15)
        ing.transformation = "alpaca feed=iex, adjustment=raw + corporate actions applied here"
        s.flush()

    sip = FakeAlpaca(_pages(50_000), NO_ACTIONS, asset=ASSET, feed="sip")
    summary = MarketDataService(s, ProviderRegistry([sip]), today=date(2024, 6, 20)).ensure_bars(
        a, Frequency.D1, date(2024, 6, 12), date(2024, 6, 14))
    assert summary.full_refresh
    # ONE download over the whole stored span + the request; never only the missing gap on top of IEX bars
    bar_calls = [c[1] for c in sip.calls if c[0].endswith("/v2/stocks/bars")]
    assert [(c["start"], c["feed"]) for c in bar_calls] == [("2024-06-10", "sip")]
    bars = repo.load_bars(s, a.id, "1d")
    assert bars["volume"].tolist() == [50_000.0, 50_000.0, 50_000.0]        # no IEX volume left
    (ing,) = _ingestions(s, a.id)                                              # the IEX lineage was replaced
    assert ing.transformation.startswith("alpaca feed=sip") and "dataset_basis=alpaca feed=sip" in ing.transformation
    was = "alpaca feed=iex" if legacy_lineage else "alpaca feed=iex actions=v2"
    assert f"dataset basis changed ({was} -> alpaca feed=sip actions=v2)" in ing.transformation
    assert (ing.requested_start, ing.requested_end) == (date(2024, 6, 10), date(2024, 6, 14))
    (src,) = [r for r in repo.asset_sources(s, a) if r.role == "primary"]
    assert src.metadata_["dataset_basis"] == "alpaca feed=sip actions=v2"

    # same feed again: nothing is refreshed or downloaded
    again = FakeAlpaca(_pages(50_000), NO_ACTIONS, asset=ASSET, feed="sip")
    summary = MarketDataService(s, ProviderRegistry([again]), today=date(2024, 6, 20)).ensure_bars(
        a, Frequency.D1, date(2024, 6, 10), date(2024, 6, 14))
    assert not summary.full_refresh and not [c for c in again.calls if c[0].endswith("/v2/stocks/bars")]


def test_back_to_iex_never_claims_sip_coverage_before_2020_07_27(db_session):
    from lmf_quant.database import repositories as repo
    from tests.unit.test_alpaca import bar
    s = db_session
    s.add(ProviderRow(code="alpaca", name="Alpaca"))
    s.flush()
    sip_pages = {"0": {"bars": {"XYZ": [bar("2019-06-10T04:00:00Z", 50.0, 9_000),
                                        bar("2021-06-10T04:00:00Z", 60.0, 9_000)]}, "next_page_token": None}}
    sip = FakeAlpaca(sip_pages, NO_ACTIONS, asset=ASSET, feed="sip")
    a, _ = register_asset(s, AssetCreate(symbol="XYZ", provider="alpaca", asset_class=AssetClass.EQUITY),
                          ProviderRegistry([sip]))
    MarketDataService(s, ProviderRegistry([sip]), today=date(2021, 6, 20)).ensure_bars(
        a, Frequency.D1, date(2019, 6, 1), date(2021, 6, 11))
    iex_pages = {"0": {"bars": {"XYZ": [bar("2021-06-10T04:00:00Z", 60.0, 300)]}, "next_page_token": None}}
    iex = FakeAlpaca(iex_pages, NO_ACTIONS, asset=ASSET, feed="iex")
    summary = MarketDataService(s, ProviderRegistry([iex]), today=date(2021, 6, 20)).ensure_bars(
        a, Frequency.D1, date(2021, 6, 1), date(2021, 6, 11))
    assert summary.full_refresh
    (ing,) = _ingestions(s, a.id)
    assert ing.requested_start == date(2020, 7, 27)                  # the iex coverage start, not the sip 2019 one
    assert repo.load_bars(s, a.id, "1d")["volume"].tolist() == [300.0]


def test_actions_basis_v2_refreshes_stored_v1_bars_once_with_the_corrected_dividends(db_session):
    """Decision of the user 2026-10-18: bars stored under the actions basis v1 (lineage "alpaca feed=iex": +30 d
    process window, every copy of a duplicated dividend) are re-downloaded IN FULL on "alpaca feed=iex actions=v2" -
    the normal basis-change refresh: the reviewed TDG duplicate is applied once, the lineage names the old basis, and
    the next download is incremental again."""
    from lmf_quant.database import repositories as repo
    from tests.unit.test_alpaca import bar
    s = db_session
    s.add(ProviderRow(code="alpaca", name="Alpaca"))
    s.flush()
    pages = {"0": {"bars": {"TDG": [bar("2025-08-29T04:00:00Z", 1300.0, 100), bar("2025-09-02T04:00:00Z", 1210.0, 100),
                                    bar("2025-09-03T04:00:00Z", 1215.0, 100)]}, "next_page_token": None}}
    two = [{"id": "e86d8488-e01b-46c8-9ad7-d1c40997c83a", "symbol": "TDG", "rate": 90, "ex_date": "2025-09-02",
            "record_date": "2025-09-02", "payable_date": "2025-09-12", "process_date": "2025-09-12",
            "cusip": "893641100", "special": False, "foreign": False}]
    two.append({**two[0], "id": "f9d7d660-bfba-4668-a5d4-9086fa9aefe9", "special": True})
    actions = {"0": {"corporate_actions": {"cash_dividends": two}, "next_page_token": None}}
    asset = {**ASSET, "symbol": "TDG", "name": "TransDigm", "exchange": "NYSE"}
    p = FakeAlpaca(pages, actions, asset=asset, feed="iex")
    a, _ = register_asset(s, AssetCreate(symbol="TDG", provider="alpaca", asset_class=AssetClass.EQUITY),
                          ProviderRegistry([p]))
    svc = MarketDataService(s, ProviderRegistry([p]), today=date(2025, 9, 10))
    svc.ensure_bars(a, Frequency.D1, date(2025, 8, 29), date(2025, 9, 3))
    (ing,) = _ingestions(s, a.id)
    # what a v1 download stored: both copies summed, lineage without the actions token
    repo.upsert_bars(s, a.id, "1d", a.provider_id, repo.load_bars(s, a.id, "1d").assign(
        dividends=lambda df: df["dividends"].where(df.index != pd.Timestamp("2025-09-02", tz="UTC"), 180.0)))
    ing.transformation = "alpaca feed=iex, adjustment=raw + corporate actions applied here; dataset_basis=alpaca feed=iex"
    s.flush()
    summary = MarketDataService(s, ProviderRegistry([p]), today=date(2025, 9, 10)).ensure_bars(
        a, Frequency.D1, date(2025, 8, 29), date(2025, 9, 3))
    assert summary.full_refresh
    bars = repo.load_bars(s, a.id, "1d")
    assert bars.loc[pd.Timestamp("2025-09-02", tz="UTC"), "dividends"] == 90.0
    (ing,) = _ingestions(s, a.id)
    assert "dataset basis changed (alpaca feed=iex -> alpaca feed=iex actions=v2)" in ing.transformation
    assert "reviewed duplicate TDG-2025-09-02" in ing.transformation
    # audit 2026-10-19 LOW-2: the refresh records what it changed in the stored history
    diff = json.loads(ing.transformation.split("basis_refresh_diff=", 1)[1].split("; ", 1)[0])
    assert diff["removed"]["n"] == 0 and diff["columns"]["dividends"]["changed"] == 1
    assert diff["columns"]["dividends"]["worst_date"] == "2025-09-02" and diff["columns"]["dividends"]["new"] == 90.0
    assert set(diff["columns"]) == {"dividends"}
    again = MarketDataService(s, ProviderRegistry([p]), today=date(2025, 9, 10)).ensure_bars(
        a, Frequency.D1, date(2025, 8, 29), date(2025, 9, 3))
    assert not again.full_refresh
