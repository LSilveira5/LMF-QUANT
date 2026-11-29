"""Audit rt7 H2 (2026-10-16): a provider whose Close is split-adjusted RETROACTIVELY (Yahoo, every market) may rescale the
whole history WITHOUT a split event (0050.TW 1:4 on 2025-06-18: no ``Stock Splits``). The incremental refresh then stored
new bars on the new basis next to old bars on the old one (a false -75% return at the gap boundary). Now every
incremental download re-requests the last stored bars (``rebase_overlap_bars``) and compares closes: a ratio beyond the
tolerance is a rebase and refreshes the whole history, recorded in the ingestion lineage. Fake provider; no network."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.data.calendars import expected_sessions
from lmf_quant.data.providers.base import AssetInfo, DataProvider, ProviderCapabilities
from lmf_quant.data.providers.yahoo import YahooFinanceProvider
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import Asset, DataIngestion, PriceBar
from lmf_quant.database.models import DataProvider as ProviderRow

pytestmark = pytest.mark.integration
DAYS = pd.bdate_range("2025-01-02", "2025-08-29", tz="UTC", name="ts")
SPLIT = pd.Timestamp("2025-06-18", tz="UTC")
RAW = pd.Series(np.where(DAYS < SPLIT, 180.0, 45.0), index=DAYS)


class FakeRetroactive(DataProvider):
    """Close re-based as of the download (history / 4 after the split), NO split event, like Yahoo for 0050.TW."""

    code, name = "fake_rebase", "fake"
    rebase_overlap_bars = 5
    rebase_tolerance = 0.005

    def __init__(self, asof=date(2025, 5, 1), silent_split=True, drop_overlap=False):
        self.asof, self.silent_split, self.drop_overlap = asof, silent_split, drop_overlap
        self.calls: list[tuple[date, date]] = []

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_asset_info(self, s):
        return AssetInfo(s, "x", "TWD", "XTAI", "Asia/Taipei", AssetClass.ETF, None)

    def fetch_bars(self, s, f, start, end):
        self.calls.append((start, end))
        adj = RAW.copy()
        if self.silent_split and self.asof >= SPLIT.date():
            adj[adj.index < SPLIT] = adj[adj.index < SPLIT] / 4
        adj = adj[adj.index <= pd.Timestamp(self.asof, tz="UTC")]
        df = pd.DataFrame({"open": adj, "high": adj, "low": adj, "close": adj, "adj_close": adj, "volume": 1e6,
                           "dividends": 0.0, "split_ratio": 1.0}, index=adj.index)[BAR_COLUMNS]
        out = df[(df.index >= pd.Timestamp(start, tz="UTC")) & (df.index <= pd.Timestamp(end, tz="UTC"))]
        if self.drop_overlap:
            out = out[out.index > pd.Timestamp("2025-05-01", tz="UTC")]
        return out


@pytest.fixture
def listing(db_session):
    s = db_session
    s.add(ProviderRow(code="fake_rebase", name="fake"))
    s.flush()
    pid = s.scalar(select(ProviderRow.id).where(ProviderRow.code == "fake_rebase"))
    a = Asset(symbol="0050Z.TW", asset_class="etf", currency="TWD", exchange="XTAI", timezone="Asia/Taipei",
              provider_id=pid, provider_symbol="0050Z.TW")
    s.add(a)
    s.flush()
    return s, a


def svc(s, p, today):
    return MarketDataService(s, ProviderRegistry([p]), today=today)


def test_a_silent_split_is_detected_on_the_overlap_and_the_history_is_refreshed_in_full(listing):
    s, a = listing
    p = FakeRetroactive()
    svc(s, p, date(2025, 5, 2)).ensure_bars(a, Frequency.D1, date(2025, 1, 2), date(2025, 5, 1))
    p.asof = date(2025, 8, 29)
    summ = svc(s, p, date(2025, 8, 30)).ensure_bars(a, Frequency.D1, date(2025, 1, 2), date(2025, 8, 29))
    assert summ.full_refresh and summ.rebase[0]["rebased"] and summ.rebase[0]["max_ratio"] == pytest.approx(0.25)
    c = svc(s, p, date(2025, 8, 30)).load_bars(a, Frequency.D1, date(2025, 1, 2), date(2025, 8, 29))["close"]
    assert len(c) == len(expected_sessions("XTAI", "2025-01-02", "2025-08-29")[0])   # the holiday fillers are withheld
    assert c.pct_change().dropna().abs().max() < 1e-9                # ONE price basis: no false -75% at the boundary
    assert c.iloc[0] == 45.0 and c.iloc[-1] == 45.0
    notes = [i.transformation or "" for i in s.scalars(select(DataIngestion).where(DataIngestion.asset_id == a.id))]
    assert any("rebase_check=" in n and "re-downloaded in full" in n for n in notes)       # the lineage says so
    assert s.query(PriceBar).filter(PriceBar.asset_id == a.id).count() == len(DAYS)


def test_without_a_rebase_only_the_gap_is_stored_and_the_overlap_is_compared_not_stored_twice(listing):
    s, a = listing
    p = FakeRetroactive(silent_split=False)
    svc(s, p, date(2025, 5, 2)).ensure_bars(a, Frequency.D1, date(2025, 1, 2), date(2025, 5, 1))
    stored_before = s.query(PriceBar).filter(PriceBar.asset_id == a.id).count()
    p.asof, p.calls = date(2025, 5, 16), []
    summ = svc(s, p, date(2025, 5, 17)).ensure_bars(a, Frequency.D1, date(2025, 1, 2), date(2025, 5, 16))
    assert not summ.full_refresh and summ.rebase and summ.rebase[0]["rebased"] is False
    assert summ.rebase[0]["checked"] == 5 and summ.rebase[0]["max_ratio"] == pytest.approx(1.0)
    assert p.calls == [(date(2025, 4, 25), date(2025, 5, 16))]      # last 5 stored sessions + the gap, ONE request
    assert summ.downloaded_ranges == [("2025-05-02", "2025-05-16")]
    n_new = len(pd.bdate_range("2025-05-02", "2025-05-16"))
    assert s.query(PriceBar).filter(PriceBar.asset_id == a.id).count() == stored_before + n_new


def test_an_overlap_the_provider_does_not_return_is_inconclusive_not_a_refresh(listing):
    s, a = listing
    p = FakeRetroactive()
    svc(s, p, date(2025, 5, 2)).ensure_bars(a, Frequency.D1, date(2025, 1, 2), date(2025, 5, 1))
    p.asof, p.drop_overlap = date(2025, 8, 29), True
    summ = svc(s, p, date(2025, 8, 30)).ensure_bars(a, Frequency.D1, date(2025, 1, 2), date(2025, 8, 29))
    assert summ.rebase[0]["inconclusive"] and summ.rebase[0]["checked"] == 0 and not summ.full_refresh


def test_a_provider_that_does_not_rebase_keeps_the_previous_behaviour_exactly(listing):
    s, a = listing

    class Plain(FakeRetroactive):
        rebase_overlap_bars = 0

    p = Plain(silent_split=False)
    svc(s, p, date(2025, 5, 2)).ensure_bars(a, Frequency.D1, date(2025, 1, 2), date(2025, 5, 1))
    p.asof, p.calls = date(2025, 5, 16), []
    summ = svc(s, p, date(2025, 5, 17)).ensure_bars(a, Frequency.D1, date(2025, 1, 2), date(2025, 5, 16))
    assert p.calls == [(date(2025, 5, 2), date(2025, 5, 16))] and summ.rebase == []


def test_yahoo_declares_the_overlap_check_in_every_market():
    y = YahooFinanceProvider()
    assert y.rebase_overlap_bars == 5 and y.rebase_tolerance == pytest.approx(0.005)
