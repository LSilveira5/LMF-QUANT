from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data.coverage import missing_ranges
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.data.service import MarketDataService, dataset_hash
from lmf_quant.database.models import Asset
from lmf_quant.database.models import DataProvider as ProviderRow

pytestmark = pytest.mark.integration


class FakeProvider(DataProvider):
    """Deterministic provider over business days; records every call."""

    code = "fake"
    name = "Fake"

    def __init__(self, split_on: date | None = None):
        self.calls: list[tuple[date, date]] = []
        self.split_on = split_on

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None},
                                    derived_frequencies={Frequency.W1: Frequency.D1})

    def fetch_bars(self, provider_symbol, frequency, start, end):
        self.calls.append((start, end))
        idx = pd.bdate_range(start, end, tz="UTC", name="ts")
        c = 100 + np.arange(len(idx), dtype=float) + (idx.dayofyear.to_numpy() * 0.01)
        df = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c,
                           "adj_close": c, "volume": 1e3, "dividends": 0.0, "split_ratio": 1.0},
                          index=idx)[BAR_COLUMNS]
        if self.split_on is not None:
            df.loc[df.index.date == self.split_on, "split_ratio"] = 2.0
        return df


@pytest.fixture
def setup(db_session):
    prov_row = ProviderRow(code="fake", name="Fake")
    db_session.add(prov_row)
    db_session.flush()
    asset = Asset(symbol="TEST3", asset_class=AssetClass.EQUITY.value, currency="BRL",
                  exchange="BVMF", provider_id=prov_row.id, provider_symbol="TEST3.SA")
    db_session.add(asset)
    db_session.flush()
    fake = FakeProvider()
    svc = MarketDataService(db_session, ProviderRegistry([fake]), today=date(2024, 12, 31))
    return svc, fake, asset


def test_missing_ranges_logic():
    cov = [(date(2020, 1, 1), date(2020, 1, 31)), (date(2020, 3, 1), date(2020, 3, 31))]
    assert missing_ranges(date(2020, 1, 15), date(2020, 4, 10), cov) == [
        (date(2020, 2, 1), date(2020, 2, 29)), (date(2020, 4, 1), date(2020, 4, 10))]
    assert missing_ranges(date(2020, 1, 5), date(2020, 1, 20), cov) == []


def test_cache_only_downloads_missing_period(setup):
    svc, fake, asset = setup
    svc.ensure_bars(asset, Frequency.D1, date(2024, 1, 1), date(2024, 6, 30))
    assert fake.calls == [(date(2024, 1, 1), date(2024, 6, 30))]
    # overlapping request: only the new tail is fetched
    s = svc.ensure_bars(asset, Frequency.D1, date(2024, 3, 1), date(2024, 9, 30))
    assert fake.calls[-1] == (date(2024, 7, 1), date(2024, 9, 30))
    assert s.downloaded_ranges == [("2024-07-01", "2024-09-30")]
    # fully covered: no call
    n = len(fake.calls)
    svc.ensure_bars(asset, Frequency.D1, date(2024, 2, 1), date(2024, 8, 1))
    assert len(fake.calls) == n
    bars = svc.load_bars(asset, Frequency.D1, date(2024, 1, 1), date(2024, 9, 30))
    assert len(bars) == len(pd.bdate_range("2024-01-01", "2024-09-30"))
    assert bars.index.is_unique and bars.index.is_monotonic_increasing


def test_end_is_clipped_to_yesterday(setup):
    svc, fake, asset = setup  # today = 2024-12-31
    svc.ensure_bars(asset, Frequency.D1, date(2024, 12, 1), date(2025, 1, 31))
    assert fake.calls == [(date(2024, 12, 1), date(2024, 12, 30))]


def test_split_triggers_full_refresh(setup, db_session):
    svc, fake, asset = setup
    svc.ensure_bars(asset, Frequency.D1, date(2024, 1, 1), date(2024, 3, 31))
    fake.split_on = date(2024, 5, 15)
    s = svc.ensure_bars(asset, Frequency.D1, date(2024, 4, 1), date(2024, 6, 28))
    assert s.full_refresh
    assert fake.calls[-1] == (date(2024, 1, 1), date(2024, 6, 28))


def test_weekly_is_resampled_from_daily(setup):
    svc, _, asset = setup
    w = svc.get_bars(asset, Frequency.W1, date(2024, 1, 1), date(2024, 1, 31))
    assert all(ts.dayofweek == 4 or ts == w.index[-1] for ts in w.index)


def test_no_data_raises(setup):
    svc, _, asset = setup
    with pytest.raises(DataUnavailableError):
        svc.get_bars(asset, Frequency.D1, date(2024, 1, 6), date(2024, 1, 7))  # weekend


def test_dataset_hash_changes_with_data(setup):
    svc, _, asset = setup
    bars = svc.get_bars(asset, Frequency.D1, date(2024, 1, 1), date(2024, 1, 31))
    h1 = dataset_hash({"TEST3": bars})
    assert h1 == dataset_hash({"TEST3": bars.copy()})
    changed = bars.copy()
    changed.iloc[3, 3] += 0.01
    assert dataset_hash({"TEST3": changed}) != h1


class IncompleteLastBarProvider(FakeProvider):
    """Returns the last requested session without a close (not consolidated yet)."""

    def fetch_bars(self, provider_symbol, frequency, start, end):
        df = super().fetch_bars(provider_symbol, frequency, start, end)
        if len(df):
            df.iloc[-1, df.columns.get_loc("close")] = np.nan
        return df


def test_incomplete_bar_is_dropped_and_refetched_later(db_session):
    prov_row = ProviderRow(code="fake", name="Fake")
    db_session.add(prov_row)
    db_session.flush()
    asset = Asset(symbol="INC11", asset_class=AssetClass.ETF.value, currency="BRL",
                  exchange="BVMF", provider_id=prov_row.id, provider_symbol="INC11.SA")
    db_session.add(asset)
    db_session.flush()
    fake = IncompleteLastBarProvider()
    svc = MarketDataService(db_session, ProviderRegistry([fake]), today=date(2024, 3, 30))
    s = svc.ensure_bars(asset, Frequency.D1, date(2024, 3, 1), date(2024, 3, 29))  # 29/03 = Friday
    assert s.incomplete_bars == ["2024-03-29T00:00:00+00:00"]
    assert s.downloaded_ranges == [("2024-03-01", "2024-03-28")]
    bars = svc.load_bars(asset, Frequency.D1, date(2024, 3, 1), date(2024, 3, 29))
    assert bars["close"].notna().all() and bars.index[-1].date() == date(2024, 3, 28)
    # next day, the provider has consolidated the session: it is requested again
    fixed = FakeProvider()
    svc2 = MarketDataService(db_session, ProviderRegistry([fixed]), today=date(2024, 3, 31))
    svc2.ensure_bars(asset, Frequency.D1, date(2024, 3, 1), date(2024, 3, 29))
    assert fixed.calls == [(date(2024, 3, 29), date(2024, 3, 29))]
    assert svc2.load_bars(asset, Frequency.D1, date(2024, 3, 29), date(2024, 3, 29))["close"].notna().all()
