"""Series catalog, lineage and accrual conventions (fake provider, no network)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.series import SeriesFrequency, SeriesInfo
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import DataIngestion, DataSeries, SeriesRevision

pytestmark = pytest.mark.integration


class FakeSeriesProvider(DataProvider):
    code = "fakeseries"
    name = "Fake series"
    supports_series = True

    def __init__(self):
        self.data: dict[str, pd.Series] = {}
        self.calls: list[tuple[str, date, date]] = []

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={})

    def fetch_series(self, source_id, start, end):
        self.calls.append((source_id, start, end))
        s = self.data[source_id]
        s = s[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]
        return pd.DataFrame({"value": s.to_numpy()}, index=pd.DatetimeIndex(s.index, name="date"))


def add_series(session, code, source_id, unit, freq):
    info = SeriesInfo(provider="fakeseries", source_id=source_id, code=code, name=code, unit=unit,
                      frequency=SeriesFrequency(freq))
    row = DataSeries(code=code, provider_code=info.provider, source_id=source_id, name=code, unit=unit,
                     frequency=freq, category="rates", metadata_={})
    session.add(row)
    session.flush()
    return row


@pytest.fixture
def env(db_session):
    fake = FakeSeriesProvider()
    return fake, db_session


def svc(session, fake, today):
    return MarketDataService(session, ProviderRegistry([fake]), today=today)


def test_rate_growth_accrues_after_the_observation_date(env):
    fake, s = env
    add_series(s, "XCDI", "x1", "percent_per_business_day", "D")
    idx = pd.bdate_range("2024-01-01", periods=4)
    fake.data["x1"] = pd.Series([0.05, 0.05, 0.10, 0.10], index=idx)
    g = svc(s, fake, date(2024, 2, 1)).rate_growth("XCDI", date(2024, 1, 1), date(2024, 1, 4))
    # growth(t) = product of factors strictly before t
    assert g.tolist() == pytest.approx([1.0, 1.0005, 1.0005**2, 1.0005**2 * 1.001])


def test_act360_accrues_over_weekends(env):
    fake, s = env
    add_series(s, "XSOFR", "x2", "percent_per_year_act360", "D")
    idx = pd.DatetimeIndex(["2024-01-05", "2024-01-08", "2024-01-09"])  # Fri, Mon, Tue
    fake.data["x2"] = pd.Series([3.6, 3.6, 3.6], index=idx)
    g = svc(s, fake, date(2024, 2, 1)).rate_growth("XSOFR", date(2024, 1, 5), date(2024, 1, 9))
    fri_to_mon = 1 + 0.036 * 3 / 360
    assert g.tolist() == pytest.approx([1.0, fri_to_mon, fri_to_mon * (1 + 0.036 / 360)])


def test_late_monthly_publication_is_fetched_later(env):
    fake, s = env
    add_series(s, "XIPCA", "x3", "percent_change", "M")
    fake.data["x3"] = pd.Series([0.5, 0.3], index=pd.DatetimeIndex(["2024-06-01", "2024-07-01"]))
    first = svc(s, fake, date(2024, 8, 5))
    first.ensure_series("XIPCA", date(2024, 6, 1), date(2024, 8, 4))
    # August is published later: coverage must stop at the last observation (July)
    fake.data["x3"] = pd.Series([0.5, 0.3, 0.4], index=pd.DatetimeIndex(["2024-06-01", "2024-07-01", "2024-08-01"]))
    later = svc(s, fake, date(2024, 9, 15))
    out = later.load_series("XIPCA", date(2024, 6, 1), date(2024, 9, 14))
    assert out["value"].tolist() == [0.5, 0.3, 0.4]
    assert fake.calls[-1][1] == date(2024, 7, 2)  # only the part after the last observation


def test_revisions_are_recorded_and_future_dates_dropped(env):
    fake, s = env
    row = add_series(s, "XREV", "x4", "percent", "D")
    idx = pd.bdate_range("2024-03-01", periods=5)
    fake.data["x4"] = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=idx)
    svc(s, fake, date(2024, 3, 6)).ensure_series("XREV", date(2024, 3, 1), date(2024, 3, 7))
    # provider revises 2024-03-04 and we re-download (coverage stopped at the last obs)
    fake.data["x4"] = pd.Series([1.0, 2.5, 3.0, 4.0, 5.0], index=idx)
    s.query(DataIngestion).filter(DataIngestion.data_series_id == row.id).delete()
    svc(s, fake, date(2024, 3, 20)).ensure_series("XREV", date(2024, 3, 1), date(2024, 3, 19))
    revs = s.scalars(select(SeriesRevision).where(SeriesRevision.series_id == row.id)).all()
    assert [(r.date, r.old_value, r.new_value) for r in revs] == [(date(2024, 3, 4), 2.0, 2.5)]


def test_benchmark_from_monthly_changes_is_a_step_function(env):
    fake, s = env
    add_series(s, "XINF", "x5", "percent_change", "M")
    fake.data["x5"] = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2024-01-01", "2024-02-01"]))
    level, method = svc(s, fake, date(2024, 6, 1)).benchmark_growth("XINF", date(2024, 1, 1), date(2024, 3, 31))
    # January's +1% becomes known at the start of February; February's at the start of March
    assert level.index[-2:].tolist() == [pd.Timestamp("2024-02-01", tz="UTC"), pd.Timestamp("2024-03-01", tz="UTC")]
    assert level.iloc[-1] == pytest.approx(1.01 * 1.02)
    assert "no interpolation" not in method  # method text describes the stepping explicitly
    assert "held flat" in method


def test_unknown_series_is_explicit(env):
    fake, s = env
    with pytest.raises(Exception, match="Unknown data series"):
        svc(s, fake, date(2024, 1, 1)).load_series("NOPE", date(2024, 1, 1), date(2024, 1, 2))
    assert np.isfinite(1.0)


def test_seeding_twice_is_idempotent(db_session):
    """Startup seeds every provider's catalog; a second startup must find what the first wrote
    (codes are looked up upper-cased - a mixed-case catalog code once broke the API restart)."""
    from lmf_quant.data.registry import default_registry
    from lmf_quant.database.seed import seed_reference_data

    seed_reference_data(db_session)
    db_session.flush()
    seed_reference_data(db_session)
    db_session.flush()
    for p in default_registry().all():
        for info in p.series_catalog():
            assert info.code == info.code.upper(), info.code


def test_failed_tail_update_keeps_stored_history_but_a_hole_is_an_error(env):
    from lmf_quant.core.errors import ProviderError

    fake, s = env
    add_series(s, "XTAIL", "x9", "percent_per_business_day", "D")
    fake.data["x9"] = pd.Series(0.05, index=pd.bdate_range("2024-01-01", "2024-03-29"))
    svc(s, fake, date(2024, 4, 1)).load_series("XTAIL", date(2024, 1, 1), date(2024, 3, 29))

    def down(source_id, start, end):
        raise ProviderError("BCB unavailable")
    fake.fetch_series = down
    later = svc(s, fake, date(2024, 4, 20))
    out = later.ensure_series("XTAIL", date(2024, 1, 1), date(2024, 4, 19))    # only the tail is missing
    assert "BCB unavailable" in out["update_failed"]
    assert later.load_series("XTAIL", date(2024, 1, 1), date(2024, 4, 19), ensure=False).index[-1] == \
        pd.Timestamp("2024-03-29")                                                  # nothing filled in
    with pytest.raises(ProviderError):                                              # before the history: a hole
        later.ensure_series("XTAIL", date(2023, 6, 1), date(2024, 3, 29))
