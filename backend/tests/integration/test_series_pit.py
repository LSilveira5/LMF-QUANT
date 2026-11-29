"""Point-in-time series port through the database, a RecordingMarketData run and its SnapshotMarketData replay
(fake providers, SYNTHETIC values, no network)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data import availability as av
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService, PitSeriesPort
from lmf_quant.data.snapshots import RecordingMarketData, SnapshotData, SnapshotMarketData, write_snapshot
from lmf_quant.database.models import DataSeries
from lmf_quant.strategies.base import MarketData

pytestmark = pytest.mark.integration


class FakeSeriesProvider(DataProvider):
    name = "Fake series"
    supports_series = True

    def __init__(self, code):
        self.code = code
        self.data: dict[str, pd.Series] = {}

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={})

    def fetch_series(self, source_id, start, end):
        s = self.data[source_id]
        s = s[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]
        return pd.DataFrame({"value": s.to_numpy(dtype=float)}, index=pd.DatetimeIndex(s.index, name="date"))


def add_series(session, provider, code, freq, lag, dates, values, unit="index"):
    existing = session.query(DataSeries).filter_by(code=code).one_or_none()
    if existing is not None:                       # a seeded row: repointed inside the rolled-back test transaction
        session.delete(existing)
        session.flush()
    sid = f"pit-{code}"
    session.add(DataSeries(code=code, provider_code=provider.code, source_id=sid, name=code, unit=unit,
                           frequency=freq, category="other", publication_lag_days=lag, metadata_={}))
    session.flush()
    provider.data[sid] = pd.Series(values, index=pd.DatetimeIndex(dates), dtype=float)


@pytest.fixture
def world(db_session):
    fake, cftc, nyfed = FakeSeriesProvider("fakeseries"), FakeSeriesProvider("cftc"), FakeSeriesProvider("nyfed")
    s = db_session
    add_series(s, fake, "IPCA", "M", 45, ["2023-11-01", "2023-12-01", "2024-01-01", "2024-02-01"],
               [0.28, 0.56, 0.42, 0.83], unit="percent_change")
    add_series(s, cftc, "COT:PIT_TEST", "W", 6, ["2023-12-26", "2024-01-02", "2024-01-09"], [10.0, 20.0, 30.0])
    add_series(s, nyfed, "NYFED:SOFR", "D", 1, ["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"],
               [5.31, 5.32, 5.33, 5.34], unit="percent_per_year_act360")
    add_series(s, fake, "XMACRO_PIT", "M", None, ["2023-12-01", "2024-01-01"], [1.0, 2.0])
    # FRED-like business-day daily series with NO documented lag (D2 daily default: next observation, end of day)
    add_series(s, fake, "XDAILY_PIT", "D", None, ["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"],
               [1.0, 2.0, 3.0, 4.0])
    return s, ProviderRegistry([fake, cftc, nyfed])


def utc(*xs):
    return pd.DatetimeIndex([pd.Timestamp(x, tz="UTC") for x in xs])


INSTANTS = utc("2024-01-05 20:30", "2024-01-06 12:00", "2024-01-08 19:30", "2024-01-08 20:30", "2024-02-15 23:59",
               "2024-02-16 00:00", "2024-03-20 21:00")
TODAY = date(2024, 6, 1)


def read_all(svc):
    return {c: svc.series_pit(c, INSTANTS, start=date(2023, 10, 1)) for c in
            ("IPCA", "COT:PIT_TEST", "NYFED:SOFR", "XMACRO_PIT", "XDAILY_PIT")}


def test_publication_instants_through_the_database(world):
    s, reg = world
    got = read_all(MarketDataService(s, reg, today=TODAY))
    cot, sofr, ipca = got["COT:PIT_TEST"][0], got["NYFED:SOFR"][0], got["IPCA"][0]
    assert cot.tolist()[:4] == [10.0, 10.0, 10.0, 20.0]          # Tuesday 01-02: from Monday 01-08 20:30 UTC
    assert sofr.tolist()[1:4] == [5.31, 5.32, 5.32]              # Saturday: Thursday's; Friday's from Monday 19:30
    assert ipca.iloc[4] == 0.56 and ipca.iloc[5] == 0.42          # Jan/2024 from 2024-02-16 00:00 UTC
    xm, info = got["XMACRO_PIT"]
    assert info["assumed"] and info["warning"] == "publication_lag_assumed"
    # D2 default (M: 65 days since audit M2, was 45; end of day): Dec/2023 from 2024-02-05 00:00, Jan/2024 from
    # 2024-03-07 00:00 (the old default used Jan/2024 from 2024-02-16)
    assert np.isnan(xm.iloc[0]) and xm.iloc[4] == 1.0 and xm.iloc[5] == 1.0 and xm.iloc[6] == 2.0
    # D2 daily default: Thursday's value from Saturday 00:00 (end of Friday, its next observation); Friday's value
    # never on Friday night, Saturday or Monday (it is usable only from Tuesday 00:00); the last never
    xd, dinfo = got["XDAILY_PIT"]
    assert np.isnan(xd.iloc[0]) and xd.tolist()[1:] == [1.0, 1.0, 1.0, 3.0, 3.0, 3.0]
    assert dinfo["assumed"] and dinfo["publication"]["basis"] == av.NEXT_OBSERVATION
    with pytest.raises(DataUnavailableError):
        MarketDataService(s, reg, today=TODAY).series_pit("NOT_REGISTERED", INSTANTS)


def test_recorded_run_and_snapshot_replay_see_the_same_values(world, tmp_path):
    s, reg = world
    rec = RecordingMarketData(s, reg, today=TODAY)
    live = read_all(rec)
    sid, _, _ = write_snapshot(rec.recording, tmp_path)
    replay = read_all(SnapshotMarketData(SnapshotData(tmp_path, sid)))
    for code, (values, info) in live.items():
        pd.testing.assert_series_equal(replay[code][0], values)
        assert replay[code][1]["publication"] == info["publication"] and replay[code][1]["assumed"] == info["assumed"]
        pd.testing.assert_series_equal(replay[code][1]["staleness"], info["staleness"])
    assert {f"obs:{c}" for c in live} <= set(rec.recording.frames)


def test_marketdata_series_through_the_port_and_replay(world, tmp_path):
    s, reg = world
    idx = pd.bdate_range("2024-01-02", "2024-03-29", tz="UTC")
    closes = idx + pd.Timedelta(hours=21)

    def market(svc):
        port = PitSeriesPort(svc, idx, closes, av.INSTANT_V1, start=date(2023, 10, 1))
        return MarketData({"AAA": pd.DataFrame({"close": np.ones(len(idx))}, index=idx)}, series_source=port), port

    rec = RecordingMarketData(s, reg, today=TODAY)
    md, port = market(rec)
    live = md.series("IPCA")
    assert live.loc[pd.Timestamp("2024-02-15", tz="UTC")] == 0.56
    assert live.loc[pd.Timestamp("2024-02-16", tz="UTC")] == 0.42
    md.series("XMACRO_PIT")
    assert [w["series"] for w in port.warnings] == ["XMACRO_PIT"]
    table = av.availability_table(av.INSTANT_V1, series=port.series_rows())
    assert table["series"]["IPCA"]["lag_days"] == 45 and av.assumed_series(table) == ["XMACRO_PIT"]
    assert table["series"]["IPCA"]["lag_typical"] is False and av.typical_series(table) == []
    sid, _, _ = write_snapshot(rec.recording, tmp_path)
    md2, _ = market(SnapshotMarketData(SnapshotData(tmp_path, sid)))
    pd.testing.assert_series_equal(md2.series("IPCA"), live)
