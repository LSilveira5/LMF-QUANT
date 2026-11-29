"""Point-in-time series port (MarketDataService.series_pit, PitSeriesPort, MarketData.series). SYNTHETIC values,
in-memory stored reads (the same hooks a dataset snapshot overrides) - no database, no network."""

from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data import availability as av
from lmf_quant.data.service import MarketDataService, PitSeriesPort
from lmf_quant.research.cache import CachedMarketData
from lmf_quant.strategies.base import MarketData, Strategy


class MemSeries(MarketDataService):
    """MarketDataService whose stored reads (find_series / _stored_series) come from memory."""

    def __init__(self, rows: dict):
        self.session, self.registry, self.today = None, None, date(2030, 1, 1)
        self.rows = rows
        self.loads = 0

    def ensure_series(self, code, start, end):
        return {}

    def find_series(self, code):
        r = self.rows.get(code)
        return r[0] if r else None

    def _stored_series(self, row, start, end):
        self.loads += 1
        s = self.rows[row.code][1]
        s = s[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]
        return pd.DataFrame({"value": s.to_numpy(dtype=float)}, index=pd.DatetimeIndex(s.index, name="date"))


def row(code, freq, lag=None, provider="fakeseries"):
    return SimpleNamespace(code=code, frequency=freq, publication_lag_days=lag, provider_code=provider)


def obs(dates, values):
    return pd.Series(values, index=pd.DatetimeIndex(dates), dtype=float)


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def utc(*xs):
    return pd.DatetimeIndex([ts(x) for x in xs])


def at(svc, code, t, **kw):
    return svc.series_pit(code, utc(t), **kw)[0].iloc[0]


# --- publication rules at the instant ----------------------------------------------------------------------------

def test_cot_tuesday_report_is_invisible_until_its_conservative_release_instant():
    # CFTC provider entry: as-of (Tuesday) + 6 days, 20:30 UTC (covers the holiday-delayed Monday release)
    svc = MemSeries({"COT:X": (row("COT:X", "W", 6, provider="cftc"),
                               obs(["2023-12-26", "2024-01-02"], [10.0, 20.0]))})
    assert at(svc, "COT:X", "2024-01-05 20:30") == 10.0          # usual Friday release: still NOT used (conservative)
    assert at(svc, "COT:X", "2024-01-08 20:29:59") == 10.0
    assert at(svc, "COT:X", "2024-01-08 20:30") == 20.0
    _, info = svc.series_pit("COT:X", utc("2024-01-08 21:00"))
    assert info["publication"] == {"basis": "calendar_days", "lag_days": 6, "time_utc": "20:30", "assumed": False,
                                   "time_assumed": False, "lag_typical": False}
    assert info["warning"] is None and info["staleness"].iloc[0] == pd.Timedelta(minutes=30)


def test_ipca_month_m_is_invisible_before_m_plus_45_days_end_of_day():
    svc = MemSeries({"IPCA": (row("IPCA", "M", 45), obs(["2023-12-01", "2024-01-01"], [0.56, 0.42]))})
    assert at(svc, "IPCA", "2024-02-15 23:59:59") == 0.56        # Jan/2024 dated 2024-01-01: 01-01 + 45 d + 24:00
    assert at(svc, "IPCA", "2024-02-16 00:00") == 0.42
    assert np.isnan(at(svc, "IPCA", "2024-01-15 23:59"))         # Dec/2023 not published yet, nothing older: NaN
    # legacy by_date_v0: the value dated 2024-01-01 is used on 2024-01-01 itself (documented look-ahead)
    assert at(svc, "IPCA", "2024-01-01 12:00", rule=av.BY_DATE_V0) == 0.42
    assert svc.series_pit("IPCA", utc("2024-01-01 12:00"), rule=av.BY_DATE_V0)[1]["publication"] is None


def test_nyfed_sofr_friday_is_not_visible_on_saturday():
    svc = MemSeries({"NYFED:SOFR": (row("NYFED:SOFR", "D", 1, provider="nyfed"),
                                    obs(["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"],
                                        [5.31, 5.32, 5.33, 5.34]))})
    assert at(svc, "NYFED:SOFR", "2024-01-06 23:00") == 5.31     # Saturday: Thursday's (published Friday 19:30)
    assert at(svc, "NYFED:SOFR", "2024-01-08 19:29") == 5.31
    assert at(svc, "NYFED:SOFR", "2024-01-08 19:30") == 5.32     # Friday's: next observation (Monday) 19:30 UTC
    # the LAST observation has no known availability (NaT): never used, however late
    assert at(svc, "NYFED:SOFR", "2030-01-01", start=date(2024, 1, 1)) == 5.33


def test_series_without_metadata_gets_the_conservative_default_and_the_assumed_flag():
    svc = MemSeries({"XMACRO": (row("XMACRO", "M"), obs(["2024-01-01", "2024-02-01"], [1.0, 2.0]))})
    # D2 monthly default since audit M2: 65 days (was 45) - each: date + 65 days + 24:00 UTC
    v, info = svc.series_pit("XMACRO", utc("2024-03-06 23:59", "2024-03-07 00:00", "2024-04-06 23:59",
                                           "2024-04-07 00:00"))
    assert np.isnan(v.iloc[0]) and v.tolist()[1:] == [1.0, 1.0, 2.0]
    assert info["assumed"] and info["warning"] == av.WARNING_ASSUMED == "publication_lag_assumed"
    assert info["publication"]["lag_days"] == av.DEFAULT_LAG_DAYS["M"] == 65 and not info["lag_typical"]
    port = PitSeriesPort(svc, pd.DatetimeIndex(["2024-04-07"], tz="UTC"), utc("2024-04-07"), av.INSTANT_V1)
    port("XMACRO")
    assert [w["code"] for w in port.warnings] == ["publication_lag_assumed"] and port.warnings[0]["series"] == "XMACRO"
    assert "65 days" in port.warnings[0]["message"]
    # an annual series with no documented lag has no default: DATA NOT AVAILABLE, never guessed
    svc.rows["XANN"] = (row("XANN", "A"), obs(["2023-01-01"], [1.0]))
    with pytest.raises(DataUnavailableError):
        svc.series_pit("XANN", utc("2025-01-01"))


def test_daily_series_without_metadata_uses_the_next_observation_default():
    """M2: a business-day daily series with NO documented lag (FRED-like): Friday's value is usable only from the end
    of the day of the next observation (Tuesday after a Monday holiday) - never on Saturday, Sunday or the
    holiday; the last observation is never used."""
    svc = MemSeries({"XD": (row("XD", "D"), obs(["2024-01-11", "2024-01-12", "2024-01-16", "2024-01-17"],
                                                [1.0, 2.0, 3.0, 4.0]))})
    v, info = svc.series_pit("XD", utc("2024-01-13 12:00", "2024-01-14 12:00", "2024-01-15 22:00",
                                       "2024-01-16 23:59", "2024-01-17 00:00", "2030-01-01"), start=date(2024, 1, 1))
    assert v.tolist() == [1.0, 1.0, 1.0, 1.0, 2.0, 3.0]
    assert info["assumed"] and info["publication"] == {"basis": "next_observation", "lag_days": 0,
                                                       "time_utc": "24:00", "assumed": True, "time_assumed": True,
                                                       "lag_typical": False}
    port = PitSeriesPort(svc, pd.DatetimeIndex(["2024-01-17"], tz="UTC"), utc("2024-01-17"), av.INSTANT_V1,
                         start=date(2024, 1, 1))
    port("XD")
    assert [w["code"] for w in port.warnings] == ["publication_lag_assumed"]
    assert "next observation" in port.warnings[0]["message"]


def test_catalog_metadata_lag_is_typical_and_warned():
    """M2: a lag that comes from the catalog METADATA (no table entry with evidence) is TYPICAL: flagged in the
    record and warned (publication_lag_typical); a documented table entry (IPCA) is not."""
    svc = MemSeries({"FRED:XCPI": (row("FRED:XCPI", "M", 45, provider="fred"), obs(["2024-01-01"], [1.0])),
                     "IPCA": (row("IPCA", "M", 45), obs(["2024-01-01"], [0.42]))})
    _, info = svc.series_pit("FRED:XCPI", utc("2024-03-01"))
    assert info["lag_typical"] and not info["assumed"] and info["warning"] == av.WARNING_TYPICAL
    assert info["publication"]["lag_typical"] is True
    port = PitSeriesPort(svc, pd.DatetimeIndex(["2024-03-01"], tz="UTC"), utc("2024-03-01"), av.INSTANT_V1)
    port("IPCA")
    port("FRED:XCPI")
    assert [(w["code"], w["series"]) for w in port.warnings] == [("publication_lag_typical", "FRED:XCPI")]
    assert "TYPICAL" in port.warnings[0]["message"] and "45 days" in port.warnings[0]["message"]
    # a replay handed the recorded entry of a table written before the flag existed: no typical warning (as then)
    old = {"basis": "calendar_days", "lag_days": 45, "time_utc": "24:00", "assumed": False, "time_assumed": True}
    replay = PitSeriesPort(svc, pd.DatetimeIndex(["2024-03-01"], tz="UTC"), utc("2024-03-01"), av.INSTANT_V1,
                           publications={"FRED:XCPI": av.publication_from_record(old)})
    pd.testing.assert_series_equal(replay("FRED:XCPI"), port("FRED:XCPI"))
    assert replay.warnings == []


def test_unknown_series_and_empty_window_are_data_not_available():
    svc = MemSeries({"X": (row("X", "D", 0), obs(["2024-01-02"], [1.0]))})
    with pytest.raises(DataUnavailableError, match="unknown data series"):
        svc.series_pit("NOPE", utc("2024-01-03"))
    with pytest.raises(DataUnavailableError, match="no observation"):
        svc.series_pit("X", utc("2020-01-03"))
    with pytest.raises(ValueError):
        svc.series_pit("X", utc("2024-01-03"), rule="by_vibes")


def test_strictly_before_excludes_equality_except_causal_closes():
    svc = MemSeries({"X": (row("X", "D", 0), obs(["2024-01-01", "2024-01-02"], [1.0, 2.0])),
                     "BINANCE:USDTBRL": (row("BINANCE:USDTBRL", "D", 0, "binance_fx"),
                                         obs(["2024-01-01", "2024-01-02"], [5.0, 5.1]))})
    t = "2024-01-03 00:00"                                        # X: lag 0 metadata -> 24:00 of D = this instant
    assert at(svc, "X", t) == 2.0 and at(svc, "X", t, strictly_before=True) == 1.0
    t0 = "2024-01-02 00:00"                                       # Binance close dated D printed at 00:00 UTC of D
    assert at(svc, "BINANCE:USDTBRL", t0, strictly_before=True) == 5.1


# --- invariance to truncation by instant (no look-ahead) -----------------------------------------------------------

@settings(derandomize=True, max_examples=120, deadline=None)
@given(gaps=st.lists(st.integers(1, 9), min_size=1, max_size=25),
       lag=st.integers(0, 10), minutes=st.integers(0, 24 * 60), next_obs=st.booleans(),
       probes=st.lists(st.integers(0, 400 * 24 * 60), min_size=1, max_size=12))
def test_value_seen_at_t_equals_the_value_from_the_series_truncated_at_t(gaps, lag, minutes, next_obs, probes):
    d0 = pd.Timestamp("2024-01-01")
    dates = d0 + pd.to_timedelta(np.cumsum([0, *gaps]), unit="D")
    values = np.arange(1.0, len(dates) + 1.0)
    pub = av.Publication(lag, pd.Timedelta(minutes=minutes), av.NEXT_OBSERVATION if next_obs else av.CALENDAR_DAYS)
    code = "PROP"
    full = MemSeries({code: (row(code, "D", lag), pd.Series(values, index=dates))})
    av.SERIES_PUBLICATION[code] = pub
    try:
        instants = pd.DatetimeIndex(sorted(ts("2024-01-01") + pd.Timedelta(minutes=m) for m in probes))
        seen, info = full.series_pit(code, instants, start=d0.date())
        avail = av.available_at(dates, pub)
        for t, v, stale in zip(instants, seen, info["staleness"], strict=True):
            # truncation at t: what was published by t (next_observation: also the dates up to t - the next
            # business day is calendar knowledge, its value is never used)
            keep = (avail <= t) if not next_obs else (dates.tz_localize("UTC") <= t)
            if not keep.any():
                assert np.isnan(v)
                continue
            trunc = MemSeries({code: (row(code, "D", lag), pd.Series(values[keep], index=dates[keep]))})
            expected = trunc.series_pit(code, pd.DatetimeIndex([t]), start=d0.date())[0].iloc[0]
            assert (np.isnan(v) and np.isnan(expected)) or v == expected
            if not np.isnan(v):
                assert stale >= pd.Timedelta(0)                  # the value used was available at t
                assert avail[int(v) - 1] <= t
    finally:
        del av.SERIES_PUBLICATION[code]


# --- port and MarketData.series ------------------------------------------------------------------------------------

class MacroTilt(Strategy):
    """Synthetic (not registered): long when the series is published and above 1.5, flat otherwise."""
    code, name, version = "TEST_MACRO_TILT", "test", "1"

    def generate_signals(self, data: MarketData) -> pd.DataFrame:
        s = data.series("IPCA")
        return pd.DataFrame({c: (s > 1.5).astype(float) for c in data.symbols}, index=data.index)


def macro_market(svc, rule=av.INSTANT_V1):
    idx = pd.bdate_range("2024-01-01", "2024-04-30", tz="UTC")
    close = utc(*[f"{d.date()} 21:00" for d in idx])            # synthetic decision instants (bar closes)
    port = PitSeriesPort(svc, idx, lambda: close, rule)
    bars = {"AAA": pd.DataFrame({"close": np.linspace(100, 110, len(idx))}, index=idx)}
    return MarketData(bars, series_source=port), port


def test_marketdata_series_is_pit_aligned_to_the_bars_and_truncation_safe():
    svc = MemSeries({"IPCA": (row("IPCA", "M", 45), obs(["2023-12-01", "2024-01-01", "2024-02-01"], [1.0, 2.0, 3.0]))})
    data, port = macro_market(svc)
    s = data.series("IPCA")
    assert s.index.equals(data.index)
    assert s.loc[ts("2024-02-15")] == 1.0 and s.loc[ts("2024-02-16")] == 2.0 and s.loc[ts("2024-03-18")] == 3.0
    assert s.loc[: ts("2024-01-15")].isna().all()               # Dec/2023 published 2024-01-16 00:00: NaN before
    sig = MacroTilt().generate_signals(data)
    for end in (ts("2024-02-15"), ts("2024-02-16"), ts("2024-03-20")):
        part = MacroTilt().generate_signals(data.truncate(end))
        pd.testing.assert_frame_equal(part, sig.loc[:end], check_freq=False)
    assert svc.loads == 1 and list(port.used) == ["IPCA"]      # loaded once, recorded for the availability table
    assert port.used["IPCA"]["publication"]["lag_days"] == 45 and port.warnings == []


def test_marketdata_series_without_port_or_misaligned_port_fails_loudly():
    idx = pd.bdate_range("2024-01-01", periods=3, tz="UTC")
    bars = {"AAA": pd.DataFrame({"close": [1.0, 2.0, 3.0]}, index=idx)}
    with pytest.raises(DataUnavailableError, match="no point-in-time series port"):
        MarketData(bars).series("IPCA")
    bad = MarketData(bars, series_source=lambda code: pd.Series([1.0], index=idx[:1]))
    with pytest.raises(ValueError, match="not aligned"):
        bad.series("IPCA")


def test_marketdata_does_not_expose_the_port_past_its_truncation():
    """L4b: the port is a constructor argument, not a public attribute; the truncated view's private source only
    returns labels <= the truncation end, so nothing after t is reachable from a truncated MarketData."""
    svc = MemSeries({"IPCA": (row("IPCA", "M", 45), obs(["2023-12-01", "2024-01-01", "2024-02-01"], [1.0, 2.0, 3.0]))})
    data, port = macro_market(svc)
    assert not hasattr(data, "series_source") and "series_source" not in repr(data)
    end = ts("2024-02-20")
    cut = data.truncate(end)
    assert not hasattr(cut, "series_source")
    assert cut._series_source("IPCA").index.max() <= end                 # the wrapped source: prefix only
    pd.testing.assert_series_equal(cut.series("IPCA"), data.series("IPCA").loc[:end], check_freq=False)
    assert cut.truncate(ts("2024-01-31"))._series_source("IPCA").index.max() <= ts("2024-01-31")


def test_port_instants_are_lazy():
    calls = []
    idx = pd.bdate_range("2024-01-01", periods=2, tz="UTC")
    port = PitSeriesPort(MemSeries({}), idx, lambda: calls.append(1) or idx, av.INSTANT_V1)
    MarketData({"A": pd.DataFrame({"close": [1.0, 2.0]}, index=idx)}, series_source=port).truncate(idx[0])
    assert calls == []                                           # a run that reads no series needs no calendar


def test_research_cache_keeps_rules_apart():
    svc = MemSeries({"IPCA": (row("IPCA", "M", 45), obs(["2024-01-01"], [0.42]))})
    cache = CachedMarketData(svc)
    t = utc("2024-01-01 12:00")
    v1 = cache.series_pit("IPCA", t, av.INSTANT_V1)[0].iloc[0]
    v0 = cache.series_pit("IPCA", t, av.BY_DATE_V0)[0].iloc[0]
    assert np.isnan(v1) and v0 == 0.42
    assert np.isnan(cache.series_pit("IPCA", t, av.INSTANT_V1)[0].iloc[0]) and svc.loads == 2
