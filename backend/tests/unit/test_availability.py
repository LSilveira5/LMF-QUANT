"""PIT availability by instant (data.availability) and the FX rules by_date_v0 / instant_v1. SYNTHETIC values."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data import availability as av
from lmf_quant.data.calendars import _Listing, session_schedule
from lmf_quant.data.fx import EQUALITY_CAUSAL_FIXINGS, FIXING_TIME_UTC, FXRate
from lmf_quant.data.series import SeriesFrequency

H17 = pd.Timedelta(hours=17)
Z = pd.Timedelta(0)


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def utc(*xs):
    return pd.DatetimeIndex([ts(x) for x in xs])


# --- pit_align ----------------------------------------------------------------------------------------------------

def test_equality_is_allowed_at_the_close_and_only_causal_equality_at_the_open():
    v, a, t = [1.0, 2.0], utc("2024-01-01 00:00", "2024-01-02 00:00"), utc("2024-01-02 00:00")
    assert av.pit_align(v, a, t).values.tolist() == [2.0]
    assert av.pit_align(v, a, t, strictly_before=True).values.tolist() == [1.0]
    assert av.pit_align(v, a, t, strictly_before=True, equality_causal=True).values.tolist() == [2.0]


def test_staleness_and_no_fill():
    v, a = [1.0, np.nan, 3.0], utc("2024-01-01 17:00", "2024-01-02 17:00", "2024-01-04 17:00")
    at = utc("2024-01-01 12:00", "2024-01-02 18:00", "2024-01-04 16:59", "2024-01-06 17:00")
    r = av.pit_align(v, a, at)
    assert np.isnan(r.values.iloc[0]) and pd.isna(r.staleness.iloc[0]) and r.position[0] == -1
    assert np.isnan(r.values.iloc[1])                 # a published NaN stays NaN: never replaced by an older value
    assert np.isnan(r.values.iloc[2]) and r.position[2] == 1
    assert r.values.iloc[3] == 3.0 and r.staleness.iloc[3] == pd.Timedelta(days=2)
    assert r.staleness.iloc[1] == pd.Timedelta(hours=1)


def test_nat_availability_is_never_used_and_order_is_enforced():
    a = pd.DatetimeIndex([ts("2024-01-01"), ts("2024-01-03"), pd.NaT])
    r = av.pit_align([1.0, 2.0, 3.0], a, utc("2030-01-01"))
    assert r.values.tolist() == [2.0] and r.position.tolist() == [1]
    with pytest.raises(ValueError, match="non-decreasing"):
        av.pit_align([1.0, 2.0], utc("2024-01-02", "2024-01-01"), utc("2024-01-03"))
    with pytest.raises(ValueError):
        av.pit_align([1.0], utc("2024-01-02", "2024-01-03"), utc("2024-01-03"))


def test_naive_instants_are_utc():
    r1 = av.pit_align([1.0], pd.DatetimeIndex(["2024-01-01 17:00"]), pd.DatetimeIndex(["2024-01-01 17:00"]))
    sp = pd.DatetimeIndex(["2024-01-01 14:00"]).tz_localize("America/Sao_Paulo")      # = 17:00 UTC
    r2 = av.pit_align([1.0], utc("2024-01-01 17:00"), sp)
    assert r1.values.tolist() == [1.0] and r2.values.tolist() == [1.0]


@settings(derandomize=True, max_examples=200, deadline=None)
@given(st.lists(st.integers(0, 2000), min_size=1, max_size=40), st.lists(st.integers(0, 2000), min_size=1, max_size=40),
       st.integers(0, 2000), st.booleans(), st.booleans())
def test_truncation_invariance_by_instant(avail_h, at_h, cut_h, strictly, causal):
    """Removing every value available after an instant T changes nothing for any instant <= T; the value used is
    always available at (or, strictly, before) the instant."""
    base = ts("2024-01-01")
    avail = pd.DatetimeIndex(sorted(base + pd.Timedelta(hours=h) for h in avail_h))
    at = pd.DatetimeIndex([base + pd.Timedelta(hours=h) for h in at_h])
    vals = np.arange(len(avail), dtype=float)
    full = av.pit_align(vals, avail, at, strictly, causal)
    ok = full.position >= 0
    used = avail[full.position[ok]]
    if strictly and not causal:
        assert (used < at[ok]).all()
    else:
        assert (used <= at[ok]).all()
    cut = base + pd.Timedelta(hours=cut_h)
    keep = avail <= cut
    trunc = av.pit_align(vals[keep], avail[keep], at[at <= cut], strictly, causal)
    pd.testing.assert_series_equal(trunc.values, full.values[at <= cut])


# --- bar_instants -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("cal, day, open_, close", [
    ("XNYS", "2024-07-01", "13:30", "20:00"), ("XNYS", "2024-01-02", "14:30", "21:00"),     # DST: EDT / EST
    ("XLON", "2024-07-01", "07:00", "15:30"), ("XLON", "2024-01-02", "08:00", "16:30"),     # BST / GMT
    ("XTKS", "2024-01-04", "00:00", "06:00"), ("XTKS", "2024-11-05", "00:00", "06:30"),     # 15:30 JST from 2024-11-05
])
def test_daily_bars_use_the_session_open_and_close(cal, day, open_, close):
    b = av.bar_instants(utc(day), cal, Frequency.D1)
    assert b.open[0] == ts(f"{day} {open_}") and b.close[0] == ts(f"{day} {close}")


def test_b3_daily_matches_the_calendar_schedule_and_listing_objects():
    days = pd.DatetimeIndex(session_schedule("BVMF", "2024-01-01", "2024-12-31").index[::17])
    sched = session_schedule("BVMF", "2024-01-01", "2024-12-31").loc[days]
    for cal in ("BVMF", _Listing("BVMF", "BVMF"), _Listing(None, "BVMF")):
        b = av.bar_instants(days, cal, "1d")
        assert (b.close == pd.DatetimeIndex(sched["market_close"])).all()
        assert (b.open == pd.DatetimeIndex(sched["market_open"])).all()
        assert (b.open < b.close).all() and (b.close.normalize() == days).all()


def test_24_7_daily_is_the_utc_day():
    days = pd.date_range("2024-03-01", "2024-03-31", freq="D", tz="UTC")
    b = av.bar_instants(days, "BINANCE", Frequency.D1)
    assert (b.open == days).all() and (b.close == days + pd.Timedelta(days=1)).all()
    assert av.is_continuous(_Listing("24/7", "BINANCE"))


def test_no_calendar_or_no_session_is_data_not_available():
    for cal in (None, "TESOURO_DIRETO", "NOPE", _Listing(None, None)):
        with pytest.raises(DataUnavailableError, match="no trading calendar"):
            av.bar_instants(utc("2024-01-02"), cal, Frequency.D1)
    with pytest.raises(DataUnavailableError, match="not sessions"):
        av.bar_instants(utc("2024-07-04"), "XNYS", Frequency.D1)        # Independence Day
    with pytest.raises(ValueError, match="00:00 UTC"):
        av.bar_instants(utc("2024-07-01 13:30"), "XNYS", Frequency.D1)


def test_intraday_close_is_capped_at_the_session_close():
    labels = utc("2024-07-01 13:30", "2024-07-01 19:30", "2024-07-03 16:30", "2024-01-02 20:30")
    b = av.bar_instants(labels, "XNYS", Frequency.H1)
    assert (b.open == labels).all()
    assert list(b.close) == [ts("2024-07-01 14:30"), ts("2024-07-01 20:00"),       # capped at the 16:00 EDT close
                             ts("2024-07-03 17:00"),                               # early close 13:00 EDT
                             ts("2024-01-02 21:00")]                               # 16:00 EST
    b4 = av.bar_instants(utc("2024-07-01 17:30"), "XNYS", Frequency.H4)
    assert b4.close[0] == ts("2024-07-01 20:00")
    c = av.bar_instants(utc("2024-03-01 20:00", "2024-03-02 00:00"), "BINANCE", Frequency.H4)
    assert list(c.close) == [ts("2024-03-02 00:00"), ts("2024-03-02 04:00")]
    late = av.bar_instants(utc("2024-07-01 21:00"), "XNYS", Frequency.M15)          # after hours: its own interval
    assert late.close[0] == ts("2024-07-01 21:15")


def test_weekly_and_monthly_open_at_the_first_session_of_the_period():
    w = av.bar_instants(utc("2024-07-05", "2024-01-05"), "XNYS", Frequency.W1)
    assert list(w.close) == [ts("2024-07-05 20:00"), ts("2024-01-05 21:00")]
    assert list(w.open) == [ts("2024-07-01 13:30"), ts("2024-01-02 14:30")]        # Jan 1 is a holiday
    m = av.bar_instants(utc("2024-07-31", "2024-01-31", "2024-03-28"), "XLON", Frequency.MO1)
    assert list(m.open) == [ts("2024-07-01 07:00"), ts("2024-01-02 08:00"), ts("2024-03-01 08:00")]
    assert list(m.close) == [ts("2024-07-31 15:30"), ts("2024-01-31 16:30"), ts("2024-03-28 16:30")]
    c = av.bar_instants(utc("2024-07-05"), "BINANCE", "1w")
    assert c.open[0] == ts("2024-06-29") and c.close[0] == ts("2024-07-06")        # W-FRI week starts Saturday


# --- available_at / publication table -----------------------------------------------------------------------------

def test_fx_fixing_instants():
    d = pd.DatetimeIndex(["2024-01-05"])
    assert av.available_at(d, av.fx_publication("USDBRL_PTAX"))[0] == ts("2024-01-05 17:00")
    assert av.available_at(d, av.fx_publication("FRED:DEXUSEU"))[0] == ts("2024-01-05 17:00")
    assert av.available_at(d, av.fx_publication("BINANCE:USDTBRL"))[0] == ts("2024-01-05")
    assert av.fixing_available_at(d, H17)[0] == ts("2024-01-05 17:00")
    with pytest.raises(DataUnavailableError):
        av.fx_publication("NOPE")


def test_series_publication_rules():
    ipca = av.series_publication("IPCA", "M", 45)
    assert (ipca.lag_days, av.hhmm(ipca.time_utc), ipca.assumed, ipca.time_assumed) == (45, "24:00", False, False)
    assert av.available_at(pd.DatetimeIndex(["2024-01-01"]), ipca)[0] == ts("2024-02-16")   # 01-01 + 45d, 24:00
    assert not ipca.lag_typical                     # documented with evidence (table): not "typical"
    meta = av.series_publication("FRED:CPIAUCSL", "M", 45)
    assert not meta.assumed and meta.time_assumed and meta.lag_days == 45
    assert meta.lag_typical and meta.record()["lag_typical"] is True      # catalog metadata lag: typical (M2)
    # D2 worst-case defaults (audit M2; before: D 1, W 7, M 45, Q 120 calendar days)
    for f, lag in (("W", 14), ("M", 65), ("Q", 150)):
        p = av.series_publication("X", SeriesFrequency(f))
        assert p.assumed and p.lag_days == lag and p.time_utc == av.END_OF_DAY and p.basis == av.CALENDAR_DAYS
        assert not p.lag_typical
    d = av.series_publication("X", SeriesFrequency("D"))
    assert d is av.DEFAULT_DAILY and "D" not in av.DEFAULT_LAG_DAYS
    assert (d.basis, d.lag_days, d.time_utc, d.assumed, d.time_assumed) == (av.NEXT_OBSERVATION, 0, av.END_OF_DAY,
                                                                            True, True)
    for f in ("A", "IRR"):
        with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE"):
            av.series_publication("X", f)
    cftc = av.series_publication("CFTC:088691.OI", "W", 6, provider="cftc")
    assert av.available_at(pd.DatetimeIndex(["2024-01-02"]), cftc)[0] == ts("2024-01-08 20:30")


def test_next_observation_basis():
    """SOFR of Friday is published on Monday (next business day): never usable on the weekend."""
    sofr = av.series_publication("NYFED:SOFR", "D", 1)
    d = pd.DatetimeIndex(["2024-01-04", "2024-01-05", "2024-01-08"])
    a = av.available_at(d, sofr)
    assert list(a[:2]) == [ts("2024-01-05 19:30"), ts("2024-01-08 19:30")] and pd.isna(a[2])
    r = av.pit_align([1.0, 2.0, 3.0], a, utc("2024-01-07 00:00", "2024-01-08 21:00"))
    assert r.values.tolist() == [1.0, 2.0]
    with pytest.raises(ValueError, match="strictly increasing"):
        av.available_at(pd.DatetimeIndex(["2024-01-05", "2024-01-05"]), sofr)


def _catalog():
    from lmf_quant.data.providers import (
        bcb_sgs,
        binance_fx,
        bls,
        boj,
        cftc,
        coinbase_public,
        ecb,
        eurostat,
        frb,
        fred,
        nyfed,
    )
    return [s for m in (bcb_sgs, binance_fx, bls, boj, cftc, coinbase_public, ecb, eurostat, frb, fred, nyfed)
            for s in m.CATALOG]


def test_table_matches_the_catalogs():
    cat = {s.code: s for s in _catalog()}
    assert set(av.SERIES_PUBLICATION) <= set(cat), set(av.SERIES_PUBLICATION) - set(cat)   # no typo
    for code, p in av.SERIES_PUBLICATION.items():
        meta = cat[code].publication_lag_days
        if p.basis == av.CALENDAR_DAYS and meta is not None:
            assert p.lag_days == meta, code          # the table never contradicts the documented metadata lag
    for s in cat.values():                            # every catalog series has a rule (or an explicit D2 default)
        assert av.publication_of(s).time_utc <= av.END_OF_DAY
    for code in FIXING_TIME_UTC:                      # a PTAX/H.10/Binance series = its FX fixing instant
        if code in cat:
            assert av.SERIES_PUBLICATION[code].time_utc == FIXING_TIME_UTC[code], code


def test_availability_table_shape():
    cat = {s.code: s for s in _catalog()}
    sel = [cat["IPCA"], cat["NYFED:SOFR"], cat["CDI"], cat["FRED:CPIAUCSL"]]
    t = av.availability_table("instant_v1", ["USDBRL_PTAX", "BINANCE:USDTBRL", "USDBRL_PTAX"], sel)
    assert t == {
        "rule": "instant_v1",
        "fx": {"BINANCE:USDTBRL": {"time_utc": "00:00", "equality_causal": True},
               "USDBRL_PTAX": {"time_utc": "17:00", "equality_causal": False}},
        "series": {
            "CDI": {"basis": "next_observation", "lag_days": 0, "time_utc": "24:00", "assumed": True,
                    "time_assumed": True, "lag_typical": False},
            "FRED:CPIAUCSL": {"basis": "calendar_days", "lag_days": 45, "time_utc": "24:00", "assumed": False,
                              "time_assumed": True, "lag_typical": True},
            "IPCA": {"basis": "calendar_days", "lag_days": 45, "time_utc": "24:00", "assumed": False,
                     "time_assumed": False, "lag_typical": False},
            "NYFED:SOFR": {"basis": "next_observation", "lag_days": 0, "time_utc": "19:30", "assumed": False,
                           "time_assumed": False, "lag_typical": False}}}
    assert list(t["series"]) == sorted(t["series"]) and av.assumed_series(t) == ["CDI"]
    assert av.typical_series(t) == ["FRED:CPIAUCSL"]
    assert av.availability_table("instant_v1", reversed(["USDBRL_PTAX", "BINANCE:USDTBRL"]), sel[::-1]) == t
    with pytest.raises(ValueError, match="unknown availability rule"):
        av.availability_table("nope")


def test_daily_default_never_uses_a_friday_value_on_the_weekend_or_a_holiday():
    """M2: a FRED-like business-day daily series WITHOUT any documented lag (e.g. a DGS10-like H.15 series): the D2
    default is the next observation of the series, end of the day - the Friday value is NOT usable on Saturday,
    Sunday or on a Monday holiday; it becomes usable at the end of the day of the next published observation."""
    p = av.series_publication("FRED:DGS10_LIKE", "D")
    # Fri 2024-01-12, Mon 2024-01-15 is MLK day (no observation), Tue 2024-01-16, Wed 2024-01-17
    d = pd.DatetimeIndex(["2024-01-11", "2024-01-12", "2024-01-16", "2024-01-17"])
    a = av.available_at(d, p)
    assert list(a[:3]) == [ts("2024-01-13 00:00"), ts("2024-01-17 00:00"), ts("2024-01-18 00:00")] and pd.isna(a[3])
    at = utc("2024-01-12 23:59", "2024-01-13 12:00", "2024-01-14 12:00", "2024-01-15 21:00", "2024-01-16 21:00",
             "2024-01-17 00:00", "2024-01-20 12:00")
    got = av.pit_align([1.0, 2.0, 3.0, 4.0], a, at).values.tolist()
    # Thursday's value only from Sat 00:00 (end of Friday, its next observation); Friday's never on Sat/Sun/the
    # holiday nor during Tuesday; the last observation (Wed) never
    assert np.isnan(got[0]) and got[1:5] == [1.0, 1.0, 1.0, 1.0]
    assert got[5:] == [2.0, 3.0]
    # the old default (1 calendar day) WOULD have leaked: Friday's value on Saturday 00:00
    old = av.Publication(1, av.END_OF_DAY, av.CALENDAR_DAYS, True, True)
    assert av.pit_align([1.0, 2.0, 3.0, 4.0], av.available_at(d, old), utc("2024-01-14 12:00")).values.iloc[0] == 2.0


def test_monthly_default_does_not_leak_a_pce_like_60_day_release():
    """M2: a monthly series released ~60 days after its reference-month start (PCE-like: March released at the end
    of April = 2024-03-01 + 60 days), WITHOUT documented lag: with the D2 default of 65 days its value is never used
    before the real release (the old 45-day default used it 15 days early)."""
    p = av.series_publication("X:PCE_LIKE", "M")
    obs_dates = pd.DatetimeIndex(["2024-01-01", "2024-02-01", "2024-03-01"])
    released = obs_dates + pd.Timedelta(days=60)                      # real (synthetic) release dates
    a = av.available_at(obs_dates, p)
    assert (a.tz_convert(None) > released).all()                      # never before the release
    at = utc(*[str(r.date()) for r in released])                       # at each release day
    r = av.pit_align([1.0, 2.0, 3.0], a, at).values.tolist()
    assert np.isnan(r[0]) and r[1:] == [1.0, 2.0]                         # March's value not usable on its release day
    old = av.Publication(45, av.END_OF_DAY, av.CALENDAR_DAYS, True, True)
    assert (av.available_at(obs_dates, old).tz_convert(None) < released).all()     # the old default leaked


def test_recorded_entries_without_lag_typical_still_replay():
    """Tables recorded before the lag_typical field: the entry reads as lag_typical False and replays its recorded
    lag/time/basis unchanged; a new entry round-trips the flag."""
    old = {"basis": "calendar_days", "lag_days": 45, "time_utc": "24:00", "assumed": False, "time_assumed": True}
    p = av.publication_from_record(old)
    assert (p.lag_days, p.time_utc, p.basis, p.assumed, p.time_assumed, p.lag_typical) == (
        45, av.END_OF_DAY, av.CALENDAR_DAYS, False, True, False)
    new = av.series_publication("FRED:CPIAUCSL", "M", 45).record()
    assert av.publication_from_record(new).record() == new and new["lag_typical"] is True
    assert av.publication_from_record(av.DEFAULT_DAILY.record()).record() == av.DEFAULT_DAILY.record()
    assert "next observation" in av.DEFAULT_DAILY.describe() and "65 days" in av.series_publication("X", "M").describe()


def test_series_rows_resolve_like_series_info():
    class Row:   # the data_series columns read
        code, frequency, publication_lag_days, provider_code = "CFTC:X", "W", 6, "cftc"
    assert av.publication_of(Row()).time_utc == pd.Timedelta(hours=20, minutes=30)


# --- FX: by_date_v0 preserved, instant_v1 -------------------------------------------------------------------------

def _legacy_as_of(self, index, strictly_before=False, utc_day_bars=False):
    """Verbatim copy of FXRate.as_of before the availability block (HEAD 8273a1f)."""
    if self.base == self.quote:
        return pd.Series(1.0, index=index), 0
    days = index.tz_convert(None).normalize() if index.tz is not None else index.normalize()
    fix_days = self.series.index.as_unit("ns").to_numpy()
    if utc_day_bars:
        if self.fixing_time is None:
            raise ValueError(f"{self.pair}: no fixing time of day known; cannot align by instant.")
        fix = (self.series.index + self.fixing_time).as_unit("ns").to_numpy()
        at = (days if strictly_before else days + pd.Timedelta(days=1)).as_unit("ns").to_numpy()
        pos = np.searchsorted(fix, at, side="right") - 1
    else:
        pos = np.searchsorted(fix_days, days.as_unit("ns").to_numpy(),
                              side="left" if strictly_before else "right") - 1
    known = pos >= 0
    safe = np.clip(pos, 0, None)
    vals = np.where(known, self.series.to_numpy()[safe], np.nan)
    lag = (days.as_unit("ns").to_numpy() - fix_days[safe]).astype("timedelta64[D]").astype(int)
    stale = np.where(known, np.maximum(lag, 0), 0)
    return pd.Series(vals, index=index), int(stale.max()) if len(stale) else 0


def _rate(fix, vals, t, causal=False):
    return FXRate("A", "B", pd.Series(vals, index=pd.DatetimeIndex(fix)), fixing_time=t, equality_causal=causal)


def _cases(seed):
    rng = np.random.default_rng(seed)
    fix = pd.bdate_range("2023-01-02", "2023-06-30") if seed % 2 else pd.date_range("2023-01-01", "2023-06-30")
    fix = fix[rng.random(len(fix)) > 0.15]
    bars = [pd.date_range("2022-12-25", "2023-07-10", freq="D", tz="UTC"),
            pd.DatetimeIndex(session_schedule("XNYS", "2022-12-20", "2023-07-10").index),
            pd.date_range("2023-02-01", "2023-02-05", freq="h", tz="UTC"),              # intraday labels
            pd.date_range("2023-01-01", "2023-07-01", freq="D")]                        # naive
    return fix, rng.normal(5, 0.1, len(fix)), bars


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("t", [Z, pd.Timedelta(hours=1), H17, None])
def test_by_date_v0_is_the_legacy_behaviour(seed, t):
    fix, vals, bars = _cases(seed)
    r = _rate(fix, vals, t)
    for idx in bars:
        for before in (False, True):
            for utc_days in ((False, True) if t is not None else (False,)):
                exp = _legacy_as_of(r, idx, before, utc_days)
                for got in (r.as_of(idx, before, utc_days), r.as_of(idx, before, utc_days, rule=av.BY_DATE_V0)):
                    pd.testing.assert_series_equal(got[0], exp[0], check_exact=True)
                    assert got[1] == exp[1]
    same = FXRate("A", "A", pd.Series(dtype=float))
    pd.testing.assert_series_equal(same.as_of(bars[0])[0], _legacy_as_of(same, bars[0])[0])


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("t, causal", [(Z, True), (H17, False), (pd.Timedelta(hours=13), False)])
def test_instant_v1_on_24_7_daily_bars_equals_the_current_instant_branch(seed, t, causal):
    fix, vals, bars = _cases(seed)
    r = _rate(fix, vals, t, causal)
    days = bars[0]
    b = av.bar_instants(days, "BINANCE", Frequency.D1)
    for before, at in ((False, b.close), (True, b.open)):
        new, s_new = r.as_of(days, before, rule=av.INSTANT_V1, at=at)
        old, s_old = _legacy_as_of(r, days, before, True)
        pd.testing.assert_series_equal(new, old, check_exact=True)
        # staleness = whole days from the fixing instant to the bar instant (legacy: bar date - fixing date)
        assert s_new >= 0 and abs(s_new - s_old) <= 1


def test_instant_v1_equality_at_the_open_only_for_causal_routes():
    fix = pd.date_range("2024-01-01", "2024-01-10")
    days = pd.date_range("2024-01-03", "2024-01-05", tz="UTC")
    at = av.bar_instants(days, "BINANCE", "1d").open
    causal = _rate(fix, np.arange(10.0), Z, True).as_of_instants(days, at, strictly_before=True)[0]
    strict = _rate(fix, np.arange(10.0), Z, False).as_of_instants(days, at, strictly_before=True)[0]
    assert causal.tolist() == [2.0, 3.0, 4.0] and strict.tolist() == [1.0, 2.0, 3.0]
    # 00:00 UTC closes only: Binance (F8) and Coinbase (decision 2026-10-15)
    assert EQUALITY_CAUSAL_FIXINGS == {"BINANCE:USDTBRL", "BINANCE:USDCBRL", "COINBASE:USDT-USD", "COINBASE:USDT-USDC"}


def test_instant_v1_venue_closing_before_the_fixing_uses_the_previous_one():
    """D1: Tokyo closes 06:00 UTC, before the PTAX (17:00 UTC): the bar of D is marked with the fixing of D-1
    (by_date_v0 used the one of D - a look-ahead kept for reruns). NYSE closes after it: the fixing of D."""
    fix = pd.bdate_range("2024-01-01", "2024-01-31")
    r = _rate(fix, np.arange(len(fix), dtype=float), H17)
    for cal, shift in (("XTKS", 1), ("XNYS", 0)):
        days = pd.DatetimeIndex(session_schedule(cal, "2024-01-09", "2024-01-26").index)
        b = av.bar_instants(days, cal, "1d")
        close, _ = r.as_of(days, rule=av.INSTANT_V1, at=b.close)
        opn, _ = r.as_of(days, True, rule=av.INSTANT_V1, at=b.open)
        old, _ = r.as_of(days)
        prev = np.array([fix.get_loc(fix[fix < d.tz_convert(None)][-1]) for d in days], dtype=float)
        assert close.tolist() == (prev if shift else old.to_numpy()).tolist()
        assert opn.tolist() == prev.tolist()               # both venues open before 17:00 UTC
    hourly = pd.date_range("2024-01-10 14:30", "2024-01-10 20:30", freq="h", tz="UTC")
    b = av.bar_instants(hourly, "XNYS", Frequency.H1)
    got, _ = r.as_of(hourly, rule=av.INSTANT_V1, at=b.close)
    d10 = float(fix.get_loc(pd.Timestamp("2024-01-10")))
    assert got.tolist() == [d10 - 1] * 2 + [d10] * 5       # fixing of D only from 17:00 UTC: no intraday look-ahead


def test_rule_arguments_are_checked():
    r = _rate(pd.date_range("2024-01-01", "2024-01-05"), np.ones(5), H17)
    idx = pd.date_range("2024-01-02", "2024-01-03", tz="UTC")
    with pytest.raises(ValueError, match="unknown availability rule"):
        r.as_of(idx, rule="x")
    with pytest.raises(ValueError, match="needs the bar instants"):
        r.as_of(idx, rule=av.INSTANT_V1)
    with pytest.raises(ValueError, match="by_date_v0 option"):
        r.as_of(idx, utc_day_bars=True, rule=av.INSTANT_V1, at=idx)
    with pytest.raises(ValueError, match="instant_v1 input"):
        r.as_of(idx, at=idx)
    with pytest.raises(ValueError, match="no fixing time"):
        _rate(pd.date_range("2024-01-01", "2024-01-05"), np.ones(5), None).as_of_instants(idx, idx)
