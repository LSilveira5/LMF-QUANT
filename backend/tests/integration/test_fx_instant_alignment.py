"""FX alignment by fixing INSTANT for 24/7 listings with daily bars (F8 audit, MEDIUM-1, option b).

Each rate carries the UTC time of day of its fixings (Binance close 00:00, BCB PTAX 17:00, FRED H.10 17:00; a cross:
its latest leg). A 24/7 daily bar of UTC day D closes at 00:00 UTC D+1: bars/valuation use the last fixing with
instant <= that close, fills at the open the last fixing with instant <= 00:00 UTC D. Guarantees proved here:
  (a) a 24/7 listing converted through PTAX/FRED -> IDENTICAL to the by-date rule (engine 0.3.0);
  (b) an exchange-calendar listing never uses the instant rule -> identical;
  (c) a USDT listing in a BRL account -> the bar of D uses the close of D at the close and of D-1 at the open;
  (d) a USDT->EUR cross (with PTAX) in a 24/7 listing -> the fixing of D, never the one of D+1 (PTAX 17:00 UTC);
  (e) causality: no fixing with an instant after the bar instant is used; truncation invariance; NAV identity.
SYNTHETIC values (fake series, fake Binance archive)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import InstrumentType
from lmf_quant.data import availability as av
from lmf_quant.data.calendars import session_schedule
from lmf_quant.data.fx import FIXING_TIME_UTC, FXRate, FXService
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services import instruments as ins
from tests.integration.test_instruments import SyntheticProvider
from tests.integration.test_series import FakeSeriesProvider, add_series
from tests.unit.test_binance_public import FakeArchive, _publish

pytestmark = pytest.mark.integration
H17 = pd.Timedelta(hours=17)


# --- FXRate.as_of: unit level -----------------------------------------------------------------------------------

def _rate(index, values, t):
    return FXRate("A", "B", pd.Series(values, index=pd.DatetimeIndex(index)), fixing_time=t)


def test_fixing_times_are_recorded_per_source():
    assert FIXING_TIME_UTC["BINANCE:USDTBRL"] == FIXING_TIME_UTC["BINANCE:USDCBRL"] == pd.Timedelta(0)
    assert all(FIXING_TIME_UTC[c] == H17 for c in FIXING_TIME_UTC if c.endswith("_PTAX") or c.startswith("FRED:"))


def test_binance_close_is_used_by_the_bar_that_closes_with_it():
    fix = pd.date_range("2024-01-01", "2024-01-10", freq="D")          # fixing dated D = close of UTC day D-1
    r = _rate(fix, np.arange(len(fix), dtype=float), pd.Timedelta(0))
    bars = pd.date_range("2024-01-02", "2024-01-08", freq="D", tz="UTC")
    close, stale_c = r.as_of(bars, utc_day_bars=True)
    opn, stale_o = r.as_of(bars, strictly_before=True, utc_day_bars=True)
    # bar D: close -> fixing dated D+1 (close of D); open -> fixing dated D (close of D-1)
    assert close.tolist() == [float(fix.get_loc(d.tz_convert(None) + pd.Timedelta(days=1))) for d in bars]
    assert opn.tolist() == [float(fix.get_loc(d.tz_convert(None))) for d in bars]
    assert stale_c == 0 and stale_o == 0
    # the by-date rule (unchanged) lags one day more on both sides
    old_c, _ = r.as_of(bars)
    old_o, _ = r.as_of(bars, strictly_before=True)
    assert (close - old_c).eq(1).all() and (opn - old_o).eq(1).all()


@pytest.mark.parametrize("seed", range(8))
def test_late_fixings_align_exactly_as_by_date(seed):
    """(a)/(d) at the unit level: any fixing time of day after 00:00 (PTAX/FRED 17:00, or a cross with them) gives
    the by-date result on every 24/7 daily bar, values and staleness, with gaps (weekends, holidays) included."""
    rng = np.random.default_rng(seed)
    fix = pd.bdate_range("2023-01-02", "2023-06-30")
    fix = fix[rng.random(len(fix)) > 0.1]                              # random holidays
    r = _rate(fix, rng.normal(5, 0.1, len(fix)), H17)
    bars = pd.date_range("2023-01-01", "2023-07-15", freq="D", tz="UTC")
    for before in (False, True):
        new, s_new = r.as_of(bars, strictly_before=before, utc_day_bars=True)
        old, s_old = r.as_of(bars, strictly_before=before)
        pd.testing.assert_series_equal(new, old)
        assert s_new == s_old


@pytest.mark.parametrize("t_hours", [0, 1, 13, 17, 23])
def test_no_fixing_after_the_bar_instant_is_used_and_truncation_invariance(t_hours):
    """(e) causality: the fixing used at each bar has instant <= the bar instant (close 00:00 UTC D+1, open
    00:00 UTC D); removing every fixing after an instant T changes nothing for bars whose instant is <= T."""
    rng = np.random.default_rng(t_hours)
    fix = pd.date_range("2024-01-01", "2024-04-30", freq="D")
    fix = fix[rng.random(len(fix)) > 0.2]
    t = pd.Timedelta(hours=t_hours)
    vals = np.arange(len(fix), dtype=float)                             # value = position: identifies the fixing
    r = _rate(fix, vals, t)
    bars = pd.date_range("2024-01-05", "2024-04-25", freq="D", tz="UTC")
    days = bars.tz_convert(None)
    for before, inst in ((False, days + pd.Timedelta(days=1)), (True, days)):
        used, _ = r.as_of(bars, strictly_before=before, utc_day_bars=True)
        ok = used.notna().to_numpy()
        used_inst = (fix + t)[used.to_numpy()[ok].astype(int)]
        assert (used_inst <= inst[ok]).all()
        # it is the LAST such fixing: the next one is after the bar instant
        nxt = used.to_numpy()[ok].astype(int) + 1
        has_next = nxt < len(fix)
        assert ((fix + t)[nxt[has_next]] > inst[ok][has_next]).all()
        for cut in pd.date_range("2024-02-01", "2024-04-01", freq="9D") + pd.Timedelta(hours=7):
            trunc = _rate(fix[fix + t <= cut], vals[fix + t <= cut], t)
            known = inst <= cut
            got, _ = trunc.as_of(bars[known], strictly_before=before, utc_day_bars=True)
            pd.testing.assert_series_equal(got, used[known])


def test_instant_alignment_needs_a_known_fixing_time():
    r = FXRate("A", "B", pd.Series([1.0], index=pd.DatetimeIndex(["2024-01-01"])))
    with pytest.raises(ValueError, match="no fixing time"):
        r.as_of(pd.DatetimeIndex(["2024-01-02"], tz="UTC"), utc_day_bars=True)


# --- routes: fixing instant of each rate (a cross: its latest leg) --------------------------------------------

DAYS = pd.date_range("2024-04-01", "2024-10-05", freq="D")              # USDT/BRL fixings (24/7)
BDAYS = pd.bdate_range("2024-04-01", "2024-10-05").drop(pd.DatetimeIndex(["2024-05-30", "2024-09-02"]))


@pytest.fixture
def fake():
    f = FakeSeriesProvider()
    f.data["USDTBRL"] = pd.Series(5.0 + 0.001 * np.arange(len(DAYS)), index=DAYS)    # strictly increasing
    f.data["1"] = pd.Series(4.9 + 0.002 * np.arange(len(BDAYS)), index=BDAYS)       # USD/BRL PTAX
    f.data["21619"] = pd.Series(5.4 + 0.003 * np.arange(len(BDAYS)), index=BDAYS)   # EUR/BRL PTAX
    f.data["DEXUSEU"] = pd.Series(1.08 + 0.0001 * np.arange(len(BDAYS)), index=BDAYS)
    return f


def _series(s):
    add_series(s, "BINANCE:USDTBRL", "USDTBRL", "brl_per_unit", "D")
    add_series(s, "USDBRL_PTAX", "1", "brl_per_unit", "D")
    add_series(s, "EURBRL_PTAX", "21619", "brl_per_unit", "D")
    add_series(s, "FRED:DEXUSEU", "DEXUSEU", "usd_per_unit", "D")


def test_route_fixing_times_and_lineage(db_session, fake):
    _series(db_session)
    fx = FXService(MarketDataService(db_session, ProviderRegistry([fake]), today=date(2024, 12, 1)))
    span = (date(2024, 4, 1), date(2024, 9, 30))
    expected = {("USDT", "BRL"): "00:00", ("BRL", "USDT"): "00:00", ("USD", "BRL"): "17:00",
                ("USDT", "EUR"): "17:00", ("EUR", "USDT"): "17:00", ("EUR", "USD"): "17:00"}
    for (b, q), hhmm in expected.items():
        r = fx.rate(b, q, *span)
        assert r.lineage()["fixing_time_utc"] == hhmm, (b, q)
        assert r.fixing_time == max(FIXING_TIME_UTC[leg["series"]] for leg in r.legs)
        assert all(leg["fixing_time_utc"] in ("00:00", "17:00") for leg in r.lineage()["legs"])


# --- end to end -------------------------------------------------------------------------------------------------

def _rows(pairs):
    out = []
    for d, p in pairs:
        ms = int(pd.Timestamp(d, tz="UTC").value // 1_000_000)
        out.append(f"{ms},{p},{p * 1.01},{p * 0.99},{p},100,{ms + 86_399_999},1,1,1,1,0")
    return "\n".join(out) + "\n"


KDAYS = [d.date() for d in pd.date_range("2024-04-01", "2024-09-30", freq="D")]


def _crypto(rng):
    return 100 * np.exp(np.cumsum(rng.normal(0, 0.03, len(KDAYS))))


@pytest.fixture
def env(db_session, tmp_path, fake):
    """BTC/ETH on BINANCE (24/7) quoted in USDT and copies quoted in USD; an XNYS equity in USD."""
    s = db_session
    rows = {c: ProviderRow(code=c, name=c) for c in ("binance_public", "synthetic")}
    s.add_all(rows.values())
    s.flush()
    files, px = {}, {}
    rng = np.random.default_rng(11)
    for sym in ("BTCUSDT", "ETHUSDT"):
        px[sym] = px[sym[:-1]] = _crypto(rng)          # the USD-labelled copy has the same synthetic prices
        for m in range(4, 10):
            sel = [i for i, d in enumerate(KDAYS) if d.month == m]
            for name in (sym, sym[:-1]):
                _publish(files, "monthly", name, f"2024-{m:02d}", _rows([(KDAYS[i], px[sym][i]) for i in sel]))
    archive = FakeArchive(tmp_path, files)
    _series(s)
    for t, cur in (("BTCUSDT", "USDT"), ("ETHUSDT", "USDT"), ("BTCUSD", "USD"), ("ETHUSD", "USD")):
        ins.create_listing(s, ticker=t, venue="BINANCE", currency=cur, instrument_type=InstrumentType.CRYPTO_SPOT,
                           instrument_type_source="test (synthetic currency label)",
                           provider_id=rows["binance_public"].id, provider_symbol=t)
    ins.create_listing(s, ticker="EQTY", venue="XNYS", currency="USD", instrument_type=InstrumentType.STOCK,
                       instrument_type_source="test", provider_id=rows["synthetic"].id, provider_symbol="EQTY")
    s.flush()
    svc = MarketDataService(s, ProviderRegistry([archive, fake, SyntheticProvider()]), today=date(2024, 12, 1))
    return s, svc, px


def _cfg(assets, currency, execution="next_open", end=date(2024, 9, 30)):
    return BacktestConfig(assets=assets, strategy="BUY_AND_HOLD", start_date=date(2024, 5, 1), end_date=end,
                          initial_capital=100_000, commission=0.001, slippage=0.0005, currency=currency,
                          risk_free=0.0, fractional_shares=True, execution=execution,
                          portfolio={"method": "equal_weight", "rebalance": "W"})


def _by_date(monkeypatch):
    """The pre-change behaviour: the legacy rule by_date_v0 (engine <= 0.6.1, kept for reruns) with every listing
    aligned by date (engine 0.3.0 rule). Runs made after this call default to it."""
    monkeypatch.setattr(av, "DEFAULT_RULE_NEW_RUNS", av.BY_DATE_V0)
    monkeypatch.setattr(BacktestRunner, "_utc_day_bars", lambda self, listing, cfg: False)


def _same(a, b):
    ea, eb = a.engine, b.engine
    pd.testing.assert_frame_equal(ea.timeseries, eb.timeseries, check_exact=True)
    pd.testing.assert_frame_equal(ea.asset_pnl, eb.asset_pnl, check_exact=True)
    pd.testing.assert_frame_equal(ea.orders.reset_index(drop=True), eb.orders.reset_index(drop=True),
                                  check_exact=True)
    pd.testing.assert_frame_equal(ea.quantities, eb.quantities, check_exact=True)


def _identity(out):
    ts, pnl = out.engine.timeseries, out.engine.asset_pnl
    rhs = (pnl.sum(axis=1) + ts["interest"] + ts["financing"] + ts["borrow_fee"] - ts["trading_costs"]).iloc[1:]
    assert np.allclose(ts["equity"].diff().iloc[1:], rhs, rtol=0, atol=1e-9 * ts["equity"].max())


@pytest.mark.parametrize("execution", ["next_open", "next_close"])
@pytest.mark.parametrize("currency, assets", [("BRL", ["BTCUSD", "ETHUSD"]),        # (a) PTAX leg
                                              ("EUR", ["BTCUSD", "ETHUSD"]),        # (a) FRED leg
                                              ("EUR", ["BTCUSDT", "ETHUSDT"])])     # (d) Binance x PTAX cross
def test_24_7_listings_through_ptax_or_fred_are_identical_to_the_by_date_rule(env, monkeypatch, execution,
                                                                              currency, assets):
    s, svc, _ = env
    new = BacktestRunner(s, svc).run(_cfg(assets, currency, execution), persist=False)
    conv = new.backtest.data_snapshot["currency"]["conversions"]
    assert all("by fixing instant" in conv[a]["rule"] and conv[a]["fixing_time_utc"] == "17:00" for a in assets)
    _by_date(monkeypatch)
    old = BacktestRunner(s, svc).run(_cfg(assets, currency, execution), persist=False)
    _same(new, old)
    old_conv = old.backtest.data_snapshot["currency"]["conversions"]
    for a in assets:     # same series, same staleness: only the rule text names the method
        assert {k: v for k, v in conv[a].items() if k != "rule"} == {k: v for k, v in old_conv[a].items()
                                                                       if k != "rule"}
    assert new.engine.orders["exec_ts"].nunique() > 10           # weekly rebalances: many fills
    _identity(new)


def test_exchange_calendar_listing_keeps_the_by_date_rule(env, monkeypatch):
    """(b) by_date_v0 (reruns): an XNYS listing (mixed with a 24/7 one) never uses the 24/7 instant branch; results
    equal the pure by-date run. instant_v1 (new runs, engine 0.7.0): converted at its SESSION instants - on XNYS
    sessions the PTAX (17:00 UTC) gives the by-date result (the close is after it, the open before it), so the runs
    are identical up to the first synthetic bar on a US holiday (not a session: bounded conservatively, warned)."""
    s, svc, _ = env
    calls = []
    orig = FXRate.as_of

    def spy(self, index, strictly_before=False, utc_day_bars=False, **kw):
        calls.append((self.pair, len(index), utc_day_bars))
        return orig(self, index, strictly_before, utc_day_bars, **kw)

    monkeypatch.setattr(FXRate, "as_of", spy)
    legacy = BacktestRunner(s, svc, availability_rule=av.BY_DATE_V0)
    out = legacy.run(_cfg(["EQTY"], "BRL"), persist=False)
    assert calls and not any(flag for *_, flag in calls)
    assert out.backtest.data_snapshot["availability_rule"] == av.BY_DATE_V0
    assert out.backtest.data_snapshot["currency"]["conversions"]["EQTY"]["rule"].startswith("bars and valuation")
    mixed = legacy.run(_cfg(["EQTY", "BTCUSDT"], "BRL"), persist=False)
    conv = mixed.backtest.data_snapshot["currency"]["conversions"]
    assert conv["EQTY"]["rule"].startswith("bars and valuation") and "by fixing instant" in conv["BTCUSDT"]["rule"]

    new = BacktestRunner(s, svc).run(_cfg(["EQTY"], "BRL"), persist=False)       # a new run: instant_v1
    assert new.backtest.data_snapshot["availability_rule"] == av.INSTANT_V1
    conv = new.backtest.data_snapshot["currency"]["conversions"]["EQTY"]
    assert conv["rule"].startswith("instant_v1, by fixing instant") and "calendar XNYS" in conv["rule"]
    assert any(w["code"] == "bar_instants_fallback" and "EQTY" in w["message"] for w in new.warnings)
    sessions = session_schedule("XNYS", "2024-04-01", "2024-09-30").index
    holidays = [d for d in new.engine.timeseries.index if d not in sessions]
    assert holidays and holidays[0] == pd.Timestamp("2024-05-27", tz="UTC")       # Memorial Day
    cut = holidays[0] - pd.Timedelta(days=1)
    pd.testing.assert_frame_equal(new.engine.timeseries.loc[:cut], out.engine.timeseries.loc[:cut], check_exact=True)

    _by_date(monkeypatch)
    pd.testing.assert_frame_equal(BacktestRunner(s, svc).run(_cfg(["EQTY"], "BRL"), persist=False).engine.timeseries,
                                  out.engine.timeseries, check_exact=True)


@pytest.mark.parametrize("execution", ["next_open", "next_close"])
def test_usdt_listing_in_brl_uses_the_close_of_its_own_day(env, fake, execution):
    """(c) bar of D: valuation at the USDT/BRL close of D (dated D+1, instant 00:00 UTC D+1 = the bar close);
    fills at the open at the close of D-1 (dated D, instant 00:00 UTC D = the bar open)."""
    s, svc, px = env
    out = BacktestRunner(s, svc).run(_cfg(["BTCUSDT"], "BRL", execution), persist=False)
    usdt = fake.data["USDTBRL"]
    eng = out.engine
    q = eng.quantities["BTCUSDT"]
    last = pd.Timestamp("2024-09-30")
    k = KDAYS.index(date(2024, 9, 30))
    held = q.iloc[-1] * px["BTCUSDT"][k] * usdt.loc[last + pd.Timedelta(days=1)]
    assert eng.timeseries["equity"].iloc[-1] == pytest.approx(held + eng.timeseries["cash"].iloc[-1], rel=1e-12)
    for _, o in eng.orders.iterrows():
        d = o["exec_ts"].tz_convert(None).normalize()
        rate = usdt.loc[d] if execution == "next_open" else usdt.loc[d + pd.Timedelta(days=1)]
        assert o["ref_price"] == pytest.approx(px["BTCUSDT"][KDAYS.index(d.date())] * rate, rel=1e-12)
    conv = out.backtest.data_snapshot["currency"]["conversions"]["BTCUSDT"]
    assert conv["fixing_time_utc"] == "00:00" and conv["max_staleness_days"] == 0
    _identity(out)


def test_usdt_listing_truncation_invariance(env):
    """(e) end to end: a run ending earlier (which loads the close of its last day, dated end+1) reproduces the
    longer run on every common bar - nothing printed after a bar's close is used for it."""
    s, svc, _ = env
    full = BacktestRunner(s, svc).run(_cfg(["BTCUSDT", "ETHUSDT"], "BRL"), persist=False).engine.timeseries
    cut = BacktestRunner(s, svc).run(_cfg(["BTCUSDT", "ETHUSDT"], "BRL", end=date(2024, 8, 14)),
                                     persist=False).engine.timeseries
    common = cut.index
    assert len(common) > 90
    assert np.allclose(full.loc[common, "equity"].to_numpy(), cut["equity"].to_numpy(), rtol=1e-12, atol=1e-8)
