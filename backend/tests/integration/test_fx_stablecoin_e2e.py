"""Stablecoin FX end to end (F8 audit LOW-6) and adversarial checks of the alignment by fixing INSTANT.

What the runner EFFECTIVELY applies, bar by bar (not only ``FXRate.series``):
  * USDT listing (24/7, daily) in a BRL account: market value of bar D = qty x close(D) x USDT/BRL close of D (fixing
    dated D+1); fills at the open = open(D) x close of D-1 (fixing dated D); at the close = close(D) x fixing D+1.
  * snapshot replay of a run with a stablecoin leg (services.experiments): bit-identical after the live data change.
  * USDT listing in a EUR account (Binance x PTAX cross, 17:00 UTC): never the PTAX of D+1, weekends carry Friday.
  * USD listing (24/7) in a BRL account through PTAX: weekends/holidays/gaps carry the last fixing, nothing is filled
    into the rate series, staleness is reported.
  * end_date = yesterday / today / in the future: never a fixing after ``today - 1`` (the clip of the data service).
  * by_date_v0 (reruns): weekly/monthly (and intraday) keep the by-date rule; instant_v1 (new runs, engine 0.7.0):
    weekly/monthly close at the close of the last session, fills at the open of the FIRST session of the period;
    intraday bars never use a PTAX published after the bar; mixed 24/7 + B3 + NYSE: one alignment per listing.
  * NAV identity on every run.
SYNTHETIC values (fake series, fake Binance archive)."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import Frequency, InstrumentType
from lmf_quant.data import availability as av
from lmf_quant.data.calendars import session_schedule
from lmf_quant.data.fx import FXRate, FXService
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.data.snapshots import RecordingMarketData, SnapshotData, SnapshotMarketData
from lmf_quant.database.models import Asset, DatasetSnapshot, Experiment
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.services import experiments as exps
from lmf_quant.services import instruments as ins
from tests.integration.test_instruments import SyntheticProvider
from tests.integration.test_series import FakeSeriesProvider, add_series
from tests.unit.test_binance_public import FakeArchive, _publish

pytestmark = pytest.mark.integration

KDAYS = [d.date() for d in pd.date_range("2024-04-01", "2024-09-30", freq="D")]   # 24/7 klines (UTC days)
FIXDAYS = pd.date_range("2024-04-01", "2024-10-05", freq="D")                      # USDT/BRL fixings (24/7)
BR_HOLIDAYS = pd.DatetimeIndex(["2024-05-30", "2024-09-02"])                      # + a PTAX gap of 8 days
PTAX_GAP = pd.date_range("2024-07-08", "2024-07-15", freq="D")
PDAYS = pd.bdate_range("2024-04-01", "2024-10-05").difference(BR_HOLIDAYS).difference(PTAX_GAP)
TODAY = date(2024, 12, 1)


def _kline_rows(rows):
    out = []
    for d, o, c in rows:
        ms = int(pd.Timestamp(d, tz="UTC").value // 1_000_000)
        out.append(f"{ms},{o},{max(o, c) * 1.01},{min(o, c) * 0.99},{c},100,{ms + 86_399_999},1,1,1,1,0")
    return "\n".join(out) + "\n"


@pytest.fixture
def world(db_session, tmp_path):
    """BTC on BINANCE quoted in USDT and a copy quoted in USD (24/7, open != close); EQTY (XNYS, USD) and PETR
    (BVMF, BRL) daily on business days; USDT/BRL (every day), USD/BRL and EUR/BRL PTAX (business days with BR
    holidays and an 8-day gap). Every series is strictly increasing, so the value identifies its fixing date."""
    s = db_session
    rows = {c: ProviderRow(code=c, name=c) for c in ("binance_public", "synthetic")}
    s.add_all(rows.values())
    s.flush()
    rng = np.random.default_rng(23)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, len(KDAYS))))
    opn = close * np.exp(rng.normal(0, 0.01, len(KDAYS)))          # open != close: tells the two prices apart
    eth_c = 50 * np.exp(np.cumsum(rng.normal(0, 0.04, len(KDAYS))))
    eth_o = eth_c * np.exp(rng.normal(0, 0.01, len(KDAYS)))
    files = {}
    for m in range(4, 10):
        sel = [i for i, d in enumerate(KDAYS) if d.month == m]
        for name, o, c in (("BTCUSDT", opn, close), ("BTCUSD", opn, close), ("ETHUSDT", eth_o, eth_c)):
            _publish(files, "monthly", name, f"2024-{m:02d}", _kline_rows([(KDAYS[i], o[i], c[i]) for i in sel]))
    fake = FakeSeriesProvider()
    fake.data["USDTBRL"] = pd.Series(5.0 + 0.001 * np.arange(len(FIXDAYS)), index=FIXDAYS)
    fake.data["1"] = pd.Series(4.9 + 0.002 * np.arange(len(PDAYS)), index=PDAYS)        # USD/BRL PTAX
    fake.data["21619"] = pd.Series(5.4 + 0.003 * np.arange(len(PDAYS)), index=PDAYS)    # EUR/BRL PTAX
    add_series(s, "BINANCE:USDTBRL", "USDTBRL", "brl_per_unit", "D")
    add_series(s, "USDBRL_PTAX", "1", "brl_per_unit", "D")
    add_series(s, "EURBRL_PTAX", "21619", "brl_per_unit", "D")
    for t, cur in (("BTCUSDT", "USDT"), ("BTCUSD", "USD"), ("ETHUSDT", "USDT")):
        ins.create_listing(s, ticker=t, venue="BINANCE", currency=cur, instrument_type=InstrumentType.CRYPTO_SPOT,
                           instrument_type_source="test (synthetic currency label)",
                           provider_id=rows["binance_public"].id, provider_symbol=t)
    for t, venue, cur in (("EQTY", "XNYS", "USD"), ("PETR", "BVMF", "BRL")):
        ins.create_listing(s, ticker=t, venue=venue, currency=cur, instrument_type=InstrumentType.STOCK,
                           instrument_type_source="test", provider_id=rows["synthetic"].id, provider_symbol=t)
    s.flush()
    archive = FakeArchive(tmp_path, files)
    registry = ProviderRegistry([archive, fake, SyntheticProvider()])
    px = {"close": dict(zip(KDAYS, close, strict=True)), "open": dict(zip(KDAYS, opn, strict=True)),
          "ETHUSDT": {"close": dict(zip(KDAYS, eth_c, strict=True)), "open": dict(zip(KDAYS, eth_o, strict=True))}}
    px["BTCUSDT"] = {"close": px["close"], "open": px["open"]}
    return s, registry, fake, px


def _svc(world, today=TODAY, cls=MarketDataService):
    s, registry, *_ = world
    return cls(s, registry, today=today)


def _cfg(assets, currency, execution="next_open", end=date(2024, 9, 30), frequency=Frequency.D1,
         start=date(2024, 5, 1)):
    return BacktestConfig(assets=assets, strategy="BUY_AND_HOLD", start_date=start, end_date=end,
                          initial_capital=100_000, commission=0.001, slippage=0.0005, currency=currency,
                          risk_free=0.0, fractional_shares=True, execution=execution, frequency=frequency,
                          portfolio={"method": "equal_weight", "rebalance": "W"})


def _identity(out):
    """dNAV = sum P&L + interest + financing + borrow - costs on every bar, and in total (no drift accumulates)."""
    ts, pnl = out.engine.timeseries, out.engine.asset_pnl
    rhs = (pnl.sum(axis=1) + ts["interest"] + ts["financing"] + ts["borrow_fee"] - ts["trading_costs"]).iloc[1:]
    scale = ts["equity"].abs().max()
    assert np.allclose(ts["equity"].diff().iloc[1:], rhs, rtol=0, atol=1e-10 * scale)
    assert abs((ts["equity"].iloc[-1] - ts["equity"].iloc[0]) - rhs.sum()) <= 1e-9 * scale


def _mv(ts: pd.DataFrame, t) -> float:
    """Market value of the positions at bar t (base currency): NAV - cash (``gross_exposure`` is a ratio to NAV)."""
    mv = float(ts.loc[t, "equity"] - ts.loc[t, "cash"])
    assert ts.loc[t, "gross_exposure"] == pytest.approx(abs(mv) / ts.loc[t, "equity"], rel=1e-9, abs=1e-12)
    return mv


def _day(ts) -> pd.Timestamp:
    return ts.tz_convert(None).normalize()


def _last_on_or_before(series: pd.Series, d: pd.Timestamp) -> float:
    return float(series.loc[:d].iloc[-1])


# --- LOW-6 (a)/(c): the rate the runner applies on every bar and every fill ---------------------------------------

@pytest.mark.parametrize("execution", ["next_open", "next_close"])
def test_usdt_listings_in_brl_mark_every_bar_and_fill_at_the_expected_close(world, execution):
    """Two USDT listings, equal weight, weekly rebalance (many fills). Per bar D: NAV - cash = sum qty x close(D) x
    USDT/BRL fixing dated D+1 (the close of D, instant 00:00 UTC D+1 = the bar close). Per fill: next_open ->
    open(D) x fixing dated D (close of D-1, instant 00:00 UTC D = the bar open); next_close -> close(D) x fixing D+1."""
    s, _, fake, px = world
    syms = ["BTCUSDT", "ETHUSDT"]
    out = BacktestRunner(s, _svc(world)).run(_cfg(syms, "BRL", execution), persist=False)
    usdt, eng = fake.data["USDTBRL"], out.engine
    ts, q = eng.timeseries, eng.quantities
    one = pd.Timedelta(days=1)
    for t in ts.index:
        d = _day(t)
        expected = sum(q.loc[t, a] * px[a]["close"][d.date()] for a in syms) * usdt.loc[d + one]
        assert _mv(ts, t) == pytest.approx(expected, rel=1e-11, abs=1e-9), t
    assert len(eng.orders) >= 10 and eng.orders["exec_ts"].nunique() >= 5
    field = "open" if execution == "next_open" else "close"
    for _, o in eng.orders.iterrows():
        d = _day(o["exec_ts"])
        assert o["signal_ts"] < o["exec_ts"]                                           # T+1
        fix_date = d if execution == "next_open" else d + one
        ref = px[o["symbol"]][field][d.date()] * usdt.loc[fix_date]
        assert o["ref_price"] == pytest.approx(ref, rel=1e-11)
        sign = 1 if o["side"].startswith("buy") else -1
        assert o["fill_price"] == pytest.approx(ref * (1 + sign * 0.0005), rel=1e-11)
        # the rate inside the fill identifies ONE fixing, never printed after the fill instant
        implied = o["ref_price"] / px[o["symbol"]][field][d.date()]
        used = usdt.index[np.isclose(usdt.to_numpy(), implied, rtol=1e-11, atol=0)]
        assert list(used) == [fix_date]
    conv = out.backtest.data_snapshot["currency"]["conversions"]
    assert all(conv[a]["fixing_time_utc"] == "00:00" and "by fixing instant" in conv[a]["rule"] for a in syms)
    assert all(conv[a]["max_staleness_days"] == 0 for a in syms)
    _identity(out)


# --- LOW-6 (b): snapshot replay with a stablecoin leg --------------------------------------------------------------

def test_snapshot_replay_with_a_stablecoin_leg_is_bit_identical_after_the_live_data_change(world, tmp_path,
                                                                                         monkeypatch):
    s, registry, *_ = world
    monkeypatch.setattr(exps, "snapshots_root", lambda: tmp_path / "snapshots")
    monkeypatch.setattr(exps, "RecordingMarketData", lambda session: RecordingMarketData(session, registry,
                                                                                          today=TODAY))
    cfg = _cfg(["BTCUSDT"], "BRL")
    spec = ResearchSpec.model_validate({"config": cfg.model_dump(mode="json"), "study": {"type": "backtest"}})
    base = BacktestRunner(s, _svc(world)).run(cfg, persist=False).engine      # live data, before the change

    orig = exps.create(s, spec, "usdt original")
    exps.submit(s, orig)
    exps.run(s, orig.id, workers=1)
    s.refresh(orig)
    assert orig.status == "succeeded", orig.error
    snap = s.get(DatasetSnapshot, orig.dataset_snapshot_id)
    items = {i["key"]: i for i in snap.manifest["items"]}
    obs = items["obs:BINANCE:USDTBRL"]
    # the snapshot holds the close of the last UTC day (fixing dated end+1), which the last bar is valued with
    assert obs["last"] >= (cfg.end_date + timedelta(days=1)).isoformat()
    assert "series:BINANCE:USDTBRL" in items
    # the experiment (CachedMarketData over the recording) applied the same instant rule as a direct run
    assert orig.results["backtest"]["final_equity"] == float(base.timeseries["equity"].iloc[-1])

    # the live data change: the stablecoin rate and the crypto prices are revised
    btc = s.query(Asset.id).filter(Asset.symbol == "BTCUSDT").scalar()
    s.execute(text("UPDATE series_observations SET value = value * 1.07 WHERE date > '2024-06-01' AND series_id = "
                   "(SELECT id FROM data_series WHERE code = 'BINANCE:USDTBRL')"))
    s.execute(text("UPDATE price_bars SET close = close * 0.97, open = open * 0.97 WHERE asset_id = :a "
                   "AND ts > '2024-07-01'"), {"a": btc})
    s.flush()

    rep = s.get(Experiment, exps.reproduce(s, orig.id, "snapshot").id)
    exps.run(s, rep.id, workers=1)
    s.refresh(rep)
    v = rep.reproduction
    assert v["exact"] and v["dataset_identical"] and v["results_identical"], v
    assert rep.results == orig.results and rep.dataset_snapshot_id == orig.dataset_snapshot_id

    # bit for bit, frame by frame: the replay against the snapshot equals the live run made before the change
    replay = BacktestRunner(s, SnapshotMarketData(SnapshotData(tmp_path / "snapshots", orig.dataset_snapshot_id))
                            ).run(cfg, persist=False).engine
    pd.testing.assert_frame_equal(replay.timeseries, base.timeseries, check_exact=True)
    pd.testing.assert_frame_equal(replay.asset_pnl, base.asset_pnl, check_exact=True)
    pd.testing.assert_frame_equal(replay.orders.reset_index(drop=True), base.orders.reset_index(drop=True),
                                  check_exact=True)

    live = s.get(Experiment, exps.reproduce(s, orig.id, "live").id)
    exps.run(s, live.id, workers=1)
    s.refresh(live)
    v = live.reproduction
    assert not v["exact"] and not v["results_identical"]
    assert "obs:BINANCE:USDTBRL" in {d["key"] for d in v["dataset_changes"]}


# --- adversarial: EUR account through USDT (Binance x PTAX, 17:00 UTC) ---------------------------------------------

@pytest.mark.parametrize("execution", ["next_open", "next_close"])
def test_usdt_listing_in_eur_never_uses_the_ptax_of_the_next_day(world, execution):
    """Cross USDT/EUR = USDT/BRL (Binance, dated d) / EUR/BRL (PTAX d), only on co-published d, known at 17:00 UTC d.
    Bar of D: close (00:00 UTC D+1) -> last d <= D; open (00:00 UTC D) -> last d <= D-1. Weekends, holidays and the
    PTAX gap carry the last cross: never the fixing of D+1, never a filled value."""
    s, _, fake, px = world
    out = BacktestRunner(s, _svc(world)).run(_cfg(["BTCUSDT"], "EUR", execution), persist=False)
    cross = (fake.data["USDTBRL"] / fake.data["21619"]).dropna()
    assert set(cross.index) == set(PDAYS)                                # only co-published dates
    eng, one = out.engine, pd.Timedelta(days=1)
    ts, q = eng.timeseries, eng.quantities["BTCUSDT"]
    for t in ts.index:
        d = _day(t)
        rate = _last_on_or_before(cross, d)
        assert _mv(ts, t) == pytest.approx(q.loc[t] * px["close"][d.date()] * rate, rel=1e-11,
                                                             abs=1e-9), t
        if d + one in cross.index:                                    # the fixing of D+1 is NOT what was used
            assert rate != cross.loc[d + one]
    for _, o in eng.orders.iterrows():
        d = _day(o["exec_ts"])
        ref = (px["open"][d.date()] * _last_on_or_before(cross, d - one) if execution == "next_open"
               else px["close"][d.date()] * _last_on_or_before(cross, d))
        assert o["ref_price"] == pytest.approx(ref, rel=1e-11)
    sat = [t for t in ts.index if t.dayofweek == 5]                  # Saturday: Friday's cross at close AND open
    assert sat and all(_last_on_or_before(cross, _day(t)) == cross.loc[_day(t) - one] for t in sat
                       if _day(t) - one in cross.index)
    conv = out.backtest.data_snapshot["currency"]["conversions"]["BTCUSDT"]
    assert conv["fixing_time_utc"] == "17:00" and conv["transformation"] == "BINANCE:USDTBRL x 1/EURBRL_PTAX"
    assert conv["max_staleness_days"] >= 8                                  # the 8-day PTAX gap is reported
    assert any(w["code"] == "fx_staleness" and "BTCUSDT" in w["message"] for w in out.warnings)
    _identity(out)


# --- adversarial: 24/7 listing through PTAX only (weekends, BR holidays, an 8-day gap) ----------------------------

def test_24_7_usd_listing_in_brl_carries_the_last_ptax_and_fills_nothing(world):
    s, _, fake, px = world
    svc = _svc(world)
    out = BacktestRunner(s, svc).run(_cfg(["BTCUSD"], "BRL"), persist=False)
    ptax, eng, one = fake.data["1"], out.engine, pd.Timedelta(days=1)
    ts, q = eng.timeseries, eng.quantities["BTCUSD"]
    for t in ts.index:
        d = _day(t)
        assert _mv(ts, t) == pytest.approx(
            q.loc[t] * px["close"][d.date()] * _last_on_or_before(ptax, d), rel=1e-11, abs=1e-9), t
    for _, o in eng.orders.iterrows():
        d = _day(o["exec_ts"])
        assert o["ref_price"] == pytest.approx(px["open"][d.date()] * _last_on_or_before(ptax, d - one), rel=1e-11)
    # the rate series itself has no weekend / holiday / gap entries: nothing was filled in
    r = FXService(svc).rate("USD", "BRL", date(2024, 4, 1), date(2024, 9, 30))
    assert set(r.series.index).isdisjoint(set(BR_HOLIDAYS) | set(PTAX_GAP))
    assert (r.series.index.dayofweek < 5).all()
    conv = out.backtest.data_snapshot["currency"]["conversions"]["BTCUSD"]
    assert conv["fixing_time_utc"] == "17:00" and conv["max_staleness_days"] >= 8
    assert any(w["code"] == "fx_staleness" for w in out.warnings)
    _identity(out)


# --- adversarial: end_date = yesterday / today / future (the end+1 load is past today) -----------------------------

@pytest.mark.parametrize("end_offset", [-1, 0, 5])
def test_end_date_at_or_after_today_never_reads_a_fixing_after_yesterday(world, end_offset):
    """today = 2024-09-15. The data service clips every download at today - 1; the runner loads USDT/BRL up to end+1,
    which is clipped too. The fixing dated today (close of yesterday, printed 00:00 UTC today) is therefore NOT read:
    the last bar (yesterday) is valued with the close of the day before (fixing dated yesterday) - conservative, no
    future data. Ending today or later gives exactly the run ending yesterday."""
    s, _, fake, px = world
    today = date(2024, 9, 15)
    yesterday = today - timedelta(days=1)
    svc = _svc(world, today=today)
    out = BacktestRunner(s, svc).run(_cfg(["BTCUSDT"], "BRL", end=today + timedelta(days=end_offset)),
                                     persist=False)
    eng = out.engine
    last = eng.timeseries.index[-1]
    assert _day(last).date() == yesterday
    stored = svc.load_series("BINANCE:USDTBRL", date(2024, 1, 1), date(2025, 1, 1), ensure=False)
    assert stored.index.max().date() <= yesterday                         # nothing at/after today was stored
    conv = out.backtest.data_snapshot["currency"]["conversions"]["BTCUSDT"]
    assert conv["last"] == yesterday.isoformat()
    usdt = fake.data["USDTBRL"]
    q = eng.quantities["BTCUSDT"].iloc[-1]
    expected = q * px["close"][yesterday] * usdt.loc[pd.Timestamp(yesterday)]          # NOT the fixing dated today
    assert _mv(eng.timeseries, last) == pytest.approx(expected, rel=1e-11)
    ref = BacktestRunner(s, svc).run(_cfg(["BTCUSDT"], "BRL", end=yesterday), persist=False).engine
    pd.testing.assert_frame_equal(eng.timeseries, ref.timeseries, check_exact=True)
    _identity(out)


def test_a_run_made_later_differs_only_on_the_last_bar(world):
    """The same period run on 2024-09-15 (fixing dated 09-15 not yet loaded) and on 2024-12-01: every bar but the last
    is identical; the last bar of the later run uses the close of its own day (dated end+1)."""
    s, _, fake, px = world
    end = date(2024, 9, 14)
    early = BacktestRunner(s, _svc(world, today=date(2024, 9, 15))).run(_cfg(["BTCUSDT"], "BRL", end=end),
                                                                         persist=False).engine
    late = BacktestRunner(s, _svc(world)).run(_cfg(["BTCUSDT"], "BRL", end=end), persist=False).engine
    a, b = early.timeseries, late.timeseries
    assert a.index.equals(b.index)
    pd.testing.assert_frame_equal(a.iloc[:-1], b.iloc[:-1], check_exact=True)
    usdt = fake.data["USDTBRL"]
    q = late.quantities["BTCUSDT"].iloc[-1]
    assert _mv(b, b.index[-1]) == pytest.approx(q * px["close"][end] * usdt.loc[pd.Timestamp("2024-09-15")],
                                                        rel=1e-11)
    assert _mv(a, a.index[-1]) == pytest.approx(q * px["close"][end] * usdt.loc[pd.Timestamp(end)],
                                                        rel=1e-11)


# --- out of scope of the instant rule: weekly / monthly / intraday ------------------------------------------------

@pytest.mark.parametrize("frequency", [Frequency.W1, Frequency.MO1])
def test_weekly_and_monthly_24_7_bars_keep_the_by_date_rule(world, monkeypatch, frequency):
    """by_date_v0 (reruns of runs made before engine 0.7.0): unchanged."""
    s, _, fake, px = world
    flags = []
    orig = FXRate.as_of

    def spy(self, index, strictly_before=False, utc_day_bars=False, **kw):
        flags.append(utc_day_bars)
        return orig(self, index, strictly_before, utc_day_bars, **kw)

    monkeypatch.setattr(FXRate, "as_of", spy)
    out = BacktestRunner(s, _svc(world), availability_rule=av.BY_DATE_V0).run(
        _cfg(["BTCUSDT"], "BRL", frequency=frequency), persist=False)
    assert flags and not any(flags)
    conv = out.backtest.data_snapshot["currency"]["conversions"]["BTCUSDT"]
    assert conv["rule"].startswith("bars and valuation at the last fixing dated")
    usdt, eng = fake.data["USDTBRL"], out.engine
    ts, q = eng.timeseries, eng.quantities["BTCUSDT"]
    for t in ts.index:                    # bar stamped at its last UTC day L: close(L) x fixing dated <= L
        d = _day(t)
        assert _mv(ts, t) == pytest.approx(q.loc[t] * px["close"][d.date()] * usdt.loc[d],
                                                             rel=1e-11, abs=1e-9), t
    _identity(out)


@pytest.mark.parametrize("execution", ["next_open", "next_close"])
@pytest.mark.parametrize("frequency", [Frequency.W1, Frequency.MO1])
def test_weekly_and_monthly_bars_by_instant(world, frequency, execution):
    """instant_v1: a weekly / monthly bar labelled at its last UTC day L closes at 00:00 UTC L+1 -> valued with the
    USDT/BRL close of L (dated L+1); a fill at the open of a period happens at 00:00 UTC of its FIRST day F -> the
    close of F-1 (dated F; equality-causal), not the fixing before L as by date."""
    s, _, fake, px = world
    syms = ["BTCUSDT", "ETHUSDT"]
    out = BacktestRunner(s, _svc(world)).run(_cfg(syms, "BRL", execution, frequency=frequency), persist=False)
    assert out.backtest.data_snapshot["availability_rule"] == av.INSTANT_V1
    conv = out.backtest.data_snapshot["currency"]["conversions"]
    assert all(conv[a]["rule"].startswith("instant_v1, by fixing instant") and "calendar 24/7" in conv[a]["rule"]
               for a in syms)
    usdt, eng, one = fake.data["USDTBRL"], out.engine, pd.Timedelta(days=1)
    ts, q = eng.timeseries, eng.quantities
    for t in ts.index:
        d = _day(t)
        expected = sum(q.loc[t, a] * px[a]["close"][d.date()] for a in syms) * usdt.loc[d + one]
        assert _mv(ts, t) == pytest.approx(expected, rel=1e-11, abs=1e-9), t
    period = "W-FRI" if frequency == Frequency.W1 else "M"
    assert len(eng.orders) >= 4
    for _, o in eng.orders.iterrows():
        d = _day(o["exec_ts"])
        if execution == "next_open":
            first = max(d.to_period(period).start_time.normalize(), pd.Timestamp(KDAYS[0]))
            assert o["ref_price"] == pytest.approx(px[o["symbol"]]["open"][first.date()] * usdt.loc[first],
                                                   rel=1e-11)
        else:
            assert o["ref_price"] == pytest.approx(px[o["symbol"]]["close"][d.date()] * usdt.loc[d + one], rel=1e-11)
    _identity(out)


@pytest.mark.parametrize("frequency", [f for f in Frequency if f != Frequency.D1])
def test_only_daily_bars_of_a_24_7_listing_are_aligned_by_instant(world, frequency):
    s = world[0]
    runner = BacktestRunner(s, _svc(world))
    btc = s.query(Asset).filter(Asset.symbol == "BTCUSDT").one()
    eqty = s.query(Asset).filter(Asset.symbol == "EQTY").one()
    cfg = _cfg(["BTCUSDT"], "BRL")
    assert runner._utc_day_bars(btc, cfg) and not runner._utc_day_bars(eqty, cfg)
    assert not runner._utc_day_bars(btc, cfg.model_copy(update={"frequency": frequency}))


def _hourly_used(rule):
    """Fixing instants used for the close and the open of 1h bars (24/7 and XNYS sessions) of 3 days under ``rule``,
    with the bar close / open instants (``availability.bar_instants``)."""
    fix = pd.bdate_range("2024-03-04", "2024-03-08")
    r = FXRate("USD", "BRL", pd.Series(np.arange(len(fix), dtype=float), index=fix), fixing_time=pd.Timedelta(hours=17))
    out = []
    for cal, bars in (("24/7", pd.date_range("2024-03-05 00:00", "2024-03-07 23:00", freq="h", tz="UTC")),
                      ("XNYS", pd.date_range("2024-03-05 14:30", "2024-03-07 20:30", freq="h", tz="UTC"))):
        if cal == "XNYS":
            bars = bars[(bars.hour >= 14) & (bars.hour <= 20)]
        bi = av.bar_instants(bars, cal, Frequency.H1)
        if rule == av.BY_DATE_V0:      # what the runner did for 1h bars before engine 0.7.0
            used_c, _ = r.as_of(bars)
            used_o, _ = r.as_of(bars, strictly_before=True)
        else:
            used_c, _ = r.as_of(bars, rule=rule, at=bi.close)
            used_o, _ = r.as_of(bars, strictly_before=True, rule=rule, at=bi.open)
        for used, at in ((used_c, bi.close), (used_o, bi.open)):
            inst = fix[used.to_numpy().astype(int)] + pd.Timedelta(hours=17)
            out.append((inst, at.tz_convert(None), used, at))
    return out


def test_intraday_bars_never_use_a_ptax_published_after_the_bar():
    """instant_v1 (new runs): a 1h bar closing before 17:00 UTC on D uses the PTAX of D-1 (published ~16:10 UTC D,
    taken as 17:00); the open, strictly before. Closes at/after 17:00 use the PTAX of D. Formerly an xfail (KNOWN
    GAP of the by-date rule)."""
    for inst, at, _, _ in _hourly_used(av.INSTANT_V1):
        assert (inst <= at).all()
    c247 = _hourly_used(av.INSTANT_V1)[0]
    bar_close = c247[1]
    late = bar_close.hour >= 17
    assert (c247[0][late].normalize() == bar_close[late].normalize()).all()        # D after 17:00
    early = (bar_close.hour < 17) & (bar_close.hour > 0)
    assert (c247[0][early].normalize() < bar_close[early].normalize()).all()       # D-1 before


def test_intraday_by_date_v0_reproduces_the_known_look_ahead():
    """by_date_v0 (reruns of runs made before engine 0.7.0): the legacy by-date alignment, preserved bit for bit -
    INCLUDING its known look-ahead of hours: a 1h bar closing before 17:00 UTC on D uses the PTAX of D."""
    used_late = [((inst > at).sum()) for inst, at, _, _ in _hourly_used(av.BY_DATE_V0)]
    assert used_late[0] > 0                          # 24/7 closes before 17:00 UTC used the PTAX of the same day
    assert used_late[2] > 0                          # XNYS: 14:30-16:30 UTC bars too
    # and exactly the pre-0.7.0 values (FXRate.as_of by date)
    fix = pd.bdate_range("2024-03-04", "2024-03-08")
    r = FXRate("USD", "BRL", pd.Series(np.arange(len(fix), dtype=float), index=fix), fixing_time=pd.Timedelta(hours=17))
    bars = pd.date_range("2024-03-05 00:00", "2024-03-07 23:00", freq="h", tz="UTC")
    legacy, _ = r.as_of(bars)
    assert legacy.tolist() == [float(fix.get_loc(d)) for d in bars.tz_convert(None).normalize()]


# --- adversarial: mixed portfolio (24/7 crypto + B3 + NYSE) --------------------------------------------------------

@pytest.mark.parametrize("rule", [av.BY_DATE_V0, av.INSTANT_V1])
@pytest.mark.parametrize("execution", ["next_open", "next_close"])
def test_mixed_portfolio_applies_each_listing_its_own_rule(world, execution, rule):
    """BTCUSDT (24/7) and EQTY (XNYS, USD via PTAX 17:00 UTC) in a BRL account with PETR (B3). by_date_v0: EQTY by
    date. instant_v1: EQTY at its session instants - on sessions identical to by date (close after 17:00 UTC, open
    before it); on the synthetic bars of US holidays (not sessions) bounded conservatively: the fixing before the
    bar date."""
    s, _, fake, px = world
    out = BacktestRunner(s, _svc(world), availability_rule=rule).run(
        _cfg(["BTCUSDT", "PETR", "EQTY"], "BRL", execution), persist=False)
    conv = out.backtest.data_snapshot["currency"]["conversions"]
    assert "PETR" not in conv                                                      # BRL listing: no conversion
    assert "by fixing instant" in conv["BTCUSDT"]["rule"] and conv["BTCUSDT"]["fixing_time_utc"] == "00:00"
    if rule == av.BY_DATE_V0:
        assert conv["EQTY"]["rule"].startswith("bars and valuation at the last fixing dated")
    else:
        assert conv["EQTY"]["rule"].startswith("instant_v1") and "calendar XNYS" in conv["EQTY"]["rule"]
    nyse = session_schedule("XNYS", "2024-04-01", "2024-09-30").index.tz_convert(None)
    assert any(w["code"] == "mixed_calendars" for w in out.warnings)
    usdt, ptax, one = fake.data["USDTBRL"], fake.data["1"], pd.Timedelta(days=1)
    eng = out.engine
    ts, q = eng.timeseries, eng.quantities
    svc = _svc(world)

    def stored(sym):                                     # the local bars the runner read (no download: covered)
        c = svc.get_bars(s.query(Asset).filter(Asset.symbol == sym).one(), Frequency.D1, date(2024, 4, 1),
                         date(2024, 9, 30))["close"]
        c.index = c.index.tz_convert(None)
        return c

    syn, petr = stored("EQTY"), stored("PETR")

    def eq_fix(d):          # the PTAX used for EQTY's bar of d at its close
        if rule == av.INSTANT_V1 and d not in nyse:
            return _last_on_or_before(ptax, d - one)          # not a session: close bounded at 00:00 UTC of d
        return _last_on_or_before(ptax, d)

    eq_conv = pd.Series({d: c * eq_fix(d) for d, c in syn.items()})      # on its own bars
    assert ts.index.to_series().diff().dropna().eq(one).all()             # a bar every calendar day
    for t in ts.index:
        d = _day(t)
        mv = (q.loc[t, "BTCUSDT"] * px["close"][d.date()] * usdt.loc[d + one]
              + q.loc[t, "EQTY"] * _last_on_or_before(eq_conv, d)          # carried over non-sessions
              + q.loc[t, "PETR"] * _last_on_or_before(petr, d))
        assert _mv(ts, t) == pytest.approx(mv, rel=1e-11, abs=1e-9), t
        assert ts.loc[t, "equity"] == pytest.approx(ts.loc[t, "cash"] + mv, rel=1e-11), t
    for _, o in eng.orders.iterrows():
        d = _day(o["exec_ts"])
        if o["symbol"] == "BTCUSDT":
            ref = (px["open"][d.date()] * usdt.loc[d] if execution == "next_open"
                   else px["close"][d.date()] * usdt.loc[d + one])
            assert o["ref_price"] == pytest.approx(ref, rel=1e-11)
        else:                                               # exchange listings fill only on their own sessions
            assert d in syn.index
            if o["symbol"] == "EQTY" and execution == "next_open":
                # open = close in the synthetic bars; the open uses the fixing dated strictly before D (instant_v1,
                # not a session: the open is bounded at 12:00 UTC of D-1, before the PTAX of D-1 at 17:00)
                lag = 2 * one if rule == av.INSTANT_V1 and d not in nyse else one
                assert o["ref_price"] == pytest.approx(syn.loc[d] * _last_on_or_before(ptax, d - lag), rel=1e-11)
    _identity(out)
