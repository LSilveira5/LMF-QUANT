"""The point-in-time availability rule in the backtest runner (block "horarios de publicacao / PIT por instante").

instant_v1 (new runs, engine 0.7.0) vs by_date_v0 (reruns, old paper accounts, snapshots without a rule):
  * XTKS / XETR close before the PTAX (17:00 UTC): the close of D is valued with the fixing of D-1 (by_date_v0: of D,
    the known look-ahead, reproduced);
  * XNYS / B3 close after it and open before it: BIT-IDENTICAL to the legacy rule (regression);
  * weekly / monthly XNYS bars: a fill at the open of a period uses the fixing before the open of its FIRST session;
  * a rerun of a backtest recorded without a rule reproduces its values exactly (by_date_v0, D6);
  * decision instants of a union of calendars = the earliest close per label; truncation invariance by instant;
  * fx_stale_tail warning; NAV identity on every run; max_sharpe's risk-free as known at the decision instant;
  * paper: accounts created before 0.7.0 stay on by_date_v0, new ones are created with instant_v1.
SYNTHETIC values: bars only on the sessions of each listing's calendar, strictly increasing PTAX series (the value
identifies its fixing date)."""

from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select, text

from lmf_quant.api.routers import backtests as api_backtests
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import Frequency, InstrumentType
from lmf_quant.data import availability as av
from lmf_quant.data.calendars import session_schedule
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import Asset, Backtest, PaperEvent
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services import instruments as ins
from lmf_quant.services import paper
from tests.integration.test_series import FakeSeriesProvider, add_series

pytestmark = pytest.mark.integration

START, END = date(2024, 3, 1), date(2024, 8, 30)
BR_DAYS = pd.bdate_range("2023-12-01", "2024-09-30").difference(pd.DatetimeIndex(["2024-05-30", "2024-02-12",
                                                                                   "2024-02-13"]))
PTAX = {"USDBRL_PTAX": ("1", 4.9, 0.002), "EURBRL_PTAX": ("21619", 5.4, 0.003),
        "JPYBRL_PTAX": ("21623", 0.033, 0.00001)}
LISTINGS = (("TKS", "XTKS", "JPY"), ("XET", "XETR", "EUR"), ("NYS", "XNYS", "USD"), ("PTR", "BVMF", "BRL"))
ONE = pd.Timedelta(days=1)


class SessionsProvider(DataProvider):
    """Daily bars ONLY on the sessions of the calendar named by the provider symbol ('XTKS:TKS'); open != close."""

    code = "sessions"
    name = "Sessions (synthetic)"

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None},
                                    derived_frequencies={Frequency.W1: Frequency.D1, Frequency.MO1: Frequency.D1})

    def fetch_bars(self, provider_symbol, frequency, start, end):
        cal = provider_symbol.split(":")[0]
        idx = session_schedule(cal, pd.Timestamp("2023-11-01"), pd.Timestamp("2024-10-31")).index.rename("ts")
        rng = np.random.default_rng(sum(map(ord, provider_symbol)))
        c = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.012, len(idx))))
        o = c * np.exp(rng.normal(0, 0.004, len(idx)))
        df = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99, "close": c,
                           "adj_close": c, "volume": 1e4, "dividends": 0.0, "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]
        return df[(df.index >= pd.Timestamp(start, tz="UTC")) & (df.index <= pd.Timestamp(end, tz="UTC"))]


@pytest.fixture
def world(db_session):
    s = db_session
    prov = ProviderRow(code="sessions", name="Sessions")
    s.add(prov)
    s.flush()
    fake = FakeSeriesProvider()
    for code, (sid, base, step) in PTAX.items():
        fake.data[sid] = pd.Series(base + step * np.arange(len(BR_DAYS)), index=BR_DAYS)
        add_series(s, code, sid, "brl_per_unit", "D")
    fake.data["DEXUSEU"] = pd.Series(1.08 + 0.0001 * np.arange(len(BR_DAYS)), index=BR_DAYS)   # FRED H.10, 17:00
    add_series(s, "FRED:DEXUSEU", "DEXUSEU", "usd_per_unit", "D")
    for t, venue, cur in LISTINGS:
        ins.create_listing(s, ticker=t, venue=venue, currency=cur, instrument_type=InstrumentType.STOCK,
                           instrument_type_source="test (synthetic)", provider_id=prov.id,
                           provider_symbol=f"{venue}:{t}")
    s.flush()
    registry = ProviderRegistry([SessionsProvider(), fake])
    return SimpleNamespace(s=s, fake=fake, registry=registry,
                           svc=MarketDataService(s, registry, today=date(2024, 12, 1)))


def _cfg(assets, currency="BRL", execution="next_open", frequency=Frequency.D1, end=END, **kw):
    return BacktestConfig(**{**dict(assets=assets, strategy="BUY_AND_HOLD", start_date=START, end_date=end,
                                    initial_capital=100_000, commission=0.001, slippage=0.0005, currency=currency,
                                    risk_free=0.0, fractional_shares=True, execution=execution, frequency=frequency,
                                    portfolio={"method": "equal_weight", "rebalance": "W"}), **kw})


def _run(w, cfg, rule=None, svc=None):
    return BacktestRunner(w.s, svc or w.svc, availability_rule=rule).run(cfg, persist=False)


def _identity(out):
    ts, pnl = out.engine.timeseries, out.engine.asset_pnl
    rhs = (pnl.sum(axis=1) + ts["interest"] + ts["financing"] + ts["borrow_fee"] - ts["trading_costs"]).iloc[1:]
    scale = ts["equity"].abs().max()
    assert np.allclose(ts["equity"].diff().iloc[1:], rhs, rtol=0, atol=1e-10 * scale)


def _same(a, b):
    ea, eb = a.engine, b.engine
    for x, y in ((ea.timeseries, eb.timeseries), (ea.asset_pnl, eb.asset_pnl), (ea.quantities, eb.quantities),
                 (ea.orders.reset_index(drop=True), eb.orders.reset_index(drop=True))):
        pd.testing.assert_frame_equal(x, y, check_exact=True)


def _local(w, sym, field="close"):
    a = w.s.query(Asset).filter(Asset.symbol == sym).one()
    c = w.svc.get_bars(a, Frequency.D1, date(2023, 11, 1), END)[field]
    c.index = c.index.tz_convert(None)
    return c


def _ptax(w, code):
    return w.fake.data[PTAX[code][0]]


def _fix(series, d, strictly_before=False):
    sel = series.loc[:d - ONE] if strictly_before else series.loc[:d]
    return float(sel.iloc[-1])


# --- venues closing before the fixing (D1) ------------------------------------------------------------------------

@pytest.mark.parametrize("execution", ["next_open", "next_close"])
@pytest.mark.parametrize("sym, code", [("TKS", "JPYBRL_PTAX"), ("XET", "EURBRL_PTAX")])
def test_venue_closing_before_the_ptax_uses_the_previous_fixing(world, sym, code, execution):
    w = world
    new = _run(w, _cfg([sym], execution=execution))
    old = _run(w, _cfg([sym], execution=execution), av.BY_DATE_V0)
    assert new.backtest.data_snapshot["availability_rule"] == av.INSTANT_V1
    assert old.backtest.data_snapshot["availability_rule"] == av.BY_DATE_V0
    ptax, close, opn = _ptax(w, code), _local(w, sym), _local(w, sym, "open")
    for out, rule in ((new, av.INSTANT_V1), (old, av.BY_DATE_V0)):
        ts, q = out.engine.timeseries, out.engine.quantities[sym]
        for t in ts.index:
            d = t.tz_convert(None)
            fix = _fix(ptax, d, strictly_before=rule == av.INSTANT_V1)    # instant: the PTAX of D is after the close
            assert ts.loc[t, "equity"] - ts.loc[t, "cash"] == pytest.approx(q.loc[t] * close.loc[d] * fix,
                                                                            rel=1e-11, abs=1e-9), (rule, t)
        for _, o in out.engine.orders.iterrows():
            d = o["exec_ts"].tz_convert(None)
            ref = (opn.loc[d] * _fix(ptax, d, True) if execution == "next_open"
                   else close.loc[d] * _fix(ptax, d, rule == av.INSTANT_V1))
            assert o["ref_price"] == pytest.approx(ref, rel=1e-11), (rule, d)
        _identity(out)
    assert not new.engine.timeseries["equity"].equals(old.engine.timeseries["equity"])   # the look-ahead is gone
    conv = new.backtest.data_snapshot["currency"]["conversions"][sym]
    assert conv["rule"].startswith("instant_v1") and conv["max_staleness_days"] >= 1
    table = new.backtest.data_snapshot["availability"]
    assert table == {"rule": av.INSTANT_V1, "fx": {code: {"time_utc": "17:00", "equality_causal": False}},
                     "series": {}}


# --- regression: XNYS / B3 identical to the legacy rule -----------------------------------------------------------

@pytest.mark.parametrize("execution", ["next_open", "next_close"])
@pytest.mark.parametrize("assets, currency", [(["NYS"], "BRL"), (["PTR"], "USD"), (["NYS", "PTR"], "EUR")])
def test_nyse_and_b3_sessions_are_identical_to_the_legacy_rule(world, assets, currency, execution):
    w = world
    new = _run(w, _cfg(assets, currency, execution))
    old = _run(w, _cfg(assets, currency, execution), av.BY_DATE_V0)
    _same(new, old)
    cn, co = (o.backtest.data_snapshot["currency"]["conversions"] for o in (new, old))
    assert cn.keys() == co.keys() and cn
    for a in cn:                     # same series, same staleness: only the rule text names the method
        assert {k: v for k, v in cn[a].items() if k != "rule"} == {k: v for k, v in co[a].items() if k != "rule"}
        assert cn[a]["rule"].startswith("instant_v1") and co[a]["rule"].startswith("bars and valuation")
    assert not any(x["code"] == "bar_instants_fallback" for x in new.warnings)       # only real sessions
    _identity(new)


# --- weekly / monthly: the open of the FIRST session of the period ------------------------------------------------

@pytest.mark.parametrize("frequency", [Frequency.W1, Frequency.MO1])
def test_weekly_and_monthly_fills_use_the_fixing_before_the_first_session(world, frequency):
    w = world
    syms = ["NYS", "TKS"]
    new = _run(w, _cfg(syms, frequency=frequency))
    old = _run(w, _cfg(syms, frequency=frequency), av.BY_DATE_V0)
    nyse = {"NYS": session_schedule("XNYS", "2023-11-01", "2024-10-31").index.tz_convert(None),
            "TKS": session_schedule("XTKS", "2023-11-01", "2024-10-31").index.tz_convert(None)}
    code = {"NYS": "USDBRL_PTAX", "TKS": "JPYBRL_PTAX"}
    period = "W-FRI" if frequency == Frequency.W1 else "M"
    assert len(new.engine.orders) >= 4
    for _, o in new.engine.orders.iterrows():
        sym, label = o["symbol"], o["exec_ts"].tz_convert(None)
        sess = nyse[sym]
        start = label.to_period(period).start_time.normalize()
        first = sess[(sess >= start) & (sess <= label)][0]           # first session of the bar's period
        opn = _local(w, sym, "open").loc[first]                      # the period bar opens at its first session
        assert o["ref_price"] == pytest.approx(opn * _fix(_ptax(w, code[sym]), first, True), rel=1e-11), (sym, label)
    # by_date_v0: the fixing dated before the LABEL (the last session) - a fixing after the period's open
    o = old.engine.orders.iloc[-1]
    sym, label = o["symbol"], o["exec_ts"].tz_convert(None)
    first = nyse[sym][(nyse[sym] >= label.to_period(period).start_time.normalize())][0]
    assert o["ref_price"] == pytest.approx(_local(w, sym, "open").loc[first] * _fix(_ptax(w, code[sym]), label, True),
                                           rel=1e-11)
    _identity(new)
    _identity(old)


# --- reruns: the original's rule (D6) ------------------------------------------------------------------------------

def test_rerun_of_a_backtest_without_rule_reproduces_the_original_exactly(world, monkeypatch):
    w = world
    monkeypatch.setattr(api_backtests, "BacktestRunner",
                        lambda session, **kw: BacktestRunner(session, w.svc, **kw))
    cfg = _cfg(["TKS", "NYS"])
    orig = BacktestRunner(w.s, w.svc, availability_rule=av.BY_DATE_V0).run(cfg, persist=True)
    bt = orig.backtest
    snap = dict(bt.data_snapshot)
    snap.pop("availability_rule"), snap.pop("availability")                # as recorded before engine 0.7.0
    bt.data_snapshot = snap
    w.s.flush()
    res = api_backtests.rerun(bt.id, w.s)
    assert res["metrics_identical"] and res["dataset_identical"] and res["config_identical"], res
    new_bt = w.s.get(Backtest, res["new_backtest_id"])
    assert new_bt.data_snapshot["availability_rule"] == av.BY_DATE_V0
    assert new_bt.dataset_hash == bt.dataset_hash and new_bt.config_hash == bt.config_hash
    # the same config as a NEW run (instant_v1) gives other numbers here (XTKS closes before the PTAX)
    fresh = BacktestRunner(w.s, w.svc).run(cfg, persist=True)
    assert fresh.backtest.config_hash == bt.config_hash                 # the rule is not a config field
    assert fresh.report["strategy"]["full"]["total_return"] != orig.report["strategy"]["full"]["total_return"]
    res = api_backtests.rerun(fresh.backtest.id, w.s)                   # a 0.7.0 run reruns under instant_v1
    assert res["metrics_identical"], res
    assert w.s.get(Backtest, res["new_backtest_id"]).data_snapshot["availability_rule"] == av.INSTANT_V1


# --- decision instants, truncation, stale tail --------------------------------------------------------------------

def test_decision_instants_of_a_union_index_are_the_earliest_close(world):
    w = world
    runner = BacktestRunner(w.s, w.svc)
    p = runner.prepare(_cfg(["TKS", "NYS"]), False, [])
    assert p.availability_rule == av.INSTANT_V1 and p.md._series_source is p.series_port
    assert not hasattr(p.md, "series_source")                 # the port is not a public attribute (audit L4b)
    inst = p.series_port.instants()
    tks = session_schedule("XTKS", "2023-11-01", "2024-10-31")
    nys = session_schedule("XNYS", "2023-11-01", "2024-10-31")
    for t, at in zip(p.full_index, inst, strict=True):
        closes = [sched.loc[t, "market_close"] for sched in (tks, nys) if t in sched.index]
        assert at == min(closes), t
    both = [t for t in p.full_index if t in tks.index and t in nys.index]
    assert both and all(inst[p.full_index.get_loc(t)] == tks.loc[t, "market_close"] for t in both)
    # by_date_v0: the port aligns by date (the labels themselves)
    legacy = BacktestRunner(w.s, w.svc, availability_rule=av.BY_DATE_V0).prepare(_cfg(["TKS", "NYS"]), False, [])
    assert legacy.series_port.instants().equals(legacy.full_index)


def test_truncation_invariance_by_instant(world):
    w = world
    full = _run(w, _cfg(["TKS", "XET", "NYS"])).engine.timeseries
    for cut in (date(2024, 5, 15), date(2024, 7, 3)):
        part = _run(w, _cfg(["TKS", "XET", "NYS"], end=cut)).engine.timeseries
        common = part.index
        pd.testing.assert_frame_equal(full.loc[common], part, check_exact=False, rtol=1e-12, atol=1e-8)


def test_stale_tail_warning(world):
    w = world
    out = _run(w, _cfg(["NYS"]))
    assert not any(x["code"] == "fx_stale_tail" for x in out.warnings)
    ptax = w.fake.data["1"]
    w.fake.data["1"] = ptax[ptax.index < pd.Timestamp(END)]          # the fixing of the last day not published yet
    w.s.execute(text("DELETE FROM series_observations WHERE date >= :d AND series_id = "
                     "(SELECT id FROM data_series WHERE code = 'USDBRL_PTAX')"), {"d": END})
    out = _run(w, _cfg(["NYS"]))
    stale = [x for x in out.warnings if x["code"] == "fx_stale_tail"]
    assert stale and "NYS" in stale[0]["message"] and str(END) in stale[0]["message"]
    _identity(out)


# --- allocator risk-free as known at the decision instant ---------------------------------------------------------

def test_alloc_risk_free_is_the_accrual_published_by_the_decision_instant():
    obs_days = pd.bdate_range("2024-01-01", "2024-03-29")
    rates = pd.Series(0.04 + 0.0001 * np.arange(len(obs_days)), index=obs_days)

    class Stub:
        row = SimpleNamespace(code="CDI", frequency="D", publication_lag_days=None, provider_code="bcb",
                              unit="percent_per_business_day")

        def __init__(self, upto=None):
            self.upto = upto

        def data_series(self, code):
            return self.row

        def rate_growth(self, code, start, end):
            r = rates if self.upto is None else rates.where(rates.index <= self.upto, rates * 7.0)
            g = (1 + r / 100).cumprod().shift(1).fillna(1.0)
            g.index = g.index.tz_localize("UTC")
            return g

    idx = pd.bdate_range("2024-02-01", "2024-03-15", tz="UTC")
    instants = idx + pd.Timedelta(hours=20)                    # decision at 20:00 UTC of each bar
    cfg = _cfg(["NYS"], risk_free="CDI")
    warnings: list = []
    rf, _ = BacktestRunner(None, Stub())._alloc_rf_pit(cfg, idx, instants, warnings)
    assert any(x["code"] == av.WARNING_ASSUMED for x in warnings)  # CDI has no documented lag here: D2 default
    # D2 daily default (audit M2; was 1 calendar day): next observation, end of the day - the observation of d is
    # known at the end of the day of the NEXT observation of the series (Friday's: Monday 24:00 = Tuesday 00:00 UTC);
    # the last observation never. The accrual index up to d needs the observation before d: brute force, with the
    # SAME publication as the runner (av.series_publication of the stub row)
    pub = av.series_publication("CDI", "D", None, "bcb")
    assert pub.basis == av.NEXT_OBSERVATION and pub.lag_days == 0 and pub.time_utc == av.END_OF_DAY
    growth = Stub().rate_growth("CDI", None, None)
    avail_obs = [obs_days[k + 1] + pd.Timedelta(days=1) for k in range(len(obs_days) - 1)] + [pd.NaT]
    known_at = [growth.index[0].tz_convert(None)] + [max(avail_obs[k - 1], obs_days[k])
                                                     for k in range(1, len(obs_days))]
    level = []
    for t in instants.tz_convert(None):
        k = max(i for i, a in enumerate(known_at) if a <= t)
        level.append(growth.iloc[k])
    expected = pd.Series(level, index=idx).pct_change()
    expected.iloc[0] = 0.0
    pd.testing.assert_series_equal(rf, expected, check_names=False, rtol=1e-13)
    # invariance by instant: CHANGING every observation published after T changes nothing decided before T
    for cut in (pd.Timestamp("2024-02-20"), pd.Timestamp("2024-03-05")):
        # observations dated after cut - 2 days are known at the end of their next observation's day, i.e. >= cut
        # (even more conservative under the next-observation default)
        upto = cut - pd.Timedelta(days=2)
        part, _ = BacktestRunner(None, Stub(upto))._alloc_rf_pit(cfg, idx, instants, [])
        mask = instants.tz_convert(None) < cut
        pd.testing.assert_series_equal(part[mask], rf[mask], rtol=1e-13)


# --- paper (D5) ----------------------------------------------------------------------------------------------------

def test_paper_accounts_keep_their_creation_rule(world, monkeypatch):
    w = world
    seen = []
    orig = BacktestRunner.prepare

    def spy(self, cfg, persist, warnings, availability_rule=None, execution_rules=None):
        seen.append(self.resolve_availability_rule(availability_rule))
        return orig(self, cfg, persist, warnings, availability_rule, execution_rules)

    monkeypatch.setattr(BacktestRunner, "prepare", spy)
    pcfg = BacktestConfig(assets=["PTR"], strategy="BUY_AND_HOLD", start_date=START, end_date=END,
                          initial_capital=100_000, commission=0.001, slippage=0.0005, currency="BRL",
                          risk_free=0.0, price_adjustment="cash_income")
    new = paper.create_account(w.s, "new", pcfg)
    created = w.s.scalars(select(PaperEvent).where(PaperEvent.account_id == new.id)).one()
    assert created.type == "account_created" and created.payload["availability_rule"] == av.INSTANT_V1
    assert paper.availability_rule(w.s, new) == av.INSTANT_V1
    old = paper.create_account(w.s, "created before 0.7.0", pcfg)
    ev = w.s.scalars(select(PaperEvent).where(PaperEvent.account_id == old.id)).one()
    ev.payload = {k: v for k, v in ev.payload.items() if k != "availability_rule"}     # as written by 0.6.x
    w.s.flush()
    assert paper.availability_rule(w.s, old) == av.BY_DATE_V0
    d = MarketDataService(w.s, w.registry, today=date(2024, 7, 1))
    paper.advance(w.s, new.id, None, d)
    paper.advance(w.s, old.id, None, d)
    assert seen == [av.INSTANT_V1, av.BY_DATE_V0]
    # the creation event is untouched by advancing (append-only log, contiguous seq)
    for acct, rule in ((new, av.INSTANT_V1), (old, None)):
        evs = w.s.scalars(select(PaperEvent).where(PaperEvent.account_id == acct.id).order_by(PaperEvent.seq)).all()
        assert [e.seq for e in evs] == list(range(1, len(evs) + 1)) and len(evs) > 1
        assert evs[0].payload.get("availability_rule") == rule
    seen.clear()
    rec = paper.reconcile(w.s, old.id, d)
    assert seen == [av.BY_DATE_V0] and rec["status"] == "ok", rec["checks"]
    seen.clear()
    assert paper.reconcile(w.s, new.id, d)["status"] == "ok" and seen == [av.INSTANT_V1]


def test_new_runs_default_to_instant_v1_and_the_rule_is_not_in_the_config_hash(world):
    w = world
    cfg = _cfg(["NYS"])
    a, b = _run(w, cfg), _run(w, cfg, av.BY_DATE_V0)
    assert a.backtest.config_hash == b.backtest.config_hash == cfg.config_hash()
    assert "availability_rule" not in a.backtest.config
    assert a.backtest.engine_version == "0.18.0"            # V12 rules_v12; 0.17.0 B4.2c rules_v11; 0.16.2 B4.0.3; 0.16.1 B4.0.2; 0.16.0 F0.3 (rules_v10); 0.15.2 C9 (rules_v9); 0.15.1 B3.7; 0.15.0 B3.6.6: rules_v8; 0.14.0: rules_v7
    assert (a.backtest.data_snapshot["availability_rule"], b.backtest.data_snapshot["availability_rule"]) == (
        av.INSTANT_V1, av.BY_DATE_V0)
    with pytest.raises(ValueError, match="unknown availability rule"):
        BacktestRunner(w.s, w.svc, availability_rule="by_magic")


# --- audit follow-up: converted open/high/low (M1), W/M staleness (L1) and FX range (L5), by_date_v0 replay (L2) ----

BREAKOUT = dict(strategy="BREAKOUT", parameters={"entry_window": 5, "exit_window": 3}, portfolio=None)


def _noisy_ptax(w, seed=7):
    """A USDBRL PTAX that moves (2%/day) - set BEFORE the first run of the test (series are stored on first use)."""
    rng = np.random.default_rng(seed)
    w.fake.data["1"] = pd.Series(4.9 * np.exp(np.cumsum(rng.normal(0, 0.02, len(BR_DAYS)))), index=BR_DAYS)


def test_breakout_on_a_converted_xnys_listing_diverges_only_through_open_high_low(world):
    """M1. XNYS daily in a BRL account: NAV / fills of the SAME signals are bit-identical under both rules (see
    test_nyse_and_b3_sessions_are_identical_to_the_legacy_rule), but the converted open / high / low columns are not:
    by_date_v0 multiplies all three by the fixing of D (the 0.6.1 result, kept for reruns); instant_v1 converts the
    open at the fixing before the open (the PTAX of D-1) and high / low at the envelope. A strategy reading high / low
    (BREAKOUT) can therefore take other positions in NEW runs. Both runs: no look-ahead, NAV identity."""
    w = world
    _noisy_ptax(w)
    cfg = _cfg(["NYS"], **BREAKOUT)
    pn = BacktestRunner(w.s, w.svc).prepare(cfg, False, [])
    po = BacktestRunner(w.s, w.svc, availability_rule=av.BY_DATE_V0).prepare(cfg, False, [])
    assert (pn.availability_rule, po.availability_rule) == (av.INSTANT_V1, av.BY_DATE_V0)
    new, old = pn.adjusted["NYS"], po.adjusted["NYS"]
    pd.testing.assert_index_equal(new.index, old.index)
    pd.testing.assert_series_equal(new["close"], old["close"], check_exact=True)       # valuation: identical
    ptax = _ptax(w, "USDBRL_PTAX")
    loc = {f: _local(w, "NYS", f) for f in ("open", "high", "low")}
    for t in new.index:
        d = t.tz_convert(None)
        f_close, f_open = _fix(ptax, d), _fix(ptax, d, strictly_before=True)
        for f in ("open", "high", "low"):          # by_date_v0: all at the fixing of D (0.6.1, look-ahead at the open)
            assert old.loc[t, f] == pytest.approx(loc[f].loc[d] * f_close, rel=1e-12), (f, d)
        assert new.loc[t, "open"] == pytest.approx(loc["open"].loc[d] * f_open, rel=1e-12), d
        assert new.loc[t, "high"] == pytest.approx(loc["high"].loc[d] * max(f_open, f_close), rel=1e-12), d
        assert new.loc[t, "low"] == pytest.approx(loc["low"].loc[d] * min(f_open, f_close), rel=1e-12), d
        assert new.loc[t, "low"] <= min(new.loc[t, "open"], new.loc[t, "close"])
        assert new.loc[t, "high"] >= max(new.loc[t, "open"], new.loc[t, "close"])
    # the documented divergence: other Donchian channels -> other signals -> other NAV in a new run
    assert not new["high"].equals(old["high"]) and not new["low"].equals(old["low"])
    assert (pn.signals["NYS"] != po.signals["NYS"]).any(), "BREAKOUT signals should differ between the rules"
    out_new, out_old = _run(w, cfg), _run(w, cfg, av.BY_DATE_V0)
    assert not out_new.engine.timeseries["equity"].equals(out_old.engine.timeseries["equity"])
    _identity(out_new)
    _identity(out_old)
    # no look-ahead under either rule: truncating the window changes no signal decided before the cut
    for rule, full in ((av.INSTANT_V1, pn), (av.BY_DATE_V0, po)):
        cut = BacktestRunner(w.s, w.svc, availability_rule=rule).prepare(
            _cfg(["NYS"], end=date(2024, 6, 14), **BREAKOUT), False, [])
        pd.testing.assert_frame_equal(cut.signals, full.signals.loc[cut.signals.index], check_exact=True)


@pytest.mark.parametrize("frequency", [Frequency.W1, Frequency.MO1])
def test_weekly_and_monthly_staleness_is_measured_at_the_open_instant(world, frequency):
    """L1. The open side of max_staleness_days is measured from the date of the bar's OPEN instant (the first session
    of the period), not from the label: no spurious fx_staleness on a weekly / monthly run. Brute force."""
    w = world
    cfg = _cfg(["NYS"], frequency=frequency)
    out = _run(w, cfg)
    conv = out.backtest.data_snapshot["currency"]["conversions"]["NYS"]
    sess = session_schedule("XNYS", "2023-11-01", "2024-10-31")
    days = sess.index.tz_convert(None)
    ptax = _ptax(w, "USDBRL_PTAX")
    period = "W-FRI" if frequency == Frequency.W1 else "M"
    p = BacktestRunner(w.s, w.svc).prepare(cfg, False, [])
    expected = 0
    for t in p.adjusted["NYS"].index:
        label = t.tz_convert(None)
        first = days[(days >= label.to_period(period).start_time.normalize()) & (days <= label)][0]
        open_at = sess["market_open"].iloc[days.get_loc(first)].tz_convert(None)
        used_o = ptax.index[ptax.index + pd.Timedelta(hours=17) < open_at][-1]
        used_c = ptax.index[ptax.index <= label][-1]                   # XNYS closes after the 17:00 UTC PTAX
        expected = max(expected, (open_at.normalize() - used_o).days, (label - used_c).days)
    assert conv["max_staleness_days"] == expected <= 5
    assert not any(x["code"] == "fx_staleness" for x in out.warnings), out.warnings
    _identity(out)


@pytest.mark.parametrize("frequency", [Frequency.W1, Frequency.MO1])
def test_first_weekly_or_monthly_bar_keeps_its_fx(world, frequency):
    """L5. FX is loaded early enough (start - 45 days for W1 / MO1) for the open of the FIRST session of the first
    period: the first bar is not dropped with fx_coverage. The monthly case starts late in March, so the first
    session of its first period (March 1st) is more than 15 days before the load start (the old range dropped it)."""
    w = world
    cfg = _cfg(["NYS"], frequency=frequency, start_date=date(2024, 3, 27))
    warnings: list = []
    p = BacktestRunner(w.s, w.svc).prepare(cfg, False, warnings)
    assert not any(x["code"] == "fx_coverage" for x in warnings), warnings
    local, conv = p.local["NYS"], p.adjusted["NYS"]
    pd.testing.assert_index_equal(conv.index, local.index)
    load_start = cfg.start_date - pd.Timedelta(days=BacktestRunner._warmup_days(p.warmup, frequency))
    first_open = av.bar_instants(local.index[:1], "XNYS", frequency).open[0].tz_convert(None)
    assert first_open <= local.index[0].tz_convert(None) + ONE
    if frequency == Frequency.MO1:
        assert first_open.normalize() < pd.Timestamp(load_start) - pd.Timedelta(days=15)    # discriminating case
    _identity(_run(w, cfg))


def test_by_date_v0_replay_with_a_series_without_known_publication(db_session, tmp_path):
    """L2. A by_date_v0 run (format 6) that read, through the port, a series without a known publication (annual,
    no lag) records its table WITHOUT that series; its replay must leave it out too (was: SnapshotError) and give
    the same table and values."""
    from lmf_quant.data.service import PitSeriesPort
    from lmf_quant.data.snapshots import RecordingMarketData, SnapshotData, SnapshotMarketData, write_snapshot
    from tests.integration import test_series_pit as tsp

    s = db_session
    prov = tsp.FakeSeriesProvider("fakeseries")
    tsp.add_series(s, prov, "XANNUAL_PIT", "A", None, ["2021-01-01", "2022-01-01", "2023-01-01"], [1.0, 2.0, 3.0])
    tsp.add_series(s, prov, "IPCA", "M", 45, ["2023-11-01", "2023-12-01", "2024-01-01", "2024-02-01"],
                   [0.28, 0.56, 0.42, 0.83], unit="percent_change")
    reg = ProviderRegistry([prov])
    idx = pd.bdate_range("2024-01-02", "2024-03-29", tz="UTC")

    def run(svc):
        runner = BacktestRunner(s, svc, availability_rule=av.BY_DATE_V0)
        runner._port = PitSeriesPort(svc, idx, idx, av.BY_DATE_V0, start=date(2020, 1, 1))
        values = {c: runner._port(c) for c in ("XANNUAL_PIT", "IPCA")}
        return runner.record_availability(av.BY_DATE_V0), values

    rec = RecordingMarketData(s, reg, today=tsp.TODAY)
    table, values = run(rec)
    assert table["rule"] == av.BY_DATE_V0 and set(table["series"]) == {"IPCA"}      # A without a lag: left out
    sid, _, _ = write_snapshot(rec.recording, tmp_path)
    replay = SnapshotMarketData(SnapshotData(tmp_path, sid))
    assert replay.availability_table() == table
    table2, values2 = run(replay)
    assert table2 == table
    for c, v in values.items():
        pd.testing.assert_series_equal(values2[c], v, check_exact=True)
