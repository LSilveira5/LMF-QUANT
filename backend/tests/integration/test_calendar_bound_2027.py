"""B3.7 C9 (2026-10-31): the XSHG and XBOM calendars of exchange_calendars 4.13.2 end on 2026-12-31 (``bound_max``) and no
newer release exists. A listing of either keeps working with ``today`` in 2027 - ensure_bars, quality, history backfill,
availability instants, paper advance and a backtest into 2027 - WITHOUT any session being invented: after the bound the
calendar knows no session (DATA NOT AVAILABLE), the provider's bars are kept and served, missing sessions are not counted
there, the bars get the conservative availability bound (``bar_instants_fallback``) and every run says so
(``calendar_library_bound``). Nothing about 2027 holidays is assumed: the synthetic provider simply has no bar on
2027-01-01 and the platform must not call that day a missing session nor a session.

SYNTHETIC data only (deterministic walks), no network."""

from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import Frequency, InstrumentType
from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data import availability as av
from lmf_quant.data import backfill as bfm
from lmf_quant.data import calendar_pin as cp
from lmf_quant.data.calendars import calendar_span, expected_sessions, session_schedule
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.database.models import PaperEvent
from lmf_quant.services import instruments as ins
from lmf_quant.services import paper
from lmf_quant.services.assets import add_backfill_source
from tests.integration.test_series import FakeSeriesProvider, add_series

pytestmark = pytest.mark.integration

BOUND = pd.Timestamp("2026-12-31", tz="UTC")
TODAY = date(2027, 1, 15)
FIRST = pd.Timestamp("2026-06-01")
LAST = pd.Timestamp("2027-03-31")
COVERAGE = date(2026, 9, 1)        # the coverage-limited primary (backfill case) serves daily bars from here
# (venue, ticker, currency) -> the calendar is the venue's: XSHG -> XSHG, XNSE -> XBOM
LISTINGS = {"XSHG": ("600000", "CNY"), "XNSE": ("RELIANCE", "INR")}
NO_BAR_2027 = pd.DatetimeIndex(["2027-01-01"], tz="UTC")   # the provider has no bar that day; no holiday is ASSUMED


def _days(cal: str) -> pd.DatetimeIndex:
    """The provider's trading days: the library's sessions up to its bound, then weekdays (the provider's own days -
    the platform never derives a 2027 session from them) without 2027-01-01."""
    lib = session_schedule(cal, FIRST, BOUND.tz_localize(None)).index
    after = pd.bdate_range(BOUND.tz_localize(None) + pd.Timedelta(days=1), LAST, tz="UTC").difference(NO_BAR_2027)
    return lib.append(after.as_unit(lib.unit)).rename("ts")


class Cal27Provider(DataProvider):
    """Daily bars on ``_days`` of the calendar named in the provider symbol ('XSHG:600000')."""

    code = "cal27"
    name = "Calendar 2027 (synthetic)"

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None})

    def fetch_bars(self, provider_symbol, frequency, start, end):
        cal = provider_symbol.split(":")[0]
        idx = _days(cal)
        rng = np.random.default_rng(sum(map(ord, provider_symbol)))
        c = 50 * np.exp(np.cumsum(rng.normal(0.0004, 0.011, len(idx))))
        o = c * np.exp(rng.normal(0, 0.003, len(idx)))
        df = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99, "close": c,
                           "adj_close": np.nan, "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0},
                          index=idx)[BAR_COLUMNS]
        return df[(df.index >= pd.Timestamp(start, tz="UTC")) & (df.index <= pd.Timestamp(end, tz="UTC"))]


class Cal27Coverage(Cal27Provider):
    """The same listing with a coverage limit (Alpaca iex style): nothing before COVERAGE."""

    code = "cal27cov"

    coverage = COVERAGE

    def check_availability(self, frequency, start, end, today=None):
        native = super().check_availability(frequency, start, end, today)
        if start < self.coverage:
            raise DataUnavailableError(f"DATA NOT AVAILABLE: cal27cov has no history before {self.coverage}.",
                                       coverage_start=self.coverage)
        return native

    def fetch_bars(self, provider_symbol, frequency, start, end):
        df = super().fetch_bars(provider_symbol, frequency, start, end)
        return df[df.index >= pd.Timestamp(self.coverage, tz="UTC")]


class Cal27Backfill(Cal27Provider):
    code = "yahoo"
    name = "Yahoo (synthetic backfill)"

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)


@pytest.fixture
def world(db_session):
    s = db_session
    rows = {c: ProviderRow(code=c, name=c) for c in ("cal27", "cal27cov", "yahoo")}
    s.add_all(rows.values())
    s.flush()
    out = {}
    for venue, (ticker, cur) in LISTINGS.items():
        cal = "XSHG" if venue == "XSHG" else "XBOM"
        out[venue] = ins.create_listing(s, ticker=ticker, venue=venue, currency=cur,
                                        instrument_type=InstrumentType.STOCK, instrument_type_source="test (synthetic)",
                                        provider_id=rows["cal27"].id, provider_symbol=f"{cal}:{ticker}")
        out[venue + ":cov"] = ins.create_listing(s, ticker=ticker + "C", venue=venue, currency=cur,
                                                 instrument_type=InstrumentType.STOCK,
                                                 instrument_type_source="test (synthetic)",
                                                 provider_id=rows["cal27cov"].id, provider_symbol=f"{cal}:{ticker}",
                                                 listed_at=date(2010, 1, 4),
                                                 metadata={"listed_at_source": {"kind": "user"}})
    fake = FakeSeriesProvider()        # FRED H.10 legs (units per USD), weekdays: a USD run converts CNY / INR bars
    fx_days = pd.bdate_range("2026-05-01", "2027-04-30")
    fake.data["DEXCHUS"] = pd.Series(7.1 + 1e-4 * np.arange(len(fx_days)), index=fx_days)
    fake.data["DEXINUS"] = pd.Series(84.0 + 1e-3 * np.arange(len(fx_days)), index=fx_days)
    add_series(s, "FRED:DEXCHUS", "DEXCHUS", "units_per_usd", "D")
    add_series(s, "FRED:DEXINUS", "DEXINUS", "units_per_usd", "D")
    s.flush()
    cov = Cal27Coverage()
    registry = ProviderRegistry([Cal27Provider(), cov, Cal27Backfill(), fake])
    return SimpleNamespace(s=s, registry=registry, listings=out, cov=cov,
                           svc=MarketDataService(s, registry, today=TODAY))


def _cfg(sym, cur, end, **kw):
    return BacktestConfig(**{**dict(assets=[sym], strategy="BUY_AND_HOLD", start_date=date(2026, 11, 2), end_date=end,
                                    initial_capital=1_000_000, commission=0.001, slippage=0.0005, currency=cur,
                                    risk_free=0.0, fractional_shares=True), **kw})


def _codes(warnings) -> set[str]:
    return {w.get("code") for w in warnings or []}


def test_the_bound_is_explicit_and_no_2027_session_is_known():
    for cal in ("XSHG", "XBOM"):
        assert calendar_span(cal)[1] == BOUND
        idx, _ = expected_sessions(cal, "2027-01-01", "2027-03-31")
        assert len(idx) == 0                                               # no 2027 session invented
        with pytest.raises(DataUnavailableError, match=f"DATA NOT AVAILABLE: calendar {cal} is defined"):
            session_schedule(cal, "2026-12-28", "2027-01-05")
        with pytest.raises(DataUnavailableError):
            av.bar_instants(pd.DatetimeIndex(["2027-01-04"], tz="UTC"), cal, Frequency.D1)


@pytest.mark.parametrize("venue", ["XSHG", "XNSE"])
def test_ensure_bars_quality_and_availability_with_today_in_2027(world, venue):
    w = world
    a = w.listings[venue]
    cal = w.svc.listing_calendar(a)[0]
    assert cal == ("XSHG" if venue == "XSHG" else "XBOM")
    w.svc.ensure_bars(a, Frequency.D1, date(2026, 11, 2), TODAY)
    stored = repo.load_bars(w.s, a.id, Frequency.D1.value)
    after = stored.index[stored.index > BOUND]
    # the provider's 2027 bars are stored and served (2027-01-04 .. 2027-01-14: 9 weekdays), never dropped as
    # "non-sessions" (outside the span no session is known: nothing is withheld) and nothing is filled on 2027-01-01
    assert [d.date().isoformat() for d in after] == [d.date().isoformat() for d in
                                                      pd.bdate_range("2027-01-04", "2027-01-14", tz="UTC")]
    bars = w.svc.get_bars(a, Frequency.D1, date(2026, 11, 2), date(2027, 1, 14))
    assert bars.index[-1] == pd.Timestamp("2027-01-14", tz="UTC")
    assert pd.Timestamp("2027-01-01", tz="UTC") not in bars.index
    q = w.svc.quality(a, Frequency.D1, date(2026, 12, 1), date(2027, 1, 14), persist=False)
    # completeness evaluated on the calendar's span only, the 9 later bars not evaluated, and it says so
    assert q.calendar_window == {"requested": ["2026-12-01", "2027-01-14"], "supported": [
        calendar_span(cal)[0].date().isoformat(), "2026-12-31"], "evaluated": [q.calendar_window["evaluated"][0],
                                                                                  "2026-12-31"]}
    assert q.bars_outside_calendar_span == 9 and q.missing_sessions == 0
    assert not any(s.startswith("2027") for s in q.missing_sessions_sample)
    assert any("reaches outside the" in m for m in q.warnings)
    # availability: inside the span the session's real close; after it DATA NOT AVAILABLE (never an extrapolated close)
    inside = av.bar_instants(bars.index[bars.index <= BOUND], cal, Frequency.D1)
    assert len(inside.close) == int((bars.index <= BOUND).sum())
    with pytest.raises(DataUnavailableError):
        av.bar_instants(bars.index, cal, Frequency.D1)


@pytest.mark.parametrize("venue", ["XSHG", "XNSE"])
def test_history_backfill_with_today_in_2027(world, venue):
    """The backfill verdict needs the calendar only over its own window (2026, inside the span): with today in 2027 the
    preparation completes (SPLICE) instead of failing on the session schedule up to today."""
    w = world
    a = w.listings[venue + ":cov"]
    add_backfill_source(w.s, a, "yahoo", a.provider_symbol, w.registry)
    v = bfm.prepare_backfill(w.svc, a, floor=date(2026, 6, 1))
    assert v["status"] == bfm.SPLICE, v
    assert v["boundary"] == "2026-09-01" and v["coverage_start"] == COVERAGE.isoformat()


@pytest.mark.parametrize("venue", ["XSHG", "XNSE"])
def test_history_backfill_whose_boundary_is_after_the_bound_is_data_not_available(world, venue):
    """A primary whose first bar is after the calendar's last known session: the late-listing lag cannot be counted -
    an explicit, retryable UNAVAILABLE verdict (never a SPLICE decided on invented sessions)."""
    w = world
    w.cov.coverage = date(2027, 1, 4)
    a = w.listings[venue + ":cov"]
    add_backfill_source(w.s, a, "yahoo", a.provider_symbol, w.registry)
    svc = MarketDataService(w.s, w.registry, today=date(2027, 4, 1))
    v = bfm.prepare_backfill(svc, a, floor=date(2026, 6, 1))
    assert v["status"] == bfm.UNAVAILABLE and v["reason"].startswith("DATA NOT AVAILABLE"), v
    assert "2026-12-31" in v["reason"]


@pytest.mark.parametrize("venue", ["XSHG", "XNSE"])
def test_paper_advance_into_2027(world, venue):
    w = world
    a = w.listings[venue]
    cur = LISTINGS[venue][1]
    pcfg = _cfg(a.symbol, cur, date(2027, 6, 30), price_adjustment="cash_income")
    acct = paper.create_account(w.s, f"c9 {venue}", pcfg)
    assert paper.execution_rules(w.s, acct) == xr.DEFAULT_RULES_NEW_RUNS
    d = MarketDataService(w.s, w.registry, today=date(2026, 12, 20))
    r1 = paper.advance(w.s, acct.id, None, d)
    assert r1["status"] == "advanced" and r1["to"].startswith("2026-12-1")
    r2 = paper.advance(w.s, acct.id, None, w.svc)          # today 2027-01-15
    assert r2["status"] == "advanced" and r2["to"].startswith("2027-01-14")
    evs = w.s.scalars(select(PaperEvent).where(PaperEvent.account_id == acct.id).order_by(PaperEvent.seq)).all()
    assert [e.seq for e in evs] == list(range(1, len(evs) + 1))          # append-only, contiguous
    warned = [x for e in evs if e.type == "data_warnings" for x in e.payload["warnings"]]
    assert "calendar_library_bound" in _codes(warned)       # same currency: no FX, no bar instants needed
    rec = paper.reconcile(w.s, acct.id, w.svc)
    assert rec["status"] == "ok", rec["checks"]


@pytest.mark.parametrize("venue", ["XSHG", "XNSE"])
def test_backtest_into_2027_is_explicit_and_pins_the_calendar_library(world, venue):
    w = world
    a = w.listings[venue]
    svc = MarketDataService(w.s, w.registry, today=date(2027, 4, 1))
    # a USD run: the CNY / INR bars are converted at the fixing known at each bar's instant (availability instants)
    out = BacktestRunner(w.s, svc).run(_cfg(a.symbol, "USD", date(2027, 3, 31)), persist=False)
    ts = out.engine.timeseries
    assert ts.index[-1] == pd.Timestamp("2027-03-31", tz="UTC") and pd.Timestamp("2027-01-01", tz="UTC") not in ts.index
    codes = _codes(out.backtest.warnings)
    assert {"calendar_library_bound", "bar_instants_fallback"} <= codes
    bound = next(x for x in out.backtest.warnings if x["code"] == "calendar_library_bound")
    assert "2026-12-31" in bound["message"] and "No session is extrapolated" in bound["message"]
    fb = next(x for x in out.backtest.warnings if x["code"] == "bar_instants_fallback")
    n_after = int((ts.index > BOUND).sum())
    assert fb["message"].startswith(f"{a.symbol}: {n_after} of ")    # exactly the bars after the bound, none before
    assert "calendar_pin_horizon" not in codes                         # 2027-03-31 is inside the pin's horizon
    pnl = out.engine.asset_pnl
    rhs = (pnl.sum(axis=1) + ts["interest"] + ts["financing"] + ts["borrow_fee"] - ts["trading_costs"]).iloc[1:]
    assert np.allclose(ts["equity"].diff().iloc[1:], rhs, rtol=0, atol=1e-10 * ts["equity"].abs().max())
    rec = out.backtest.data_snapshot["execution_rules"]
    assert rec["version"] == xr.DEFAULT_RULES_NEW_RUNS == xr.RULES_V12   # V12; B4.2c: rules_v11
    assert rec["calendar_library"] == cp.PINNED_LIBRARY
    assert rec["calendar_sessions_sha256"] == cp.SESSIONS_SHA256
    assert rec["calendar_sessions_through"] == cp.PIN_THROUGH.isoformat()
    asset = next(x for x in out.backtest.data_snapshot["assets"] if x["symbol"] == a.symbol)
    assert asset["listing"]["calendar"] == ("XSHG" if venue == "XSHG" else "XBOM")
