"""B4 phase 0, pre-deploy check A: the temporal boundaries of the attribute rule (rules_v10), through the real runner.

Five instants, never mixed:

* ``valid_from``   the period the value describes (valid time);
* ``available_at`` when the value became public (knowledge time; trusted only on an ``evidenced`` row);
* ``imported_at``  when this platform received the row (system time);
* ``decision_at``  D(t), the close of the selection bar t on the B3 calendar;
* ``execution_at`` E(t), the open of the next bar (T+1, ``next_open``).

The rule under test: a version is visible at t when known-at <= D(t) and valid_from <= date(t). The DEADLINE of the block is the
close of the bar after t. That deadline must decide only whether a run is refused, never what a decision sees (with one stated
exception: under an assumption it says which versions are assumed, see ``test_under_an_assumption_the_deadline_does_choose``).

Every instant is written literally, in UTC, with its B3 local time next to it. Old daylight saving: UTC-2 until 2018-02-17, and from
2018-11-04 to 2019-02-16. All data is SYNTHETIC. The defects reproduced here (D1, D2, D3) are corrected in rules_v10 (B4.0.1): their cases stayed as regressions.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import AssetClass, InstrumentType
from lmf_quant.core.errors import DataQualityError, ValidationError
from lmf_quant.data import attribute_pit as ap
from lmf_quant.data.availability import bar_instants
from lmf_quant.data.calendars import session_schedule
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, AssetAttributeVersion, Backtest, BacktestMetrics, DataProvider
from lmf_quant.factors.config import ScoreConfig
from lmf_quant.research.factor_study import FactorStudy, run_factor_study
from lmf_quant.services import instruments as ins
from lmf_quant.services.universes import import_attributes
from tests.comparison import assert_identical_bits

pytestmark = pytest.mark.integration

SRC = "test fixture (synthetic)"
TODAY = date(2026, 9, 1)
AS_OF = "2026-06-01T00:00:00+00:00"      # the knowledge instant of a "new" run: fixed, so the tests do not depend on the clock
CANDIDATES = ("AAA3", "BBB3", "CCC3")
HEAD = b"symbol,attribute,valid_from,value,available_at,availability_evidence\n"
DOC = "gazette (synthetic)"
US = timedelta(microseconds=1)
NOT_PIT = "attributes_not_pit"


def ts(text: str):
    return pd.Timestamp(text).to_pydatetime()


class Anchor(NamedTuple):
    t: str                  # selection bar
    decision: str           # D(t): close of t
    t1: str                 # the next bar
    execution: str          # E(t): open of t1
    next_close: str         # close of t1, the deadline of the block
    next_selection: str
    start: str
    end: str
    closed: tuple = ()      # instants with the market closed between D(t) and E(t)


ANCHORS = {
    # Friday in old daylight saving: close 17:00 BRST (UTC-2), open Monday 10:00 BRST
    "friday_dst": Anchor("2017-12-01", "2017-12-01T19:00:00+00:00", "2017-12-04", "2017-12-04T12:00:00+00:00",
                         "2017-12-04T19:00:00+00:00", "2018-01-02", "2017-10-02", "2018-02-15",
                         ("2017-12-02T12:00:00+00:00", "2017-12-03T23:00:00+00:00")),
    # Thursday without daylight saving: close 17:00 BRT (UTC-3)
    "thursday_std": Anchor("2018-03-01", "2018-03-01T20:00:00+00:00", "2018-03-02", "2018-03-02T13:00:00+00:00",
                           "2018-03-02T20:00:00+00:00", "2018-04-02", "2018-01-02", "2018-05-15"),
    # Friday without daylight saving
    "friday_std": Anchor("2018-06-01", "2018-06-01T20:00:00+00:00", "2018-06-04", "2018-06-04T13:00:00+00:00",
                         "2018-06-04T20:00:00+00:00", "2018-07-02", "2018-04-02", "2018-08-15",
                         ("2018-06-02T12:00:00+00:00",)),
    # Friday before Carnival: the next session is Wednesday, opening at 13:00 BRT
    "friday_carnival": Anchor("2019-03-01", "2019-03-01T20:00:00+00:00", "2019-03-06", "2019-03-06T16:00:00+00:00",
                              "2019-03-06T20:00:00+00:00", "2019-04-01", "2019-01-02", "2019-05-15",
                              ("2019-03-02T12:00:00+00:00", "2019-03-04T15:00:00+00:00")),
}


def moments(a: Anchor) -> dict:
    d, e = ts(a.decision), ts(a.execution)
    out = {"exactly_at_decision": d, "1us_before": d - US, "1us_after": d + US, "after_close_before_execution": d + timedelta(hours=1),
           "at_execution": e, "between_execution_and_next_close": e + timedelta(hours=1)}
    out.update({f"market_closed_{k}": ts(x) for k, x in enumerate(a.closed)})
    return out


MATRIX = [(name, m) for name, a in ANCHORS.items() for m in moments(a)]


# --- world -------------------------------------------------------------------------------------------------------------------

def _bars(start: str, end: str, seed: int, holes=()) -> pd.DataFrame:
    """Bars on real B3 sessions only, and open != close, so a fill at the open is told apart from one at the close."""
    days = session_schedule("BVMF", start, end).index
    for a, b in holes:
        days = days[(days < pd.Timestamp(a, tz="UTC")) | (days > pd.Timestamp(b, tz="UTC"))]
    rng = np.random.default_rng(seed)
    c = 20 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, len(days))))
    o = c * (1 + rng.normal(0, 0.003, len(days)))
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99, "close": c, "adj_close": np.nan,
                         "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0}, index=days)


@pytest.fixture(scope="module")
def base(db_engine):
    from sqlalchemy.orm import Session

    conn = db_engine.connect()
    trans = conn.begin()
    s = Session(bind=conn, join_transaction_mode="create_savepoint", expire_on_commit=False)
    prov = DataProvider(code="csv", name="CSV import")
    s.add(prov)
    s.flush()
    bars = {}

    def listing(ticker, seed, first="2016-06-01", last="2019-12-30", holes=(), extra_bars=()):
        sec = ins.ensure_security(s, isin=f"BR{ticker[:4]}TEMPR{seed}", name=f"{ticker} Co (synthetic)", source=SRC)
        a = ins.create_listing(s, ticker=ticker, venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                               instrument_type_source=SRC, security=sec, listed_at=date.fromisoformat(first), delisted_at=None,
                               provider_id=prov.id, provider_symbol=ticker)
        a.asset_class = AssetClass.EQUITY.value
        bars[ticker] = _bars(first, last, seed, holes)
        for day in extra_bars:       # a bar on a label that is not a session of the calendar (a provider's error, an unknown holiday)
            bars[ticker].loc[pd.Timestamp(day, tz="UTC")] = bars[ticker].iloc[0]
        bars[ticker] = bars[ticker].sort_index()
        repo.upsert_bars(s, a.id, "1d", prov.id, bars[ticker])

    for k, t in enumerate(CANDIDATES):
        listing(t, k)
    listing("LATE3", 7, first="2018-03-15")
    listing("HOLE3", 8, holes=[("2018-03-02", "2018-06-29")])
    listing("HOLI3", 9, extra_bars=["2018-02-12"])       # Carnival Monday
    listing("DDD3", 3)
    s.commit()      # the bars stay for the module, inside the connection's transaction; each test rolls back to here
    yield SimpleNamespace(s=s, bars=bars, controls={})
    s.close()
    trans.rollback()
    conn.close()


@pytest.fixture
def world(base):
    """AAA3 is an Energy member from long before every period (so the portfolio always holds something); BBB3 is the row under test."""
    _baseline(base)
    yield base
    base.s.rollback()
    base.s.expire_all()


def _baseline(w) -> None:
    add(w, "AAA3", "2016-07-01", "Energy", "2016-07-01T12:00:00+00:00", available="2016-07-01T12:00:00+00:00", evidence=DOC)


def fresh(w) -> None:
    """Back to the state a test starts from (several imports of one row in one test)."""
    w.s.rollback()
    w.s.expire_all()
    _baseline(w)


def add(w, symbol, valid_from, value, imported_at, available="", evidence="", attribute="sector") -> dict:
    row = ",".join((symbol, attribute, valid_from, value, str(available), evidence)).encode() + b"\n"
    return import_attributes(w.s, HEAD + row, "test", imported_at=imported_at if not isinstance(imported_at, str) else ts(imported_at))


def universe(rebalance="M", criterion="sector", op="in", value=("energy",), extra=()) -> dict:
    return {"type": "dynamic", "rebalance": rebalance, "filters": [{"criterion": criterion, "op": op, "value": list(value) if op == "in" else value}, *extra]}


def config(uni, start, end, assets=CANDIDATES, rebalance="M", **extra) -> BacktestConfig:
    return BacktestConfig.model_validate({
        "assets": list(assets), "strategy": "BUY_AND_HOLD", "parameters": {}, "start_date": start, "end_date": end,
        "initial_capital": 100000, "commission": 0.0005, "slippage": 0.0005, "currency": "BRL", "risk_free": 0.0,
        "fractional_shares": True, "portfolio": {"method": "equal_weight", "rebalance": rebalance}, "universe": uni, **extra})


def run(w, start, end, uni=None, as_of=AS_OF, assets=CANDIDATES, rebalance="M", reproduction=False, strict=False, persist=False, **extra):
    r = BacktestRunner(w.s, MarketDataService(w.s, ProviderRegistry([]), today=TODAY), knowledge_as_of=as_of,
                       reproduction=reproduction, strict_attributes=strict)
    return r.run(config(uni or universe(rebalance), start, end, assets, rebalance, **extra), persist=persist)


def control(w, a: Anchor):
    """The run without the row under test (same for every moment of an anchor; the savepoint leaves the world as it was)."""
    if a.t not in w.controls:
        w.controls[a.t] = run(w, a.start, a.end)
    return w.controls[a.t]


def selections(out) -> dict[str, dict]:
    return {x["date"][:10]: x for x in out.backtest.data_snapshot["universe"]["selections"]}


def members(out) -> dict[str, list[str]]:
    return {d: x["members"] for d, x in selections(out).items()}


def codes(out) -> set[str]:
    return {w["code"] for w in out.warnings}


def bits(df: pd.DataFrame) -> tuple:
    """The frame's exact bytes: values, labels, columns. A difference of one bit in any number counts."""
    return tuple(df.columns), df.index.asi8.tobytes(), df.to_numpy(dtype="float64").tobytes()


def assert_bits_until(a, b, until: str, what: str = "") -> None:
    """Weights, quantities, the whole time series and orders BIT identical up to ``until`` (inclusive); the selections before it."""
    for name in ("weights", "quantities", "timeseries"):
        x, y = getattr(a.engine, name).loc[:until], getattr(b.engine, name).loc[:until]
        assert bits(x) == bits(y), f"{what}: {name} differ on or before {until}"
    cut = pd.Timestamp(until, tz="UTC")
    ox, oy = a.engine.orders, b.engine.orders
    fx, fy = ox[ox["exec_ts"] <= cut].reset_index(drop=True), oy[oy["exec_ts"] <= cut].reset_index(drop=True)
    if fx.empty and fy.empty:       # no order on either side: an empty frame's column dtype (object vs float64) carries no value
        assert list(fx.columns) == list(fy.columns), f"{what}: order columns differ"
    else:
        assert_identical_bits(fx, fy, f"{what}: orders")
    sx, sy = selections(a), selections(b)
    days = [d for d in sx if d < until]     # the selection ON ``until`` is the first that may differ; its T+1 is after ``until``
    assert days and all(sx[d] == sy[d] for d in days), f"{what}: selections differ before {until}"


def refused(w, *args, **kw) -> dict:
    with pytest.raises(DataQualityError) as exc:
        run(w, *args, **kw)
    assert {e["type"] for errs in exc.value.errors.values() for e in errs} == {NOT_PIT}
    return exc.value.errors


def assert_unseen_by_t(ctl, out, a: Anchor, what: str = "") -> None:
    """The row is known after D(t): decision t and its T+1 are bit identical to the control's, and nothing changes up to the next
    selection, which is the first decision that may use it."""
    assert selections(out)[a.t] == selections(ctl)[a.t], f"{what}: decision t changed (known after D(t))"
    assert "BBB3" not in members(out)[a.t], f"{what}: BBB3 selected at t"
    for day in (a.t, a.t1):
        assert bits(out.engine.weights.loc[[day]]) == bits(ctl.engine.weights.loc[[day]]), f"{what}: weights of {day} changed"
    assert_bits_until(ctl, out, a.next_selection, what)
    assert "BBB3" in members(out)[a.next_selection], f"{what}: the next selection did not use a known value"
    after = out.engine.weights["BBB3"].loc[a.next_selection:]
    assert after.iloc[0] == 0 and after.iloc[1] > 0, f"{what}: used before T+1 of the next selection"


def assert_seen_by_t(ctl, out, a: Anchor, what: str = "") -> None:
    """The row is known by D(t): selected at t, no weight on t, held from T+1, and nothing before t changes."""
    assert "BBB3" in members(out)[a.t], f"{what}: known at D(t) but not selected at t"
    assert "BBB3" not in members(ctl)[a.t]
    assert_bits_until(ctl, out, a.t, what)
    w = out.engine.weights["BBB3"]
    assert w.loc[a.t] == 0, f"{what}: weight on the decision bar itself"
    assert w.loc[a.t1] > 0, f"{what}: not held at T+1"
    assert ctl.engine.weights["BBB3"].loc[a.t1] == 0


# --- the instants the runner really uses --------------------------------------------------------------------------------------

def test_the_runner_decides_at_these_exact_instants(world, monkeypatch):
    """D(t) as the real runner computes it, for the labels of the table; E(t) from the calendar; DST and Carnival included."""
    seen = []
    real = BacktestRunner._decision_instants

    def spy(self, assets, adjusted, full_index, cfg, warnings):
        out = real(self, assets, adjusted, full_index, cfg, warnings)
        seen.append(pd.Series(out, index=full_index))
        return out

    monkeypatch.setattr(BacktestRunner, "_decision_instants", spy)
    run(world, "2017-10-02", "2019-05-15")
    d = seen[0]
    for a in ANCHORS.values():
        assert d.loc[a.t] == pd.Timestamp(a.decision), a.t
        assert d.loc[a.t1] == pd.Timestamp(a.next_close), a.t1
        assert bar_instants(pd.DatetimeIndex([a.t1], tz="UTC"), "BVMF", "1d").open[0] == pd.Timestamp(a.execution), a.t1
    # the Sunday of the end of daylight saving (2018-02-18) lies between these two
    assert d.loc["2018-02-16"] == pd.Timestamp("2018-02-16T19:00:00+00:00")     # Friday, 17:00 BRST
    assert d.loc["2018-02-19"] == pd.Timestamp("2018-02-19T20:00:00+00:00")     # Monday, 17:00 BRT
    # a local time with its offset is the same instant
    assert ap.parse_available_at("2017-12-01T17:00:00-02:00") == ts(ANCHORS["friday_dst"].decision)
    assert ap.parse_available_at("2018-03-01T17:00:00-03:00") == ts(ANCHORS["thursday_std"].decision)


# --- 1. the boundary of the decision, row against a run without it ---------------------------------------------------------------

def _import_by_channel(w, a: Anchor, x, channel: str) -> None:
    """The row of BBB3 known at ``x``: an evidenced row by its available_at (received much later), any other row by its imported_at."""
    if channel == "evidenced":
        add(w, "BBB3", "2016-07-01", "Energy", "2025-01-01T00:00:00+00:00", available=x.isoformat(), evidence=DOC)
    elif channel == "declared":
        add(w, "BBB3", a.t, "Energy", x, available=(x - timedelta(days=1)).isoformat())
    else:
        add(w, "BBB3", a.t, "Energy", x)


@pytest.mark.parametrize("channel", ["evidenced", "declared", "unknown"])
@pytest.mark.parametrize("anchor,moment", MATRIX, ids=[f"{n}-{m}" for n, m in MATRIX])
def test_knowledge_after_the_decision_never_changes_the_decision(world, anchor, moment, channel):
    a = ANCHORS[anchor]
    x = moments(a)[moment]
    ctl = control(world, a)
    _import_by_channel(world, a, x, channel)
    out = run(world, a.start, a.end)
    assert NOT_PIT not in codes(out)          # no run here is refused: every instant is within the tolerance, or evidenced
    if x <= ts(a.decision):
        assert_seen_by_t(ctl, out, a, f"{anchor}/{moment}/{channel}")
    else:
        assert_unseen_by_t(ctl, out, a, f"{anchor}/{moment}/{channel}")


def test_the_order_of_decision_t_is_signalled_at_t_and_filled_at_the_open_of_t_plus_1(world):
    """decision_at != execution_at, on the order itself. Friday in daylight saving: signal 2017-12-01, fill Monday 2017-12-04 at the open."""
    a = ANCHORS["friday_dst"]
    add(world, "BBB3", a.t, "Energy", a.decision)
    o = run(world, a.start, a.end).engine.orders
    b = o[o["symbol"] == "BBB3"].iloc[0]
    assert b["signal_ts"] == pd.Timestamp(a.t, tz="UTC") and b["exec_ts"] == pd.Timestamp(a.t1, tz="UTC")
    assert b["ref_price"] == pytest.approx(world.bars["BBB3"].loc[a.t1, "open"], rel=1e-12)
    assert b["ref_price"] != pytest.approx(world.bars["BBB3"].loc[a.t1, "close"], rel=1e-6)


def test_next_close_execution_keeps_the_same_boundary(world):
    """With execution at the next CLOSE the decision instant does not move: what is known 1 us after D(t) is not in decision t."""
    a = ANCHORS["thursday_std"]
    ctl = run(world, a.start, a.end, execution="next_close")
    add(world, "BBB3", a.t, "Energy", ts(a.decision) + US)
    out = run(world, a.start, a.end, execution="next_close")
    assert_unseen_by_t(ctl, out, a, "next_close")
    o = out.engine.orders
    assert o[o["symbol"] == "BBB3"].iloc[0]["ref_price"] == pytest.approx(world.bars["BBB3"].loc["2018-04-03", "close"], rel=1e-12)


def test_date_only_available_at_is_the_end_of_the_utc_day(world):
    """``2018-03-01`` means 2018-03-01T23:59:59.999999Z, after that day's close (conservative): first used on the next selection."""
    a = ANCHORS["thursday_std"]
    ctl = control(world, a)
    add(world, "BBB3", "2016-07-01", "Energy", "2025-01-01T00:00:00+00:00", available="2018-03-01", evidence=DOC)
    assert_unseen_by_t(ctl, run(world, a.start, a.end), a, "date only")


@pytest.mark.parametrize("channel", ["evidenced", "unknown"])
def test_a_correction_known_1us_after_the_decision_does_not_take_the_asset_out_at_t(world, channel):
    """The other direction: AAA3 stops being Energy from valid_from t, known 1 us after D(t). It stays in decision t and in T+1, bit for bit; it leaves on the next selection."""
    a = ANCHORS["friday_dst"]
    ctl = control(world, a)
    x = ts(a.decision) + US
    if channel == "evidenced":
        add(world, "AAA3", a.t, "Banks", "2025-01-01T00:00:00+00:00", available=x.isoformat(), evidence=DOC)
    else:
        add(world, "AAA3", a.t, "Banks", x)
    out = run(world, a.start, a.end)
    assert NOT_PIT not in codes(out)
    assert selections(out)[a.t] == selections(ctl)[a.t] and "AAA3" in members(out)[a.t]
    assert_bits_until(ctl, out, a.next_selection, f"correction, {channel}")
    assert "AAA3" not in members(out)[a.next_selection]
    assert out.engine.weights["AAA3"].loc[a.next_selection:].iloc[1] == 0


@pytest.mark.parametrize("offset,scored_at_t", [(timedelta(0), 4), (US, 0)], ids=["at_decision", "1us_after"])
def test_factor_study_has_the_same_boundary(world, offset, scored_at_t):
    """The factor study goes through the same reading: the score of t has the value known at D(t) and not the one known 1 us later."""
    a = ANCHORS["thursday_std"]
    x = (ts(a.decision) + offset).isoformat()
    for k, t in enumerate(("AAA3", "BBB3", "CCC3", "DDD3")):
        add(world, t, "2016-07-01", str(k + 1), "2025-01-01T00:00:00+00:00", available=x, evidence=DOC, attribute="signal")
    study = FactorStudy(score=ScoreConfig.model_validate({"factors": [{"name": "attribute:signal", "orientation": 1}], "min_assets": 3}), quantiles=2)
    runner = BacktestRunner(world.s, MarketDataService(world.s, ProviderRegistry([]), today=TODAY), knowledge_as_of=AS_OF)
    res = run_factor_study(runner, config(None, a.start, a.end, ("AAA3", "BBB3", "CCC3", "DDD3")), study)
    scored = {p["date"][:10]: p["scored"] for p in res["periods"]}
    assert scored[a.t] == scored_at_t and scored[a.next_selection] == 4 and scored["2018-02-01"] == 0


# --- 2. the three clocks in combination ----------------------------------------------------------------------------------------

def test_evidenced_valid_before_available_is_used_only_from_available(world):
    """valid_from 2016-07-01 < available_at 2018-01-15 < imported_at 2018-06-15."""
    add(world, "BBB3", "2016-07-01", "Energy", "2018-06-15T12:00:00+00:00", available="2018-01-15T15:00:00+00:00", evidence=DOC)
    m = members(run(world, "2017-10-02", "2018-07-31"))
    assert "BBB3" not in m["2018-01-02"] and "BBB3" in m["2018-02-01"]


@pytest.mark.parametrize("kind", ["evidenced", "declared", "unknown"])
def test_value_announced_with_a_future_validity_is_not_used_before_valid_from(world, kind):
    """available_at 2018-01-15 / imported_at 2018-01-16 < valid_from 2018-03-01: known on the selection of 02-01, not valid yet."""
    extra = {"evidenced": {"available": "2018-01-15T15:00:00+00:00", "evidence": DOC},
             "declared": {"available": "2018-01-15T15:00:00+00:00"}, "unknown": {}}[kind]
    add(world, "BBB3", "2018-03-01", "Energy", "2018-01-16T12:00:00+00:00", **extra)
    out = run(world, "2017-10-02", "2018-05-31")
    assert NOT_PIT not in codes(out)
    m = members(out)
    assert "BBB3" not in m["2018-02-01"] and "BBB3" in m["2018-03-01"]      # valid_from = date(t): the close of t is inside it
    w = out.engine.weights["BBB3"]
    assert w.loc[:"2018-03-01"].eq(0).all() and w.loc["2018-03-02"] > 0


@pytest.mark.parametrize("kind", ["evidenced", "declared", "unknown"])
def test_value_valid_from_the_day_after_the_selection_waits_for_the_next_one(world, kind):
    """Known long before, valid from 2018-03-02 (the very day of execution of the 03-01 decision): still not in the decision of 03-01."""
    extra = {"evidenced": {"available": "2018-01-15T15:00:00+00:00", "evidence": DOC},
             "declared": {"available": "2018-01-15T15:00:00+00:00"}, "unknown": {}}[kind]
    add(world, "BBB3", "2018-03-02", "Energy", "2018-01-16T12:00:00+00:00", **extra)
    m = members(run(world, "2017-10-02", "2018-05-31"))
    assert "BBB3" not in m["2018-03-01"] and "BBB3" in m["2018-04-02"]


def _stored(w, row) -> str:
    """What a stored run holds, read back from the database."""
    w.s.flush()
    w.s.expire(row)
    metrics = [m.metrics for m in w.s.scalars(select(BacktestMetrics).where(BacktestMetrics.backtest_id == row.id)
        .order_by(BacktestMetrics.scope, BacktestMetrics.sample))]      # a deterministic read order: the rows have no natural one
    return json.dumps([row.dataset_hash, row.data_snapshot, row.warnings, metrics], sort_keys=True, default=str)


def test_retroactive_evidence_new_run_rerun_and_old_run(world):
    """An evidenced row, available_at 2017-08-15, imported only on 2026-01-10.

    Run new: the row counts from available_at, in decisions eight years before the import: the platform believes the reference
    (never checked), there is no block, no warning. As-of rerun before the import: the row does not exist, bit identical to the original. The
    stored run does not change."""
    start, end = "2017-06-01", "2018-03-30"
    old_as_of, t_import = "2026-01-09T00:00:00+00:00", "2026-01-10T12:00:00+00:00"
    original = run(world, start, end, as_of=old_as_of, persist=True)
    stored = world.s.get(Backtest, original.backtest.id)
    frozen = _stored(world, stored)
    assert "BBB3" not in members(original)["2017-09-01"]

    add(world, "BBB3", "2016-07-01", "Energy", t_import, available="2017-08-15T15:00:00+00:00", evidence=DOC)

    new = run(world, start, end)
    assert "BBB3" in members(new)["2017-09-01"] and "BBB3" not in members(new)["2017-08-01"]
    assert NOT_PIT not in codes(new) and new.backtest.data_snapshot["universe"]["attributes_pit"]["point_in_time"] is True
    assert new.engine.weights["BBB3"].loc["2017-09-04"] > 0      # 2017-09-01 is a Friday: T+1 is Monday
    assert_bits_until(original, new, "2017-09-01", "before the first decision that uses it")

    rerun = run(world, start, end, as_of=old_as_of)
    assert_bits_until(original, rerun, end, "as-of rerun")
    reproduction = run(world, start, end, as_of=old_as_of, reproduction=True)
    assert_bits_until(original, reproduction, end, "reproduction")

    assert _stored(world, stored) == frozen

    # the knowledge instant is inclusive, to the microsecond
    assert "BBB3" in members(run(world, start, end, as_of=t_import))["2017-09-01"]
    just_before = (ts(t_import) - US).isoformat()
    assert_bits_until(original, run(world, start, end, as_of=just_before), end, "1 us before the import")


def test_available_after_the_import_is_refused_but_for_a_date_of_the_same_day(world):
    """imported_at < available_at. An instant in the future of the import is refused. A DATE of the import's own day is accepted (it means
    the end of that day), so the state exists; evidenced waits for it, ``declared`` does not (see the next test)."""
    with pytest.raises(ValidationError, match="future"):
        add(world, "BBB3", "2016-07-01", "Energy", "2018-03-01T12:00:00+00:00", available="2018-03-01T12:00:00.000001+00:00", evidence=DOC)
    with pytest.raises(ValidationError, match="future"):
        add(world, "BBB3", "2016-07-01", "Energy", "2018-03-01T12:00:00+00:00", available="2018-03-02", evidence=DOC)
    a = ANCHORS["thursday_std"]
    ctl = control(world, a)
    add(world, "BBB3", "2016-07-01", "Energy", "2018-03-01T12:00:00+00:00", available="2018-03-01", evidence=DOC)
    assert_unseen_by_t(ctl, run(world, a.start, a.end), a, "evidenced, same-day date")


def test_declared_received_before_the_close_with_a_date_of_that_day_is_read_from_the_import(world):
    """OBSERVED, reported: same row, same file, the strict reading of ``declared`` ignores its own claim (end of the UTC day) and takes
    imported_at (12:00Z, 09:00 BRT, before the close): selected at t, where the evidenced row of the test above is not. Not a look-ahead:
    the platform held the value before the close."""
    a = ANCHORS["thursday_std"]
    ctl = control(world, a)
    add(world, "BBB3", a.t, "Energy", "2018-03-01T12:00:00+00:00", available="2018-03-01")
    assert_seen_by_t(ctl, run(world, a.start, a.end), a, "declared, same-day date")


def test_declared_received_late_blocks_and_override_reads_from_the_claim_not_before(world):
    """valid_from 2016-07-01 < available_at 2018-01-15 (no reference) < imported_at 2018-02-05, after the deadline of the selection of 02-01."""
    add(world, "BBB3", "2016-07-01", "Energy", "2018-02-05T12:00:00+00:00", available="2018-01-15T15:00:00+00:00")
    errs = refused(world, "2017-10-02", "2018-05-31")
    assert errs["BBB3"][0]["first_decision"] == "2018-02-01" and errs["BBB3"][0]["availability_status"] == "declared"
    out = run(world, "2017-10-02", "2018-05-31", attributes_pit_override=True)
    m = members(out)
    assert "BBB3" not in m["2018-01-02"] and "BBB3" in m["2018-02-01"]
    assert NOT_PIT in codes(out)
    paper = members(run(world, "2017-10-02", "2018-05-31", strict=True, attributes_pit_override=True))       # an account never assumes
    assert "BBB3" not in m["2018-01-02"] and "BBB3" not in paper["2018-02-01"] and "BBB3" in paper["2018-03-01"]


def test_unknown_received_late_blocks_and_override_reads_from_valid_from(world):
    """valid_from 2017-11-01, imported_at 2018-03-20: refused; the override reads it from valid_from, stated as an assumption (decisions
    use information from their future, that is what the warning says); the as-of rerun before the import does not have it."""
    ctl = run(world, "2017-10-02", "2018-05-31")
    add(world, "BBB3", "2017-11-01", "Energy", "2018-03-20T12:00:00+00:00")
    assert refused(world, "2017-10-02", "2018-05-31")["BBB3"][0]["first_decision"] == "2017-11-01"
    out = run(world, "2017-10-02", "2018-05-31", attributes_pit_override=True)
    assert "BBB3" in members(out)["2017-11-01"] and "BBB3" not in members(out)["2017-10-02"]
    w = next(x for x in out.warnings if x["code"] == NOT_PIT)
    assert "ASSUMPTION" in w["message"] and "BBB3: sector 2017-11-01 v1" in w["message"]
    assert_bits_until(ctl, run(world, "2017-10-02", "2018-05-31", as_of="2018-03-20T11:00:00+00:00"), "2018-05-31", "as-of before the import")
    assert "BBB3" in members(run(world, "2017-10-02", "2018-05-31", strict=True))["2018-04-02"]


def test_unknown_received_before_its_validity_is_proved_by_the_import(world):
    add(world, "BBB3", "2018-03-01", "Energy", "2018-02-20T12:00:00+00:00")
    out = run(world, "2017-10-02", "2018-05-31")
    assert NOT_PIT not in codes(out) and "BBB3" in members(out)["2018-03-01"] and "BBB3" not in members(out)["2018-02-01"]


# --- 3. the tolerance: refusal only -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("anchor", list(ANCHORS))
def test_the_deadline_is_the_close_of_the_next_bar_to_the_microsecond(world, anchor):
    """Row valid from t. D(t)+1us, and exactly the close of the next bar: no refusal, and bit identical to a run without the row up to the
    first decision after the import. One microsecond later: refused, naming t."""
    a = ANCHORS[anchor]
    ctl = control(world, a)
    for x in (ts(a.decision) + US, ts(a.next_close)):
        add(world, "BBB3", a.t, "Energy", x)
        assert_unseen_by_t(ctl, run(world, a.start, a.end), a, f"tolerance {x}")
        fresh(world)
    add(world, "BBB3", a.t, "Energy", ts(a.next_close) + US)
    assert refused(world, a.start, a.end)["BBB3"][0]["first_decision"] == a.t


def test_daily_selection_end_of_dst_weekend_deadline_and_first_decision(world):
    """Daily selections. Decision Friday 2018-02-16 (D 19:00Z, 17:00 BRST); daylight saving ends on Sunday; next bar Monday, close 20:00Z (17:00 BRT).
    The deadline moves with the clock change: a fixed 19:00Z would refuse 20:00Z. A row of Saturday is first used at Monday's close, held Tuesday."""
    start, end = "2018-01-15", "2018-03-15"
    ctl = run(world, start, end, rebalance="D")
    sat = ts("2018-02-17T12:00:00+00:00")
    add(world, "BBB3", "2018-02-16", "Energy", sat)
    out = run(world, start, end, rebalance="D")
    assert NOT_PIT not in codes(out)
    assert_bits_until(ctl, out, "2018-02-19", "daily, row of the weekend")
    assert "BBB3" in members(out)["2018-02-19"] and out.engine.weights["BBB3"].loc["2018-02-20"] > 0


@pytest.mark.parametrize("instant,blocks", [("2018-02-19T20:00:00+00:00", False), ("2018-02-19T20:00:00.000001+00:00", True)], ids=["at", "1us_after"])
def test_daily_deadline_across_the_end_of_dst(world, instant, blocks):
    start, end = "2018-01-15", "2018-03-15"
    add(world, "BBB3", "2018-02-16", "Energy", instant)
    if blocks:
        assert refused(world, start, end, rebalance="D")["BBB3"][0]["first_decision"] == "2018-02-16"
    else:
        out = run(world, start, end, rebalance="D")
        assert NOT_PIT not in codes(out) and "BBB3" not in members(out)["2018-02-16"] and "BBB3" in members(out)["2018-02-19"]


def test_daily_a_row_inside_the_tolerance_is_used_by_the_very_next_decision_only(world):
    """Daily, a Thursday: known 1 us after D(t), first used on the next bar, held at the one after. T+1 of t is bit identical."""
    start, end = "2018-03-20", "2018-04-20"
    ctl = run(world, start, end, rebalance="D")
    add(world, "BBB3", "2018-04-05", "Energy", ts("2018-04-05T20:00:00.000001+00:00"))     # Thursday, 17:00 BRT + 1 us
    out = run(world, start, end, rebalance="D")
    assert NOT_PIT not in codes(out)
    assert_bits_until(ctl, out, "2018-04-06", "daily")
    assert "BBB3" not in members(out)["2018-04-05"] and "BBB3" in members(out)["2018-04-06"]
    assert out.engine.weights["BBB3"].loc["2018-04-09"] > 0


def test_weekly_selection(world):
    """Weekly: first bar of the week. Monday 2018-02-19 selects; the tolerance is one bar, not one week: Tuesday's close."""
    start, end = "2018-01-15", "2018-03-29"
    ctl = run(world, start, end, rebalance="W", uni=universe("W"))
    add(world, "BBB3", "2018-02-19", "Energy", "2018-02-20T20:00:00+00:00")
    out = run(world, start, end, rebalance="W", uni=universe("W"))
    assert NOT_PIT not in codes(out)
    assert_bits_until(ctl, out, "2018-02-26", "weekly")
    assert "BBB3" not in members(out)["2018-02-19"] and "BBB3" in members(out)["2018-02-26"]


def test_weekly_selection_one_microsecond_after_the_tolerance(world):
    add(world, "BBB3", "2018-02-19", "Energy", "2018-02-20T20:00:00.000001+00:00")
    assert refused(world, "2018-01-15", "2018-03-29", rebalance="W", uni=universe("W"))["BBB3"][0]["first_decision"] == "2018-02-19"


LONG_WINDOW = {"criterion": "momentum", "op": ">", "value": -1, "window": 63}


def warm_universe() -> dict:
    return universe(extra=(LONG_WINDOW,))


def test_warm_up_has_the_selections_the_cases_need(world):
    days = list(selections(run(world, "2018-02-15", "2018-05-31", uni=warm_universe())))
    assert {"2017-12-01", "2018-01-02", "2018-02-01"} <= set(days) and all(d < "2018-02-15" or d >= "2018-03-01" for d in days)


@pytest.mark.parametrize("instant,outcome", [
    ("2018-01-20T12:00:00+00:00", "carried_sees_it"),                   # after two warm-up selections that decide nothing, before the one carried in
    ("2018-02-01T19:00:00+00:00", "carried_sees_it"),                   # exactly D of the carried selection (17:00 BRST)
    ("2018-02-01T19:00:00.000001+00:00", "next_selection_sees_it"),     # inside the tolerance of the carried selection
    ("2018-02-02T19:00:00+00:00", "next_selection_sees_it"),            # exactly its deadline
    ("2018-02-02T19:00:00.000001+00:00", "refused"),                    # one microsecond after it
], ids=["between_warmup_selections", "at_carried", "in_tolerance", "at_deadline", "after_deadline"])
def test_warm_up_only_the_selection_carried_in_counts(world, instant, outcome):
    """Period from 2018-02-15. Row valid from 2017-12-01. Selections of 2017-12-01 and 2018-01-02 are warm-up and decide nothing; 2018-02-01 is
    carried into the period. The same row, a run that starts earlier: refused, naming 2017-12-01."""
    ctl = run(world, "2018-02-15", "2018-05-31", uni=warm_universe())
    add(world, "BBB3", "2017-12-01", "Energy", instant)
    if outcome == "refused":
        assert refused(world, "2018-02-15", "2018-05-31", uni=warm_universe())["BBB3"][0]["first_decision"] == "2018-02-01"
        return
    out = run(world, "2018-02-15", "2018-05-31", uni=warm_universe())
    assert NOT_PIT not in codes(out)
    if outcome == "carried_sees_it":
        assert "BBB3" in members(out)["2018-02-01"] and out.engine.weights["BBB3"].loc["2018-02-16"] > 0
    else:
        assert "BBB3" not in members(out)["2018-02-01"] and "BBB3" in members(out)["2018-03-01"]
        assert_bits_until(ctl, out, "2018-03-01", "warm-up tolerance")
        assert out.engine.weights["BBB3"].loc["2018-03-02"] > 0
    assert refused(world, "2017-12-01", "2018-05-31", uni=warm_universe())["BBB3"][0]["first_decision"] == "2017-12-01"


def test_last_bar_has_no_deadline_and_nothing_it_decides_is_executed(world):
    """Run ending on a selection bar, 2018-03-01; row valid that day, received eight years later: no refusal, bit identical to a run without
    it. One bar more, and that decision is executed: refused."""
    ctl = run(world, "2017-10-02", "2018-03-01")
    add(world, "BBB3", "2018-03-01", "Energy", "2026-01-10T12:00:00+00:00")
    out = run(world, "2017-10-02", "2018-03-01")
    assert NOT_PIT not in codes(out)
    assert_bits_until(ctl, out, "2018-03-01", "last bar")
    assert selections(out)["2018-03-01"] == selections(ctl)["2018-03-01"]
    assert refused(world, "2017-10-02", "2018-03-02")["BBB3"][0]["first_decision"] == "2018-03-01"


def test_the_last_bar_decision_is_really_not_executed(world):
    """No order of the run is signalled on its last bar: what the exemption relies on."""
    add(world, "BBB3", "2018-03-01", "Energy", "2018-02-20T12:00:00+00:00")       # known in time: the last selection does select it
    out = run(world, "2017-10-02", "2018-03-01")
    assert "BBB3" in members(out)["2018-03-01"]
    o = out.engine.orders
    assert not (o["signal_ts"] == pd.Timestamp("2018-03-01", tz="UTC")).any() and out.engine.weights["BBB3"].eq(0).all()


def test_under_an_assumption_the_deadline_does_choose_what_a_decision_sees(world):
    """THE ONE EXCEPTION to "the deadline only refuses": with the override (and on a reproduction, a replay) the rows beyond the deadline are
    read under the assumption, the others stay strict. At the deadline: not in decision t. One microsecond later: in decision t, and
    from valid_from. The warning and the record say so; without the override the second run does not exist. An account stays strict."""
    a = ANCHORS["friday_dst"]
    ctl = control(world, a)

    def with_row(x, **kw):
        add(world, "BBB3", a.t, "Energy", x)
        out = run(world, a.start, a.end, **kw)
        fresh(world)
        return out

    at, after = ts(a.next_close), ts(a.next_close) + US
    inside = with_row(at, attributes_pit_override=True)
    assert_unseen_by_t(ctl, inside, a, "override, at the deadline")
    assert NOT_PIT not in codes(inside)
    outside = with_row(after, attributes_pit_override=True)
    assert_seen_by_t(ctl, outside, a, "override, 1 us after the deadline")
    assert NOT_PIT in codes(outside) and outside.backtest.data_snapshot["universe"]["attributes_pit"]["assumed_known"] is True
    reproduced = with_row(after, reproduction=True)
    assert_seen_by_t(ctl, reproduced, a, "reproduction, 1 us after the deadline")
    account = with_row(after, strict=True)
    assert_unseen_by_t(ctl, account, a, "paper account, 1 us after the deadline")
    assert NOT_PIT in codes(account)


def test_the_tolerance_is_counted_in_bars_of_the_run_not_in_hours(world):
    """OBSERVED, reported (no number changes): the only candidate has no bar from 2018-03-02 to 2018-06-29, so the "next bar" of the selection of
    2018-03-01 is 2018-07-02. A row received on 2018-06-20, 111 days late, is not refused: its decision was lost in silence."""
    start, end = "2018-01-02", "2018-08-31"
    assets = ("HOLE3",)
    ctl = run(world, start, end, assets=assets, data_quality_override=True)
    add(world, "HOLE3", "2018-03-01", "Energy", "2018-06-20T12:00:00+00:00")
    out = run(world, start, end, assets=assets, data_quality_override=True)
    assert NOT_PIT not in codes(out)
    assert_bits_until(ctl, out, "2018-07-02", "gap in the bars")
    assert "HOLE3" not in members(out)["2018-03-01"]


@pytest.mark.parametrize("instant,blocks", [("2018-02-12T00:00:00+00:00", False), ("2018-02-12T00:00:00.000001+00:00", True)], ids=["at", "1us_after"])
def test_a_bar_outside_the_calendar_shrinks_the_tolerance_never_widens_the_reading(world, instant, blocks):
    """A bar on Carnival Monday 2018-02-12: its instant is unknown, so its close is bounded at 00:00Z of the label. The deadline of the decision of Friday
    02-09 becomes that bound, and the value received at 12:00Z of the label is not in the decision of the label (conservative both ways)."""
    start, end, assets = "2018-01-15", "2018-03-15", ("HOLI3",)
    add(world, "HOLI3", "2018-02-09", "Energy", instant)
    if blocks:
        assert refused(world, start, end, assets=assets, rebalance="D", data_quality_override=True)["HOLI3"][0]["first_decision"] == "2018-02-09"
    else:
        m = members(run(world, start, end, assets=assets, rebalance="D", data_quality_override=True))
        assert "HOLI3" not in m["2018-02-09"] and "HOLI3" in m["2018-02-12"]     # known exactly at the bound


def test_a_row_received_during_a_bar_outside_the_calendar_is_not_in_that_bar(world):
    start, end, assets = "2018-01-15", "2018-03-15", ("HOLI3",)
    add(world, "HOLI3", "2018-02-12", "Energy", "2018-02-12T12:00:00+00:00")
    m = members(run(world, start, end, assets=assets, rebalance="D", data_quality_override=True))
    assert "HOLI3" not in m["2018-02-12"] and "HOLI3" in m["2018-02-14"]        # 02-13 is a Carnival closure with no bar; 02-14 the next session


def test_under_an_override_a_future_evidenced_version_shrinks_what_is_assumed(world):
    """OBSERVED, documented in the policy: the assumption covers current versions only. v1 unknown, late; v2 evidenced, known in 2018-09. Without v2 the
    override reads v1 from valid_from (2017-11-01); with v2, v1 is not listed and stays strict: a decision of 2017-11 changed because of a row of 2018-09.
    Without the override: the same row lifts the refusal, and the strict reading has no future in it."""
    start, end = "2017-10-02", "2018-12-28"
    add(world, "BBB3", "2017-11-01", "Energy", "2018-03-20T12:00:00+00:00")
    assert "BBB3" in members(run(world, start, end, attributes_pit_override=True))["2017-11-01"]
    refused(world, start, end)
    add(world, "BBB3", "2017-11-01", "Energy", "2018-09-11T12:00:00+00:00", available="2018-09-10T12:00:00+00:00", evidence=DOC)
    for out in (run(world, start, end, attributes_pit_override=True), run(world, start, end)):
        assert NOT_PIT not in codes(out)
        assert "BBB3" not in members(out)["2017-11-01"] and "BBB3" in members(out)["2018-04-02"]


# --- future rows must not leak through the SHAPE of the data (defects reproduced) --------------------------------------------------

def test_a_future_text_row_does_not_change_earlier_numeric_values(world):
    """AAA3 rating 5, known in 2016, filter rating > 3. A row "AA", valid and known from 2018-09: decisions of 2018-03 cannot change."""
    uni = universe(criterion="rating", op=">", value=3)
    add(world, "AAA3", "2016-07-01", "5", "2016-07-01T12:00:00+00:00", available="2016-07-01T12:00:00+00:00", evidence=DOC, attribute="rating")
    ctl = run(world, "2017-10-02", "2018-12-28", uni=uni)
    assert "AAA3" in members(ctl)["2018-03-01"]
    add(world, "AAA3", "2018-09-03", "AA", "2018-09-11T12:00:00+00:00", available="2018-09-10T12:00:00+00:00", evidence=DOC, attribute="rating")
    out = run(world, "2017-10-02", "2018-12-28", uni=uni)
    assert selections(out)["2018-03-01"] == selections(ctl)["2018-03-01"]
    assert_bits_until(ctl, out, "2018-09-03", "future text row")


def test_a_future_asset_class_row_does_not_change_earlier_decisions(world):
    """AAA3 has a proved class, BBB3 none. A row asset_class=equity of BBB3, known on 2018-09-10: decisions of 2018-03 cannot change, by value
    or by existing: BBB3 stays without a class until then (B4.0.2; the register fills no bar)."""
    uni = universe(criterion="asset_class", value=("equity",))
    add(world, "AAA3", "2016-07-01", "equity", "2016-07-01T12:00:00+00:00", available="2016-07-01T12:00:00+00:00", evidence=DOC, attribute="asset_class")
    ctl = run(world, "2017-10-02", "2018-12-28", uni=uni)
    assert members(ctl)["2018-03-01"] == ["AAA3"]
    add(world, "BBB3", "2016-07-01", "equity", "2018-09-11T12:00:00+00:00", available="2018-09-10T12:00:00+00:00", evidence=DOC, attribute="asset_class")
    out = run(world, "2017-10-02", "2018-12-28", uni=uni)
    assert selections(out)["2018-03-01"] == selections(ctl)["2018-03-01"]
    assert_bits_until(ctl, out, "2018-09-03", "future asset_class row")


FOUR = ("AAA3", "BBB3", "CCC3", "DDD3")
SHAPES = {
    "filter": universe(criterion="rating", op=">", value=3),
    "ranking": {"type": "dynamic", "rebalance": "M", "ranking": {"criterion": "rating", "select": "top", "n": 1}},
    "score": {"type": "dynamic", "rebalance": "M", "ranking": {"criterion": "score", "select": "top", "n": 1, "score": {
        "factors": [{"name": "attribute:rating", "orientation": 1}], "min_assets": 3}}},
}


@pytest.mark.parametrize("shape", list(SHAPES))
def test_a_future_text_row_of_another_listing_does_not_change_the_numbers_of_this_one(world, shape):
    """CCC3 has only one row, text, from 2018-09: the panel turns object for every listing. The others must decide as before."""
    at = "2016-07-01T12:00:00+00:00"
    for symbol, value in (("AAA3", "5"), ("BBB3", "7"), ("DDD3", "4")):
        add(world, symbol, "2016-07-01", value, at, available=at, evidence=DOC, attribute="rating")
    ctl = run(world, "2017-10-02", "2018-12-28", uni=SHAPES[shape], assets=FOUR)
    add(world, "CCC3", "2018-09-03", "AA", "2018-09-11T12:00:00+00:00", available="2018-09-10T12:00:00+00:00", evidence=DOC, attribute="rating")
    assert_bits_until(ctl, run(world, "2017-10-02", "2018-12-28", uni=SHAPES[shape], assets=FOUR), "2018-09-03", shape)


def _shares_with_a_later_text_row(world) -> dict:
    at = "2016-07-01T12:00:00+00:00"
    add(world, "AAA3", "2016-07-01", "1000", at, available=at, evidence=DOC, attribute="shares_outstanding")
    # the import refuses this row now (B4.0.1, a declared numeric attribute): it reaches the ledger as a row copied by the migration would
    world.s.add(AssetAttributeVersion(asset_id=world.s.scalar(select(Asset.id).where(Asset.symbol == "CCC3")), attribute="shares_outstanding",
                                      valid_from=date(2018, 9, 3), version=1, value_text="n/a", available_at=ts("2018-09-10T12:00:00+00:00"),
                                      availability_status="evidenced", availability_evidence=DOC, source="test", source_kind="legacy_import",
                                      imported_at=ts("2018-09-11T12:00:00+00:00")))
    world.s.flush()
    return universe(criterion="market_cap", op=">", value=0)


def test_a_text_row_of_a_numeric_input_known_after_the_run_changes_nothing(world):
    uni = _shares_with_a_later_text_row(world)
    out = run(world, "2017-10-02", "2018-06-29", uni=uni)
    assert "AAA3" in members(out)["2018-03-01"] and "CCC3" not in members(out)["2018-03-01"]


def test_a_text_row_of_a_numeric_input_known_inside_the_run_does_not_crash_it(world):
    uni = _shares_with_a_later_text_row(world)
    assert "AAA3" in members(run(world, "2017-10-02", "2018-12-28", uni=uni))["2018-03-01"]


def test_those_two_leaks_disappear_on_a_rerun_before_the_row(world):
    """The ledger read at an older as_of has no such row: the leak is in a NEW run only, never in a rerun."""
    uni = universe(criterion="asset_class", value=("equity",))
    add(world, "AAA3", "2016-07-01", "equity", "2016-07-01T12:00:00+00:00", available="2016-07-01T12:00:00+00:00", evidence=DOC, attribute="asset_class")
    ctl = run(world, "2017-10-02", "2018-12-28", uni=uni)
    assert members(ctl)["2018-03-01"] == ["AAA3"]
    add(world, "BBB3", "2016-07-01", "equity", "2018-09-11T12:00:00+00:00", available="2018-09-10T12:00:00+00:00", evidence=DOC, attribute="asset_class")
    assert_bits_until(ctl, run(world, "2017-10-02", "2018-12-28", uni=uni, as_of="2018-09-11T11:00:00+00:00"), "2018-12-28", "rerun")


# --- 4. mutations: the checks above fail for the right reason ----------------------------------------------------------------------

def _valid_from_only(d, assumed=None):
    return ap._ns(d["valid_from"])


def _sees_the_next_bar(d, known, days, decisions, real=ap._chosen):
    return real(d, known, days, np.r_[decisions[1:], np.iinfo("int64").max])


def test_mutation_known_at_valid_from_fails_the_boundary_check(world, monkeypatch):
    """known-at = valid_from: a row known after D(t) reaches decision t (evidenced row valid long ago)."""
    a = ANCHORS["friday_dst"]
    ctl = control(world, a)
    add(world, "BBB3", "2016-07-01", "Energy", "2025-01-01T00:00:00+00:00", available=(ts(a.decision) + US).isoformat(), evidence=DOC)
    monkeypatch.setattr(ap, "_known_at", _valid_from_only)
    with pytest.raises(AssertionError, match="decision t changed"):
        assert_unseen_by_t(ctl, run(world, a.start, a.end), a, "mutant")


def test_mutation_reading_up_to_the_next_bar_fails_the_boundary_check(world, monkeypatch):
    """The tolerance leaking into the reading: a row inside it reaches decision t. The check that catches this is the one of 1 us after D(t)."""
    a = ANCHORS["friday_dst"]
    ctl = control(world, a)
    add(world, "BBB3", a.t, "Energy", ts(a.decision) + US)
    monkeypatch.setattr(ap, "_chosen", _sees_the_next_bar)
    with pytest.raises(AssertionError, match="decision t changed"):
        assert_unseen_by_t(ctl, run(world, a.start, a.end), a, "mutant")


# --- 5. the requirement that must not regress: dynamic entry -----------------------------------------------------------------------

def test_an_asset_enters_at_its_effective_availability(world):
    """LATE3 lists on 2018-03-15, its sector is public since 2016: not trading on 03-01, member on the first selection after its first bar (04-02), held at
    T+1 (04-03). The rule did not freeze the universe at the start date."""
    add(world, "LATE3", "2018-03-15", "Energy", "2018-03-20T12:00:00+00:00", available="2016-07-01T12:00:00+00:00", evidence=DOC)
    out = run(world, "2017-10-02", "2018-05-31", assets=("AAA3", "LATE3"))
    sel = selections(out)
    assert "LATE3" in sel["2018-03-01"]["excluded"]["not trading"]["symbols"] and "LATE3" in sel["2018-04-02"]["members"]
    w = out.engine.weights["LATE3"]
    assert w.loc[:"2018-04-02"].eq(0).all() and w.loc["2018-04-03"] > 0


def test_an_asset_trading_before_its_attribute_is_known_enters_when_known(world):
    """LATE3 trades from 2018-03-15, its sector is known on 2018-04-10: no data on 04-02, member on 05-02. The later of the two clocks."""
    add(world, "LATE3", "2018-03-15", "Energy", "2018-04-11T12:00:00+00:00", available="2018-04-10T15:00:00+00:00", evidence=DOC)
    out = run(world, "2017-10-02", "2018-06-29", assets=("AAA3", "LATE3"))
    sel = selections(out)
    assert "LATE3" in sel["2018-04-02"]["excluded"]["no data: sector"]["symbols"]
    assert "LATE3" in sel["2018-05-02"]["members"]
    assert out.engine.weights["LATE3"].loc["2018-05-03"] > 0
