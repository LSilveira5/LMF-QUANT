"""B4.2b P5: semiannual / annual allocator calendars and drift bands (relative per asset, per group of constraints.groups).

Acceptance: engine = paper on the same data; a configuration without the new values is bit-identical (hash and results);
hand-computed worlds."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.engine import EngineInputs, EngineSettings, run_engine
from lmf_quant.core.enums import ExecutionTiming
from lmf_quant.paper.broker import Settings, State, decide, process_bar
from lmf_quant.portfolio import bands
from lmf_quant.portfolio.allocators import EqualWeight, PortfolioConfig, rebalance_bars
from lmf_quant.research.allocator_comparison import method_key
from lmf_quant.strategies.helpers import rebalance_mask
from tests.unit.test_hash_pins import BASE, CONFIG_HASHES, CONFIGS
from tests.unit.test_paper_broker import scenario

pytestmark = pytest.mark.strategy_research

GROUPS = [{"name": "Bancos", "assets": ["itub4", "bbdc4"], "max": 0.6}]


# --- calendars -------------------------------------------------------------------------------------------------------


def test_semiannual_and_annual_calendars_open_on_the_first_bar_of_each_period():
    # mixed calendars: the union index skips 2021-01-01 (holiday) and opens 2021-H2 on 2021-07-05 (a Monday)
    idx = pd.DatetimeIndex(["2020-12-30", "2020-12-31", "2021-01-04", "2021-06-30", "2021-07-05", "2021-07-06",
                            "2021-12-31", "2022-01-03", "2022-07-01"], tz="UTC")
    s = rebalance_bars(idx, "S")
    a = rebalance_bars(idx, "A")
    assert list(idx[s.to_numpy()].strftime("%Y-%m-%d")) == ["2020-12-30", "2021-01-04", "2021-07-05", "2022-01-03",
                                                              "2022-07-01"]
    assert list(idx[a.to_numpy()].strftime("%Y-%m-%d")) == ["2020-12-30", "2021-01-04", "2022-01-03"]
    assert rebalance_bars(idx[:0], "S").empty


@pytest.mark.parametrize("freq", ["D", "W", "M", "Q"])
def test_existing_calendars_are_the_helper_bit_for_bit(freq):
    idx = pd.bdate_range("2019-01-01", "2023-12-31", tz="UTC")
    idx = idx[np.random.default_rng(3).random(len(idx)) > 0.1]          # holes: mixed calendars
    assert rebalance_bars(idx, freq).equals(rebalance_mask(idx, freq))


def test_the_allocator_schedule_uses_the_new_calendars():
    idx = pd.bdate_range("2020-01-01", "2022-12-31", tz="UTC")
    sched = EqualWeight(PortfolioConfig(method="equal_weight", rebalance="A")).schedule(idx)
    assert list(idx[sched.to_numpy()].year) == [2020, 2021, 2022]
    sched = EqualWeight(PortfolioConfig(method="equal_weight", rebalance="S")).schedule(idx)
    assert int(sched.sum()) == 6


# --- configuration: opt-in, out of every dump while unset -------------------------------------------------------------


@pytest.mark.parametrize("name", ["portfolio_min_variance", "portfolio_fixed_weight", "universe"])
def test_an_explicit_null_band_hashes_like_no_band(name):
    raw = json.loads(json.dumps(CONFIGS[name]))
    raw["portfolio"]["drift_band"] = None
    cfg = BacktestConfig.model_validate(raw)
    assert cfg.config_hash() == CONFIG_HASHES[name]
    assert "drift_band" not in cfg.model_dump(mode="json")["portfolio"]
    assert "drift_band" not in cfg.model_dump()["portfolio"]                # data_snapshot.portfolio (python mode)


def test_a_band_and_the_new_calendars_enter_the_hash():
    base = {**BASE, "portfolio": {"method": "equal_weight"}}
    h0 = BacktestConfig.model_validate(base).config_hash()
    band = BacktestConfig.model_validate({**base, "portfolio": {"method": "equal_weight", "drift_band": {"relative": 0.2}}})
    assert band.config_hash() != h0
    assert json.loads(band.canonical_json())["portfolio"]["drift_band"] == {"relative": 0.2, "groups": None}
    hs = {BacktestConfig.model_validate({**base, "portfolio": {"method": "equal_weight", "rebalance": f}}).config_hash()
          for f in ("M", "Q", "S", "A")}
    assert len(hs) == 4 and h0 in hs


def test_band_validation():
    ok = PortfolioConfig(method="min_variance", constraints={"groups": GROUPS},
                         drift_band={"relative": 0.25, "groups": {"Bancos": 0.1}})
    assert ok.drift_band.groups == {"Bancos": 0.1} and bands.band_groups(ok) == ((("ITUB4", "BBDC4"), 0.1),)
    assert bands.band_relative(ok) == 0.25
    for bad, text in [
        ({"method": "equal_weight", "drift_band": {}}, "needs 'relative' and/or 'groups'"),
        ({"method": "equal_weight", "drift_band": {"relative": None, "groups": {}}}, "needs 'relative' and/or 'groups'"),
        ({"method": "equal_weight", "drift_band": {"relative": 0.0}}, "greater than 0"),
        ({"method": "equal_weight", "drift_band": {"relative": 1.5}}, "less than or equal to 1"),
        ({"method": "strategy", "drift_band": {"relative": 0.1}}, "applies to an allocation method"),
        ({"method": "equal_weight", "drift_band": {"groups": {"Bancos": 0.1}}}, "unknown group 'Bancos'"),
        ({"method": "min_variance", "constraints": {"groups": GROUPS}, "drift_band": {"groups": {"X": 0.1}}},
         "unknown group 'X'"),
        ({"method": "min_variance", "constraints": {"groups": GROUPS}, "drift_band": {"groups": {"Bancos": 2}}},
         "each band must be in (0, 1]"),
        ({"method": "min_variance", "constraints": {"groups": GROUPS + GROUPS}, "drift_band": {"groups": {"Bancos": 0.1}}},
         "group names must be unique"),
        ({"method": "equal_weight", "drift_band": {"relative": 0.1, "absolute": 0.1}}, "Extra inputs"),
    ]:
        with pytest.raises(ValidationError, match=text.replace("(", r"\(").replace(")", r"\)")):
            PortfolioConfig.model_validate(bad)


def test_allocator_study_duplicates_see_the_band():
    a = PortfolioConfig(method="equal_weight")
    b = PortfolioConfig(method="equal_weight", drift_band={"relative": 0.1})
    assert method_key(a) != method_key(b)
    assert method_key(a) == method_key(PortfolioConfig(method="equal_weight", drift_band=None))
    assert "drift_band" not in method_key(a)


# --- engine: hand-computed worlds --------------------------------------------------------------------------------------


def _world(closes: dict[str, list[float]], targets: list[float], **settings):
    syms = list(closes)
    px = np.array([closes[s] for s in syms], dtype=float).T
    T = px.shape[0]
    idx = pd.bdate_range("2024-01-01", periods=T, tz="UTC")
    W = np.tile(np.array(targets, dtype=float), (T, 1))
    return run_engine(EngineInputs(idx, syms, px.copy(), px.copy(), W),
                      EngineSettings(initial_capital=100_000.0, commission=0.0, slippage=0.0, fractional_shares=True,
                                     **settings))


def _order_bars(eng) -> list[int]:
    idx = list(eng.timeseries.index)
    return sorted({idx.index(t) for t in eng.orders["exec_ts"]})


def test_relative_band_hand_world():
    """A 50/50 book, B flat at 100, A 100 -> 110 -> 120 -> 125. After the bar-1 fill (500 A, 500 B):
    bar 2 w_A = 55/105 = 0.5238 (|0.0238| <= 0.1 x 0.5), bar 3 = 60/110 = 0.5455 (0.0455 <= 0.05), bar 4 = 62.5/112.5 = 0.5556
    (0.0556 > 0.05): the close of bar 4 breaks the band, the whole book goes back to 50/50 at bar 5's open (56 250 each)."""
    closes = {"A": [100, 100, 110, 120, 125, 125, 125], "B": [100] * 7}
    eng = _world(closes, [0.5, 0.5], drift_band=0.1)
    assert eng.band_rebalances == [4]
    assert _order_bars(eng) == [1, 5]
    w = eng.weights.iloc[5]
    assert w["A"] == pytest.approx(0.5, abs=1e-12) and w["B"] == pytest.approx(0.5, abs=1e-12)
    assert eng.quantities["A"].iloc[5] == pytest.approx(56_250 / 125) and eng.quantities["B"].iloc[5] == pytest.approx(562.5)
    # no band: never traded again (no calendar given); a wider band (0.12 -> 0.06): never broken
    assert _order_bars(_world(closes, [0.5, 0.5])) == [1]
    assert _world(closes, [0.5, 0.5], drift_band=0.12).band_rebalances == []


def test_group_band_hand_world():
    """Targets A 0.4, B 0.3, C 0.3; group G = {A, B} (target 0.7, band 0.05 -> |w_G - 0.7| <= 0.035). A, B flat at 100,
    C 100 -> 90 -> 85 -> 84: w_G = 70 000 / (70 000 + 300 p_C) = 0.7216, 0.7330 (inside), 0.7353 (outside) -> breach at bar 4.
    No asset band: A alone at 0.42 (5% over its target) triggers nothing by itself."""
    closes = {"A": [100] * 7, "B": [100] * 7, "C": [100, 100, 90, 85, 84, 84, 84]}
    eng = _world(closes, [0.4, 0.3, 0.3], drift_groups=(((0, 1), 0.05),))
    assert eng.band_rebalances == [4]
    assert _order_bars(eng) == [1, 5]
    assert eng.weights.iloc[5].to_numpy() == pytest.approx([0.4, 0.3, 0.3], abs=1e-12)


def test_group_band_ignores_drift_inside_the_group():
    """A up, B down, the group's total unchanged (400 x 110 + 300 x 86.67 = 70 000): w_A = 0.44 (10% over target) but the
    group stays at 0.7 -> no breach with only a group band; the asset band (0.05) does break."""
    closes = {"A": [100, 100, 110, 110], "B": [100, 100, 260 / 3, 260 / 3], "C": [100] * 4}
    assert _world(closes, [0.4, 0.3, 0.3], drift_groups=(((0, 1), 0.05),)).band_rebalances == []
    assert _world(closes, [0.4, 0.3, 0.3], drift_band=0.05).band_rebalances == [2]


def test_breach_rule_boundaries():
    assert not bands.breach([0.55], [0.5], 0.1)                     # exactly on the band: inside
    assert bands.breach([0.5500001], [0.5], 0.1)
    assert bands.breach([0.01], [0.0], 0.5)                         # a held position with a zero target
    assert not bands.breach([0.0], [0.0], 0.5)
    assert bands.breach([0.3, 0.45], [0.3, 0.3], None, [((0, 1), 0.2)])      # group 0.75 vs 0.6 (> 0.12)
    assert not bands.breach([0.3, 0.45], [0.3, 0.3], None, [((), 0.2)])      # no member present: nothing to check
    assert not bands.breach([0.6, 0.0], [0.3, 0.3], None, [((0, 1), 0.2)])   # inside the group total


# --- engine = paper ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("fractional", [False, True])
@pytest.mark.parametrize("band", [(0.05, ()), (None, ((0, 1), 0.03)), (0.08, ((1, 2), 0.04))])
def test_paper_equals_engine_with_bands(seed, fractional, band):
    idx, t_open, t_close, t_div, split, a_open, a_close, a_div, after, W, rf = scenario(seed)
    syms = ["A", "B", "C"]
    relative, group = band
    eng_groups = (group,) if group else ()
    paper_groups = ((tuple(syms[k] for k in group[0]), group[1]),) if group else ()
    s = Settings(commission=0.001, slippage=0.0007, fixed_fee=2.0, execution="next_open", fractional_shares=fractional,
                 drift_band=relative, drift_groups=paper_groups)
    eng = run_engine(
        EngineInputs(idx, syms, a_open, a_close, W, rf, None, income=a_div, share_scale=1.0 / after),
        EngineSettings(initial_capital=100_000.0, commission=s.commission, slippage=s.slippage, fixed_fee=s.fixed_fee,
                       execution=ExecutionTiming.NEXT_OPEN, fractional_shares=fractional, interest_on_cash=True,
                       drift_band=relative, drift_groups=eng_groups))
    state = State(cash=100_000.0)
    equity, log = [], []
    for i, t in enumerate(idx):
        bars_ = {sym: {"open": t_open[i, j], "high": max(t_open[i, j], t_close[i, j]),
                       "low": min(t_open[i, j], t_close[i, j]), "close": t_close[i, j],
                       "dividend": t_div[i, j], "split": split[i, j]} for j, sym in enumerate(syms)}
        log += process_bar(state, t.isoformat(), bars_, s, rf=rf[i])
        equity.append(state.equity())
        log += decide(state, t.isoformat(), dict(zip(syms, W[i], strict=True)), False, s)
    assert np.allclose(equity, eng.timeseries["equity"].to_numpy(), rtol=1e-10, atol=1e-6)
    assert len([e for e in log if e["type"] == "fill"]) == len(eng.orders)
    # the engine takes no decision on the last bar (nothing can execute after it); the broker does
    breaches = [e["ts"] for e in log if e["type"] == "decision" and e.get("band_breach") and e["ts"] != idx[-1].isoformat()]
    assert breaches == [idx[i].isoformat() for i in eng.band_rebalances]
    assert len(eng.band_rebalances) > 0                                    # the band acted in this world


def test_without_a_band_engine_and_broker_are_untouched():
    """Settings without a band: the same orders as the explicit default (the band branch is never entered) and no
    band_breach key in any decision event (accounts without a band log exactly what they logged)."""
    idx, t_open, t_close, t_div, split, a_open, a_close, a_div, after, W, rf = scenario(1)
    syms = ["A", "B", "C"]
    e1 = run_engine(EngineInputs(idx, syms, a_open, a_close, W, rf, None), EngineSettings(100_000.0, 0.001, 0.0005))
    e2 = run_engine(EngineInputs(idx, syms, a_open, a_close, W, rf, None),
                    EngineSettings(100_000.0, 0.001, 0.0005, drift_band=None, drift_groups=()))
    pd.testing.assert_frame_equal(e1.timeseries, e2.timeseries, check_exact=True)
    pd.testing.assert_frame_equal(e1.orders, e2.orders, check_exact=True)
    assert e1.band_rebalances == []
    st = State(cash=100_000.0)
    s = Settings(commission=0.001, slippage=0.0005)
    log = []
    for i, t in enumerate(idx):
        bars_ = {sym: {"open": t_open[i, j], "high": t_open[i, j], "low": t_open[i, j], "close": t_close[i, j],
                       "dividend": 0.0, "split": 1.0} for j, sym in enumerate(syms)}
        log += process_bar(st, t.isoformat(), bars_, s)
        log += decide(st, t.isoformat(), dict(zip(syms, W[i], strict=True)), i % 20 == 0, s)
    assert not any("band_breach" in e for e in log if e["type"] == "decision")


# --- audit fixes: attainable bands (MEDIUM-1), short targets (A1), the index's own clock (L2) --------------------------


def _whole_world(targets, drift_band=None, T=60):
    """A at 3 000 (one share = 3% of 100 000), B and C at 100 rising 0.4% and 0.3% a bar; whole shares, no costs."""
    idx = pd.bdate_range("2024-01-01", periods=T, tz="UTC")
    px = np.column_stack([np.full(T, 3000.0), 100.0 * 1.004 ** np.arange(T), 100.0 * 1.003 ** np.arange(T)])
    W = np.tile(np.array(targets, dtype=float), (T, 1))
    eng = run_engine(EngineInputs(idx, ["A", "B", "C"], px.copy(), px.copy(), W),
                     EngineSettings(initial_capital=100_000.0, commission=0.0, slippage=0.0, fractional_shares=False,
                                    drift_band=drift_band))
    return eng, idx, px, W


def test_an_unattainable_target_never_fires_the_band_hand_world():
    """Targets A 2%, B 49%, C 49%. A: 2 000 / 3 000 = 0.67 share -> 0 shares, so A stays at 0% = out of its band (|0 - 0.02| >
    0.2 x 0.02) for the whole run, but its own corrective order is 0 shares: the band must NEVER fire. B and C (488 shares each at
    bar 1: trunc(49 000 / 100.4), trunc(49 000 / 100.3)) end near 50.6% and 47.7%, inside 49% x (1 +- 0.2). So: the two buys and nothing else, exactly like
    the run without a band. (Before the fix: a breach at every close and B / C re-traded whenever their gap passed 0.1%.)"""
    eng, idx, px, W = _whole_world([0.02, 0.49, 0.49], drift_band=0.2)
    plain, *_ = _whole_world([0.02, 0.49, 0.49])
    assert eng.band_rebalances == []
    assert len(eng.orders) == len(plain.orders) == 2 and set(eng.orders["symbol"]) == {"B", "C"}
    assert eng.quantities["A"].abs().max() == 0.0 and eng.quantities["B"].iloc[-1] == 488.0
    # the broker takes the same decisions (one shared rule, the broker's own sizing)
    s = Settings(commission=0.0, slippage=0.0, drift_band=0.2)
    st, log = State(cash=100_000.0), []
    for i, t in enumerate(idx):
        bars_ = {sym: {"open": px[i, j], "high": px[i, j], "low": px[i, j], "close": px[i, j], "dividend": 0.0, "split": 1.0}
                 for j, sym in enumerate(["A", "B", "C"])}
        log += process_bar(st, t.isoformat(), bars_, s)
        log += decide(st, t.isoformat(), dict(zip(["A", "B", "C"], W[i], strict=True)), False, s)
    assert len([e for e in log if e["type"] == "fill"]) == 2
    assert not any(e.get("band_breach") for e in log if e["type"] == "decision")


def test_an_attainable_band_still_fires_with_whole_shares():
    """Same world, A's target 6% (two shares): bought at bar 1; a band of 0.2 on B / C is never broken, but a 1% band is:
    B's weight 49% x 1.01 is passed when B has risen enough -> a band bar with orders."""
    eng, *_ = _whole_world([0.06, 0.47, 0.47], drift_band=0.01)
    assert eng.band_rebalances and len(eng.orders) > 2
    assert eng.quantities["A"].iloc[1] == 2.0


def test_corrective_order_rule():
    assert not bands.corrective(0.0009 * 1e5, 1e5, 5.0)           # gap below the 0.1% minimum rebalance
    assert bands.corrective(0.001 * 1e5, 1e5, 5.0)
    assert not bands.corrective(0.05 * 1e5, 1e5, 0.0)             # whole shares: nothing to trade
    assert bands.breach([0.0], [0.02], 0.2, attainable=[True]) and not bands.breach([0.0], [0.02], 0.2, attainable=[False])
    assert not bands.breach([0.3, 0.45], [0.3, 0.3], None, [((0, 1), 0.2)], attainable=[False, False])
    assert bands.breach([0.3, 0.45], [0.3, 0.3], None, [((0, 1), 0.2)], attainable=[False, True])
    from lmf_quant.backtest import engine as eng_mod
    from lmf_quant.paper import broker as broker_mod
    assert bands.MIN_REBALANCE == eng_mod.MIN_REBALANCE == broker_mod.MIN_REBALANCE


def test_short_targets_hand_computed():
    """Target -0.40, band 0.1 -> allowed [-0.44, -0.36]: -0.38 inside, -0.35 / -0.45 outside. Group of two shorts, target -0.6,
    band 0.1 -> allowed [-0.66, -0.54]: -0.58 inside, -0.50 outside."""
    assert not bands.breach([-0.38], [-0.40], 0.1)
    assert bands.breach([-0.35], [-0.40], 0.1) and bands.breach([-0.45], [-0.40], 0.1)
    assert not bands.asset_out_of_band(-0.44, -0.40, 0.1) and bands.asset_out_of_band(-0.4401, -0.40, 0.1)
    assert not bands.breach([-0.30, -0.28], [-0.30, -0.30], None, [((0, 1), 0.1)])
    assert bands.breach([-0.30, -0.20], [-0.30, -0.30], None, [((0, 1), 0.1)])
    assert not bands.breach([-0.35, -0.30], [-0.30, -0.30], None, [((0, 1), 0.1)])     # -0.65 inside [-0.66, -0.54]


def test_short_target_engine_world():
    """Short A at -30% (B long 60%), band 0.1 -> breach when A's weight leaves [-0.33, -0.27]. A falls 100 -> 95 -> 92 -> 90:
    after the bar-1 fill (-300 A, +600 B, cash 70 000 +30 000 proceeds), equity = 100 000 + 300 x (100 - p_A):
    p_A 95 -> w_A = -28 500 / 101 500 = -0.2808 (inside), 92 -> -27 600 / 102 400 = -0.2695 (outside) -> breach at bar 3."""
    closes = {"A": [100, 100, 95, 92, 92, 92], "B": [100] * 6}
    eng = _world(closes, [-0.3, 0.6], drift_band=0.1, max_leverage=2.0)
    assert eng.band_rebalances == [3]
    assert _order_bars(eng) == [1, 4]


def test_semiannual_and_annual_read_the_index_clock_like_the_quarterly_mask():
    """America/Sao_Paulo bars at 22:00 local (01:00 UTC of the next day): 2020-12-31 22:00 local belongs to 2020-H2 on the
    index's own clock (as rebalance_mask reads it), not to 2021-H1 (its UTC date)."""
    idx = pd.DatetimeIndex(["2020-12-30 22:00", "2020-12-31 22:00", "2021-01-04 22:00", "2021-06-30 22:00",
                            "2021-07-01 22:00"]).tz_localize("America/Sao_Paulo")
    q = rebalance_mask(idx, "Q").to_numpy()
    s = rebalance_bars(idx, "S").to_numpy()
    a = rebalance_bars(idx, "A").to_numpy()
    assert list(q) == [True, False, True, True, True]
    assert list(s) == [True, False, True, False, True] and list(a) == [True, False, True, False, False]
    assert not (s & ~q).any() and not (a & ~s).any()                # S / A boundaries are a subset of Q's


def test_frequent_band_warning():
    assert bands.drift_band_warnings(30, 61) == []                  # 30 of 60 decision bars: not more than half
    w = bands.drift_band_warnings(31, 61)
    assert w[0]["code"] == "drift_band_frequent" and "31 of 60" in w[0]["message"] and "50%" in w[0]["message"]
