"""B4.2c - rules_v11 in the engine and the paper broker.

1. DIFFERENTIAL PROOF (hard constraint): the rules_v0..v10 path of the current engine / broker (default ``slippage_side``, no ADV)
   is bit-identical to the code of main @ b6f9b1f (``tests/engine_b6f9b1f.py``, ``tests/broker_b6f9b1f.py``: ``git show`` copies,
   pinned by sha256 - never edit them) on random worlds that combine every feature AND contain favourable-side fills.
2. ``sized_side_v1``: hand-computed world; property over random worlds: (fill - ref) x signed quantity >= 0 for every order (it
   fails under rules_v10 on the same worlds); rules_v11 = rules_v10 bit for bit on worlds without a favourable fill, and up to the
   first one otherwise; the same for bid / ask quotes; engine = paper under rules_v11.
3. ``adv_participation_v1`` in the engine: hand-computed cap (fractional and whole shares), forced liquidation not capped, the
   remainder dropped, measurement without a cap changes nothing, every non-forced order <= cap x ADV(decision), accounting identity.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest.engine import SLIPPAGE_SIDE_V1, EngineInputs, EngineSettings, run_engine
from lmf_quant.core.enums import ExecutionTiming
from lmf_quant.paper import broker as cur_broker
from tests import broker_b6f9b1f as old_broker
from tests import engine_b6f9b1f as old_engine

pytestmark = pytest.mark.strategy_research

TESTS = Path(__file__).resolve().parents[1]
FROZEN_SHA256 = {   # sha256 of `git show b6f9b1f:backend/src/lmf_quant/{backtest/engine.py,paper/broker.py}`
    "engine_b6f9b1f.py": "232767c045cbcce9804b59be4a689e5f52d64d1213190f33fb734778f3ca7560",
    "broker_b6f9b1f.py": "0df6c2b736370cf0580056e7b4bf65b528d0b1c79114fa1a9adba2dfb4272a99",
}
N_ENGINE_WORLDS = 400
N_BROKER_WORLDS = 200


def test_the_frozen_b6f9b1f_copies_are_byte_identical_to_the_commit():
    for name, sha in FROZEN_SHA256.items():
        text = (TESTS / name).read_bytes().replace(b"\r\n", b"\n")      # a CRLF checkout (core.autocrlf) is the same blob
        assert hashlib.sha256(text).hexdigest() == sha, f"{name} was edited: it must stay the b6f9b1f code"


# --- random engine worlds ----------------------------------------------------------------------------------------------------------


def world(seed: int, mod=None):
    """Inputs / settings kwargs for one random world; ``mod`` = the engine module whose classes build them."""
    mod = mod or old_engine
    rng = np.random.default_rng(seed)
    T, N = int(rng.integers(30, 110)), int(rng.integers(1, 5))
    idx = pd.bdate_range("2023-01-02", periods=T, tz="UTC")
    close = rng.uniform(5, 200, N) * np.exp(np.cumsum(rng.normal(0, rng.uniform(0.005, 0.04), (T, N)), axis=0))
    open_ = close * np.exp(rng.normal(0, 0.006, (T, N)))
    miss = rng.random((T, N)) < 0.04
    miss[0] = False
    close[miss] = np.nan
    open_[miss] = np.nan
    lev = float(rng.choice([1.0, 1.0, 1.5, 2.0]))
    W = np.zeros((T, N))
    step = int(rng.integers(1, 8))
    base = rng.dirichlet(np.ones(N)) * rng.uniform(0.5, 1.0)
    for t in range(0, T, step):
        if lev > 1 and rng.random() < 0.4:
            base = rng.uniform(-0.7, 0.9, N)
        elif rng.random() < 0.6:                      # tiny moves next to the target: favourable-side fills under v10
            base = base * (1 + rng.normal(0, 0.004, N))
        else:
            base = rng.dirichlet(np.ones(N)) * rng.uniform(0.5, 1.0)
        W[t:] = base
    kw = {}
    if rng.random() < 0.35:                           # executable quotes on the last symbol
        bid, ask = np.full((T, N), np.nan), np.full((T, N), np.nan)
        spread = rng.uniform(0.0005, 0.01)
        bid[:, -1], ask[:, -1] = open_[:, -1] * (1 - spread), open_[:, -1] * (1 + spread)
        bid[rng.random(T) < 0.1, -1] = np.nan
        kw.update(bid=bid, ask=ask)
    if rng.random() < 0.3:
        inc = np.zeros((T, N))
        inc[rng.integers(1, T), 0] = rng.uniform(0.1, 2.0)
        kw["income"] = inc
    if rng.random() < 0.25 and N > 1:
        red = np.full(N, -1)
        red[0] = int(rng.integers(T // 2, T))
        kw["redemption"] = red
    if rng.random() < 0.4:
        kw["share_scale"] = np.where(np.arange(T)[:, None] < T // 2, rng.uniform(0.5, 2.0, N), 1.0) * np.ones((T, N))
    if rng.random() < 0.2 and "redemption" not in kw:   # a future in another currency on the first symbol
        mult = np.ones(N)
        mult[0] = float(rng.choice([5.0, 10.0, 50.0]))
        marg = np.zeros(N, dtype=bool)
        marg[0] = True
        fx = np.ones((T, N))
        fx[:, 0] = 5.0 * np.exp(np.cumsum(rng.normal(0, 0.003, T)))
        kw.update(multiplier=mult, margined=marg, fx_close=fx, fx_exec=fx)
    if rng.random() < 0.3:
        kw["rebalance_bars"] = rng.random(T) < 0.1
    rf = np.r_[0.0, np.full(T - 1, rng.uniform(0, 0.0005))]
    inp = mod.EngineInputs(idx, [f"S{j}" for j in range(N)], open_, close, W, rf, kw.pop("rebalance_bars", None),
                           financing_per_bar=rf + 0.0001, borrow_per_bar=np.r_[0.0, np.full(T - 1, 0.0001)], **kw)
    st = dict(initial_capital=float(rng.choice([10_000.0, 100_000.0, 1_000_000.0])),
              commission=float(rng.choice([0.0, 0.0005, 0.002])),
              slippage=float(rng.choice([0.0, 0.0005, 0.002, 0.01, 0.03])), fixed_fee=float(rng.choice([0.0, 1.0, 5.0])),
              execution=ExecutionTiming.NEXT_OPEN if rng.random() < 0.7 else ExecutionTiming.NEXT_CLOSE,
              fractional_shares=bool(rng.random() < 0.5), max_leverage=lev,
              rebalance_threshold=None if rng.random() < 0.6 else 0.02, interest_on_cash=bool(rng.random() < 0.7),
              full_rebalance_on_change=bool(rng.random() < 0.8), short_rebate=float(rng.choice([0.0, 0.5])),
              maintenance_margin=0.3 if rng.random() < 0.15 else None,
              drift_band=0.1 if rng.random() < 0.15 else None)
    return inp, st


def _favourable(orders: pd.DataFrame) -> pd.Series:
    """(fill - ref) x signed quantity < 0: filled on the favourable side of the reference (rolls carry ref = fill)."""
    sign = orders["side"].astype(str).str.startswith("buy").map({True: 1.0, False: -1.0})
    return (orders["fill_price"] - orders["ref_price"]) * sign * orders["quantity"] < 0


def _flipped(orders: pd.DataFrame, inp, st) -> pd.Series:
    """The order's executed side differs from the side its slippage / quote was taken for: a favourable fill (fill above the
    reference on a sell, below on a buy) or, with zero slippage, a reference that is not the executed side's (a sell at the ASK, a
    buy at the BID, a quoted buy at the open...)."""
    exec_px = inp.open if st.execution == ExecutionTiming.NEXT_OPEN else inp.close
    out = []
    for _, o in orders.iterrows():
        sign = 1.0 if str(o["side"]).startswith("buy") else -1.0
        if "roll" in str(o["side"]):
            out.append(False)
            continue
        if o["fill_price"] != o["ref_price"]:
            out.append((1.0 if o["fill_price"] > o["ref_price"] else -1.0) != sign)
            continue
        i, j = inp.index.get_loc(o["exec_ts"]), inp.symbols.index(o["symbol"])
        quote = None
        if inp.ask is not None:
            quote = inp.ask[i, j] if sign > 0 else inp.bid[i, j]
        expected = quote if quote is not None and np.isfinite(quote) and quote > 0 else exec_px[i, j]
        out.append(bool(o["ref_price"] != expected))
    return pd.Series(out, index=orders.index, dtype=bool)


def assert_results_identical(a, b):
    for name in ("timeseries", "quantities", "weights", "orders", "trades", "events", "asset_pnl"):
        pd.testing.assert_frame_equal(getattr(a, name), getattr(b, name), check_exact=True, obj=name)
    assert a.warnings == b.warnings and a.receivables == b.receivables and a.band_rebalances == b.band_rebalances


def _old(seed):
    inp, st = world(seed, old_engine)
    return inp, old_engine.EngineSettings(**st)


def _cur(seed, **settings):
    inp, st = world(seed, None)
    inp = EngineInputs(**inp.__dict__)
    return inp, EngineSettings(**{**st, **settings})


def test_rules_v10_engine_path_is_bit_identical_to_b6f9b1f_on_random_worlds():
    flips = worlds_with_flips = 0
    for seed in range(N_ENGINE_WORLDS):
        inp_old, st_old = _old(seed)
        old = old_engine.run_engine(inp_old, st_old)
        cur = run_engine(*_cur(seed))                      # defaults = the rules_v0..v10 path (reference_v0, no ADV)
        assert_results_identical(cur, old)
        assert cur.liquidity == [] and cur.side_undefined == []
        f = int(_flipped(old.orders, inp_old, st_old).sum())
        flips += f
        worlds_with_flips += f > 0
    # the worlds exercise the defect the v10 path keeps (state N in the hand-back)
    print(f"\nDIFFERENTIAL engine: {N_ENGINE_WORLDS} worlds bit-identical; {worlds_with_flips} with favourable fills, {flips} such orders")
    assert worlds_with_flips >= 20 and flips >= 50, (worlds_with_flips, flips)


def test_measuring_participation_without_a_cap_changes_nothing():
    for seed in range(60):
        inp, st = _cur(seed, slippage_side=SLIPPAGE_SIDE_V1)
        plain = run_engine(inp, st)
        T, N = inp.close.shape
        adv = np.random.default_rng(seed).uniform(1e3, 1e6, (T, N))
        measured = run_engine(EngineInputs(**{**inp.__dict__, "adv": adv}), st)
        assert_results_identical(measured, plain)
        assert len(measured.liquidity) >= len(plain.orders[~plain.orders["side"].str.contains("roll")])


# --- sized_side_v1 ------------------------------------------------------------------------------------------------------------------


def _hand_world(slippage=0.01, quotes=False):
    idx = pd.bdate_range("2024-01-01", periods=4, tz="UTC")
    px = np.full((4, 1), 100.0)
    W = np.array([[0.5], [0.4999], [0.4999], [0.4999]])
    kw = {}
    if quotes:
        kw = {"bid": np.full((4, 1), 99.5), "ask": np.full((4, 1), 100.5)}
    inp = EngineInputs(idx, ["X"], px.copy(), px.copy(), W, None, None, **kw)
    base = dict(initial_capital=10_000.0, commission=0.0, slippage=slippage, fractional_shares=True,
                full_rebalance_on_change=False)
    return inp, EngineSettings(**base), EngineSettings(**base, slippage_side=SLIPPAGE_SIDE_V1)


def test_hand_world_flipped_order_is_filled_favourably_under_v10_and_not_sent_under_v11():
    s = 0.01
    inp, v10, v11 = _hand_world(s)
    # bar 1: buy target 5000 at fill 100 x 1.01 = 101 -> q1 = 5000/101; cash 5000; equity at the close 5000 + q1 x 100
    q1 = 5000.0 / 101.0
    eq1 = 5000.0 + q1 * 100.0
    # bar 1 decision: target 0.4999 x eq1 = 4974.30 vs the position at the reference q1 x 100 = 4950.50 -> side = buy; the fill is
    # 101 and the quantity sized there is 4974.30 / 101 - q1 < 0: a SELL at 101, above the reference 100
    tv = 0.4999 * eq1
    assert tv - q1 * 100.0 > 0 and tv / 101.0 - q1 < 0
    dq = tv / 101.0 - q1
    r10, r11 = run_engine(inp, v10), run_engine(inp, v11)
    o10 = r10.orders
    assert list(o10["side"]) == ["buy", "sell"] and o10["fill_price"].iloc[1] == pytest.approx(101.0)
    assert o10["ref_price"].iloc[1] == 100.0 and o10["quantity"].iloc[1] == pytest.approx(-dq, rel=1e-12)
    # v10: equity GAINS |dq| x 100 x s (sold at 101 a share worth 100) while the record says it was paid
    assert r10.timeseries["equity"].iloc[2] == pytest.approx(eq1 + (-dq) * 101.0 - (-dq) * 100.0, rel=1e-13)
    assert r10.timeseries["trading_costs"].iloc[2] == pytest.approx(dq * (101.0 - 100.0), rel=1e-12) and dq < 0
    assert o10["slippage_cost"].iloc[1] == pytest.approx(-dq * 100.0 * s, rel=1e-12)
    # v11: not sent; the book is the bar-1 book, no cost
    assert list(r11.orders["side"]) == ["buy"] and r11.side_undefined == [(0, 2)]
    assert r11.timeseries["equity"].iloc[2] == pytest.approx(eq1, rel=1e-14)
    assert r11.timeseries["trading_costs"].iloc[2] == 0.0
    # up to the flip the two are the same bits
    pd.testing.assert_frame_equal(r10.timeseries.iloc[:2], r11.timeseries.iloc[:2], check_exact=True)


def test_hand_world_with_quotes_never_sells_at_the_ask_under_v11():
    inp, v10, v11 = _hand_world(0.002, quotes=True)
    r10, r11 = run_engine(inp, v10), run_engine(inp, v11)
    o10 = r10.orders
    # bar 1 buy at the ask 100.5 x 1.002; bar 2: side buy (target above the position at the open) -> the ask again, and the
    # quantity sized there is negative: rules_v10 SELLS at the ask (x 1.002), above the bid where a sell executes
    assert list(o10["side"]) == ["buy", "sell"] and o10["ref_price"].iloc[1] == 100.5
    assert o10["fill_price"].iloc[1] == pytest.approx(100.5 * 1.002)
    assert list(r11.orders["side"]) == ["buy"] and len(r11.side_undefined) == 1
    sells = r11.orders[r11.orders["side"] == "sell"]
    assert (sells["ref_price"] == 99.5).all() if len(sells) else True


def test_property_no_order_is_filled_on_the_favourable_side_under_v11():
    favourable_v10 = 0
    for seed in range(N_ENGINE_WORLDS):
        inp, st = _cur(seed, slippage_side=SLIPPAGE_SIDE_V1)
        r = run_engine(inp, st)
        o = r.orders[~r.orders["side"].astype(str).str.contains("roll")]
        if len(o):
            sign = o["side"].str.startswith("buy").map({True: 1.0, False: -1.0})
            assert ((o["fill_price"] - o["ref_price"]) * sign * o["quantity"] >= 0).all(), seed
            # buys at the ask (when quoted) / sells at the bid: the reference is never the other side's quote
            if inp.ask is not None:
                for _, row in o.iterrows():
                    i = inp.index.get_loc(row["exec_ts"])
                    j = inp.symbols.index(row["symbol"])
                    q = inp.ask[i, j] if row["side"] == "buy" else inp.bid[i, j]
                    if np.isfinite(q) and q > 0:
                        assert row["ref_price"] == q, (seed, row)
            # the recorded slippage IS the effective one
            mult = inp.multiplier if inp.multiplier is not None else np.ones(len(inp.symbols))
            m = o["symbol"].map(lambda s_: mult[inp.symbols.index(s_)])
            eff = sign * o["quantity"] * (o["fill_price"] - o["ref_price"]) * m
            np.testing.assert_allclose(eff.to_numpy(), o["slippage_cost"].to_numpy(), rtol=1e-12, atol=1e-9)
        inp10, st10 = _cur(seed)
        favourable_v10 += int(_flipped(run_engine(inp10, st10).orders, inp10, st10).sum())
    assert favourable_v10 >= 50          # the same worlds break the property under rules_v10


def test_v11_equals_v10_without_a_flip_and_up_to_the_first_flip():
    same = differ = 0
    for seed in range(N_ENGINE_WORLDS):
        inp10, st10 = _cur(seed)
        r10 = run_engine(inp10, st10)
        r11 = run_engine(*_cur(seed, slippage_side=SLIPPAGE_SIDE_V1))
        fav = _flipped(r10.orders, inp10, st10)
        if not fav.any():
            assert_results_identical(r11, r10)
            same += 1
            continue
        differ += 1
        first = r10.orders.loc[fav, "exec_ts"].min()
        k = r10.timeseries.index.get_loc(first)
        pd.testing.assert_frame_equal(r11.timeseries.iloc[:k], r10.timeseries.iloc[:k], check_exact=True)
        # the flip of bar k is not sent (an earlier entry is a flipped BUY that rules_v10 then cut to zero for cash: no order
        # either way, the identical timeseries above prove it)
        assert any(i == k for _, i in r11.side_undefined)
    assert same >= 50 and differ >= 20, (same, differ)


def test_accounting_identity_holds_under_v11_with_a_cap():
    for seed in range(120):
        inp, st = _cur(seed, slippage_side=SLIPPAGE_SIDE_V1, max_participation=0.05)
        T, N = inp.close.shape
        adv = np.random.default_rng(seed + 7).uniform(1e2, 1e6, (T, N))
        r = run_engine(EngineInputs(**{**inp.__dict__, "adv": adv}), st)
        ts = r.timeseries
        d_eq = ts["equity"].diff().iloc[1:]
        rhs = (r.asset_pnl.sum(axis=1) + ts["interest"] + ts["financing"] + ts["borrow_fee"] - ts["trading_costs"]).iloc[1:]
        np.testing.assert_allclose(d_eq.to_numpy(), rhs.to_numpy(), rtol=0, atol=1e-6 * st.initial_capital)


# --- participation cap ----------------------------------------------------------------------------------------------------------------


def _cap_world(adv_value, fractional=True, scale=None, W=None, slippage=0.0):
    idx = pd.bdate_range("2024-01-01", periods=5, tz="UTC")
    px = np.full((5, 1), 50.0)
    W = np.array([[0.8], [0.8], [0.8], [0.8], [0.8]]) if W is None else W
    adv = np.full((5, 1), float(adv_value))
    kw = {"share_scale": scale} if scale is not None else {}
    inp = EngineInputs(idx, ["X"], px.copy(), px.copy(), W, None, None, adv=adv, **kw)
    return inp, dict(initial_capital=100_000.0, commission=0.0, slippage=slippage, fractional_shares=fractional,
                     slippage_side=SLIPPAGE_SIDE_V1)


def test_cap_hand_world_fractional():
    # target 80 000 at 50 = 1 600 shares; ADV 200 000 x 10% = 20 000 -> 400 shares; the rest is dropped (the target did not change,
    # so nothing is ordered on the next bars: the remainder is not carried over)
    inp, st = _cap_world(200_000.0)
    r = run_engine(inp, EngineSettings(**st, max_participation=0.1))
    assert list(r.orders["quantity"]) == [pytest.approx(400.0)]
    rec = r.liquidity[0]
    assert rec["capped"] and rec["intended_qty"] == pytest.approx(1600.0) and rec["capped_qty"] == pytest.approx(400.0)
    assert rec["executed_qty"] == pytest.approx(400.0) and rec["decided"] == 0 and rec["i"] == 1 and rec["adv"] == 200_000.0
    assert r.quantities["X"].iloc[-1] == pytest.approx(400.0)
    free = run_engine(inp, EngineSettings(**st))                     # measured, not capped
    assert list(free.orders["quantity"]) == [pytest.approx(1600.0)] and not free.liquidity[0]["capped"]


def test_cap_uses_the_adv_known_at_the_decision_not_the_execution_bar():
    # decided at bar 0 (ADV 200 000 -> cap 20 000 = 400 shares); the execution bar's ADV is huge and must not be read
    inp, st = _cap_world(200_000.0)
    adv = inp.adv.copy()
    adv[1:, 0] = 1e12
    r = run_engine(EngineInputs(**{**inp.__dict__, "adv": adv}), EngineSettings(**st, max_participation=0.1))
    assert list(r.orders["quantity"]) == [pytest.approx(400.0)] and r.liquidity[0]["adv"] == 200_000.0


def test_paper_settings_follow_the_account_rules():
    from lmf_quant.backtest.config import BacktestConfig
    from lmf_quant.services.paper import settings_of

    cfg = BacktestConfig.model_validate({"assets": ["X"], "strategy": "BUY_AND_HOLD", "start_date": "2024-01-02",
                                         "end_date": "2024-06-28", "initial_capital": 1000, "commission": 0.0, "slippage": 0.001,
                                         "price_adjustment": "cash_income"})
    assert settings_of(cfg, "rules_v11").slippage_side == cur_broker.SIZED_SIDE_V1
    for rules in ("rules_v10", "rules_v7", "rules_v0", None):
        assert settings_of(cfg, rules).slippage_side == "reference_v0", rules


def test_cap_hand_world_whole_shares_truncates_as_traded():
    # traded price = 50 / 2 = 25 (share_scale 2); 10% of ADV 1 010 = 101 -> 4.04 shares as traded -> 4 -> 2 adjusted units
    inp, st = _cap_world(1_010.0, fractional=False, scale=np.full((5, 1), 2.0))
    r = run_engine(inp, EngineSettings(**st, max_participation=0.1))
    assert list(r.orders["quantity"]) == [pytest.approx(2.0)]
    assert r.orders["quantity"].iloc[0] * 50.0 <= 0.1 * 1_010.0


def test_cap_to_zero_drops_the_order_and_a_target_change_re_targets():
    W = np.array([[0.8], [0.8], [0.6], [0.6], [0.6]])
    inp, st = _cap_world(0.0, W=W)
    r = run_engine(inp, EngineSettings(**st, max_participation=0.5))
    assert r.orders.empty and [x["capped"] for x in r.liquidity] == [True, True]      # bar 1, and again after the change
    assert all(x["executed_qty"] == 0.0 and x["capped_qty"] == 0.0 for x in r.liquidity)
    assert [x["decided"] for x in r.liquidity] == [0, 2]


def test_forced_liquidation_is_not_capped():
    # bar 0 decides 2x leverage (ADV huge: not capped); the price falls to 1 at bar 3 -> ruin -> forced sale at bar 4, decided at a
    # bar whose ADV (1.0) would cap it to 0.5 of notional if forced orders were capped
    idx = pd.bdate_range("2024-01-01", periods=6, tz="UTC")
    px = np.array([[50.0], [50.0], [50.0], [1.0], [1.0], [1.0]])
    W = np.full((6, 1), 2.0)
    adv = np.array([[1e12], [1e12], [1e12], [1.0], [1.0], [1.0]])
    inp = EngineInputs(idx, ["X"], px.copy(), px.copy(), W, None, None, adv=adv)
    r = run_engine(inp, EngineSettings(initial_capital=10_000.0, commission=0.0, slippage=0.0, fractional_shares=True,
                                       max_leverage=2.0, slippage_side=SLIPPAGE_SIDE_V1, max_participation=0.5))
    assert not r.liquidity[0]["capped"] and r.liquidity[0]["executed_qty"] == pytest.approx(400.0)
    forced = [x for x in r.liquidity if x["forced"]]
    assert forced and all(not x["capped"] and x["executed_qty"] == pytest.approx(x["intended_qty"]) for x in forced)
    assert r.quantities["X"].iloc[-1] == 0.0


def test_property_every_capped_order_is_within_the_cap_of_its_decision():
    bound = 0
    for seed in range(N_ENGINE_WORLDS // 2):
        inp, st = _cur(seed, slippage_side=SLIPPAGE_SIDE_V1, max_participation=0.02)
        T, N = inp.close.shape
        rng = np.random.default_rng(seed + 11)
        adv = rng.uniform(1e2, 5e6, (T, N))
        adv[rng.random((T, N)) < 0.1] = np.nan                          # unknown at some decisions: not capped
        r = run_engine(EngineInputs(**{**inp.__dict__, "adv": adv}), st)
        for x in r.liquidity:
            notional = x["executed_qty"] * x["fill"] * x["mult"]
            if not x["forced"] and np.isfinite(x["adv"]):
                assert notional <= 0.02 * x["adv"] * (1 + 1e-9) + 1e-6, (seed, x)
                assert x["executed_qty"] <= x["intended_qty"] + 1e-12
            bound += x["capped"]
            assert x["decided"] < x["i"]                                   # T+1: decided strictly before the fill
    assert bound >= 100


# --- paper broker -----------------------------------------------------------------------------------------------------------------------


def broker_world(seed):
    rng = np.random.default_rng(seed)
    T, N = int(rng.integers(30, 90)), int(rng.integers(1, 4))
    idx = pd.bdate_range("2024-01-01", periods=T, tz="UTC")
    close = rng.uniform(5, 100, N) * np.exp(np.cumsum(rng.normal(0, 0.02, (T, N)), axis=0))
    open_ = close * np.exp(rng.normal(0, 0.005, (T, N)))
    split = np.ones((T, N))
    if rng.random() < 0.3:
        split[T // 2, 0] = 2.0
        close[T // 2:, 0] /= 2.0
        open_[T // 2:, 0] /= 2.0
    div = np.zeros((T, N))
    if rng.random() < 0.3:
        div[rng.integers(1, T), -1] = rng.uniform(0.1, 1.0)
    W = np.zeros((T, N))
    base = rng.dirichlet(np.ones(N)) * rng.uniform(0.5, 1.0)
    for t in range(0, T, int(rng.integers(1, 6))):
        base = base * (1 + rng.normal(0, 0.004, N)) if rng.random() < 0.6 else rng.dirichlet(np.ones(N)) * rng.uniform(0.5, 1)
        W[t:] = base
    quotes = rng.random() < 0.3
    s = dict(commission=float(rng.choice([0.0, 0.001])), slippage=float(rng.choice([0.0005, 0.002, 0.01, 0.03])),
             fixed_fee=float(rng.choice([0.0, 2.0])), execution="next_open" if rng.random() < 0.7 else "next_close",
             fractional_shares=bool(rng.random() < 0.5), rebalance_threshold=None if rng.random() < 0.6 else 0.03,
             interest_on_cash=bool(rng.random() < 0.7), full_rebalance_on_change=bool(rng.random() < 0.8),
             drift_band=0.1 if rng.random() < 0.15 else None)
    manual = [(int(rng.integers(2, T - 2)), int(rng.integers(0, N)), float(rng.choice([5, -3, 10])),
               float(rng.uniform(0.9, 1.1)), str(rng.choice(["DAY", "GTC"])))] if rng.random() < 0.3 else []
    return idx, open_, close, split, div, W, quotes, s, manual


def run_broker(mod, seed, **extra):
    idx, open_, close, split, div, W, quotes, s, manual = broker_world(seed)
    T, N = close.shape
    syms = [f"S{j}" for j in range(N)]
    st = mod.Settings(**s, **extra)
    state = mod.State(cash=50_000.0)
    log, equity = [], []
    for i, t in enumerate(idx):
        bars = {}
        for j, sym in enumerate(syms):
            b = {"open": open_[i, j], "high": max(open_[i, j], close[i, j]) * 1.01, "low": min(open_[i, j], close[i, j]) * 0.99,
                 "close": close[i, j], "dividend": div[i, j], "split": split[i, j]}
            if quotes and j == N - 1:
                b.update(bid=open_[i, j] * 0.996, ask=open_[i, j] * 1.004)
            bars[sym] = b
        log += mod.process_bar(state, t.isoformat(), bars, st, rf=0.0002)
        equity.append(state.equity())
        log += mod.decide(state, t.isoformat(), dict(zip(syms, W[i], strict=True)), False, st)
        for (mi, mj, q, lim, tif) in manual:
            if mi == i and (q > 0 or state.qty.get(syms[mj], 0.0) + q >= 0):
                o, ev = mod.new_order(state, t.isoformat(), syms[mj], "manual", quantity=q, limit=close[i, mj] * lim, tif=tif)
                state.pending.append(o)
                log.append(ev)
    return log, state, equity


def test_rules_v10_broker_path_is_bit_identical_to_b6f9b1f_on_random_worlds():
    flips = 0
    for seed in range(N_BROKER_WORLDS):
        log_old, st_old, eq_old = run_broker(old_broker, seed)
        log_cur, st_cur, eq_cur = run_broker(cur_broker, seed)          # default slippage_side = reference_v0
        assert log_cur == log_old and st_cur.to_dict() == st_old.to_dict() and eq_cur == eq_old, seed
        fills = [e for e in log_old if e["type"] == "fill" and e["source"] == "strategy"]
        flips += sum(1 for f in fills if (f["fill_price"] - f["ref_price"]) * (1 if f["side"] == "buy" else -1) < 0)
    print(f"\nDIFFERENTIAL broker: {N_BROKER_WORLDS} worlds bit-identical (events, state, equity); {flips} favourable fills")
    assert flips >= 30, flips


def test_broker_v11_sends_no_favourable_target_order_and_logs_the_drop():
    dropped = 0
    for seed in range(N_BROKER_WORLDS):
        log, _, _ = run_broker(cur_broker, seed, slippage_side=cur_broker.SIZED_SIDE_V1)
        for f in (e for e in log if e["type"] == "fill" and e["source"] == "strategy"):
            assert (f["fill_price"] - f["ref_price"]) * (1 if f["side"] == "buy" else -1) >= 0, (seed, f)
        dropped += sum(1 for e in log if e["type"] == "order_done" and e.get("reason") == cur_broker.SIDE_UNDEFINED_REASON)
    assert dropped >= 30


@pytest.mark.parametrize("seed", range(40))
def test_paper_equals_engine_under_v11(seed):
    """test_paper_broker.test_paper_equals_engine's scenario family with a large slippage (flips present), both on rules_v11."""
    from tests.unit.test_paper_broker import scenario

    idx, t_open, t_close, t_div, split, a_open, a_close, a_div, after, W, rf = scenario(seed)
    rng = np.random.default_rng(seed)
    W = W * (1 + rng.normal(0, 0.003, W.shape))           # small moves next to the targets
    syms = ["A", "B", "C"]
    fractional = bool(seed % 2)
    s = cur_broker.Settings(commission=0.001, slippage=0.02, fixed_fee=2.0, execution="next_open", fractional_shares=fractional,
                            slippage_side=cur_broker.SIZED_SIDE_V1)
    eng = run_engine(
        EngineInputs(idx, syms, a_open, a_close, W, rf, None, income=a_div, share_scale=1.0 / after),
        EngineSettings(initial_capital=100_000.0, commission=s.commission, slippage=s.slippage, fixed_fee=s.fixed_fee,
                       execution=ExecutionTiming.NEXT_OPEN, fractional_shares=fractional, interest_on_cash=True,
                       slippage_side=SLIPPAGE_SIDE_V1))
    state = cur_broker.State(cash=100_000.0)
    equity, log = [], []
    for i, t in enumerate(idx):
        bars = {sym: {"open": t_open[i, j], "high": max(t_open[i, j], t_close[i, j]), "low": min(t_open[i, j], t_close[i, j]),
                      "close": t_close[i, j], "dividend": t_div[i, j], "split": split[i, j]} for j, sym in enumerate(syms)}
        log += cur_broker.process_bar(state, t.isoformat(), bars, s, rf=rf[i])
        equity.append(state.equity())
        log += cur_broker.decide(state, t.isoformat(), dict(zip(syms, W[i], strict=True)), False, s)
    assert np.allclose(equity, eng.timeseries["equity"].to_numpy(), rtol=1e-10, atol=1e-6)
    assert len([e for e in log if e["type"] == "fill"]) == len(eng.orders)
    dropped = sum(1 for e in log if e.get("reason") == cur_broker.SIDE_UNDEFINED_REASON)
    assert dropped == len(eng.side_undefined)
    assert math.isfinite(equity[-1])
