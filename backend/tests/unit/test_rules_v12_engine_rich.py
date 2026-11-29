"""V12 final audit H1 - the proof gap that hid the ``after`` name collision in ``run_engine_delayed``: the earlier differential worlds
never exercised corporate actions inside the delayed engine. Here, on worlds with EVERY ``run_engine`` feature
(``tests.engine_worlds_v12.rich_world``: splits + cash in lieu, stock dividends, dividends with payment plans, delistings / mergers,
bond maturities, futures with rolls / FX / after-close settlement, quotes, shorts, leverage, margin, bands, threshold, schedule, ADV cap,
both side rules and timings, whole and fractional shares):

1. ``run_engine_delayed`` with delay 1 - without the flag argument AND with an all-False flag array - is ``run_engine`` bit for bit;
2. delay 2..6 (and the rules_v12 after-close flags): no crash, the accounting identity bar by bar, truncation invariance;
3. the auditor's DB-free reproduction (``lieu_crash``) as a regression test."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest.engine import EngineInputs, EngineSettings, run_engine
from lmf_quant.backtest.engine_delay import run_engine_delayed
from tests.engine_worlds_v12 import rich_world, truncated
from tests.unit.test_rules_v11_engine import assert_results_identical

pytestmark = pytest.mark.strategy_research

N_DIFF, N_PROP = 500, 300


def _identity(r, st):
    ts = r.timeseries
    eq = np.r_[st.initial_capital, ts["equity"].to_numpy()]
    rhs = (r.asset_pnl.sum(axis=1).to_numpy() + ts["interest"].to_numpy() + ts["financing"].to_numpy()
           + ts["borrow_fee"].to_numpy() - ts["trading_costs"].to_numpy())
    np.testing.assert_allclose(np.diff(eq), rhs, rtol=0, atol=1e-6 * max(1.0, float(np.nanmax(np.abs(eq)))))


def test_delay_1_is_run_engine_bit_for_bit_on_worlds_with_every_feature():
    seen = {"cash_in_lieu": 0, "stock_dividend": 0, "income_settled": 0, "redemption": 0, "roll": 0, "halt": 0, "capped": 0,
            "orders": 0}
    for seed in range(N_DIFF):
        inp, st, _ = rich_world(seed)
        a = run_engine(inp, st)
        for b in (run_engine_delayed(inp, st, 1),
                  run_engine_delayed(inp, st, 1, redeem_after_close=np.zeros(len(inp.symbols), dtype=bool))):
            assert_results_identical(b, a)
            assert repr(b.liquidity) == repr(a.liquidity) and b.side_undefined == a.side_undefined     # repr: NaN == NaN
        ev = a.events["type"].value_counts().to_dict()
        for k in ("cash_in_lieu", "stock_dividend", "income_settled", "redemption"):
            seen[k] += int(ev.get(k, 0))
        seen["roll"] += int(a.orders["side"].astype(str).str.contains("roll").sum())
        seen["halt"] += any("Trading stopped" in w for w in a.warnings)
        seen["capped"] += sum(1 for x in a.liquidity if x["capped"])
        seen["orders"] += len(a.orders)
    print(f"\nRICH DIFFERENTIAL delay=1 (no flag / all-False flag) == run_engine: {N_DIFF} worlds, {seen}")
    assert min(seen.values()) > 0 and seen["cash_in_lieu"] >= 100, seen


@pytest.mark.parametrize("chunk", range(3))
def test_delays_and_after_close_flags_on_rich_worlds_never_crash_and_keep_the_identity(chunk):
    for seed in range(chunk * (N_PROP // 3), (chunk + 1) * (N_PROP // 3)):
        inp, st, after = rich_world(seed)
        for k in (1, 2, 3, 4, 5, 6):
            flags = after if k % 2 or seed % 2 else None
            r = run_engine_delayed(inp, st, k, redeem_after_close=flags)
            _identity(r, st)
            if flags is not None:
                for j in np.flatnonzero(flags):
                    assert (r.quantities.iloc[int(inp.redemption[j]):, j] == 0).all(), (seed, k)


@pytest.mark.parametrize("chunk", range(3))
def test_truncation_invariance_on_rich_worlds(chunk):
    for seed in range(chunk * 60, (chunk + 1) * 60):
        inp, st, after = rich_world(seed)
        T = len(inp.index)
        n = int(np.random.default_rng(seed).integers(T // 2, T - 1))
        for k in (1, 2, 4, 6):
            full = run_engine_delayed(inp, st, k, redeem_after_close=after)
            cut = run_engine_delayed(truncated(inp, n), st, k, redeem_after_close=after)
            pd.testing.assert_frame_equal(full.timeseries.iloc[:n], cut.timeseries.iloc[:n], check_exact=True)
            pd.testing.assert_frame_equal(full.quantities.iloc[:n], cut.quantities.iloc[:n], check_exact=True)
            fo = full.orders[full.orders["exec_ts"] <= inp.index[n - 1]].reset_index(drop=True)
            pd.testing.assert_frame_equal(fo, cut.orders.reset_index(drop=True), check_exact=True)


def test_the_auditor_lieu_crash_reproduction():
    """FINAL AUDIT H1 (w/lieu_crash.py): two assets, whole shares, a 1.5 cash-in-lieu event on bar 6. ``run_engine`` and every
    delayed variant (delay 1, delay 2, all-False flags, a flag on the other asset) run and agree where they must."""
    T, N = 12, 2
    idx = pd.date_range("2024-01-01", periods=T, freq="B", tz="UTC")
    px = np.full((T, N), 10.0)
    px[:, 1] = 20.0
    px[6:, 0] = 10.0 / 1.5
    W = np.full((T, N), 0.5)
    lieu = np.full((T, N), np.nan)
    lieu[6, 0] = 1.5

    def inp(red=None):
        return EngineInputs(idx, ["A", "B"], px.copy(), px.copy(), W.copy(), np.zeros(T), None, cash_in_lieu=lieu, redemption=red)

    s = EngineSettings(initial_capital=1025.0, commission=0.0, slippage=0.0, fractional_shares=False)   # 51 shares -> 76.5
    r0 = run_engine(inp(), s)
    assert (r0.events["type"] == "cash_in_lieu").sum() == 1
    assert_results_identical(run_engine_delayed(inp(), s, 1), r0)
    assert_results_identical(run_engine_delayed(inp(), s, 1, redeem_after_close=np.zeros(N, bool)), r0)
    r2 = run_engine_delayed(inp(), s, 2)
    assert (r2.events["type"] == "cash_in_lieu").sum() == 1
    rf = run_engine_delayed(inp(np.array([-1, 10])), s, 1, redeem_after_close=np.array([False, True]))
    assert (rf.events["type"] == "cash_in_lieu").sum() == 1 and (rf.quantities["B"].iloc[10:] == 0).all()
