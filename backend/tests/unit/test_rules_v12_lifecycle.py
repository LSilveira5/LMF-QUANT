"""V12 - rules_v12 instrument lifecycle, DB-free: futures settled on the last trade date, bonds maturing without a bar, continuous
futures roll deadline from the exchange calendar; and the rules_v0..v11 paths kept verbatim.

1. DIFFERENTIAL PROOF (hard constraint): ``data.continuous.build_continuous`` without ``deadline`` (every rules version before v12)
   and the paper broker's v11 paths (``process_bar`` / ``decide`` of equity_v0 accounts, ``process_bar_multi`` / ``decide_multi`` with
   v11 instruments) are bit-identical to main @ 67f5ef5 (``tests/continuous_67f5ef5.py``, ``tests/broker_67f5ef5.py``: ``git show``
   copies pinned by sha256 - never edit them) on random worlds.
2. ``exchange_calendar_v1``: the deadline comes from the calendar; complete data -> the v11 roll schedule; at the data edge the
   rules_v11 builder rolls EARLY (and moves once more sessions are stored) while the rules_v12 one holds the contract and, with
   more data, rolls on the same session with every active bar before it identical; refusals.
3. ``next_bar_v1``: ``backtest.maturity.contractual_redemption``; the broker's v12 maturity branch (hand world).
4. paper = engine under rules_v12 (the engine fed with the arrays ``BacktestRunner._redemptions_v12`` builds): contracts NOT
   recorded as delisted settled at the start of their last-trade-date bar (exact and stale), with maintenance margin (refused for
   paper before rules_v12), bonds redeemed on the bar after a maturity without a bar at the contractual value."""

from __future__ import annotations

import hashlib
import json
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest.engine import EngineInputs, EngineSettings, run_engine
from lmf_quant.backtest.engine_delay import run_engine_delayed
from lmf_quant.backtest.maturity import RULE as MATURITY_RULE
from lmf_quant.backtest.maturity import contractual_redemption
from lmf_quant.data import continuous as cur_cont
from lmf_quant.data.calendars import expected_sessions
from lmf_quant.data.continuous import ChainContract, ContinuousBuildError, ContinuousFutureSpec, calendar_deadline
from lmf_quant.paper import broker as cur_broker
from lmf_quant.paper.broker import Instrument, Settings, State, decide_multi, process_bar_multi
from lmf_quant.services.paper import replay_book
from tests import broker_67f5ef5 as old_broker
from tests import continuous_67f5ef5 as old_cont
from tests.unit import test_paper_broker_multi_asset as p7

pytestmark = pytest.mark.strategy_research

TESTS = Path(__file__).resolve().parents[1]
FROZEN_SHA256 = {   # sha256 of `git show 67f5ef5:backend/src/lmf_quant/{paper/broker.py,data/continuous.py}`
    "broker_67f5ef5.py": "8037a2f3fc2f60e3914b0dc6002e162ac94b41d658e305500f6a4621b15b0ce9",
    "continuous_67f5ef5.py": "c332fdb2eb2f6f084163d680ed6c9450d5bebc888bb9d4a78d6ecabd1741e97d",
}


def test_the_frozen_67f5ef5_copies_are_byte_identical_to_the_commit():
    for name, sha in FROZEN_SHA256.items():
        text = (TESTS / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(text).hexdigest() == sha, f"{name} was edited: it must stay the 67f5ef5 code"


# --- continuous futures -------------------------------------------------------------------------------------------------------

CME = expected_sessions("CMES", date(2021, 1, 4), date(2025, 6, 30))[0]


def chain(seed: int, n: int = 4, start: date = date(2022, 3, 1), edge: date | None = None, gap_seed: bool = True):
    """Quarterly contracts on the CMES calendar (SYNTHETIC prices, volume and open interest); ``edge``: the stored bars stop there."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        dlv = (pd.Timestamp(start) + pd.DateOffset(months=3 * k)).date()
        ltd = CME[CME <= pd.Timestamp(dlv.replace(day=20) - timedelta(days=31), tz="UTC")][-1].date()
        idx = CME[(CME.date <= ltd) & (CME >= pd.Timestamp(ltd, tz="UTC") - pd.Timedelta(days=330))]
        if edge is not None:
            idx = idx[idx.date <= edge]
        if gap_seed and rng.random() < 0.3 and len(idx) > 40:          # a missing session inside the data
            idx = idx.delete(int(rng.integers(5, len(idx) - 30)))
        c = 70 + k + np.cumsum(rng.normal(0, 0.8, len(idx)))
        dtl = np.array([(ltd - d.date()).days for d in idx])
        bars = pd.DataFrame({"open": c - 0.1, "high": c + 0.5, "low": c - 0.5, "close": c, "volume": 1e4 + dtl * 10.0,
                             "open_interest": np.where(dtl > 90, 30000.0 + k, 50000.0 * np.minimum(1.0, dtl / 60.0))},
                            index=idx)
        fnd = (ltd - timedelta(days=int(rng.integers(2, 6)))) if rng.random() < 0.7 else None
        out.append(ChainContract(f"C{k}", ltd, fnd, bars))
    return out


def _spec(rng) -> ContinuousFutureSpec:
    return ContinuousFutureSpec(underlying="TCL", venue="XNYM", roll_rule=str(rng.choice(["calendar", "volume", "open_interest"])),
                                roll_days=int(rng.integers(0, 9)),
                                roll_reference=str(rng.choice(["last_trade_date", "first_notice_date"])),
                                price_adjustment=str(rng.choice(["back_adjusted", "ratio_adjusted", "unadjusted"])))


def _same(a, b):
    for f in ("active_bars", "signal_bars"):
        pd.testing.assert_frame_equal(getattr(a, f), getattr(b, f), check_exact=True)
    pd.testing.assert_series_equal(a.active, b.active, check_exact=True)
    assert a.rolls == b.rolls and a.method == b.method


def test_build_continuous_without_a_deadline_is_bit_identical_to_67f5ef5():
    ok = errors = 0
    for seed in range(300):
        rng = np.random.default_rng(seed)
        ch = chain(seed, n=int(rng.integers(2, 6)))
        spec = _spec(rng)
        until = None if rng.random() < 0.3 else ch[int(rng.integers(0, len(ch)))].last_trade_date + timedelta(
            days=int(rng.integers(-60, 60)))
        try:
            old = old_cont.build_continuous(ch, spec, until=until)
        except old_cont.ContinuousBuildError as exc:
            with pytest.raises(ContinuousBuildError) as got:
                cur_cont.build_continuous(ch, spec, until=until)
            assert str(got.value) == str(exc)
            errors += 1
            continue
        _same(cur_cont.build_continuous(ch, spec, until=until), old)
        ok += 1
    print(f"\nDIFFERENTIAL continuous: {ok} chains bit-identical, {errors} identical refusals")
    assert ok >= 100 and errors >= 10


def test_with_complete_data_the_calendar_deadline_gives_the_v11_roll_schedule():
    same = 0
    for seed in range(60):
        rng = np.random.default_rng(seed)
        ch = chain(seed, n=int(rng.integers(2, 5)), gap_seed=False)
        spec = _spec(rng)
        try:
            v11 = cur_cont.build_continuous(ch, spec)
        except ContinuousBuildError:
            continue
        v12 = cur_cont.build_continuous(ch, spec, deadline=calendar_deadline("CMES"))
        assert v12.rolls == v11.rolls and v12.active.equals(v11.active)
        assert v12.method["roll_deadline"] == "exchange_calendar_v1" and v12.method["roll_pending"] is None
        same += 1
    assert same >= 30


def test_at_the_data_edge_v11_rolls_early_and_moves_while_v12_holds_and_is_reproducible():
    spec = ContinuousFutureSpec(underlying="TCL", venue="XNYM", roll_rule="calendar", roll_days=5)
    full = chain(7, n=2, gap_seed=False)
    ltd0 = full[0].last_trade_date
    s0 = CME[CME.date <= ltd0]
    deadline = s0[-6].date()                                         # 5 sessions before the last trade date
    edge = s0[-8].date()                                             # stored data stop 2 sessions BEFORE the deadline
    cut = [ChainContract(c.code, c.last_trade_date, c.first_notice_date, c.bars[c.bars.index.date <= edge]) for c in full]
    # rules_v11: 5 sessions before the last STORED bar -> rolls at s0[-13], 7 sessions too early
    end = edge + timedelta(days=5)                                   # the run's end is after the last stored bar
    v11_edge = cur_cont.build_continuous(cut, spec, until=end)
    assert v11_edge.rolls and v11_edge.rolls[0]["date"] == s0[-13].date().isoformat()
    v11_full = cur_cont.build_continuous(full, spec, until=edge + timedelta(days=30))
    assert v11_full.rolls[0]["date"] == deadline.isoformat()        # the same configuration, more data: another schedule
    # rules_v12: no roll before the deadline; the series stays on C0 up to its last stored bar
    dl = calendar_deadline("CMES")
    v12_edge = cur_cont.build_continuous(cut, spec, until=end, deadline=dl)
    assert v12_edge.rolls == [] and set(v12_edge.active) == {"C0"}
    assert v12_edge.method["roll_pending"] == {"contract": "C0", "next": "C1", "roll_date": deadline.isoformat(),
                                               "last_stored_bar": edge.isoformat()}
    v12_full = cur_cont.build_continuous(full, spec, until=edge + timedelta(days=30), deadline=dl)
    assert v12_full.rolls[0]["date"] == deadline.isoformat()
    upto = v12_full.active.index.date <= edge
    assert v12_full.active[upto].equals(v12_edge.active)            # reproducible: every active bar up to the edge identical
    pd.testing.assert_frame_equal(v12_full.active_bars[upto], v12_edge.active_bars, check_exact=True)
    # rules_v11 on the same two data states: the contract held on (s0[-13], edge] differs
    held11 = v11_full.active[v11_full.active.index.date <= edge]
    assert not held11.equals(v11_edge.active)
    # three contracts cut at the same edge: rules_v11 FAILS (both deadlines are "5 stored sessions before the edge"), v12 holds
    cut3 = [ChainContract(c.code, c.last_trade_date, c.first_notice_date, c.bars[c.bars.index.date <= edge])
            for c in chain(7, n=3, gap_seed=False)]
    with pytest.raises(ContinuousBuildError, match="is not after the previous roll"):
        cur_cont.build_continuous(cut3, spec, until=end)
    v12_3 = cur_cont.build_continuous(cut3, spec, until=end, deadline=dl)
    assert v12_3.rolls == [] and v12_3.active.equals(v12_edge.active)


def test_the_calendar_deadline_refuses_what_it_cannot_know():
    spec = ContinuousFutureSpec(underlying="TCL", venue="XNYM", roll_rule="calendar", roll_days=5)
    ch = chain(3, n=2, gap_seed=False)
    with pytest.raises(ContinuousBuildError, match="no supported exchange calendar"):
        cur_cont.build_continuous(ch, spec, deadline=calendar_deadline(None))
    far = [ChainContract("F0", date(2031, 3, 20), None, ch[0].bars), ch[1]]
    with pytest.raises(ContinuousBuildError, match="outside the span"):
        calendar_deadline("CMES")(far[0], spec)
    # the deadline is a calendar session, whatever the stored bars say
    c = ch[0]
    s = CME[CME.date <= c.last_trade_date]
    assert calendar_deadline("CMES")(ChainContract(c.code, c.last_trade_date, None, c.bars.iloc[:3]), spec) == s[-6]


# --- bonds: the value due at maturity ------------------------------------------------------------------------------------------

def _terms(**kw):
    base = dict(instrument_type="BR_LTN", quote_basis="pu", indexer="PRE", face_value=1000.0, coupon_rate=None,
                coupon_frequency=0, day_count="BUS/252", pricing_supported=True, metadata_={})
    return SimpleNamespace(**{**base, **kw})


def test_contractual_redemption_only_where_the_terms_define_it():
    brl = SimpleNamespace(currency="BRL", metadata_={})
    assert MATURITY_RULE == "next_bar_v1"
    assert contractual_redemption(brl, _terms(), "BRL") == (1000.0, "face value")
    v, how = contractual_redemption(brl, _terms(instrument_type="BR_NTNF", coupon_rate=0.10, coupon_frequency=2), "BRL")
    assert v == pytest.approx(1000.0 + (1.1 ** 0.5 - 1) * 1000.0, rel=1e-15) and how == "face value + final coupon"
    v, _ = contractual_redemption(brl, _terms(coupon_rate=0.06, coupon_frequency=2, day_count="ACT/ACT"), "BRL")
    assert v == 1030.0
    for terms, cur, why in ((_terms(indexer="IPCA", quote_basis="percent_of_vna"), "BRL", "quoted as"),
                            (_terms(indexer="IPCA"), "BRL", "indexed to IPCA"),
                            (_terms(quote_basis="percent_of_face"), "BRL", "quoted as"),
                            (_terms(pricing_supported=False), "BRL", "synthetic"),
                            (_terms(instrument_type="SYNTHETIC_PRE"), "BRL", "synthetic"),
                            (_terms(face_value=None), "BRL", "no face value"),
                            (_terms(), "USD", "not in the portfolio currency")):
        v, how = contractual_redemption(brl, terms, cur)
        assert v is None and why in how, (terms, how)
    syn_asset = SimpleNamespace(currency="BRL", metadata_={"price_basis": "model", "model": {"synthetic": True}})
    assert contractual_redemption(syn_asset, _terms(), "BRL")[0] is None


def test_broker_v12_maturity_branch_hand_world():
    """A PU bond whose maturity (a Saturday) has no bar: redeemed at the start of Monday at the value due (1 000), the order decided
    on Friday for Monday cancelled; without a value due: ``redemption_missing`` as before; with its own bar on the maturity: that close."""
    idx = pd.bdate_range("2024-08-12", periods=6, tz="UTC")               # Mon 12 .. Mon 19 (no 17 / 18)
    maturity = "2024-08-17"
    s = Settings(commission=0.0, slippage=0.0, fractional_shares=True, interest_on_cash=False, slippage_side=cur_broker.SIZED_SIDE_V1)

    def run(inst, own_bar_on=None):
        st, log = State(cash=10_000.0), []
        for i, t in enumerate(idx):
            px = 990.0 + i
            bars = {"B": {"open": px, "close": px, "high": px, "low": px, "dividend": 0.0, "split": 1.0}} if i < 5 else {}
            log += process_bar_multi(st, t.isoformat(), bars, s, {"B": inst})
            log += decide_multi(st, t.isoformat(), {"B": 0.5 if i < 4 else 0.6}, False, s)
        return st, log

    v12 = Instrument(kind="fixed_income", redeem_on=maturity, redeem_reason="maturity",
                     maturity_rule=cur_broker.MATURITY_NEXT_BAR_V1, redeem_value=1000.0)
    st, log = run(v12)
    red = [e for e in log if e["type"] == "redemption"]
    assert len(red) == 1 and red[0]["ts"] == idx[5].isoformat() and red[0]["value"] == 1000.0 and red[0]["late"] is True
    q = next(e for e in log if e["type"] == "fill")["quantity"]
    assert red[0]["amount"] == pytest.approx(q * 1000.0, rel=1e-15) and red[0]["stale_price"] is False
    assert "B" in st.redeemed and not st.matured and st.qty["B"] == 0.0
    st2, log2 = run(Instrument(kind="fixed_income", redeem_on=maturity, redeem_reason="maturity",
                               maturity_rule=cur_broker.MATURITY_NEXT_BAR_V1, redeem_value=None))
    assert not [e for e in log2 if e["type"] == "redemption"] and st2.matured == {"B": maturity}
    assert [e for e in log2 if e["type"] == "redemption_missing"][0]["ts"] == idx[5].isoformat()
    # rules_v11 instrument on the same world: not redeemed (the defect of v11, kept for v11 accounts)
    st3, log3 = run(Instrument(kind="fixed_income", redeem_on=maturity, redeem_reason="maturity"))
    assert not [e for e in log3 if e["type"] == "redemption"] and st3.matured == {"B": maturity}
    # a bar dated on the maturity: its own close (late False)
    st4, log4 = run(dataclass_replace(v12, redeem_on=idx[4].date().isoformat()))
    r4 = [e for e in log4 if e["type"] == "redemption"]
    assert r4[0]["ts"] == idx[4].isoformat() and r4[0]["value"] == 994.0 and "late" not in r4[0]


def dataclass_replace(obj, **kw):
    from dataclasses import replace

    return replace(obj, **kw)


# --- broker: the v11 paths against the frozen 67f5ef5 broker --------------------------------------------------------------------

def _run_both(seed: int, fut_delisted: bool):
    w = p7.world(seed)
    s, es, mm = p7.settings(seed)
    inp, k = p7.engine_inputs(w, s.execution, s.fractional_shares, fut_delisted)
    out = []
    for mod in (cur_broker, old_broker):
        inst = {"EQ": mod.Instrument(), "US": mod.Instrument(),
                "BOND": mod.Instrument(kind="fixed_income", redeem_on=w["idx"][w["mb"]].date().isoformat(),
                                       redeem_reason="maturity"),
                "FUT": mod.Instrument(kind="future", multiplier=p7.MULT, margined=True,
                                      redeem_on=w["idx"][w["ltd"]].date().isoformat() if w["ltd"] is not None else None,
                                      redeem_reason="last_trade_date", redeem_at="open" if fut_delisted else "close")}
        ms = mod.Settings(**s.__dict__)
        st, log = mod.State(cash=100_000.0), []
        for i in range(len(w["idx"])):
            t = w["idx"][i].isoformat()
            log += mod.process_bar_multi(st, t, p7.paper_bars(w, inp, k, i), ms, inst, rf=float(w["rf"][i]),
                                         financing=float(w["fin"][i]), borrow=float(w["borrow"][i]))
            log += mod.decide_multi(st, t, dict(zip(p7.SYMS, w["W"][i], strict=True)), False, ms, maintenance_margin=mm)
        out.append((json.dumps(log, sort_keys=True), json.dumps(st.to_dict(), sort_keys=True), st.equity()))
    return out


def test_broker_multi_asset_v11_paths_are_bit_identical_to_67f5ef5():
    events = 0
    for seed in range(60):
        for delisted in (True, False):
            (log_c, st_c, eq_c), (log_o, st_o, eq_o) = _run_both(seed, delisted)
            assert log_c == log_o and st_c == st_o and eq_c == eq_o, (seed, delisted)
            events += log_c.count('"type"')
    print(f"\nDIFFERENTIAL broker multi_asset_v1 (v11 instruments): 120 worlds bit-identical, {events} events")


def test_broker_equity_v0_paths_are_bit_identical_to_67f5ef5():
    for seed in range(60):
        w = p7.world(seed)
        s, _, _ = p7.settings(seed)
        inp, k = p7.engine_inputs(w, s.execution, s.fractional_shares)
        logs = []
        for mod in (cur_broker, old_broker):
            ms = mod.Settings(**s.__dict__)
            st, log = mod.State(cash=100_000.0), []
            for i in range(len(w["idx"])):
                t = w["idx"][i].isoformat()
                bars = {k_: v for k_, v in p7.paper_bars(w, inp, k, i).items() if k_ in ("EQ", "US")}
                log += mod.process_bar(st, t, bars, ms, rf=float(w["rf"][i]), financing=float(w["fin"][i]),
                                       borrow=float(w["borrow"][i]))
                log += mod.decide(st, t, {"EQ": float(w["W"][i][0]), "US": float(w["W"][i][1])}, False, ms)
            logs.append((json.dumps(log, sort_keys=True), json.dumps(st.to_dict(), sort_keys=True)))
        assert logs[0] == logs[1], seed


# --- paper = engine under rules_v12 ---------------------------------------------------------------------------------------------

def v12_world(seed: int):
    """The P7 world with the rules_v12 cases: the bond's last bar is the one BEFORE its maturity (maturity = the next calendar day:
    a Saturday after a Friday bar, else the next bar's date) - no close on the maturity, value due 1 000 + coupon; the contract (odd
    seeds) is NOT recorded as delisted and, on seeds % 4 == 3, its stored data stop two bars before its last trade date (stale)."""
    w = p7.world(seed)
    mb = w["mb"]
    w["t_close"][mb:, 2] = np.nan
    w["t_open"][mb:, 2] = np.nan
    w["maturity"] = (w["idx"][mb - 1] + pd.Timedelta(days=1)).date()
    w["due"] = 1000.0 + 25.0
    if w["ltd"] is not None and seed % 4 == 3:
        w["t_close"][w["ltd"] - 1:, 3] = np.nan
        w["t_open"][w["ltd"] - 1:, 3] = np.nan
    return w


def v12_engine_inputs(w, execution, fractional):
    inp, k = p7.engine_inputs(w, execution, fractional, fut_delisted=False)
    days = w["idx"].tz_convert(None).normalize()
    red, val = np.full(len(p7.SYMS), -1), np.full(len(p7.SYMS), np.nan)
    m = pd.Timestamp(w["maturity"])
    r = int(np.searchsorted(days, m, side="left"))                       # _redemptions_v12: first bar on / after the maturity
    if r < len(days):
        red[2], val[2] = r, w["due"]
    after = np.zeros(len(p7.SYMS), dtype=bool)
    if w["ltd"] is not None:                    # _redemptions_v12 (audit M1): exact -> after the close of the LTD bar
        ltd = days[w["ltd"]]
        r = int(np.searchsorted(days, ltd, side="left"))
        red[3] = r
        own = np.flatnonzero(np.isfinite(inp.close[:, 3]) & (days <= ltd))
        if days[r] == ltd and np.isfinite(inp.close[r, 3]):
            after[3] = True
        else:
            val[3] = inp.close[own[-1], 3]
    w["after"] = after
    return EngineInputs(**{**inp.__dict__, "redemption": red, "redemption_value": val}), k


def v12_instruments(w):
    return {"EQ": Instrument(), "US": Instrument(),
            "BOND": Instrument(kind="fixed_income", redeem_on=w["maturity"].isoformat(), redeem_reason="maturity",
                               maturity_rule=cur_broker.MATURITY_NEXT_BAR_V1, redeem_value=w["due"]),
            "FUT": Instrument(kind="future", multiplier=p7.MULT, margined=True,
                              redeem_on=w["idx"][w["ltd"]].date().isoformat() if w["ltd"] is not None else None,
                              redeem_reason="last_trade_date", redeem_at="close")}


@pytest.mark.parametrize("seed", range(32))
def test_paper_equals_the_engine_under_rules_v12(seed):
    w = v12_world(seed)
    s, es, _ = p7.settings(seed)
    mm = 0.6 if seed % 3 == 0 else None                 # maintenance margin with a contract not recorded as delisted
    es = EngineSettings(**{**es.__dict__, "maintenance_margin": mm})
    inp, k = v12_engine_inputs(w, s.execution, s.fractional_shares)
    eng = run_engine_delayed(inp, es, 1, redeem_after_close=w["after"])
    st, log = State(cash=100_000.0), []
    inst = v12_instruments(w)
    eq, cash, qty = [], [], []
    for i in range(len(w["idx"])):
        t = w["idx"][i].isoformat()
        log += process_bar_multi(st, t, p7.paper_bars(w, inp, k, i), s, inst, rf=float(w["rf"][i]),
                                 financing=float(w["fin"][i]), borrow=float(w["borrow"][i]))
        eq.append(st.equity())
        cash.append(st.cash)
        qty.append([st.qty.get(x, 0.0) for x in p7.SYMS])
        log += decide_multi(st, t, dict(zip(p7.SYMS, w["W"][i], strict=True)), False, s, maintenance_margin=mm)
    label = f"v12 seed {seed}"
    np.testing.assert_allclose(eq, eng.timeseries["equity"].to_numpy(), rtol=1e-9, atol=1e-6, err_msg=label)
    np.testing.assert_allclose(cash, eng.timeseries["cash"].to_numpy(), rtol=1e-9, atol=1e-6, err_msg=label)
    np.testing.assert_allclose(np.array(qty), eng.quantities[p7.SYMS].to_numpy() * k, rtol=1e-9, atol=1e-7, err_msg=label)
    fills = [e for e in log if e["type"] == "fill"]
    assert len(fills) == len(eng.orders), label
    red_e = eng.events[eng.events["type"] == "redemption"]
    red_p = [e for e in log if e["type"] == "redemption"]
    assert [(e["symbol"], e["ts"]) for e in red_p] == [(r.symbol, r.ts.isoformat()) for r in red_e.itertuples()], label
    for e, r in zip(red_p, red_e.itertuples(), strict=True):
        if not e["margined"]:
            assert e["amount"] == pytest.approx(r.amount, rel=1e-12) and e["value"] == w["due"]
        elif e["stale_price"]:
            assert e["amount"] == 0.0
    # no dead quantity after the last trade date (the rules_v11 backtest kept one for a contract not recorded as delisted)
    if w["ltd"] is not None:
        assert (eng.quantities["FUT"].iloc[w["ltd"]:] == 0.0).all() and st.qty.get("FUT", 0.0) == 0.0
    halted = [e for e in log if e["type"] == "halted"]
    assert bool(halted) == any("Trading stopped" in x for x in eng.warnings), label
    c, q = replay_book(100_000.0, ((e["type"], e) for e in log))
    assert c == pytest.approx(st.cash, rel=1e-12, abs=1e-6)


def test_the_v12_worlds_exercise_every_case():
    seen = set()
    for seed in range(32):
        w = v12_world(seed)
        s, _, _ = p7.settings(seed)
        inp, k = v12_engine_inputs(w, s.execution, s.fractional_shares)
        st, log = State(cash=100_000.0), []
        for i in range(len(w["idx"])):
            t = w["idx"][i].isoformat()
            log += process_bar_multi(st, t, p7.paper_bars(w, inp, k, i), s, v12_instruments(w))
            log += decide_multi(st, t, dict(zip(p7.SYMS, w["W"][i], strict=True)), False, s,
                                maintenance_margin=0.6 if seed % 3 == 0 else None)
        for e in log:
            if e["type"] == "redemption":
                seen.add((e["symbol"], "stale" if e["stale_price"] else ("late" if e.get("late") else "exact")))
            if e["type"] == "halted":
                seen.add("halted")
        seen |= {("weekend_maturity", True) for _ in [0] if w["maturity"].weekday() == 5}
    assert {("BOND", "late"), ("FUT", "exact"), ("FUT", "stale"), "halted", ("weekend_maturity", True)} <= seen, seen


def test_delay_study_result_break_even_is_interpolated_along_the_delays():
    """``research.delay_sensitivity.study_result``: the metric per delay, and the break-even delay interpolated between the two
    computed neighbours where it turns <= 0 (never a backtest)."""
    from lmf_quant.research.delay_sensitivity import DelaySensitivityRequest, study_result

    body = DelaySensitivityRequest(config={}, delays=[5, 1, 2, 3], metric="excess_return")
    assert body.delays == [1, 2, 3, 5]
    vals = {1: 0.04, 2: 0.02, 3: -0.01, 5: -0.03}
    cfgs = [SimpleNamespace(execution_delay=None if d == 1 else d, strategy="X", model_dump=lambda mode=None: {"strategy": "X"})
            for d in body.delays]
    outs = [SimpleNamespace(backtest=SimpleNamespace(id=f"b{d}", config_hash=f"c{d}", dataset_hash="d", data_snapshot={}),
                            report={"strategy": {"full": {"excess_return": vals[d]}}}) for d in body.delays]
    res = study_result(body, cfgs, outs, 1)
    assert res["values"] == [0.04, 0.02, -0.01, -0.03] and [c["delay"] for c in res["cells"]] == [1, 2, 3, 5]
    be = res["break_even"]
    assert be["status"] == "crossed" and be["between"] == [2.0, 3.0] and be["label"] == "interpolado"
    assert be["delay"] == pytest.approx(2.0 + 0.02 / 0.03, rel=1e-12)


# --- V12 audit H1 / L3: continuous gap refused; settlement bar and timing of _redemptions_v12 -----------------------------------------

def test_a_gap_in_an_expired_contract_is_refused_not_a_silent_truncation():
    """The auditor's PART2: the held contract's stored bars stop 13 sessions before its roll session while the next contracts have
    data - NOT the data edge: rules_v12 refuses (DATA NOT AVAILABLE); at the true edge (every contract cut) it holds (pending)."""
    spec = ContinuousFutureSpec(underlying="TCL", venue="XNYM", roll_rule="calendar", roll_days=5)
    full = chain(11, n=4, gap_seed=False)
    c1 = full[1]
    gap = [full[0], ChainContract(c1.code, c1.last_trade_date, c1.first_notice_date, c1.bars.iloc[:-13]), *full[2:]]
    dl = calendar_deadline("CMES")
    with pytest.raises(ContinuousBuildError, match="a gap in C1's data before its roll session"):
        cur_cont.build_continuous(gap, spec, until=full[-1].last_trade_date, deadline=dl)
    edge = c1.bars.index[-14].date()
    cut = [ChainContract(c.code, c.last_trade_date, c.first_notice_date, c.bars[c.bars.index.date <= edge]) for c in full]
    held = cur_cont.build_continuous(cut, spec, until=full[-1].last_trade_date, deadline=dl)
    assert held.method["roll_pending"]["contract"] == "C1" and held.active_bars.index[-1].date() == edge


def _fake_runner():
    from lmf_quant.backtest import execution_rules as xr

    terms = SimpleNamespace(last_trade_date=date(2024, 3, 5))
    return SimpleNamespace(_xr=xr.RULES_V12, _red_pay={}, data=SimpleNamespace(future_terms=lambda a: terms,
                                                                                 fixed_income_terms=lambda a: None))


def _settle(index, col):
    from lmf_quant.backtest.runner import BacktestRunner

    fut = SimpleNamespace(symbol="F", instrument_type="COMMODITY_FUTURE", delisted_at=None, is_active=True)
    fake = _fake_runner()
    cfg = SimpleNamespace(delisting_value="last_price", currency="BRL")
    warnings: list = []
    out, value, info = BacktestRunner._redemptions_v12(fake, [fut], index, np.asarray(col, dtype=float)[:, None], cfg, warnings)
    return int(out[0]), float(value[0]), bool(fake._settle_after_close[0]), info.get("F"), warnings


def test_settlement_bar_and_timing_daily_and_intraday():
    """Daily: a close on the last trade date -> that bar, AFTER its close (value = its close, NaN); no bar that day -> start of the
    first bar after, at the last close. Intraday (audit L3): the LAST bar of the last trade date, never its first; without the
    contract's close on that last bar -> start of the bar following its last bar of the day, at that last close (a past price)."""
    d = pd.bdate_range("2024-03-01", periods=6, tz="UTC")                     # Fri 1 .. Fri 8; LTD = Tue 5 = d[2]
    r, v, after, info, _ = _settle(d, [10, 11, 12, np.nan, np.nan, np.nan])
    assert (r, after, np.isnan(v)) == (2, True, True) and info["timing"] == "after_close" and info["stale_price"] is False
    r, v, after, info, _ = _settle(d, [10, 11, np.nan, np.nan, np.nan, np.nan])
    assert (r, after, v) == (2, False, 11.0) and info["timing"] == "start_of_bar" and info["stale_price"] is True
    h = pd.DatetimeIndex([f"2024-03-04 {x}:00" for x in (14, 15, 16)] + [f"2024-03-05 {x}:00" for x in (14, 15, 16)]
                         + [f"2024-03-06 {x}:00" for x in (14, 15)], tz="UTC")
    r, v, after, info, _ = _settle(h, [1, 2, 3, 4, 5, 6, np.nan, np.nan])
    assert (r, after) == (5, True) and info["bar"].startswith("2024-03-05T16:00")       # the day's last bar
    r, v, after, info, _ = _settle(h, [1, 2, 3, 4, 5, np.nan, np.nan, np.nan])
    assert (r, after, v) == (5, False, 5.0) and info["stale_price"] is True              # start of 16:00 at the 15:00 close
    r, v, after, info, w = _settle(h, [1, 2, 3, 4, 5, 6, 7, 8])                        # bars after the date: not traded
    assert (r, after) == (5, True) and any(x["code"] == "futures_after_last_trade" for x in w)
