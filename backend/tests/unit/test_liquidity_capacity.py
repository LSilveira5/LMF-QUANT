"""B4.2c - ``backtest.liquidity`` (ADV estimator, eligibility, capacity record and warnings, the capacity endpoint payload) and
the opt-in ``BacktestConfig.liquidity`` (absent from the hash while unset; validation)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from lmf_quant.backtest import liquidity as lq
from lmf_quant.backtest.config import LATE_UNSET_FIELDS, BacktestConfig
from lmf_quant.research.experiment import ResearchSpec
from tests.unit.test_hash_pins import BASE, CONFIG_HASHES, SPEC_HASHES, STUDIES

pytestmark = pytest.mark.strategy_research

DAYS = pd.bdate_range("2024-01-01", periods=12, tz="UTC")


# --- ADV -----------------------------------------------------------------------------------------------------------------------------


def test_adv_hand_computed_window_ends_at_the_decision_bar():
    fv = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], index=DAYS[:6])
    got = lq.adv_at(fv, 3, DAYS[:6])
    assert np.isnan(got[:2]).all()                                   # fewer than 3 bars: unknown
    assert got[2:].tolist() == [20.0, 30.0, 40.0, 50.0]              # (10+20+30)/3 at bar 2, includes bar t itself


def test_adv_on_a_decision_without_a_bar_is_the_value_at_the_last_bar_before():
    fv = pd.Series([10.0, 20.0, 30.0, 40.0], index=DAYS[[0, 1, 2, 5]])   # no bars on 3, 4
    got = lq.adv_at(fv, 2, DAYS[:7])
    assert got.tolist()[1:] == [15.0, 25.0, 25.0, 25.0, 35.0, 35.0]
    assert np.isnan(lq.adv_at(fv, 2, pd.DatetimeIndex([DAYS[0] - pd.Timedelta(days=3)])))[0]   # before the first bar


def test_an_unknown_volume_in_the_window_makes_the_adv_unknown_never_zero():
    close = pd.Series(10.0, index=DAYS[:6])
    vol = pd.Series([100.0, 200.0, np.nan, 400.0, 500.0, 600.0], index=DAYS[:6])
    unknown = pd.Series([False, False, False, False, True, False], index=DAYS[:6])        # close-only / backfilled bar
    fv = lq.financial_volume(close, vol, pd.Series(2.0, index=DAYS[:6]), unknown)
    assert fv.iloc[0] == 2000.0 and np.isnan(fv.iloc[2]) and np.isnan(fv.iloc[4])
    got = lq.adv_at(fv, 2, DAYS[:6])
    assert np.isnan(got[[0, 2, 3, 4, 5]]).all() and got[1] == 3000.0



def test_zero_volume_counts_in_the_mean_but_a_window_of_zeros_is_unknown():
    """Audit H1: a window recording ONLY zeros cannot tell "nothing traded" from "the source records no volume": unknown (never a
    cap of zero); a zero among positive bars is "no trade" and counts."""
    close = pd.Series(10.0, index=DAYS[:6])
    zero = lq.financial_volume(close, pd.Series(0.0, index=DAYS[:6]))
    adv, zw = lq.adv_window(zero, 3, DAYS[:6])
    assert np.isnan(adv).all() and zw.tolist() == [False, False, True, True, True, True]
    mixed = lq.financial_volume(close, pd.Series([0.0, 0.0, 0.0, 30.0, 0.0, 0.0], index=DAYS[:6]))
    adv, zw = lq.adv_window(mixed, 3, DAYS[:6])
    assert np.isnan(adv[:3]).all() and adv[3:].tolist() == [100.0, 100.0, 100.0] and zw.tolist()[:3] == [False, False, True]
    assert not zw[3:].any()


@pytest.mark.parametrize("seed", range(25))
def test_truncation_the_adv_at_t_never_changes_with_data_after_t(seed):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2020-01-01", periods=200, tz="UTC")
    vol = pd.Series(rng.uniform(1e3, 1e6, len(days)), index=days)
    vol[rng.random(len(days)) < 0.05] = np.nan
    close = pd.Series(50 * np.exp(np.cumsum(rng.normal(0, 0.02, len(days)))), index=days)
    L = int(rng.integers(5, 40))
    full = lq.adv_at(lq.financial_volume(close, vol), L, days)
    for cut in rng.integers(L, len(days) - 1, 5):
        t = days[cut]
        corrupted = vol.copy()
        corrupted[days > t] = rng.uniform(1e9, 1e10, int((days > t).sum()))           # wild future volume
        trunc = lq.adv_at(lq.financial_volume(close[days <= t], vol[days <= t]), L, days[days <= t])
        corr = lq.adv_at(lq.financial_volume(close, corrupted), L, days[days <= t])
        np.testing.assert_array_equal(trunc, full[: cut + 1])
        np.testing.assert_array_equal(corr, full[: cut + 1])


def test_exemption_reasons_are_static_instrument_facts():
    assert lq.exemption("equity", False) is None and lq.exemption("ETF", False) is None and lq.exemption("fund", False) is None
    assert lq.exemption("equity", True) == "futures"
    for cls in ("fixed_income", "fx", "crypto", "index", "commodity", "rate", "other", None):
        assert lq.exemption(cls, False) == "asset_class", cls
    assert set(lq.EXEMPT_REASONS) == {"futures", "asset_class"}       # audit H1: no exemption is read from bars


def test_runner_adv_panel_unknown_spans_fx_and_exemptions():
    """``BacktestRunner._adv_panel`` (no DB): backfilled span, close-only and complemented bars are unknown volume, FX converts, a
    future and a non-eligible class are exempt, a source recording zero volume gives unknown windows (never a zero cap)."""
    from types import SimpleNamespace

    from lmf_quant.backtest.runner import BacktestRunner

    days = pd.bdate_range("2024-01-01", periods=8, tz="UTC")

    def frame(vol):
        return pd.DataFrame({"close": 10.0, "volume": vol}, index=days)

    frames = {"BF": frame(100.0), "CO": frame(100.0), "FX": frame(100.0), "FUT": frame(100.0), "CR": frame(100.0),
              "NV": frame(0.0), "CP": frame(100.0)}
    frames["CO"].attrs["close_only"] = {"dates": [days[5].strftime("%Y-%m-%d")]}
    frames["CP"].attrs["complemented"] = [{"provider": "yahoo", "filled": 1, "dates": [days[2].strftime("%Y-%m-%d")]}]
    local = {s: f[["close"]] for s, f in frames.items()}
    adjusted = {**local, "FX": local["FX"] * 5.0}                    # a USD listing in a BRL portfolio: x 5
    assets = [SimpleNamespace(symbol=s, asset_class="crypto" if s == "CR" else "equity") for s in frames]
    runner = BacktestRunner.__new__(BacktestRunner)
    runner._backfill = {"BF": {"spliced": True, "boundary": days[3].date().isoformat()}}
    margined = np.array([s == "FUT" for s in frames])
    adv, exempt, zero = runner._adv_panel(assets, frames, adjusted, local, days, margined, 2)
    col = {s: adv[:, j] for j, s in enumerate(frames)}
    zc = {s: zero[:, j] for j, s in enumerate(frames)}
    assert exempt == {"FUT": "futures", "CR": "asset_class"}
    assert np.isnan(col["CP"][[0, 2, 3]]).all() and col["CP"][1] == 1000.0 and col["CP"][4] == 1000.0   # audit L3
    assert zc["NV"].tolist() == [False] + [True] * 7 and not zc["BF"].any()
    assert np.isnan(col["BF"][:4]).all() and col["BF"][4] == 1000.0           # bars before the boundary: unknown
    assert np.isnan(col["CO"][[0, 5, 6]]).all() and col["CO"][4] == 1000.0 and col["CO"][7] == 1000.0
    assert col["FX"][1] == 5000.0 and np.isnan(col["FUT"]).all() and np.isnan(col["NV"]).all()


# --- capacity record and warnings --------------------------------------------------------------------------------------------------


def _rec(j, decided, i, adv, intended, capped_qty, executed, capped, fill=10.0, forced=False):
    return {"j": j, "decided": decided, "i": i, "adv": adv, "fill": fill, "mult": 1.0, "intended_qty": intended,
            "capped_qty": capped_qty, "executed_qty": executed, "capped": capped, "forced": forced}


def test_capacity_record_hand_computed():
    records = [
        _rec(0, 0, 1, 10_000.0, 500.0, 100.0, 100.0, True),        # intended 5 000, cap 10% -> 1 000 executed: 4 000 not executed
        _rec(0, 3, 4, 10_000.0, 50.0, 50.0, 50.0, False),          # 500 = 5% of ADV
        _rec(1, 0, 1, float("nan"), 30.0, 30.0, 30.0, False),      # ADV unknown: unmeasured
        _rec(2, 0, 1, float("nan"), 7.0, 7.0, 7.0, False),         # exempt asset
        _rec(0, 5, 6, 2_000.0, 40.0, 0.0, 0.0, True),              # capped to zero: 400 not executed
        _rec(0, 7, 8, 10_000.0, 30.0, 30.0, 0.0, False),           # a buy the CASH cut to zero (not the cap): no order (L1)
        _rec(1, 8, 9, float("nan"), 3.0, 3.0, 3.0, False),         # unknown: the window recorded only zeros
    ]
    zw = np.zeros((len(DAYS), 3), dtype=bool)
    zw[8, 1] = True
    cap = lq.capacity_record(records, ["A", "B", "C"], DAYS, {"C": "asset_class"}, 20, 0.1, side_undefined=3, zero_window=zw)
    assert cap["orders_measured"] == 3 and cap["orders_unmeasured"] == 2 and cap["orders_exempt"] == 1
    assert cap["orders_unmeasured_zero_volume"] == 1
    assert cap["orders_capped"] == 2 and cap["orders_dropped_by_cap"] == 1 and cap["orders_side_undefined"] == 3
    assert cap["notional_intended"] == pytest.approx(5_000 + 500 + 400)
    assert cap["notional_not_executed"] == pytest.approx(4_000 + 400)
    assert cap["share_not_executed"] == pytest.approx(4_400 / 5_900)
    assert cap["max_participation_observed"] == {"value": pytest.approx(0.1), "symbol": "A",
                                                 "decision_date": DAYS[0].isoformat(), "execution_date": DAYS[1].isoformat()}
    a, b, c = cap["assets"]
    assert (a["symbol"], b["symbol"], c["symbol"]) == ("A", "B", "C")
    assert a["max_participation"] == pytest.approx(0.1) and a["orders_capped"] == 2
    assert b["status"] == "measured" and b["orders_unmeasured"] == 2 and b["max_participation"] is None
    assert b["orders_unmeasured_zero_volume"] == 1
    assert c["status"] == "exempt" and c["reason"] == "asset_class" and c["reason_text"] == lq.EXEMPT_REASONS["asset_class"]
    assert cap["rule"] == "adv_participation_v1" and cap["slippage_side"] == "sized_side_v1" and cap["adv_lookback"] == 20
    json.dumps(cap, allow_nan=False)


def test_capacity_warnings_thresholds():
    rec = [_rec(0, 0, 1, 1_000.0, 11.0, 11.0, 11.0, False)]        # 110 / 1 000 = 11% > 10%
    uncapped = lq.capacity_record(rec, ["A"], DAYS, {}, 20, None, 0)
    codes = [w["code"] for w in lq.capacity_warnings(uncapped)]
    assert codes == ["capacity_exceeded"] and "11.0%" in lq.capacity_warnings(uncapped)[0]["message"]
    at = lq.capacity_record([_rec(0, 0, 1, 1_000.0, 10.0, 10.0, 10.0, False)], ["A"], DAYS, {}, 20, None, 0)
    assert lq.capacity_warnings(at) == []                            # exactly 10%: not above the threshold
    capped = lq.capacity_record([_rec(0, 0, 1, 1_000.0, 50.0, 10.0, 10.0, True), _rec(1, 0, 1, float("nan"), 5.0, 5.0, 5.0, False)],
                                ["A", "B", "C"], DAYS, {"B": "asset_class", "C": "futures"}, 20, 0.1, 0)
    assert [a["symbol"] for a in capped["assets"]] == ["A", "B"]          # C (exempt, never traded) is not listed
    ws = {w["code"]: w for w in lq.capacity_warnings(capped)}
    assert set(ws) == {"participation_capped", "participation_cap_exempt"}
    assert "B (asset_class)" in ws["participation_cap_exempt"]["message"] and ws["participation_capped"]["level"] == "info"
    assert "C (" not in ws["participation_cap_exempt"]["message"]
    assert lq.capacity_warnings(lq.capacity_record([], ["A"], DAYS, {}, 20, None, 0)) == []
    zero = lq.capacity_record([_rec(0, 0, 1, 0.0, 1.0, 1.0, 1.0, False)], ["A"], DAYS, {}, 20, None, 0)
    assert zero["max_participation_observed"]["value"] is None and zero["assets"][0]["max_participation"] is None
    assert [w["code"] for w in lq.capacity_warnings(zero)] == ["capacity_exceeded"]


def test_capacity_report_recorded_and_not_recorded():
    snap = {"execution_rules": {"version": "rules_v11"}, "capacity": {"rule": "adv_participation_v1"}}
    ws = [{"level": "warning", "code": "capacity_exceeded", "message": "x"}, {"level": "info", "code": "other", "message": "y"}]
    rep = lq.capacity_report("id1", snap, ws, "0.17.0")
    assert rep["status"] == "recorded" and rep["capacity"] == snap["capacity"] and rep["reason"] is None
    assert [w["code"] for w in rep["warnings"]] == ["capacity_exceeded"] and rep["execution_rules"] == "rules_v11"
    old = lq.capacity_report("id2", {"execution_rules": {"version": "rules_v10"}}, [], "0.16.2")
    assert old["status"] == "not_recorded" and old["capacity"] is None and old["reason"] == lq.NOT_RECORDED_REASON
    assert lq.capacity_report("id3", None, None, None)["execution_rules"] == "rules_v0"
    assert rep["reason_code"] is None and old["reason_code"] == "rules_before_v11"
    weekly = lq.capacity_report("id4", {"execution_rules": {"version": "rules_v11", "participation_cap": "adv_participation_v1"}},
                                [], "0.17.0", "1w")                    # audit M2: participation is defined on daily bars only
    assert weekly["status"] == "not_recorded" and weekly["reason_code"] == "not_daily" and "1w" in weekly["reason"]


@pytest.mark.parametrize("seed", range(30))
def test_truncation_or_corruption_after_t_leaves_the_cap_treatment_up_to_t_identical(seed):
    """Audit H1, through the runner's panel AND the engine: random listings (one whose source records zero volume until a later
    date and then trades), prices and volume truncated or corrupted after t -> every ADV, zero-window flag and exemption at a
    decision <= t, and every order executed <= t (with its cap record), are bit-identical."""
    from types import SimpleNamespace

    from lmf_quant.backtest.engine import SLIPPAGE_SIDE_V1, EngineInputs, EngineSettings, run_engine
    from lmf_quant.backtest.runner import BacktestRunner

    rng = np.random.default_rng(seed)
    T, N = 120, 3
    days = pd.bdate_range("2021-01-04", periods=T, tz="UTC")
    close = 20 * np.exp(np.cumsum(rng.normal(0, 0.02, (T, N)), axis=0))
    vol = rng.uniform(1e2, 1e4, (T, N))
    vol[: int(rng.integers(20, 90)), 0] = 0.0                  # recorded zero volume until a later date, then trades
    vol[rng.random((T, N)) < 0.05] = np.nan
    W = np.zeros((T, N))
    for t in range(0, T, 7):
        W[t:] = rng.dirichlet(np.ones(N)) * 0.95
    L = int(rng.integers(3, 15))

    def run(close_, vol_, upto):
        frames = {f"S{j}": pd.DataFrame({"close": close_[:upto, j], "volume": vol_[:upto, j]}, index=days[:upto]) for j in range(N)}
        local = {s: f[["close"]] for s, f in frames.items()}
        assets = [SimpleNamespace(symbol=f"S{j}", asset_class="equity") for j in range(N)]
        runner = BacktestRunner.__new__(BacktestRunner)
        runner._backfill = {}
        adv, exempt, zero = runner._adv_panel(assets, frames, local, local, days[:upto], np.zeros(N, dtype=bool), L)
        eng = run_engine(EngineInputs(days[:upto], list(frames), close_[:upto] * 1.001, close_[:upto], W[:upto], adv=adv),
                         EngineSettings(initial_capital=1e6, commission=0.0, slippage=0.001, fractional_shares=True,
                                        slippage_side=SLIPPAGE_SIDE_V1, max_participation=0.05))
        return adv, exempt, zero, eng

    def recs(eng, keep):          # NaN -> None (two NaN objects are never equal in a list comparison)
        return [{k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()} for r in eng.liquidity if keep(r)]

    full = run(close, vol, T)
    for cut in rng.integers(L + 5, T - 2, 4):
        bad_c, bad_v = close.copy(), vol.copy()
        bad_c[cut + 1:] *= rng.uniform(0.2, 5.0, (T - cut - 1, N))
        bad_v[cut + 1:] = rng.uniform(1e6, 1e9, (T - cut - 1, N))         # incl. the zero-volume listing starting to trade
        corrupted = run(bad_c, bad_v, T)
        # an order DECIDED at t <= cut executes at t+1: its ADV and cap decision are those of t, whatever follows
        pick = lambda rs: sorted((r["decided"], r["j"], r["adv"] if r["adv"] is not None else -1.0) for r in rs)  # noqa: E731
        # (sorted: within an execution bar the engine orders sells first by the execution price, which was corrupted)
        assert pick(recs(corrupted[3], lambda r: r["decided"] <= cut)) == pick(recs(full[3], lambda r: r["decided"] <= cut))
        for variant in (run(close, vol, cut + 1), corrupted):
            assert variant[1] == full[1] == {}
            np.testing.assert_array_equal(variant[0][: cut + 1], full[0][: cut + 1])
            np.testing.assert_array_equal(variant[2][: cut + 1], full[2][: cut + 1])
            o_v = variant[3].orders[variant[3].orders["exec_ts"] <= days[cut]]
            o_f = full[3].orders[full[3].orders["exec_ts"] <= days[cut]]
            pd.testing.assert_frame_equal(o_v.reset_index(drop=True), o_f.reset_index(drop=True), check_exact=True)
            assert recs(variant[3], lambda r: r["i"] <= cut) == recs(full[3], lambda r: r["i"] <= cut)


# --- configuration -----------------------------------------------------------------------------------------------------------------------


def test_liquidity_is_absent_from_the_canonical_form_and_the_hashes_while_unset():
    assert "liquidity" in LATE_UNSET_FIELDS
    cfg = BacktestConfig.model_validate(BASE)
    assert "liquidity" not in cfg.model_dump(mode="json") and "liquidity" not in json.loads(cfg.canonical_json())
    assert cfg.config_hash() == CONFIG_HASHES["base"]
    assert BacktestConfig.model_validate({**BASE, "liquidity": None}).config_hash() == CONFIG_HASHES["base"]
    spec = ResearchSpec.model_validate({"config": {**BASE, "liquidity": None}, "study": STUDIES["backtest"]})
    assert spec.spec_hash() == SPEC_HASHES["backtest"]


def test_a_set_liquidity_enters_the_hash_with_its_default_lookback_explicit():
    cfg = BacktestConfig.model_validate({**BASE, "liquidity": {"max_participation": 0.1}})
    assert cfg.model_dump(mode="json")["liquidity"] == {"max_participation": 0.1, "adv_lookback": 20}
    assert cfg.config_hash() != CONFIG_HASHES["base"]
    same = BacktestConfig.model_validate({**BASE, "liquidity": {"adv_lookback": 20, "max_participation": 0.1}})
    assert same.config_hash() == cfg.config_hash()
    other = BacktestConfig.model_validate({**BASE, "liquidity": {"max_participation": 0.1, "adv_lookback": 21}})
    assert other.config_hash() != cfg.config_hash()
    assert BacktestConfig.model_validate(cfg.model_dump(mode="json")).config_hash() == cfg.config_hash()   # round trip


@pytest.mark.parametrize("bad", [{"max_participation": True}, {"max_participation": 0.1, "adv_lookback": True},
                                 {"max_participation": 0}, {"max_participation": 1.5}, {"max_participation": -0.1},
                                 {"max_participation": 0.1, "adv_lookback": 4}, {"max_participation": 0.1, "adv_lookback": 253},
                                 {"max_participation": 0.1, "extra": 1}, {}, {"adv_lookback": 20}])
def test_liquidity_validation(bad):
    with pytest.raises(ValidationError):
        BacktestConfig.model_validate({**BASE, "liquidity": bad})


def test_liquidity_needs_daily_bars_and_orders():
    with pytest.raises(ValidationError, match="daily bars"):
        BacktestConfig.model_validate({**BASE, "frequency": "1w", "strategy": "MOMENTUM", "parameters": {"lookback": 52, "skip": 4},
                                       "liquidity": {"max_participation": 0.1}})
    for study in ("factor", "fundamentals"):
        cfg = {**BASE, "liquidity": {"max_participation": 0.1}}
        if study == "factor":
            cfg = {**cfg, "assets": ["PETR4", "VALE3", "ITUB4"], "portfolio": {"method": "equal_weight"}}
        with pytest.raises(ValidationError, match="executed orders"):
            ResearchSpec.model_validate({"config": cfg, "study": STUDIES[study]})
    for study in ("backtest", "sensitivity", "walk_forward", "monte_carlo_default"):
        ResearchSpec.model_validate({"config": {**BASE, "liquidity": {"max_participation": 0.1}}, "study": STUDIES[study]})
