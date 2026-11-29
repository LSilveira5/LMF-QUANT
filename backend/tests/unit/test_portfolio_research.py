"""B4.2a (P1, P2, P3 validation) - DB-free: exposure by group (``analytics.exposure`` + the classification of
``services.portfolio_research``), costs and turnover detail (``analytics.costs``) and the submission checks of the allocator
comparison (``research.allocator_comparison.validate_request``). Hand-computed worlds."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.exceptions import RequestValidationError

from lmf_quant.analytics import exposure as ex
from lmf_quant.analytics.costs import cost_detail
from lmf_quant.core.errors import ValidationError
from lmf_quant.data import attribute_pit as ap
from lmf_quant.services import portfolio_research as pr

pytestmark = pytest.mark.strategy_research

IDX = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"], tz="UTC")


# --- P1: groups -------------------------------------------------------------------------------------------------------------

def _w() -> pd.DataFrame:
    # leverage (gross 1.5 on bar 1), shorts (B, D), a listing never held (E), a bar in cash (bar 3)
    return pd.DataFrame({"A": [0.5, 0.8, 0.3, 0.0], "B": [-0.2, -0.4, 0.0, 0.0], "C": [0.1, 0.3, 0.2, 0.0],
                         "D": [0.0, 0.0, -0.1, 0.0], "E": [0.0, 0.0, 0.0, 0.0]}, index=IDX)


def _labels(**cols) -> pd.DataFrame:
    return pd.DataFrame({k: v for k, v in cols.items()}, index=IDX, dtype=object)


def test_groups_partition_the_book_long_short_net_gross():
    w = _w()
    lab = _labels(A=["equity"] * 4, B=["equity"] * 4, C=["etf"] * 4, D=[np.nan] * 4, E=["fx"] * 4)
    g = {d["key"]: d for d in ex.groups(w, lab)}
    assert list(g) == ["equity", "etf", "unknown"]              # never-held E is no group; unknown last
    assert g["equity"]["long"] == [0.5, 0.8, 0.3, 0.0] and g["equity"]["short"] == pytest.approx([0.2, 0.4, 0.0, 0.0])
    assert g["equity"]["net"] == pytest.approx([0.3, 0.4, 0.3, 0.0]) and g["equity"]["gross"] == pytest.approx([0.7, 1.2, 0.3, 0.0])
    assert g["unknown"]["short"] == pytest.approx([0.0, 0.0, 0.1, 0.0]) and g["unknown"]["symbols"] == ["D"]
    tot = ex.totals(w)
    for k in ("long", "short", "net", "gross"):
        assert np.allclose(np.sum([d[k] for d in g.values()], axis=0), tot[k], rtol=0, atol=1e-15)
    assert tot["gross"] == pytest.approx([0.8, 1.5, 0.6, 0.0]) and tot["net"] == pytest.approx([0.4, 0.7, 0.4, 0.0])
    for d in g.values():
        assert np.allclose(d["net"], np.subtract(d["long"], d["short"])) and np.allclose(d["gross"], np.add(d["long"], d["short"]))
        assert min(d["short"]) >= 0 and min(d["long"]) >= 0


def test_a_label_change_moves_the_exposure_at_that_bar_only():
    w = _w()
    lab = _labels(A=["equity", "equity", "etf", "etf"], B=["equity"] * 4, C=["etf"] * 4, D=["etf"] * 4, E=[np.nan] * 4)
    g = {d["key"]: d for d in ex.groups(w, lab)}
    assert g["equity"]["long"] == pytest.approx([0.5, 0.8, 0.0, 0.0]) and g["etf"]["long"] == pytest.approx([0.1, 0.3, 0.5, 0.0])
    assert sorted(g["etf"]["symbols"]) == ["A", "C", "D"]


def test_reconcile_against_the_recorded_exposure_and_its_failure():
    w = _w()
    lab = _labels(A=["x"] * 4, B=["x"] * 4, C=["y"] * 4, D=["y"] * 4, E=["y"] * 4)
    g = ex.groups(w, lab)
    t = ex.totals(w)
    rec = ex.reconcile(g, pd.Series(t["gross"], index=IDX), pd.Series(t["net"], index=IDX), len(IDX))
    assert rec["ok"] and rec["max_abs_diff_gross"] <= 1e-15 and rec["bars_compared"] == 4
    gross = pd.Series(t["gross"], index=IDX)
    gross.iloc[2] = np.nan                                     # equity <= 0: the run stored no exposure there
    assert ex.reconcile(g, gross, pd.Series(t["net"], index=IDX), 4)["bars_compared"] == 3
    gross.iloc[1] += 1e-6                                      # a group lost: the check must see it
    bad = ex.reconcile(g, gross, pd.Series(t["net"], index=IDX), 4)
    assert not bad["ok"] and bad["max_abs_diff_gross"] == pytest.approx(1e-6)


def test_ratio_is_null_without_positive_equity():
    assert ex.ratio(pd.Series([1.0, 2.0, 3.0]), pd.Series([2.0, 0.0, -1.0])) == [0.5, None, None]


def test_audit_low_reconciliation_null_when_nothing_compared_and_and_over_dimensions():
    w = _w()
    g = ex.groups(w, _labels(A=["x"] * 4, B=["x"] * 4, C=["y"] * 4, D=["y"] * 4, E=["y"] * 4))
    none = pd.Series([np.nan] * 4, index=IDX)
    r0 = ex.reconcile(g, none, none, 4)
    assert r0["bars_compared"] == 0 and r0["ok"] is None and r0["max_abs_diff_gross"] is None      # nothing proven
    t = ex.totals(w)
    good = ex.reconcile(g, pd.Series(t["gross"], index=IDX), pd.Series(t["net"], index=IDX), 4)
    off = pd.Series(t["gross"], index=IDX) + 1e-6
    bad = ex.reconcile(g, off, pd.Series(t["net"], index=IDX), 4)
    both = ex.combine({"asset_class": good, "currency": bad, "country": good})
    assert both["ok"] is False and both["max_abs_diff_gross"] == pytest.approx(1e-6)          # the worst, never the first
    assert both["dimensions"]["currency"]["ok"] is False and both["dimensions"]["asset_class"]["ok"] is True
    assert ex.combine({"a": good, "b": r0})["ok"] is None


def test_audit_low_bars_without_positive_equity_are_gaps_and_no_negative_zero():
    w = _w()
    valid = np.array([True, True, False, True])
    t = ex.totals(w, valid)
    assert t["gross"][2] is None and t["net"][2] is None and t["gross"][3] == 0.0
    g = ex.groups(w, _labels(A=["x"] * 4, B=["x"] * 4, C=["y"] * 4, D=["y"] * 4, E=["y"] * 4), valid)
    assert all(d["gross"][2] is None for d in g)
    neg = pd.DataFrame({"A": [-0.0, 0.5]}, index=IDX[:2])
    out = ex.totals(neg)
    assert all(math.copysign(1.0, v) > 0 for k in out for v in out[k])                       # never -0.0
    assert math.copysign(1.0, ex.nullable(pd.Series([-0.0]))[0]) > 0


# --- P1: point-in-time classification ------------------------------------------------------------------------------------

def _row(attribute, valid_from, value, imported_at, available_at=None, evidence=None, version=1, valid_to=None):
    status = ap.availability_status(available_at, evidence)
    return SimpleNamespace(attribute=attribute, valid_from=valid_from, valid_to=valid_to, version=version, value_num=None,
                           value_text=value, available_at=available_at, availability_status=status,
                           availability_evidence=evidence, source="test", source_kind="manual_import", file_sha256=None,
                           note=None, imported_at=imported_at)


def test_classification_is_the_version_valid_and_known_at_each_bar():
    t0 = datetime(2023, 1, 1, tzinfo=UTC)
    rows = [
        _row("asset_class", date(2020, 1, 1), "equity", t0),                                # known long before
        # valid from Jan 3 but only PUBLISHED (evidenced) during Jan 4: visible from the Jan 5 bar (00:00 UTC labels)
        _row("asset_class", date(2024, 1, 3), "etf", t0, datetime(2024, 1, 4, 15, tzinfo=UTC), "doc", version=1),
        _row("listing_country", date(2024, 1, 1), "br", t0, valid_to=date(2024, 1, 3)),     # ends: unknown afterwards
        _row("sector", date(2020, 1, 1), "Energia", t0),
    ]
    ledger = {7: ap.frame_of(rows)}
    records = {"A": {"listing_id": 7, "currency": "BRL"}, "F": {"listing_id": None, "currency": "USD"},
               "N": {"listing_id": 9, "currency": None}}
    labels, why = pr._labels(IDX, ["A", "F", "N"], records, ledger, futures={"F"})
    assert labels["asset_class"]["A"].tolist() == ["equity", "equity", "equity", "etf"]       # never before it is known
    assert labels["asset_class"]["F"].tolist() == ["future"] * 4                               # recorded by the run
    # valid_to Jan 3 inclusive: the Jan 2 and Jan 3 bars only; afterwards no older row takes its place
    assert labels["country"]["A"].tolist()[:2] == ["BR"] * 2 and pd.isna(labels["country"]["A"].iloc[2:]).all()
    assert labels["sector"]["A"].tolist() == ["Energia"] * 4
    assert labels["currency"]["A"].tolist() == ["BRL"] * 4 and pd.isna(labels["currency"]["N"].iloc[0])
    assert pd.isna(labels["asset_class"]["N"]).all()                                           # no rows: unknown, not the register
    assert "no 'asset_class' row" in why["asset_class"]["N"] and "listing id" in why["country"]["F"]
    assert "trading currency" in why["currency"]["N"] and "F" not in why["asset_class"]


def test_a_numeric_value_is_not_a_label():
    t0 = datetime(2023, 1, 1, tzinfo=UTC)
    r = _row("sector", date(2020, 1, 1), None, t0)
    r.value_num = 3.0
    labels, _ = pr._labels(IDX, ["A"], {"A": {"listing_id": 1, "currency": "BRL"}}, {1: ap.frame_of([r])}, set())
    assert pd.isna(labels["sector"]["A"]).all()


# --- P2: costs ------------------------------------------------------------------------------------------------------------

def _orders() -> pd.DataFrame:
    t = IDX
    rows = [  # bar 1: two trades; bar 2: a trade and a roll (two legs); bar 3: one sell
        ("A", t[0], t[1], "buy", 10.0, 50.0, 50.05, 1.25, 0.25),
        ("B", t[0], t[1], "sell", 5.0, 20.0, 19.98, 0.6, 0.05),
        ("A", t[1], t[2], "buy", 2.0, 51.0, 51.05, 0.3, 0.051),
        ("F", t[2], t[2], "sell (roll_out)", 1.0, 80.0, 80.0, 0.9, 0.0),
        ("F", t[2], t[2], "buy (roll_in)", 1.0, 80.5, 80.5, 0.9, 0.0),
        ("A", t[2], t[3], "sell", 12.0, 52.0, 51.95, 1.5, 0.312),
    ]
    return pd.DataFrame(rows, columns=["symbol", "signal_ts", "exec_ts", "side", "quantity", "ref_price", "fill_price",
                                       "commission", "slippage_cost"])


EQ = pd.Series([1000.0, 1010.0, 1005.0, 1020.0], index=IDX)
TURN = pd.Series([0.0, 0.6, 0.27, 0.62], index=IDX)


def test_costs_per_kind_per_rebalance_and_reconciliation():
    o = _orders()
    rec = {"total_commission": float(o["commission"].sum()), "total_slippage": float(o["slippage_cost"].sum()),
           "number_of_orders": 6, "annual_turnover": 1.2}
    out = cost_detail(o, EQ, TURN, 1000.0, rec, None, {"carry": {"interest": 1.0, "financing": -2.0, "borrow_fee": -0.5},
                                                       "futures": {"F": {"type": "continuous", "multiplier": 10.0}}}, 0.5)
    t = out["totals"]
    assert t["commission"] == pytest.approx(1.25 + 0.6 + 0.3 + 1.5) and t["roll"] == pytest.approx(1.8)
    assert t["slippage"] == pytest.approx(0.25 + 0.05 + 0.051 + 0.312)
    assert t["trading_costs"] == pytest.approx(t["commission"] + t["slippage"] + t["roll"])
    assert t["orders"] == 6 and t["rebalances"] == 3 and t["turnover"] == pytest.approx(1.49)
    r = out["reconciliation"]
    assert r["ok"] is True and abs(r["commission"]["difference"]) <= 1e-12 and r["orders"]["difference"] == 0
    rows = out["rebalances"]
    assert [x["orders"] for x in rows] == [2, 3, 1] and [x["rolls"] for x in rows] == [0, 2, 0]
    assert rows[0]["buys"] == 1 and rows[0]["sells"] == 1 and rows[1]["buys"] == 1 and rows[1]["sells"] == 0
    assert rows[1]["roll"] == pytest.approx(1.8) and rows[1]["turnover"] == 0.27 and rows[0]["equity_before"] == 1000.0
    for k in ("commission", "slippage", "roll"):
        assert sum(x[k] for x in rows) == pytest.approx(t[k], abs=1e-12)
    # effective slippage = signed quantity x (fill - ref) x multiplier (F: 10 from the recorded futures terms; its legs fill at ref)
    eff = [10 * 0.05, -5 * (19.98 - 20.0), 2 * 0.05, -12 * (51.95 - 52.0)]
    e = out["effective"]
    assert e["slippage"] == pytest.approx(sum(eff)) and e["orders_filled_better_than_reference"] == 0
    assert e["trading_costs"] == pytest.approx(t["commission"] + t["roll"] + sum(eff))
    assert [x["slippage_effective"] for x in rows] == pytest.approx([eff[0] + eff[1], eff[2], eff[3]])
    assert [x["total_effective"] for x in rows] == pytest.approx([1.85 + eff[0] + eff[1], 0.3 + 1.8 + eff[2], 1.5 + eff[3]])
    drag = sum(x["total_effective"] / EQ.iloc[i] for i, x in enumerate(rows))   # bars 1, 2, 3 -> previous equities 0, 1, 2
    assert out["cost_drag"]["value"] == pytest.approx(drag, rel=1e-15) and out["cost_drag"]["annualized"] == pytest.approx(drag / 0.5)
    assert out["cost_drag"]["of_initial_capital"] == pytest.approx(e["trading_costs"] / 1000.0)
    assert out["carry"]["status"] == "ok" and out["carry"]["financing"] == -2.0
    assert out["tax"]["status"] == "not_recorded" and out["fx"]["status"] == "not_modelled"
    assert "NÃO é um backtest refeito sem custos" in out["cost_drag"]["limits"]


def test_reconciliation_fails_when_a_cost_is_missing_and_is_null_without_totals():
    o = _orders()
    rec = {"total_commission": float(o["commission"].sum()) + 0.01, "total_slippage": float(o["slippage_cost"].sum()),
           "number_of_orders": 6}
    assert cost_detail(o, EQ, TURN, 1000.0, rec, None, {}, 1.0)["reconciliation"]["ok"] is False
    rec = {"total_commission": float(o["commission"].sum()), "total_slippage": float(o["slippage_cost"].sum()),
           "number_of_orders": 5}
    assert cost_detail(o, EQ, TURN, 1000.0, rec, None, {}, 1.0)["reconciliation"]["ok"] is False
    empty = cost_detail(o.iloc[:0], EQ, TURN, 1000.0, {}, None, {"tax": {"model": "none"}}, 1.0)
    assert empty["reconciliation"]["ok"] is None and empty["totals"]["trading_costs"] == 0.0 and empty["rebalances"] == []
    assert empty["tax"]["status"] == "none" and empty["carry"]["status"] == "not_recorded"


def test_cost_drag_cross_check_with_the_risk_report_convention():
    """The risk report's trading_costs contribution is sum_t -trading_costs_t / equity_{t-1}: the drag is its negative."""
    o = _orders()
    sign = np.where(o["side"].str.startswith("buy"), 1.0, -1.0)
    engine_cost = o["commission"] + sign * o["quantity"] * (o["fill_price"] - o["ref_price"])     # engine.run_engine cost_arr
    per_bar = engine_cost.groupby(o["exec_ts"]).sum().reindex(IDX, fill_value=0.0)
    prev = EQ.shift(1)
    prev.iloc[0] = 1000.0
    contribution = float((-per_bar / prev).iloc[1:].sum())
    risk = {"ex_post": {"contributions": [{"component": "A", "return_contribution": 0.1},
                                          {"component": "trading_costs", "return_contribution": contribution}]}}
    out = cost_detail(o, EQ, TURN, 1000.0, {}, risk, {}, 1.0)
    assert out["cost_drag"]["cross_check"]["risk_report"] == contribution
    assert abs(out["cost_drag"]["cross_check"]["difference"]) <= 1e-15


def test_an_order_filled_better_than_its_reference_is_a_gain_in_effective_slippage():
    """The engine chose the slippage side from the reference (a sell, fill below ref) but the quantity at the slipped price came
    out positive (a tiny buy): equity GAINS q x (ref - fill); the record counts |q| x ref x slippage as paid."""
    t = IDX
    o = pd.DataFrame([("A", t[0], t[1], "buy", 0.01, 100.0, 99.95, 0.0, 0.0005)],
                     columns=["symbol", "signal_ts", "exec_ts", "side", "quantity", "ref_price", "fill_price", "commission",
                              "slippage_cost"])
    out = cost_detail(o, EQ, TURN, 1000.0, {"total_commission": 0.0, "total_slippage": 0.0005, "number_of_orders": 1}, None, {}, 1.0)
    assert out["totals"]["slippage"] == 0.0005 and out["reconciliation"]["ok"] is True            # recorded kinds reconcile
    assert out["effective"]["slippage"] == pytest.approx(-0.0005) and out["effective"]["orders_filled_better_than_reference"] == 1
    assert out["cost_drag"]["value"] == pytest.approx(-0.0005 / 1000.0)


def test_audit_zero_slippage_orders_are_not_filled_better_and_missing_totals_are_not_failures():
    t = IDX
    o = pd.DataFrame([("A", t[0], t[1], "sell", 3.0, 50.0, 50.0, 0.1, 0.0), ("A", t[1], t[2], "buy", 2.0, 51.0, 51.0, 0.1, 0.0)],
                     columns=["symbol", "signal_ts", "exec_ts", "side", "quantity", "ref_price", "fill_price", "commission",
                              "slippage_cost"])
    out = cost_detail(o, EQ, TURN, 1000.0, {"total_commission": 0.2}, None, {}, 1.0)
    assert out["effective"]["orders_filled_better_than_reference"] == 0                      # a zero is not "better"
    assert math.copysign(1.0, out["effective"]["slippage"]) > 0 and out["effective"]["slippage"] == 0.0   # never -0.0
    r = out["reconciliation"]
    assert r["ok"] is True and r["commission"]["status"] == "ok"                              # what was recorded reconciles
    assert r["slippage"]["status"] == "not_recorded" and r["orders"]["status"] == "not_recorded"
    bad = cost_detail(o, EQ, TURN, 1000.0, {"total_commission": 0.3, "number_of_orders": 2}, None, {}, 1.0)["reconciliation"]
    assert bad["ok"] is False and bad["commission"]["status"] == "different" and bad["orders"]["status"] == "ok"


# --- P3: submission checks (no database) -----------------------------------------------------------------------------------

COMMON = {"assets": ["AAA", "BBB"], "strategy": "SMA_CROSSOVER", "parameters": {"fast_period": 10, "slow_period": 50},
          "start_date": "2020-01-02", "end_date": "2021-12-30", "initial_capital": 100_000.0, "commission": 0.0005,
          "slippage": 0.0005, "risk_free": 0.0}
METHODS = [{"portfolio": {"method": "equal_weight"}, "label": "Pesos iguais"}, {"portfolio": {"method": "inverse_vol"}}]


def _validate(**kw):
    from lmf_quant.research.allocator_comparison import validate_request

    return validate_request({"config": COMMON, "methods": METHODS, **kw})


def test_a_valid_request_and_its_cells():
    body = _validate()
    cfgs = body.cell_configs()
    assert [c.portfolio.method for c in cfgs] == ["equal_weight", "inverse_vol"] and cfgs[0].name == "Pesos iguais"
    a, b = (c.model_dump(mode="json") for c in cfgs)
    assert {k for k in a if a[k] != b[k]} <= {"portfolio", "name"}


@pytest.mark.parametrize("kw, exc, text", [
    ({"config": {**COMMON, "portfolio": {"method": "equal_weight"}}}, RequestValidationError, None),
    ({"config": {**COMMON, "strategy": "RULE_BUILDER"}}, ValidationError, "RULE_BUILDER sizes its own positions"),
    ({"methods": [METHODS[0], {"portfolio": {"method": "equal_weight", "rebalance": "M", "lookback": 63}}]}, ValidationError,
     "methods[1] repeats methods[0]"),
    ({"methods": METHODS[:1]}, RequestValidationError, None),
    ({"methods": [METHODS[0], {"portfolio": {"method": "no_such"}}]}, RequestValidationError, None),
    ({"config": {**COMMON, "parameters": {"fast_period": 60, "slow_period": 50}}}, ValidationError, "config (SMA_CROSSOVER)"),
    ({"config": {k: v for k, v in COMMON.items() if k != "strategy"}}, RequestValidationError, None),
])
def test_refusals(kw, exc, text):
    with pytest.raises(exc) as err:
        _validate(**kw)
    if text:
        assert text in str(err.value)
    if exc is RequestValidationError:
        loc = err.value.errors()[0]["loc"]
        assert loc[0] == "body"


def test_audit_duplicates_compare_only_the_fields_each_method_uses():
    from typing import get_args

    from lmf_quant.portfolio.allocators import Method
    from lmf_quant.research.allocator_comparison import USED_FIELDS

    assert set(USED_FIELDS) == set(get_args(Method))                       # every method has its row
    dup = [
        ({"method": "equal_weight", "lookback": 63}, {"method": "equal_weight", "lookback": 120}),          # unused window
        ({"method": "strategy", "rebalance": "M"}, {"method": "strategy", "rebalance": "Q"}),               # no allocator
        ({"method": "min_variance"}, {"method": "min_variance", "constraints": {"long_only": True, "min_weight": 0.0,
                                                                                "max_weight": 1.0, "invested": 1.0}}),
        ({"method": "inverse_vol", "target_vol": 0.1}, {"method": "inverse_vol", "target_vol": 0.3}),       # unused target
    ]
    for a, b in dup:
        with pytest.raises(ValidationError, match=r"methods\[1\] repeats methods\[0\]"):
            _validate(methods=[{"portfolio": a}, {"portfolio": b}])
    distinct = [
        ({"method": "inverse_vol", "lookback": 63}, {"method": "inverse_vol", "lookback": 120}),
        ({"method": "equal_weight", "rebalance": "M"}, {"method": "equal_weight", "rebalance": "Q"}),
        ({"method": "vol_target", "target_vol": 0.1}, {"method": "vol_target", "target_vol": 0.2}),
        ({"method": "min_variance"}, {"method": "min_variance", "constraints": {"max_weight": 0.5}}),
    ]
    for a, b in distinct:
        assert len(_validate(methods=[{"portfolio": a}, {"portfolio": b}]).methods) == 2


def test_error_locations():
    from lmf_quant.research.allocator_comparison import validate_request

    with pytest.raises(RequestValidationError) as e:
        validate_request({"config": {**COMMON, "portfolio": None}, "methods": METHODS})
    assert e.value.errors()[0]["loc"] == ("body", "config", "portfolio")
    with pytest.raises(RequestValidationError) as e:
        validate_request({"config": {**COMMON, "commission": -1}, "methods": METHODS})
    assert e.value.errors()[0]["loc"][:3] == ("body", "config", "commission")
    with pytest.raises(RequestValidationError) as e:
        validate_request({"config": COMMON, "methods": [METHODS[0], {"portfolio": {"method": "inverse_vol", "lookback": 1}}]})
    assert e.value.errors()[0]["loc"][:4] == ("body", "methods", 1, "portfolio")
    with pytest.raises(RequestValidationError) as e:
        validate_request({"config": COMMON, "methods": [METHODS[0], {"portfolio": {"method": "inverse_vol"}, "label": "x" * 201}]})
    assert e.value.errors()[0]["loc"][:4] == ("body", "methods", 1, "label")
