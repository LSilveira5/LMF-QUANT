# ruff: noqa: E501
"""Frontier service, pure steps: period compounding, risk-free per period, complete sample, limits, request checks."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError as PydanticError

from lmf_quant.services.frontier import (
    FrontierRequest,
    complete_sample,
    period_returns,
    risk_free_periods,
    solve,
    whole_periods,
)


def days(start, n):
    return pd.bdate_range(start, periods=n, tz="UTC")


def req(**kw):
    base = dict(assets=["A", "B"], start_date=date(2024, 1, 1), end_date=date(2024, 12, 31))
    return FrontierRequest(**{**base, **kw})


def test_weekly_returns_compound_the_days_and_a_gap_invalidates_the_week():
    idx = days("2024-01-01", 10)                                       # two full weeks, Mon..Fri
    daily = pd.Series([0.01, 0.0, -0.02, 0.0, 0.03, 0.0, 0.0, np.nan, 0.01, 0.0], index=idx)
    w = period_returns(daily, "W")
    assert len(w) == 1 and w.index[0].date() == date(2024, 1, 5)      # the week with a missing day is dropped
    assert w.iloc[0] == pytest.approx(1.01 * 0.98 * 1.03 - 1)
    m = period_returns(daily.fillna(0.0), "M")
    assert len(m) == 1 and m.iloc[0] == pytest.approx(1.01 * 0.98 * 1.03 * 1.01 - 1)
    assert period_returns(daily, "D").tolist() == [v for v in daily if v == v]
    assert period_returns(pd.Series(dtype=float), "W").empty


def test_a_week_with_no_day_of_the_item_has_no_return():
    idx = days("2024-01-01", 5).append(days("2024-01-15", 5))         # the item has no day in the week of 01-08
    w = period_returns(pd.Series(0.001, index=idx), "W")
    assert [ts.date().isoformat() for ts in w.index] == ["2024-01-05", "2024-01-19"]


def test_risk_free_per_period_comes_from_the_accrual_index():
    g_idx = pd.date_range("2023-12-25", "2024-01-31", freq="D", tz="UTC")
    growth = pd.Series(1.0004 ** np.arange(len(g_idx)), index=g_idx)   # 0.04% per calendar day
    weeks = pd.DatetimeIndex(["2024-01-05", "2024-01-12"], tz="UTC")
    rf = risk_free_periods(growth, weeks, "W")
    assert rf.tolist() == pytest.approx([1.0004 ** 7 - 1] * 2)
    month = pd.DatetimeIndex(["2024-01-31"], tz="UTC")
    assert risk_free_periods(growth, month, "M").iloc[0] == pytest.approx(1.0004 ** 31 - 1)


def test_complete_sample_names_the_items_that_shorten_it():
    idx = pd.date_range("2024-01-05", periods=6, freq="W-FRI", tz="UTC")
    panel = pd.DataFrame({"A": [0.01] * 6, "B": [np.nan, np.nan, 0.02, 0.02, 0.02, 0.02]}, index=idx)
    full, notes = complete_sample(panel)
    assert len(full) == 4 and full.index[0] == idx[2]
    assert notes == [{"item": "B", "missing_periods": 2, "first": "2024-01-19", "last": "2024-02-09"}]


def test_solve_annualizes_and_respects_item_and_group_limits():
    rng = np.random.default_rng(11)
    idx = pd.date_range("2022-01-07", periods=150, freq="W-FRI", tz="UTC")
    base = rng.normal(0, 0.01, (150, 3))
    panel = pd.DataFrame({"A": base[:, 0] + 0.001, "B": base[:, 1] * 2 + 0.002, "C": base[:, 2] * 3 + 0.003}, index=idx)
    r = req(assets=["A", "B", "C"], limits={"c": {"max": 0.25}}, groups=[{"name": "risky", "members": ["b", "c"], "max": 0.6}],
            n_points=9)
    out = solve(panel, r, rf_period=0.0)
    assert out["ok"] and len(out["points"]) == 9 and not out["failed_targets"]
    x = panel.to_numpy()
    assert out["stats"]["B"]["mean"] == pytest.approx(x[:, 1].mean() * 52)
    assert out["stats"]["B"]["volatility"] == pytest.approx(x[:, 1].std(ddof=1) * np.sqrt(52))
    for p in out["points"]:
        w = p["weights"]
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-6) and min(w.values()) >= -1e-9
        assert w["C"] <= 0.25 + 1e-6 and p["groups"]["risky"] == pytest.approx(w["B"] + w["C"]) and p["groups"]["risky"] <= 0.6 + 1e-6
        assert p["sharpe"] == pytest.approx(p["return"] / p["risk"])
    rets = [p["return"] for p in out["points"]]
    assert rets == sorted(rets)
    corr = np.array(out["correlation"]["matrix"])
    assert np.allclose(np.diag(corr), 1.0) and np.allclose(corr, np.corrcoef(x.T), atol=1e-9)
    assert out["max_sharpe"]["sharpe"] >= max(p["sharpe"] for p in out["points"]) - 1e-6


def test_total_mode_sharpe_subtracts_the_risk_free():
    idx = pd.date_range("2022-01-07", periods=60, freq="W-FRI", tz="UTC")
    rng = np.random.default_rng(5)
    panel = pd.DataFrame({"A": rng.normal(0.002, 0.01, 60), "B": rng.normal(0.004, 0.03, 60)}, index=idx)
    out = solve(panel, req(), rf_period=0.001)
    p = out["points"][-1]
    assert p["sharpe"] == pytest.approx((p["return"] - 0.001 * 52) / p["risk"])


@pytest.mark.parametrize("kw, text", [
    (dict(assets=["A"]), "at least two items"),
    (dict(assets=["A", "a"]), "listed twice"),
    (dict(end_date=date(2023, 1, 1)), "end_date must be after"),
    (dict(limits={"Z": {"max": 0.5}}), "not one of the items"),
    (dict(limits={"A": {"min": 0.6, "max": 0.5}}), "min above max"),
    (dict(groups=[{"name": "g", "members": ["Z"], "max": 0.5}]), "not items of the frontier"),
    (dict(groups=[{"name": "g", "members": ["A"]}]), "needs min and / or max"),
    (dict(groups=[{"name": "g", "members": ["A"], "max": 0.5}, {"name": "g", "members": ["B"], "max": 0.5}]), "unique"),
    (dict(min_weight=0.8, max_weight=0.5), "min_weight exceeds"),
    (dict(n_points=1), "greater than or equal to 2"),
    (dict(sampling="H"), "Input should be"),
])
def test_request_validation(kw, text):
    with pytest.raises(PydanticError, match=text):
        req(**kw)


def test_request_normalizes_codes():
    r = req(assets=[" petr4 "], blocks=["br_pre_2-5"], limits={"petr4": {"max": 0.5}})
    assert r.assets == ["PETR4"] and r.blocks == ["BR_PRE_2-5"] and list(r.limits) == ["PETR4"]


def test_periods_cut_by_the_edge_of_the_window_are_left_out():
    weeks = pd.date_range("2024-01-05", periods=5, freq="W-FRI", tz="UTC")          # Fridays 01-05 .. 02-02
    # window Wed 2024-01-03 .. Tue 2024-01-30: the first week starts before it, the last ends after it
    assert whole_periods(weeks, date(2024, 1, 3), date(2024, 1, 30), "W").tolist() == [False, True, True, True, False]
    assert whole_periods(weeks, date(2023, 12, 30), date(2024, 2, 2), "W").all()
    months = pd.date_range("2024-01-31", periods=3, freq="ME", tz="UTC")
    assert whole_periods(months, date(2024, 1, 2), date(2024, 3, 30), "M").tolist() == [False, True, False]
    assert whole_periods(months, date(2024, 1, 1), date(2024, 3, 31), "M").all()
    assert whole_periods(weeks, date(2024, 1, 10), date(2024, 1, 12), "D").all()
