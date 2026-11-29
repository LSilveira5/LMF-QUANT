"""B4.2b P6: the semantics of the optimizers' per-asset bounds (``constraints.asset_bounds``) and group limits
(``constraints.groups``) that the allocation form now edits, pinned as they ARE (no behaviour changed): docs in
docs/contracts/b42b_portfolio.md section P5.3 and docs/API.md."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from lmf_quant.portfolio.allocators import OptimizedAllocation, PortfolioConfig

pytestmark = pytest.mark.strategy_research

DATA = SimpleNamespace(periods_per_year=252.0, risk_free=None)


def _returns(seed=4, T=120, cols=("A", "B", "C", "D")):
    rng = np.random.default_rng(seed)
    vols = np.array([0.006, 0.01, 0.015, 0.02])[: len(cols)]
    r = pd.DataFrame(rng.normal(0.0003, vols, (T, len(cols))), columns=list(cols),
                     index=pd.bdate_range("2023-01-02", periods=T, tz="UTC"))
    return r, (1 + r).cumprod()


def _solve(constraints, prev=None, returns=None):
    r, c = returns if returns is not None else _returns()
    alloc = OptimizedAllocation(PortfolioConfig(method="min_variance", constraints=constraints))
    prev = prev if prev is not None else pd.Series(0.0, index=r.columns)
    return alloc.rebalance_at(r, c, DATA, prev), alloc.diagnostics[-1]


def test_asset_bounds_override_the_default_bounds_and_are_upper_cased():
    free, _ = _solve({})
    assert free["A"] > 0.4                                     # the low-vol asset dominates without bounds
    w, d = _solve({"asset_bounds": {"a": [0.1, 0.3], "D": [0.15, 1.0]}})
    assert d["status"] in ("solved", "solved_inaccurate")
    assert 0.1 - 1e-7 <= w["A"] <= 0.3 + 1e-7 and w["D"] >= 0.15 - 1e-7
    assert w.sum() == pytest.approx(1.0, abs=1e-7)
    assert PortfolioConfig(method="min_variance", constraints={"asset_bounds": {"a": [0.1, 0.3]}}).constraints.asset_bounds \
        == {"A": (0.1, 0.3)}


def test_a_symbol_outside_the_run_has_no_effect():
    base, _ = _solve({"max_weight": 0.5})
    w, _ = _solve({"max_weight": 0.5, "asset_bounds": {"ZZZZ": [0.4, 0.6]},
                   "groups": [{"name": "fora", "assets": ["ZZZZ"], "min": 0.5}]})
    pd.testing.assert_series_equal(w, base, check_exact=True)


def test_a_group_limit_bounds_the_sum_of_its_members():
    w, _ = _solve({"groups": [{"name": "baixa vol", "assets": ["a", "b"], "max": 0.3}]})
    assert w["A"] + w["B"] <= 0.3 + 1e-7 and w.sum() == pytest.approx(1.0, abs=1e-7)
    w2, _ = _solve({"groups": [{"name": "alta vol", "assets": ["C", "D"], "min": 0.5}]})
    assert w2["C"] + w2["D"] >= 0.5 - 1e-7


def test_infeasible_limits_keep_the_previous_budgets_and_say_why():
    prev = pd.Series([0.25, 0.25, 0.25, 0.25], index=list("ABCD"))
    w, d = _solve({"max_weight": 0.2, "groups": [{"name": "G", "assets": ["A", "B"], "min": 0.9}]}, prev=prev)
    pd.testing.assert_series_equal(w, prev)
    assert d["action"] == "kept previous budgets" and d["status"] not in ("solved", "solved_inaccurate")


def test_a_positive_lower_bound_on_an_asset_without_a_complete_window_keeps_the_previous_budgets():
    r, c = _returns()
    r.iloc[:10, 3] = np.nan                                     # D: incomplete window
    prev = pd.Series([0.4, 0.3, 0.3, 0.0], index=list("ABCD"))
    w, d = _solve({"asset_bounds": {"D": [0.05, 0.5]}}, prev=prev, returns=(r, c))
    pd.testing.assert_series_equal(w, prev)
    assert "D" in d["reason"] and d["excluded"] == ["D"]
    # without the bound, D is simply left out (budget 0) and the others are optimized
    w2, d2 = _solve({}, returns=(r, c))
    assert w2["D"] == 0.0 and d2["excluded"] == ["D"] and w2.sum() == pytest.approx(1.0, abs=1e-7)


@pytest.mark.parametrize("bad, text", [
    ({"method": "equal_weight", "constraints": {}}, "does not accept constraints"),
    ({"method": "hrp", "constraints": {}}, "does not accept constraints"),
    ({"method": "min_variance", "constraints": {"asset_bounds": {"A": [0.5, 0.2]}}}, "asset_bounds: min > max"),
    ({"method": "min_variance", "constraints": {"asset_bounds": {"A": [-0.1, 0.2]}}}, "long_only forbids negative"),
    ({"method": "min_variance", "constraints": {"groups": [{"name": "G", "assets": ["A"]}]}}, "needs min and/or max"),
    ({"method": "min_variance", "constraints": {"groups": [{"name": "G", "assets": ["A"], "min": 0.5, "max": 0.2}]}},
     "min > max"),
    ({"method": "min_variance", "constraints": {"groups": [{"name": "G", "assets": [], "max": 0.2}]}}, "at least 1 item"),
    ({"method": "min_variance", "constraints": {"groups": [{"name": "G", "assets": ["A"], "min": -0.1}]}},
     "long_only forbids negative"),
])
def test_validation_of_bounds_and_groups(bad, text):
    with pytest.raises(ValidationError, match=text):
        PortfolioConfig.model_validate(bad)
