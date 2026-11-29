import math

import pytest

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.core.errors import ValidationError
from lmf_quant.research.sensitivity import diagnose, run_sensitivity
from tests.integration.test_backtest_runner import cfg, runner  # noqa: F401  (fixture)

pytestmark = pytest.mark.integration


def test_each_cell_equals_a_standalone_backtest(runner, db_session):
    base = cfg(strategy="SMA_CROSSOVER", parameters={"fast_period": 5, "slow_period": 20},
               out_of_sample_start=__import__("datetime").date(2024, 1, 2))
    grid = {"fast_period": [3, 5, 8], "slow_period": [15, 30]}
    res = run_sensitivity(db_session, base, grid, data=runner.data)
    assert len(res.cells) == 6 and all(c["valid"] for c in res.cells)
    for cell in res.cells:
        alone = runner.run(BacktestConfig.model_validate(
            {**base.model_dump(), "parameters": cell["params"]}), persist=False)
        for k in ("sharpe", "cagr", "max_drawdown", "number_of_trades"):
            a, b = cell["metrics"][k], alone.report["strategy"]["full"][k]
            assert (a is None and b is None) or a == pytest.approx(b, rel=1e-12, abs=1e-12), (cell["params"], k)
    assert "is_oos_rank_correlation" in res.diagnostics
    assert any(w["code"] == "selection_bias" for w in res.warnings)


def test_invalid_combinations_are_reported_not_fatal(runner, db_session):
    res = run_sensitivity(db_session, cfg(), {"fast_period": [10, 30], "slow_period": [20]}, data=runner.data)
    by_fast = {c["params"]["fast_period"]: c for c in res.cells}
    assert by_fast[10]["valid"] and not by_fast[30]["valid"]
    assert "fast_period must be smaller" in by_fast[30]["error"]


def test_grid_validation(runner, db_session):
    with pytest.raises(ValidationError):
        run_sensitivity(db_session, cfg(), {"nope": [1]}, data=runner.data)
    with pytest.raises(ValidationError):
        run_sensitivity(db_session, cfg(), {"fast_period": list(range(2, 30)), "slow_period": list(range(31, 60))},
                        data=runner.data)


def _cells(values, names=("a", "b")):
    return [{"params": {}, "metrics": {"sharpe": v}, "in_sample": None, "out_of_sample": None} for v in values]


def test_diagnose_flags_isolated_peak():
    # 3x3 grid, centre = 2.0, neighbours ~0.2 -> plateau ratio 0.1
    vals = [0.2, 0.1, 0.3, 0.2, 2.0, 0.2, 0.1, 0.3, 0.2]
    d, w = diagnose(_cells(vals), ["a", "b"], {"a": [1, 2, 3], "b": [1, 2, 3]}, "sharpe")
    assert d["best"] == 2.0 and d["best_params"] == {"a": 2, "b": 2}
    assert d["neighbours_mean"] == pytest.approx(0.2)
    assert any(x["code"] == "isolated_peak" for x in w)


def test_diagnose_stable_plateau_not_flagged():
    vals = [0.8, 0.85, 0.9, 0.85, 0.95, 0.9, 0.8, 0.9, 0.85]
    d, w = diagnose(_cells(vals), ["a", "b"], {"a": [1, 2, 3], "b": [1, 2, 3]}, "sharpe")
    assert d["plateau_ratio"] > 0.9 and not any(x["code"] == "isolated_peak" for x in w)
    assert d["share_positive_sharpe"] == 1.0


def test_diagnose_is_oos_rank_correlation():
    cells = [{"params": {}, "metrics": {"sharpe": v}, "in_sample": {"sharpe": v}, "out_of_sample": {"sharpe": -v}}
             for v in [0.1, 0.5, 0.9, 1.3]]
    d, w = diagnose(cells, ["a"], {"a": [1, 2, 3, 4]}, "sharpe")
    assert d["is_oos_rank_correlation"] == pytest.approx(-1.0)
    assert d["best_in_sample_oos_rank"] == 4
    assert any(x["code"] == "unstable_ranking" for x in w)
    assert math.isfinite(d["median"])


def test_diagnose_small_noisy_differences_not_flagged_as_peak():
    # ratio 0.46 but the absolute gap to neighbours is only ~0.17 Sharpe
    vals = [0.27, 0.04, 0.31, 0.16, 0.19, 0.13, 0.24, 0.29, -0.01]
    d, w = diagnose(_cells(vals), ["a", "b"], {"a": [1, 2, 3], "b": [1, 2, 3]}, "sharpe")
    assert d["plateau_ratio"] < 0.5
    assert not any(x["code"] == "isolated_peak" for x in w)


def test_overfitting_statistics_and_cumulative_trials(runner, db_session):
    from lmf_quant.database.models import ResearchRun

    base = cfg(strategy="SMA_CROSSOVER", parameters={"fast_period": 5, "slow_period": 20})
    grid = {"fast_period": [3, 5, 8], "slow_period": [15, 30]}
    res = run_sensitivity(db_session, base, grid, data=runner.data)
    of = res.diagnostics["overfitting"]
    assert of["trials_in_study"] == 6 and of["trials_before"] == 0
    assert 0 <= of["dsr"] <= 1 and of["dsr_cumulative"] == of["dsr"]
    assert of["pbo"] is not None and 0 <= of["pbo"] <= 1 and of["pbo_detail"]["configurations"] == 6
    # a stored study with the same strategy and assets raises the number of trials and deflates more
    db_session.add(ResearchRun(kind="sensitivity", base_config=base.model_dump(mode="json"),
                               study_params={"grid": {"fast_period": list(range(2, 12)), "slow_period": [15, 30, 50]}},
                               result={}, engine_version="x", app_version="x"))
    db_session.flush()
    again = run_sensitivity(db_session, base, grid, data=runner.data).diagnostics["overfitting"]
    assert again["trials_before"] == 30
    # (the fake prices are nearly monotone, so cells can have identical returns and zero Sharpe dispersion)
    assert again["expected_max_sharpe_per_period_cumulative"] >= again["expected_max_sharpe_per_period"]
    assert again["dsr_cumulative"] <= again["dsr"]
