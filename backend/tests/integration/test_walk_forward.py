from datetime import date, timedelta

import pandas as pd
import pytest

from lmf_quant.core.errors import ValidationError
from lmf_quant.research.walk_forward import make_folds, run_walk_forward
from tests.integration.test_backtest_runner import cfg, runner  # noqa: F401  (fixture)

pytestmark = pytest.mark.integration


def test_make_folds_rolling_and_anchored():
    rolling = make_folds(date(2015, 1, 1), date(2019, 12, 31), 24, 12, "rolling")
    assert [(f.test_start, f.test_end) for f in rolling] == [
        (date(2017, 1, 1), date(2017, 12, 31)), (date(2018, 1, 1), date(2018, 12, 31)),
        (date(2019, 1, 1), date(2019, 12, 31))]
    assert rolling[1].train_start == date(2016, 1, 1) and rolling[1].train_end == date(2017, 12, 31)
    anchored = make_folds(date(2015, 1, 1), date(2019, 12, 31), 24, 12, "anchored")
    assert all(f.train_start == date(2015, 1, 1) for f in anchored)
    for f in rolling:  # a train window never overlaps its test window
        assert f.train_end < f.test_start
    with pytest.raises(ValidationError):
        make_folds(date(2020, 1, 1), date(2020, 6, 1), 12, 3, "rolling")


def test_walk_forward_end_to_end(runner, db_session):
    base = cfg(start_date=date(2021, 1, 4), end_date=date(2024, 6, 28), benchmark=None,
               parameters={"fast_period": 5, "slow_period": 20})
    res = run_walk_forward(db_session, base, {"fast_period": [3, 5], "slow_period": [15, 30]}, "sharpe",
                           train_months=12, test_months=6, data=runner.data)
    folds = [f for f in res.folds if f["out_of_sample"]]
    assert len(folds) == len(res.folds) >= 4
    for a, b in zip(folds, folds[1:], strict=False):
        assert date.fromisoformat(a["test_end"]) + timedelta(days=1) == date.fromisoformat(b["test_start"])
    for f in folds:
        assert f["chosen_params"]["fast_period"] in (3, 5) and f["chosen_params"]["slow_period"] in (15, 30)
    eq = pd.Series(res.equity["walk_forward"])
    assert eq.iloc[0] == pytest.approx(base.initial_capital)
    assert (eq.pct_change().abs().dropna() < 0.2).all()  # stitched without jumps between folds
    assert res.oos["observations"] > 0 and res.oos_static["observations"] > 0
    assert "walk_forward_efficiency" in res.efficiency
