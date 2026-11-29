"""B4.0.2, findings of the second audit, through the real runner (rules_v10 unless a test says otherwise). SYNTHETIC data.

F1 an empty universe does not crash a study; F5 invalid observations of a series are isolated and named; F6 / F11 / F12 invalid values of a bar
are excluded or recorded, and what they take with them is said; F10 a failed cell keeps its warnings and a fold skip names its cause; F13 a value
that overflows a z-score leaves it alone; F7 the country criterion no longer reads the register (B4.0.3); F17 a future row changes no field."""

from __future__ import annotations

import json
import math
from contextlib import asynccontextmanager
from datetime import date

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from lmf_quant.api import main as api_main
from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.errors import DataQualityError, ValidationError
from lmf_quant.data import attribute_pit as ap
from lmf_quant.data import invalid_values as iv
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import Backtest, DataSeries
from lmf_quant.database.session import get_session
from lmf_quant.factors.config import ScoreConfig
from lmf_quant.factors.scoring import cross_section_score, without_overflow
from lmf_quant.research import sensitivity as sens
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.research.factor_study import run_factor_study
from lmf_quant.research.parallel import evaluate
from lmf_quant.research.sensitivity import overfitting_report, run_sensitivity
from lmf_quant.research.walk_forward import run_walk_forward
from lmf_quant.services import experiments as svc
from lmf_quant.services.universes import import_attributes
from tests.comparison import assert_identical_bits
from tests.integration.multi_asset_world import build_world
from tests.integration.test_attributes_pit_runs import (
    TODAY,
    _study,
    cfg,
    codes,
    csv,
    evidenced,
    execute,
    filt,
    members,
    run,
    runner,
    world,  # noqa: F401  (fixture)
)
from tests.integration.test_b402_nonfinite import DAY, SCORE, ratings, selection, set_bar, stored, warning

pytestmark = pytest.mark.integration
GRID = {"fast_period": [3, 5]}
EQUITY = filt("asset_class", ("equity",))
SECTOR = filt("sector", ("Z",))


def study_cfg(universe, start="2018-01-02", end="2021-12-30", **extra):
    return cfg(universe, start=start, end=end, strategy="SMA_CROSSOVER", parameters={"fast_period": 3, "slow_period": 20}, **extra)


def data(s) -> MarketDataService:
    return MarketDataService(s, ProviderRegistry([]), today=TODAY)


def strict_json(obj) -> None:
    json.dumps(obj, allow_nan=False, default=str)


def client(world) -> TestClient:
    @asynccontextmanager
    async def no_lifespan(app):
        yield

    app = api_main.create_app()
    app.router.lifespan_context = no_lifespan

    def session():
        yield world.s

    app.dependency_overrides[get_session] = session
    return TestClient(app, raise_server_exceptions=False)


# --- F1: an empty universe in a study ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("universe", [EQUITY, SECTOR], ids=["no_ledger_rows", "unmatched_sector"])
@pytest.mark.parametrize("rf", [0.0, 0.1], ids=["rf0", "rf10"])
def test_f1_sensitivity_completes_and_says_overfitting_is_not_computable(world, universe, rf):
    res = run_sensitivity(world.s, study_cfg(universe, risk_free=rf), GRID, "sharpe", data=data(world.s))
    of = res.diagnostics["overfitting"]
    assert of["status"] == "not computable" and "no variance" in of["reason"] and "cash" in of["reason"]
    assert any(w["code"] == "universe_empty" and "no data:" in w["message"] for w in res.warnings)
    if universe is EQUITY:
        assert any(w["code"] == ap.ASSET_CLASS_UNKNOWN_CODE for w in res.warnings)


@pytest.mark.parametrize("universe", [EQUITY, SECTOR], ids=["no_ledger_rows", "unmatched_sector"])
@pytest.mark.parametrize("route,extra", [("sensitivity", {"metric": "sharpe"}), ("walk-forward", {"metric": "sharpe", "train_months": 12, "test_months": 6})],
                         ids=["sensitivity", "walk_forward"])
def test_f1_the_api_answers_201_and_not_500(world, universe, route, extra):
    with client(world) as c:
        r = c.post(f"/research/{route}", json={"config": study_cfg(universe).model_dump(mode="json"), "grid": GRID, **extra})
    assert r.status_code == 201, r.text[:300]


def test_f1_an_experiment_succeeds(world):
    s = world.s
    x = svc.create(s, ResearchSpec.model_validate({"config": study_cfg(EQUITY).model_dump(mode="json"),
                                                   "study": {"type": "sensitivity", "grid": GRID, "metric": "sharpe"}}), "n")
    x = execute(s, x)
    assert x.status == "succeeded", x.error
    assert x.results["sensitivity"]["diagnostics"]["overfitting"]["status"] == "not computable"
    w = execute(s, svc.create(s, ResearchSpec.model_validate({"config": study_cfg(EQUITY).model_dump(mode="json"), "study": {
        "type": "walk_forward", "grid": GRID, "metric": "sharpe", "train_months": 12, "test_months": 6}}), "w"))
    assert w.status == "succeeded", w.error
    assert w.results["walk_forward"]["oos"]["status"] == "not computable"


def test_f1_walk_forward_with_no_valid_fold_completes_naming_the_cause(world):
    res = run_walk_forward(world.s, study_cfg(EQUITY), GRID, "sharpe", train_months=12, test_months=6, data=data(world.s))
    assert res.oos["status"] == "not computable" and res.efficiency["folds_with_result"] == 0 and res.equity["dates"] == []
    assert all(f["error"] and "no data: asset_class" in f["cause"] for f in res.folds)
    skips = [w for w in res.warnings if w["code"] == "fold_skipped"]
    assert len(skips) == len(res.folds) and all("Cause:" in w["message"] and "no data: asset_class" in w["message"] for w in skips)
    assert any(w["code"] == "no_out_of_sample" for w in res.warnings)
    kept = next(w for w in res.warnings if w["code"] == ap.ASSET_CLASS_UNKNOWN_CODE)
    assert kept["context"]["count"] >= 2
    strict_json(res.to_dict() if hasattr(res, "to_dict") else res.folds)


def test_f1_rows_known_only_from_2020_skip_the_early_folds_and_keep_the_late_ones(world):
    import_attributes(world.s, csv(*[evidenced(t, "asset_class", "2016-01-04", "equity", "2020-01-10") for t in ("AAA3", "BBB3", "CCC3", "DDD3")]), "r")
    res = run_walk_forward(world.s, study_cfg(EQUITY), GRID, "sharpe", train_months=12, test_months=6, data=data(world.s))
    skipped = [f for f in res.folds if f["error"]]
    done = [f for f in res.folds if f["out_of_sample"]]
    assert skipped and done and "sharpe" in res.oos
    assert all(f["cause"] for f in skipped)


def test_f1_overfitting_with_one_cell_in_cash_still_reports_the_others():
    idx = pd.date_range("2020-01-01", periods=40, tz="UTC")
    rng = np.random.default_rng(1)
    returns = {0: pd.Series(0.0, index=idx), 1: pd.Series(rng.normal(0, 0.01, 40), index=idx), 2: pd.Series(rng.normal(0, 0.01, 40), index=idx)}
    cells = [{"params": {"a": k}} for k in returns]
    out, _ = overfitting_report(cells, returns, 0)
    assert "status" not in out and out["best_cell_params"]["a"] in (1, 2)
    flat = {0: returns[0], 1: returns[0]}
    assert overfitting_report(cells, flat, 0)[0]["status"] == "not computable"


def test_f1_under_rules_v9_a_crash_became_a_clean_answer_and_the_fold_text_stays(world, monkeypatch):
    """rules_v9: the unmatched sector crashed in overfitting_report at HEAD: nothing recorded, so no recorded result changes. The skip of a fold
    keeps its text and an empty walk-forward keeps its error."""
    monkeypatch.setattr(xr, "DEFAULT_RULES_NEW_RUNS", xr.RULES_V9)
    res = run_sensitivity(world.s, study_cfg(SECTOR), GRID, "sharpe", data=data(world.s))
    assert res.diagnostics["overfitting"]["status"] == "not computable"
    assert not any(w["code"] == "universe_empty" for w in res.warnings)
    with pytest.raises(ValidationError, match="No fold produced an out-of-sample result"):
        run_walk_forward(world.s, study_cfg(SECTOR), GRID, "sharpe", train_months=12, test_months=6, data=data(world.s))


# --- F5: series ---------------------------------------------------------------------------------------------------------------------------

@pytest.fixture
def series_world(db_session, tmp_path, monkeypatch):
    monkeypatch.setenv("LMF_DATA_DIR", str(tmp_path))
    build_world(db_session, tmp_path)
    return db_session


def poison(s, code: str, day: str, value: str) -> None:
    sid = s.query(DataSeries).filter_by(code=code).one().id
    assert s.execute(text("UPDATE series_observations SET value = CAST(:v AS double precision) WHERE series_id = :s AND date = CAST(:d AS date)"),
                     {"v": value, "s": sid, "d": day}).rowcount == 1
    s.expire_all()


def unpublish(s, code: str, day: str) -> None:
    sid = s.query(DataSeries).filter_by(code=code).one().id
    s.execute(text("DELETE FROM series_observations WHERE series_id = :s AND date = CAST(:d AS date)"), {"s": sid, "d": day})
    s.expire_all()


def series_cfg(**extra) -> BacktestConfig:
    return BacktestConfig.model_validate({"assets": ["TSTB3", "TSTUS"], "strategy": "BUY_AND_HOLD", "parameters": {}, "start_date": "2022-06-01",
                                          "end_date": "2023-06-30", "initial_capital": 100000, "commission": 0.0005, "slippage": 0.0005, "currency": "BRL",
                                          "fractional_shares": True, "portfolio": {"method": "equal_weight", "rebalance": "M"}, **extra})


def series_run(s, c, **kw):
    return BacktestRunner(s, MarketDataService(s, today=date(2026, 9, 1)), **kw).run(c, persist=False)


SERIES_DAY = "2022-12-14"


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "-100", "-150"])
def test_f5_an_invalid_risk_free_observation_is_as_if_it_was_not_published(series_world, value):
    """Control: the observation deleted. NAV, risk-free and metrics to the bit; never a reset of the growth index, never a flipped Sharpe."""
    s = series_world
    poison(s, "CDI", SERIES_DAY, value)
    out = series_run(s, series_cfg(risk_free="CDI"))
    unpublish(s, "CDI", SERIES_DAY)
    ctl = series_run(s, series_cfg(risk_free="CDI"))
    assert_identical_bits(out.risk_free, ctl.risk_free, "risk free")
    assert_identical_bits(out.engine.timeseries, ctl.engine.timeseries, "timeseries")
    assert out.report["strategy"]["full"]["sharpe"] == ctl.report["strategy"]["full"]["sharpe"]
    assert np.isfinite(out.risk_free.to_numpy(dtype=float)).all() and out.risk_free.min() >= 0
    w = warning(out, ap.SERIES_INVALID_CODE)
    assert w["level"] == "warning" and w["rows"] == [{"series": "CDI", "date": SERIES_DAY, "value": str(float(value)), "unit": "percent_per_business_day"}]
    assert "accrues nothing" in w["message"]
    strict_json(w)
    assert ap.SERIES_INVALID_CODE not in codes(ctl)


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "0", "-1"])
def test_f5_an_invalid_fx_fixing_uses_the_previous_one_and_is_named(series_world, value):
    s = series_world
    poison(s, "USDBRL_PTAX", SERIES_DAY, value)
    out = series_run(s, series_cfg())
    unpublish(s, "USDBRL_PTAX", SERIES_DAY)
    ctl = series_run(s, series_cfg())
    assert_identical_bits(out.engine.timeseries, ctl.engine.timeseries, "timeseries")
    assert_identical_bits(out.engine.weights, ctl.engine.weights, "weights")
    row = warning(out, ap.SERIES_INVALID_CODE)["rows"][0]
    assert (row["series"], row["date"], row["value"]) == ("USDBRL_PTAX", SERIES_DAY, str(float(value)))


def test_f5_a_benchmark_series_observation_is_isolated(series_world):
    s = series_world
    poison(s, "CDI", SERIES_DAY, "NaN")
    out = series_run(s, series_cfg(risk_free=0.0, benchmark="CDI"))
    unpublish(s, "CDI", SERIES_DAY)
    ctl = series_run(s, series_cfg(risk_free=0.0, benchmark="CDI"))
    assert_identical_bits(out.benchmark_equity, ctl.benchmark_equity, "benchmark")
    assert warning(out, ap.SERIES_INVALID_CODE)["rows"][0]["series"] == "CDI"


def test_f5_an_observation_outside_the_run_is_not_listed(series_world):
    s = series_world
    poison(s, "CDI", "2022-12-14", "NaN")
    assert ap.SERIES_INVALID_CODE not in codes(series_run(s, series_cfg(risk_free="CDI", end_date="2022-11-30")))


def test_f5_rules_v9_is_unchanged(series_world):
    """The recorded behaviour, artificial rates included (no recorded run has such an observation)."""
    s = series_world
    poison(s, "CDI", SERIES_DAY, "NaN")
    out = series_run(s, series_cfg(risk_free="CDI"), execution_rules=xr.RULES_V9)
    assert out.risk_free.min() < -0.01 and ap.SERIES_INVALID_CODE not in codes(out)


def test_f5_a_paper_account_reads_the_same_series_says_it_and_reconciles(series_world):
    """Paper mirrors the batch rule: an append-only event names the observation, and paper = backtest still holds."""
    from sqlalchemy import select

    from lmf_quant.database.models import PaperEvent
    from lmf_quant.services import paper

    s = series_world
    poison(s, "CDI", SERIES_DAY, "NaN")
    svc_data = MarketDataService(s, today=date(2026, 9, 1))
    acct = paper.create_account(s, "cdi", series_cfg(assets=["TSTB3"], risk_free="CDI", price_adjustment="cash_income", fractional_shares=False))
    assert paper.advance(s, acct.id, date(2023, 3, 31), svc_data)["status"] == "advanced"
    blob = [e.payload for e in s.scalars(select(PaperEvent).where(PaperEvent.account_id == acct.id, PaperEvent.type == "data_warnings"))]
    assert any(w["code"] == ap.SERIES_INVALID_CODE and w["rows"][0]["date"] == SERIES_DAY for p in blob for w in p["warnings"])
    check = next(c for c in paper.reconcile(s, acct.id, svc_data)["checks"] if c["check"] == "paper = backtest")
    assert check["ok"], check


def test_f5_impossible_is_by_unit():
    frame = pd.DataFrame({"value": [1.0, -100.0, -50.0, 0.0]}, index=pd.date_range("2020-01-01", periods=4))
    row = type("Row", (), {"code": "X", "unit": "percent_per_business_day"})
    assert iv.ObservationGuard()(row, frame)["value"].tolist() == [1.0, -50.0, 0.0]
    row.unit = "return_decimal"
    assert iv.ObservationGuard()(row, frame)["value"].tolist() == [1.0, 0.0]
    row.unit = "index"
    assert len(iv.ObservationGuard()(row, frame)) == 4          # a level series may be negative (an oil price): only what is not finite
    row.code = "USDBRL_PTAX"
    assert iv.ObservationGuard()(row, frame)["value"].tolist() == [1.0]


def test_f5_mutation_without_the_guard_the_growth_index_resets(series_world, monkeypatch):
    s = series_world
    monkeypatch.setattr(BacktestRunner, "_watch_series", lambda self, c, ls: setattr(self, "_series_window", None))
    poison(s, "CDI", SERIES_DAY, "NaN")
    assert series_run(s, series_cfg(risk_free="CDI")).risk_free.min() < -0.01


# --- F6: event columns; result blocks ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("persist", [False, True], ids=["memory", "persisted"])
@pytest.mark.parametrize("value", ["Infinity", "-Infinity"])
def test_f6_an_infinite_dividend_gives_the_structured_error_persisted_or_not(world, persist, value):
    set_bar(world, "BBB3", DAY, f"dividends = '{value}'")
    with pytest.raises(DataQualityError) as exc:
        runner(world.s).run(cfg(None), persist=persist)
    e = exc.value.errors["BBB3"][0]
    assert e["type"] == "nonfinite_event" and e["date"] == DAY and "excluded" in str(exc.value)


@pytest.mark.parametrize("basis", ["total_return", "split_only", "cash_income"])
def test_f6_the_override_excludes_the_value_and_says_so(world, basis):
    """With the permission: never used. NAV of the bar with no dividend, to the bit; persisted; said in both warnings."""
    ctl = runner(world.s).run(cfg(None, price_adjustment=basis), persist=False)
    set_bar(world, "BBB3", DAY, "dividends = 'Infinity'")
    out = runner(world.s).run(cfg(None, price_adjustment=basis, data_quality_override=True), persist=True)
    world.s.flush()
    assert_identical_bits(out.engine.timeseries, ctl.engine.timeseries, "timeseries")
    w = warning(out, ap.PRICE_NONFINITE_CODE)
    assert "excluded" in w["message"] and w["rows"][0]["columns"] == ["dividends"] and w["rows"][0]["value"] == "inf"
    assert "never used" in warning(out, "data_quality_grave")["message"]
    strict_json(out.backtest.data_snapshot)


def test_f6_a_benchmark_dividend_does_not_null_the_benchmark(world):
    """Before: every benchmark metric null, silently."""
    b = lambda: cfg(None, start="2019-01-02", end="2020-12-30", benchmark="DDD3").model_copy(update={"assets": ["AAA3"]})   # noqa: E731
    ctl = runner(world.s).run(b(), persist=False)
    set_bar(world, "DDD3", "2019-06-05", "dividends = 'Infinity'")
    out = runner(world.s).run(b(), persist=False)
    assert out.report["benchmark"]["full"]["total_return"] == ctl.report["benchmark"]["full"]["total_return"] is not None
    assert warning(out, ap.PRICE_NONFINITE_CODE)["rows"][0]["symbol"] == "benchmark:DDD3"


FIRST, LAST = "2016-01-04", "2021-12-30"


@pytest.mark.parametrize("day,value", [(FIRST, "NaN"), (FIRST, "0"), (LAST, "NaN"), (LAST, "0")],
                         ids=["first_nan", "first_zero", "last_nan", "last_zero"])
def test_f6_a_first_or_last_close_gives_null_with_a_reason_and_persists(world, day, value):
    """Before: a JSONB error, or ZeroDivisionError on a last close of 0."""
    set_bar(world, "BBB3", day, f"close = '{value}'")
    out = runner(world.s).run(cfg(None), persist=True)
    world.s.flush()
    world.s.expire_all()
    bt = world.s.get(Backtest, out.backtest.id)
    assert bt.status == "completed"
    d = next(a for a in bt.data_snapshot["assets"] if a["symbol"] == "BBB3")["return_decomposition"]
    assert d["price_return"] is None and d["total_return"] is None and d["income_return"] is None and "not computable" in d["reason"]
    other = next(a for a in bt.data_snapshot["assets"] if a["symbol"] == "AAA3")["return_decomposition"]
    assert isinstance(other["price_return"], float) and "reason" not in other
    strict_json(bt.data_snapshot)


def test_f6_any_other_non_finite_result_is_null_with_its_path(world, monkeypatch):
    from lmf_quant.backtest import runner as module

    real = module.build_report

    def with_inf(*a, **k):
        report = real(*a, **k)
        report["strategy"]["full"]["sharpe"] = math.inf
        return report

    monkeypatch.setattr(module, "build_report", with_inf)
    out = runner(world.s).run(cfg(None), persist=True)
    world.s.flush()
    assert any("report.strategy.full.sharpe" in r["path"] for r in warning(out, ap.RESULT_NONFINITE_CODE)["rows"])


# --- F10: failed cells ------------------------------------------------------------------------------------------------------------------------

def test_f10_a_failed_cell_keeps_what_it_gathered(world):
    """The run stops at the NAV guard after warning about another listing's bar: the warning stays with the cell."""
    set_bar(world, "AAA3", DAY, "close = 'Infinity'")
    set_bar(world, "BBB3", DAY, "open = 1e308, high = 1e308, low = 1e308, close = 1e308")
    r = runner(world.s)
    cell = evaluate(r, study_cfg(None))
    assert cell["valid"] is False and "not finite" in cell["error"]
    assert [w["code"] for w in cell["data_warnings"]].count(ap.PRICE_NONFINITE_CODE) == 1


def test_f10_rules_v9_a_failed_cell_is_as_it_was(world):
    r = BacktestRunner(world.s, data(world.s), execution_rules=xr.RULES_V9)
    r.run = lambda *a, **k: (_ for _ in ()).throw(ValueError("boom"))
    assert set(evaluate(r, study_cfg(None))) == {"valid", "error", "config_hash"}


def test_f10_a_study_lists_them_and_a_fold_skip_names_the_error(world):
    set_bar(world, "AAA3", DAY, "close = 'Infinity'")
    set_bar(world, "BBB3", DAY, "open = 1e308, high = 1e308, low = 1e308, close = 1e308")
    s_res = run_sensitivity(world.s, study_cfg(None), GRID, "sharpe", data=data(world.s))
    assert not any(c["valid"] for c in s_res.cells)
    assert any(w["code"] == ap.PRICE_NONFINITE_CODE for w in s_res.warnings)
    res = run_walk_forward(world.s, study_cfg(None, start="2017-01-02", end="2019-06-28"), GRID, "sharpe", train_months=18, test_months=12, data=data(world.s))
    skip = next(w for w in res.warnings if w["code"] == "fold_skipped")
    assert "not finite" in skip["message"] and any("not finite" in e for e in skip["context"]["cell_errors"])
    assert any(w["code"] == ap.PRICE_NONFINITE_CODE for w in res.warnings)


# --- F11 / F12: what a bar takes with it; stored NaN ---------------------------------------------------------------------------------------

def test_f11_a_withheld_bar_names_the_event_it_takes(world):
    set_bar(world, "BBB3", DAY, "dividends = 1.5, close = 'Infinity'")
    out = run(world.s, None)
    w = warning(out, ap.PRICE_NONFINITE_CODE)
    assert w["rows"][0]["action"] == "withheld" and w["rows"][0]["events"] == {"dividends": "1.5"}
    assert "NOT applied" in w["message"] and "dividends = 1.5" in w["message"]
    assert "not affected" not in w["message"]


def test_f11_a_withheld_bar_without_an_event_says_none(world):
    set_bar(world, "BBB3", DAY, "close = 'Infinity'")
    w = warning(run(world.s, None), ap.PRICE_NONFINITE_CODE)
    assert "events" not in w["rows"][0] and "NOT applied" not in w["message"]


RECORDED = {"close": "close = 'NaN'", "open": "open = 'NaN'", "high": "high = 'NaN'", "low": "low = 'NaN'", "volume": "volume = 'NaN'"}


@pytest.mark.parametrize("column", list(RECORDED))
def test_f12_a_nan_amid_values_is_recorded(world, column):
    set_bar(world, "BBB3", DAY, RECORDED[column])
    w = warning(run(world.s, None), ap.PRICE_NONFINITE_CODE)
    assert w["rows"] == [{"symbol": "BBB3", "date": DAY, "columns": [column], "action": "recorded", "value": "nan"}]


@pytest.mark.parametrize("column,value,neutral", [("dividends", "NaN", 0.0), ("split_ratio", "NaN", 1.0), ("split_ratio", "Infinity", 1.0), ("split_ratio", "-Infinity", 1.0)])
def test_f12_a_non_finite_event_cell_is_excluded_and_recorded(world, column, value, neutral):
    ctl = run(world.s, None)
    set_bar(world, "BBB3", DAY, f"{column} = '{value}'")
    out = run(world.s, None)
    row = warning(out, ap.PRICE_NONFINITE_CODE)["rows"][0]
    assert (row["columns"], row["action"], row["value"]) == ([column], "excluded", str(float(value)))
    assert_identical_bits(out.engine.timeseries, ctl.engine.timeseries, "timeseries")


@pytest.mark.parametrize("column", ["bid", "ask"])
def test_f12_an_infinite_quote_is_read_as_not_published(world, column):
    s = world.s
    aid = world.assets["BBB3"].id
    s.execute(text("UPDATE price_bars SET bid = close * 0.999, ask = close * 1.001 WHERE asset_id = :a"), {"a": aid})
    set_bar(world, "BBB3", DAY, f"{column} = 'Infinity'")
    row = warning(run(s, None), ap.PRICE_NONFINITE_CODE)["rows"][0]
    assert (row["columns"], row["action"]) == ([column], "excluded")


def test_f12_absent_data_is_not_recorded(world):
    """No column published (adj_close, bid, ask in this world), a volume the source started publishing later: no warning at all."""
    s = world.s
    s.execute(text("UPDATE price_bars SET volume = NULL WHERE asset_id = :a AND ts::date < '2016-06-01'"), {"a": world.assets["BBB3"].id})
    s.execute(text("UPDATE price_bars SET volume = NULL WHERE asset_id = :a"), {"a": world.assets["CCC3"].id})
    s.execute(text("UPDATE price_bars SET open = NULL, high = NULL, low = NULL WHERE asset_id = :a AND ts::date > '2021-06-01'"), {"a": world.assets["DDD3"].id})
    s.flush()
    s.expire_all()
    assert ap.PRICE_NONFINITE_CODE not in codes(run(s, None))


def test_f12_known_absence_is_not_recorded():
    idx = pd.date_range("2020-01-01", periods=5, tz="UTC")
    bars = pd.DataFrame({"open": [1.0, np.nan, 1.0, 1.0, 1.0], "high": 1.0, "low": 1.0, "close": 1.0, "adj_close": np.nan, "volume": 1.0,
                         "dividends": 0.0, "split_ratio": 1.0}, index=idx)
    assert iv.clean_bars(bars)[1]["counts"]["recorded"] == 1
    bars.attrs["close_only"] = {"dates": ["2020-01-02"]}
    out, found = iv.clean_bars(bars)
    assert found is None and out is bars
    bars.attrs = {"complemented": [{"dates": ["2020-01-02"]}]}
    assert iv.clean_bars(bars)[1] is None


def test_f12_a_clean_run_is_numerically_rules_v9(world):
    """No warning, no touched frame: v9 == v10 to the bit on clean data."""
    # B4.2c: explicit rules_v10 (the default of new runs is rules_v11, whose slippage-side rule drops this world's flipped orders)
    v10, v9 = run(world.s, None, rules=xr.RULES_V10), run(world.s, None, rules=xr.RULES_V9)
    assert_identical_bits(v10.engine.timeseries, v9.engine.timeseries, "timeseries")
    assert_identical_bits(v10.engine.weights, v9.engine.weights, "weights")
    assert v10.backtest.dataset_hash == v9.backtest.dataset_hash
    assert not {ap.PRICE_NONFINITE_CODE, ap.SERIES_INVALID_CODE, ap.RESULT_NONFINITE_CODE} & codes(v10)


def test_f12_mutation_clean_bars_off_loses_the_record(world, monkeypatch):
    from lmf_quant.backtest import runner as module
    monkeypatch.setattr(module, "clean_bars", lambda b: (b, None))
    set_bar(world, "BBB3", DAY, "volume = 'NaN'")
    assert ap.PRICE_NONFINITE_CODE not in codes(run(world.s, None))


# --- F13: overflow of the z-score -------------------------------------------------------------------------------------------------------------

def test_f13_the_extreme_row_leaves_and_the_others_keep_their_score(world):
    ratings(world)
    ctl = run(world.s, SCORE)
    stored(world, "CCC3", "rating", num=1.7e308)
    out = run(world.s, SCORE)
    assert_identical_bits(out.engine.timeseries, ctl.engine.timeseries, "timeseries")
    assert selection(out, "2018-05-01")["members"] == ["BBB3"]
    row = warning(out, ap.SCORE_OVERFLOW_CODE)["rows"][0]
    assert (row["symbol"], row["factor"], row["value"]) == ("CCC3", "attribute:rating", "1.7e+308") and row["decisions"] > 10


def test_f13_a_factor_study_keeps_its_dates(world):
    ratings(world)
    stored(world, "CCC3", "rating", num=1.7e308)
    res = run_factor_study(runner(world.s), cfg(None), _study({"factors": [{"name": "attribute:rating", "orientation": 1}], "min_assets": 3}))
    assert {p["scored"] for p in res["periods"][2:]} == {3}
    assert any(w["code"] == ap.SCORE_OVERFLOW_CODE for w in res["warnings"])


S = list("ABCD")


@pytest.mark.parametrize("values,gone", [
    ([1.0, 2.0, 3.0, 1.7e308], ["D"]), ([-1.7e308, 2.0, 3.0, 1.7e308], ["A", "D"]), ([1.0, 2.0, 3.0, 1e200], ["D"]), ([1.0, 2.0, 3.0, 1e100], []),
    ([1.0, 2.0, 3.0, np.nan], []), ([1.7e308, 1.7e308, 1.0, 2.0], ["A", "B"]),
], ids=["top", "both_tails", "std_overflow", "large_but_fine", "nan", "two"])
def test_f13_without_overflow_has_no_bound_of_its_own(values, gone):
    x = pd.Series(values, index=S)
    out, labels = without_overflow(x)
    assert sorted(labels) == gone
    if not gone:
        assert out is x
    with np.errstate(all="ignore"):
        kept = out.dropna().to_numpy()
        assert np.isfinite([kept.mean(), kept.std(ddof=1)]).all()


def test_f13_rules_v9_keeps_its_arithmetic():
    cfg_ = ScoreConfig.model_validate({"factors": [{"name": "attribute:x", "orientation": 1}], "min_assets": 3})
    raw = {"attribute:x": pd.Series([1.0, 2.0, 3.0, 1.7e308], index=S)}
    with np.errstate(all="ignore"):
        assert cross_section_score(cfg_, raw)[0].isna().all()
        found: dict = {}
        scored = cross_section_score(cfg_, raw, overflow=found)[0]
    assert scored.notna().sum() == 3 and found == {"attribute:x": ["D"]}


def test_f13_mutation_without_isolation_every_asset_loses_its_score(world, monkeypatch):
    from lmf_quant.factors import scoring
    monkeypatch.setattr(scoring, "without_overflow", lambda x: (x, []))
    ratings(world)
    stored(world, "CCC3", "rating", num=1.7e308)
    assert selection(run(world.s, SCORE), "2018-05-01")["members"] == []


# --- F7: the country criterion (B4.0.3, decision of the user: the policy of asset_class; tests/integration/test_b403_country_pit.py) ---------

def test_f7_the_country_criterion_no_longer_reads_the_register(world):
    """B4.0.2 pinned the register reading with a warning; B4.0.3 replaced it: the market fills no decision, a PATCH changes nothing."""
    for t in ("AAA3", "BBB3", "CCC3"):
        world.assets[t].market = "BR"
    world.assets["DDD3"].market = None
    world.s.flush()
    uni = filt("country", ("BR",))
    out = run(world.s, uni)
    assert ap.COUNTRY_UNKNOWN_CODE in codes(out) and "country_from_register" not in codes(out)
    assert members(out)["2018-05-01"] == []                                      # no listing_country row: unknown, not BR
    w = warning(out, ap.COUNTRY_UNKNOWN_CODE)
    assert w["level"] == "warning" and {r["symbol"] for r in w["rows"]} == {"AAA3", "BBB3", "CCC3", "DDD3"}
    world.assets["DDD3"].market = "BR"
    world.s.flush()
    assert members(run(world.s, uni))["2018-05-01"] == []
    assert ap.COUNTRY_UNKNOWN_CODE not in codes(run(world.s, filt("sector", ("x",)), attributes_pit_override=True))
    assert ap.COUNTRY_UNKNOWN_CODE in ap.PIT_WARNING_CODES and "country_from_register" not in ap.PIT_WARNING_CODES


def test_f7_rules_v9_has_no_such_warning_and_keeps_its_record(world):
    world.assets["AAA3"].market = "BR"
    world.s.flush()
    out = run(world.s, filt("country", ("BR",)), rules=xr.RULES_V9)
    assert ap.COUNTRY_UNKNOWN_CODE not in codes(out) and members(out)["2018-05-01"] == ["AAA3"]     # v9 reads the register, as recorded
    rec = run(world.s, EQUITY, rules=xr.RULES_V9).backtest.data_snapshot["universe"]["classification"]
    assert rec["structural"]["country"] == "listing market" and "SAFE" in rec["structural"]["rule"]


def test_f7_the_v10_record_does_not_call_the_market_structural(world):
    rec = run(world.s, EQUITY).backtest.data_snapshot["universe"]["classification"]
    assert "country" not in rec["structural"] and "SAFE" not in rec["structural"]["rule"] and "register" not in rec


# --- F17: a row known after the run changes no field ------------------------------------------------------------------------------------------

END = "2019-05-31"


def test_f17_a_row_known_after_the_run_changes_no_field(world):
    uni = filt("asset_class", ("equity",))
    import_attributes(world.s, csv(evidenced("AAA3", "asset_class", "2016-01-04", "equity", "2016-01-04")), "r")
    ctl = run(world.s, uni, end=END)
    import_attributes(world.s, csv(evidenced("BBB3", "asset_class", "2016-01-04", "equity", "2020-02-03")), "r")
    out = run(world.s, uni, end=END)
    assert warning(out, ap.ASSET_CLASS_UNKNOWN_CODE) == warning(ctl, ap.ASSET_CLASS_UNKNOWN_CODE)
    assert out.backtest.data_snapshot["universe"]["classification"] == ctl.backtest.data_snapshot["universe"]["classification"]
    assert out.backtest.data_snapshot["universe"]["selections"] == ctl.backtest.data_snapshot["universe"]["selections"]
    assert_identical_bits(out.engine.timeseries, ctl.engine.timeseries, "timeseries")


def test_f17_history_is_what_the_decision_could_know(world):
    """A row known after the last decision without a class is not history of it; a row known before (valid later, or expired) is."""
    uni = filt("asset_class", ("equity",))
    import_attributes(world.s, csv(evidenced("AAA3", "asset_class", "2016-01-04", "equity", "2018-05-10"),
                                   evidenced("BBB3", "asset_class", "2019-03-11", "equity", "2015-06-01")), "r")
    rows = {r["symbol"]: r for r in warning(run(world.s, uni), ap.ASSET_CLASS_UNKNOWN_CODE)["rows"]}
    assert rows["AAA3"]["has_history"] is False and rows["BBB3"]["has_history"] is True and rows["CCC3"]["has_history"] is False


def test_f17_mutation_reading_every_row_of_the_ledger_breaks_it(world, monkeypatch):
    monkeypatch.setattr(ap, "first_known", lambda df, name, assumed=None: 0 if (df["attribute"] == name).any() else None)
    test = run
    uni = filt("asset_class", ("equity",))
    ctl = test(world.s, uni, end=END)
    import_attributes(world.s, csv(evidenced("BBB3", "asset_class", "2016-01-04", "equity", "2020-02-03")), "r")
    with pytest.raises(AssertionError):
        assert warning(test(world.s, uni, end=END), ap.ASSET_CLASS_UNKNOWN_CODE) == warning(ctl, ap.ASSET_CLASS_UNKNOWN_CODE)


def test_f1_mutation_idxmax_on_all_nan_is_the_crash():
    """The guard is what stands between the empty universe and the ValueError of the first audit."""
    idx = pd.date_range("2020-01-01", periods=5, tz="UTC")
    r = pd.DataFrame({0: pd.Series(0.0, index=idx), 1: pd.Series(0.0, index=idx)})
    with pytest.raises(ValueError):
        (r.mean() / r.std(ddof=1)).idxmax()
    assert sens.overfitting_report([{"params": {}}, {"params": {}}], {0: r[0], 1: r[1]}, 0)[0]["status"] == "not computable"
