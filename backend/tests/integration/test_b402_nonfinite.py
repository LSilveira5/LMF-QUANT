"""B4.0.2 A5 (rules_v10): a value that is not a finite number never reaches a decision, the weights or the NAV.

Attributes: a stored inf, -inf or NaN (the import refuses them; the migration or an old writer may have left one) is excluded: not zero, not
an older row; that asset has no data at those decisions, the others are untouched, the run goes on, the row is named (warning, record,
snapshot, JSON-safe). Derived values and scores: inf is missing. Stored bars: a bar with an infinite value is no bar. Reproduced first against
the code before the fix (a persisted run died on JSONB, inf ranked first, one inf emptied a whole date of scores, the NAV went inf).
rules_v0..v9 stay as they were. SYNTHETIC data."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.core.errors import DataQualityError, ValidationError
from lmf_quant.data import attribute_pit as ap
from lmf_quant.database.models import AssetAttributeVersion, Backtest, DatasetSnapshot, Experiment
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.research.factor_study import run_factor_study
from lmf_quant.services import experiments as svc
from lmf_quant.universe import engine as ue
from lmf_quant.universe.engine import Panels, UniverseInputs, score_at
from lmf_quant.factors.config import ScoreConfig
from tests.integration.test_attributes_pit_runs import (
    _bars,
    _study,
    cfg,
    codes,
    execute,
    filt,
    members,
    run,
    run_queued,
    runner,
    spec,
    world,  # noqa: F401  (fixture)
)

pytestmark = pytest.mark.integration
GT3 = {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "rating", "op": ">", "value": 3}]}
ANY = {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "rating", "op": ">", "value": -1}]}
TOP1 = {"type": "dynamic", "rebalance": "M", "ranking": {"criterion": "rating", "select": "top", "n": 1}}
SCORE = {"type": "dynamic", "rebalance": "M", "ranking": {"criterion": "score", "select": "top", "n": 1, "score": {
    "factors": [{"name": "attribute:rating", "orientation": 1}], "min_assets": 3}}}
MOM = {"type": "dynamic", "rebalance": "M", "ranking": {"criterion": "momentum", "window": 21, "select": "top", "n": 1}}
MOM_SCORE = {"type": "dynamic", "rebalance": "M", "ranking": {"criterion": "score", "select": "top", "n": 1, "score": {
    "factors": [{"name": "momentum", "window": 21, "skip": 0}], "min_assets": 3}}}
SHAPES = {"filter": GT3, "ranking": TOP1, "score": SCORE}
VALUES = {"inf": math.inf, "-inf": -math.inf, "nan": math.nan}
T0 = datetime(2015, 1, 2, tzinfo=UTC)


def ts(day: str) -> datetime:
    return pd.Timestamp(day, tz="UTC").to_pydatetime()


def stored(world, symbol, attribute, *, num=None, txt=None, valid_from="2015-01-02", known="2015-01-02", version=1, status="evidenced", imported=None):
    """A row of the ledger as it is: the import refuses a non-finite number, the migration and an old writer did not."""
    world.s.add(AssetAttributeVersion(
        asset_id=world.assets[symbol].id, attribute=attribute, valid_from=pd.Timestamp(valid_from).date(), version=version, value_num=num, value_text=txt,
        available_at=None if status == "unknown" else ts(known), availability_status=status,
        availability_evidence="doc (synthetic)" if status == "evidenced" else None, source="old feed (synthetic)", source_kind="legacy_import",
        imported_at=imported or T0))
    world.s.flush()


def ratings(world, symbols=(("AAA3", 5.0), ("BBB3", 7.0), ("DDD3", 4.0))) -> None:
    for symbol, value in symbols:
        stored(world, symbol, "rating", num=value)


def selection(out, day: str) -> dict:
    return next(x for x in out.backtest.data_snapshot["universe"]["selections"] if x["date"][:10] == day)


def warning(out, code=ap.NONFINITE_CODE) -> dict:
    return next(w for w in out.warnings if w["code"] == code)


def bits(df: pd.DataFrame) -> tuple:
    return tuple(df.columns), df.index.asi8.tobytes(), df.to_numpy(dtype="float64").tobytes()


def assert_same(a, b) -> None:
    for name in ("weights", "quantities", "timeseries"):
        assert bits(getattr(a.engine, name)) == bits(getattr(b.engine, name)), name


def set_bar(world, symbol: str, day: str, assignment: str) -> None:
    world.s.execute(text(f"UPDATE price_bars SET {assignment} WHERE asset_id = :a AND ts::date = :d"), {"a": world.assets[symbol].id, "d": day})
    world.s.flush()
    world.s.expire_all()


def drop_bar(world, symbol: str, day: str) -> None:
    world.s.execute(text("DELETE FROM price_bars WHERE asset_id = :a AND ts::date = :d"), {"a": world.assets[symbol].id, "d": day})
    world.s.flush()
    world.s.expire_all()


# --- attributes: the row is excluded, the asset has no data, the others are untouched ------------------------------------------------

@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("value", list(VALUES))
def test_a_stored_non_finite_value_is_as_if_the_asset_had_no_value(world, value, shape):
    """The control: CCC3 without a row. Selections, weights and NAV to the bit: inf does not pass a filter, does not rank first, does
    not empty the score of the others, and the reason is ``no data``."""
    ratings(world)
    ctl = run(world.s, SHAPES[shape])
    stored(world, "CCC3", "rating", num=VALUES[value])
    out = run(world.s, SHAPES[shape])
    assert_same(ctl, out)
    assert (out.backtest.data_snapshot["universe"]["selections"] == ctl.backtest.data_snapshot["universe"]["selections"])
    assert "BBB3" in selection(out, "2018-05-01")["members"]
    w = warning(out)
    assert w["level"] == "warning" and "not zero" in w["message"] and "no older row" in w["message"] and f"= {value} " in w["message"]
    assert w["rows"] == [{"symbol": "CCC3", "attribute": "rating", "version": 1, "valid_from": "2015-01-02", "value": value,
                          "source": "old feed (synthetic)", "source_kind": "legacy_import", "first_decision": "2016-01-01"}]
    rec = out.backtest.data_snapshot["universe"]["attributes_pit"]["nonfinite"]
    assert rec["CCC3"][0]["value"] == value
    json.dumps(w, allow_nan=False)
    json.dumps(rec, allow_nan=False)


@pytest.mark.parametrize("value", list(VALUES))
def test_a_category_filter_over_a_non_finite_row_persists(world, value):
    """What killed a persisted run: inf reached the warning as a float, JSONB refused it. Now: no data, not an incompatible value."""
    stored(world, "AAA3", "sector", txt="Energy")
    stored(world, "BBB3", "sector", num=VALUES[value])
    out = runner(world.s).run(cfg(filt()), persist=True)
    world.s.flush()
    world.s.expire_all()
    bt = world.s.get(Backtest, out.backtest.id)
    assert bt.status == "completed"
    assert next(w for w in bt.warnings if w["code"] == ap.NONFINITE_CODE)["rows"][0]["value"] == value
    assert not any(w["code"] == ap.INCOMPATIBLE_CODE for w in bt.warnings)
    sel = selection(out, "2018-05-01")
    assert sel["members"] == ["AAA3"] and "BBB3" in sel["excluded"]["no data: sector"]["symbols"]


def test_not_zero_and_not_the_older_row_and_a_correction_counts_from_when_it_is_known(world):
    """rating > -1: a zero would pass. A row of 2018-01-02 holding inf: the row of 2015 does not come back. Its correction, known on
    2019-01-15, makes the asset eligible from then. Other valid_from, same rule; another version of the same valid_from, same rule."""
    stored(world, "AAA3", "rating", num=5.0)
    stored(world, "AAA3", "rating", num=math.inf, valid_from="2018-01-02", known="2018-01-02")
    stored(world, "AAA3", "rating", num=6.0, valid_from="2018-01-02", known="2019-01-15", version=2, imported=ts("2019-01-15"))
    m = members(run(world.s, ANY))
    assert m["2018-01-01"] == ["AAA3"] and m["2018-02-01"] == [] and m["2019-01-01"] == []
    assert m["2019-02-01"] == ["AAA3"]


def test_a_correction_to_non_finite_does_not_fall_back_on_the_version_it_corrected(world):
    stored(world, "AAA3", "rating", num=5.0)
    stored(world, "AAA3", "rating", num=math.nan, known="2018-01-02", version=2, imported=ts("2018-01-02"))
    m = members(run(world.s, ANY))
    assert m["2018-01-01"] == ["AAA3"] and m["2018-02-01"] == []


def test_a_row_known_only_after_a_decision_has_no_effect_and_is_not_listed(world):
    ratings(world)
    stored(world, "AAA3", "rating", num=math.inf, valid_from="2016-01-04", known="2019-06-20", version=1, imported=ts("2019-06-20"))
    ctl_end = run(world.s, GT3, end="2019-05-31")
    assert ap.NONFINITE_CODE not in codes(ctl_end)
    assert "nonfinite" not in ctl_end.backtest.data_snapshot["universe"]["attributes_pit"]
    assert "AAA3" in selection(ctl_end, "2019-05-01")["members"]
    out = run(world.s, GT3)
    assert warning(out)["rows"][0]["first_decision"] == "2019-07-01"
    assert "AAA3" in selection(out, "2019-06-03")["members"] and "AAA3" not in selection(out, "2019-07-01")["members"]


def test_an_older_row_without_evidence_does_not_stop_a_run_for_nothing(world):
    """A row the migration copied (status unknown), imported in the middle of the period: it holds no value to lose. Read from its import."""
    ratings(world)
    stored(world, "CCC3", "rating", num=math.inf, status="unknown", imported=ts("2019-06-20"))
    out = run(world.s, GT3)
    assert "attributes_not_pit" not in codes(out) and warning(out)["rows"][0]["first_decision"] == "2019-07-01"
    assert out.backtest.data_snapshot["universe"]["attributes_pit"]["point_in_time"] is True


def test_a_non_finite_asset_class_row_leaves_the_class_unknown(world):
    stored(world, "AAA3", "asset_class", num=math.inf)
    world.assets["AAA3"].asset_class = "etf"
    world.s.flush()
    out = run(world.s, filt("asset_class", ("etf",)))
    assert selection(out, "2018-05-01")["members"] == []
    assert {ap.NONFINITE_CODE, ap.ASSET_CLASS_UNKNOWN_CODE} <= codes(out)


def test_a_derived_criterion_may_resolve_from_another_input_and_the_message_says_so(world):
    """market_cap = inf, shares known: the criterion resolves from the other input (as with a text value)."""
    stored(world, "AAA3", "market_cap", num=math.inf)
    stored(world, "AAA3", "shares_outstanding", num=1000.0)
    stored(world, "BBB3", "market_cap", num=math.inf)
    out = run(world.s, {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "market_cap", "op": ">", "value": 0}]})
    assert selection(out, "2018-05-01")["members"] == ["AAA3"]
    assert "unless the criterion resolves without it" in warning(out)["message"]
    assert {r["symbol"] for r in warning(out)["rows"]} == {"AAA3", "BBB3"}


@pytest.mark.parametrize("value", ["inf", "nan"])
def test_the_experiment_the_snapshot_and_the_replay_hold_it_exactly(world, value):
    s = world.s
    ratings(world)
    stored(world, "CCC3", "rating", num=VALUES[value])
    orig = execute(s, svc.create(s, spec(GT3), "nonfinite"))
    assert orig.status == "succeeded", orig.error
    assert orig.results["display"][ap.NONFINITE_CODE][0]["rows"][0]["value"] == value
    snap = s.get(DatasetSnapshot, orig.dataset_snapshot_id)
    pit = next(i for i in snap.manifest["items"] if i["key"].startswith("attributes_pit:"))
    assert pit["value"]["nonfinite"]["CCC3"][0]["value"] == value
    json.dumps(pit["value"], allow_nan=False)
    rep = run_queued(s, s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id))
    assert rep.status == "succeeded" and rep.reproduction["exact"], rep.reproduction["result_differences"][:3]
    assert rep.results["display"][ap.NONFINITE_CODE][0]["rows"][0]["value"] == value      # the frame kept it (parquet, text column)


def test_one_invalid_row_does_not_kill_a_factor_study(world):
    """Before: one inf made the std of the cross-section NaN: every asset of every date unscored."""
    ratings(world)
    study = _study({"factors": [{"name": "attribute:rating", "orientation": 1}], "min_assets": 3})
    ctl = run_factor_study(runner(world.s), cfg(None), study)
    stored(world, "CCC3", "rating", num=math.inf)
    res = run_factor_study(runner(world.s), cfg(None), study)
    assert {p["scored"] for p in res["periods"][2:]} == {3} and res["periods"] == ctl["periods"]
    assert res["attributes_pit"]["nonfinite"]["CCC3"][0]["value"] == "inf"
    assert any(w["code"] == ap.NONFINITE_CODE and w["rows"] for w in res["warnings"])


# --- derived values and scores ----------------------------------------------------------------------------------------------------------

DERIVED = {
    "book_to_market": (("book_equity", 1e300), ("market_cap", 1e-300)),
    "roe": (("net_income", 1e300), ("book_equity", 1e-300)),
    "market_cap": (("shares_outstanding", 1e308),),
}


def derived_world(world, criterion: str) -> dict:
    for symbol, scale in (("AAA3", 1.0), ("BBB3", 2.0), ("DDD3", 3.0)):
        stored(world, symbol, "book_equity", num=100.0 * scale)
        stored(world, symbol, "market_cap", num=1000.0)
        stored(world, symbol, "net_income", num=10.0 * scale)
    for name, value in DERIVED[criterion]:
        stored(world, "CCC3", name, num=value)
    return {"type": "dynamic", "rebalance": "M", "ranking": {"criterion": criterion, "select": "top", "n": 1}}


@pytest.mark.parametrize("criterion", list(DERIVED))
def test_a_derived_value_that_overflows_never_ranks_first(world, criterion):
    uni = derived_world(world, criterion)
    out = run(world.s, uni)
    sel = selection(out, "2018-05-01")
    assert "CCC3" not in sel["members"] and len(sel["members"]) == 1
    assert "CCC3" in sel["excluded"][f"no data: {criterion} (ranking)"]["symbols"]
    assert np.isfinite(out.engine.weights.to_numpy()).all()


@pytest.mark.parametrize("criterion", list(DERIVED))
def test_rules_v9_ranks_them_as_it_always_did(world, criterion):
    uni = derived_world(world, criterion)
    world.s.execute(text("INSERT INTO asset_attributes (asset_id, attribute, valid_from, value_num, value_text, source, imported_at) "
                         "SELECT asset_id, attribute, valid_from, value_num, value_text, source, imported_at FROM asset_attribute_versions"))
    world.s.flush()
    assert selection(run(world.s, uni, rules=xr.RULES_V9), "2018-05-01")["members"] == ["CCC3"]     # the table rules_v0..v9 read


def test_zero_denominators_are_missing(world):
    for symbol in ("AAA3", "BBB3", "DDD3"):
        stored(world, symbol, "book_equity", num=100.0)
        stored(world, symbol, "market_cap", num=1000.0)
        stored(world, symbol, "net_income", num=10.0)
    stored(world, "CCC3", "book_equity", num=0.0)
    stored(world, "CCC3", "market_cap", num=0.0)
    stored(world, "CCC3", "net_income", num=10.0)
    for criterion in ("book_to_market", "roe"):
        out = run(world.s, {"type": "dynamic", "rebalance": "M", "ranking": {"criterion": criterion, "select": "top", "n": 1}})
        assert "CCC3" in selection(out, "2018-05-01")["excluded"][f"no data: {criterion} (ranking)"]["symbols"]


def _zero_21_bars_before(world, symbol: str, day: str) -> None:
    idx = _bars(0).index
    set_bar(world, symbol, idx[idx.get_loc(pd.Timestamp(day, tz="UTC")) - 21].date().isoformat(), "close = 0")


def test_a_criterion_from_prices_with_a_zero_denominator_never_ranks_first(world):
    """momentum = p(t) / p(t-21) - 1 with a stored close of 0 at t-21: inf. Ranked first before; missing now, the others ranked."""
    _zero_21_bars_before(world, "BBB3", "2018-05-01")
    assert selection(run(world.s, MOM, rules=xr.RULES_V9), "2018-05-01")["members"] == ["BBB3"]
    sel = selection(run(world.s, MOM), "2018-05-01")
    assert sel["members"] and "BBB3" not in sel["members"]
    assert "BBB3" in sel["excluded"]["no data: momentum (ranking)"]["symbols"]


def test_a_score_with_one_infinite_input_keeps_the_others(world):
    """Before: the whole cross-section lost its score on that date; rules_v9 still does."""
    _zero_21_bars_before(world, "BBB3", "2018-05-01")
    assert selection(run(world.s, MOM_SCORE, rules=xr.RULES_V9), "2018-05-01")["members"] == []
    sel = selection(run(world.s, MOM_SCORE), "2018-05-01")
    assert len(sel["members"]) == 1 and sel["members"] != ["BBB3"]
    assert "BBB3" in sel["excluded"]["no data: score (ranking)"]["symbols"]


def test_score_at_cuts_what_still_comes_out_infinite():
    """The score itself (standardization of huge finite values): missing under rules_v10, as it was before."""
    idx = pd.bdate_range("2020-01-01", periods=2, tz="UTC")
    panel = pd.DataFrame({"A": [1.0, 1.0], "B": [2.0, 2.0], "C": [3.0, 3.0]}, index=idx)
    inp = UniverseInputs(idx, list(panel), panel.notna(), panel, panel, panel, 252.0, attributes={"x": panel}, finite_only=True)
    cfg_ = ScoreConfig.model_validate({"factors": [{"name": "attribute:x", "orientation": 1}], "min_assets": 3})
    real = ue.cross_section_score
    try:
        ue.cross_section_score = lambda *a, **k: (pd.Series([np.inf, 1.0, -np.inf], index=["A", "B", "C"]), {"f": pd.Series([np.inf, 1.0, 0.0], index=["A", "B", "C"])})
        s, e = score_at(cfg_, Panels(inp), 0, ["A", "B", "C"])
        assert s.isna().tolist() == [True, False, True] and e["f"].isna().tolist() == [True, False, False]
        inp.finite_only = False
        s, _ = score_at(cfg_, Panels(inp), 0, ["A", "B", "C"])
        assert np.isinf(s["A"])
    finally:
        ue.cross_section_score = real


# --- stored bars ---------------------------------------------------------------------------------------------------------------------

DAY = "2018-03-14"
BAD = {"close_inf": "close = 'Infinity'", "close_neg_inf": "close = '-Infinity'", "open_inf": "open = 'Infinity'", "high_inf": "high = 'Infinity'",
       "low_neg_inf": "low = '-Infinity'", "volume_inf": "volume = 'Infinity'", "all": "open = 'Infinity', high = 'Infinity', low = 'Infinity', close = 'Infinity'"}


@pytest.mark.parametrize("uni", [None, MOM], ids=["no_universe", "universe"])
@pytest.mark.parametrize("bad", list(BAD))
def test_a_bar_with_an_infinite_value_is_no_bar(world, bad, uni):
    """The control: the bar deleted from the store. The same selections, weights and NAV, to the bit, and the same dataset hash; before,
    an infinite close made the NAV of that bar inf and killed a persisted run."""
    set_bar(world, "BBB3", DAY, BAD[bad])
    out = run(world.s, uni)
    drop_bar(world, "BBB3", DAY)
    ctl = run(world.s, uni)
    assert_same(ctl, out)
    assert np.isfinite(out.engine.timeseries["equity"]).all() and np.isfinite(out.engine.weights.to_numpy()).all()
    assert out.backtest.dataset_hash == ctl.backtest.dataset_hash
    w = warning(out, ap.PRICE_NONFINITE_CODE)
    assert w["level"] == "warning" and w["rows"][0]["symbol"] == "BBB3" and w["rows"][0]["date"] == DAY and DAY in w["message"]
    assert ap.PRICE_NONFINITE_CODE not in codes(ctl)


def test_a_run_over_such_a_bar_persists_with_a_finite_report(world):
    set_bar(world, "BBB3", DAY, "close = 'Infinity'")
    out = runner(world.s).run(cfg(MOM), persist=True)
    world.s.flush()
    world.s.expire_all()
    bt = world.s.get(Backtest, out.backtest.id)
    assert bt.status == "completed"
    assert any(w["code"] == ap.PRICE_NONFINITE_CODE for w in bt.warnings)
    json.dumps(bt.warnings, allow_nan=False)
    metrics = [m.metrics for m in bt.metrics] if hasattr(bt, "metrics") else []
    assert all(v is None or not isinstance(v, float) or math.isfinite(v) for m in metrics for v in m.values())


def test_the_replay_of_such_a_run_is_exact(world):
    s = world.s
    set_bar(world, "BBB3", DAY, "close = 'Infinity'")
    orig = execute(s, svc.create(s, spec(MOM), "bar"))
    assert orig.status == "succeeded", orig.error
    rep = run_queued(s, s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id))
    assert rep.status == "succeeded" and rep.reproduction["exact"], rep.reproduction["result_differences"][:3]


def test_one_invalid_bar_does_not_kill_a_study(world):
    s = world.s
    set_bar(world, "BBB3", DAY, "close = 'Infinity'")
    res = run_factor_study(runner(s), cfg(None), _study({"factors": [{"name": "momentum", "window": 21, "skip": 0}], "min_assets": 3}))
    assert res["status"] == "ok" and any(w["code"] == ap.PRICE_NONFINITE_CODE for w in res["warnings"])
    json.dumps(res["periods"], allow_nan=False)
    base = cfg(None).model_dump(mode="json")
    base.update(strategy="SMA_CROSSOVER", parameters={"fast_period": 10, "slow_period": 60})
    sp = ResearchSpec.model_validate({"config": base, "study": {"type": "sensitivity", "grid": {"fast_period": [5, 10]}, "metric": "sharpe"}})
    e = execute(s, svc.create(s, sp, "grid"))
    assert e.status == "succeeded", e.error
    assert ap.PRICE_NONFINITE_CODE in json.dumps(e.results, default=str)


def test_a_benchmark_bar_with_an_infinite_value_is_no_bar(world):
    set_bar(world, "CCC3", DAY, "close = 'Infinity'")
    base = cfg(None, benchmark="CCC3").model_copy(update={"assets": ["AAA3", "BBB3"]})
    out = runner(world.s).run(base, persist=False)
    assert np.isfinite(out.benchmark_equity.dropna()).all()
    assert any(w["code"] == ap.PRICE_NONFINITE_CODE and w["rows"][0]["symbol"] == "benchmark:CCC3" for w in out.warnings)


def test_an_asset_whose_every_bar_is_infinite_is_left_out_with_a_warning(world):
    s = world.s
    s.execute(text("UPDATE price_bars SET close = 'Infinity' WHERE asset_id = :a"), {"a": world.assets["BBB3"].id})
    s.flush()
    s.expire_all()
    out = run(s, None)
    assert "BBB3" not in out.engine.weights.columns and np.isfinite(out.engine.timeseries["equity"]).all()
    assert ap.PRICE_NONFINITE_CODE in codes(out)


def test_existing_checks_already_isolate_a_nan_close(world):
    """Pin: a stored NaN close was never a contamination: no fill, marked at the last price, alert ``Invalid prices``."""
    set_bar(world, "BBB3", DAY, "close = 'NaN'")
    out = run(world.s, None)
    assert np.isfinite(out.engine.timeseries["equity"]).all()
    assert any("BBB3: Invalid prices" in w["message"] for w in out.warnings)


def test_an_infinite_dividend_stops_a_new_run(world):
    """It stops a new run at the grave-data gate, structured (nonfinite_event): an event of unknown value is not dropped silently."""
    set_bar(world, "BBB3", DAY, "dividends = 'Infinity'")
    with pytest.raises(DataQualityError) as exc:
        run(world.s, None)
    assert exc.value.errors["BBB3"][0]["type"] == "nonfinite_event"


@pytest.mark.parametrize("assignment", ["dividends = 'NaN'", "split_ratio = 'Infinity'", "split_ratio = 'NaN'"])
def test_other_stored_event_values_do_not_reach_the_nav(world, assignment):
    """Pin (reproduced): the engine's numbers do not read them; NAV of the control, to the bit."""
    ctl = run(world.s, None)
    set_bar(world, "BBB3", DAY, assignment)
    assert bits(run(world.s, None).engine.timeseries[["equity"]]) == bits(ctl.engine.timeseries[["equity"]])


def test_a_nav_that_is_still_not_finite_stops_the_run_and_records_nothing(world):
    """A finite price so large that the position overflows cannot be told from a price by a rule: no valid NAV, no result."""
    set_bar(world, "BBB3", DAY, "open = 1e308, high = 1e308, low = 1e308, close = 1e308")
    before = world.s.query(Backtest).count()
    with pytest.raises(ValidationError, match=f"not finite on {DAY}.*BBB3") as exc:
        runner(world.s).run(cfg(None), persist=True)
    assert not isinstance(exc.value, DataQualityError)
    assert world.s.query(Backtest).count() == before


@pytest.mark.parametrize("bad", ["close = 'Infinity'", "open = 1e308, high = 1e308, low = 1e308, close = 1e308"], ids=["inf", "huge"])
def test_rules_v9_is_left_as_it_was(world, bad):
    """Not a promise that it is right: v0..v9 stay byte-identical, the NAV of that bar included (no recorded run has such a bar)."""
    set_bar(world, "BBB3", DAY, bad)
    out = run(world.s, None, rules=xr.RULES_V9)
    assert not np.isfinite(out.engine.timeseries["equity"].loc[DAY]).all()
    assert ap.PRICE_NONFINITE_CODE not in codes(out)


# --- messages -----------------------------------------------------------------------------------------------------------------------------

def test_the_incompatible_message_says_the_asset_may_stay_eligible(world):
    """A4: with a score of missing = available the factor counts as absent and the asset stays; the text no longer says it has no data."""
    from tests.integration.test_attribute_value_types import ledger_row
    ratings(world)
    stored(world, "CCC3", "rating", num=2.0)
    ledger_row(world, "BBB3", "signal", "2015-01-02", "x", "2015-01-02")
    for symbol, value in (("AAA3", 1.0), ("CCC3", 2.0), ("DDD3", 3.0)):
        stored(world, symbol, "signal", num=value)
    uni = {"type": "dynamic", "rebalance": "M", "ranking": {"criterion": "score", "select": "top", "n": 4, "score": {
        "factors": [{"name": "attribute:rating", "orientation": 1}, {"name": "attribute:signal", "orientation": 1}],
        "missing": "available", "min_assets": 3}}}
    out = run(world.s, uni)
    assert "BBB3" in selection(out, "2018-05-01")["members"]              # stays, by its other factor
    message = warning(out, ap.INCOMPATIBLE_CODE)["message"]
    assert "has no data" not in message and "unless the criterion resolves without it" in message and "missing = available" in message


# --- mutations: the checks above fail for the right reason -----------------------------------------------------------------------------

def test_mutation_reading_the_stored_infinity_fails_the_check(world, monkeypatch):
    """A row value read as it is stored: inf ranks first."""
    real = ap._row_values

    def mutant(d):
        out = real(d)
        out[d["value_nonfinite"].to_numpy() == "inf"] = math.inf
        return out

    monkeypatch.setattr(ap, "_row_values", mutant)
    ratings(world)
    stored(world, "CCC3", "rating", num=math.inf)
    assert selection(run(world.s, TOP1), "2018-05-01")["members"] == ["CCC3"]


def test_mutation_an_older_row_instead_of_no_value_fails_the_check(world, monkeypatch):
    real = ap._chosen

    def mutant(d, known, days, decisions):
        keep = d["value_nonfinite"].to_numpy() == ""
        chosen, usable = real(d[keep].reset_index(drop=True), known[keep], days, decisions)
        return np.flatnonzero(keep)[chosen], usable

    monkeypatch.setattr(ap, "_chosen", mutant)
    stored(world, "AAA3", "rating", num=5.0)
    stored(world, "AAA3", "rating", num=math.inf, valid_from="2018-01-02", known="2018-01-02")
    assert members(run(world.s, ANY))["2018-02-01"] == ["AAA3"]


def test_mutation_without_the_finite_gate_the_infinite_inputs_return(world, monkeypatch):
    monkeypatch.setattr(xr, "nonfinite_excluded", lambda version: False)
    _zero_21_bars_before(world, "BBB3", "2018-05-01")
    assert selection(run(world.s, MOM), "2018-05-01")["members"] == ["BBB3"]            # the criterion
    set_bar(world, "CCC3", DAY, "close = 'Infinity'")
    assert not np.isfinite(run(world.s, None).engine.timeseries["equity"]).all()        # the bar


def test_mutation_without_the_guard_the_overflow_reaches_the_nav(world, monkeypatch):
    from lmf_quant.backtest.runner import BacktestRunner
    monkeypatch.setattr(BacktestRunner, "_check_finite_nav", staticmethod(lambda *a: None))
    set_bar(world, "BBB3", DAY, "open = 1e308, high = 1e308, low = 1e308, close = 1e308")
    assert not np.isfinite(run(world.s, None).engine.timeseries["equity"]).all()
