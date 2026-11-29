"""B4.0.2 A1 (decision of the user, rules_v10): the register (``assets.asset_class``) has no history, so it is no evidence of what was known.

Acceptance: no current register value projected back without historical evidence; a change of the current register changes no past
decision. Before the first proved row, after its valid_to and for a listing with no row the class is unknown: ``no data: asset_class``,
excluded, ``not_in`` included. Only a continuous future is one by construction. rules_v0..v9 keep their reading. SYNTHETIC data."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.runner import BacktestRunner, ContinuousAsset
from lmf_quant.core.enums import AssetClass, InstrumentType
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Backtest, DataProvider, DatasetSnapshot, Experiment
from lmf_quant.research.factor_study import run_factor_study
from lmf_quant.services import experiments as svc
from lmf_quant.services import instruments as ins
from lmf_quant.services.universes import import_attributes
from lmf_quant.universe.config import UniverseConfig
from tests.integration.test_attributes_pit_runs import (
    SRC,
    SYMS,
    _bars,
    _study,
    cfg,
    codes,
    csv,
    evidenced,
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
ETF = filt("asset_class", ("etf",))
EQUITY = filt("asset_class", ("equity",))
NOT_ETF = {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "asset_class", "op": "not_in", "value": ["etf"]}]}
NOT_FUND = {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "asset_class", "op": "not_in", "value": ["fund"]}]}
NEUTRAL = {"type": "dynamic", "rebalance": "M", "ranking": {"criterion": "score", "select": "top", "n": 2, "score": {
    "factors": [{"name": "momentum", "window": 21, "skip": 0}], "neutralize_groups": "asset_class", "min_assets": 3}}}
ELIGIBLE_SCORE = {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "asset_class", "op": "in", "value": ["etf", "equity"]}],
                  "ranking": {"criterion": "score", "select": "top", "n": 2, "score": {
                      "factors": [{"name": "momentum", "window": 21, "skip": 0}], "min_assets": 3}}}
PATHS = {"in": ETF, "not_in": NOT_FUND, "neutralize": NEUTRAL, "filter_and_score": ELIGIBLE_SCORE}
AS_OF = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1)).isoformat()      # after the imports of a test: one state for every run of it


def selection(out, day: str) -> dict:
    return next(x for x in out.backtest.data_snapshot["universe"]["selections"] if x["date"][:10] == day)


def warning(out, code: str = "asset_class_unknown") -> dict:
    return next(w for w in out.warnings if w["code"] == code)


def row_of(out, symbol: str) -> dict:
    return next(r for r in warning(out)["rows"] if r["symbol"] == symbol)


def bits(df: pd.DataFrame) -> tuple:
    return tuple(df.columns), df.index.asi8.tobytes(), df.to_numpy(dtype="float64").tobytes()


def assert_same_run(a, b) -> None:
    """Selections, weights, quantities and the whole time series: the same bits."""
    assert a.backtest.data_snapshot["universe"]["selections"] == b.backtest.data_snapshot["universe"]["selections"]
    for name in ("weights", "quantities", "timeseries"):
        assert bits(getattr(a.engine, name)) == bits(getattr(b.engine, name)), name


def patch_register(world, **classes) -> None:
    for symbol, value in classes.items():
        world.assets[symbol].asset_class = value
    world.s.flush()


def proved_rows(world) -> None:
    """A history: AAA3, BBB3 and CCC3 known in the middle of the period (etf, equity, etf); DDD3 has none."""
    import_attributes(world.s, csv(evidenced("AAA3", "asset_class", "2016-01-04", "etf", "2018-05-10"),
                                   evidenced("BBB3", "asset_class", "2016-01-04", "equity", "2017-03-10"),
                                   evidenced("CCC3", "asset_class", "2016-01-04", "etf", "2017-08-10")), "registry")


# --- the example of the decision ---------------------------------------------------------------------------------------------------

def test_a1_example_register_etf_today_row_etf_known_later(world):
    """The register says etf today; a row says etf, known on 2018-05-10. The decision of 2018-05-01 has no class: excluded."""
    patch_register(world, AAA3="etf")
    import_attributes(world.s, csv(evidenced("AAA3", "asset_class", "2016-01-04", "etf", "2018-05-10")), "registry")
    out = run(world.s, ETF)
    sel = selection(out, "2018-05-01")
    assert sel["members"] == [] and "AAA3" in sel["excluded"]["no data: asset_class"]["symbols"]
    assert "filter asset_class in ['etf']" not in sel["excluded"]
    assert selection(out, "2018-06-01")["members"] == ["AAA3"]
    assert out.engine.weights["AAA3"].loc[:"2018-06-01"].eq(0).all() and out.engine.weights["AAA3"].loc["2018-06-04"] > 0
    row = row_of(out, "AAA3")
    assert row["has_history"] is False and row["first_decision"] == "2016-01-01" and row["last_decision"] == "2018-05-01"
    assert row["decisions_without_class"] == sum("2016-01-01" <= d < "2018-05-10" for d in members(out))
    w = warning(out)
    assert w["level"] == "warning" and "NOT used" in w["message"] and "AAA3" in w["message"]
    assert "universe_classification_unbounded" not in codes(out)


def test_not_in_does_not_keep_an_unknown_asset(world):
    """``not_in`` on an unknown class: excluded, never a pass; no class is invented to keep an asset eligible."""
    import_attributes(world.s, csv(evidenced("AAA3", "asset_class", "2016-01-04", "equity", "2018-05-10")), "registry")
    out = run(world.s, NOT_ETF)
    assert selection(out, "2018-05-01")["members"] == []
    assert selection(out, "2018-05-01")["excluded"]["no data: asset_class"]["count"] == 4
    assert selection(out, "2018-06-01")["members"] == ["AAA3"]
    assert sorted(selection(out, "2018-06-01")["excluded"]["no data: asset_class"]["symbols"]) == ["BBB3", "CCC3", "DDD3"]


def test_after_valid_to_the_class_is_unknown_and_the_register_does_not_return(world):
    import_attributes(world.s, b"symbol,attribute,valid_from,valid_to,value,available_at,availability_evidence\n"
                               b"AAA3,asset_class,2015-01-02,2018-03-31,equity,2015-01-02,doc\n", "registry")
    out = run(world.s, EQUITY)
    assert "AAA3" in selection(out, "2018-03-01")["members"]
    assert selection(out, "2018-04-02")["members"] == []
    assert "AAA3" in selection(out, "2018-04-02")["excluded"]["no data: asset_class"]["symbols"]
    assert row_of(out, "AAA3")["first_decision"] == "2018-04-02" and row_of(out, "AAA3")["has_history"] is True


def test_a_listing_without_rows_is_unknown_for_its_whole_life(world):
    out = run(world.s, EQUITY)
    assert all(not m for m in members(out).values())
    assert {r["symbol"] for r in warning(out)["rows"]} == set(SYMS)
    assert all(r["has_history"] is False for r in warning(out)["rows"])


def test_a_row_of_another_type_is_incompatible_not_unknown(world):
    """The class known is a number: said by ``attribute_value_incompatible``; the unknown warning does not repeat those decisions."""
    from tests.integration.test_attribute_value_types import ledger_row
    from lmf_quant.database.models import AssetAttributeVersion
    ledger_row(world, "AAA3", "asset_class", "2015-01-02", "x", "2015-01-02")
    row = world.s.query(AssetAttributeVersion).one()
    row.value_text, row.value_num = None, 7.0
    world.s.flush()
    out = run(world.s, EQUITY)
    assert "incompatible_value: asset_class" in selection(out, "2018-05-01")["excluded"]
    assert "AAA3" not in {r["symbol"] for r in warning(out)["rows"]}


# --- the warning: only what a decision of the run really meets -----------------------------------------------------------------------

def test_no_warning_when_every_decision_has_a_class(world):
    import_attributes(world.s, csv(*[evidenced(t, "asset_class", "2015-01-02", "equity", "2015-01-02") for t in SYMS]), "registry")
    out = run(world.s, EQUITY)
    assert "asset_class_unknown" not in codes(out)
    assert members(out)["2018-05-01"] == sorted(SYMS)
    assert out.backtest.data_snapshot["universe"]["classification"]["asset_class"]["decisions_without_class"] == {}


def test_no_warning_when_the_universe_does_not_read_the_class(world):
    out = run(world.s, {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "price", "op": ">", "value": 0}]})
    assert "asset_class_unknown" not in codes(out) and "classification" not in out.backtest.data_snapshot["universe"]


def test_decisions_before_the_period_and_before_a_listing_trades_are_not_counted(world):
    """Warm-up selections that reach nothing, and dates the candidate does not trade: the unknown class changed nothing there."""
    s = world.s
    prov = s.query(DataProvider).filter_by(code="csv").one()
    sec = ins.ensure_security(s, isin="BRLATEACNOR9", name="late (synthetic)", source=SRC)
    late = ins.create_listing(s, ticker="LATE3", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                              instrument_type_source=SRC, security=sec, listed_at=date(2019, 3, 1), delisted_at=None,
                              provider_id=prov.id, provider_symbol="LATE3")
    late.asset_class = AssetClass.EQUITY.value
    bars = _bars(7)
    repo.upsert_bars(s, late.id, "1d", prov.id, bars[bars.index >= pd.Timestamp("2019-03-01", tz="UTC")])
    s.flush()
    r = runner(s)
    out = r.run(cfg(EQUITY, start="2018-01-02", end="2020-12-30").model_copy(update={"assets": [*SYMS, "LATE3"]}), persist=False)
    assert row_of(out, "LATE3")["first_decision"] == "2019-03-01"
    assert row_of(out, "AAA3")["first_decision"] == "2018-01-01"
    assert row_of(out, "LATE3")["decisions_without_class"] < row_of(out, "AAA3")["decisions_without_class"]


# --- an empty universe says why, and stays in cash ----------------------------------------------------------------------------------

def test_a_universe_empty_because_of_this_says_why_and_stays_in_cash(world):
    out = run(world.s, EQUITY)
    assert {"asset_class_unknown", "universe_empty", "universe_attribute_missing"} <= codes(out)
    assert "no data: asset_class" in warning(out, "universe_empty")["message"]
    assert "stays in cash" in warning(out, "universe_empty")["message"]
    assert out.engine.weights.eq(0).all().all() and len(out.engine.orders) == 0
    assert out.engine.timeseries["equity"].eq(100000.0).all()
    bt = runner(world.s).run(cfg(EQUITY), persist=True).backtest
    world.s.flush()
    assert bt.id is not None and world.s.get(Backtest, bt.id).status == "completed"


def test_a_factor_study_with_no_class_answers_data_not_available_and_says_why(world):
    res = run_factor_study(runner(world.s), cfg(None), _study({"factors": [{"name": "momentum", "window": 21, "skip": 0}],
                                                               "neutralize_groups": "asset_class", "min_assets": 3}))
    assert res["status"] == "DATA NOT AVAILABLE"
    assert any(w["code"] == "asset_class_unknown" for w in res["warnings"])
    assert res["classification"]["asset_class"]["listings_without_history"] == sorted(SYMS)


# --- a change of the register changes no past decision --------------------------------------------------------------------------------

@pytest.mark.parametrize("history", [True, False], ids=["with_history", "without_history"])
@pytest.mark.parametrize("path", list(PATHS))
def test_a_patch_of_the_register_changes_nothing_bit_exact(world, path, history):
    """Same as_of, the register changed after the run: the same selections, weights and NAV, to the bit, and the same warnings."""
    if history:
        proved_rows(world)
    before = run(world.s, PATHS[path], as_of=AS_OF)
    if history:
        assert any(m for m in members(before).values())         # the check bites: something is selected
    patch_register(world, AAA3="fund", BBB3="etf", CCC3="etf", DDD3="crypto")
    after = run(world.s, PATHS[path], as_of=AS_OF)
    assert_same_run(before, after)
    assert [w for w in before.warnings if w["code"] == "asset_class_unknown"] == [w for w in after.warnings if w["code"] == "asset_class_unknown"]
    assert (before.backtest.data_snapshot["universe"]["classification"]
            == after.backtest.data_snapshot["universe"]["classification"])


def test_a_patch_of_the_register_changes_no_factor_study(world):
    proved_rows(world)
    import_attributes(world.s, csv(evidenced("CCC3", "asset_class", "2016-01-04", "etf", "2016-01-04"),
                                   evidenced("DDD3", "asset_class", "2016-01-04", "equity", "2016-01-04")), "registry")
    study = _study({"factors": [{"name": "momentum", "window": 21, "skip": 0}], "neutralize_groups": "asset_class", "min_assets": 3})
    r = lambda: run_factor_study(runner(world.s, knowledge_as_of=AS_OF), cfg(None), study)     # noqa: E731
    before = r()
    assert any(p.get("scored") for p in before["periods"])
    patch_register(world, AAA3="fund", BBB3="fund", CCC3="fund", DDD3="fund")
    after = r()
    assert before["periods"] == after["periods"] and before["classification"] == after["classification"]


def test_the_register_is_not_even_handed_to_the_universe(world):
    """Second line: nothing downstream can read it, whichever panel asks."""
    proved_rows(world)
    r = runner(world.s)
    seen = {}
    real = r.universe_inputs

    def spy(*a, **k):
        inp = real(*a, **k)
        seen["static"] = inp.static
        return inp

    r.universe_inputs = spy
    r.run(cfg(ETF), persist=False)
    assert seen["static"] and all(v["asset_class"] is None for v in seen["static"].values())


def _delisted_during_the_run(world) -> None:
    from sqlalchemy import text
    a = world.assets["BBB3"]
    a.delisted_at, a.is_active = date(2019, 6, 28), False
    world.s.execute(text("DELETE FROM price_bars WHERE asset_id = :a AND ts::date > '2019-06-28'"), {"a": a.id})
    world.s.flush()
    world.s.expire_all()


def test_a_patch_to_fixed_income_does_not_change_the_mechanics_of_a_listing(world):
    """Redemption at the delisting: read from the listing's instrument type, which the PATCH of the register does not touch. Up to rules_v9 the
    same PATCH does change weights and NAV (pinned below: their reading stays)."""
    _delisted_during_the_run(world)
    before = run(world.s, None, as_of=AS_OF, price_adjustment="cash_income")
    patch_register(world, BBB3="fixed_income")
    after = run(world.s, None, as_of=AS_OF, price_adjustment="cash_income")
    assert bits(before.engine.weights) == bits(after.engine.weights) and bits(before.engine.timeseries) == bits(after.engine.timeseries)
    assert "delisted" in codes(after)


def test_rules_v9_keeps_reading_fixed_income_from_the_register(world):
    _delisted_during_the_run(world)
    before = run(world.s, None, rules=xr.RULES_V9, price_adjustment="cash_income")
    patch_register(world, BBB3="fixed_income")
    after = run(world.s, None, rules=xr.RULES_V9, price_adjustment="cash_income")
    assert bits(before.engine.timeseries) != bits(after.engine.timeseries) and "delisted" not in codes(after)


def test_a_paper_account_reads_the_same_rule_and_reconciles(world):
    """An existing account: the same panel. No class until the row is known, a warning in its events, no effect of a PATCH on the reconciliation."""
    from sqlalchemy import select

    from lmf_quant.data.registry import ProviderRegistry
    from lmf_quant.data.service import MarketDataService
    from lmf_quant.database.models import PaperEvent, PaperNav
    from lmf_quant.services import paper
    from tests.integration.test_attributes_pit_runs import TODAY

    s = world.s
    data = MarketDataService(s, ProviderRegistry([]), today=TODAY)
    import_attributes(s, csv(evidenced("AAA3", "asset_class", "2016-01-04", "equity", "2021-04-10")), "registry")
    acct = paper.create_account(s, "class", cfg(EQUITY, start="2021-01-04", end="2022-12-30", price_adjustment="cash_income", fractional_shares=False))
    assert paper.advance(s, acct.id, date(2021, 6, 30), data)["status"] == "advanced"
    patch_register(world, AAA3="etf", BBB3="etf")
    navs = {n.ts.date().isoformat(): n.positions for n in s.scalars(select(PaperNav).where(PaperNav.account_id == acct.id))}
    assert not any(v for d, v in navs.items() if d <= "2021-05-03") and any(v for d, v in navs.items() if d >= "2021-05-05")
    blob = [e.payload for e in s.scalars(select(PaperEvent).where(PaperEvent.account_id == acct.id, PaperEvent.type == "data_warnings"))]
    assert any(w["code"] == "asset_class_unknown" for p in blob for w in p["warnings"])
    out = paper.reconcile(s, acct.id, data)
    assert next(c for c in out["checks"] if c["check"] == "paper = backtest")["ok"]


def test_a_continuous_future_is_a_future_by_construction(world):
    """The one structural exception (no row can exist: it is built at run time, has no listing)."""
    idx = pd.bdate_range("2020-01-01", "2020-03-31", tz="UTC")
    spec_ = type("Spec", (), {"underlying": "ZZ", "roll_rule": "x", "price_adjustment": "none", "venue": "bvmf"})
    fut = ContinuousAsset("ZZ1", spec_)
    ucfg = UniverseConfig.model_validate(EQUITY)
    warnings: list = []
    panel, rec = BacktestRunner._asset_class_known(
        runner(world.s), ucfg, cfg(EQUITY, start="2020-01-02", end="2020-03-31"), [fut, world.assets["AAA3"]], idx, ["ZZ1", "AAA3"],
        pd.DataFrame(True, index=idx, columns=["ZZ1", "AAA3"]), warnings, {"AAA3": pd.DataFrame(columns=["attribute"])}, None)
    assert panel["ZZ1"].eq("future").all() and panel["AAA3"].isna().all()
    assert rec["asset_class"]["continuous_futures"] == ["ZZ1"] and rec["asset_class"]["listings_without_history"] == ["AAA3"]
    assert [r["symbol"] for r in warnings[0]["rows"]] == ["AAA3"]
    json.dumps(rec, allow_nan=False)


# --- reproduction and snapshot ---------------------------------------------------------------------------------------------------

def test_replay_of_a_snapshot_is_exact_and_a_live_reproduction_states_the_register_changed(world):
    """A live reproduction: the numbers do not move; the asset reference is hashed in the snapshot, so it reports the register as changed
    (the shape of the hash stays). Backtest.dataset_hash is a hash of the bars: it does not move."""
    s = world.s
    proved_rows(world)
    orig = execute(s, svc.create(s, spec(ETF), "class"))
    assert orig.status == "succeeded", orig.error
    assert orig.results["display"]["asset_class_unknown"][0]["rows"]
    bt = s.get(Backtest, orig.backtest_id)
    patch_register(world, AAA3="fund", BBB3="etf", CCC3="etf")
    snap = run_queued(s, s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id))
    assert snap.status == "succeeded" and snap.reproduction["exact"], snap.reproduction["result_differences"][:3]
    live = run_queued(s, s.get(Experiment, svc.reproduce(s, orig.id, "live").id))
    assert live.status == "succeeded", live.error
    assert live.reproduction["results_identical"], live.reproduction["result_differences"][:3]
    assert any(c["key"].startswith("asset:AAA3") for c in live.reproduction["dataset_changes"])
    assert s.get(Backtest, live.backtest_id).dataset_hash == bt.dataset_hash
    assert s.get(DatasetSnapshot, live.dataset_snapshot_id).id != s.get(DatasetSnapshot, orig.dataset_snapshot_id).id
    assert ({k: v for k, v in s.get(Backtest, live.backtest_id).data_snapshot["universe"].items() if k == "selections"}
            == {k: v for k, v in bt.data_snapshot["universe"].items() if k == "selections"})


# --- rules_v9 reads as before --------------------------------------------------------------------------------------------------------

def test_v9_keeps_the_register_of_a_listing_without_history(world):
    out = run(world.s, EQUITY, rules=xr.RULES_V9)
    assert members(out)["2018-05-01"] == sorted(SYMS)
    assert "universe_classification_unbounded" in codes(out) and "asset_class_unknown" not in codes(out)
    rec = out.backtest.data_snapshot["universe"]["classification"]["asset_class"]
    assert rec["unbounded"] == sorted(SYMS) and rec["point_in_time"] == [] and "UNBOUNDED" in rec["rule"]
    info = warning(out, "universe_classification_unbounded")
    assert info["level"] == "info" and info["message"].startswith("asset_class of 4 candidate(s) has no point-in-time history")
    patch_register(world, AAA3="etf")                            # a correction for the listing's whole life, as recorded
    assert members(run(world.s, ETF, rules=xr.RULES_V9))["2018-05-01"] == ["AAA3"]


def test_v9_universe_empty_text_is_the_recorded_one(world):
    out = run(world.s, ETF, rules=xr.RULES_V9)
    msg = warning(out, "universe_empty")["message"]
    assert msg.startswith("The universe had no member on") and "Exclusions on those dates" not in msg


# --- mutations: the checks above fail for the right reason ------------------------------------------------------------------------------

def _fills_from_the_register(monkeypatch) -> None:
    """The reading of B4.0.1: the register until a row is valid and known."""
    real = BacktestRunner._asset_class_known

    def mutant(self, ucfg, cfg_, assets, full_index, symbols, live, warnings, ledger, pit_panel):
        panel, rec = real(self, ucfg, cfg_, assets, full_index, symbols, live, warnings, ledger, pit_panel)
        for a in assets:
            panel[a.symbol] = panel[a.symbol].where(panel[a.symbol].notna(), a.asset_class)
        return panel, rec

    monkeypatch.setattr(BacktestRunner, "_asset_class_known", mutant)


@pytest.mark.parametrize("path", list(PATHS))
def test_mutation_register_fill_breaks_the_bit_exact_check(world, monkeypatch, path):
    proved_rows(world)
    _fills_from_the_register(monkeypatch)
    before = run(world.s, PATHS[path], as_of=AS_OF)
    patch_register(world, AAA3="fund", BBB3="etf", CCC3="etf", DDD3="crypto")
    with pytest.raises(AssertionError):
        assert_same_run(before, run(world.s, PATHS[path], as_of=AS_OF))


def test_mutation_register_fill_breaks_the_example(world, monkeypatch):
    patch_register(world, AAA3="etf")
    import_attributes(world.s, csv(evidenced("AAA3", "asset_class", "2016-01-04", "etf", "2018-05-10")), "registry")
    _fills_from_the_register(monkeypatch)
    assert selection(run(world.s, ETF), "2018-05-01")["members"] == ["AAA3"]    # the leak the rule closes


def test_the_mask_of_the_warning_is_what_a_selection_would_consider():
    """The mask is the panel the selection itself uses (not a copy of its rule)."""
    idx = pd.bdate_range("2020-01-01", "2020-02-28", tz="UTC")
    from lmf_quant.universe.engine import trading_panel
    present = pd.DataFrame({"A": np.r_[np.ones(10), np.zeros(len(idx) - 10)].astype(bool)}, index=idx)
    t = trading_panel(UniverseConfig.model_validate({**EQUITY, "stale_bars": 5}), present)
    assert t["A"].iloc[:14].all() and not t["A"].iloc[15:].any()
