"""B4 phase 0 F0.3 (parts B, C, D): imported attributes through the real runner, under rules_v10.

Every path that reaches a decision is gated (filter, ranking, factor score, neutralization groups, derived criteria, asset_class,
factor study); the import is append-only; a value is used only when known at the decision (close of t, T+1); a later correction
never changes what was known; truncation and future rows leave earlier decisions identical; the warning and the provenance
are in the run, in the experiment and in the snapshot; rules_v9 reads as before. Tickers and values are SYNTHETIC."""

from __future__ import annotations

from datetime import UTC, date, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import inspect, select, text

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import AssetClass, InstrumentType
from lmf_quant.core.errors import DataQualityError, ValidationError
from lmf_quant.data import attribute_pit as ap
from lmf_quant.data.availability import bar_instants
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.data.snapshots import RecordingMarketData, build_manifest
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import (
    AssetAttribute,
    AssetAttributeVersion,
    Backtest,
    DataProvider,
    DatasetSnapshot,
    Experiment,
    PaperEvent,
    PaperNav,
)
from lmf_quant.factors.config import ScoreConfig
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.research.factor_study import FactorStudy, run_factor_study
from lmf_quant.services import experiments as svc
from lmf_quant.services import instruments as ins
from lmf_quant.services import paper
from lmf_quant.services.universes import attribute_history, attribute_summary, import_attributes
from tests.comparison import assert_identical_bits
from tests.integration.test_corporate_actions_ledger import _alembic, scratch_db  # noqa: F401  (fixture)

pytestmark = pytest.mark.integration
SRC = "test fixture (synthetic)"
TODAY = date(2026, 9, 1)
SYMS = ("AAA3", "BBB3", "CCC3", "DDD3")
HEAD = b"symbol,attribute,valid_from,value,available_at,availability_evidence\n"
DOC = "gazette (synthetic)"


def _bars(seed: int) -> pd.DataFrame:
    days = pd.bdate_range("2015-01-02", "2022-12-30", tz="UTC")
    rng = np.random.default_rng(seed)
    c = 20 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, len(days))))
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "adj_close": np.nan,
                         "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0}, index=days)


@pytest.fixture
def world(db_session, tmp_path, monkeypatch):
    monkeypatch.setattr(svc, "snapshots_root", lambda: tmp_path)
    s = db_session
    prov = DataProvider(code="csv", name="CSV import")
    s.add(prov)
    s.flush()
    assets = {}
    for k, t in enumerate(SYMS):
        sec = ins.ensure_security(s, isin=f"BR{t}ACNOR{k}", name=f"{t} Co (synthetic)", source=SRC)
        a = ins.create_listing(s, ticker=t, venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                               instrument_type_source=SRC, security=sec, listed_at=date(2015, 1, 2), delisted_at=None,
                               provider_id=prov.id, provider_symbol=t)
        a.asset_class = AssetClass.EQUITY.value
        repo.upsert_bars(s, a.id, "1d", prov.id, _bars(k))
        assets[t] = a
    s.flush()
    return SimpleNamespace(s=s, root=tmp_path, assets=assets)


def filt(criterion="sector", value=("energy",)) -> dict:
    return {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": criterion, "op": "in", "value": list(value)}]}


def cfg(universe, start="2016-01-04", end="2021-12-30", **extra) -> BacktestConfig:
    return BacktestConfig.model_validate({
        "assets": list(SYMS), "strategy": "BUY_AND_HOLD", "parameters": {}, "start_date": start, "end_date": end,
        "initial_capital": 100000, "commission": 0.0005, "slippage": 0.0005, "currency": "BRL", "risk_free": 0.0,
        "fractional_shares": True, "portfolio": {"method": "equal_weight", "rebalance": "M"}, "universe": universe, **extra})


def runner(s, **kw) -> BacktestRunner:
    return BacktestRunner(s, MarketDataService(s, ProviderRegistry([]), today=TODAY), **kw)


def run(s, universe, rules=None, as_of=None, **extra):
    return runner(s, execution_rules=rules, knowledge_as_of=as_of).run(cfg(universe, **extra), persist=False)


def members(out) -> dict[str, list[str]]:
    return {x["date"][:10]: x["members"] for x in out.backtest.data_snapshot["universe"]["selections"]}


def csv(*rows) -> bytes:
    return HEAD + "".join(",".join(r) + "\n" for r in rows).encode()


def evidenced(symbol, attribute, valid_from, value, available) -> tuple:
    return (symbol, attribute, valid_from, value, available, DOC)


def unknown(symbol, attribute, valid_from, value) -> tuple:
    return (symbol, attribute, valid_from, value, "", "")


def codes(out) -> set[str]:
    return {w["code"] for w in out.warnings}


def identical_until(a, b, cut: str) -> None:
    """Selections (equal lists) and the weights and equity up to ``cut`` carry the same bits (float64 bytes, labels, columns)."""
    ma, mb = members(a), members(b)
    days = [d for d in ma if d <= cut]
    assert days and all(ma[d] == mb[d] for d in days), [d for d in days if ma[d] != mb[d]][:3]
    wa, wb = a.engine.weights.loc[:cut], b.engine.weights.loc[:cut]
    assert_identical_bits(wa, wb[wa.columns], "weights")
    ea, eb = a.engine.timeseries["equity"].loc[:cut], b.engine.timeseries["equity"].loc[:cut]
    assert_identical_bits(ea, eb, "equity")


# --- block, override, provenance -------------------------------------------------------------------------------------------

def test_new_run_refuses_an_attribute_without_verifiable_availability(world):
    import_attributes(world.s, csv(unknown("AAA3", "sector", "2016-01-04", "Energy")), "registry")
    with pytest.raises(DataQualityError, match="attributes_not_pit") as exc:
        run(world.s, filt())
    errs = exc.value.errors["AAA3"]
    assert errs[0]["type"] == "attributes_not_pit" and errs[0]["date"] == "2016-01-04" and errs[0]["attribute"] == "sector"
    assert errs[0]["availability_status"] == "unknown" and "no available_at" in errs[0]["detail"]
    assert exc.value.payload()["override_field"] == "attributes_pit_override"
    assert exc.value.payload()["override_fields"] == ["attributes_pit_override"]


def test_a_claim_without_a_document_is_not_proof(world):
    import_attributes(world.s, csv(("AAA3", "sector", "2016-01-04", "Energy", "2016-01-04", "")), "registry")
    with pytest.raises(DataQualityError) as exc:
        run(world.s, filt())
    assert exc.value.errors["AAA3"][0]["availability_status"] == "declared"


def test_override_runs_under_the_stated_assumption_with_the_warning(world):
    """With the override an unknown row reads as rules_v9 read it (known from valid_from): the assumption is stated, recorded."""
    import_attributes(world.s, csv(unknown("AAA3", "sector", "2017-03-01", "Energy"), unknown("BBB3", "sector", "2017-03-01", "Banks")),
                      "registry")
    out = run(world.s, filt(), attributes_pit_override=True)
    legacy = run(world.s, filt(), rules=xr.RULES_V9)
    assert members(out)["2017-03-01"] == ["AAA3"] and members(out)["2017-02-01"] == []
    assert members(out) == members(legacy)
    w = next(x for x in out.warnings if x["code"] == "attributes_not_pit")
    assert w["level"] == "warning" and "ASSUMPTION" in w["message"] and "AAA3: sector" in w["message"]
    rec = out.backtest.data_snapshot["universe"]["attributes_pit"]
    assert rec["point_in_time"] is False and rec["assumed_known"] is True and rec["rule"] == "available_at_v2"
    assert rec["not_pit"]["AAA3"][0]["attribute"] == "sector"
    assert rec["attributes"]["sector"]["unknown"] == 2 and rec["attributes"]["sector"]["source_kinds"] == ["manual_import"]
    assert "attributes_not_pit" not in codes(legacy)


def test_reproduction_warns_instead_of_stopping(world):
    import_attributes(world.s, csv(unknown("AAA3", "sector", "2017-03-01", "Energy")), "registry")
    out = runner(world.s, reproduction=True).run(cfg(filt()), persist=False)
    assert "attributes_not_pit" in codes(out)
    assert out.backtest.data_snapshot["universe"]["attributes_pit"]["assumed_known"] is True


def test_a_row_the_platform_received_before_the_decisions_is_proved_by_imported_at(world):
    """Forward collection: imported on 2016-01-04, every decision after it: no block, used from that instant on."""
    t0 = datetime(2017, 6, 1, 12, 0, tzinfo=UTC)
    import_attributes(world.s, csv(unknown("AAA3", "sector", "2017-06-01", "Energy")), "registry", imported_at=t0)
    out = run(world.s, filt())
    assert "attributes_not_pit" not in codes(out)
    assert out.backtest.data_snapshot["universe"]["attributes_pit"]["point_in_time"] is True
    assert members(out)["2017-06-01"] == ["AAA3"]       # imported at 12:00 UTC, before that day's close


def test_only_the_attributes_the_criteria_read_count(world):
    import_attributes(world.s, csv(evidenced("AAA3", "sector", "2016-01-04", "Energy", "2016-01-04"),
                                   unknown("AAA3", "other", "2016-01-04", "x")), "registry")
    out = run(world.s, filt())
    assert "attributes_not_pit" not in codes(out)
    assert out.backtest.data_snapshot["universe"]["attributes_pit"]["criteria_attributes"] == ["sector"]


def test_a_price_only_universe_does_not_read_the_ledger(world):
    import_attributes(world.s, csv(unknown("AAA3", "sector", "2016-01-04", "Energy")), "registry")
    out = run(world.s, {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "price", "op": ">", "value": 0}]})
    assert "attributes_pit" not in out.backtest.data_snapshot["universe"] and "attributes_not_pit" not in codes(out)


def test_no_attribute_rows_is_data_not_available_not_a_block(world):
    out = run(world.s, filt())
    assert "universe_attribute_missing" in codes(out) and "attributes_not_pit" not in codes(out)
    assert out.backtest.data_snapshot["universe"]["attributes_pit"]["attributes"] == {}


# --- prospective collection (the strict reading loses no decision worth a stop) ----------------------------------------------

def _import_all(s, valid_from, imported_at) -> None:
    import_attributes(s, csv(*[unknown(t, "sector", valid_from, "Energy") for t in SYMS]), "collector", imported_at=imported_at)


def test_row_imported_right_after_the_close_of_a_selection_does_not_block(world):
    """Collected the same evening (22:30 UTC, after the B3 close of 2021-03-01, a selection bar): nothing to refuse, in any window.
    The decision of 03-01 did not have it, as it would not have live; the next one does."""
    _import_all(world.s, "2021-03-01", datetime(2021, 3, 1, 22, 30, tzinfo=UTC))
    for start in ("2021-01-04", "2021-03-02"):
        out = run(world.s, filt(), start=start, end="2021-12-30")
        assert "attributes_not_pit" not in codes(out)
        assert members(out)["2021-04-01"] == sorted(SYMS)
    assert members(run(world.s, filt(), start="2021-01-04", end="2021-12-30"))["2021-03-01"] == []


def test_row_imported_inside_the_period_with_no_decision_before_it_does_not_block(world):
    """Valid from 2021-03-02, imported on 03-20: no selection between them. No effect before the import, nothing lost."""
    _import_all(world.s, "2021-03-02", datetime(2021, 3, 20, tzinfo=UTC))
    out = run(world.s, filt(), start="2021-01-04", end="2021-12-30")
    assert "attributes_not_pit" not in codes(out) and members(out)["2021-04-01"] == sorted(SYMS)
    assert out.backtest.data_snapshot["universe"]["attributes_pit"]["point_in_time"] is True


def test_row_imported_late_that_costs_a_selection_blocks_and_only_then(world):
    """Valid from 2021-03-01, imported on 03-20: the selection of 03-01 would use it. A run starting after that selection has
    nothing to lose (the selection carried in is already after the import)."""
    _import_all(world.s, "2021-03-01", datetime(2021, 3, 20, tzinfo=UTC))
    with pytest.raises(DataQualityError) as exc:
        run(world.s, filt(), start="2021-01-04", end="2021-12-30")
    assert exc.value.errors["AAA3"][0]["first_decision"] == "2021-03-01"
    out = run(world.s, filt(), start="2021-04-15", end="2021-12-30")
    assert "attributes_not_pit" not in codes(out) and members(out)["2021-05-03"] == sorted(SYMS)


# --- one permission per block --------------------------------------------------------------------------------------------------

def _scale_break(world) -> list[str]:
    s = world.s
    prov = s.query(DataProvider).filter_by(code="csv").one()
    sec = ins.ensure_security(s, isin="BRSCALE00001", name="scale (synthetic)", source=SRC)
    a = ins.create_listing(s, ticker="SCAL3", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                           instrument_type_source=SRC, security=sec, listed_at=date(2015, 1, 2), delisted_at=None,
                           provider_id=prov.id, provider_symbol="SCAL3")
    a.asset_class = AssetClass.EQUITY.value
    df = _bars(9)
    jump = df.index >= pd.Timestamp("2018-03-01", tz="UTC")
    df.loc[jump, ["open", "high", "low", "close"]] *= 10
    repo.upsert_bars(s, a.id, "1d", prov.id, df)
    s.flush()
    import_attributes(s, csv(unknown("AAA3", "sector", "2016-01-04", "Energy")), "registry")
    return [*SYMS, "SCAL3"]


def _types(exc) -> set[str]:
    return {e["type"] for errs in exc.value.errors.values() for e in errs}


def test_both_blocks_are_listed_at_once_and_one_permission_never_releases_the_other(world):
    assets = _scale_break(world)
    base = cfg(filt()).model_copy(update={"assets": assets})
    with pytest.raises(DataQualityError) as exc:
        runner(world.s).run(base, persist=False)
    assert _types(exc) == {"scale_break", "attributes_not_pit"}
    assert exc.value.override_fields == ["data_quality_override", "attributes_pit_override"]
    assert "attributes_not_pit" in str(exc.value) and "scale_break" in str(exc.value)
    with pytest.raises(DataQualityError) as exc:
        runner(world.s).run(base.model_copy(update={"data_quality_override": True}), persist=False)
    assert _types(exc) == {"attributes_not_pit"} and exc.value.override_fields == ["attributes_pit_override"]
    with pytest.raises(DataQualityError) as exc:
        runner(world.s).run(base.model_copy(update={"attributes_pit_override": True}), persist=False)
    assert _types(exc) == {"scale_break"} and exc.value.override_fields == ["data_quality_override"]
    out = runner(world.s).run(base.model_copy(update={"data_quality_override": True, "attributes_pit_override": True}), persist=False)
    assert {"data_quality_grave", "attributes_not_pit"} <= codes(out)


def test_a_study_and_a_factor_study_list_both_blocks_too(world):
    assets = _scale_break(world)
    base = cfg(filt()).model_copy(update={"assets": assets}).model_dump(mode="json")
    base.update(strategy="SMA_CROSSOVER", parameters={"fast_period": 10, "slow_period": 60})
    sp = ResearchSpec.model_validate({"config": base, "study": {"type": "sensitivity", "grid": {"fast_period": [5, 10]},
                                                                "metric": "sharpe"}})
    e = svc.create(world.s, sp, "grid")
    svc.submit(world.s, e)
    with pytest.raises(DataQualityError) as exc:
        svc.run(world.s, e.id, workers=1)
    assert _types(exc) == {"scale_break", "attributes_not_pit"}
    import_attributes(world.s, csv(unknown("AAA3", "signal", "2016-01-04", "1")), "registry")
    study = _study({"factors": [{"name": "attribute:signal", "orientation": 1}], "min_assets": 3})
    with pytest.raises(DataQualityError) as exc:
        run_factor_study(runner(world.s), cfg(None).model_copy(update={"assets": assets}), study)
    assert _types(exc) == {"scale_break", "attributes_not_pit"}
    assert {e["attribute"] for e in exc.value.errors["AAA3"] if e["type"] == "attributes_not_pit"} == {"signal"}


def test_the_new_permission_stays_out_of_every_hash():
    base = cfg(filt())
    other = base.model_copy(update={"attributes_pit_override": True})
    assert base.config_hash() == other.config_hash()
    assert "attributes_pit_override" not in base.canonical_json() and "attributes_pit_override" not in other.canonical_json()
    sp = ResearchSpec.model_validate({"config": base.model_dump(mode="json"), "study": {"type": "backtest"}})
    sq = ResearchSpec.model_validate({"config": other.model_dump(mode="json"), "study": {"type": "backtest"}})
    assert sp.spec_hash() == sq.spec_hash()
    # a configuration stored before the field: the same hash
    stored = base.model_dump(mode="json")
    del stored["attributes_pit_override"]
    assert BacktestConfig.model_validate(stored).config_hash() == base.config_hash()


def test_the_error_keeps_its_structure_across_processes():
    import pickle

    exc = pickle.loads(pickle.dumps(DataQualityError("m", {"S": []}, ["attributes_pit_override"])))
    assert exc.errors == {"S": []} and exc.override_fields == ["attributes_pit_override"]
    assert DataQualityError("m").payload()["override_field"] == "data_quality_override"


# --- what an override assumes ----------------------------------------------------------------------------------------------------

def test_override_assumes_only_the_versions_listed_in_the_warning(world):
    """BBB3: an unknown row later corrected by an evidenced version published on 2019-06-17; not listed, so the override does not
    read it from valid_from. CCC3: unknown, listed, assumed."""
    s = world.s
    import_attributes(s, csv(evidenced("AAA3", "sector", "2016-01-04", "Energy", "2016-01-04"),
                             unknown("BBB3", "sector", "2016-01-04", "Energy")), "registry")
    import_attributes(s, csv(evidenced("BBB3", "sector", "2016-01-04", "Energy", "2019-06-17")), "registry")
    strict = run(s, filt())
    assert "BBB3" not in members(strict)["2017-02-01"] and "BBB3" in members(strict)["2019-07-01"]
    assert "attributes_not_pit" not in codes(strict)
    import_attributes(s, csv(unknown("CCC3", "sector", "2016-01-04", "Energy")), "registry")
    with pytest.raises(DataQualityError) as exc:
        run(s, filt())
    assert list(exc.value.errors) == ["CCC3"]
    out = run(s, filt(), attributes_pit_override=True)
    m = members(out)
    assert m["2017-02-01"] == ["AAA3", "CCC3"] and m["2019-07-01"] == ["AAA3", "BBB3", "CCC3"]
    w = next(x["message"] for x in out.warnings if x["code"] == "attributes_not_pit")
    assert "CCC3: sector 2016-01-04 v1" in w and "BBB3" not in w
    assert list(out.backtest.data_snapshot["universe"]["attributes_pit"]["not_pit"]) == ["CCC3"]


# --- existing paper accounts --------------------------------------------------------------------------------------------------

def _paper_config(**extra) -> BacktestConfig:
    return cfg(filt(), start="2021-01-04", end="2022-12-30", price_adjustment="cash_income", fractional_shares=False, **extra)


def test_paper_account_reads_strictly_warns_and_reconciles_after_a_retroactive_import(world):
    """H2: a retroactive import without evidence neither stops ``advance`` nor ``reconcile``, nor changes the past: read from its
    ``imported_at``, the warning is in the account's events. The same import stops a new run."""
    s = world.s
    data = MarketDataService(s, ProviderRegistry([]), today=TODAY)
    acct = paper.create_account(s, "pit", _paper_config())
    assert paper.advance(s, acct.id, date(2021, 3, 31), data)["status"] == "advanced"
    _import_all(s, "2016-01-04", datetime(2021, 4, 10, tzinfo=UTC))      # after the April selection: first used in May
    with pytest.raises(DataQualityError):
        runner(s).run(_paper_config(), persist=False)                    # a NEW run over the same data
    res = paper.advance(s, acct.id, date(2021, 6, 30), data)
    assert res["status"] == "advanced" and res["bars"] > 0
    blob = [e.payload for e in s.scalars(select(PaperEvent).where(PaperEvent.account_id == acct.id,
                                                                  PaperEvent.type == "data_warnings"))]
    assert any(w["code"] == "attributes_not_pit" and "read ONLY from their import" in w["message"]
               for p in blob for w in p["warnings"])
    equity = pd.Series({n.ts: n.positions for n in s.scalars(select(PaperNav).where(PaperNav.account_id == acct.id))}).sort_index()
    assert not equity.loc[:"2021-05-03"].map(bool).any()                 # no position before the first selection that knows it
    assert equity.loc["2021-05-05":].map(bool).all()
    out = paper.reconcile(s, acct.id, data)
    check = next(c for c in out["checks"] if c["check"] == "paper = backtest")
    assert check["ok"], check


def test_paper_account_with_the_permission_still_reads_strictly(world):
    """An account never assumes: the permission does not make it read a value before its import."""
    s = world.s
    data = MarketDataService(s, ProviderRegistry([]), today=TODAY)
    acct = paper.create_account(s, "pit", _paper_config(attributes_pit_override=True))
    _import_all(s, "2016-01-04", datetime(2026, 1, 1, tzinfo=UTC))
    assert paper.advance(s, acct.id, date(2021, 3, 31), data)["bars"] > 0
    navs = s.scalars(select(PaperNav).where(PaperNav.account_id == acct.id)).all()
    assert navs and not any(n.positions for n in navs)


# --- import: batch, concurrency -----------------------------------------------------------------------------------------------

def test_import_issues_a_bounded_number_of_statements(world):
    """M5: no SELECT + flush per row. The count does not grow with the number of rows of one symbol and date span."""
    from sqlalchemy import event

    s = world.s
    count = {"n": 0}

    def on_execute(conn, cursor, statement, parameters, context, executemany):
        if "asset_attribute" in statement:
            count["n"] += 1

    def statements(rows: int, name: str) -> int:
        count["n"] = 0
        body = "symbol,attribute,valid_from,value\n" + "".join(f"AAA3,{name},2016-01-04,{i}\n" if i == 0 else
                                                               f"AAA3,{name}{i},2016-01-04,{i}\n" for i in range(rows))
        event.listen(s.get_bind(), "before_cursor_execute", on_execute)
        try:
            import_attributes(s, body.encode(), "registry")
        finally:
            event.remove(s.get_bind(), "before_cursor_execute", on_execute)
        return count["n"]

    assert statements(1500, "b") <= statements(10, "a") + 2
    assert s.query(AssetAttributeVersion).count() == 1510 and s.query(AssetAttribute).count() == 1510


def _committed_listing(db_engine, ticker: str) -> tuple[int, int]:
    from sqlalchemy.orm import Session

    with Session(db_engine) as c:
        sec = ins.ensure_security(c, isin=f"BR{ticker}ACNO9", name=f"{ticker} (synthetic)", source=SRC)
        a = ins.create_listing(c, ticker=ticker, venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                               instrument_type_source=SRC, security=sec, listed_at=date(2015, 1, 2), delisted_at=None)
        c.commit()
        return a.id, sec.id


def _drop_committed(db_engine, ids) -> None:
    with db_engine.begin() as c:
        c.execute(text("DELETE FROM assets WHERE id = :a"), {"a": ids[0]})
        c.execute(text("DELETE FROM securities WHERE id = :s"), {"s": ids[1]})


def test_concurrent_imports_of_one_key_wait_and_make_two_versions(db_engine):
    """L10: the second import waits for the first to commit, then writes the next version: never a 500."""
    import threading

    from sqlalchemy.orm import Session

    ids = _committed_listing(db_engine, "CONC3")
    done = {}
    try:
        with Session(db_engine) as a:
            import_attributes(a, b"symbol,attribute,valid_from,value\nCONC3,sector,2016-01-04,Energy\n", "first")

            def second():
                with Session(db_engine) as b:
                    done["out"] = import_attributes(b, b"symbol,attribute,valid_from,value\nCONC3,sector,2016-01-04,Banks\n", "second")
                    b.commit()

            t = threading.Thread(target=second)
            t.start()
            t.join(1.5)
            assert t.is_alive(), "the second import did not wait for the first"
            a.commit()
        t.join(30)
        assert done["out"]["versions_added"] == 1
        with db_engine.connect() as c:
            rows = c.execute(text("SELECT version, value_text FROM asset_attribute_versions WHERE asset_id = :a ORDER BY version"),
                             {"a": ids[0]}).all()
        assert [tuple(r) for r in rows] == [(1, "Energy"), (2, "Banks")]
    finally:
        _drop_committed(db_engine, ids)


def test_rows_of_one_carrier_and_of_a_reused_ticker_resolve_as_before(world):
    """The batch resolution of a symbol's rows gives what the row-by-row one gives: one carrier for its dates; outside its
    validity the whole file is rejected."""
    s = world.s
    r = import_attributes(s, csv(unknown("AAA3", "x", "2016-01-04", "1"), unknown("AAA3", "x", "2017-01-04", "2")), "registry")
    assert r["assets"] == 1 and s.query(AssetAttributeVersion).filter_by(asset_id=world.assets["AAA3"].id).count() == 2
    with pytest.raises(ValidationError, match="DATA NOT AVAILABLE"):
        import_attributes(s, csv(unknown("AAA3", "y", "2016-01-04", "1"), unknown("AAA3", "y", "2010-01-04", "2")), "registry")
    assert s.query(AssetAttributeVersion).filter_by(attribute="y").count() == 0


def test_a_version_conflict_is_a_clear_error_not_a_500(db_engine, monkeypatch):
    """L10, a writer outside the lock and the upsert that also serialize importers: the unique constraint becomes a validation
    error, never a 500."""
    import threading

    from sqlalchemy.orm import Session

    from lmf_quant.services import universes as uni

    ids = _committed_listing(db_engine, "CONF3")
    real = uni.ATTRIBUTE_IMPORT_LOCK
    errors = []
    try:
        with Session(db_engine) as a:
            import_attributes(a, b"symbol,attribute,valid_from,value\nCONF3,sector,2016-01-04,Energy\n", "first")

            def second():
                with Session(db_engine) as b:
                    # this writer waits on neither: it reads no version yet and reaches the unique constraint
                    try:
                        import_attributes(b, b"symbol,attribute,valid_from,value\nCONF3,sector,2016-01-04,Banks\n", "second")
                    except ValidationError as exc:
                        errors.append(str(exc))
                    b.rollback()

            monkeypatch.setattr(uni, "ATTRIBUTE_IMPORT_LOCK", real + 1)
            monkeypatch.setattr(uni, "_upsert_current", lambda *a, **k: None)
            t = threading.Thread(target=second)
            t.start()
            t.join(1.5)
            a.commit()
        t.join(30)
        assert errors and "send the file again" in errors[0]
    finally:
        _drop_committed(db_engine, ids)


# --- every path that reaches a decision ------------------------------------------------------------------------------------

PATHS = {
    "filter": ({"sector"}, filt()),
    "ranking": ({"signal"}, {"type": "dynamic", "rebalance": "M",
                             "ranking": {"criterion": "signal", "select": "top", "n": 1}}),
    "score_attribute": ({"signal"}, {"type": "dynamic", "rebalance": "M", "ranking": {
        "criterion": "score", "select": "top", "n": 1, "score": {"factors": [{"name": "attribute:signal", "orientation": 1}], "min_assets": 3}}}),
    "neutralize_groups": ({"sector"}, {"type": "dynamic", "rebalance": "M", "ranking": {
        "criterion": "score", "select": "top", "n": 1,
        "score": {"factors": [{"name": "momentum", "window": 21, "skip": 0}], "neutralize_groups": "sector", "min_assets": 3}}}),
    "size_shares": ({"shares_outstanding"}, {"type": "dynamic", "rebalance": "M", "ranking": {
        "criterion": "score", "select": "top", "n": 1, "score": {"factors": [{"name": "size"}], "min_assets": 3}}}),
    "value_book": ({"book_equity"}, {"type": "dynamic", "rebalance": "M", "ranking": {
        "criterion": "score", "select": "top", "n": 1, "score": {"factors": [{"name": "value"}], "min_assets": 3}}}),
    "quality_roe": ({"roe"}, {"type": "dynamic", "rebalance": "M", "ranking": {
        "criterion": "score", "select": "top", "n": 1, "score": {"factors": [{"name": "quality"}], "min_assets": 3}}}),
    "market_cap_filter": ({"market_cap"}, {"type": "dynamic", "rebalance": "M",
                                           "filters": [{"criterion": "market_cap", "op": ">", "value": 0}]}),
    "asset_class_history": ({"asset_class"}, filt("asset_class", ("etf",))),
}


@pytest.mark.parametrize("name", PATHS)
def test_every_decision_path_is_gated(world, name):
    attrs, universe = PATHS[name]
    attr = next(iter(attrs))
    value = "etf" if attr == "asset_class" else "Energy" if attr == "sector" else "5"
    import_attributes(world.s, csv(unknown("AAA3", attr, "2016-01-04", value)), "registry")
    with pytest.raises(DataQualityError) as exc:
        run(world.s, universe)
    assert exc.value.errors["AAA3"][0]["attribute"] == attr


def _study(score: dict) -> FactorStudy:
    return FactorStudy(score=ScoreConfig.model_validate(score), quantiles=2)


def test_factor_study_is_gated_and_warns_under_override(world):
    import_attributes(world.s, csv(*[unknown(t, "signal", "2016-01-04", str(k + 1)) for k, t in enumerate(SYMS)]), "registry")
    study = _study({"factors": [{"name": "attribute:signal", "orientation": 1}], "min_assets": 3})
    base = cfg(None)
    with pytest.raises(DataQualityError):
        run_factor_study(runner(world.s), base, study)
    res = run_factor_study(runner(world.s), base.model_copy(update={"attributes_pit_override": True}), study)
    assert any(w["code"] == "attributes_not_pit" for w in res["warnings"])
    assert res["attributes_pit"]["point_in_time"] is False


def test_factor_score_never_sees_an_attribute_before_its_availability(world):
    """Signal valid from 2016-01-04 for all; published 2019-02-15: nothing scored on 2019-02-01, all scored on 2019-03-01."""
    rows = [evidenced(t, "signal", "2016-01-04", str(k + 1), "2019-02-15") for k, t in enumerate(SYMS)]
    import_attributes(world.s, csv(*rows), "registry")
    res = run_factor_study(runner(world.s), cfg(None), _study({"factors": [{"name": "attribute:signal", "orientation": 1}], "min_assets": 3}))
    scored = {p["date"][:10]: p["scored"] for p in res["periods"]}
    assert scored["2019-02-01"] == 0 and scored["2019-03-01"] == 4
    assert res["attributes_pit"]["point_in_time"] is True


def test_derived_market_cap_uses_shares_only_when_known(world):
    rows = [evidenced("AAA3", "shares_outstanding", "2016-01-04", "1000", "2018-05-10")]
    import_attributes(world.s, csv(*rows), "registry")
    out = run(world.s, {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "market_cap", "op": ">", "value": 0}]})
    m = members(out)
    assert m["2018-05-01"] == [] and m["2018-06-01"] == ["AAA3"]


def test_asset_class_history_gated_and_the_register_fills_no_bar(world):
    """asset_class on the ledger (decision of the user, B4.0.2; more in test_b402_asset_class.py): no history -> unknown, not blocked; a
    history -> the row from its availability on, unknown before it. The register says etf today and the row says etf, known on
    2018-05-10: the decision of 2018-05-01 still has no class (the scenario B4.0.1 had removed: the register reached it)."""
    uni = filt("asset_class", ("etf",))
    out = run(world.s, uni)
    assert "asset_class_unknown" in codes(out) and "attributes_not_pit" not in codes(out)
    world.assets["AAA3"].asset_class = "etf"
    world.s.flush()
    import_attributes(world.s, csv(evidenced("AAA3", "asset_class", "2016-01-04", "etf", "2018-05-10")), "registry")
    out = run(world.s, uni)
    m = members(out)
    assert m["2018-05-01"] == [] and m["2018-06-01"] == ["AAA3"]
    assert "AAA3" not in members(run(world.s, filt("asset_class", ("equity",))))["2018-05-01"]
    rec = out.backtest.data_snapshot["universe"]["classification"]["asset_class"]
    assert rec["listings_with_history"] == ["AAA3"] and rec["listings_without_history"] == ["BBB3", "CCC3", "DDD3"]


# --- the convention of the decision ----------------------------------------------------------------------------------------

def test_decision_at_the_close_of_t_execution_at_t_plus_1(world):
    """Available exactly at the close of the selection bar: selected there, held from T+1. One microsecond later: next selection."""
    day = pd.DatetimeIndex(["2018-03-01"], tz="UTC")
    close = bar_instants(day, "BVMF", "1d").close[0]
    import_attributes(world.s, csv(evidenced("AAA3", "sector", "2016-01-04", "Energy", close.isoformat())), "registry")
    out = run(world.s, filt())
    assert members(out)["2018-03-01"] == ["AAA3"] and members(out)["2018-02-01"] == []
    w = out.engine.weights["AAA3"]
    assert w.loc["2018-03-01"] == 0 and w.loc["2018-03-02"] > 0
    later = (close + pd.Timedelta(microseconds=1)).isoformat()
    import_attributes(world.s, csv(evidenced("BBB3", "sector", "2016-01-04", "Energy", later)), "registry")
    out = run(world.s, filt())
    assert members(out)["2018-03-01"] == ["AAA3"] and members(out)["2018-04-02"] == ["AAA3", "BBB3"]


# --- corrections, invariance ------------------------------------------------------------------------------------------------

def test_retroactive_correction_changes_nothing_known_before_it(world):
    """AAA3 sector valid from 2016-01-04, known 2016-01-04 as Energy; on 2019-06-17 a correction says it was always Banks.
    Selections before 2019-06-17 stay Energy; from 2019-07-01 AAA3 leaves the Energy filter. Nothing was overwritten."""
    s = world.s
    import_attributes(s, csv(evidenced("AAA3", "sector", "2016-01-04", "Energy", "2016-01-04")), "registry")
    before = run(s, filt())
    import_attributes(s, csv(evidenced("AAA3", "sector", "2016-01-04", "Banks", "2019-06-17")), "registry (correction)")
    after = run(s, filt())
    assert members(after)["2019-06-03"] == ["AAA3"] and members(after)["2019-07-01"] == []
    assert members(before)["2019-07-01"] == ["AAA3"]
    identical_until(before, after, "2019-06-14")
    assert not after.engine.weights["AAA3"].loc["2019-07-02":].gt(0).any()
    h = attribute_history(s, "AAA3", "sector")
    assert [(x["version"], x["value"]) for x in h] == [(1, "Energy"), (2, "Banks")]


def test_rerun_at_the_original_knowledge_instant_does_not_see_a_later_import(world):
    """A correction imported after a run, dated in the past, is invisible to a rerun of that run (imported_at > its instant)."""
    s = world.s
    t0 = datetime(2026, 11, 1, tzinfo=UTC)
    import_attributes(s, csv(evidenced("AAA3", "sector", "2016-01-04", "Energy", "2016-01-04")), "registry", imported_at=t0)
    original = run(s, filt(), as_of="2026-11-02T00:00:00+00:00")
    import_attributes(s, csv(evidenced("AAA3", "sector", "2016-01-04", "Banks", "2017-01-16")), "correction",
                      imported_at=datetime(2026, 11, 3, tzinfo=UTC))
    rerun = run(s, filt(), as_of="2026-11-02T00:00:00+00:00")
    assert members(rerun) == members(original)
    identical_until(original, rerun, "2021-12-30")
    assert members(run(s, filt()))["2017-02-01"] == []        # a NEW run does see it, from its own instant


UNIVERSE = {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "market_cap", "op": ">", "value": 0}], "ranking": {
    "criterion": "score", "select": "top", "n": 2,
    "score": {"factors": [{"name": "attribute:signal", "orientation": 1}, {"name": "size"}], "neutralize_groups": "sector",
              "min_assets": 3}}}


def _ledger(s, future: bool, future_value="9") -> None:
    rows = []
    for k, t in enumerate(SYMS):
        rows += [evidenced(t, "signal", "2016-01-04", str(k + 1), "2016-01-04"),
                 evidenced(t, "shares_outstanding", "2016-01-04", str(1000 * (k + 1)), "2016-01-04"),
                 evidenced(t, "sector", "2016-01-04", "A" if k % 2 else "B", "2016-01-04")]
    import_attributes(s, csv(*rows), "registry")
    if future:          # only known after the cut (2019-06-14): some valid long before, as a later restatement is
        rows = [evidenced("AAA3", "signal", "2016-01-04", future_value, "2019-06-20"),
                evidenced("BBB3", "signal", "2019-07-01", future_value, "2019-07-01"),
                evidenced("CCC3", "sector", "2016-01-04", "Z", "2020-01-15"),
                evidenced("DDD3", "shares_outstanding", "2016-01-04", "1", "2019-08-01")]
        import_attributes(s, csv(*rows), "registry (later)")


def test_truncation_and_future_rows_leave_earlier_decisions_identical(world):
    """Same decisions and NAV up to the cut with: (a) the ledger without the rows known after the cut, full period; (b) the ledger
    with them; (c) other future values; (d) the run ended at the cut. And the future rows DO change later decisions."""
    s = world.s
    _ledger(s, future=False)
    a = run(s, UNIVERSE)
    d = run(s, UNIVERSE, end="2019-06-14")
    _ledger(s, future=True)
    b = run(s, UNIVERSE)
    _ledger(s, future=True, future_value="0.5")
    c = run(s, UNIVERSE)
    for other in (b, c):
        identical_until(a, other, "2019-06-14")
    identical_until(d, a, "2019-06-13")
    assert members(a) != members(b)             # not trivial: the future rows matter after the cut
    assert any(members(a)[k] != members(b)[k] for k in members(a) if k > "2019-07-01")


def test_mutation_a_reader_that_ignores_availability_fails_the_invariance(world, monkeypatch):
    """MUTATION: known-at = valid_from (no availability): the future rows reach decisions before the cut, the check fails."""
    s = world.s
    _ledger(s, future=False)
    a = run(s, UNIVERSE)
    _ledger(s, future=True)
    monkeypatch.setattr(ap, "_known_at", lambda d, assume: np.full(len(d), 0, dtype="int64"))
    b = run(s, UNIVERSE)
    with pytest.raises(AssertionError):
        identical_until(a, b, "2019-06-14")


def test_mutation_without_the_gate_a_retroactive_attribute_runs_silently(world, monkeypatch):
    """MUTATION: nothing classified as not PIT: the block does not happen - the block test depends on the classification."""
    import_attributes(world.s, csv(unknown("AAA3", "sector", "2016-01-04", "Energy")), "registry")
    monkeypatch.setattr(ap, "not_pit_rows", lambda *a, **k: {})
    out = run(world.s, filt())
    assert "attributes_not_pit" not in codes(out)


def test_factor_study_periods_before_the_cut_are_invariant(world):
    s = world.s
    rows = [evidenced(t, "signal", "2016-01-04", str(k + 1), "2016-01-04") for k, t in enumerate(SYMS)]
    import_attributes(s, csv(*rows), "registry")
    study = _study({"factors": [{"name": "attribute:signal", "orientation": 1}], "min_assets": 3})
    a = run_factor_study(runner(s), cfg(None), study)
    import_attributes(s, csv(evidenced("AAA3", "signal", "2016-01-04", "100", "2019-06-20")), "later")
    b = run_factor_study(runner(s), cfg(None), study)
    pa = [p for p in a["periods"] if p["exit"] < "2019-06"]
    assert len(pa) > 30 and pa == b["periods"][:len(pa)]
    assert a["periods"][-1] != b["periods"][-1]


# --- append-only import ------------------------------------------------------------------------------------------------------

def test_import_is_append_only_and_idempotent(world):
    s = world.s
    t1, t2 = datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 2, 1, tzinfo=UTC)
    first = csv(evidenced("AAA3", "sector", "2016-01-04", "Energy", "2016-01-04"))
    r = import_attributes(s, first, "registry", imported_at=t1)
    assert (r["versions_added"], r["unchanged"], r["availability"]["evidenced"]) == (1, 0, 1)
    assert import_attributes(s, first, "registry", imported_at=t2)["versions_added"] == 0     # re-import: nothing new
    r = import_attributes(s, csv(evidenced("AAA3", "sector", "2016-01-04", "Banks", "2017-01-16")), "registry", imported_at=t2)
    assert (r["versions_added"], r["unchanged"]) == (1, 0)
    rows = s.query(AssetAttributeVersion).order_by(AssetAttributeVersion.version).all()
    assert [(x.version, x.value_text, x.imported_at) for x in rows] == [(1, "Energy", t1), (2, "Banks", t2)]
    assert rows[0].available_at == datetime(2016, 1, 4, 23, 59, 59, 999999, tzinfo=UTC) and rows[0].file_sha256
    assert rows[1].file_sha256 != rows[0].file_sha256
    # the table rules_v0..v9 read keeps its contract: one row per key, the current value
    legacy = s.query(AssetAttribute).all()
    assert [(x.valid_from, x.value_text) for x in legacy] == [(date(2016, 1, 4), "Banks")]
    # same value, another availability: also a new version (the claim changed)
    assert import_attributes(s, csv(evidenced("AAA3", "sector", "2016-01-04", "Banks", "2017-01-17")), "registry",
                             imported_at=t2)["versions_added"] == 1


def test_import_validates_the_temporal_columns(world):
    s = world.s
    now = datetime(2026, 1, 1, tzinfo=UTC)

    def bad(*row, header=HEAD):
        with pytest.raises(ValidationError):
            import_attributes(s, header + ",".join(row).encode() + b"\n", "x", imported_at=now)
    bad("AAA3", "sector", "2016-01-04", "E", "2027-01-01", DOC)                  # available after the import: not published yet
    bad("AAA3", "sector", "2016-01-04", "E", "2016-01-04T10:00:00", DOC)          # a time without an offset
    bad("AAA3", "sector", "2016-01-04", "E", "04/01/2016", DOC)
    bad("AAA3", "sector", "2016-01-04", "E", "", DOC)                             # evidence of what?
    with_to = b"symbol,attribute,valid_from,value,valid_to\n"
    bad("AAA3", "sector", "2016-01-04", "E", "2015-01-04", header=with_to)        # valid_to before valid_from
    kind = b"symbol,attribute,valid_from,value,source_kind\n"
    bad("AAA3", "sector", "2016-01-04", "E", "legacy_import", header=kind)        # written only by the migration
    assert s.query(AssetAttributeVersion).count() == 0 and s.query(AssetAttribute).count() == 0   # all-or-nothing


def test_valid_to_kind_and_note_are_recorded(world):
    s = world.s
    content = (b"symbol,attribute,valid_from,value,valid_to,available_at,availability_evidence,source_kind,note\n"
               b"AAA3,sector,2016-01-04,Energy,2017-12-29,2016-01-04,doc,derived,computed from filings\n")
    import_attributes(s, content, "registry")
    x = attribute_history(s, "AAA3")[0]
    assert (x["valid_to"], x["source_kind"], x["note"]) == (date(2017, 12, 29), "derived", "computed from filings")
    m = members(run(s, filt()))
    assert m["2017-12-01"] == ["AAA3"] and m["2018-01-01"] == []     # ended: no value, never an older row


def test_summary_exposes_the_status_for_the_ui(world):
    s = world.s
    import_attributes(s, csv(evidenced("AAA3", "good", "2016-01-04", "1", "2016-01-04"),
                             unknown("AAA3", "bad", "2016-01-04", "1"),
                             evidenced("AAA3", "mix", "2016-01-04", "1", "2016-01-04"), unknown("BBB3", "mix", "2016-01-04", "1")),
                      "registry")
    by = {x["attribute"]: x for x in attribute_summary(s)}
    assert (by["good"]["pit_status"], by["bad"]["pit_status"], by["mix"]["pit_status"]) == ("pit", "not_pit", "partial")
    assert by["mix"]["availability"] == {"evidenced": 1, "declared": 0, "unknown": 1}
    assert by["good"]["assets"] == 1 and by["good"]["rows"] == 1 and by["good"]["first_valid_from"] == date(2016, 1, 4)


def test_api_exposes_the_status_and_the_history(world):
    from contextlib import asynccontextmanager

    from fastapi.testclient import TestClient

    from lmf_quant.api import main as api_main
    from lmf_quant.database.session import get_session

    @asynccontextmanager
    async def no_lifespan(app):
        yield

    app = api_main.create_app()
    app.router.lifespan_context = no_lifespan

    def session():
        yield world.s

    app.dependency_overrides[get_session] = session
    with TestClient(app) as c:
        r = c.post("/universes/attributes", files={"file": ("a.csv", csv(evidenced("AAA3", "sector", "2016-01-04", "Energy", "2016-01-04")))},
                   data={"source": "registry"})
        assert r.status_code == 201 and r.json()["availability"]["evidenced"] == 1 and r.json()["versions_added"] == 1
        c.post("/universes/attributes", files={"file": ("a.csv", csv(evidenced("AAA3", "sector", "2016-01-04", "Banks", "2019-06-17")))},
               data={"source": "correction"})
        assert c.get("/universes/attributes").json()[0]["pit_status"] == "pit"
        h = c.get("/universes/attributes/history", params={"symbol": "AAA3", "attribute": "sector"}).json()
        assert [(x["version"], x["value"], x["availability_status"]) for x in h] == [(1, "Energy", "evidenced"), (2, "Banks", "evidenced")]
        # a run refused over HTTP: the same 422 and override field of the data-quality policy
        c.post("/universes/attributes", files={"file": ("a.csv", csv(unknown("BBB3", "sector", "2016-01-04", "Banks")))}, data={"source": "x"})
        r = c.post("/backtests", json=cfg(filt()).model_dump(mode="json"))
        assert r.status_code == 422 and r.json()["override_field"] == "attributes_pit_override"
        assert r.json()["override_fields"] == ["attributes_pit_override"]
        assert r.json()["data_quality_errors"]["BBB3"][0]["type"] == "attributes_not_pit"


# --- rules_v9 and older keep their reading ------------------------------------------------------------------------------------

def test_rules_v9_reads_asset_attributes_as_before(world):
    """No block, no warning, no ledger; known from valid_from; a re-import overwrites the value of the key for it."""
    s = world.s
    import_attributes(s, csv(evidenced("AAA3", "sector", "2016-01-04", "Energy", "2019-06-20")), "registry")
    out = run(s, filt(), rules=xr.RULES_V9)
    assert members(out)["2016-02-01"] == ["AAA3"]                 # availability is not looked at
    assert "attributes_pit" not in out.backtest.data_snapshot["universe"] and "attributes_not_pit" not in codes(out)
    assert out.backtest.data_snapshot["execution_rules"] == xr.record(xr.RULES_V9)
    import_attributes(s, csv(unknown("AAA3", "sector", "2016-01-04", "Banks")), "registry")
    assert members(run(s, filt(), rules=xr.RULES_V9))["2016-02-01"] == []
    assert s.query(AssetAttribute).count() == 1


def test_recording_of_older_rules_keeps_its_items_and_format(world):
    s = world.s
    import_attributes(s, csv(unknown("AAA3", "sector", "2016-01-04", "Energy")), "registry")
    data = RecordingMarketData(s, ProviderRegistry([]), today=TODAY)
    BacktestRunner(s, data, execution_rules=xr.RULES_V9).run(cfg(filt()), persist=False)
    _, manifest = build_manifest(data.recording)
    keys = {i["key"] for i in manifest["items"]}
    assert any(k.startswith("attributes:") for k in keys)
    assert not any(k.startswith(("attribute_versions:", "attributes_pit:")) for k in keys)
    assert manifest["format"] < 10


# --- experiments and snapshots ------------------------------------------------------------------------------------------------

def spec(universe, **extra) -> ResearchSpec:
    return ResearchSpec.model_validate({"config": cfg(universe, **extra).model_dump(mode="json"), "study": {"type": "backtest"}})


def execute(s, e) -> Experiment:
    svc.submit(s, e)
    return run_queued(s, e)


def run_queued(s, e) -> Experiment:
    svc.run(s, e.id, workers=1)
    s.refresh(e)
    return e


def test_experiment_records_the_warning_and_the_snapshot_holds_the_provenance(world):
    """Item ``attribute_versions:<listing>`` (every version) + hashed ``attributes_pit:<config>`` (status, rows not PIT), format
    10; a correction imported afterwards changes neither a snapshot replay nor a live reproduction at the recorded instant."""
    s = world.s
    import_attributes(s, csv(unknown("AAA3", "sector", "2017-03-01", "Energy"),
                             evidenced("BBB3", "sector", "2017-03-01", "Energy", "2017-05-10")), "registry")
    orig = execute(s, svc.create(s, spec(filt(), attributes_pit_override=True), "attributes"))
    assert orig.status == "succeeded", orig.error
    assert orig.results["display"]["attributes_not_pit"][0]["code"] == "attributes_not_pit"
    assert "attributes_not_pit" in {w["code"] for w in s.get(Backtest, orig.backtest_id).warnings}
    snap = s.get(DatasetSnapshot, orig.dataset_snapshot_id)
    assert snap.manifest["format"] == 10
    items = {i["key"]: i for i in snap.manifest["items"]}
    aid = world.assets["AAA3"].id
    assert items[f"attribute_versions:{aid}"]["kind"] == "asset_attribute_versions"
    assert items[f"attribute_versions:{aid}"]["as_of"]
    assert "knowledge:as_of" in items
    pit = next(i for k, i in items.items() if k.startswith("attributes_pit:"))
    assert pit["value"]["point_in_time"] is False and pit["point_in_time"] is False
    assert pit["value"]["not_pit"]["AAA3"][0]["availability_status"] == "unknown"
    assert "BBB3" not in pit["value"]["not_pit"] and pit["value"]["attributes"]["sector"]["evidenced"] == 1
    # later: a correction in the ledger
    import_attributes(s, csv(evidenced("BBB3", "sector", "2017-03-01", "Banks", "2018-01-15")), "correction")
    rep = run_queued(s, s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id))
    assert rep.status == "succeeded" and rep.reproduction["exact"], rep.reproduction["result_differences"][:3]
    assert rep.results["display"]["attributes_not_pit"]        # the replay states it again
    live = run_queued(s, s.get(Experiment, svc.reproduce(s, orig.id, "live").id))
    assert live.status == "succeeded" and live.reproduction["exact"], live.reproduction["result_differences"][:3]
    # a NEW experiment sees the correction from its own instant
    new = execute(s, svc.create(s, spec(filt(), attributes_pit_override=True), "attributes again"))
    assert new.dataset_snapshot_id != orig.dataset_snapshot_id


def test_blocked_experiment_stops_with_the_structure(world):
    s = world.s
    import_attributes(s, csv(unknown("AAA3", "sector", "2017-03-01", "Energy")), "registry")
    e = svc.create(s, spec(filt()), "blocked")
    svc.submit(s, e)
    with pytest.raises(DataQualityError) as exc:
        svc.run(s, e.id, workers=1)
    assert exc.value.errors["AAA3"][0]["type"] == "attributes_not_pit"


@pytest.mark.parametrize("study", [
    {"type": "sensitivity", "grid": {"fast_period": [5, 10]}, "metric": "sharpe"},
    {"type": "walk_forward", "grid": {"fast_period": [5, 10]}, "train_months": 24, "test_months": 12},
], ids=lambda x: x["type"])
def test_study_cells_keep_the_warning(world, study):
    s = world.s
    # valid from before every fold: a fold of a whole cash block makes research.overfitting.pbo_cscv crash on -inf Sharpes
    # (pre-existing, np.polyfit; reported, outside this unit)
    import_attributes(s, csv(unknown("AAA3", "sector", "2015-01-05", "Energy"), unknown("BBB3", "sector", "2015-01-05", "Energy")),
                      "registry")
    base = cfg(filt(), attributes_pit_override=True).model_dump(mode="json")
    base.update(strategy="SMA_CROSSOVER", parameters={"fast_period": 10, "slow_period": 60})
    sp = ResearchSpec.model_validate({"config": base, "study": study})
    e = execute(s, svc.create(s, sp, "grid"))
    assert e.status == "succeeded", e.error
    assert e.results["display"]["attributes_not_pit"][0]["level"] == "warning"


def test_factor_experiment_reproduces_with_the_warning(world):
    s = world.s
    import_attributes(s, csv(*[unknown(t, "signal", "2016-01-04", str(k + 1)) for k, t in enumerate(SYMS)]), "registry")
    sp = ResearchSpec.model_validate({"config": cfg(None, attributes_pit_override=True).model_dump(mode="json"), "study": {
        "type": "factor", "quantiles": 2, "score": {"factors": [{"name": "attribute:signal", "orientation": 1}], "min_assets": 3}}})
    orig = execute(s, svc.create(s, sp, "factor"))
    assert orig.status == "succeeded", orig.error
    assert orig.results["display"]["attributes_not_pit"]
    rep = run_queued(s, s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id))
    assert rep.status == "succeeded" and rep.reproduction["exact"], rep.reproduction["result_differences"][:3]


# --- fundamentals are not touched ---------------------------------------------------------------------------------------------

def test_fundamental_strategy_neither_reads_the_ledger_nor_blocks(world):
    """A retroactive imported attribute in the database does not concern a run that reads no attribute criterion: fundamentals
    (CVM / SEC) keep their own availability rule. The strategy's fundamentals view never goes through the ledger."""
    s = world.s
    import_attributes(s, csv(unknown("AAA3", "book_equity", "2016-01-04", "100")), "registry")
    read = []
    service = MarketDataService(s, ProviderRegistry([]), today=TODAY)
    original = service.asset_attribute_versions
    service.asset_attribute_versions = lambda *a, **k: read.append(a) or original(*a, **k)
    conf = BacktestConfig.model_validate({
        "assets": ["AAA3"], "strategy": "FUNDAMENTAL_FILTER", "parameters": {"metric": "roic", "threshold": 0.15},
        "start_date": "2016-01-04", "end_date": "2017-12-29", "initial_capital": 100000, "commission": 0.0005, "slippage": 0.0005,
        "currency": "BRL", "risk_free": 0.0, "fractional_shares": True, "execution": "next_close"})
    out = BacktestRunner(s, service).run(conf, persist=False)
    assert read == [] and "attributes_not_pit" not in {w["code"] for w in out.warnings}
    assert out.backtest.data_snapshot["execution_rules"]["version"] == "rules_v12"   # V12: v11 + lifecycle + delay; B4.2c: v10 + slippage side + cap


# --- schema ----------------------------------------------------------------------------------------------------------------------

def test_migration_is_additive_and_copies_existing_rows_as_unknown(scratch_db):
    """From the previous head with a row in asset_attributes: the row stays and goes to the ledger as version 1, status unknown,
    legacy_import (nothing inferred); the schema is the model's; downgrade drops only the new table."""
    from sqlalchemy import create_engine

    _alembic(scratch_db, "upgrade", "e5a8c3f1b726")
    eng = create_engine(scratch_db)
    with eng.begin() as c:
        aid = c.scalar(text("INSERT INTO assets (symbol, asset_class, currency, exchange, timezone, is_active, metadata) "
                            "VALUES ('OLDX3', 'equity', 'BRL', 'BVMF', 'America/Sao_Paulo', true, '{}') RETURNING id"))
        c.execute(text("INSERT INTO asset_attributes (asset_id, attribute, valid_from, value_text, source) "
                       "VALUES (:a, 'sector', '2019-01-02', 'Energy', 'old import')"), {"a": aid})
    _alembic(scratch_db, "upgrade", "head")
    with eng.connect() as c:
        assert c.scalar(text("SELECT version_num FROM alembic_version")) == "a6c2e9d14b73"      # head (v2.0 covenants; before it 7fac1b238e31 B4.4; before it c4f1a8d62e07, B4.1.3b)
        row = c.execute(text("SELECT a.version, a.value_text, a.available_at, a.availability_status, a.source, a.source_kind, a.imported_at = b.imported_at "
                             "FROM asset_attribute_versions a JOIN asset_attributes b USING (asset_id, attribute, valid_from)")).one()
        assert tuple(row) == (1, "Energy", None, "unknown", "old import", "legacy_import", True)
    insp = inspect(eng)
    model = AssetAttributeVersion.__table__
    assert {c["name"] for c in insp.get_columns(model.name)} == {c.name for c in model.columns}
    checks = {c["name"] for c in insp.get_check_constraints(model.name)}
    assert {c.name for c in model.constraints if c.__class__.__name__ == "CheckConstraint"} == checks
    assert {i["name"] for i in insp.get_indexes(model.name)} >= {i.name for i in model.indexes}
    assert {u["name"] for u in insp.get_unique_constraints(model.name)} == {"uq_asset_attribute_version"}
    _alembic(scratch_db, "downgrade", "e5a8c3f1b726")
    assert model.name not in inspect(eng).get_table_names()
    with eng.connect() as c:
        assert c.scalar(text("SELECT count(*) FROM asset_attributes")) == 1
    eng.dispose()


def test_the_ledger_rejects_what_the_rules_forbid(world):
    s = world.s
    aid = world.assets["AAA3"].id
    with pytest.raises(Exception, match="ck_asset_attribute"), s.begin_nested():
        s.execute(text("INSERT INTO asset_attribute_versions (asset_id, attribute, valid_from, version, availability_status, "
                       "source, source_kind) VALUES (:a, 'x', '2020-01-01', 1, 'evidenced', 's', 'manual_import')"), {"a": aid})
    import_attributes(s, csv(unknown("AAA3", "x", "2020-01-02", "1")), "registry")
    with pytest.raises(Exception, match="uq_asset_attribute_version"), s.begin_nested():
        s.execute(text("INSERT INTO asset_attribute_versions (asset_id, attribute, valid_from, version, availability_status, "
                       "source, source_kind) VALUES (:a, 'x', '2020-01-02', 1, 'unknown', 's', 'manual_import')"), {"a": aid})
    assert "asset_attribute_versions" in inspect(s.get_bind()).get_table_names()
