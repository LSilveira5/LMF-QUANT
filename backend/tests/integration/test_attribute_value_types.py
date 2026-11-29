"""B4.0.1 (rules_v10, corrected in place): the type of an attribute value and the rows of asset_class, through the real runner.

D1 - the type belongs to the row: a future text row changes nothing before it is known; a known value of the wrong type makes the
     asset not eligible, by ``incompatible_value``, without conversion.
D2 - a row in the ledger classifies a listing only on the bars it is valid and known.
D3 - a value of the wrong type in a numeric input: no bare ValueError, no zero, no conversion; the asset has no data on that
     decision, the others are not touched, the row is named in the warning, the run and the snapshot; refused at the import.

Tickers and values are SYNTHETIC."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime

import pandas as pd
import pytest

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.core.errors import DataQualityError, ValidationError
from lmf_quant.database.models import (
    AssetAttribute,
    AssetAttributeVersion,
    DatasetSnapshot,
)
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.research.factor_study import run_factor_study
from lmf_quant.services import experiments as svc
from lmf_quant.services.universes import attribute_history, import_attributes
from tests.integration.test_attributes_pit_runs import (
    _study,
    cfg,
    codes,
    csv,
    evidenced,
    execute,
    filt,
    identical_until,
    members,
    run,
    run_queued,
    runner,
    spec,
    unknown,
    world,  # noqa: F401  (fixture)
)
from sqlalchemy import select

pytestmark = pytest.mark.integration
GT3 = {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "rating", "op": ">", "value": 3}]}
TOP1 = {"type": "dynamic", "rebalance": "M", "ranking": {"criterion": "rating", "select": "top", "n": 1}}
SCORE = {"type": "dynamic", "rebalance": "M", "ranking": {"criterion": "score", "select": "top", "n": 1, "score": {
    "factors": [{"name": "attribute:rating", "orientation": 1}], "min_assets": 3}}}
CAP = {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "market_cap", "op": ">", "value": 0}]}
ETF = filt("asset_class", ("etf",))
EQUITY = filt("asset_class", ("equity",))


def selection(out, day: str) -> dict:
    return next(x for x in out.backtest.data_snapshot["universe"]["selections"] if x["date"][:10] == day)


def warning(out, code: str = "attribute_value_incompatible") -> dict:
    return next(w for w in out.warnings if w["code"] == code)


def ledger_row(world, symbol: str, attribute: str, valid_from: str, text: str, available: str = "2016-01-04") -> None:
    """A text row in a numeric input: the import refuses it now, but the ledger can hold one (rows copied by the migration from
    ``asset_attributes``, an older import): the run must cope."""
    world.s.add(AssetAttributeVersion(
        asset_id=world.assets[symbol].id, attribute=attribute, valid_from=pd.Timestamp(valid_from).date(), version=1, value_text=text,
        available_at=pd.Timestamp(available, tz="UTC").to_pydatetime(), availability_status="evidenced",
        availability_evidence="doc (synthetic)", source="old feed (synthetic)", source_kind="legacy_import",
        imported_at=datetime(2016, 1, 4, tzinfo=UTC)))
    world.s.flush()


def ratings(world) -> None:
    import_attributes(world.s, csv(*[evidenced(t, "rating", "2016-01-04", v, "2016-01-04")
                                     for t, v in (("AAA3", "5"), ("BBB3", "7"), ("CCC3", "2"), ("DDD3", "4"))]), "registry")


# --- D1: the type belongs to the row ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("uni", [GT3, TOP1, SCORE], ids=["filter", "ranking", "score"])
def test_d1_a_future_text_row_changes_nothing_before_it_is_known(world, uni):
    """Control without the row, bit for bit: selections, weights and NAV until the text row is known (2019-06-20), whichever way
    the attribute is read; then the text is not a number for that asset."""
    ratings(world)
    ctl = run(world.s, uni)
    import_attributes(world.s, csv(evidenced("BBB3", "rating", "2019-06-03", "AA", "2019-06-20")), "registry")
    out = run(world.s, uni)
    identical_until(ctl, out, "2019-06-28")
    assert out.backtest.data_snapshot["universe"]["selections"][:40] == ctl.backtest.data_snapshot["universe"]["selections"][:40]
    assert "BBB3" in members(ctl)["2019-08-01"] or uni is not GT3
    assert "BBB3" not in members(out)["2019-08-01"]


def test_d1_a_text_row_only_of_another_listing_or_the_opposite_order_changes_nothing_before(world):
    """Text first, number later: the text row does not turn the later number into text, nor the reverse for the earlier bars."""
    import_attributes(world.s, csv(evidenced("AAA3", "rating", "2016-01-04", "AA", "2016-01-04"),
                                   evidenced("BBB3", "rating", "2016-01-04", "5", "2016-01-04")), "registry")
    before = run(world.s, GT3)
    import_attributes(world.s, csv(evidenced("AAA3", "rating", "2019-06-03", "6", "2019-06-20")), "registry")
    after = run(world.s, GT3)
    identical_until(before, after, "2019-06-28")
    assert members(before)["2019-06-03"] == ["BBB3"] and members(after)["2019-08-01"] == ["AAA3", "BBB3"]


def test_d1_a_known_text_value_under_a_numeric_filter_is_not_eligible_and_said_so(world):
    """Not eligible, reason ``incompatible_value: rating``, on the selections it is known; another asset is untouched."""
    ratings(world)
    import_attributes(world.s, csv(evidenced("BBB3", "rating", "2019-06-03", "AA", "2019-06-20")), "registry")
    out = run(world.s, GT3)
    sel = selection(out, "2019-07-01")
    assert sel["excluded"]["incompatible_value: rating"] == {"count": 1, "symbols": ["BBB3"]}
    assert sel["members"] == ["AAA3", "DDD3"]
    assert selection(out, "2019-06-03")["members"] == ["AAA3", "BBB3", "DDD3"]        # valid, not yet known
    row = warning(out)["rows"][0]
    assert (row["symbol"], row["attribute"], row["version"], row["value"]) == ("BBB3", "rating", 1, "AA")
    assert row["first_decision"] == "2019-07-01" and row["needed"] == "numeric" and row["source"] == "registry"


def test_d1_a_numeric_looking_text_is_not_converted(world):
    """value_type=text: "5" is text, by the row's own declaration. A numeric filter does not read it as 5."""
    import_attributes(world.s, b"symbol,attribute,valid_from,value,available_at,availability_evidence,value_type\n"
                               b"AAA3,rating,2016-01-04,5,2016-01-04,doc,text\nBBB3,rating,2016-01-04,5,2016-01-04,doc,numeric\n", "x")
    assert world.s.scalars(select(AssetAttributeVersion.value_text).where(
        AssetAttributeVersion.asset_id == world.assets["AAA3"].id)).one() == "5"
    out = run(world.s, GT3)
    assert selection(out, "2017-02-01")["members"] == ["BBB3"]
    assert selection(out, "2017-02-01")["excluded"]["incompatible_value: rating"]["symbols"] == ["AAA3"]
    # nor does a ranking: a text "9" would beat the 5 if it were read as a number
    import_attributes(world.s, b"symbol,attribute,valid_from,value,available_at,availability_evidence,value_type\n"
                               b"CCC3,rating,2016-01-04,9,2016-01-04,doc,text\n", "x")
    top = selection(run(world.s, TOP1), "2017-02-01")
    assert top["members"] == ["BBB3"] and sorted(top["excluded"]["incompatible_value: rating (ranking)"]["symbols"]) == ["AAA3", "CCC3"]


def test_d1_a_number_under_a_category_filter_is_not_turned_into_a_label(world):
    """sector = 123 under ``in`` and ``not_in``: neither a label "123.0" nor a pass of ``not_in``."""
    import_attributes(world.s, csv(evidenced("AAA3", "sector", "2016-01-04", "123", "2016-01-04"),
                                   evidenced("BBB3", "sector", "2016-01-04", "Energy", "2016-01-04")), "registry")
    allowed = selection(run(world.s, filt("sector", ("energy", "123.0"))), "2017-02-01")
    assert allowed["members"] == ["BBB3"] and allowed["excluded"]["incompatible_value: sector"]["symbols"] == ["AAA3"]
    uni = {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "sector", "op": "not_in", "value": ["banks"]}]}
    assert selection(run(world.s, uni), "2017-02-01")["members"] == ["BBB3"]
    assert warning(run(world.s, uni))["rows"][0]["needed"] == "text"


def test_d1_a_number_correcting_a_text_makes_the_asset_eligible_from_when_it_is_known(world):
    import_attributes(world.s, csv(evidenced("AAA3", "rating", "2016-01-04", "AA", "2016-01-04")), "registry")
    import_attributes(world.s, csv(evidenced("AAA3", "rating", "2016-01-04", "6", "2019-06-17")), "correction")
    m = members(run(world.s, GT3))
    assert m["2019-06-03"] == [] and m["2019-07-01"] == ["AAA3"]
    assert [x["value"] for x in attribute_history(world.s, "AAA3", "rating")] == ["AA", 6.0]     # versions stay distinct


def test_d1_ranking_and_score_report_the_reason_and_leave_the_others(world):
    ratings(world)
    import_attributes(world.s, csv(evidenced("BBB3", "rating", "2019-06-03", "AA", "2019-06-20")), "registry")
    top = run(world.s, TOP1)
    assert selection(top, "2019-07-01")["members"] == ["AAA3"]                      # BBB3 had the highest rating, 7
    assert selection(top, "2019-07-01")["excluded"]["incompatible_value: rating (ranking)"]["symbols"] == ["BBB3"]
    score = run(world.s, SCORE)
    assert selection(score, "2019-07-01")["members"] == ["AAA3"]
    assert selection(score, "2019-07-01")["excluded"]["incompatible_value: score (ranking)"]["symbols"] == ["BBB3"]


def test_d1_factor_study_and_neutralization_groups(world):
    """The score path of a study; a number among the groups is no group."""
    ratings(world)
    import_attributes(world.s, csv(*[evidenced(t, "sector", "2016-01-04", s, "2016-01-04")
                                     for t, s in (("AAA3", "A"), ("BBB3", "A"), ("CCC3", "B"))], evidenced("DDD3", "sector", "2016-01-04", "9", "2016-01-04")),
                      "registry")
    study = _study({"factors": [{"name": "attribute:rating", "orientation": 1}], "neutralize_groups": "sector", "min_assets": 3})
    res = run_factor_study(runner(world.s), cfg(None), study)
    assert {p["scored"] for p in res["periods"]} == {3}
    rows = [w for w in res["warnings"] if w["code"] == "attribute_value_incompatible"][0]["rows"]
    assert [(r["symbol"], r["attribute"]) for r in rows] == [("DDD3", "sector")]
    assert res["attributes_pit"]["incompatible"]["DDD3"][0]["value"] == 9.0


# --- D2: asset_class rows, on the bars each is valid and known (B4.0.2: the register fills none, tests/integration/test_b402_asset_class.py) ---
# AAA3 is equity in the register; a row says etf.

def test_d2_validity_before_the_decision_and_known_classifies(world):
    import_attributes(world.s, csv(evidenced("AAA3", "asset_class", "2016-01-04", "etf", "2016-01-04")), "registry")
    assert members(run(world.s, ETF))["2017-02-01"] == ["AAA3"]
    assert "AAA3" not in members(run(world.s, EQUITY))["2017-02-01"]


def test_d2_validity_after_the_decision_leaves_the_class_unknown_until_it_starts(world):
    """Known since 2017-01-16, valid from 2019-03-11: no class on 2019-03-01, etf on 2019-04-01."""
    import_attributes(world.s, csv(evidenced("AAA3", "asset_class", "2019-03-11", "etf", "2017-01-16")), "registry")
    m, e = run(world.s, ETF), members(run(world.s, EQUITY))
    assert members(m)["2019-03-01"] == [] and "AAA3" not in e["2019-03-01"]
    assert "AAA3" in selection(m, "2019-03-01")["excluded"]["no data: asset_class"]["symbols"]
    assert members(m)["2019-04-01"] == ["AAA3"] and "AAA3" not in e["2019-04-01"]


def test_d2_valid_but_published_later_is_invisible_before(world):
    """Valid since 2016, published on 2019-06-17: bit for bit the control before it; not applied to the whole life."""
    ctl = run(world.s, ETF)
    import_attributes(world.s, csv(evidenced("AAA3", "asset_class", "2016-01-04", "etf", "2019-06-17")), "registry")
    out = run(world.s, ETF)
    identical_until(ctl, out, "2019-06-14")
    assert members(out)["2019-06-03"] == [] and members(out)["2019-07-01"] == ["AAA3"]
    assert "AAA3" not in members(run(world.s, EQUITY))["2019-07-01"]
    rec = out.backtest.data_snapshot["universe"]["classification"]["asset_class"]
    assert rec["listings_with_history"] == ["AAA3"] and rec["listings_without_history"] == ["BBB3", "CCC3", "DDD3"]


def test_d2_a_retroactive_correction_applies_from_when_it_is_known(world):
    """etf known in 2017-01-16 for 2016-01-04; corrected to fund, published on 2019-06-17. No class before 2017; etf until the
    correction; fund after. Neither row reaches back."""
    import_attributes(world.s, csv(evidenced("AAA3", "asset_class", "2016-01-04", "etf", "2017-01-16")), "registry")
    import_attributes(world.s, csv(evidenced("AAA3", "asset_class", "2016-01-04", "fund", "2019-06-17")), "correction")
    e, m, f = (members(run(world.s, x)) for x in (EQUITY, ETF, filt("asset_class", ("fund",))))
    assert "AAA3" not in e["2017-01-02"] and m["2017-01-02"] == []
    assert m["2017-02-01"] == ["AAA3"] and m["2019-06-03"] == ["AAA3"] and f["2019-06-03"] == []
    assert m["2019-07-01"] == [] and f["2019-07-01"] == ["AAA3"]


def test_d2_absence_of_proven_information_is_not_a_proof_and_stays_flagged(world):
    """No row: the class is unknown for the whole life, said in a warning (no longer the register, no longer an info). A row without
    evidence the run would need earlier: refused as any attribute; under the permission, assumed from its valid_from, no class before."""
    out = run(world.s, EQUITY)
    assert members(out)["2017-02-01"] == [] and "asset_class_unknown" in codes(out) and "universe_classification_unbounded" not in codes(out)
    assert out.backtest.data_snapshot["universe"]["classification"]["asset_class"]["listings_without_history"] == ["AAA3", "BBB3", "CCC3", "DDD3"]
    import_attributes(world.s, csv(unknown("AAA3", "asset_class", "2018-03-12", "etf")), "registry")
    with pytest.raises(DataQualityError) as exc:
        run(world.s, EQUITY)
    assert exc.value.errors["AAA3"][0]["attribute"] == "asset_class"
    out = run(world.s, ETF, attributes_pit_override=True)
    assert members(out)["2018-03-01"] == [] and members(out)["2018-04-02"] == ["AAA3"]
    assert {"attributes_not_pit", "asset_class_unknown"} <= codes(out)


def test_d2_rules_v9_keeps_no_value_before_the_first_row(world):
    """rules_v0..v9 unchanged: the reading the runs recorded under them keep."""
    import_attributes(world.s, csv(evidenced("AAA3", "asset_class", "2019-03-11", "equity", "2017-01-16")), "registry")
    m = members(run(world.s, EQUITY, rules=xr.RULES_V9))
    assert "AAA3" not in m["2019-03-01"] and "AAA3" in m["2019-04-01"]
    rec = run(world.s, EQUITY, rules=xr.RULES_V9).backtest.data_snapshot["universe"]["classification"]["asset_class"]
    assert "listings_with_history" not in rec and rec["point_in_time"] == ["AAA3"] and rec["unbounded"] == ["BBB3", "CCC3", "DDD3"]


# --- D3: a value of the wrong type in a numeric input ------------------------------------------------------------------------------

def test_d3_the_import_refuses_a_text_value_of_a_numeric_attribute_writing_nothing(world):
    s = world.s
    with pytest.raises(ValidationError, match="'shares_outstanding' is numeric and the value 'n/a'"):
        import_attributes(s, csv(evidenced("AAA3", "sector", "2016-01-04", "Energy", "2016-01-04"),
                                 evidenced("BBB3", "shares_outstanding", "2016-01-04", "n/a", "2016-01-04")), "registry")
    assert s.query(AssetAttributeVersion).count() == 0 and s.query(AssetAttribute).count() == 0


@pytest.mark.parametrize("content,match", [
    (b"symbol,attribute,valid_from,value,value_type\nAAA3,rating,2016-01-04,AA,numeric\n", "numeric and the value 'AA'"),
    (b"symbol,attribute,valid_from,value,value_type\nAAA3,roe,2016-01-04,1,text\n", "cannot be declared as text"),
    (b"symbol,attribute,valid_from,value,value_type\nAAA3,rating,2016-01-04,1,date\n", "value_type 'date'"),
    (b"symbol,attribute,valid_from,value\nAAA3,rating,2016-01-04,nan\n", "not a finite number"),
    (b"symbol,attribute,valid_from,value\nAAA3,rating,2016-01-04,inf\n", "not a finite number"),
], ids=["declared_numeric", "declared_text_on_numeric", "unknown_type", "nan", "inf"])
def test_d3_the_import_validates_the_declared_type(world, content, match):
    with pytest.raises(ValidationError, match=match):
        import_attributes(world.s, content, "x")
    assert world.s.query(AssetAttributeVersion).count() == 0


def test_d3_a_stored_text_value_leaves_that_asset_without_data_and_does_not_touch_the_others(world):
    """shares_outstanding: AAA3 and DDD3 numbers; CCC3 "n/a", in the ledger since before the validation, valid and known from 2019-06.
    The run goes on: CCC3 number until then, no data after, no zero (a zero fails ``> 0`` with another reason, a conversion passes)."""
    s = world.s
    import_attributes(s, csv(*[evidenced(t, "shares_outstanding", "2016-01-04", "1000", "2016-01-04") for t in ("AAA3", "CCC3", "DDD3")]),
                      "registry")
    ctl = run(s, CAP)
    ledger_row(world, "CCC3", "shares_outstanding", "2019-06-03", "n/a", "2019-06-20")
    out = run(s, CAP)
    identical_until(ctl, out, "2019-06-28")
    sel = selection(out, "2019-07-01")
    assert sel["members"] == ["AAA3", "DDD3"]
    assert sel["excluded"]["incompatible_value: market_cap"]["symbols"] == ["CCC3"]
    assert "no data: market_cap" not in sel["excluded"] or "CCC3" not in sel["excluded"]["no data: market_cap"]["symbols"]
    w = warning(out)
    assert w["level"] == "warning" and "'n/a'" in w["message"] and "old feed" in w["message"]
    row = w["rows"][0]
    assert (row["symbol"], row["attribute"], row["version"], row["value"], row["source"], row["source_kind"], row["first_decision"]) == (
        "CCC3", "shares_outstanding", 1, "n/a", "old feed (synthetic)", "legacy_import", "2019-07-01")
    assert out.backtest.data_snapshot["universe"]["attributes_pit"]["incompatible"]["CCC3"][0]["value"] == "n/a"
    assert out.engine.weights["CCC3"].loc["2019-07-03":].eq(0).all()
    assert out.engine.weights["AAA3"].loc["2019-07-03":].gt(0).all()


def test_d3_a_text_value_known_after_the_run_is_not_warned(world):
    s = world.s
    import_attributes(s, csv(evidenced("AAA3", "shares_outstanding", "2016-01-04", "1000", "2016-01-04")), "registry")
    ledger_row(world, "CCC3", "shares_outstanding", "2019-06-03", "n/a", "2019-06-20")
    out = run(s, CAP, end="2019-05-31")
    assert "attribute_value_incompatible" not in codes(out)
    assert "incompatible" not in out.backtest.data_snapshot["universe"]["attributes_pit"]


@pytest.mark.parametrize("attribute,uni", [
    ("book_equity", {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "book_to_market", "op": ">", "value": 0}]}),
    ("net_income", {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "roe", "op": ">", "value": 0}]}),
    ("roe", {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "roe", "op": ">", "value": 0}]}),
    ("market_cap", CAP),
])
def test_d3_every_numeric_input_is_handled(world, attribute, uni):
    s = world.s
    rows = [evidenced("AAA3", n, "2016-01-04", "100", "2016-01-04") for n in ("market_cap", "book_equity", "net_income", "roe")]
    rows += [evidenced("BBB3", n, "2016-01-04", "100", "2016-01-04") for n in ("market_cap", "book_equity", "net_income", "roe") if n != attribute]
    import_attributes(s, csv(*rows), "registry")
    ledger_row(world, "BBB3", attribute, "2016-01-04", "n/a")
    out = run(s, uni)
    assert "AAA3" in members(out)["2017-02-01"]
    assert warning(out)["rows"][0]["symbol"] == "BBB3"
    # another input resolves the criterion: roe from net_income / book_equity, or the other way round; no input does for the others
    assert ("BBB3" in members(out)["2017-02-01"]) == (attribute in ("net_income", "roe"))


def test_d3_experiment_and_snapshot_hold_the_warning_and_replay_exactly(world):
    s = world.s
    import_attributes(s, csv(*[evidenced(t, "shares_outstanding", "2016-01-04", "1000", "2016-01-04") for t in ("AAA3", "DDD3")]), "registry")
    ledger_row(world, "CCC3", "shares_outstanding", "2019-06-03", "n/a", "2019-06-20")
    orig = execute(s, svc.create(s, spec(CAP), "typed"))
    assert orig.status == "succeeded", orig.error
    assert orig.results["display"]["attribute_value_incompatible"][0]["rows"][0]["symbol"] == "CCC3"
    snap = s.get(DatasetSnapshot, orig.dataset_snapshot_id)
    pit = next(i for i in snap.manifest["items"] if i["key"].startswith("attributes_pit:"))
    assert pit["value"]["incompatible"]["CCC3"][0]["value"] == "n/a"
    rep = run_queued(s, s.get(type(orig), svc.reproduce(s, orig.id, "snapshot").id))
    assert rep.status == "succeeded" and rep.reproduction["exact"], rep.reproduction["result_differences"][:3]


def test_d3_by_the_api_import_refused_and_run_with_the_warning(world):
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
        r = c.post("/universes/attributes", files={"file": ("a.csv", csv(evidenced("AAA3", "shares_outstanding", "2016-01-04", "n/a", "2016-01-04")))},
                   data={"source": "x"})
        assert r.status_code == 422 and "'n/a' is not a number" in r.text
        assert c.get("/universes/attributes").json() == []                      # nothing written
        r = c.post("/universes/attributes", files={"file": ("a.csv", csv(evidenced("AAA3", "shares_outstanding", "2016-01-04", "1000", "2016-01-04"),
                                                                         evidenced("DDD3", "shares_outstanding", "2016-01-04", "1000", "2016-01-04")))},
                   data={"source": "x"})
        assert r.status_code == 201
        ledger_row(world, "CCC3", "shares_outstanding", "2017-01-16", "n/a")
        r = c.post("/backtests", json=cfg(CAP).model_dump(mode="json"))
        assert r.status_code < 300, r.text
        body = c.get(f"/backtests/{r.json()['id']}").json()
        w = next(x for x in body["warnings"] if x["code"] == "attribute_value_incompatible")
        assert w["rows"][0]["symbol"] == "CCC3" and w["rows"][0]["value"] == "n/a"
