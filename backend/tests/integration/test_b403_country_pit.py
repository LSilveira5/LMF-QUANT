"""B4.0.3 F7 (decision of the user: option B, the policy of asset_class, no exception): the criterion ``country`` under rules_v10.

Acceptance: ``country`` means the LISTING country and reads only rows of the ledger attribute ``listing_country`` valid and known at the
decision. The register (``assets.market``, and its other fields) fills no bar: unknown before the first known row, after valid_to and
without rows -> ``no data: country``, excluded, ``not_in`` included; warning ``country_unknown``. Nothing is derived from the venue. The
other country facts (``domicile_country``, ``risk_country``, ``incorporation_country``) are distinct plain attributes, never read for it;
the four import as ISO 3166-1 alpha-2 codes only. A later change of the register changes no rules_v10 decision (bit-exact, same as_of,
with and without history); a future row reaches no earlier decision; a correction counts from its own instant; dynamic entry is kept;
``country_unknown`` survives every derived study; rules_v0..v9 read ``market`` as recorded. SYNTHETIC data."""

from __future__ import annotations

import io
import json
import zipfile
from datetime import UTC, date, datetime

import pandas as pd
import pytest

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.countries import ISO_3166_1_ALPHA2
from lmf_quant.core.enums import AssetClass, InstrumentType
from lmf_quant.core.errors import ValidationError
from lmf_quant.data import attribute_pit as ap
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import AssetAttributeVersion, DataProvider
from lmf_quant.research.factor_study import run_factor_study
from lmf_quant.research.sensitivity import run_sensitivity
from lmf_quant.research.walk_forward import run_walk_forward
from lmf_quant.services import experiments as svc
from lmf_quant.services import instruments as ins
from lmf_quant.services.provenance import experiment_provenance
from lmf_quant.services.universes import import_attributes
from tests.comparison import assert_identical_bits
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
    identical_until,
    members,
    run,
    runner,
    world,  # noqa: F401  (fixture)
)
from tests.integration.test_b402_asset_class import _delisted_during_the_run
from tests.integration.test_b402_warning_propagation import GRID, _client, data, of, spec_of, wf_real
from tests.integration.test_research_execution_integrity import WF_GRID, _norm_json, committed_world  # noqa: F401  (fixture)

pytestmark = pytest.mark.integration
LC = "listing_country"
IN_BR = filt("country", ("BR",))
NOT_IN_US = {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "country", "op": "not_in", "value": ["US"]}]}
NEUTRAL = {"type": "dynamic", "rebalance": "M", "ranking": {"criterion": "score", "select": "top", "n": 2, "score": {
    "factors": [{"name": "momentum", "window": 21, "skip": 0}], "neutralize_groups": "country", "min_assets": 3}}}
FILTER_AND_SCORE = {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "country", "op": "in", "value": ["BR", "US"]}],
                    "ranking": {"criterion": "score", "select": "top", "n": 2, "score": {
                        "factors": [{"name": "momentum", "window": 21, "skip": 0}], "min_assets": 3}}}
PATHS = {"in": IN_BR, "not_in": NOT_IN_US, "neutralize": NEUTRAL, "filter_and_score": FILTER_AND_SCORE}
NEUTRAL_STUDY = {"factors": [{"name": "momentum", "window": 21, "skip": 0}], "neutralize_groups": "country", "min_assets": 3}
AS_OF = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1)).isoformat()      # after the imports of a test: one state for every run of it


def selection(out, day: str) -> dict:
    return next(x for x in out.backtest.data_snapshot["universe"]["selections"] if x["date"][:10] == day)


def warning(out, code: str = ap.COUNTRY_UNKNOWN_CODE) -> dict:
    return next(w for w in out.warnings if w["code"] == code)


def row_of(out, symbol: str) -> dict:
    return next(r for r in warning(out)["rows"] if r["symbol"] == symbol)


def assert_same_run(a, b) -> None:
    """Selections, weights, quantities and the whole time series: the same bits (tests.comparison criterion 1), and the same warnings."""
    assert a.backtest.data_snapshot["universe"]["selections"] == b.backtest.data_snapshot["universe"]["selections"]
    for name in ("weights", "quantities", "timeseries"):
        assert_identical_bits(getattr(a.engine, name), getattr(b.engine, name), name)
    assert ([w for w in a.warnings if w["code"] in ap.PIT_WARNING_CODES] == [w for w in b.warnings if w["code"] in ap.PIT_WARNING_CODES])
    assert a.backtest.data_snapshot["universe"].get("classification") == b.backtest.data_snapshot["universe"].get("classification")


def register(world, market: str | None) -> None:
    for t in SYMS:
        world.assets[t].market = market
    world.s.flush()


def patch_register(world) -> None:
    """Every register field a country could be guessed from - market, the register's own listing_country (from the venue), exchange
    aside (another venue is another listing) - and others: nothing of it may reach a rules_v10 decision."""
    for k, t in enumerate(SYMS):
        a = world.assets[t]
        a.market, a.listing_country = ("US", "CN", None, "TW")[k], ("US", None, "CN", "JP")[k]
        a.asset_class, a.name = AssetClass.ETF.value, f"renamed {t} (synthetic)"
    world.s.flush()


def proved_rows(world) -> None:
    """A history: AAA3 BR known 2018-05-10, BBB3 US known 2017-03-10, CCC3 BR known 2017-08-10; DDD3 has none."""
    import_attributes(world.s, csv(evidenced("AAA3", LC, "2016-01-04", "BR", "2018-05-10"),
                                   evidenced("BBB3", LC, "2016-01-04", "US", "2017-03-10"),
                                   evidenced("CCC3", LC, "2016-01-04", "BR", "2017-08-10")), "registry")


# --- the example of the audit, and the rule ---------------------------------------------------------------------------------------

def test_audit_example_patch_market_br_to_us_changes_nothing(world):
    """The audit: register market BR, filter country in [BR], PATCH BR -> US with the same as_of. 0.16.1 changed decisions from the first
    date; now the register is not read at all."""
    register(world, "BR")
    proved_rows(world)
    before = run(world.s, IN_BR, as_of=AS_OF)
    assert selection(before, "2018-05-01")["members"] == ["CCC3"] and selection(before, "2018-06-01")["members"] == ["AAA3", "CCC3"]
    register(world, "US")
    assert_same_run(before, run(world.s, IN_BR, as_of=AS_OF))


def test_before_the_first_known_row_the_country_is_unknown_not_the_register(world):
    register(world, "BR")
    import_attributes(world.s, csv(evidenced("AAA3", LC, "2016-01-04", "BR", "2018-05-10")), "registry")
    out = run(world.s, IN_BR)
    sel = selection(out, "2018-05-01")
    assert sel["members"] == [] and "AAA3" in sel["excluded"]["no data: country"]["symbols"]
    assert not any(k.startswith("filter country") for k in sel["excluded"])
    assert selection(out, "2018-06-01")["members"] == ["AAA3"]
    assert out.engine.weights["AAA3"].loc[:"2018-06-01"].eq(0).all() and out.engine.weights["AAA3"].loc["2018-06-04"] > 0   # T+1
    row = row_of(out, "AAA3")
    assert row == {"symbol": "AAA3", "decisions_without_country": sum("2016-01-01" <= d < "2018-05-10" for d in members(out)),
                   "first_decision": "2016-01-01", "last_decision": "2018-05-01", "has_history": False, "attribute": LC}
    w = warning(out)
    assert w["level"] == "warning" and "NOT used" in w["message"] and "venue" in w["message"]
    n = sum(r["decisions_without_country"] for r in w["rows"])
    assert f"unknown on {n} decision(s) of 4 candidate(s)" in w["message"]       # counts of decisions and assets
    rec = out.backtest.data_snapshot["universe"]["classification"]["country"]
    assert rec["attribute"] == LC and rec["listings_with_history"] == ["AAA3"] and "market" in rec["rule"]
    assert rec["decisions_without_country"]["AAA3"] == row["decisions_without_country"]
    json.dumps(out.backtest.data_snapshot["universe"]["classification"], allow_nan=False)


def test_not_in_does_not_keep_an_unknown_asset(world):
    register(world, "BR")
    import_attributes(world.s, csv(evidenced("AAA3", LC, "2016-01-04", "BR", "2018-05-10")), "registry")
    out = run(world.s, NOT_IN_US)
    assert selection(out, "2018-05-01")["members"] == []
    assert selection(out, "2018-05-01")["excluded"]["no data: country"]["count"] == 4
    assert selection(out, "2018-06-01")["members"] == ["AAA3"]


def test_after_valid_to_the_country_is_unknown_and_the_register_does_not_return(world):
    register(world, "BR")
    import_attributes(world.s, b"symbol,attribute,valid_from,valid_to,value,available_at,availability_evidence\n"
                               b"AAA3,listing_country,2015-01-02,2018-03-31,BR,2015-01-02,doc\n", "registry")
    out = run(world.s, IN_BR)
    assert "AAA3" in selection(out, "2018-03-01")["members"]
    assert selection(out, "2018-04-02")["members"] == []
    assert "AAA3" in selection(out, "2018-04-02")["excluded"]["no data: country"]["symbols"]
    assert row_of(out, "AAA3")["first_decision"] == "2018-04-02" and row_of(out, "AAA3")["has_history"] is True


def test_without_rows_every_decision_is_unknown_and_the_universe_stays_in_cash(world):
    register(world, "BR")
    out = run(world.s, IN_BR)
    assert all(not m for m in members(out).values())
    assert {r["symbol"] for r in warning(out)["rows"]} == set(SYMS) and all(r["has_history"] is False for r in warning(out)["rows"])
    assert {ap.COUNTRY_UNKNOWN_CODE, "universe_empty"} <= codes(out) and "no data: country" in warning(out, "universe_empty")["message"]
    assert out.engine.weights.eq(0).all().all() and len(out.engine.orders) == 0


def test_the_register_is_not_even_handed_to_the_universe(world):
    register(world, "BR")
    proved_rows(world)
    r = runner(world.s)
    seen = {}
    real = r.universe_inputs

    def spy(*a, **k):
        inp = real(*a, **k)
        seen["inp"] = inp
        return inp

    r.universe_inputs = spy
    r.run(cfg(IN_BR), persist=False)
    assert all(v["country"] is None for v in seen["inp"].static.values())
    assert set(seen["inp"].attributes["country"].stack().dropna()) <= {"BR", "US"}


def test_no_warning_when_every_decision_has_a_country_or_the_universe_does_not_read_it(world):
    import_attributes(world.s, csv(*[evidenced(t, LC, "2015-01-02", "BR", "2015-01-02") for t in SYMS]), "registry")
    out = run(world.s, IN_BR)
    assert ap.COUNTRY_UNKNOWN_CODE not in codes(out) and members(out)["2018-05-01"] == sorted(SYMS)
    assert out.backtest.data_snapshot["universe"]["classification"]["country"]["decisions_without_country"] == {}
    other = run(world.s, {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "price", "op": ">", "value": 0}]})
    assert ap.COUNTRY_UNKNOWN_CODE not in codes(other) and "classification" not in other.backtest.data_snapshot["universe"]


def test_a_numeric_listing_country_is_incompatible_not_unknown(world):
    world.s.add(AssetAttributeVersion(
        asset_id=world.assets["AAA3"].id, attribute=LC, valid_from=date(2015, 1, 2), version=1, value_num=76.0,
        available_at=datetime(2015, 1, 2, tzinfo=UTC), availability_status="evidenced", availability_evidence="doc (synthetic)",
        source="old feed (synthetic)", source_kind="legacy_import", imported_at=datetime(2015, 1, 2, tzinfo=UTC)))
    world.s.flush()
    for uni in (IN_BR, NOT_IN_US):
        out = run(world.s, uni)
        assert "AAA3" in selection(out, "2018-05-01")["excluded"]["incompatible_value: country"]["symbols"]
        assert "AAA3" not in selection(out, "2018-05-01")["members"]                       # a number never passes not_in
        assert "AAA3" not in {r["symbol"] for r in warning(out)["rows"]}
        inc = warning(out, ap.INCOMPATIBLE_CODE)["rows"]
        assert [(r["symbol"], r["attribute"]) for r in inc] == [("AAA3", LC)]


# --- four distinct facts, never inferred from one another ----------------------------------------------------------------------------

def test_the_other_country_facts_are_never_read_for_the_listing_country(world):
    register(world, "BR")
    rows = [evidenced(t, name, "2015-01-02", "BR", "2015-01-02") for t in SYMS
            for name in ("domicile_country", "risk_country", "incorporation_country")]
    import_attributes(world.s, csv(*rows, evidenced("AAA3", LC, "2015-01-02", "US", "2015-01-02")), "registry")
    out = run(world.s, IN_BR)
    sel = selection(out, "2018-05-01")
    assert sel["members"] == [] and sorted(sel["excluded"]["no data: country"]["symbols"]) == ["BBB3", "CCC3", "DDD3"]
    assert sel["excluded"]["filter country in ['BR']"]["symbols"] == ["AAA3"]                 # listed in US, domiciled in BR
    for name in ("domicile_country", "risk_country", "incorporation_country"):             # plain point-in-time attributes
        alone = run(world.s, filt(name, ("BR",)))
        assert members(alone)["2018-05-01"] == sorted(SYMS) and ap.COUNTRY_UNKNOWN_CODE not in codes(alone)
    assert members(run(world.s, filt(LC, ("US",))))["2018-05-01"] == ["AAA3"]


def test_the_country_of_a_listing_is_not_derived_from_its_venue(world):
    """Every listing of the world trades on BVMF (a Brazilian venue, register listing_country BR): no BR is inferred from it."""
    assert {world.assets[t].exchange for t in SYMS} == {"BVMF"}
    out = run(world.s, IN_BR)
    assert all(not m for m in members(out).values()) and ap.COUNTRY_UNKNOWN_CODE in codes(out)


# --- import: ISO 3166-1 alpha-2, each fact by its own name -------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(ap.COUNTRY_ATTRIBUTES))
def test_each_country_fact_imports_an_iso_code(world, name):
    out = import_attributes(world.s, csv(evidenced("AAA3", name, "2016-01-04", "BR", "2016-01-04")), "registry")
    assert out["attributes"] == [name]
    row = world.s.query(AssetAttributeVersion).filter_by(attribute=name).one()
    assert (row.value_text, row.value_num) == ("BR", None)


@pytest.mark.parametrize("value", ["br", "Br", "BRA", "B", "XK", "EU", "UK", "ZZ", "AA", "12", "76", "Brasil", "B R"])
def test_anything_but_an_assigned_iso_code_is_refused(world, value):
    for name in ap.COUNTRY_ATTRIBUTES:
        with pytest.raises(ValidationError, match="ISO 3166-1 alpha-2"):
            import_attributes(world.s, csv(evidenced("AAA3", "sector", "2016-01-04", "x", "2016-01-04"),
                                           evidenced("BBB3", name, "2016-01-04", value, "2016-01-04")), "registry")
    assert world.s.query(AssetAttributeVersion).count() == 0          # all or nothing: the valid row of the file is not written either


def test_a_numeric_declaration_and_the_criterion_name_are_refused(world):
    body = b"symbol,attribute,valid_from,value,value_type\nAAA3,listing_country,2016-01-04,BR,numeric\n"
    with pytest.raises(ValidationError, match="cannot be numeric"):
        import_attributes(world.s, body, "registry")
    with pytest.raises(ValidationError, match="reserved"):
        import_attributes(world.s, csv(evidenced("AAA3", "country", "2016-01-04", "BR", "2016-01-04")), "registry")


def test_the_api_answers_422(world):
    with _client(world) as c:
        bad = c.post("/universes/attributes", files={"file": ("a.csv", csv(evidenced("AAA3", LC, "2016-01-04", "br", "2016-01-04")))},
                     data={"source": "registry"})
        assert bad.status_code == 422 and "ISO 3166-1 alpha-2" in bad.text
        ok = c.post("/universes/attributes", files={"file": ("a.csv", csv(evidenced("AAA3", LC, "2016-01-04", "BR", "2016-01-04")))},
                    data={"source": "registry"})
        assert ok.status_code in (200, 201), ok.text


def test_the_reference_list_is_the_assigned_set():
    assert len(ISO_3166_1_ALPHA2) == 249 and all(len(c) == 2 and c.isascii() and c.isupper() for c in ISO_3166_1_ALPHA2)
    assert {"BR", "US", "CN", "TW", "GB", "KY", "BM", "HK", "IE", "LU"} <= ISO_3166_1_ALPHA2
    assert not {"EU", "UK", "XK", "ZZ", "AA", "QM", "XA"} & ISO_3166_1_ALPHA2


# --- a later change of the register changes no decision ---------------------------------------------------------------------------------

@pytest.mark.parametrize("history", [True, False], ids=["with_history", "without_history"])
@pytest.mark.parametrize("path", list(PATHS))
def test_a_patch_of_the_register_changes_nothing_bit_exact(world, path, history):
    register(world, "BR")
    if history:
        proved_rows(world)
    before = run(world.s, PATHS[path], as_of=AS_OF)
    if history:
        assert any(m for m in members(before).values())         # the check bites: something is selected
    patch_register(world)
    assert_same_run(before, run(world.s, PATHS[path], as_of=AS_OF))


@pytest.mark.parametrize("history", [True, False], ids=["with_history", "without_history"])
def test_a_patch_of_the_register_changes_no_factor_study(world, history):
    register(world, "BR")
    if history:
        proved_rows(world)
        import_attributes(world.s, csv(evidenced("DDD3", LC, "2016-01-04", "US", "2016-01-04")), "registry")
    r = lambda: run_factor_study(runner(world.s, knowledge_as_of=AS_OF), cfg(None), _study(NEUTRAL_STUDY))     # noqa: E731
    before = r()
    if history:
        assert any(p.get("scored") for p in before["periods"])
    patch_register(world)
    after = r()
    assert before["periods"] == after["periods"] and before["classification"] == after["classification"]
    assert [w for w in before["warnings"] if w["code"] == ap.COUNTRY_UNKNOWN_CODE] == [w for w in after["warnings"] if w["code"] == ap.COUNTRY_UNKNOWN_CODE]


def test_a_future_row_reaches_no_earlier_decision_by_value_or_by_existing(world):
    """A row known on 2019-06-20 changes nothing before it; a row known after the run's end changes no field at all (not even
    has_history or listings_with_history)."""
    register(world, "BR")
    proved_rows(world)
    base = run(world.s, IN_BR, as_of=AS_OF)
    import_attributes(world.s, csv(evidenced("DDD3", LC, "2016-01-04", "BR", "2019-06-20")), "registry")
    mid = run(world.s, IN_BR, as_of=AS_OF)
    identical_until(base, mid, "2019-06-19")
    assert "DDD3" in selection(mid, "2019-07-01")["members"] and "DDD3" not in selection(base, "2019-07-01")["members"]
    import_attributes(world.s, csv(evidenced("BBB3", LC, "2016-01-04", "BR", "2022-06-01")), "registry",
                      imported_at=datetime(2022, 6, 2, tzinfo=UTC))
    late = run(world.s, IN_BR, as_of=AS_OF)
    assert_same_run(mid, late)
    assert "DDD3" in late.backtest.data_snapshot["universe"]["classification"]["country"]["listings_with_history"]


def test_a_correction_counts_from_its_own_available_at(world):
    """AAA3 listed in US (known 2015); corrected to BR, known 2018-05-10: the old value decides until then, the new one after."""
    import_attributes(world.s, csv(evidenced("AAA3", LC, "2015-01-02", "US", "2015-01-02")), "registry")
    import_attributes(world.s, csv(evidenced("AAA3", LC, "2015-01-02", "BR", "2018-05-10")), "registry")
    out = run(world.s, IN_BR)
    assert selection(out, "2018-05-01")["excluded"]["filter country in ['BR']"]["symbols"] == ["AAA3"]
    assert selection(out, "2018-06-01")["members"] == ["AAA3"]
    assert "AAA3" not in {r["symbol"] for r in warning(out)["rows"]}


# --- dynamic entry: listed later, data later, delisted ----------------------------------------------------------------------------

def test_dynamic_entry_listed_later_and_delisted_are_kept(world):
    s = world.s
    prov = s.query(DataProvider).filter_by(code="csv").one()
    sec = ins.ensure_security(s, isin="BRLATEACNOR9", name="late (synthetic)", source=SRC)
    late = ins.create_listing(s, ticker="LATE3", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                              instrument_type_source=SRC, security=sec, listed_at=date(2019, 3, 1), delisted_at=None,
                              provider_id=prov.id, provider_symbol="LATE3")
    bars = _bars(7)
    repo.upsert_bars(s, late.id, "1d", prov.id, bars[bars.index >= pd.Timestamp("2019-03-01", tz="UTC")])
    s.flush()
    _delisted_during_the_run(world)
    import_attributes(s, csv(*[evidenced(t, LC, "2015-01-02", "BR", "2015-01-02") for t in ("AAA3", "BBB3")],
                             evidenced("LATE3", LC, "2019-03-01", "BR", "2019-02-15")), "registry")
    out = runner(s).run(cfg(IN_BR, start="2018-01-02", end="2020-12-30").model_copy(update={"assets": [*SYMS, "LATE3"]}), persist=False)
    m = members(out)
    assert "LATE3" not in m["2019-02-01"] and "LATE3" in m["2019-04-01"]                    # enters when it trades and is known
    assert "BBB3" in m["2019-06-03"] and "BBB3" not in m["2019-07-01"]
    assert "BBB3" in selection(out, "2019-07-01")["excluded"]["delisted"]["symbols"]
    assert "LATE3" not in {r["symbol"] for r in warning(out)["rows"]}
    assert row_of(out, "CCC3")["first_decision"] == "2018-01-01"


def test_a_paper_account_reads_the_same_rule_and_reconciles(world):
    from sqlalchemy import select

    from lmf_quant.data.registry import ProviderRegistry
    from lmf_quant.database.models import PaperEvent, PaperNav
    from lmf_quant.services import paper
    from tests.integration.test_attributes_pit_runs import TODAY

    s = world.s
    register(world, "BR")
    md = MarketDataService(s, ProviderRegistry([]), today=TODAY)
    import_attributes(s, csv(evidenced("AAA3", LC, "2016-01-04", "BR", "2021-04-10")), "registry")
    acct = paper.create_account(s, "country", cfg(IN_BR, start="2021-01-04", end="2022-12-30", price_adjustment="cash_income",
                                                   fractional_shares=False))
    assert paper.advance(s, acct.id, date(2021, 6, 30), md)["status"] == "advanced"
    register(world, "US")
    navs = {n.ts.date().isoformat(): n.positions for n in s.scalars(select(PaperNav).where(PaperNav.account_id == acct.id))}
    assert not any(v for d, v in navs.items() if d <= "2021-05-03") and any(v for d, v in navs.items() if d >= "2021-05-05")
    blob = [e.payload for e in s.scalars(select(PaperEvent).where(PaperEvent.account_id == acct.id, PaperEvent.type == "data_warnings"))]
    assert any(w["code"] == ap.COUNTRY_UNKNOWN_CODE for p in blob for w in p["warnings"])
    out = paper.reconcile(s, acct.id, md)
    assert next(c for c in out["checks"] if c["check"] == "paper = backtest")["ok"]


def test_replay_and_live_reproduction_are_exact_after_a_patch_of_the_market(world):
    from lmf_quant.database.models import Experiment
    from tests.integration.test_attributes_pit_runs import run_queued, spec

    s = world.s
    register(world, "BR")
    proved_rows(world)
    orig = execute(s, svc.create(s, spec(IN_BR), "country"))
    assert orig.status == "succeeded", orig.error
    assert orig.results["display"][ap.COUNTRY_UNKNOWN_CODE][0]["rows"]
    register(world, "US")
    snap = run_queued(s, s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id))
    assert snap.status == "succeeded" and snap.reproduction["exact"], snap.reproduction["result_differences"][:3]
    live = run_queued(s, s.get(Experiment, svc.reproduce(s, orig.id, "live").id))
    assert live.status == "succeeded" and live.reproduction["results_identical"], live.reproduction["result_differences"][:3]


# --- rules_v0..v9 read the register as recorded -----------------------------------------------------------------------------------

@pytest.mark.parametrize("rules", [xr.RULES_V9, "rules_v7", "rules_v0"])
def test_older_rules_read_market_as_recorded_and_ignore_the_attribute(world, rules):
    register(world, "BR")
    import_attributes(world.s, csv(*[evidenced(t, LC, "2015-01-02", "US", "2015-01-02") for t in SYMS]), "registry")
    out = run(world.s, IN_BR, rules=rules)
    assert members(out)["2018-05-01"] == sorted(SYMS) and ap.COUNTRY_UNKNOWN_CODE not in codes(out)
    world.assets["AAA3"].market = "US"
    world.s.flush()
    assert members(run(world.s, IN_BR, rules=rules))["2018-05-01"] == ["BBB3", "CCC3", "DDD3"]


def test_the_v10_record_names_the_country_rule():
    rec = xr.record(xr.RULES_V10)
    assert rec["country_pit"] == "listing_country_known_only_v1" and xr.country_known_only(xr.RULES_V10)
    assert xr.country_known_only(xr.RULES_V11) and xr.record(xr.RULES_V11)["country_pit"] == rec["country_pit"]   # B4.2c: v11 keeps it
    assert xr.country_known_only(xr.RULES_V12) and xr.record(xr.RULES_V12)["country_pit"] == rec["country_pit"]   # V12: v12 too
    assert not any(xr.country_known_only(v) for v in xr.VERSIONS if v not in (xr.RULES_V10, xr.RULES_V11, xr.RULES_V12))
    assert all("country_pit" not in xr.record(v) for v in xr.VERSIONS if v not in (xr.RULES_V10, xr.RULES_V11, xr.RULES_V12))


# --- mutations: the checks above fail for the right reason ------------------------------------------------------------------------------

def _fills_from_the_register(monkeypatch) -> None:
    """The reading of 0.16.1: the register's market."""
    real = BacktestRunner._country_known

    def mutant(self, ucfg, cfg_, full_index, symbols, live, warnings, ledger, pit_panel):
        panel, rec = real(self, ucfg, cfg_, full_index, symbols, live, warnings, ledger, pit_panel)
        for a in self._country_assets:
            panel[a.symbol] = panel[a.symbol].where(panel[a.symbol].notna(), a.market)
        return panel, rec

    real_inputs = BacktestRunner.universe_inputs

    def spy(self, ucfg, cfg_, assets, *a, **k):
        self._country_assets = assets
        return real_inputs(self, ucfg, cfg_, assets, *a, **k)

    monkeypatch.setattr(BacktestRunner, "_country_known", mutant)
    monkeypatch.setattr(BacktestRunner, "universe_inputs", spy)


@pytest.mark.parametrize("path", list(PATHS))
def test_mutation_register_fill_breaks_the_bit_exact_check(world, monkeypatch, path):
    register(world, "BR")
    proved_rows(world)
    _fills_from_the_register(monkeypatch)
    before = run(world.s, PATHS[path], as_of=AS_OF)
    patch_register(world)
    with pytest.raises(AssertionError):
        assert_same_run(before, run(world.s, PATHS[path], as_of=AS_OF))


def test_mutation_register_fill_breaks_the_example(world, monkeypatch):
    register(world, "BR")
    import_attributes(world.s, csv(evidenced("AAA3", LC, "2016-01-04", "BR", "2018-05-10")), "registry")
    _fills_from_the_register(monkeypatch)
    assert selection(run(world.s, IN_BR), "2018-05-01")["members"] == sorted(SYMS)    # the leak the rule closes


def test_mutation_without_the_criterion_mapping_no_row_is_read(world, monkeypatch):
    """``attribute_inputs`` without ``country -> listing_country``: the ledger panel is never built, every decision is unknown (the
    check of test_no_warning_when_every_decision_has_a_country... fails)."""
    import_attributes(world.s, csv(*[evidenced(t, LC, "2015-01-02", "BR", "2015-01-02") for t in SYMS]), "registry")
    real = ap.attribute_inputs
    monkeypatch.setattr(ap, "attribute_inputs", lambda criteria, price: real(criteria, price) - {LC})
    out = run(world.s, IN_BR)
    assert members(out)["2018-05-01"] == [] and ap.COUNTRY_UNKNOWN_CODE in codes(out)


def test_mutation_without_the_type_mapping_the_incompatible_row_is_not_named(world, monkeypatch):
    world.s.add(AssetAttributeVersion(
        asset_id=world.assets["AAA3"].id, attribute=LC, valid_from=date(2015, 1, 2), version=1, value_num=76.0,
        available_at=datetime(2015, 1, 2, tzinfo=UTC), availability_status="evidenced", availability_evidence="doc (synthetic)",
        source="old feed (synthetic)", source_kind="legacy_import", imported_at=datetime(2015, 1, 2, tzinfo=UTC)))
    world.s.flush()
    monkeypatch.setattr(ap, "criterion_attributes", lambda names: set(names))
    assert ap.INCOMPATIBLE_CODE not in codes(run(world.s, IN_BR))


def test_mutation_without_the_iso_check_a_lowercase_code_is_imported(world, monkeypatch):
    from lmf_quant.services import universes

    monkeypatch.setattr(universes, "is_iso_country", lambda v: True)
    import_attributes(world.s, csv(evidenced("AAA3", LC, "2016-01-04", "br", "2016-01-04")), "registry")
    assert world.s.query(AssetAttributeVersion).one().value_text == "br"


# --- country_unknown survives every derived study ---------------------------------------------------------------------------------

def _country_scenario(world) -> BacktestConfig:
    register(world, "BR")
    import_attributes(world.s, csv(evidenced("AAA3", LC, "2016-01-04", "BR", "2016-01-04"),
                                   evidenced("BBB3", LC, "2016-01-04", "BR", "2019-06-20")), "registry")
    base = cfg(IN_BR).model_dump(mode="json")
    base.update(strategy="SMA_CROSSOVER", parameters={"fast_period": 10, "slow_period": 60})
    return BacktestConfig.model_validate(base)


def test_country_unknown_through_sensitivity_walk_forward_and_experiments(world):
    base = _country_scenario(world)
    code = ap.COUNTRY_UNKNOWN_CODE
    sens = run_sensitivity(world.s, base, GRID, "sharpe", data=data(world))
    entries = of(sens.warnings, code)
    assert entries and all(w["level"] == "warning" and w["rows"] and w["context"]["study"] == "sensitivity" for w in entries)
    assert sum(w["context"]["count"] for w in entries) == 2
    assert {r["attribute"] for w in entries for r in w["rows"]} == {LC}
    res = wf_real(world, base)
    places = [p for w in of(res.warnings, code) for p in w["context"]["where"]]
    assert {p["phase"] for p in places} == {"train", "test", "static"}
    assert all(w["context"]["study"] == "walk_forward" and w["rows"] for w in of(res.warnings, code))
    exps = []
    for study in ({"type": "sensitivity", "grid": GRID, "metric": "sharpe"}, {"type": "walk_forward", "grid": GRID, "train_months": 24,
                                                                                "test_months": 12}, {"type": "backtest"}):
        e = execute(world.s, svc.create(world.s, spec_of(base, study), study["type"]))
        assert e.status == "succeeded", e.error
        assert of(e.results["display"][code], code) and of(experiment_provenance(world.s, e)["warnings"], code)
        exps.append(e)
    cmp = svc.compare(world.s, [exps[0].id, exps[2].id])
    assert all(of(block["warnings"], code) for block in cmp["provenance"])


def test_country_unknown_through_the_factor_study(world):
    register(world, "BR")
    import_attributes(world.s, csv(*[evidenced(t, LC, "2015-01-02", v, "2015-01-02") for t, v in (("AAA3", "BR"), ("BBB3", "US"),
                                                                                                   ("CCC3", "BR"))]), "registry")
    res = run_factor_study(runner(world.s), cfg(None), _study(NEUTRAL_STUDY))
    w = next(x for x in res["warnings"] if x["code"] == ap.COUNTRY_UNKNOWN_CODE)
    assert w["level"] == "warning" and [r["symbol"] for r in w["rows"]] == ["DDD3"]
    assert res["classification"]["country"]["listings_without_history"] == ["DDD3"]
    sp = spec_of(cfg(None), {"type": "factor", "quantiles": 2, "score": NEUTRAL_STUDY})
    e = execute(world.s, svc.create(world.s, sp, "factor"))
    assert e.status == "succeeded", e.error
    assert of(e.results["display"][ap.COUNTRY_UNKNOWN_CODE], ap.COUNTRY_UNKNOWN_CODE)


def test_country_unknown_through_monte_carlo_and_the_exports(world):
    base = _country_scenario(world).model_copy(update={"strategy": "BUY_AND_HOLD", "parameters": {}})
    out = runner(world.s).run(base, persist=True)
    world.s.flush()
    code = ap.COUNTRY_UNKNOWN_CODE
    with _client(world) as c:
        r = c.post("/research/monte-carlo", json={"backtest_id": str(out.backtest.id), "method": "bootstrap", "n_sims": 20, "seed": 5})
        assert r.status_code == 201, r.text
        mc = next(w for w in r.json()["result"]["warnings"] if w["code"] == code)
        assert mc["level"] == "warning" and mc["context"]["study"] == "monte_carlo" and mc["rows"]
        bid = out.backtest.id
        js = json.loads(c.get(f"/backtests/{bid}/export?format=json").content)
        assert next(w for w in js["warnings"] if w["code"] == code)["rows"][0]["attribute"] == LC
        z = zipfile.ZipFile(io.BytesIO(c.get(f"/backtests/{bid}/export?format=csv").content))
        table = pd.read_csv(io.BytesIO(z.read("warnings.csv")))
        row = table[table["code"] == code].iloc[0]
        assert row["level"] == "warning" and json.loads(row["rows"])[0]["attribute"] == LC
        xl = c.get(f"/backtests/{bid}/export?format=xlsx")
        assert xl.status_code == 200, xl.text
        sheet = pd.read_excel(io.BytesIO(xl.content), sheet_name="warnings")
        assert json.loads(sheet[sheet["code"] == code].iloc[0]["rows"])[0]["attribute"] == LC


# --- parallel workers (real processes, committed data). LAST: the committed world commits a "csv" provider -----------------------------

PAR_UNI = {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "country", "op": "in", "value": ["BR"]}]}


@pytest.fixture(scope="module")
def committed_country(committed_world, shared_seed, request):
    """A listing_country row of the committed listing valid until 2022-06-30: decisions after it have no country (a train window
    needs members to choose parameters, so the unknown span comes after a known one)."""
    f, w = committed_world
    with f() as s:
        import_attributes(s, b"symbol,attribute,valid_from,valid_to,value,available_at,availability_evidence\n"
                             b"RPAR3,listing_country,2020-06-01,2022-06-30,BR,2020-06-01,doc (synthetic)\n", "registry")
        s.commit()
    release = shared_seed("b403: RPAR3 listing_country ledger (on top of committed_world)", request)
    yield f, w
    release()


def par_cfg(w) -> BacktestConfig:
    base = w.cfg(start=date(2021, 1, 4), end=date(2022, 12, 30)).model_dump()
    return BacktestConfig.model_validate({**base, "universe": PAR_UNI, "portfolio": {"method": "equal_weight", "rebalance": "M"}})


def test_parallel_sensitivity_and_walk_forward_keep_country_unknown(committed_country):
    f, w = committed_country
    cfg_ = par_cfg(w)
    grid = {"fast_period": [3, 5, 8], "slow_period": [20, 30]}
    code = ap.COUNTRY_UNKNOWN_CODE
    with f() as s:
        serial = run_sensitivity(s, cfg_, grid, "sharpe", data=MarketDataService(s), workers=1)
        s.rollback()
        par = run_sensitivity(s, cfg_, grid, "sharpe", data=MarketDataService(s), workers=2, commit=s.commit)
    assert _norm_json(serial.warnings) == _norm_json(par.warnings)
    pw = [x for x in par.warnings if x["code"] == code]
    assert len(pw) == 1 and pw[0]["rows"][0]["symbol"] == "RPAR3" and pw[0]["rows"][0]["attribute"] == LC
    assert pw[0]["context"]["count"] == len([c for c in par.cells if c["valid"]]) == 6
    with f() as s:
        wserial = run_walk_forward(s, cfg_, WF_GRID, "sharpe", 12, 4, data=MarketDataService(s), workers=1)
        s.rollback()
        wpar = run_walk_forward(s, cfg_, WF_GRID, "sharpe", 12, 4, data=MarketDataService(s), workers=2, commit=s.commit)
    assert _norm_json(wserial.warnings) == _norm_json(wpar.warnings)
    places = [p for x in wpar.warnings if x["code"] == code for p in x["context"]["where"]]
    # only the windows with a decision after valid_to, in every phase
    assert places and all(p["end"] > "2022-06-30" for p in places) and {p["phase"] for p in places} == {"train", "test", "static"}
