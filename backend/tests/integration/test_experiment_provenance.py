"""B4 F0.2: data tier, licence and version traceability of experiments, backtest comparisons and exports.

Informational only: nothing here enters spec_hash / config_hash / dataset_hash, and no licence status is changed."""

import copy
import io
import json
import zipfile

import pytest

from lmf_quant.data import data_tier as dt
from lmf_quant.data.licensing import PROVIDER_LICENSES, license_info
from lmf_quant.database.models import Backtest, ResearchRun
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.services import experiments as svc
from lmf_quant.services import provenance as pv
from tests.integration import test_api as ta
from tests.integration import test_experiments as tx
from tests.integration import test_fundamentals_snapshot as tf

pytestmark = pytest.mark.integration
world = tx.world
fworld = tf.world
client = ta.client
WF = {"type": "walk_forward", "grid": {"fast_period": [5, 10], "slow_period": [40]}, "metric": "sharpe",
      "train_months": 24, "test_months": 12, "mode": "rolling"}


def by_provider(block):
    return {s["provider"]: s for s in block["sources"]}


def test_backtest_experiment_has_tier_sources_licences_versions(world):
    s = world
    e = tx.run(s, svc.create(s, tx.spec(), "A"))
    p = pv.experiment_provenance(s, e)
    assert p["data_tier"]["tier"] == "standard" and p["tier_origin"] == "recorded"
    src = by_provider(p)
    # statuses EXACTLY as data/licensing.py records them (csv: user_supplied; bcb: not_reviewed - never "approved")
    assert src["csv"]["status"] == "user_supplied" and src["csv"]["reviewed"] is True
    assert src["bcb"]["status"] == "not_reviewed" and src["bcb"]["reviewed"] is False
    ident = e.resolved["strategy_implementation"]
    assert p["strategy"]["version"] == ident["version"] and p["strategy"]["implementation_hash"] == ident["implementation_hash"]
    bt = s.get(Backtest, e.backtest_id)
    assert p["execution_rules"] == bt.data_snapshot["execution_rules"]["version"]
    assert p["dataset"]["snapshot_id"] == e.dataset_snapshot_id
    assert p["dataset"]["dataset_hashes"] == [e.results["backtest"]["dataset_hash"]]
    assert p["engine_version"] == e.engine_version


@pytest.mark.parametrize("study", [{"type": "monte_carlo", "n_sims": 50},
                                   {"type": "sensitivity", "grid": {"fast_period": [5, 10], "slow_period": [40]}}, WF],
                         ids=["monte_carlo", "sensitivity", "walk_forward"])
def test_studies_other_than_backtest_have_tier_and_licences(world, study):
    s = world
    e = tx.run(s, svc.create(s, tx.spec(**study), "S"))
    p = pv.experiment_provenance(s, e)
    assert p["data_tier"] is not None and p["data_tier"]["tier"] == "standard", p["tier_origin"]
    assert p["tier_origin"] in ("recorded", "derived")
    assert by_provider(p)["csv"]["status"] == "user_supplied"
    assert p["strategy"]["implementation_hash"] and p["execution_rules"]
    assert p["dataset"]["snapshot_id"] == e.dataset_snapshot_id


def test_fundamentals_study_has_a_tier_from_its_regulators(fworld):
    s, _, _ = fworld
    e = tf.run(s, svc.create(s, tf.spec(), "fund"))
    p = pv.experiment_provenance(s, e)
    assert p["data_tier"]["tier"] == "standard" and p["data_tier"]["providers"] == ["cvm", "sec"]
    assert p["tier_origin"] == "derived"
    assert {k: v["status"] for k, v in by_provider(p).items()}.items() >= {"cvm": "permitted", "sec": "permitted"}.items()
    assert by_provider(p)["cvm"]["reviewed"] is True
    assert p["strategy"] is None and p["execution_rules"] is None       # the fundamentals study runs no strategy


def test_unrun_experiment_says_unavailable_not_standard(world):
    s = world
    e = svc.create(s, tx.spec(), "draft")
    p = pv.experiment_provenance(s, e)
    assert p["data_tier"] is None and p["tier_origin"] == "unavailable" and p["sources"] == []
    assert p["strategy"] is None


def test_attribute_and_text_tier_warnings_are_surfaced_with_categories(world):
    s = world
    e = tx.run(s, svc.create(s, tx.spec(), "W"))
    bt = s.get(Backtest, e.backtest_id)
    bt.warnings = [*bt.warnings, {"level": "warning", "code": "event_knowledge_text_tier", "message": "text tier"},
                   {"level": "warning", "code": "asset_no_data_in_period", "message": "X: no data"},
                   {"level": "warning", "code": "source_discrepancy", "message": "Y: differs"},
                   {"level": "info", "code": "price_scale", "message": "run diagnostic"}]
    e.results = {**e.results, "display": {"attributes_not_pit": [
        {"level": "warning", "code": "attributes_not_pit", "message": "attrs not pit"}]}}
    p = pv.experiment_provenance(s, e)
    cats = {w["code"]: w["category"] for w in p["warnings"]}
    assert cats["event_knowledge_text_tier"] == "restriction" and cats["attributes_not_pit"] == "restriction"
    assert cats["asset_no_data_in_period"] == "coverage" and cats["source_discrepancy"] == "quality"
    assert "price_scale" not in cats and p["other_warning_count"] >= 1
    assert p["restrictions"] == {"attributes_not_pit": True, "event_knowledge_text_tier": True}
    assert {w["code"] for w in p["warnings"][:2]} == {"attributes_not_pit", "event_knowledge_text_tier"}
    clean = pv.experiment_provenance(s, tx.run(s, svc.create(s, tx.spec(), "C")))
    assert clean["restrictions"] == {"attributes_not_pit": False, "event_knowledge_text_tier": False}


def test_study_warnings_come_from_the_research_run_and_text_tier_survives_studies(world):
    assert "event_knowledge_text_tier" in dt.DATA_WARNING_CODES and "attributes_not_pit" in dt.DATA_WARNING_CODES
    s = world
    e = tx.run(s, svc.create(s, tx.spec(type="sensitivity", grid={"fast_period": [5, 10], "slow_period": [40]}), "S"))
    run = s.get(ResearchRun, e.research_run_id)
    run.result = {**run.result, "warnings": [*run.result["warnings"],
                                              {"level": "warning", "code": "event_knowledge_text_tier", "message": "t"}]}
    p = pv.experiment_provenance(s, e)
    assert p["restrictions"]["event_knowledge_text_tier"] is True


def test_exploratory_sources_keep_their_exact_status():
    t = dt.data_tier_of_providers(["yahoo", "cvm", "bcb"])
    assert t["tier"] == "exploratory" and t["exploratory_providers"] == ["yahoo"]
    assert t["policy"]["license_status"] == {"yahoo": "accepted_risk_internal"}
    assert {u["provider"]: u["status"] for u in t["unreviewed_providers"]} == {"bcb": "not_reviewed"}
    assert dt.data_tier_of_providers(["cvm", "sec"])["tier"] == "standard"
    y = pv.source_license("yahoo")
    assert y["status"] == "accepted_risk_internal" and y["exploratory"] is True and y["reviewed"] is True


def test_license_summary_never_changes_or_upgrades_a_status():
    for code, rec in PROVIDER_LICENSES.items():
        s = pv.source_license(code)
        assert s["status"] == rec["status"], code
        assert s["reviewed"] == (rec["status"] not in ("not_reviewed", "per_series")), code
        assert s["confidence"] == license_info(code).get("confidence")
        assert s["terms"] is None or len(s["terms"]) <= pv.TERMS_CHARS
    assert pv.source_license("bcb")["status"] == "not_reviewed" and pv.source_license("bcb")["reviewed"] is False
    assert pv.source_license("binance_public")["status"] == "academic_use_assumed"
    assert pv.source_license("b3_company_events")["status"] == "blocked"
    ghost = pv.source_license("not_a_provider")
    assert ghost["status"] == "not_in_licence_table" and ghost["in_table"] is False and ghost["reviewed"] is False
    assert any(r["confidence"] == "CONFIRMED" for r in map(pv.source_license, PROVIDER_LICENSES))


def test_provenance_is_informational_spec_hash_unchanged_and_nothing_stored(world):
    s = world
    spec = tx.spec()
    before = spec.spec_hash()
    e = tx.run(s, svc.create(s, spec, "H"))
    stored = copy.deepcopy((e.results, e.resolved, e.spec_hash, e.spec))
    p = pv.experiment_provenance(s, e)
    assert p and e.spec_hash == before == ResearchSpec.model_validate(e.spec).spec_hash()
    assert (e.results, e.resolved, e.spec_hash, e.spec) == stored          # reading provenance writes nothing
    assert "provenance" not in json.dumps(ResearchSpec.model_validate(e.spec).canonical())
    assert not ({"data_tier", "provenance"} & set(e.results)) and "provenance" not in e.resolved
    from lmf_quant.api.routers.experiments import detail
    d = detail(s, e)
    assert d["provenance"]["data_tier"]["tier"] == "standard" and d["spec_hash"] == before


def test_compare_has_provenance_side_by_side_and_still_no_ranking(world):
    s = world
    a = tx.run(s, svc.create(s, tx.spec(), "A"))
    mc = tx.run(s, svc.create(s, tx.spec(type="monte_carlo", n_sims=50), "MC"))
    cmp = svc.compare(s, [a.id, mc.id])
    assert len(cmp["provenance"]) == 2 and all(b["data_tier"] for b in cmp["provenance"])
    rows = {r["key"]: r for r in cmp["provenance_rows"]}
    assert rows["data_tier"]["values"] == ["standard", "standard"] and not rows["data_tier"]["differs"]
    assert rows["license.bcb"]["values"] == ["not_reviewed", "not_reviewed"]
    assert rows["strategy.implementation_hash"]["values"][0] == a.resolved["strategy_implementation"]["implementation_hash"]
    assert rows["dataset.snapshot_id"]["values"][0] == a.dataset_snapshot_id
    text_ = str({k: v for k, v in cmp.items() if k != "note"}).lower()
    assert "rank" not in text_.replace("rank_correlation", "") and "score" not in text_ and "best" not in text_


def test_backtest_compare_and_exports_carry_tier_and_licences(client):
    r = client.post("/backtests", json=ta.BODY)
    assert r.status_code == 201, r.text
    bid = r.json()["id"]
    lic = r.json()["source_licenses"]
    assert [(x["provider"], x["status"], x["in_table"], x["reviewed"]) for x in lic] == [
        ("fake", "not_in_licence_table", False, False)]
    cmp = client.post("/backtests/compare", json={"ids": [bid, bid]}).json()
    col = cmp["columns"][0]
    assert col["data_tier_level"] == "standard" and col["data_tier"]["tier"] == "standard"
    assert col["source_licenses"][0]["status"] == "not_in_licence_table"
    assert col["strategy_version"] is not None and col["strategy_implementation_hash"] and col["execution_rules"]
    z = zipfile.ZipFile(io.BytesIO(client.get(f"/backtests/{bid}/export?format=csv").content))
    assert json.loads(z.read("source_licenses.json"))[0]["status"] == "not_in_licence_table"
    import openpyxl
    wb = openpyxl.load_workbook(io.BytesIO(client.get(f"/backtests/{bid}/export?format=xlsx").content))
    summary = {r_[0]: r_[1] for r_ in wb["summary"].iter_rows(min_row=2, values_only=True)}
    assert "fake (not_in_licence_table" in summary["source licences (status as recorded)"]
    js = client.get(f"/backtests/{bid}/export?format=json").json()
    assert js["source_licenses"][0]["provider"] == "fake"


def test_backtest_sources_include_risk_free_and_benchmark_series_not_in_the_tier(world):
    """Audit M1: a run that uses CDI (bcb, not_reviewed) must show bcb in the backtest sources; the tier is unchanged."""
    from lmf_quant.api.routers.backtests import _detail, _provenance_of

    s = world
    e = tx.run(s, svc.create(s, tx.spec(), "RF"))
    bt = s.get(Backtest, e.backtest_id)
    assert bt.data_snapshot["risk_free"]["provider"] == "bcb"
    assert "bcb" not in bt.data_snapshot["data_tier"]["providers"]                 # the tier counts bars only
    d = _detail(s, bt)
    lic = {x["provider"]: x for x in d.source_licenses}
    assert lic["bcb"]["status"] == "not_reviewed" and lic["bcb"]["reviewed"] is False and "csv" in lic
    assert "bcb" not in (d.data_tier or {})["providers"]                           # data_tier itself untouched
    assert {x["provider"] for x in _provenance_of(s, bt)["source_licenses"]} >= {"bcb", "csv"}


def test_backtest_source_providers_unions_series_references():
    snap = {"risk_free": {"type": "series", "provider": "bcb"}, "risk_free_x": 1,
            "benchmark": {"type": "series", "provider": "fred"},
            "extra_benchmarks": {"A": {"type": "asset", "provider": "yahoo"}, "B": None},
            "risk_factors": {"F": {"type": "series", "provider": "french"}}}
    assert pv.backtest_source_providers({"providers": ["csv"]}, snap) == ["bcb", "csv", "fred", "french", "yahoo"]
    assert pv.backtest_source_providers(None, {"risk_free": {"type": "constant_annual", "value": 0.1}}) == []
