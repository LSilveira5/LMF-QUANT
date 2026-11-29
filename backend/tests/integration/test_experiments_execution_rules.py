"""Experiments under the versioned execution rules (engine 0.8.0) and the Monte Carlo fan stored apart.

* a new experiment records ``methodology:execution_rules`` (rules_v1) in its snapshot; a snapshot replay runs under it;
* an original recorded without the item (every snapshot before 0.8.0) is reproduced - from the snapshot AND live -
  under rules_v0, exactly;
* the Monte Carlo fan is stored in ``results.display`` (outside the compared record): a reproduction verdict never
  depends on it.
"""

import pytest

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.data.snapshots import EXECUTION_RULES_KEY, manifest_execution_rules
from lmf_quant.database.models import DatasetSnapshot, Experiment
from lmf_quant.research.experiment import DISPLAY_KEY
from lmf_quant.services import experiments as svc
from tests.integration import test_experiments as tx

world = tx.world          # the fixture of test_experiments (two CSV assets, CDI, PTAX)
run, spec = tx.run, tx.spec

pytestmark = pytest.mark.integration


def _reproduce(s, orig, mode):
    rep = s.get(Experiment, svc.reproduce(s, orig.id, mode).id)
    svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    return rep


def test_new_experiment_records_rules_v1_and_replays_under_it(world):
    s = world
    orig = run(s, svc.create(s, spec(), "new"))
    snap = s.get(DatasetSnapshot, orig.dataset_snapshot_id)
    item = next(i for i in snap.manifest["items"] if i["key"] == EXECUTION_RULES_KEY)
    # new experiments record the default rules of new runs (rules_v4 since engine 0.11.0)
    assert item["value"]["version"] == xr.RULES_V12 and manifest_execution_rules(snap.manifest) == xr.RULES_V12   # engine 0.18.0 (V12)
    rep = _reproduce(s, orig, "snapshot")
    assert rep.reproduction["exact"], rep.reproduction["result_differences"][:3]


def test_original_without_recorded_rules_is_reproduced_under_rules_v0(world, monkeypatch):
    s = world
    with monkeypatch.context() as m:
        m.setattr(xr, "DEFAULT_RULES_NEW_RUNS", xr.RULES_V0)           # as an engine 0.7.0 original
        orig = run(s, svc.create(s, spec(), "old"))
    snap = s.get(DatasetSnapshot, orig.dataset_snapshot_id)
    assert EXECUTION_RULES_KEY not in {i["key"] for i in snap.manifest["items"]}
    assert svc.original_execution_rules(s, orig) == xr.RULES_V0
    for mode in ("snapshot", "live"):
        rep = _reproduce(s, orig, mode)
        assert rep.reproduction["exact"], (mode, rep.reproduction["result_differences"][:3])
        assert rep.dataset_snapshot_id == orig.dataset_snapshot_id      # no item added: same informational state


def test_monte_carlo_fan_is_stored_apart_from_the_compared_record(world):
    s = world
    mc = run(s, svc.create(s, spec(type="monte_carlo", n_sims=200), "MC"))
    fan = mc.results[DISPLAY_KEY]["monte_carlo_fan"]
    assert {"x", "p5", "p25", "p50", "p75", "p95"} <= set(fan) and len(fan["p50"]) == len(fan["x"]) > 1
    assert "fan" not in mc.results["monte_carlo"]
    assert DISPLAY_KEY not in svc.compared_results(mc.results)
    rep = _reproduce(s, mc, "snapshot")
    assert rep.reproduction["exact"]
    # the verdict ignores presentation data: a different fan does not make a reproduction differ
    rep.results = {**rep.results, DISPLAY_KEY: {"monte_carlo_fan": {"x": [0], "p50": [1.0]}}}
    v = svc.verdict(s, mc, rep)
    assert v["results_identical"] and v["exact"]
