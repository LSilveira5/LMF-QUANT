"""Experiments and the point-in-time availability rule (block "horarios de publicacao / PIT por instante", S2 + S3).

D6: new experiments run under instant_v1 and the RUNNER records the run's availability table (S3); reruns use the
rule of the ORIGINAL (absent -> by_date_v0), live reproductions included. In the verdict, the ADDITION of
``methodology:availability`` with rule by_date_v0 to an original that recorded none is an EQUIVALENT dataset (the same
rule made explicit); its removal, another value or another rule is a real difference.

An original made before engine 0.7.0 (no rule recorded, by_date_v0) is simulated with ``legacy()``: new runs default
to by_date_v0 and the recording records nothing - exactly what the pre-S3 code did. Data are the synthetic world of
``test_experiments``."""

import json
from contextlib import contextmanager

import pytest

from lmf_quant.data import availability as av
from lmf_quant.data.snapshots import (
    AVAILABILITY_KEY,
    RecordingMarketData,
    SnapshotData,
    SnapshotError,
    SnapshotMarketData,
    snapshot_dir,
)
from lmf_quant.database.models import Backtest, DatasetSnapshot, Experiment
from lmf_quant.services import experiments as svc
from tests.integration import test_experiments as te
from tests.integration.test_experiments import run, spec

world = te.world    # the synthetic world fixture of test_experiments

pytestmark = pytest.mark.integration


@contextmanager
def legacy(monkeypatch):
    """Inside: the pre-0.7.0 behaviour - runs default to by_date_v0 and nothing is recorded."""
    with monkeypatch.context() as m:
        m.setattr(av, "DEFAULT_RULE_NEW_RUNS", av.BY_DATE_V0)
        m.setattr(RecordingMarketData, "record_availability", lambda self, table: None)
        yield


def live_rerun(s, orig):
    rep = s.get(Experiment, svc.reproduce(s, orig.id, "live").id)
    svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    assert rep.status == "succeeded", rep.error
    return rep


def test_new_experiments_record_instant_v1_and_the_backtest_says_so(world):
    s = world
    orig = run(s, svc.create(s, spec(), "new"))
    assert svc.original_availability_rule(s, orig) == av.INSTANT_V1
    table = SnapshotMarketData(SnapshotData(svc.snapshots_root(), orig.dataset_snapshot_id)).availability_table()
    assert table["rule"] == av.INSTANT_V1 and table["fx"] == {"USDBRL_PTAX": {"time_utc": "17:00",
                                                                              "equality_causal": False}}
    bt = s.get(Backtest, orig.backtest_id)
    assert bt.data_snapshot["availability_rule"] == av.INSTANT_V1 and bt.data_snapshot["availability"] == table


def test_original_without_rule_is_by_date_v0_and_the_explicit_by_date_v0_rerun_is_equivalent(world, monkeypatch):
    s = world
    with legacy(monkeypatch):
        orig = run(s, svc.create(s, spec(), "original (no rule recorded)"))
    row = s.get(DatasetSnapshot, orig.dataset_snapshot_id)
    assert row.manifest["format"] == 6 and AVAILABILITY_KEY not in {i["key"] for i in row.manifest["items"]}
    assert svc.availability_rule_for(row) == av.BY_DATE_V0 == svc.original_availability_rule(s, orig)
    assert svc.availability_rule_for(row.manifest) == av.BY_DATE_V0

    # D6: the live reproduction runs under the original's rule (by_date_v0) and records it explicitly
    rep = live_rerun(s, orig)
    v = rep.reproduction
    assert rep.dataset_snapshot_id != orig.dataset_snapshot_id          # the hashed item gives another id
    assert [c["key"] for c in v["dataset_changes"]] == [AVAILABILITY_KEY]
    assert v["dataset_changes"][0]["change"] == "added"
    assert v["dataset_equivalent"] and not v["dataset_identical"] and not v["exact"] and v["results_identical"]
    assert rep.results == orig.results                                   # by_date_v0: the original's numbers
    assert "availability rule, not recorded in the original (format 6: by_date_v0)" in v["dataset_note"]
    assert "NOT a reproduction" not in v["summary"]
    assert v["availability_rules"] == {"original": av.BY_DATE_V0, "reproduction": av.BY_DATE_V0}
    assert svc.original_availability_rule(s, rep) == av.BY_DATE_V0

    # a rerun under instant_v1 (not what D6 does) is a methodology change, never "equivalent"
    monkeypatch.setattr(svc, "original_availability_rule", lambda session, e: av.INSTANT_V1)
    other = live_rerun(s, orig)
    v = other.reproduction
    assert other.dataset_snapshot_id not in (orig.dataset_snapshot_id, rep.dataset_snapshot_id)
    assert not v["dataset_equivalent"] and not v["exact"] and "NOT a reproduction" in v["summary"]
    assert "availability rule differs: by_date_v0 (original) vs instant_v1 (reproduction)" in v["summary"]
    assert v["availability_rules"] == {"original": av.BY_DATE_V0, "reproduction": av.INSTANT_V1}


def test_removed_or_changed_rule_is_a_real_difference(world, monkeypatch):
    s = world
    orig = run(s, svc.create(s, spec(), "original instant_v1"))
    assert svc.original_availability_rule(s, orig) == av.INSTANT_V1

    # same rule, same data: the very same snapshot -> exact
    same = live_rerun(s, orig)
    assert same.dataset_snapshot_id == orig.dataset_snapshot_id and same.reproduction["exact"]

    # snapshot replay: exact, under the recorded rule
    rep = s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id)
    svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    assert rep.reproduction["exact"] and rep.reproduction["availability_rules"]["original"] == av.INSTANT_V1

    # rule removed (a rerun that recorded none) / changed (a rerun under by_date_v0): real differences
    with monkeypatch.context() as m:
        m.setattr(RecordingMarketData, "record_availability", lambda self, table: None)
        v = live_rerun(s, orig).reproduction
    assert [(c["key"], c["change"]) for c in v["dataset_changes"]] == [(AVAILABILITY_KEY, "removed")]
    assert not v["dataset_equivalent"] and "NOT a reproduction" in v["summary"]
    with monkeypatch.context() as m:
        m.setattr(svc, "original_availability_rule", lambda session, e: av.BY_DATE_V0)
        v = live_rerun(s, orig).reproduction
    assert [(c["key"], c["change"]) for c in v["dataset_changes"]] == [(AVAILABILITY_KEY, "changed")]
    assert not v["dataset_equivalent"] and "NOT a reproduction" in v["summary"]

    # directly: only an ADDITION with by_date_v0 to an original without the item is exempt
    oid = orig.dataset_snapshot_id
    assert svc.identity_only_addition(s, oid, [{"key": AVAILABILITY_KEY, "change": "removed"}], oid) is None
    assert svc.identity_only_addition(s, oid, [{"key": AVAILABILITY_KEY, "change": "changed"}], oid) is None
    assert svc.identity_only_addition(s, oid, [{"key": AVAILABILITY_KEY, "change": "added"}], None) is None


def test_format_5_original_replays_by_date_v0_and_its_explicit_rerun_is_equivalent(world, monkeypatch, tmp_path):
    s = world
    with legacy(monkeypatch):
        orig = run(s, svc.create(s, spec(), "format-5 original"))
    sid = orig.dataset_snapshot_id
    # as written before format 6 (the content is the same: only the declared format differs, outside the id)
    mf = snapshot_dir(tmp_path, sid) / "manifest.json"
    m = json.loads(mf.read_text(encoding="utf-8"))
    m["format"] = 5
    mf.write_text(json.dumps(m), encoding="utf-8")
    row = s.get(DatasetSnapshot, sid)
    row.manifest = m
    s.flush()
    snap = SnapshotData(tmp_path, sid)
    assert snap.format == 5 and SnapshotMarketData(snap).availability_rule() == av.BY_DATE_V0
    assert svc.original_availability_rule(s, orig) == av.BY_DATE_V0

    # the replay runs under by_date_v0 (no table recorded) and reproduces bit for bit
    rep = s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id)
    svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    assert rep.reproduction["exact"], rep.reproduction
    assert rep.results == orig.results

    v = live_rerun(s, orig).reproduction
    assert v["dataset_equivalent"] and v["results_identical"] and not v["exact"]
    assert "format 5: by_date_v0" in v["dataset_note"]
    # with a real change on top it is a real difference again
    assert svc.identity_only_addition(s, sid, [{"key": AVAILABILITY_KEY, "change": "added"},
                                               {"key": "obs:CDI", "change": "changed"}],
                                      live_rerun(s, orig).dataset_snapshot_id) is None


def test_a_tampered_rule_in_the_registered_manifest_is_an_error(world):
    s = world
    orig = run(s, svc.create(s, spec(), "original"))
    row = s.get(DatasetSnapshot, orig.dataset_snapshot_id)
    m = json.loads(json.dumps(row.manifest))
    next(i for i in m["items"] if i["key"] == AVAILABILITY_KEY)["value"]["rule"] = av.BY_DATE_V0
    row.manifest = m
    s.flush()
    with pytest.raises(SnapshotError, match="does not match its hash"):
        svc.original_availability_rule(s, orig)
