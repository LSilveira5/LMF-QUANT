"""Snapshot format 6: the point-in-time availability rule of a run is a HASHED item (``methodology:availability``).

* recorded once per run (a different table again is an error), summarised in the verified ``methodology`` section;
* served on replay exactly as recorded (rule AND times); absent -> by_date_v0 (formats <= 5, or not recorded);
* the same data with and without the item - or under another rule - gives a DIFFERENT snapshot id (the manifest
  ``format`` is outside the id and ``write_snapshot`` reuses a directory with the same id);
* a tampered item is refused when the snapshot loads.

No database: a recording is built directly (one synthetic series frame)."""

import hashlib
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from lmf_quant.data import availability as av
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.data.snapshots import (
    AVAILABILITY_KEY,
    SNAPSHOT_FORMAT,
    RecordingMarketData,
    SnapshotData,
    SnapshotError,
    SnapshotMarketData,
    _canonical,
    availability_rule_of,
    manifest_availability_rule,
    methodology_section,
    snapshot_dir,
    write_snapshot,
)
from lmf_quant.services.experiments import availability_rule_for

CDI = SimpleNamespace(code="CDI", frequency="D", publication_lag_days=None, provider_code="bcb")


def table(rule: str) -> dict:
    return av.availability_table(rule, ["USDBRL_PTAX", "BINANCE:USDTBRL"], [CDI])


def recording(rule: str | None) -> RecordingMarketData:
    rec = RecordingMarketData(None, ProviderRegistry([]))
    idx = pd.date_range("2024-01-01", periods=5, freq="D")
    rec.recording.frames["obs:CDI"] = pd.DataFrame({"value": [0.04] * 5}, index=idx)   # synthetic
    rec.recording.meta["obs:CDI"] = {"kind": "series", "code": "CDI"}
    if rule is not None:
        rec.record_availability(table(rule))
    return rec


def test_recording_records_the_table_once_and_answers_the_rule():
    rec = recording(None)
    assert rec.availability_rule() is None and rec.availability_table() is None
    assert availability_rule_of(rec) is None
    assert availability_rule_of(MarketDataService(None, ProviderRegistry([]))) is None   # live: caller decides
    rec.record_availability(table(av.INSTANT_V1))
    rec.record_availability(table(av.INSTANT_V1))                 # same value again: fine
    assert rec.availability_rule() == av.INSTANT_V1 == availability_rule_of(rec)
    assert rec.availability_table() == table(av.INSTANT_V1)
    rec.availability_table()["fx"].clear()                         # a copy: the recording is not touched
    assert rec.availability_table() == table(av.INSTANT_V1)
    with pytest.raises(SnapshotError, match="recorded twice with different values"):
        rec.record_availability(table(av.BY_DATE_V0))
    other = table(av.INSTANT_V1)
    other["fx"]["USDBRL_PTAX"]["time_utc"] = "16:00"
    with pytest.raises(SnapshotError, match="recorded twice with different values"):
        rec.record_availability(other)
    for bad in ({"rule": "nope"}, {"fx": {}}, None):
        with pytest.raises(SnapshotError, match="Availability table"):
            recording(None).record_availability(bad)


def test_format_6_snapshot_records_and_serves_the_rule_and_the_recorded_times(tmp_path):
    rec = recording(av.INSTANT_V1)
    sid, manifest, _ = write_snapshot(rec.recording, tmp_path)
    assert manifest["format"] == SNAPSHOT_FORMAT == 6
    item = next(i for i in manifest["items"] if i["key"] == AVAILABILITY_KEY)
    assert item["type"] == "ref" and item["kind"] == "availability_rule" and item["rule"] == av.INSTANT_V1
    assert item["value"] == table(av.INSTANT_V1)
    assert manifest["methodology"]["availability"] == table(av.INSTANT_V1)

    snap = SnapshotData(tmp_path, sid)
    data = SnapshotMarketData(snap)
    assert data.availability_rule() == av.INSTANT_V1 == availability_rule_of(data)
    assert data.availability_table() == table(av.INSTANT_V1)
    assert manifest_availability_rule(snap.manifest) == av.INSTANT_V1 == availability_rule_for(snap)
    assert availability_rule_for(snap.manifest) == av.INSTANT_V1

    # a replay must run under the recorded table: the same one is accepted, anything else is an error
    data.record_availability(table(av.INSTANT_V1))
    with pytest.raises(SnapshotError, match="differs from the recorded one"):
        data.record_availability(table(av.BY_DATE_V0))
    changed = table(av.INSTANT_V1)
    changed["series"]["CDI"]["lag_days"] = 2                       # today's code gives other times: refused
    with pytest.raises(SnapshotError, match="differs from the recorded one"):
        data.record_availability(changed)


def test_without_the_item_the_rule_is_by_date_v0_in_every_format(tmp_path):
    sid, manifest, _ = write_snapshot(recording(None).recording, tmp_path)
    assert manifest["format"] == 6 and "availability" not in manifest["methodology"]
    data = SnapshotMarketData(SnapshotData(tmp_path, sid))
    assert data.availability_rule() == av.BY_DATE_V0 and data.availability_table() is None
    data.record_availability(table(av.BY_DATE_V0))                 # the legacy rule: accepted
    with pytest.raises(SnapshotError, match="not a reproduction"):
        data.record_availability(table(av.INSTANT_V1))

    # the same directory declared as format 5 (the format is outside the id): loads, by_date_v0
    mf = snapshot_dir(tmp_path, sid) / "manifest.json"
    m = json.loads(mf.read_text(encoding="utf-8"))
    m["format"] = 5
    mf.write_text(json.dumps(m), encoding="utf-8")
    snap5 = SnapshotData(tmp_path, sid)
    assert snap5.format == 5
    assert SnapshotMarketData(snap5).availability_rule() == av.BY_DATE_V0
    assert SnapshotMarketData(snap5).availability_table() is None
    assert availability_rule_for(snap5) == av.BY_DATE_V0 == availability_rule_for(None)
    assert availability_rule_for({"format": 3, "items": []}) == av.BY_DATE_V0


def test_same_data_with_and_without_the_rule_gets_different_snapshot_ids(tmp_path):
    ids = {}
    for rule in (None, av.BY_DATE_V0, av.INSTANT_V1):
        sid, manifest, _ = write_snapshot(recording(rule).recording, tmp_path)
        ids[rule] = sid
        assert snapshot_dir(tmp_path, sid).exists()
        # no reuse of another rule's directory: the manifest served is this rule's
        assert manifest_availability_rule(manifest) == (rule or av.BY_DATE_V0)
        assert ("availability" in manifest["methodology"]) == (rule is not None)
    assert len(set(ids.values())) == 3, ids
    # deterministic: identical data AND rule -> the same id (the existing directory is reused)
    assert write_snapshot(recording(av.INSTANT_V1).recording, tmp_path)[0] == ids[av.INSTANT_V1]


def test_older_methodology_sections_recompute_unchanged():
    refs = {"listing_context:1": {"listing_id": 1}}
    assert "availability" not in methodology_section(refs)
    assert methodology_section({**refs, AVAILABILITY_KEY: {"rule": "instant_v1"}})["availability"] == {
        "rule": "instant_v1"}


def _tamper(tmp_path, edit):
    sid, _, _ = write_snapshot(recording(av.INSTANT_V1).recording, tmp_path)
    mf = snapshot_dir(tmp_path, sid) / "manifest.json"
    m = json.loads(mf.read_text(encoding="utf-8"))
    edit(m, next(i for i in m["items"] if i["key"] == AVAILABILITY_KEY))
    mf.write_text(json.dumps(m), encoding="utf-8")
    return sid, m


def test_a_tampered_availability_item_is_refused_on_load(tmp_path):
    # 1. the value edited (a later fixing time), nothing else: the verified methodology section no longer matches
    def value_only(m, item):
        item["value"]["fx"]["USDBRL_PTAX"]["time_utc"] = "12:00"
    sid, m = _tamper(tmp_path / "a", value_only)
    with pytest.raises(SnapshotError, match="methodology section does not match"):
        SnapshotData(tmp_path / "a", sid)
    with pytest.raises(SnapshotError, match="does not match its hash"):
        availability_rule_for(m)

    # 2. value AND methodology section edited consistently: the item no longer matches its hash
    def value_and_section(m, item):
        item["value"]["rule"] = av.BY_DATE_V0
        m["methodology"]["availability"] = item["value"]
    sid, m = _tamper(tmp_path / "b", value_and_section)
    with pytest.raises(SnapshotError, match="does not match its hash"):
        SnapshotData(tmp_path / "b", sid)

    # 3. value, section AND item hash rewritten: the items no longer hash to the snapshot id
    def everything(m, item):
        item["value"]["rule"] = av.BY_DATE_V0
        item["hash"] = hashlib.sha256(_canonical(item["value"])).hexdigest()
        m["methodology"]["availability"] = item["value"]
    sid, _ = _tamper(tmp_path / "c", everything)
    with pytest.raises(SnapshotError, match="do not hash to the snapshot id"):
        SnapshotData(tmp_path / "c", sid)

    # 4. the item removed (a downgrade to "no rule" = by_date_v0): the id no longer matches either
    def removed(m, item):
        m["items"].remove(item)
        m["methodology"].pop("availability")
    sid, _ = _tamper(tmp_path / "d", removed)
    with pytest.raises(SnapshotError, match="do not hash to the snapshot id"):
        SnapshotData(tmp_path / "d", sid)


def test_a_study_records_the_union_of_its_tables_and_a_replayed_run_may_use_a_subset(tmp_path):
    """S3: the cells of a study (and the tables parallel children return to the parent) share one recording; it
    records the UNION of their tables (one rule; a shared code must have the same entry). A replayed cell must use
    the recorded rule and, for every code it uses, exactly the recorded entry."""
    rec = recording(None)
    first = av.availability_table(av.INSTANT_V1, ["USDBRL_PTAX"], [CDI])
    second = av.availability_table(av.INSTANT_V1, ["BINANCE:USDTBRL", "USDBRL_PTAX"], [])
    rec.record_availability(first)
    rec.record_availability(second)
    assert rec.availability_table() == table(av.INSTANT_V1)
    clash = av.availability_table(av.INSTANT_V1, ["USDBRL_PTAX"], [])
    clash["fx"]["USDBRL_PTAX"]["time_utc"] = "16:00"
    with pytest.raises(SnapshotError, match="recorded twice with different values"):
        rec.record_availability(clash)
    assert rec.availability_table() == table(av.INSTANT_V1)          # a refused table changes nothing

    sid, manifest, _ = write_snapshot(rec.recording, tmp_path)
    assert manifest["methodology"]["availability"] == table(av.INSTANT_V1)
    data = SnapshotMarketData(SnapshotData(tmp_path, sid))
    data.record_availability(first)                                   # subsets: accepted
    data.record_availability(second)
    with pytest.raises(SnapshotError, match="differs from the recorded one"):
        data.record_availability(clash)
    extra = av.availability_table(av.INSTANT_V1, ["EURBRL_PTAX"], [])
    with pytest.raises(SnapshotError, match="differs from the recorded one"):   # a code the original never used
        data.record_availability(extra)
    with pytest.raises(SnapshotError, match="differs from the recorded one"):
        data.record_availability({**first, "rule": av.BY_DATE_V0})


# --- frames are recorded as stored when the snapshot is WRITTEN (walk-forward bug, pre-existing at 8273a1f) --------

def _stored(values, start="2024-01-01", retrieved="2024-06-01"):
    idx = pd.date_range(start, periods=len(values), freq="D", name="date")
    return pd.DataFrame({"value": [float(v) for v in values], "retrieved_at": pd.Timestamp(retrieved, tz="UTC")},
                        index=idx)


def _store_recording(store: dict) -> RecordingMarketData:
    """A recording whose stored reads come from ``store["X"]`` (what the database holds at each moment)."""
    rec = RecordingMarketData(None, ProviderRegistry([]))
    rec._frame("obs:X", lambda: store["X"].copy(), kind="series", code="X")     # the first read
    return rec


def _item(manifest: dict, key: str = "obs:X") -> dict:
    return next(i for i in manifest["items"] if i["key"] == key)


def test_data_ingested_after_the_first_read_are_in_the_snapshot(tmp_path):
    """A walk-forward that ingests fold by fold: the second read of a key sees more rows than the first. The snapshot
    holds the stored history at WRITING (before: the first read only - a truncated, unreplayable snapshot)."""
    store = {"X": _stored([1, 2, 3])}
    rec = _store_recording(store)
    store["X"] = _stored([1, 2, 3, 4, 5])                                    # a later fold ingests two more days
    rec._frame("obs:X", lambda: store["X"].copy(), kind="series", code="X")   # the second read
    sid, manifest, _ = write_snapshot(rec.recording, tmp_path)
    item = _item(manifest)
    assert item["rows"] == 5 and item["last"] == "2024-01-05" and "rows_changed_during_recording" not in item
    replay = SnapshotData(tmp_path, sid).frame("obs:X")
    assert replay["value"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert [d.date().isoformat() for d in replay.index] == [f"2024-01-0{k}" for k in range(1, 6)]


def test_unchanged_data_keep_the_content_id_of_a_first_read_recording(tmp_path):
    """Effect on content ids: a recording whose stored data did not change during the run writes exactly the frame
    of its first read - the same id a recording without loaders (the old write) gets."""
    store = {"X": _stored([1, 2, 3])}
    rec = _store_recording(store)
    by_hand = RecordingMarketData(None, ProviderRegistry([]))
    by_hand.recording.frames["obs:X"] = store["X"].copy()
    by_hand.recording.meta["obs:X"] = {"kind": "series", "code": "X"}
    sid, _, _ = write_snapshot(rec.recording, tmp_path / "a")
    assert sid == write_snapshot(by_hand.recording, tmp_path / "b")[0]
    assert write_snapshot(rec.recording, tmp_path / "c")[0] == sid           # idempotent re-write
    store["X"] = _stored([1, 2, 3, 4])
    assert write_snapshot(rec.recording, tmp_path / "d")[0] != sid           # grown during the run: a new id


def test_rows_changed_during_the_recording_are_flagged_not_hidden(tmp_path):
    """A row of the first read rewritten with another value (e.g. a split refresh in a later fold) cannot be in the
    same snapshot as the earlier value: the item says so (outside the id); a re-ingestion of the SAME value (only
    the bookkeeping ``retrieved_at`` changes) is not a change."""
    store = {"X": _stored([1, 2, 3])}
    rec = _store_recording(store)
    store["X"] = _stored([1, 2, 3], retrieved="2024-07-01")
    _, manifest, _ = write_snapshot(rec.recording, tmp_path / "a")
    assert "rows_changed_during_recording" not in _item(manifest)
    store["X"] = _stored([1, 20, 3, 4], retrieved="2024-08-01")
    _, manifest, _ = write_snapshot(rec.recording, tmp_path / "b")
    item = _item(manifest)
    assert item["rows_changed_during_recording"] == 1 and item["rows"] == 4
    store["X"] = _stored([1, 20, 3, 4]).iloc[1:]                             # a recorded row vanished
    _, manifest, _ = write_snapshot(rec.recording, tmp_path / "c")
    assert _item(manifest)["rows_changed_during_recording"] == 2             # cumulative per recording
