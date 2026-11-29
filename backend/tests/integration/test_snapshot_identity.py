"""B3.2: master data / identity lineage in dataset snapshots.

1. a run resolves a listing by a former ticker and by TICKER:MIC and resolves ISIN / FIGI / provider
   symbol identifiers point in time; the recording writes ``identity:<listing_id>`` and
   ``resolution:*`` items (format 4; format 5 adds the period-keyed historical resolutions) with their lineage;
2. the same master data recorded twice gives the same snapshot id and identity hash;
3. the live master data changes (ticker, security name, FIGI deleted); the snapshot keeps serving
   the identity and resolutions it recorded;
4. a format-3 snapshot (no identity) still loads and replays; its identity is DATA NOT AVAILABLE;
5. an edited format-4 manifest is refused.

Tickers, ISINs, FIGIs and prices are SYNTHETIC."""

import hashlib
import json
import shutil
from datetime import date

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import delete

from lmf_quant.core.enums import Frequency, IdentifierType, InstrumentType
from lmf_quant.core.errors import AmbiguousSymbolError, DataUnavailableError, NotFoundError
from lmf_quant.data.identity import DATA_NOT_AVAILABLE, canonical_hash, identity_as_of, identity_hash
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.snapshots import (
    SNAPSHOT_FORMAT,
    RecordingMarketData,
    SnapshotData,
    SnapshotError,
    SnapshotMarketData,
    _asset_ref,
    _canonical,
    resolution_key,
    snapshot_dir,
    write_snapshot,
)
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import AssetIdentifier, DataProvider
from lmf_quant.services import instruments as ins

pytestmark = pytest.mark.integration
SRC = "test fixture (synthetic)"
DAYS = pd.bdate_range("2022-01-03", "2024-05-31", tz="UTC")
TODAY = date(2024, 6, 1)
D22 = date(2022, 6, 1)


@pytest.fixture
def world(db_session):
    s = db_session
    prov = DataProvider(code="csv", name="CSV import")
    s.add(prov)
    s.flush()
    sec = ins.ensure_security(s, isin="BRTEST0ID001", name="Identity Co (synthetic)", source=SRC)
    a = ins.create_listing(s, ticker="OLDT", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                           instrument_type_source=SRC, security=sec, listed_at=date(2020, 1, 2),
                           provider_id=prov.id, provider_symbol="OLDT")
    ins.change_ticker(s, a, "NEWT", date(2023, 1, 2), source=SRC)
    ins.change_isin(s, sec, "BRTEST0ID002", date(2023, 6, 1), source=SRC)
    ins.add_identifier(s, a, IdentifierType.FIGI, "bbgtestid001", source=SRC, valid_from=date(2021, 1, 1))
    gone = ins.create_listing(s, ticker="GONE3", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                              instrument_type_source=SRC, listed_at=date(2010, 1, 4), delisted_at=date(2015, 1, 2))
    c = 30 * np.exp(np.linspace(0, 0.2, len(DAYS)))
    div = np.zeros(len(DAYS))
    div[100] = 0.5
    repo.upsert_bars(s, a.id, "1d", prov.id, pd.DataFrame(
        {"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "adj_close": np.nan, "volume": 1e5,
         "dividends": div, "split_ratio": 1.0}, index=DAYS))
    s.flush()
    return s, a, sec, gone


def record(s, a):
    """What a run reads: two symbol resolutions, the listing's bars, point-in-time identifier resolutions."""
    rec = RecordingMarketData(s, ProviderRegistry([]), today=TODAY)
    asset, _ = rec.resolve_asset("OLDT")                       # a former ticker
    assert asset.id == a.id
    assert rec.resolve_asset("NEWT:BVMF")[0].id == a.id
    rec.resolve_asset("GONE3")                                  # only a delisted listing ever carried it
    rec.get_bars(asset, Frequency.D1, date(2022, 1, 3), date(2024, 5, 31))
    rec.resolve_identifier("ISIN", "brtest0id001", D22)
    rec.resolve_identifier("FIGI", "BBGTESTID001", D22)
    rec.resolve_identifier("PROVIDER_SYMBOL", "OLDT", D22, provider="csv")
    with pytest.raises(NotFoundError):                          # the new ISIN did not exist yet in 2022
        rec.resolve_identifier("ISIN", "BRTEST0ID002", D22)
    return rec


def test_identity_is_recorded_with_lineage_and_served_after_the_live_master_data_changes(world, tmp_path):
    s, a, sec, gone = world
    rec = record(s, a)
    sid, manifest, _ = write_snapshot(rec.recording, tmp_path)
    items = {i["key"]: i for i in manifest["items"]}
    assert manifest["format"] == SNAPSHOT_FORMAT == 6

    # 1. identity section and items
    ident_section = manifest["identity"]
    assert ident_section["listings"] == sorted([f"identity:{a.id}", f"identity:{gone.id}"])
    assert set(ident_section["resolutions"]) == {
        "resolution:symbol:OLDT", "resolution:symbol:NEWT:BVMF", "resolution:symbol:GONE3",
        resolution_key("ISIN", "BRTEST0ID001", D22), resolution_key("FIGI", "BBGTESTID001", D22),
        resolution_key("PROVIDER_SYMBOL", "OLDT", D22, provider="csv"),
        resolution_key("ISIN", "BRTEST0ID002", D22)}
    assert ident_section["identity_hash"] == identity_hash({k: i["value"] for k, i in items.items()
                                                            if i["type"] == "ref"})
    assert ident_section["as_of"] == TODAY.isoformat()

    old = items["resolution:symbol:OLDT"]
    assert old["kind"] == "identifier_resolution" and old["as_of"] == date.today().isoformat()
    assert old["value"]["identifier_type"] == "historical_ticker" and old["value"]["listing_id"] == a.id
    assert old["value"]["security_id"] == sec.id and old["value"]["basis"] == "ever_carried"
    # a lookup without period is a CURRENT one (never a backtest path): classified explicitly
    assert (old["value"]["mode"], old["value"]["status"]) == ("intentionally_current", "EVER_CARRIED")
    assert old["value"]["resolution_source"].startswith("asset_identifiers#")
    mic = items["resolution:symbol:NEWT:BVMF"]["value"]
    assert mic["identifier_type"] == "ticker_mic" and mic["basis"] == "valid_at_as_of"
    assert items["resolution:symbol:GONE3"]["value"]["resolution_source"] == "assets.symbol"
    assert items["resolution:symbol:GONE3"]["value"]["basis"] == "ever_carried"
    assert items[resolution_key("ISIN", "BRTEST0ID001", D22)]["value"]["listing_id"] == a.id
    assert items[resolution_key("ISIN", "BRTEST0ID002", D22)]["value"]["error"] == "NotFoundError"
    ps = items[resolution_key("PROVIDER_SYMBOL", "OLDT", D22, provider="csv")]["value"]
    assert ps["resolution_source"].startswith("asset_sources#")   # the primary source row read by the run
    assert ps["status"] == "valid"

    ident = items[f"identity:{a.id}"]
    assert ident["kind"] == "listing_identity" and ident["as_of"] == TODAY.isoformat()
    v = ident["value"]
    assert "as_of" not in v                                    # read date: outside the hashed content
    assert v["listing"]["symbol"] == "NEWT" and v["listing"]["exchange"] == "BVMF"
    assert v["listing"]["provider"] == "csv" and v["listing"]["instrument_type_source"] == SRC
    assert v["security"]["isin"] == "BRTEST0ID002" and v["security"]["lineage"]["source"] == SRC
    kinds = [(r["owner"], r["id_type"], r["value"]) for r in v["identifiers"]]
    assert kinds == [("listing", "FIGI", "BBGTESTID001"), ("listing", "TICKER", "OLDT"), ("listing", "TICKER", "NEWT"),
                     ("security", "ISIN", "BRTEST0ID001"), ("security", "ISIN", "BRTEST0ID002")]
    for r in [v["listing"], v["security"], *v["identifiers"], *v["provider_mappings"]]:
        lin = r["lineage"]
        assert lin["retrieved_at"] and lin["source_version"] is None
        assert lin["record_hash"] == canonical_hash({k: x for k, x in r.items() if k != "lineage"})
    # the on-demand primary source row adds nothing to the primary mapping: listed once
    assert [(m["origin"], m["provider"], m["provider_symbol"]) for m in v["provider_mappings"]] == \
        [("assets.provider_id", "csv", "OLDT")]

    # corporate actions: embedded in the bars, no dataset
    bars = items[f"bars:{a.id}:1d"]
    assert bars["corporate_actions"]["dataset"] is None and bars["corporate_actions"]["bars_include_events"] is None
    assert manifest["corporate_actions"]["dataset"] is None
    assert manifest["corporate_actions"]["items"] == [
        {"key": f"bars:{a.id}:1d", "kind": "bars", "dividend_events": 1, "split_events": 0,
         "origin": bars["corporate_actions"]["origin"]}]

    # 2. same master data -> same snapshot id (the source row materialized by the first run changes nothing)
    sid2, manifest2, _ = write_snapshot(record(s, a).recording, tmp_path / "again")
    assert sid2 == sid and manifest2["identity"]["identity_hash"] == ident_section["identity_hash"]

    # 3. the live master data changes after the snapshot
    ins.change_ticker(s, a, "NEWER", date(2024, 3, 1), source=SRC)
    sec.name = "Renamed (synthetic)"
    s.execute(delete(AssetIdentifier).where(AssetIdentifier.asset_id == a.id, AssetIdentifier.id_type == "FIGI"))
    s.flush()
    live = RecordingMarketData(s, ProviderRegistry([]), today=TODAY)
    now = live.listing_identity(a)
    assert now["listing"]["symbol"] == "NEWER" and now["security"]["name"] == "Renamed (synthetic)"
    assert canonical_hash({k: x for k, x in now.items() if k != "as_of"}) != ident["hash"]
    with pytest.raises(NotFoundError):
        live.resolve_identifier("FIGI", "BBGTESTID001", D22)

    replay = SnapshotMarketData(SnapshotData(tmp_path, sid))
    frozen = replay.listing_identity(a)
    assert frozen == {**v, "as_of": TODAY.isoformat()} == rec.listing_identity(a)
    assert replay.resolve_asset("OLDT")[0].id == a.id
    figi = replay.resolve_identifier("FIGI", "bbgtestid001", D22)
    assert figi["listing_id"] == a.id and figi == items[resolution_key("FIGI", "BBGTESTID001", D22)]["value"]
    assert replay.resolve_identifier("ISIN", "BRTEST0ID001", D22, require_listing=True)["listing_id"] == a.id
    with pytest.raises(NotFoundError, match="not resolved"):
        replay.resolve_identifier("ISIN", "BRTEST0ID002", D22)
    with pytest.raises(DataUnavailableError, match="not used by the original run"):
        replay.resolve_identifier("ISIN", "BRTEST0ID002", date(2024, 1, 2))

    # point in time over the frozen identity
    at22 = identity_as_of(frozen, D22)
    assert (at22["ticker"]["value"], at22["isin"]["value"], at22["figi"]["value"]) == \
        ("OLDT", "BRTEST0ID001", "BBGTESTID001")
    at23 = identity_as_of(frozen, date(2023, 7, 3))
    assert (at23["ticker"]["value"], at23["isin"]["value"]) == ("NEWT", "BRTEST0ID002")
    before = identity_as_of(frozen, date(2019, 6, 3))
    assert before["ticker"]["status"] == before["figi"]["status"] == DATA_NOT_AVAILABLE


def test_identifier_resolver_rules(world):
    s, a, sec, gone = world
    other = ins.create_listing(s, ticker="IDCO", venue="XNYS", currency="USD", instrument_type=InstrumentType.STOCK,
                               instrument_type_source=SRC, security=sec, listed_at=date(2023, 3, 1))
    # one listing of the security active in 2022 -> filled; two in 2024 -> candidates only, or an error
    assert repo.resolve_identifier(s, "ISIN", "BRTEST0ID001", D22)["listing_id"] == a.id
    two = repo.resolve_identifier(s, "ISIN", "BRTEST0ID002", date(2024, 1, 2))
    assert two["security_id"] == sec.id and two["listing_id"] is None
    assert two["listing_candidates"] == [a.id, other.id]
    # M2: a listing with no start date and no TICKER history matches, but never as plain "valid"
    ins.create_listing(s, ticker="UNDT3", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                       instrument_type_source=SRC)
    und = repo.resolve_identifier(s, "TICKER", "UNDT3", date(1990, 1, 2))
    assert und["status"] == "valid_unbounded" and "listing start unknown" in und["basis"]
    assert repo.resolve_identifier(s, "TICKER", "OLDT", D22)["status"] == "valid"
    with pytest.raises(AmbiguousSymbolError, match="give the venue"):
        repo.resolve_identifier(s, "ISIN", "BRTEST0ID002", date(2024, 1, 2), require_listing=True)
    assert repo.resolve_identifier(s, "ISIN", "BRTEST0ID002", date(2024, 1, 2), mic="XNYS")["listing_id"] == other.id
    # ticker: same rule as resolve_symbol, point in time
    assert repo.resolve_identifier(s, "TICKER", "OLDT", D22)["basis"] == "valid_at_as_of"
    assert repo.resolve_identifier(s, "TICKER", "NEWT", date(2024, 1, 2), mic="BVMF")["identifier_type"] == "TICKER_MIC"
    with pytest.raises(NotFoundError):
        repo.resolve_identifier(s, "TICKER", "NOPE3", D22)
    with pytest.raises(NotFoundError):                          # FIGI valid only from 2021
        repo.resolve_identifier(s, "FIGI", "BBGTESTID001", date(2020, 6, 1))
    with pytest.raises(Exception, match="provider code"):
        repo.resolve_identifier(s, "PROVIDER_SYMBOL", "OLDT", D22)
    # resolve_symbol is unchanged and resolve_symbol_explained agrees with it
    for sym in ("OLDT", "NEWT", "NEWT:BVMF", "GONE3", "NOPE3"):
        asset, pinned, how = repo.resolve_symbol_explained(s, sym)
        assert (asset, pinned) == repo.resolve_symbol(s, sym)
        assert how["listing_id"] == (asset.id if asset else None)


def test_format_3_snapshot_still_replays_and_has_no_identity(world, tmp_path):
    s, a, _, _ = world
    value = {"asset": json.loads(json.dumps(_asset_ref(a), default=str)), "pinned": None}
    items = [{"key": "asset:NEWT", "type": "ref", "hash": hashlib.sha256(_canonical(value)).hexdigest(),
              "value": value, "kind": "asset", "symbol": "NEWT"}]
    sid = hashlib.sha256(_canonical([(i["key"], i["hash"]) for i in items])).hexdigest()
    d = snapshot_dir(tmp_path, sid)
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"format": 3, "snapshot_id": sid, "created_at": "2026-01-01",
                                                 "recorded_today": "2026-01-01", "items": items}), encoding="utf-8")
    snap = SnapshotData(tmp_path, sid)
    assert snap.format == 3 and snap.identity is None
    replay = SnapshotMarketData(snap)
    assert replay.resolve_asset("NEWT")[0].id == a.id
    with pytest.raises(DataUnavailableError, match="not recorded in snapshot format 3"):
        replay.listing_identity(a)
    with pytest.raises(DataUnavailableError, match="not recorded in snapshot format 3"):
        replay.resolve_identifier("ISIN", "BRTEST0ID001", D22)


def test_an_edited_format_4_manifest_is_refused(world, tmp_path):
    s, a, _, _ = world
    sid, _, _ = write_snapshot(record(s, a).recording, tmp_path / "src")
    SnapshotData(tmp_path / "src", sid).verify()
    for edit, msg in ((lambda m: m["items"][-1].__setitem__("hash", "0" * 64), "do not hash to the snapshot id"),
                      (lambda m: m["identity"].__setitem__("identity_hash", "0" * 64), "identity section")):
        root = tmp_path / msg.replace(" ", "_")
        shutil.copytree(snapshot_dir(tmp_path / "src", sid), snapshot_dir(root, sid))
        mf = snapshot_dir(root, sid) / "manifest.json"
        m = json.loads(mf.read_text(encoding="utf-8"))
        edit(m)
        mf.write_text(json.dumps(m), encoding="utf-8")
        with pytest.raises(SnapshotError, match=msg):
            SnapshotData(root, sid)
