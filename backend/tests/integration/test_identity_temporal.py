"""B3.2 - point in time / look-ahead through master data, and identifier mapping frozen in a snapshot.

* ticker history before / after a ticker change (``identity_as_of`` and ``resolve_identifier``);
* an identifier that started after the date -> DATA NOT AVAILABLE, never the current value;
* a listing created after the date;
* a ticker re-used through ``replace_listing`` (B3.2.1: resolved historically by the backtest window);
* identifier mapping (TICKER, TICKER+MIC, ISIN, FIGI, PROVIDER_SYMBOL) and its errors, recorded and replayed
  identically after the database changes.

Tests marked "DOCUMENTS current behaviour" pin what the code does today; the report says whether it is a
finding. Tickers, ISINs, FIGIs and prices are SYNTHETIC."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import delete

from lmf_quant.core.enums import IdentifierType, InstrumentType
from lmf_quant.core.errors import AmbiguousSymbolError, DataUnavailableError, NotFoundError, ValidationError
from lmf_quant.data.identity import DATA_NOT_AVAILABLE, identity_as_of, listing_identity
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.snapshots import RecordingMarketData, SnapshotData, SnapshotMarketData, _jsonable, write_snapshot
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import AssetIdentifier, DataProvider
from lmf_quant.services import instruments as ins

pytestmark = pytest.mark.integration
SRC = "test fixture (synthetic)"
D21, D23 = date(2021, 6, 1), date(2023, 6, 1)


@pytest.fixture
def world(db_session):
    s = db_session
    prov = DataProvider(code="csv", name="CSV import")
    s.add(prov)
    s.flush()
    sec = ins.ensure_security(s, isin="BRTMPRACN001", name="Temporal Co (synthetic)", source=SRC)
    a = ins.create_listing(s, ticker="OLDT3", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                           instrument_type_source=SRC, security=sec, listed_at=date(2018, 1, 2),
                           provider_id=prov.id, provider_symbol="TMP.CSV")
    ins.change_ticker(s, a, "NEWT3", date(2022, 1, 3), source=SRC)
    ins.change_isin(s, sec, "BRTMPRACN002", date(2023, 1, 2), source=SRC)
    ins.add_identifier(s, a, IdentifierType.FIGI, "BBGLATE00001", source=SRC, valid_from=date(2023, 1, 2))
    # one security, two listings that share a provider symbol
    msec = ins.ensure_security(s, isin="BRMAPAACN001", name="Mapping Co (synthetic)", source=SRC)
    x = ins.create_listing(s, ticker="MAPA3", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                           instrument_type_source=SRC, security=msec, listed_at=date(2019, 1, 2),
                           provider_id=prov.id, provider_symbol="MAP.CSV")
    y = ins.create_listing(s, ticker="MAPA", venue="XNYS", currency="USD", instrument_type=InstrumentType.STOCK,
                           instrument_type_source=SRC, security=msec, listed_at=date(2019, 1, 2),
                           provider_id=prov.id, provider_symbol="MAP.CSV")
    s.flush()
    return SimpleNamespace(s=s, prov=prov, sec=sec, a=a, msec=msec, x=x, y=y)


# --- ticker history ---------------------------------------------------------------------------------

def test_ticker_history_before_and_after_the_change(world):
    w = world
    ident = listing_identity(w.s, w.a.id)
    before, after = identity_as_of(ident, D21), identity_as_of(ident, D23)
    assert (before["ticker"]["value"], before["ticker"]["status"]) == ("OLDT3", "valid")
    assert (after["ticker"]["value"], after["ticker"]["status"]) == ("NEWT3", "valid")
    assert before["ticker"]["basis"] != after["ticker"]["basis"]           # two different history rows
    assert before["listing_id"] == after["listing_id"] == w.a.id
    assert repo.resolve_identifier(w.s, "TICKER", "OLDT3", D21)["basis"] == "valid_at_as_of"
    assert repo.resolve_identifier(w.s, "TICKER", "NEWT3", D23)["basis"] == "valid_at_as_of"


def test_ticker_resolution_outside_its_validity_is_not_found(world):
    """B3.2 decision (finding 2): with an explicit date, ``resolve_identifier`` has NO "ever carried" fallback.
    NEWT3 on 2021 (a year before the listing took that ticker) and OLDT3 on 2023 (after it was dropped) are
    NotFoundError, as ISIN / FIGI / PROVIDER_SYMBOL are; the resolver and identity_as_of now agree.
    B3.2.1: a HISTORICAL ``resolve_symbol`` (as_of / period - what the runner uses) has no fallback either
    (DATA NOT AVAILABLE naming the listing that carried it at another time); only the CURRENT lookup (no
    date: API inspection / editing) keeps it, classified EVER_CARRIED."""
    w = world
    with pytest.raises(NotFoundError, match="no listing carried it then"):
        repo.resolve_identifier(w.s, "TICKER", "NEWT3", D21)
    with pytest.raises(NotFoundError, match="no listing carried it then"):
        repo.resolve_identifier(w.s, "TICKER", "OLDT3", D23)
    assert identity_as_of(listing_identity(w.s, w.a.id), D21)["ticker"]["value"] == "OLDT3"
    current = repo.resolve_symbol_explained(w.s, "OLDT3")[2]                    # current lookup: unchanged
    assert current["basis"] == "ever_carried" and current["status"] == "EVER_CARRIED"
    assert current["mode"] == "intentionally_current"
    for sym, day in (("NEWT3", D21), ("OLDT3", D23)):
        with pytest.raises(DataUnavailableError, match=f"DATA NOT AVAILABLE: symbol '{sym}'.*NOT used") as exc:
            repo.resolve_symbol(w.s, sym, as_of=day)
        assert exc.value.resolution["status"] == "UNRESOLVED"
        assert [c["listing_id"] for c in exc.value.resolution["candidates"]] == [w.a.id]
    assert repo.resolve_symbol(w.s, "OLDT3", as_of=D21)[0].id == w.a.id
    how = repo.resolve_symbol_explained(w.s, "NEWT3", period=(D21, D23))[2]   # carried in part of the window
    assert (how["listing_id"], how["status"], how["mode"]) == (w.a.id, "TEMPORAL_MATCH", "historical")


# --- identifiers that started after the date ---------------------------------------------------------

def test_identifier_that_started_after_the_date_is_not_available(world):
    w = world
    at21 = identity_as_of(listing_identity(w.s, w.a.id), D21)
    assert at21["figi"]["status"] == DATA_NOT_AVAILABLE and at21["figi"]["value"] is None   # not the current one
    assert "BBGLATE00001 [2023-01-02, open]" in at21["figi"]["reason"]
    assert at21["isin"]["value"] == "BRTMPRACN001"                         # not the current BRTMPRACN002
    with pytest.raises(NotFoundError):
        repo.resolve_identifier(w.s, "FIGI", "BBGLATE00001", D21)
    with pytest.raises(NotFoundError):
        repo.resolve_identifier(w.s, "ISIN", "BRTMPRACN002", D21)
    assert repo.resolve_identifier(w.s, "FIGI", "BBGLATE00001", D23)["listing_id"] == w.a.id
    assert repo.resolve_identifier(w.s, "ISIN", "BRTMPRACN001", D21)["listing_id"] == w.a.id


def test_identifier_recorded_today_without_valid_from_is_valid_on_any_past_date(world):
    """B3.2 decision (finding 3; name kept): ``valid_from=None`` means "start unknown", not "since always". The
    validity starts at the owner's ``listed_at``: before it, identity_as_of answers DATA NOT AVAILABLE and
    resolve_identifier NotFoundError; after it, valid with ``basis`` "validity start unknown; bounded by
    listed_at". ``recorded_at`` (knowledge time) is still not used as a start."""
    w = world
    row = ins.add_identifier(w.s, w.x, IdentifierType.FIGI, "BBGNODATE001", source="learned today (synthetic)")
    assert row.valid_from is None and row.recorded_at is not None
    long_ago = date(2010, 1, 4)                                            # MAPA3 was listed in 2019
    pit = identity_as_of(listing_identity(w.s, w.x.id), long_ago)
    assert pit["figi"]["value"] is None and pit["figi"]["status"] == DATA_NOT_AVAILABLE
    assert not pit["listing_active"]
    with pytest.raises(NotFoundError):
        repo.resolve_identifier(w.s, "FIGI", "BBGNODATE001", long_ago)
    listed = identity_as_of(listing_identity(w.s, w.x.id), D21)["figi"]
    assert listed["value"] == "BBGNODATE001" and "bounded by listed_at" in listed["basis"]
    res = repo.resolve_identifier(w.s, "FIGI", "BBGNODATE001", D21)
    assert res["listing_id"] == w.x.id
    assert res["basis"] == "valid_at_as_of (validity start unknown; bounded by listed_at)"


# --- a listing created after the date -----------------------------------------------------------------

def test_listing_created_after_the_date(world):
    """B3.2 decisions (findings 2 and 3): on a date before ``listed_at`` every identifier type agrees that the
    listing did not exist yet. identity_as_of -> ticker / FIGI DATA NOT AVAILABLE, listing not active; ISIN
    (current ISIN, no history: start unknown, bounded by the security's first listed_at), PROVIDER_SYMBOL,
    TICKER (no ever-carried fallback) and FIGI without valid_from -> NotFoundError. After ``listed_at`` all
    resolve to the listing."""
    w = world
    s = w.s
    lsec = ins.ensure_security(s, isin="BRLATEACN001", name="Late Co (synthetic)", source=SRC)
    late = ins.create_listing(s, ticker="LATE3", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                              instrument_type_source=SRC, security=lsec, listed_at=date(2024, 3, 1),
                              provider_id=w.prov.id, provider_symbol="LATE.CSV")
    ins.add_identifier(s, late, IdentifierType.FIGI, "BBGLATELST01", source=SRC)
    pit = identity_as_of(listing_identity(s, late.id), D23)
    assert not pit["listing_active"] and pit["ticker"]["status"] == DATA_NOT_AVAILABLE

    assert pit["figi"]["status"] == DATA_NOT_AVAILABLE
    with pytest.raises(NotFoundError, match="not resolved"):
        repo.resolve_identifier(s, "ISIN", "BRLATEACN001", D23)
    with pytest.raises(NotFoundError, match="not resolved"):
        repo.resolve_identifier(s, "ISIN", "BRLATEACN001", D23, require_listing=True)
    with pytest.raises(NotFoundError):
        repo.resolve_identifier(s, "PROVIDER_SYMBOL", "LATE.CSV", D23, provider="csv")

    with pytest.raises(NotFoundError):
        repo.resolve_identifier(s, "TICKER", "LATE3", D23)
    with pytest.raises(NotFoundError):
        repo.resolve_identifier(s, "FIGI", "BBGLATELST01", D23)
    after = date(2024, 6, 3)
    assert repo.resolve_identifier(s, "TICKER", "LATE3", after)["basis"] == "valid_at_as_of"
    assert repo.resolve_identifier(s, "FIGI", "BBGLATELST01", after)["listing_id"] == late.id
    assert repo.resolve_identifier(s, "ISIN", "BRLATEACN001", after, require_listing=True)["listing_id"] == late.id


# --- ticker re-use (B3.2.1: was a KNOWN RISK of B2) ----------------------------------------------------

def _reused_ticker(w):
    """RPLC3: OLD listing 2015-01-02 .. 2022-12-31 (bars 2019-2022), NEW listing (another security) from
    2023-01-02 through ``replace_listing``."""
    s = w.s
    osec = ins.ensure_security(s, isin="BRRPLCACN001", name="Old Co (synthetic)", source=SRC)
    old = ins.create_listing(s, ticker="RPLC3", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                             instrument_type_source=SRC, security=osec, listed_at=date(2015, 1, 2),
                             provider_id=w.prov.id, provider_symbol="RPLC3")
    days = pd.bdate_range("2019-01-02", "2022-12-30", tz="UTC")
    c = np.full(len(days), 10.0)
    repo.upsert_bars(s, old.id, "1d", w.prov.id, pd.DataFrame(
        {"open": c, "high": c, "low": c, "close": c, "adj_close": np.nan, "volume": 1e5, "dividends": 0.0,
         "split_ratio": 1.0}, index=days))
    new = ins.replace_listing(s, old, effective=date(2023, 1, 2), new_isin="BRRPLCACN009", source=SRC,
                              name="New Co (synthetic)")
    assert new.id != old.id and new.symbol == old.symbol == "RPLC3"
    return old, new


def test_reused_ticker_resolves_to_the_listing_of_the_backtest_period(world):
    """B3.2.1 (was test_known_risk_reused_ticker_resolves_to_the_new_listing_for_an_old_backtest). A different
    instrument re-uses a ticker (``replace_listing``). A run resolves symbols HISTORICALLY over its window: a
    backtest of 2020 on "RPLC3" gets the OLD listing (the one that carried the ticker then), as identity_as_of
    and resolve_identifier say - no longer the new listing (listed 2023, no 2020 bars) that carries it today.
    Only a CURRENT lookup (no date; API inspection) still answers the new listing."""
    w = world
    s = w.s
    old, new = _reused_ticker(w)
    backtest_day, window = date(2020, 6, 1), (date(2020, 1, 2), date(2020, 12, 30))
    rec = RecordingMarketData(s, ProviderRegistry([]))
    asset, _ = rec.resolve_asset("RPLC3", period=window)
    assert asset.id == old.id
    how = rec.recording.refs["resolution:symbol:RPLC3@2020-01-02..2020-12-30"]
    assert how["listing_id"] == old.id and how["status"] == "TEMPORAL_MATCH" and how["mode"] == "historical"
    assert {c["listing_id"]: c["in_period"] for c in how["candidates"]} == {old.id: True, new.id: False}
    assert "asset:RPLC3@2020-01-02..2020-12-30" in rec.recording.refs
    # the identity on the backtest date agrees: the ticker belonged to the OLD listing
    assert identity_as_of(listing_identity(s, old.id), backtest_day)["ticker"]["value"] == "RPLC3"
    new_then = identity_as_of(listing_identity(s, new.id), backtest_day)
    assert new_then["ticker"]["status"] == DATA_NOT_AVAILABLE and not new_then["listing_active"]
    assert repo.resolve_symbol(s, "RPLC3", as_of=backtest_day)[0].id == old.id
    assert repo.resolve_identifier(s, "TICKER", "RPLC3", backtest_day)["listing_id"] == old.id
    # a window after the re-use: the NEW listing; a window spanning both: ambiguous, never a pick
    assert repo.resolve_symbol(s, "RPLC3", period=(date(2024, 1, 2), date(2025, 6, 30)))[0].id == new.id
    with pytest.raises(AmbiguousSymbolError, match=r"ambiguous in \[2022-06-01, 2023-06-30\]: 2 listings") as exc:
        repo.resolve_symbol(s, "RPLC3", period=(date(2022, 6, 1), date(2023, 6, 30)))
    assert exc.value.resolution["status"] == "AMBIGUOUS"
    # the current lookup (INTENTIONALLY_CURRENT, never used by a backtest) still answers today's carrier
    cur = repo.resolve_symbol_explained(s, "RPLC3")
    assert cur[0].id == new.id and cur[2]["status"] == "CURRENT"


# --- identifier mapping, frozen ------------------------------------------------------------------------

def test_identifier_mapping_rules(world):
    w = world
    s = w.s
    assert repo.resolve_identifier(s, "TICKER", "MAPA3", D21)["listing_id"] == w.x.id
    mic = repo.resolve_identifier(s, "TICKER", "mapa", D21, mic="xnys")
    assert mic["listing_id"] == w.y.id and mic["identifier_type"] == "TICKER_MIC"
    assert repo.resolve_identifier(s, "ISIN", "BRTMPRACN001", D21)["listing_id"] == w.a.id     # one listing
    many = repo.resolve_identifier(s, "ISIN", "BRMAPAACN001", D21)
    assert many["listing_id"] is None and many["listing_candidates"] == [w.x.id, w.y.id]
    with pytest.raises(AmbiguousSymbolError, match="give the venue"):
        repo.resolve_identifier(s, "ISIN", "BRMAPAACN001", D21, require_listing=True)
    assert repo.resolve_identifier(s, "ISIN", "BRMAPAACN001", D21, mic="BVMF", require_listing=True)[
        "listing_id"] == w.x.id
    assert repo.resolve_identifier(s, "PROVIDER_SYMBOL", "TMP.CSV", D21, provider="csv")["listing_id"] == w.a.id
    with pytest.raises(NotFoundError):                                  # provider symbols are case sensitive
        repo.resolve_identifier(s, "PROVIDER_SYMBOL", "tmp.csv", D21, provider="csv")
    with pytest.raises(ValidationError, match="provider code"):
        repo.resolve_identifier(s, "PROVIDER_SYMBOL", "TMP.CSV", D21)
    with pytest.raises(NotFoundError, match="Unknown provider"):
        repo.resolve_identifier(s, "PROVIDER_SYMBOL", "TMP.CSV", D21, provider="nope")
    with pytest.raises(AmbiguousSymbolError, match="matches 2 records"):
        repo.resolve_identifier(s, "PROVIDER_SYMBOL", "MAP.CSV", D21, provider="csv")
    assert repo.resolve_identifier(s, "PROVIDER_SYMBOL", "MAP.CSV", D21, provider="csv", mic="XNYS")[
        "listing_id"] == w.y.id
    with pytest.raises(NotFoundError):
        repo.resolve_identifier(s, "TICKER", "NOPE3", D21)
    with pytest.raises(ValidationError, match="Unknown identifier type"):
        repo.resolve_identifier(s, "CUSIP", "123", D21)


CALLS = [  # (id_type, value, as_of, mic, provider, require_listing)
    ("TICKER", "OLDT3", D21, None, None, False),
    ("TICKER", "MAPA", D21, "XNYS", None, False),
    ("ISIN", "BRTMPRACN001", D21, None, None, True),
    ("ISIN", "BRMAPAACN001", D21, None, None, False),
    ("ISIN", "BRMAPAACN001", D21, None, None, True),        # AmbiguousSymbolError (require_listing)
    ("FIGI", "BBGLATE00001", D23, None, None, False),
    ("FIGI", "BBGLATE00001", D21, None, None, False),        # NotFoundError (not valid yet)
    ("PROVIDER_SYMBOL", "TMP.CSV", D21, None, "csv", False),
    ("PROVIDER_SYMBOL", "MAP.CSV", D21, None, "csv", False),  # AmbiguousSymbolError
    ("TICKER", "NOPE3", D21, None, None, False),             # NotFoundError
]


def _outcome(fn, call):
    t, v, d, mic, prov, req = call
    try:
        return ("ok", _jsonable(fn(t, v, d, mic=mic, provider=prov, require_listing=req)))
    except (NotFoundError, AmbiguousSymbolError) as exc:
        return (type(exc).__name__, str(exc))


def test_resolutions_and_their_errors_are_frozen_in_the_snapshot(world, tmp_path):
    w = world
    s = w.s
    rec = RecordingMarketData(s, ProviderRegistry([]), today=date(2024, 6, 3))
    recorded = [_outcome(rec.resolve_identifier, c) for c in CALLS]
    assert [o[0] for o in recorded] == ["ok", "ok", "ok", "ok", "AmbiguousSymbolError", "ok", "NotFoundError", "ok",
                                        "AmbiguousSymbolError", "NotFoundError"]
    sid, manifest, _ = write_snapshot(rec.recording, tmp_path)
    # identity is recorded for every RESOLVED listing; an ISIN with several candidates resolves no listing,
    # so the candidates' identities are not recorded (MAPA3 is only ever a candidate here)
    assert manifest["identity"]["listings"] == sorted([f"identity:{w.a.id}", f"identity:{w.y.id}"])

    # the database changes: every identifier row deleted, provider symbols and tickers changed
    s.execute(delete(AssetIdentifier))
    w.a.provider_symbol, w.x.provider_symbol, w.y.provider_symbol = "A.NEW", "X.NEW", "Y.NEW"
    w.x.symbol = "MAPX3"
    w.sec.isin = "BRTMPRACN777"
    s.flush()
    live = [_outcome(lambda *a, **k: repo.resolve_identifier(s, *a, **k), c) for c in CALLS]
    assert live != recorded                                                 # the change matters live

    replay = SnapshotMarketData(SnapshotData(tmp_path, sid))
    assert [_outcome(replay.resolve_identifier, c) for c in CALLS] == recorded
    # the identity of a listing as recorded, not as it is now
    frozen = replay.listing_identity(SimpleNamespace(id=w.a.id))
    assert [r["value"] for r in frozen["identifiers"] if r["id_type"] == "FIGI"] == ["BBGLATE00001"]
    assert frozen["security"]["isin"] == "BRTMPRACN002"


def test_validation_errors_are_not_recorded_and_replay_as_data_not_available(world, tmp_path):
    """B3.2 decision (finding 5; name kept): a ValidationError (PROVIDER_SYMBOL without provider, unknown
    identifier type) is recorded like NotFound / Ambiguous, so the replay raises the SAME type and message."""
    w = world
    rec = RecordingMarketData(w.s, ProviderRegistry([]), today=date(2024, 6, 3))
    rec.resolve_identifier("TICKER", "OLDT3", D21)
    live = {}
    for args in (("PROVIDER_SYMBOL", "TMP.CSV", D21), ("CUSIP", "123", D21)):
        with pytest.raises(ValidationError) as exc:
            rec.resolve_identifier(*args)
        live[args] = str(exc.value)
    sid, _, _ = write_snapshot(rec.recording, tmp_path)
    replay = SnapshotMarketData(SnapshotData(tmp_path, sid))
    for args in (("PROVIDER_SYMBOL", "TMP.CSV", D21), ("CUSIP", "123", D21)):
        with pytest.raises(ValidationError) as exc:
            replay.resolve_identifier(*args)
        assert type(exc.value) is ValidationError and str(exc.value) == live[args]
    with pytest.raises(DataUnavailableError, match="not used by the original run"):   # never asked live
        replay.resolve_identifier("PROVIDER_SYMBOL", "OTHER.CSV", D21)
