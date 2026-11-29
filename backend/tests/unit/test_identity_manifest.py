"""Identity manifest (B3.2): canonical hashing and point-in-time reading of a recorded identity.

Pure functions, no database. Tickers, ISINs and FIGIs are SYNTHETIC."""

from datetime import date

from lmf_quant.data.identity import DATA_NOT_AVAILABLE, canonical_hash, identity_as_of, identity_hash
from lmf_quant.data.snapshots import resolution_key, symbol_resolution_key


def _lineage(src):
    return {"source": src, "provider": None, "provider_symbol": None, "retrieved_at": "2024-01-01T00:00:00+00:00",
            "source_version": None, "record_hash": "x"}


def _row(i, owner, id_type, value, lo, hi):
    return {"id": i, "owner": owner, "owner_id": 1, "id_type": id_type, "value": value, "valid_from": lo,
            "valid_to": hi, "source": "test", "recorded_at": "2024-01-01T00:00:00+00:00", "lineage": _lineage("test")}


def identity(identifiers=None, security=True, listed_at="2020-01-02", delisted_at=None, symbol="NEWT"):
    return {"listing_id": 7,
            "listing": {"id": 7, "symbol": symbol, "listed_at": listed_at, "delisted_at": delisted_at,
                        "lineage": _lineage("assets#7")},
            "security": ({"id": 3, "isin": "BRTEST0ID002", "lineage": _lineage("test")} if security else None),
            "identifiers": identifiers if identifiers is not None else [
                _row(1, "listing", "TICKER", "OLDT", "2020-01-02", "2023-01-01"),
                _row(2, "listing", "TICKER", "NEWT", "2023-01-02", None),
                _row(3, "listing", "FIGI", "BBGTESTID001", "2021-01-01", None),
                _row(4, "security", "ISIN", "BRTEST0ID001", None, "2023-05-31"),
                _row(5, "security", "ISIN", "BRTEST0ID002", "2023-06-01", None)],
            "provider_mappings": []}


def test_canonical_hash_is_deterministic_and_sensitive_to_every_field():
    a = identity()
    b = {k: a[k] for k in reversed(list(a))}                      # same content, other key order
    assert canonical_hash(a) == canonical_hash(b) == canonical_hash(identity())
    c = identity()
    c["identifiers"][0]["valid_to"] = "2023-01-02"                # one field of one identifier
    assert canonical_hash(c) != canonical_hash(a)
    d = identity()
    d["listing"]["lineage"]["retrieved_at"] = "2024-01-02T00:00:00+00:00"
    assert canonical_hash(d) != canonical_hash(a)


def test_identity_hash_covers_only_identity_and_resolutions_in_key_order():
    refs = {"identity:7": identity(), "resolution:OLDT": {"listing_id": 7}, "asset:OLDT": {"asset": None},
            "series:CDI": {"code": "CDI"}}
    h = identity_hash(refs)
    assert h == identity_hash(dict(reversed(list(refs.items()))))
    assert h == identity_hash({**refs, "series:CDI": {"code": "OTHER"}})       # not identity: no effect
    assert h != identity_hash({**refs, "resolution:OLDT": {"listing_id": 8}})
    changed = identity()
    changed["security"]["isin"] = "BRTEST0ID003"
    assert h != identity_hash({**refs, "identity:7": changed})
    assert identity_hash({}) == identity_hash({"asset:X": {}})                 # nothing recorded: stable


def test_identity_as_of_reads_the_history_never_the_current_value():
    ident = identity()
    old = identity_as_of(ident, date(2022, 6, 1))
    assert (old["ticker"]["value"], old["isin"]["value"], old["figi"]["value"]) == \
        ("OLDT", "BRTEST0ID001", "BBGTESTID001")
    assert old["ticker"]["basis"] == "asset_identifiers#1" and old["listing_active"]
    new = identity_as_of(ident, date(2023, 7, 1))
    assert (new["ticker"]["value"], new["isin"]["value"]) == ("NEWT", "BRTEST0ID002")
    # before the listing existed: no ticker, no FIGI; the ISIN row has no start, so it was valid
    early = identity_as_of(ident, date(2019, 6, 1))
    assert early["ticker"] == {"value": None, "status": DATA_NOT_AVAILABLE, "reason": early["ticker"]["reason"]}
    assert "OLDT [2020-01-02, 2023-01-01]" in early["ticker"]["reason"]
    assert early["figi"]["status"] == DATA_NOT_AVAILABLE and early["figi"]["value"] is None
    assert early["isin"]["value"] == "BRTEST0ID001" and not early["listing_active"]
    assert "listing start unknown" in early["isin"]["basis"]           # no first_listed_at recorded
    # valid_from=None is an UNKNOWN start, bounded by the security's first listed_at when it is known
    bounded = identity()
    bounded["security"]["first_listed_at"] = "2020-01-02"
    assert identity_as_of(bounded, date(2019, 6, 1))["isin"]["status"] == DATA_NOT_AVAILABLE
    assert "bounded by listed_at" in identity_as_of(bounded, date(2022, 6, 1))["isin"]["basis"]


def test_identity_as_of_without_history_and_with_conflicting_rows():
    plain = identity(identifiers=[], listed_at="2021-01-04", delisted_at="2022-12-30", symbol="ONLY3")
    inside = identity_as_of(plain, date(2022, 1, 3))
    assert inside["ticker"]["value"] == "ONLY3" and "no TICKER history" in inside["ticker"]["basis"]
    assert inside["isin"]["value"] == "BRTEST0ID002" and "listing start unknown" in inside["isin"]["basis"]
    assert inside["ticker"]["status"] == "valid"                       # bounded by the listing's period
    assert inside["isin"]["status"] == "valid_unbounded"               # no start known: not PIT evidence
    assert inside["figi"]["status"] == DATA_NOT_AVAILABLE
    after = identity_as_of(plain, date(2023, 3, 1))
    assert after["ticker"]["status"] == DATA_NOT_AVAILABLE and after["ticker"]["value"] is None
    assert identity_as_of(identity(security=False), date(2022, 6, 1))["isin"]["status"] == DATA_NOT_AVAILABLE
    clash = identity(identifiers=[_row(1, "listing", "TICKER", "AAA", "2020-01-01", None),
                                  _row(2, "listing", "TICKER", "BBB", "2021-01-01", None)])
    t = identity_as_of(clash, date(2022, 1, 3))["ticker"]
    assert t["status"] == "AMBIGUOUS" and t["value"] is None and t["candidates"] == ["AAA", "BBB"]


def test_resolution_keys_are_normalized_like_the_resolver():
    assert resolution_key("isin", " brtest0id001 ", date(2022, 6, 1)) == \
        'resolution:id:["ISIN","BRTEST0ID001",null,null,"2022-06-01"]'
    assert resolution_key("ticker", "wrld", date(2022, 6, 1), mic="xlon") == \
        'resolution:id:["TICKER","WRLD","XLON",null,"2022-06-01"]'
    assert resolution_key("provider_symbol", "petr4.SA", date(2022, 6, 1), provider="yahoo") == \
        'resolution:id:["PROVIDER_SYMBOL","petr4.SA",null,"yahoo","2022-06-01"]'
    assert symbol_resolution_key("cspx:xlon") == "resolution:symbol:CSPX:XLON"


def test_resolution_keys_cannot_collide():
    """L1: values containing ':' cannot make two different requests (or a symbol and an identifier) share a key."""
    d = date(2022, 6, 1)
    keys = {resolution_key("TICKER", "A:B", d), resolution_key("TICKER", "A", d, mic="B"),
            resolution_key("PROVIDER_SYMBOL", "X:Y", d, provider="p"),
            resolution_key("PROVIDER_SYMBOL", "X", d, provider="Y:p"),
            symbol_resolution_key("TICKER:A:2022-06-01"), symbol_resolution_key("id:x")}
    assert len(keys) == 6
    assert sum(k.startswith("resolution:id:") for k in keys) == 4


def test_unknown_start_is_valid_unbounded_never_plain_valid():
    """M2: no valid_from and no listed_at -> the identifier matches, but with status ``valid_unbounded`` (its
    validity has no known start: consumers must not treat it as point-in-time evidence)."""
    undated = identity(identifiers=[], listed_at=None, symbol="UNDT3")
    t = identity_as_of(undated, date(1990, 1, 2))["ticker"]
    assert t["status"] == "valid_unbounded" and t["value"] == "UNDT3" and "listing start unknown" in t["basis"]
    rows = identity(identifiers=[_row(1, "listing", "FIGI", "BBGUNDATED01", None, None)], listed_at=None)
    f = identity_as_of(rows, date(1990, 1, 2))["figi"]
    assert f["status"] == "valid_unbounded" and f["value"] == "BBGUNDATED01"
    bounded = identity(identifiers=[_row(1, "listing", "FIGI", "BBGUNDATED01", None, None)])
    assert identity_as_of(bounded, date(1990, 1, 2))["figi"]["status"] == DATA_NOT_AVAILABLE
    assert identity_as_of(bounded, date(2022, 1, 3))["figi"]["status"] == "valid"


def test_a_key_recorded_twice_with_different_values_is_an_error():
    """L1: one key, one content per run - a second, different value never silently replaces the first."""
    import pytest

    from lmf_quant.data.registry import ProviderRegistry
    from lmf_quant.data.snapshots import RecordingMarketData, SnapshotError

    rec = RecordingMarketData(None, ProviderRegistry([]), today=date(2024, 6, 3))
    rec._ref("resolution:symbol:X", {"listing_id": 1}, kind="identifier_resolution")
    rec._ref("resolution:symbol:X", {"listing_id": 1}, kind="identifier_resolution")     # same content: fine
    with pytest.raises(SnapshotError, match="recorded twice with different values"):
        rec._ref("resolution:symbol:X", {"listing_id": 2}, kind="identifier_resolution")
    assert rec.recording.refs["resolution:symbol:X"] == {"listing_id": 1}
