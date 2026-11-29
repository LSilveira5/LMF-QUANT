"""B3.5.6 Taiwan: idempotent registration of the CURRENT TWSE universe from the official company list, and the forward
raw archive of STOCK_DAY_ALL. Fixtures are excerpts of the real responses (tests/fixtures/tw); the transport is a mock.

Registration: one run creates the listings (suffix kept, Yahoo primary, twse_openapi secondary, official listing date,
no ISIN), a second run changes nothing, a Yahoo-registered listing is reused and its first-bar date upgraded to the
official one (recorded), a user date is kept (conflict reported), depositary receipts are skipped, a TPEx twin is a
conflict. Archive: raw file + manifest with the OGDL attribution, idempotent by trading date, a different file for the
same date is a REVISION that leaves the database alone, a collapsed or backwards file is refused and stores nothing."""

import hashlib
import json
from datetime import date

import pandas as pd
import pytest
from sqlalchemy import func, select

from lmf_quant.api.schemas import AssetCreate
from lmf_quant.core.errors import ValidationError
from lmf_quant.data import twse_archive as arch
from lmf_quant.data.providers.twse_openapi import TwseIntegrityError, TWSEOpenAPIProvider, parse_companies
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, AssetSource, DataIngestion, SourceBar, UniverseMembership
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services.assets import register_asset
from lmf_quant.services.universes import TWSE_SET_CODE, register_twse_listings
from tests.integration.test_tw_registration import FakeYahoo
from tests.unit.test_twse_openapi import COMPANIES, DAILY, client_for, json_response

pytestmark = pytest.mark.integration


@pytest.fixture
def env(db_session):
    for code, name in (("yahoo", "Yahoo (synthetic)"), ("twse_openapi", "TWSE OpenAPI")):
        db_session.add(ProviderRow(code=code, name=name))
    db_session.flush()
    return db_session, parse_companies(COMPANIES, {"url": "https://openapi.twse.com.tw/v1/opendata/t187ap03_L",
                                                   "sha256": "ab" * 32, "retrieved_at": "2026-10-15T20:00:00+00:00"})


def sources(s, symbol):
    a = s.scalar(select(Asset).where(Asset.symbol == symbol))
    return a, {src.provider.code: src for src in repo.asset_sources(s, a)}


def test_first_run_creates_the_current_universe_without_downloading_prices(env):
    s, df = env
    out = register_twse_listings(s, df)
    assert (out["rows"], out["created"], out["unchanged"], out["updated"]) == (15, 13, 0, 0)
    assert out["skipped_depositary_receipts"] == 2 and out["skipped_codes"] == ["910322", "910861"]
    assert out["members"] == 13 and out["membership"] == "updated" and out["membership_added"] == 13 and out["set_code"] == TWSE_SET_CODE
    a, src = sources(s, "2330.TW")
    assert (a.exchange, a.calendar, a.timezone, a.currency, a.listing_country, a.market) == (
        "XTAI", "XTAI", "Asia/Taipei", "TWD", "TW", "TW")
    assert a.listed_at == date(1994, 9, 5) and a.security_id is None and a.name == "台積電 (TSMC)"
    assert a.metadata_["listed_at_source"]["kind"] == "official_list"
    ref = a.metadata_["twse_reference"]
    assert ref["industry_code"] == "24" and ref["lineage"]["sha256"] == "ab" * 32
    assert "Open Government Data License" in ref["lineage"]["attribution"]            # the attribution travels
    assert (src["yahoo"].role, src["yahoo"].provider_symbol, src["yahoo"].price_basis) == ("primary", "2330.TW",
                                                                                           "provider")
    assert (src["twse_openapi"].role, src["twse_openapi"].provider_symbol, src["twse_openapi"].price_basis) == (
        "secondary", "2330", "raw_unadjusted")
    assert a.provider.code == "yahoo" and a.metadata_["provider_choice"]["chosen"] == "yahoo"
    assert "NOT verified" in a.metadata_["provider_choice"]["how"]
    assert s.scalar(select(func.count()).select_from(DataIngestion)) == 0                # no price was downloaded
    assert s.scalar(select(func.count()).select_from(Asset).where(Asset.symbol.like("9103%"))) == 0   # DRs skipped
    assert "NOT survivorship-free" in out["note"] and "Open Government Data License" in out["note"]


def test_second_run_is_a_no_op_with_the_same_counts(env):
    s, df = env
    register_twse_listings(s, df)
    before = (s.scalar(select(func.count()).select_from(Asset)), s.scalar(select(func.count()).select_from(AssetSource)),
              s.scalar(select(func.count()).select_from(UniverseMembership)))
    out = register_twse_listings(s, df)
    assert (out["created"], out["unchanged"], out["updated"], out["membership"], out["conflicts"]) == (0, 13, 0,
                                                                                                         "unchanged", [])
    after = (s.scalar(select(func.count()).select_from(Asset)), s.scalar(select(func.count()).select_from(AssetSource)),
             s.scalar(select(func.count()).select_from(UniverseMembership)))
    assert before == after == (13, 26, 13)
    assert s.scalar(select(func.count()).select_from(Asset).where(Asset.symbol == "2330.TW")) == 1


def test_a_changed_name_updates_the_reference_and_nothing_else(env):
    s, df = env
    register_twse_listings(s, df)
    df2 = df.copy()
    df2.loc[df2["code"] == "2317", "name_zh"] = "鴻海精密"
    out = register_twse_listings(s, df2)
    assert out["updated"] == 1 and out["unchanged"] == 12 and out["updated_detail"][0]["changes"] == ["twse_reference"]
    a, _ = sources(s, "2317.TW")
    assert a.metadata_["twse_reference"]["name_zh"] == "鴻海精密" and a.listed_at == date(1991, 6, 18)


def test_depositary_receipts_are_only_registered_on_request(env):
    s, df = env
    out = register_twse_listings(s, df, include_drs=True)
    assert out["created"] == 15 and out["skipped_depositary_receipts"] == 0


def test_a_yahoo_registered_listing_is_reused_and_its_first_bar_date_is_upgraded_to_the_official_one(env):
    s, df = env
    yahoo = FakeYahoo()
    reg = ProviderRegistry([yahoo])
    a0, _ = register_asset(s, AssetCreate(symbol="2330.TW"), reg)
    assert a0.listed_at == date(2000, 1, 4) and a0.metadata_["listed_at_source"]["kind"] == "source_first_bar"
    out = register_twse_listings(s, df)
    assert out["created"] == 12 and out["updated"] == 1 and out["updated_detail"][0]["code"] == "2330"
    a, src = sources(s, "2330.TW")
    assert a.id == a0.id and a.listed_at == date(1994, 9, 5) and set(src) == {"yahoo", "twse_openapi"}
    ls = a.metadata_["listed_at_source"]
    assert ls["kind"] == "official_list" and ls["previous_listed_at"] == "2000-01-04"
    assert ls["previous_source"]["kind"] == "source_first_bar"                          # the old provenance is kept
    assert src["yahoo"].role == "primary" and a.provider.code == "yahoo"
    again = register_twse_listings(s, df)
    assert (again["created"], again["updated"], again["unchanged"]) == (0, 0, 13)
    # the automatic Yahoo registration of the same listing afterwards changes nothing but its merge record
    a2, merged = register_asset(s, AssetCreate(symbol="2330.TW"), reg)
    assert merged and a2.id == a.id and a2.listed_at == date(1994, 9, 5)
    assert len(repo.asset_sources(s, a2)) == 2


def test_a_user_given_listing_date_is_kept_and_the_disagreement_reported(env):
    s, df = env
    s.add(Asset(symbol="2308.TW", name="x", asset_class="equity", currency="TWD", exchange="XTAI", calendar="XTAI",
                provider_id=s.scalar(select(ProviderRow.id).where(ProviderRow.code == "yahoo")),
                provider_symbol="2308.TW", listed_at=date(1990, 1, 2), metadata_={"listed_at_source": {"kind": "user"}}))
    s.flush()
    out = register_twse_listings(s, df)
    assert out["conflicts"] == [{"code": "2308", "why": "listed_at 1990-01-02 (given by the user) kept; the official "
                                                         "list says 1988-12-19"}]
    a, _ = sources(s, "2308.TW")
    assert a.listed_at == date(1990, 1, 2) and a.metadata_["listed_at_source"] == {"kind": "user"}


def test_a_code_already_registered_on_tpex_is_a_conflict_not_a_second_listing(env):
    s, df = env
    s.add(Asset(symbol="2330.TWO", name="x", asset_class="equity", currency="TWD", exchange="ROCO", calendar="XTAI",
                provider_id=s.scalar(select(ProviderRow.id).where(ProviderRow.code == "yahoo")),
                provider_symbol="2330.TWO", is_active=True))
    s.flush()
    out = register_twse_listings(s, df)
    assert out["created"] == 12 and out["conflicts"][0]["code"] == "2330" and "one instrument at a time" in \
        out["conflicts"][0]["why"]
    assert s.scalar(select(func.count()).select_from(Asset).where(Asset.symbol == "2330.TW")) == 0


def test_subset_by_codes_writes_a_partial_set_name(env):
    s, df = env
    out = register_twse_listings(s, df, codes=["2330", "2317"], set_code=TWSE_SET_CODE + "_PARTIAL")
    assert out["created"] == 2 and out["set_code"].endswith("_PARTIAL") and out["members"] == 2


# --- the forward archive ------------------------------------------------------------------------------------------

def make_provider(rows, last_modified="Wed, 14 Oct 2026 21:20:44 GMT"):
    return TWSEOpenAPIProvider(client_for(lambda r: json_response(rows, headers={"last-modified": last_modified})))


@pytest.fixture
def archive_env(env, tmp_path):
    s, df = env
    register_twse_listings(s, df)
    return s, tmp_path / "data"


def test_archive_stores_the_raw_file_and_one_raw_bar_per_listing_with_lineage(archive_env):
    s, data_dir = archive_env
    out = arch.archive_daily(s, make_provider(DAILY), data_dir, today=date(2026, 10, 15))
    assert out["trade_date"] == "2026-10-14" and out["file"]["status"] == "stored" and out["rows"] == 15
    root = arch.archive_dir(data_dir)
    raw = (root / "2026-10-14.json").read_bytes()
    manifest = json.loads((root / "2026-10-14.manifest.json").read_text("utf-8"))
    assert hashlib.sha256(raw).hexdigest() == manifest["sha256"] == out["file"]["sha256"]
    assert json.loads(raw) == DAILY                                                  # exactly as received
    assert manifest["last_modified"] == "Wed, 14 Oct 2026 21:20:44 GMT" and manifest["etag"]
    assert "Open Government Data License" in manifest["attribution"] and manifest["rows"] == 15
    db = out["database"]
    assert db["listings"] == 13 and db["written"] == 11 and db["already_archived"] == 0
    assert db["absent_from_file"] == ["1589", "4155"]                                # registered, not in the file
    assert db["no_bar"] == []
    a, src = sources(s, "2330.TW")
    bars = repo.load_source_bars(s, a.id, src["twse_openapi"].provider_id, "1d")
    assert len(bars) == 1 and bars["close"].iloc[0] == 2490.0 and bars["split_ratio"].iloc[0] == 1.0
    assert bars.index[0] == pd.Timestamp("2026-10-14", tz="UTC")
    ing = s.scalars(select(DataIngestion).where(DataIngestion.asset_id == a.id)).one()
    assert (ing.provider_code, ing.requested_start, ing.requested_end, ing.status, ing.rows) == (
        "twse_openapi", date(2026, 10, 14), date(2026, 10, 14), "success", 1)
    assert "secondary source" in ing.transformation and manifest["sha256"] in ing.transformation
    assert s.scalar(select(func.count()).select_from(SourceBar)) == 11


def test_archive_is_idempotent_by_trading_date(archive_env):
    s, data_dir = archive_env
    arch.archive_daily(s, make_provider(DAILY), data_dir, today=date(2026, 10, 15))
    again = arch.archive_daily(s, make_provider(DAILY), data_dir, today=date(2026, 10, 15))
    assert again["file"]["status"] == "unchanged"
    assert again["database"]["written"] == 0 and again["database"]["already_archived"] == 11
    assert s.scalar(select(func.count()).select_from(SourceBar)) == 11
    assert s.scalar(select(func.count()).select_from(DataIngestion)) == 11
    assert len(list(arch.archive_dir(data_dir).glob("*.json"))) == 2                 # file + manifest, nothing more


def test_a_different_file_for_the_same_date_is_a_revision_and_the_database_is_not_touched(archive_env):
    s, data_dir = archive_env
    arch.archive_daily(s, make_provider(DAILY), data_dir, today=date(2026, 10, 15))
    rows = [dict(r) for r in DAILY]
    next(r for r in rows if r["Code"] == "2330")["ClosingPrice"] = "2491.00"
    out = arch.archive_daily(s, make_provider(rows), data_dir, today=date(2026, 10, 15))
    assert out["file"]["status"] == "revision" and "database" not in out
    assert any(f["code"] == "tw_revision_detected" for f in out["findings"])
    assert (arch.archive_dir(data_dir) / "2026-10-14.json").read_bytes() == json.dumps(DAILY).encode("utf-8")
    a, src = sources(s, "2330.TW")
    assert repo.load_source_bars(s, a.id, src["twse_openapi"].provider_id, "1d")["close"].iloc[0] == 2490.0
    revs = [f for f in arch.archive_dir(data_dir).glob("2026-10-14.rev-*.json") if "manifest" not in f.name]
    assert len(revs) == 1 and json.loads(revs[0].read_bytes())[next(i for i, r in enumerate(rows)
                                                                    if r["Code"] == "2330")]["ClosingPrice"] == "2491.00"


def test_a_collapsed_or_backwards_file_is_refused_and_stores_nothing(archive_env):
    s, data_dir = archive_env
    arch.archive_daily(s, make_provider(DAILY), data_dir, today=date(2026, 10, 15))
    small = [{**r, "Date": "1151015"} for r in DAILY[:5]]                              # next day, 5 of 15 rows
    with pytest.raises(TwseIntegrityError, match="suspicious collapse"):
        arch.archive_daily(s, make_provider(small, "Thu, 15 Oct 2026 21:20:44 GMT"), data_dir, today=date(2026, 10, 16))
    full_next = [{**r, "Date": "1151015"} for r in DAILY]
    with pytest.raises(TwseIntegrityError, match="OLDER"):
        arch.archive_daily(s, make_provider(full_next, "Tue, 13 Oct 2026 21:20:44 GMT"), data_dir,
                           today=date(2026, 10, 16))
    older = [{**r, "Date": "1151013"} for r in DAILY]
    with pytest.raises(TwseIntegrityError, match="older than the last archived day"):
        arch.archive_daily(s, make_provider(older, "Thu, 15 Oct 2026 21:20:44 GMT"), data_dir, today=date(2026, 10, 16))
    assert not (arch.archive_dir(data_dir) / "2026-10-15.json").exists()
    assert s.scalar(select(func.count()).select_from(SourceBar)) == 11


def test_the_next_trading_day_adds_one_more_bar_and_a_file_that_did_not_advance_is_a_candidate_closure(archive_env):
    s, data_dir = archive_env
    arch.archive_daily(s, make_provider(DAILY), data_dir, today=date(2026, 10, 15))
    nxt = [{**r, "Date": "1151015"} for r in DAILY]
    out = arch.archive_daily(s, make_provider(nxt, "Thu, 15 Oct 2026 21:20:44 GMT"), data_dir, today=date(2026, 10, 16))
    assert out["database"]["written"] == 11 and s.scalar(select(func.count()).select_from(SourceBar)) == 22
    # the same file seen again on 2026-10-19 (Monday): the library had sessions on 10-16, so it flags a candidate closure
    stale = arch.archive_daily(s, make_provider(nxt, "Thu, 15 Oct 2026 21:20:44 GMT"), data_dir, today=date(2026, 10, 19))
    assert stale["file"]["status"] == "unchanged"
    assert "tw_file_did_not_advance" in [f["code"] for f in stale["findings"]]
    assert any("calendar is not changed" in f["message"] for f in stale["findings"])


def test_listing_without_a_complete_ohlc_gets_no_bar_never_a_zero(env, tmp_path):
    s, df = env
    register_twse_listings(s, parse_companies(COMPANIES), codes=["2330"], set_code=TWSE_SET_CODE + "_PARTIAL")
    rows = [dict(r) for r in DAILY]
    for r in rows:
        if r["Code"] == "2330":
            r["OpeningPrice"] = ""                                       # suspended / no OHLC that day
    out = arch.archive_daily(s, make_provider(rows), tmp_path / "d", today=date(2026, 10, 15))
    assert out["database"]["written"] == 0 and out["database"]["no_bar"] == ["2330"]
    assert s.scalar(select(func.count()).select_from(SourceBar)) == 0 and out["no_ohlc_findings"] == 3


def test_registration_requires_both_providers(db_session):
    with pytest.raises(ValidationError, match="must be registered"):
        register_twse_listings(db_session, parse_companies(COMPANIES))
