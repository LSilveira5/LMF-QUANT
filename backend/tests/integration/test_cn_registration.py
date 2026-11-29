"""B3.5.4 (decision 2026-10-11): mainland China equities registered with tencent (raw bars + own adjustment from Sina
events) and XSHG listings / membership from the official SSE lists. Fake providers with SYNTHETIC metadata for the
registration rules; the SSE rows are the trimmed live fixture (tests/fixtures/cn). No network."""

from datetime import date

import httpx
import pytest

from lmf_quant.api.schemas import AssetCreate
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import ProviderError, ValidationError
from lmf_quant.data.providers.base import AssetInfo, DataProvider, ProviderCapabilities
from lmf_quant.data.providers.cn_portal import PortalClient, SerialThrottle
from lmf_quant.data.providers.sse_reference import SSEReferenceProvider
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, UniverseMembership
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services.assets import CN_AUTO_HOW, cn_listing, register_asset
from lmf_quant.services.universes import SSE_SET_CODE, SSE_SUBSET_CODE, register_sse_listings
from tests.unit.test_cn_audit_regressions import mkprov
from tests.unit.test_cn_providers import fx

pytestmark = pytest.mark.integration


class _Fake(DataProvider):
    known: dict = {}
    fail = False

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_bars(self, *a):
        raise AssertionError("not used")

    def fetch_asset_info(self, s):
        if self.fail:
            raise ProviderError("tencent: HTTP 403 (refusal/block)")
        return self.known.get(s)


class FakeTencent(_Fake):
    code, name = "tencent", "Tencent (synthetic)"
    known = {"sh600000": AssetInfo("sh600000", "Synthetic SH bank", "CNY", "XSHG", "Asia/Shanghai",
                                   AssetClass.EQUITY, None),
             "sz000001": AssetInfo("sz000001", "Synthetic SZ bank", "CNY", "XSHE", "Asia/Shanghai",
                                   AssetClass.EQUITY, None)}


class FakeYahoo(_Fake):
    code, name = "yahoo", "Yahoo (synthetic)"
    known = {"600000.SS": AssetInfo("600000.SS", "Synthetic SH bank", "CNY", "XSHG", "Asia/Shanghai",
                                    AssetClass.EQUITY, None),
             "000001.SS": AssetInfo("000001.SS", "Synthetic SSE index", "CNY", "XSHG", "Asia/Shanghai",
                                    AssetClass.INDEX, None),
             "399001.SZ": AssetInfo("399001.SZ", "Synthetic SZSE index", "CNY", "XSHE", "Asia/Shanghai",
                                    AssetClass.INDEX, None)}


@pytest.fixture
def reg(db_session):
    db_session.add_all([ProviderRow(code="yahoo", name="y"), ProviderRow(code="tencent", name="t")])
    db_session.flush()
    return db_session, ProviderRegistry([FakeYahoo(), FakeTencent()])


def test_cn_listing_spellings_and_index_codes():
    assert cn_listing("600000.SS") == cn_listing("SH600000") == cn_listing("600000:XSHG") == ("600000", "XSHG")
    assert cn_listing("600000", "XSHG") == ("600000", "XSHG") and cn_listing("600000") is None   # venue required
    assert cn_listing("000001.SZ") == ("000001", "XSHE")                    # Ping An Bank (equity)
    assert cn_listing("000001.SS") is None and cn_listing("000001", "XSHG") is None   # SSE Composite: an index
    assert cn_listing("600000.SS", "XSHE") is None                          # venue conflict: never guessed


def test_auto_mode_registers_a_mainland_equity_with_tencent_under_code_and_mic(reg):
    s, r = reg
    a, merged = register_asset(s, AssetCreate(symbol="600000.SS"), r)
    assert not merged and (a.symbol, a.exchange, a.calendar, a.provider.code, a.provider_symbol) == (
        "600000", "XSHG", "XSHG", "tencent", "sh600000")
    assert a.metadata_["provider_choice"]["how"] == CN_AUTO_HOW and "price_basis" not in a.metadata_
    assert repo.resolve_symbol(s, "600000:XSHG")[0].id == a.id
    # Yahoo added explicitly afterwards: SAME listing (cross-check source), the primary is kept
    b, merged = register_asset(s, AssetCreate(symbol="600000.SS", provider="yahoo"), r)
    roles = {src.provider.code: src.role for src in repo.asset_sources(s, b)}
    assert merged and b.id == a.id and roles == {"tencent": "primary", "yahoo": "secondary"}


def test_a_legacy_yahoo_listing_is_reused_and_its_primary_never_switched(reg):
    s, r = reg
    y, _ = register_asset(s, AssetCreate(symbol="600000.SS", provider="yahoo"), r)
    t, merged = register_asset(s, AssetCreate(symbol="600000:XSHG"), r)
    s.refresh(y)
    assert merged and t.id == y.id and y.provider.code == "yahoo"          # H3: automatic mode never switches
    assert {src.provider.code for src in repo.asset_sources(s, y)} == {"yahoo", "tencent"}
    assert s.query(Asset).filter(Asset.exchange == "XSHG").count() == 1


def test_index_and_stock_homonyms_stay_apart(reg):
    s, r = reg
    idx, _ = register_asset(s, AssetCreate(symbol="000001.SS"), r)          # index: Yahoo as before
    stock, _ = register_asset(s, AssetCreate(symbol="000001.SZ"), r)        # Ping An: tencent
    assert (idx.symbol, idx.provider.code) == ("000001.SS", "yahoo")
    assert (stock.symbol, stock.exchange, stock.provider.code) == ("000001", "XSHE", "tencent")
    assert idx.id != stock.id


def test_tencent_unreachable_falls_back_to_yahoo_and_says_so(reg, monkeypatch):
    s, r = reg
    monkeypatch.setattr(FakeTencent, "fail", True)
    a, _ = register_asset(s, AssetCreate(symbol="600000:XSHG"), r)
    assert (a.symbol, a.provider.code, a.provider_symbol) == ("600000", "yahoo", "600000.SS")
    assert "tencent could not be reached" in a.metadata_["provider_choice"]["note"]


# --- SSE official lists -------------------------------------------------------------------------------------------

def _reference():
    def handler(request):
        body = fx("sse_delisted_trimmed.json") if "COMPANY_STATUS=3" in str(request.url) else fx(
            "sse_listed_trimmed.json")
        return httpx.Response(200, content=body)
    th = SerialThrottle(0.0)
    return SSEReferenceProvider(client=PortalClient("sse_reference", throttle=th,
                                                    transport=httpx.MockTransport(handler))).fetch_all()


def test_sse_lists_create_point_in_time_listings_and_a_membership_set(reg):
    s, r = reg
    existing, _ = register_asset(s, AssetCreate(symbol="600000.SS", provider="yahoo"), r)
    out = register_sse_listings(s, _reference())
    assert out["created"] == 6 and out["reused"] == 1 and out["delisted_members"] == 5
    wg = repo.resolve_symbol(s, "600005:XSHG", as_of=date(2016, 1, 4))[0]
    assert (wg.listed_at, wg.delisted_at, wg.is_active, wg.provider.code) == (
        date(1999, 8, 3), date(2017, 2, 14), False, "tencent")
    assert wg.metadata_["sse_reference"]["lineage"]["pages"][0]["sha256"]
    b = repo.resolve_symbol(s, "900952:XSHG", as_of=date(2020, 1, 2))[0]
    assert b.currency == "USD" and b.metadata_["sse_reference"]["share_class"] == "B"
    # the legacy Yahoo listing was reused: tencent added as SECONDARY, listing date filled (was unset)
    s.refresh(existing)
    assert existing.provider.code == "yahoo" and existing.listed_at == date(1999, 11, 10)
    rows = {m.asset_id: m for m in s.query(UniverseMembership).filter(UniverseMembership.set_code == SSE_SET_CODE)}
    assert (rows[wg.id].start_date, rows[wg.id].end_date) == (date(1999, 8, 3), date(2017, 2, 14))
    assert rows[existing.id].end_date is None


def test_sse_registration_never_attaches_to_one_of_several_homonyms(reg):
    s, r = reg
    for sym in ("600005", "600005.SS"):
        s.add(Asset(symbol=sym, name="dup", asset_class="equity", currency="CNY", exchange="XSHG",
                    timezone="Asia/Shanghai"))
    s.flush()
    with pytest.raises(ValidationError, match="several XSHG listings"):
        register_sse_listings(s, _reference())
    assert s.query(UniverseMembership).count() == 0


# --- audit 2026-10-11 regressions -----------------------------------------------------------------------------------

def test_m1_szse_index_code_stays_with_yahoo_as_before(reg):
    s, r = reg
    assert cn_listing("399001.SZ") is None and cn_listing("399300", "XSHE") is None
    a, _ = register_asset(s, AssetCreate(symbol="399001.SZ"), r)
    assert (a.symbol, a.provider.code, a.exchange) == ("399001.SZ", "yahoo", "XSHE")


def test_m2_a_code_subset_never_replaces_the_official_set(reg):
    s, _ = reg
    ref = _reference()
    register_sse_listings(s, ref)
    full = s.query(UniverseMembership).filter(UniverseMembership.set_code == SSE_SET_CODE).count()
    out = register_sse_listings(s, ref, codes=["600000"])
    assert out["set_code"] == SSE_SUBSET_CODE
    assert s.query(UniverseMembership).filter(UniverseMembership.set_code == SSE_SET_CODE).count() == full > 1
    assert s.query(UniverseMembership).filter(UniverseMembership.set_code == SSE_SUBSET_CODE).count() == 1
    with pytest.raises(ValidationError, match="only from the COMPLETE official lists"):
        register_sse_listings(s, ref, codes=["600000"], set_code=SSE_SET_CODE)
    partial = ref.copy()
    partial.attrs = {"provider_lineage": {"lists": [ref.attrs["provider_lineage"]["lists"][1]]}}   # delisted only
    with pytest.raises(ValidationError, match="only from the COMPLETE official lists"):
        register_sse_listings(s, partial)


def test_l9_a_reused_listing_gets_the_official_delisting(reg):
    s, _ = reg
    old = Asset(symbol="600005.SS", name="legacy", asset_class="equity", currency="CNY", exchange="XSHG",
                timezone="Asia/Shanghai", is_active=True)
    s.add(old)
    s.flush()
    register_sse_listings(s, _reference())
    s.refresh(old)
    assert (old.listed_at, old.delisted_at, old.is_active) == (date(1999, 8, 3), date(2017, 2, 14), False)


# --- C1b: incremental downloads never mix two adjustment bases ------------------------------------------------------

def _tencent_listing(s):
    from lmf_quant.database.models import AssetSource

    row = ProviderRow(code="tencent", name="t")
    s.add(row)
    s.flush()
    a = Asset(symbol="600000", name="x", asset_class="equity", currency="CNY", exchange="XSHG",
              timezone="Asia/Shanghai", provider_id=row.id, provider_symbol="sh600000", calendar="XSHG")
    s.add(a)
    s.flush()
    s.add(AssetSource(asset_id=a.id, provider_id=row.id, provider_symbol="sh600000", role="primary",
                      price_basis="provider", metadata_={}))
    s.flush()
    return a


def test_c1b_incremental_update_with_an_event_refreshes_the_stored_history(db_session):
    from lmf_quant.data.service import MarketDataService

    s = db_session
    a = _tencent_listing(s)
    prov = mkprov(date(2016, 6, 22))
    reg_ = ProviderRegistry([prov])
    MarketDataService(s, reg_, today=date(2016, 6, 23)).ensure_bars(a, Frequency.D1, date(2016, 6, 20),
                                                                    date(2016, 6, 22))
    prov._today = date(2016, 6, 25)
    svc = MarketDataService(s, reg_, today=date(2016, 6, 25))
    summ = svc.ensure_bars(a, Frequency.D1, date(2016, 6, 20), date(2016, 6, 24))
    bars = svc.load_bars(a, Frequency.D1, date(2016, 6, 20), date(2016, 6, 24))
    one_shot = prov.fetch_bars("sh600000", Frequency.D1, date(2016, 6, 20), date(2016, 6, 24))
    assert summ.full_refresh
    assert bars["split_ratio"].iloc[3] == pytest.approx(1.1) and bars["dividends"].iloc[3] == pytest.approx(0.515 / 1.1)
    assert bars["close"].to_numpy() == pytest.approx(one_shot["close"].to_numpy())     # ONE basis
    r = bars["close"].iloc[3] / bars["close"].iloc[2] - 1
    assert r > -0.11                                                                  # no false -12% jump
    hist = a.metadata_["cn_adjustment"]
    assert len(hist) == 1 and hist[0]["factor_check"]["within_tolerance"] is True


def test_c1_daily_updates_end_in_the_same_series_as_one_download(db_session):
    """Paper-trading style: one ensure_bars per day (today = the next day)."""
    from lmf_quant.data.service import MarketDataService

    s = db_session
    a = _tencent_listing(s)
    prov = mkprov(date(2016, 6, 21))
    reg_ = ProviderRegistry([prov])
    for d in (21, 22, 23, 24):
        prov._today = date(2016, 6, d)
        MarketDataService(s, reg_, today=date(2016, 6, d + 1)).ensure_bars(a, Frequency.D1, date(2016, 6, 20),
                                                                           date(2016, 6, d))
    svc = MarketDataService(s, reg_, today=date(2016, 6, 25))
    bars = svc.load_bars(a, Frequency.D1, date(2016, 6, 20), date(2016, 6, 24))
    prov._today = date(2016, 6, 24)
    one_shot = prov.fetch_bars("sh600000", Frequency.D1, date(2016, 6, 20), date(2016, 6, 24))
    assert len(bars) == 5
    assert bars["close"].to_numpy() == pytest.approx(one_shot["close"].to_numpy())
    assert bars["split_ratio"].tolist() == pytest.approx(one_shot["split_ratio"].tolist())


# --- M3: one queue across processes (Postgres advisory lock) --------------------------------------------------------

def test_m3_advisory_lock_is_held_during_and_after_a_request(db_engine):
    from sqlalchemy import text

    from lmf_quant.data.providers.cn_portal import CN_LOCK_KEY, PgAdvisoryThrottle

    probes = []

    def probe_sleep(_):
        with db_engine.connect() as c:                  # "another process" while the lock should be held
            probes.append(c.scalar(text("SELECT pg_try_advisory_lock(:k)"), {"k": CN_LOCK_KEY}))
            if probes[-1]:
                c.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": CN_LOCK_KEY})

    t = PgAdvisoryThrottle(4.0, engine_factory=lambda: db_engine, sleep=probe_sleep)
    with t:
        probe_sleep(0)                                  # during the request
    assert probes == [False, False]                     # during, and during the 4 s held after it
    with db_engine.connect() as c:                      # released afterwards
        assert c.scalar(text("SELECT pg_try_advisory_lock(:k)"), {"k": CN_LOCK_KEY})
        c.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": CN_LOCK_KEY})


def test_m3_without_a_database_the_local_lock_is_used_and_said():
    from lmf_quant.data.providers.cn_portal import PgAdvisoryThrottle

    def no_db():
        raise RuntimeError("database not configured")
    t = PgAdvisoryThrottle(4.0, engine_factory=no_db, sleep=lambda _: None)
    with t:
        pass
    assert t.fallback_logged
