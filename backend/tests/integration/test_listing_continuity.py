"""VM-1 / MIC-1: listing end semantics and venue MIC history.

1. genuine termination: the configured delisting value applies (zero stays zero);
2. venue migration (same security, new listing): never valued at zero, never stitched, replayed from the snapshot;
3. unrecorded / malformed end: no migration is inferred (not even from a shared security_id);
4. MIC change of the same venue: the listing continues; each MIC resolves only while it was valid (inclusive);
5. ticker unchanged + MIC change; 6. ticker change + MIC change: deterministic, one listing, one security;
D1. ISIN / FIGI / PROVIDER_SYMBOL / TICKER lookups with a MIC use the MIC valid on the date (never the current one);
FIGI-1. a FIGI resolves only while its row is valid AND its listing is alive [listed_at, delisted_at].

Tickers, ISINs and prices are SYNTHETIC."""

from __future__ import annotations

from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select as sa_select

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import IdentifierType, InstrumentType
from lmf_quant.core.errors import AmbiguousSymbolError, DataUnavailableError, NotFoundError, ValidationError
from lmf_quant.data import calendars
from lmf_quant.data.calendars import resolve_calendar
from lmf_quant.data.identity import DATA_NOT_AVAILABLE, identity_as_of, listing_end, listing_identity
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.data.snapshots import RecordingMarketData, SnapshotData, SnapshotMarketData, write_snapshot
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, AssetIdentifier, Backtest, DataProvider, Experiment, Security
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.services import experiments as svc
from lmf_quant.services import instruments as ins

pytestmark = pytest.mark.integration
SRC = "test fixture (synthetic)"
TODAY = date(2026, 9, 1)
MOVE = date(2020, 1, 2)             # first session on XNAS; 2019-12-31 is the last XNYS session (2020-01-01 holiday)


def _bars(start: str, end: str, seed: int) -> pd.DataFrame:
    days = pd.bdate_range(start, end, tz="UTC")
    rng = np.random.default_rng(seed)
    c = 50 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, len(days))))
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "adj_close": np.nan,
                         "volume": 1e5, "dividends": 0.0, "split_ratio": 1.0}, index=days)


@pytest.fixture
def world(db_session, tmp_path, monkeypatch):
    monkeypatch.setattr(svc, "snapshots_root", lambda: tmp_path)
    s = db_session
    prov = DataProvider(code="csv", name="CSV import")
    s.add(prov)
    s.flush()

    def listing(ticker, venue, ccy, isin, listed, delisted=None, security=None):
        sec = security or (ins.ensure_security(s, isin=isin, name=f"{ticker} Co (synthetic)", source=SRC)
                           if isin else None)
        return ins.create_listing(s, ticker=ticker, venue=venue, currency=ccy, instrument_type=InstrumentType.STOCK,
                                  instrument_type_source=SRC, security=sec, listed_at=listed, delisted_at=delisted,
                                  provider_id=prov.id, provider_symbol=f"{ticker}.{venue}")

    def bars(a, start, end, seed):
        repo.upsert_bars(s, a.id, "1d", prov.id, _bars(start, end, seed))

    # an always-listed second asset keeps the backtest index running after the first one ends
    span = listing("SPAN", "XNYS", "USD", "USSPAN000001", date(2015, 1, 2))
    bars(span, "2015-01-02", "2020-06-30", 9)
    s.flush()
    return SimpleNamespace(s=s, root=tmp_path, prov=prov, listing=listing, bars=bars, span=span)


def cfg(assets, start, end, **extra) -> BacktestConfig:
    return BacktestConfig.model_validate({
        "assets": assets, "strategy": "BUY_AND_HOLD", "parameters": {}, "start_date": start, "end_date": end,
        "initial_capital": 100000, "commission": 0.0, "slippage": 0.0, "currency": "USD", "risk_free": 0.0,
        "fractional_shares": True, **extra})


def runner(s) -> BacktestRunner:
    return BacktestRunner(s, MarketDataService(s, ProviderRegistry([]), today=TODAY))


def _old_listing(w, ticker="MOVE"):
    old = w.listing(ticker, "XNYS", "USD", f"US{ticker:<4.4}00000{len(ticker)}".replace(" ", "X")[:12],
                    date(2015, 1, 2))
    w.bars(old, "2015-01-02", "2019-12-31", 1)
    return old


def _redemption(out, symbol):
    ev = out.engine.events
    return ev[(ev["type"] == "redemption") & (ev["symbol"] == symbol)].iloc[0]


# --- 1. genuine termination ----------------------------------------------------------------------------------

def test_genuine_termination_keeps_the_configured_delisting_value(world):
    w = world
    old = _old_listing(w, "TERM")
    ins.end_listing(w.s, old, last_session=date(2019, 12, 31), source="exchange notice (synthetic)")
    assert listing_end(old)["reason"] == "termination" and old.delisted_at == date(2019, 12, 31)
    out = runner(w.s).run(cfg(["TERM", "SPAN"], "2019-01-02", "2020-06-30", delisting_value="zero"), persist=True)
    assert _redemption(out, "TERM")["amount"] == pytest.approx(0.0)
    assert out.backtest.data_snapshot["redemptions"]["TERM"]["value"] == "zero"
    assert "end_reason" not in out.backtest.data_snapshot["redemptions"]["TERM"]        # generic rule, unchanged
    assert any(x["code"] == "delisted" for x in out.warnings)
    with pytest.raises(ValidationError, match="already closed"):
        ins.end_listing(w.s, old, last_session=date(2019, 12, 31), source=SRC)


# --- 2. venue migration ----------------------------------------------------------------------------------------

def test_venue_migration_is_never_an_economic_zero_and_is_not_stitched(world):
    w = world
    s = w.s
    old = _old_listing(w)
    new = ins.move_listing(s, old, venue="XNAS", currency="USD", effective=MOVE, source="exchange notice (synthetic)")
    w.bars(new, "2020-01-02", "2020-06-30", 2)
    s.flush()
    assert old.security_id == new.security_id and old.id != new.id
    assert (old.exchange, old.delisted_at, old.is_active) == ("XNYS", date(2019, 12, 31), False)
    assert (new.exchange, new.listed_at, new.is_active) == ("XNAS", MOVE, True)
    end = listing_end(old)
    assert end["reason"] == "venue_migration" and end["successor_listing_id"] == new.id
    assert new.metadata_["listing_start"]["predecessor_listing_id"] == old.id
    # identity: each listing in its own period; a window across the move is ambiguous (never stitched)
    assert repo.resolve_symbol(s, "MOVE", as_of=date(2019, 12, 31))[0].id == old.id
    assert repo.resolve_symbol(s, "MOVE", as_of=MOVE)[0].id == new.id
    with pytest.raises(AmbiguousSymbolError):
        repo.resolve_symbol(s, "MOVE", period=(date(2019, 6, 3), date(2020, 6, 30)))
    # backtest on the old listing with delisting_value="zero": closed at the last price, not zero
    out = runner(s).run(cfg(["MOVE:XNYS", "SPAN"], "2019-01-02", "2020-06-30", delisting_value="zero"), persist=True)
    red = _redemption(out, "MOVE:XNYS")
    held = out.engine.quantities["MOVE:XNYS"].loc[:red["ts"]].iloc[-2]
    last_close = _bars("2015-01-02", "2019-12-31", 1)["close"].iloc[-1]
    assert held > 0 and red["amount"] == pytest.approx(held * last_close)
    info = out.backtest.data_snapshot["redemptions"]["MOVE:XNYS"]
    assert info == {"delisted": "2019-12-31", "bar": red["ts"].isoformat(), "value": "last_price",
                    "end_reason": "venue_migration", "successor_listing_id": new.id}
    codes = [x["code"] for x in out.warnings if "MOVE" in x["message"]]
    assert "listing_moved" in codes and "delisted" not in codes
    # no successor prices leak into the old listing's series
    assert out.engine.quantities["MOVE:XNYS"].loc[pd.Timestamp(MOVE, tz="UTC"):].eq(0).all()
    with pytest.raises(ValidationError, match="already closed"):
        ins.move_listing(s, old, venue="ARCX", currency="USD", effective=date(2021, 1, 4), source=SRC)


def test_venue_migration_replays_from_the_snapshot_after_the_live_record_changes(world):
    w = world
    s = w.s
    old = _old_listing(w)
    new = ins.move_listing(s, old, venue="XNAS", currency="USD", effective=MOVE, source="exchange notice (synthetic)")
    w.bars(new, "2020-01-02", "2020-06-30", 2)
    s.flush()
    spec = ResearchSpec.model_validate({"config": cfg(["MOVE:XNYS", "SPAN"], "2019-01-02", "2020-06-30",
                                                      delisting_value="zero").model_dump(mode="json"),
                                        "study": {"type": "backtest"}})
    orig = svc.create(s, spec, "moved listing")
    svc.submit(s, orig)
    svc.run(s, orig.id, workers=1)
    s.refresh(orig)
    assert orig.status == "succeeded", orig.error
    # the live record is lost afterwards: the snapshot still carries the end reason of the run
    old.metadata_ = {k: v for k, v in old.metadata_.items() if k != "listing_end"}
    s.flush()
    rep = s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id)
    svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    assert rep.status == "succeeded", rep.error
    assert rep.reproduction["exact"] and rep.results == orig.results
    red = s.get(Backtest, rep.backtest_id).data_snapshot["redemptions"]["MOVE:XNYS"]
    assert red["end_reason"] == "venue_migration" and red["successor_listing_id"] == new.id


# --- 3. unrecorded / malformed end: nothing is inferred -----------------------------------------------------------

def test_unrecorded_end_is_never_inferred_as_a_migration(world):
    w = world
    s = w.s
    old = _old_listing(w)
    old.delisted_at, old.is_active = date(2019, 12, 31), False              # closed without a reason (PATCH)
    sec = s.get(Security, old.security_id)
    other = w.listing("MOVE", "XNAS", "USD", None, MOVE, security=sec)      # same security, same ticker, next day
    w.bars(other, "2020-01-02", "2020-06-30", 2)
    s.flush()
    assert listing_end(old) is None
    out = runner(s).run(cfg(["MOVE:XNYS", "SPAN"], "2019-01-02", "2020-06-30", delisting_value="zero"), persist=False)
    assert _redemption(out, "MOVE:XNYS")["amount"] == pytest.approx(0.0)  # configured rule, no continuity inferred
    codes = [x["code"] for x in out.warnings if "MOVE" in x["message"]]
    assert "delisted" in codes and "listing_moved" not in codes


def test_malformed_migration_record_fails_explicitly(world):
    w = world
    s = w.s
    old = _old_listing(w)
    old.delisted_at, old.is_active = date(2019, 12, 31), False
    old.metadata_ = {"listing_end": {"reason": "venue_migration", "security_id": old.security_id}}   # no successor
    s.flush()
    with pytest.raises(ValidationError, match="without a successor"):
        listing_end(old)
    with pytest.raises(ValidationError, match="without a successor"):
        runner(s).run(cfg(["MOVE:XNYS", "SPAN"], "2019-01-02", "2020-06-30", delisting_value="zero"), persist=False)


def test_migration_needs_an_authoritative_security_link(world):
    w = world
    loose = w.listing("LOOS", "XNYS", "USD", None, date(2015, 1, 2))     # no security: continuity unknown
    with pytest.raises(ValidationError, match="not linked to a security"):
        ins.move_listing(w.s, loose, venue="XNAS", currency="USD", effective=MOVE, source=SRC)
    assert loose.is_active and loose.delisted_at is None


# --- 4/5/6. MIC change of the same venue ---------------------------------------------------------------------------

MIC_DAY = date(2020, 12, 7)        # SIX: last XVTX session 2020-12-04, XSWX from 2020-12-07


def test_mic_change_keeps_the_listing_and_resolves_each_mic_in_its_validity(world):
    w = world
    s = w.s
    lst = w.listing("NESX", "XVTX", "CHF", "CHNESX000001", date(2015, 1, 5))
    assert lst.calendar == "XSWX"
    lid, sid, securities = lst.id, lst.security_id, s.query(Security).count()
    ins.change_mic(s, lst, "XSWX", MIC_DAY, source="SIX Swiss Exchange message no. 37/2020")
    assert (lst.id, lst.security_id, lst.exchange, lst.is_active) == (lid, sid, "XSWX", True)
    assert s.query(Security).count() == securities                          # no accidental security split
    # 4. old MIC through the day before (inclusive validity), new MIC from the effective date
    for day, mic in [(date(2020, 12, 4), "XVTX"), (date(2020, 12, 6), "XVTX"), (MIC_DAY, "XSWX")]:
        assert repo.resolve_symbol(s, f"NESX:{mic}", as_of=day)[0].id == lid
    with pytest.raises(DataUnavailableError):
        repo.resolve_symbol(s, "NESX:XVTX", as_of=MIC_DAY)
    with pytest.raises(DataUnavailableError):
        repo.resolve_symbol(s, "NESX:XSWX", as_of=date(2020, 12, 4))
    assert repo.resolve_identifier(s, "TICKER", "NESX", date(2019, 6, 3), mic="XVTX")["listing_id"] == lid
    with pytest.raises(NotFoundError):
        repo.resolve_identifier(s, "TICKER", "NESX", date(2019, 6, 3), mic="XSWX")
    # 5. the ticker did not change: the bare ticker is one listing before, after and across the change
    for per in [(date(2019, 1, 3), date(2019, 12, 30)), (date(2020, 6, 1), date(2021, 6, 30))]:
        assert repo.resolve_symbol(s, "NESX", period=per)[0].id == lid
    # point in time from the recorded manifest (pure): the MIC of the day, never the current one
    ident = listing_identity(s, lid)
    assert identity_as_of(ident, date(2020, 12, 4))["mic"]["value"] == "XVTX"
    assert identity_as_of(ident, MIC_DAY)["mic"]["value"] == "XSWX"
    assert identity_as_of(ident, date(2010, 1, 4))["mic"]["value"] is None             # before the listing


def test_ticker_change_and_mic_change_stay_one_listing(world):
    w = world
    s = w.s
    lst = w.listing("ABBX", "XVTX", "CHF", "CHABBX000001", date(2015, 1, 5))
    ins.change_ticker(s, lst, "ABBY", date(2019, 6, 3), source=SRC)
    ins.change_mic(s, lst, "XSWX", MIC_DAY, source="SIX Swiss Exchange message no. 37/2020")
    for key, day in [("ABBX:XVTX", date(2019, 1, 3)), ("ABBY:XVTX", date(2020, 1, 3)),
                     ("ABBY:XSWX", date(2021, 1, 4)), ("ABBX", date(2019, 1, 3)), ("ABBY", date(2021, 1, 4))]:
        for _ in range(3):                                                             # deterministic
            assert repo.resolve_symbol(s, key, as_of=day)[0].id == lst.id
    for key, day in [("ABBY:XVTX", date(2021, 1, 4)), ("ABBX", date(2021, 1, 4))]:
        with pytest.raises(DataUnavailableError):
            repo.resolve_symbol(s, key, as_of=day)
    with pytest.raises(ValidationError, match="not registered"):     # ABBX ended before XSWX existed: never a pair
        repo.resolve_symbol(s, "ABBX:XSWX", as_of=date(2021, 1, 4))
    pit = identity_as_of(listing_identity(s, lst.id), date(2020, 1, 3))
    assert (pit["ticker"]["value"], pit["mic"]["value"]) == ("ABBY", "XVTX")


def test_mic_change_is_refused_for_a_different_venue_and_outside_change_mic(world):
    w = world
    s = w.s
    lst = w.listing("REFU", "XNYS", "USD", "USREFU000001", date(2015, 1, 2))
    with pytest.raises(ValidationError, match="not a MIC change of the same venue"):
        ins.change_mic(s, lst, "XLON", MIC_DAY, source=SRC)                 # another venue: a migration
    with pytest.raises(ValidationError, match="change_mic"):
        ins.add_identifier(s, lst, IdentifierType.MIC, "XNAS", source=SRC)
    assert lst.exchange == "XNYS"


def test_mic_history_resolutions_replay_from_the_snapshot(world):
    w = world
    s = w.s
    lst = w.listing("NESX", "XVTX", "CHF", "CHNESX000001", date(2015, 1, 5))
    ins.change_mic(s, lst, "XSWX", MIC_DAY, source="SIX Swiss Exchange message no. 37/2020")
    s.flush()
    rec = RecordingMarketData(s, ProviderRegistry([]), today=TODAY)
    p19, p21 = (date(2019, 1, 3), date(2019, 12, 30)), (date(2021, 1, 4), date(2021, 12, 30))
    assert rec.resolve_asset("NESX:XVTX", period=p19)[0].id == lst.id
    with pytest.raises(DataUnavailableError) as live:
        rec.resolve_asset("NESX:XVTX", period=p21)
    sid, manifest, _ = write_snapshot(rec.recording, w.root)
    # the live record changes afterwards; the replay never re-resolves
    ins.change_ticker(s, lst, "NEWT", date(2022, 1, 3), source=SRC)
    replay = SnapshotMarketData(SnapshotData(w.root, sid))
    assert replay.resolve_asset("NESX:XVTX", period=p19)[0].id == lst.id
    with pytest.raises(DataUnavailableError) as rep:
        replay.resolve_asset("NESX:XVTX", period=p21)
    assert str(rep.value) == str(live.value)


# --- D1: every dated identifier lookup uses the MIC valid on the date, never the current one ----------------------

BEFORE, LAST_OLD, AFTER = date(2020, 12, 4), date(2020, 12, 6), MIC_DAY      # XVTX through 12-06 (effective - 1)
FIGI = "BBG000NESX01"


@pytest.fixture
def moved_mic(world):
    """NESX listed on XVTX (2015), FIGI and primary provider symbol recorded, MIC changed to XSWX on 2020-12-07."""
    w = world
    lst = w.listing("NESX", "XVTX", "CHF", "CHNESX000001", date(2015, 1, 5))
    ins.add_identifier(w.s, lst, IdentifierType.FIGI, FIGI, source=SRC)
    ins.change_mic(w.s, lst, "XSWX", MIC_DAY, source="SIX Swiss Exchange message no. 37/2020")
    w.s.flush()
    return SimpleNamespace(w=w, s=w.s, lst=lst, sym=lst.provider_symbol)


def _rid(s, kind, value, day, mic, **kw):
    return repo.resolve_identifier(s, kind, value, day, mic=mic, **kw)


@pytest.mark.parametrize("kind", ["ISIN", "FIGI", "PROVIDER_SYMBOL", "TICKER"])
@pytest.mark.parametrize("day, mic, hit", [
    (BEFORE, "XVTX", True), (LAST_OLD, "XVTX", True), (AFTER, "XVTX", False),      # old MIC, inclusive end
    (BEFORE, "XSWX", False), (LAST_OLD, "XSWX", False), (AFTER, "XSWX", True),     # new MIC from the effective day
    (date(2019, 6, 3), "xswx", False), (date(2019, 6, 3), "xvtx", True),           # lower-case mic, no current leak
])
def test_every_identifier_path_resolves_the_mic_valid_on_the_date(moved_mic, kind, day, mic, hit):
    m = moved_mic
    value = {"ISIN": "CHNESX000001", "FIGI": FIGI, "PROVIDER_SYMBOL": m.sym, "TICKER": "NESX"}[kind]
    extra = {"provider": "csv"} if kind == "PROVIDER_SYMBOL" else {}
    if hit:
        res = _rid(m.s, kind, value, day, mic, require_listing=True, **extra)
        assert res["listing_id"] == m.lst.id and res["security_id"] == m.lst.security_id
    elif kind == "ISIN":       # the SECURITY still resolves (MIC never filters an ISIN); no listing on that MIC then
        res = _rid(m.s, kind, value, day, mic)
        assert res["security_id"] == m.lst.security_id and res["listing_candidates"] == [] and res["listing_id"] is None
        with pytest.raises(NotFoundError, match="no listing active"):
            _rid(m.s, kind, value, day, mic, require_listing=True)
    else:
        with pytest.raises(NotFoundError):
            _rid(m.s, kind, value, day, mic, **extra)


def test_identifier_lookups_without_mic_ignore_the_venue(moved_mic):
    m = moved_mic
    for day in (BEFORE, AFTER):
        for kind, value, extra in [("ISIN", "CHNESX000001", {}), ("FIGI", FIGI, {}),
                                   ("PROVIDER_SYMBOL", m.sym, {"provider": "csv"}), ("TICKER", "NESX", {})]:
            assert repo.resolve_identifier(m.s, kind, value, day, **extra)["listing_id"] == m.lst.id


def test_isin_on_simultaneous_listings_needs_the_historical_mic(moved_mic):
    """Same security on XETR too: without a MIC the ISIN names the security and lists both listings (never a pick);
    the MIC of the day selects one - the OLD Swiss MIC before the change, the new one after."""
    m = moved_mic
    sec = m.s.get(Security, m.lst.security_id)
    xetr = m.w.listing("NESX", "XETR", "EUR", None, date(2016, 1, 4), security=sec)
    m.s.flush()
    res = repo.resolve_identifier(m.s, "ISIN", "CHNESX000001", BEFORE)
    assert res["listing_id"] is None and sorted(res["listing_candidates"]) == sorted([m.lst.id, xetr.id])
    with pytest.raises(AmbiguousSymbolError, match="give the venue"):
        repo.resolve_identifier(m.s, "ISIN", "CHNESX000001", BEFORE, require_listing=True)
    assert _rid(m.s, "ISIN", "CHNESX000001", BEFORE, "XETR")["listing_id"] == xetr.id
    assert _rid(m.s, "ISIN", "CHNESX000001", BEFORE, "XVTX")["listing_id"] == m.lst.id
    assert _rid(m.s, "ISIN", "CHNESX000001", AFTER, "XSWX")["listing_id"] == m.lst.id
    assert _rid(m.s, "ISIN", "CHNESX000001", AFTER, "XVTX")["listing_candidates"] == []


def test_figi_and_provider_symbol_ambiguity_stays_explicit(moved_mic):
    m = moved_mic
    sec = m.s.get(Security, m.lst.security_id)
    twin = ins.create_listing(m.s, ticker="NESY", venue="XSWX", currency="CHF", instrument_type=InstrumentType.STOCK,
                              instrument_type_source=SRC, security=sec, listed_at=date(2016, 1, 4),
                              provider_id=m.w.prov.id, provider_symbol=m.sym)
    ins.add_identifier(m.s, twin, IdentifierType.FIGI, FIGI, source=SRC)
    m.s.flush()
    for kind, extra in [("FIGI", {}), ("PROVIDER_SYMBOL", {"provider": "csv"})]:
        value = FIGI if kind == "FIGI" else m.sym
        with pytest.raises(AmbiguousSymbolError):                       # both on XSWX after the change
            _rid(m.s, kind, value, AFTER, "XSWX", **extra)
        assert _rid(m.s, kind, value, BEFORE, "XVTX", **extra)["listing_id"] == m.lst.id   # the old MIC splits them
        assert _rid(m.s, kind, value, BEFORE, "XSWX", **extra)["listing_id"] == twin.id


def test_provider_symbol_reuse_resolves_by_period(world):
    w = world
    s = w.s

    def line(ticker, isin, listed, delisted=None):
        sec = ins.ensure_security(s, isin=isin, name=f"{ticker} (synthetic)", source=SRC)
        return ins.create_listing(s, ticker=ticker, venue="XNYS", currency="USD", instrument_type=InstrumentType.STOCK,
                                  instrument_type_source=SRC, security=sec, listed_at=listed, delisted_at=delisted,
                                  provider_id=w.prov.id, provider_symbol="REUSED")

    old = line("OLDR", "USOLDR000001", date(2010, 1, 4), date(2014, 12, 31))
    new = line("NEWR", "USNEWR000001", date(2016, 1, 4))
    s.flush()
    for day, mic, expected in [(date(2014, 12, 31), "XNYS", old.id), (date(2016, 1, 4), "XNYS", new.id),
                               (date(2012, 6, 1), None, old.id)]:
        assert _rid(s, "PROVIDER_SYMBOL", "REUSED", day, mic, provider="csv")["listing_id"] == expected
    with pytest.raises(NotFoundError):                                   # gap between the two carriers
        _rid(s, "PROVIDER_SYMBOL", "REUSED", date(2015, 6, 1), "XNYS", provider="csv")


def test_venue_migration_identifier_lookups_follow_each_listing(world):
    w = world
    s = w.s
    old = _old_listing(w)
    new = ins.move_listing(s, old, venue="XNAS", currency="USD", effective=MOVE, source="exchange notice (synthetic)")
    s.flush()
    isin = s.get(Security, old.security_id).isin
    assert _rid(s, "ISIN", isin, date(2019, 12, 31), "XNYS")["listing_id"] == old.id
    assert _rid(s, "ISIN", isin, MOVE, "XNAS")["listing_id"] == new.id
    assert _rid(s, "ISIN", isin, MOVE, "XNYS")["listing_candidates"] == []        # old venue ended, not stitched
    assert _rid(s, "ISIN", isin, date(2019, 12, 31), "XNAS")["listing_candidates"] == []
    assert _rid(s, "ISIN", isin, MOVE, None)["security_id"] == old.security_id == new.security_id


def test_no_look_ahead_future_mic_listing_and_identifier(moved_mic):
    m = moved_mic
    s = m.s
    with pytest.raises(NotFoundError):                                   # the future MIC before it existed
        _rid(s, "FIGI", FIGI, date(2020, 6, 1), "XSWX")
    late = m.w.listing("LATE", "XSWX", "CHF", "CHLATE000001", date(2024, 3, 1))      # a future listing
    ins.add_identifier(s, late, IdentifierType.FIGI, "BBG000LATE01", source=SRC, valid_from=date(2024, 6, 3))
    s.flush()
    with pytest.raises(NotFoundError):
        _rid(s, "ISIN", "CHLATE000001", date(2023, 6, 1), "XSWX")       # security not listed yet
    with pytest.raises(NotFoundError):
        _rid(s, "FIGI", "BBG000LATE01", date(2024, 3, 1), "XSWX")       # identifier valid only from 2024-06-03
    assert _rid(s, "FIGI", "BBG000LATE01", date(2024, 6, 3), "XSWX")["listing_id"] == late.id


def test_identifier_resolutions_replay_from_the_snapshot_after_the_mic_history_changes(moved_mic):
    m = moved_mic
    s = m.s
    rec = RecordingMarketData(s, ProviderRegistry([]), today=TODAY)
    calls = [("ISIN", "CHNESX000001", {}), ("FIGI", FIGI, {}), ("PROVIDER_SYMBOL", m.sym, {"provider": "csv"})]
    live = {k: rec.resolve_identifier(k, v, BEFORE, mic="XVTX", **x) for k, v, x in calls}
    with pytest.raises(NotFoundError) as live_err:
        rec.resolve_identifier("FIGI", FIGI, BEFORE, mic="XSWX")
    sid, _, _ = write_snapshot(rec.recording, m.w.root)
    # the live MIC history is lost afterwards: live lookups change, the replay does not
    for r in s.scalars(sa_select(AssetIdentifier).where(AssetIdentifier.asset_id == m.lst.id,
                                                        AssetIdentifier.id_type == "MIC")):
        s.delete(r)
    s.flush()
    with pytest.raises(NotFoundError):
        repo.resolve_identifier(s, "FIGI", FIGI, BEFORE, mic="XVTX")
    replay = SnapshotMarketData(SnapshotData(m.w.root, sid))
    for k, v, x in calls:
        assert replay.resolve_identifier(k, v, BEFORE, mic="XVTX", **x) == live[k]
        assert live[k]["listing_id"] == m.lst.id
    with pytest.raises(NotFoundError) as rep_err:
        replay.resolve_identifier("FIGI", FIGI, BEFORE, mic="XSWX")
    assert str(rep_err.value) == str(live_err.value)


# --- D1, adversarial (designed by the testing agent; all five fail on the pre-D1 code) ---------------------------

D2019, D2021 = date(2019, 6, 3), date(2021, 1, 4)


def _six_listing(w, ticker="NESX", isin="CHNESX000001", figi=FIGI, listed=date(2015, 1, 5)):
    """A SIX listing on XVTX (FIGI since listing) whose MIC changes to XSWX on MIC_DAY (``change_mic``)."""
    lst = w.listing(ticker, "XVTX", "CHF", isin, listed)
    if figi:
        ins.add_identifier(w.s, lst, IdentifierType.FIGI, figi, source=SRC, valid_from=listed)
    ins.change_mic(w.s, lst, "XSWX", MIC_DAY, source="SIX Swiss Exchange message no. 37/2020")
    w.s.flush()
    return lst


def _ps_listing(w, ticker, venue, provider_symbol, listed):
    return ins.create_listing(w.s, ticker=ticker, venue=venue, currency="CHF", instrument_type=InstrumentType.STOCK,
                              instrument_type_source=SRC, listed_at=listed, provider_id=w.prov.id,
                              provider_symbol=provider_symbol)


def _ids(s, kind, value, day, mic, **kw):
    """listing_candidates of a resolution, or the exception type name (one comparable outcome)."""
    try:
        return repo.resolve_identifier(s, kind, value, day, mic=mic, **kw)["listing_candidates"]
    except (NotFoundError, AmbiguousSymbolError) as exc:
        return type(exc).__name__


def test_identifier_mic_filter_agrees_with_identity_as_of_day_by_day(world):
    """Oracle: the recorded manifest's MIC of the day (identity_as_of, pure) - every identifier type, every calendar
    day around the change (weekend included), both MICs."""
    w = world
    s = w.s
    lst = _six_listing(w)
    ident = listing_identity(s, lst.id)
    day = date(2020, 11, 23)
    while day <= date(2020, 12, 21):
        mic_then = identity_as_of(ident, day)["mic"]["value"]
        for mic in ("XVTX", "XSWX"):
            hit = [lst.id] if mic == mic_then else None
            assert _ids(s, "ISIN", "CHNESX000001", day, mic) == (hit or []), (day, mic)
            for kind, value, kw in [("FIGI", FIGI, {}), ("PROVIDER_SYMBOL", "NESX.XVTX", {"provider": "csv"}),
                                    ("TICKER", "NESX", {})]:
                assert _ids(s, kind, value, day, mic, **kw) == (hit or "NotFoundError"), (kind, day, mic)
        day += timedelta(days=1)


def test_figi_validity_and_mic_validity_must_hold_on_the_same_day(world):
    w = world
    s = w.s
    lst = _six_listing(w, figi=None)
    ins.add_identifier(s, lst, IdentifierType.FIGI, "BBG00NESXOLD", source=SRC, valid_from=date(2015, 1, 5),
                       valid_to=LAST_OLD)
    ins.add_identifier(s, lst, IdentifierType.FIGI, "BBG00NESXNEW", source=SRC, valid_from=MIC_DAY)
    expect = {("BBG00NESXOLD", LAST_OLD, "XVTX"): [lst.id], ("BBG00NESXOLD", LAST_OLD, "XSWX"): "NotFoundError",
              ("BBG00NESXOLD", MIC_DAY, "XSWX"): "NotFoundError", ("BBG00NESXNEW", MIC_DAY, "XSWX"): [lst.id],
              ("BBG00NESXNEW", LAST_OLD, "XSWX"): "NotFoundError",            # future FIGI on the future MIC
              ("BBG00NESXNEW", LAST_OLD, "XVTX"): "NotFoundError"}
    assert {k: _ids(s, "FIGI", k[0], k[1], k[2]) for k in expect} == expect


def test_figi_shared_by_two_listings_is_decided_on_the_mic_of_the_day(world):
    """Before D1 the current MIC made (2019, XVTX) a wrong UNIQUE match and (2019, XSWX) a look-ahead hit."""
    w = world
    s = w.s
    six = _six_listing(w, figi="BBG00SHARED1")
    stay = w.listing("NESB", "XVTX", "CHF", None, date(2015, 1, 5))          # stays on XVTX (no MIC history)
    ins.add_identifier(s, stay, IdentifierType.FIGI, "BBG00SHARED1", source=SRC, valid_from=date(2015, 1, 5))
    expect = {(D2019, None): "AmbiguousSymbolError", (D2019, "XVTX"): "AmbiguousSymbolError",
              (D2019, "XSWX"): "NotFoundError", (D2021, None): "AmbiguousSymbolError",
              (D2021, "XVTX"): [stay.id], (D2021, "XSWX"): [six.id]}
    assert {k: _ids(s, "FIGI", "BBG00SHARED1", *k) for k in expect} == expect


def test_provider_symbol_reused_across_a_mic_change(world):
    w = world
    s = w.s
    first = _ps_listing(w, "PSAA", "XVTX", "SIXPS", date(2015, 1, 5))
    ins.end_listing(s, first, last_session=date(2018, 6, 29), source=SRC)
    second = _ps_listing(w, "PSBB", "XVTX", "SIXPS", date(2019, 1, 7))
    ins.change_mic(s, second, "XSWX", MIC_DAY, source=SRC)
    expect = {(date(2017, 6, 1), None): [first.id], (date(2017, 6, 1), "XVTX"): [first.id],
              (date(2017, 6, 1), "XSWX"): "NotFoundError", (date(2018, 6, 29), "XVTX"): [first.id],
              (date(2018, 7, 2), None): "NotFoundError", (date(2018, 7, 2), "XVTX"): "NotFoundError",
              (D2019, "XVTX"): [second.id], (D2019, "XSWX"): "NotFoundError",
              (D2021, "XSWX"): [second.id], (D2021, "XVTX"): "NotFoundError"}
    assert {k: _ids(s, "PROVIDER_SYMBOL", "SIXPS", *k, provider="csv") for k in expect} == expect


def test_mic_change_back_and_forth(world, monkeypatch):
    """MIC-1 (audit F1): the reverse XSWX -> XVTX is NOT evidenced and is refused. Resolution of an A -> B -> A MIC
    history is still covered, with a synthetic evidenced reverse succession."""
    w = world
    s = w.s
    lst = _six_listing(w)
    with pytest.raises(ValidationError, match="would cross venue identity"):
        ins.change_mic(s, lst, "XVTX", date(2022, 1, 3), source=SRC)
    assert lst.exchange == "XSWX"
    monkeypatch.setattr(calendars, "MIC_SUCCESSIONS", calendars.MIC_SUCCESSIONS + (
        calendars.MicSuccession("XSWX", "XVTX", date(2022, 1, 3), "synthetic test evidence"),))
    ins.change_mic(s, lst, "XVTX", date(2022, 1, 3), source=SRC)              # same venue again (synthetic)
    expect = {(D2019, "XVTX"): [lst.id], (D2021, "XVTX"): [], (D2021, "XSWX"): [lst.id],
              (date(2022, 1, 2), "XSWX"): [lst.id], (date(2022, 1, 3), "XVTX"): [lst.id],
              (date(2022, 1, 3), "XSWX"): []}
    assert {k: _ids(s, "ISIN", "CHNESX000001", *k) for k in expect} == expect


def test_mic_history_cannot_change_after_the_listing_closed(world):
    """Audit finding (MIC-1 write path): a closed listing's MIC rows are all closed, so a later change_mic would open
    a row outside the date-order check and overlap the history (two MICs valid on one day). Refused."""
    w = world
    s = w.s
    lst = _six_listing(w)
    ins.end_listing(s, lst, last_session=date(2022, 6, 30), source=SRC)
    with pytest.raises(ValidationError, match="is closed"):
        ins.change_mic(s, lst, "XVTX", date(2021, 1, 4), source=SRC)
    live = w.listing("EARL", "XVTX", "CHF", "CHEARL000001", date(2015, 1, 5))
    with pytest.raises(ValidationError, match="after the listing started"):
        ins.change_mic(s, live, "XSWX", date(2015, 1, 5), source=SRC)
    pit = identity_as_of(listing_identity(s, lst.id), date(2021, 6, 1))["mic"]
    assert (pit["status"], pit["value"]) == ("valid", "XSWX")                 # one MIC per day, never AMBIGUOUS
    assert _ids(s, "ISIN", "CHNESX000001", date(2021, 6, 1), "XVTX") == []


@pytest.mark.parametrize("blank", ["", "   "])
def test_a_blank_mic_is_no_venue_filter(moved_mic, blank):
    """Backward compatibility: a blank mic never meant 'the empty venue' (normalized to no filter)."""
    m = moved_mic
    for kind, value, extra in [("ISIN", "CHNESX000001", {}), ("FIGI", FIGI, {}),
                               ("PROVIDER_SYMBOL", m.sym, {"provider": "csv"}), ("TICKER", "NESX", {})]:
        res = repo.resolve_identifier(m.s, kind, value, D2019, mic=blank, **extra)
        assert res["listing_id"] == m.lst.id and res["mic"] is None


# --- FIGI lifetime (FIGI-1): FIGI valid on D AND listing alive on D [listed_at, delisted_at] (AND MIC of D) -------
# Rule: a listing-level identifier cannot outlive (or precede) its listing. end_listing / move_listing close only
# TICKER and MIC rows (instruments._close_open_rows); a FIGI row stays OPEN after the end, and a PATCH of
# delisted_at closes nothing, so the bound must come from the listing's own dates, never from the rows.

FIGI_DL = "BBG000FIGDL1"          # basic delisting
FIGI_MX = "BBG000FIGMX1"          # 2x2 matrix
FIGI_BD = "BBG000FIGBD1"          # boundaries
FIGI_MV = "BBG000FIGMV1"          # venue migration
FIGI_SH = "BBG000FIGSH1"          # shared by two live listings
FIGI_OR = "BBG000FIGOR1"          # identity_as_of oracle
FIGI_SN = "BBG000FIGSN1"          # snapshot replay
FIGI_LA = "BBG000FIGLA1"          # no look-ahead
FIGI_END = date(2022, 6, 30)      # a Thursday: last session of the delisted listings below


@pytest.mark.parametrize("how", ["end_listing", "patch", "end_listing_mic_history", "patch_mic_history",
                                 "unknown_start"])
def test_figi_does_not_resolve_after_the_listing_ended(world, how):
    """Pre-fix: FAILS for every variant (bare FIGI after the end -> the closed listing). With the venue: fails for
    'end_listing'/'patch'/'unknown_start' (no MIC history -> assets.exchange matches forever) and for
    'patch_mic_history' (the PATCH left the XSWX row open); 'end_listing_mic_history' + mic already passed pre-fix
    (end_listing closed the MIC row). Kills M1."""
    w = world
    s = w.s
    if "mic_history" in how:
        lst = _six_listing(w, ticker="FDLM", isin="CHFDLM000001", figi=FIGI_DL)       # XVTX -> XSWX on MIC_DAY
        venue = "XSWX"
    elif how == "unknown_start":
        lst = w.listing("FDLU", "XNYS", "USD", None, None)                             # listed_at unknown
        ins.add_identifier(s, lst, IdentifierType.FIGI, FIGI_DL, source=SRC)            # valid_from unknown too
        venue = "XNYS"
    else:
        lst = w.listing("FDLX", "XNYS", "USD", "USFDLX000001", date(2015, 1, 2))
        ins.add_identifier(s, lst, IdentifierType.FIGI, FIGI_DL, source=SRC, valid_from=date(2015, 1, 2))
        venue = "XNYS"
    if how.startswith("patch"):
        lst.delisted_at = FIGI_END   # real PATCH /assets: sets delisted_at only (is_active untouched), closes no row
    else:
        ins.end_listing(s, lst, last_session=FIGI_END, source="exchange notice (synthetic)")
    s.flush()
    # precondition: the FIGI row itself is still open - the bound cannot come from the row
    figi_rows = list(s.scalars(sa_select(AssetIdentifier).where(AssetIdentifier.asset_id == lst.id,
                                                                AssetIdentifier.id_type == "FIGI")))
    assert [r.valid_to for r in figi_rows] == [None]
    # alive: no MIC, or the MIC valid ON that day (a MIC-history listing was on XVTX in 2019, XSWX from MIC_DAY)
    old_mic = "XVTX" if "mic_history" in how else venue
    for day, mic in [(D2019, None), (D2019, old_mic), (FIGI_END, None), (FIGI_END, venue)]:   # FIGI_END inclusive
        assert _ids(s, "FIGI", FIGI_DL, day, mic) == [lst.id], (how, day, mic)
    # ended: no MIC, the last MIC, or the older MIC - nothing resurrects the listing
    for mic in sorted({None, venue, old_mic}, key=str):
        for day in (FIGI_END + timedelta(days=1), date(2022, 7, 4), TODAY):
            assert _ids(s, "FIGI", FIGI_DL, day, mic) == "NotFoundError", (how, mic, day)
    if how == "unknown_start":   # the start is still unknown (no date invented); only the END became a bound
        assert repo.resolve_identifier(s, "FIGI", FIGI_DL, D2019)["status"] == "valid_unbounded"


def test_figi_validity_times_listing_lifetime_matrix(world):
    """2x2: FIGI valid/invalid x listing alive/closed on the day, explicit FIGI [2016-01-04, 2021-12-31] and listing
    [2015-01-02, 2019-12-31] (created closed). Pre-fix: FAILS on the (FIGI valid, listing closed) cells only
    (resolver: M1) and on the identity_as_of part of those cells (M2)."""
    w = world
    s = w.s
    lst = w.listing("FMTX", "XNYS", "USD", "USFMTX000001", date(2015, 1, 2), delisted=date(2019, 12, 31))
    ins.add_identifier(s, lst, IdentifierType.FIGI, FIGI_MX, source=SRC, valid_from=date(2016, 1, 4),
                       valid_to=date(2021, 12, 31))
    s.flush()
    assert lst.is_active is False
    cells = {  # day: (figi_valid, listing_alive)
        date(2017, 6, 1): (True, True), date(2016, 1, 4): (True, True), date(2019, 12, 31): (True, True),
        date(2015, 6, 1): (False, True), date(2016, 1, 3): (False, True),
        date(2020, 1, 1): (True, False), date(2020, 6, 1): (True, False), date(2021, 12, 31): (True, False),
        date(2022, 1, 3): (False, False), date(2022, 6, 1): (False, False)}
    ident = listing_identity(s, lst.id)
    for day, (figi_ok, alive) in cells.items():
        want = [lst.id] if figi_ok and alive else "NotFoundError"
        for mic in (None, "XNYS"):
            assert _ids(s, "FIGI", FIGI_MX, day, mic) == want, (day, mic)
        assert _ids(s, "FIGI", FIGI_MX, day, "XNAS") == "NotFoundError"                    # never another venue
        pit = identity_as_of(ident, day)
        assert pit["listing_active"] is alive, day
        assert pit["figi"]["value"] == (FIGI_MX if figi_ok and alive else None), day
        if not (figi_ok and alive):
            assert pit["figi"]["status"] == DATA_NOT_AVAILABLE, day


@pytest.mark.parametrize("how", ["end_listing", "patch"])
def test_no_mic_resurrects_a_figi_after_the_listing_ended(world, how):
    """FIGI + historical MIC before the end -> hit; FIGI + historical MIC after; + current MIC after; without MIC
    after -> NotFoundError. Pre-fix: FAILS - 'end_listing': only the no-MIC lookup after the end (MIC rows were
    closed by end_listing); 'patch': also the current MIC (XSWX row left open). Kills M1."""
    w = world
    s = w.s
    lst = _six_listing(w, ticker="FMIC", isin="CHFMIC000001", figi=FIGI_DL)
    if how == "patch":
        lst.delisted_at = FIGI_END   # real PATCH /assets: sets delisted_at only (is_active untouched)
    else:
        ins.end_listing(s, lst, last_session=FIGI_END, source=SRC)
    s.flush()
    after = FIGI_END + timedelta(days=1)
    expect = {(BEFORE, "XVTX"): [lst.id], (LAST_OLD, "XVTX"): [lst.id],            # historical MIC, before the end
              (D2021, "XSWX"): [lst.id], (FIGI_END, "XSWX"): [lst.id], (FIGI_END, None): [lst.id],
              (after, "XVTX"): "NotFoundError",                                    # historical MIC, after the end
              (after, "XSWX"): "NotFoundError",                                    # current MIC, after the end
              (after, None): "NotFoundError",                                      # no MIC, after the end
              (TODAY, "XSWX"): "NotFoundError", (TODAY, None): "NotFoundError",
              (FIGI_END, "XVTX"): "NotFoundError"}                                 # old MIC never comes back
    assert {k: _ids(s, "FIGI", FIGI_DL, *k) for k in expect} == expect


def test_figi_lifetime_boundaries_are_inclusive_and_bounded_by_the_listing(world):
    """FIGI row with explicit valid_from (2010) EARLIER than listed_at (2016-01-04) and open valid_to; listing closed
    2019-12-31. listed_at-1 -> NotFoundError (the listing did not exist: look-ahead), listed_at -> hit,
    delisted_at -> hit, delisted_at+1 -> NotFoundError. Pre-fix: FAILS on listed_at-1 AND delisted_at+1 (M1)."""
    w = world
    s = w.s
    listed, last = date(2016, 1, 4), date(2019, 12, 31)
    lst = w.listing("FBND", "XNYS", "USD", "USFBND000001", listed)
    ins.add_identifier(s, lst, IdentifierType.FIGI, FIGI_BD, source=SRC, valid_from=date(2010, 1, 4))
    ins.end_listing(s, lst, last_session=last, source=SRC)
    s.flush()
    expect = {listed - timedelta(days=1): "NotFoundError", listed: [lst.id], last: [lst.id],
              last + timedelta(days=1): "NotFoundError"}
    for mic in (None, "XNYS"):
        assert {d: _ids(s, "FIGI", FIGI_BD, d, mic) for d in expect} == expect, mic
    # identity_as_of: END capped (M2). The START side is deliberately not asserted here - see the DECISION test below.
    ident = listing_identity(s, lst.id)
    assert identity_as_of(ident, last)["figi"]["value"] == FIGI_BD
    assert identity_as_of(ident, last + timedelta(days=1))["figi"]["status"] == DATA_NOT_AVAILABLE


def test_figi_follows_the_old_listing_only_through_its_last_session_after_a_venue_migration(world):
    """L1 (XNYS) carries FIGI F; move_listing to XNAS on 2020-01-02 (L2 gets no FIGI). F -> L1 through 2019-12-31
    (last XNYS session, not effective-1), NotFoundError from 2020-01-01 on - never L2. Then L2 is given F separately
    (valid from its listed_at): the two never overlap, so every day is unique. Pre-fix: FAILS - F on/after MOVE ->
    L1 (bare and with XNYS: L1 has no MIC rows, assets.exchange stays XNYS), and once L2 has F, MOVE is a spurious
    AmbiguousSymbolError instead of L2. Kills M1."""
    w = world
    s = w.s
    old = _old_listing(w, "MVFG")
    ins.add_identifier(s, old, IdentifierType.FIGI, FIGI_MV, source=SRC, valid_from=date(2015, 1, 2))
    new = ins.move_listing(s, old, venue="XNAS", currency="USD", effective=MOVE, source="exchange notice (synthetic)")
    s.flush()
    assert old.delisted_at == date(2019, 12, 31) and old.exchange == "XNYS"
    expect = {(date(2019, 12, 31), None): [old.id], (date(2019, 12, 31), "XNYS"): [old.id],
              (date(2019, 12, 31), "XNAS"): "NotFoundError",
              (date(2020, 1, 1), None): "NotFoundError",                           # holiday after the last session
              (MOVE, None): "NotFoundError", (MOVE, "XNYS"): "NotFoundError", (MOVE, "XNAS"): "NotFoundError",
              (D2021, None): "NotFoundError"}
    assert {k: _ids(s, "FIGI", FIGI_MV, *k) for k in expect} == expect
    # the successor is given the same FIGI separately (no valid_from: from its listed_at = MOVE)
    ins.add_identifier(s, new, IdentifierType.FIGI, FIGI_MV, source=SRC)
    s.flush()
    expect = {(date(2019, 12, 31), None): [old.id], (date(2019, 12, 31), "XNAS"): "NotFoundError",
              (date(2020, 1, 1), None): "NotFoundError",                           # neither alive: no stitching
              (MOVE, None): [new.id], (MOVE, "XNAS"): [new.id], (MOVE, "XNYS"): "NotFoundError",
              (D2021, None): [new.id]}
    assert {k: _ids(s, "FIGI", FIGI_MV, *k) for k in expect} == expect


def test_figi_shared_by_two_live_listings_is_ambiguous_until_one_ends(world):
    """Two listings of one security share F while both are alive -> AmbiguousSymbolError (never a pick); after one
    is ended, the survivor resolves uniquely, and the ended one is never returned for its venue. Pre-fix: FAILS -
    after the end the bare F stays Ambiguous, and F on XNAS still hits the ended listing (no MIC rows). Kills M1."""
    w = world
    s = w.s
    a = w.listing("SHRA", "XNYS", "USD", "USSHRA000001", date(2015, 1, 2))
    b = w.listing("SHRB", "XNAS", "USD", None, date(2015, 1, 2), security=s.get(Security, a.security_id))
    for lst in (a, b):
        ins.add_identifier(s, lst, IdentifierType.FIGI, FIGI_SH, source=SRC, valid_from=date(2015, 1, 2))
    s.flush()
    assert _ids(s, "FIGI", FIGI_SH, D2019, None) == "AmbiguousSymbolError"
    ins.end_listing(s, b, last_session=date(2019, 12, 31), source=SRC)
    s.flush()
    expect = {(D2019, None): "AmbiguousSymbolError", (date(2019, 12, 31), None): "AmbiguousSymbolError",
              (D2019, "XNYS"): [a.id], (D2019, "XNAS"): [b.id],                   # history before the end kept
              (date(2020, 1, 1), None): [a.id], (MOVE, None): [a.id], (D2021, None): [a.id],
              (MOVE, "XNAS"): "NotFoundError", (MOVE, "XNYS"): [a.id]}
    assert {k: _ids(s, "FIGI", FIGI_SH, *k) for k in expect} == expect


def test_figi_survives_a_mic_change_while_the_listing_is_alive(world):
    """Over-fix guard: the lifetime is [listed_at, delisted_at] of the LISTING, not the MIC rows (the XVTX row closes
    on LAST_OLD) nor is_active of anything. Same listing keeps F across the MIC change. Pre-fix: PASSES (guards a
    wrong fix, e.g. bounding F by MIC rows or by the current MIC)."""
    w = world
    s = w.s
    lst = _six_listing(w, ticker="FKEP", isin="CHFKEP000001", figi=FIGI_DL)
    ident = listing_identity(s, lst.id)
    for day in (date(2015, 1, 5), D2019, BEFORE, LAST_OLD, MIC_DAY, D2021, TODAY):
        assert _ids(s, "FIGI", FIGI_DL, day, None) == [lst.id], day
        assert identity_as_of(ident, day)["figi"]["value"] == FIGI_DL, day
    assert _ids(s, "FIGI", FIGI_DL, date(2015, 1, 4), None) == "NotFoundError"     # before listed_at


@pytest.mark.parametrize("how", ["end_listing", "patch"])
def test_figi_resolver_agrees_with_identity_as_of_day_by_day_around_the_end(world, how):
    """Oracle = identity_as_of (pure, from the recorded manifest). Every calendar day 2019-12-16..2020-01-15, with and
    without MIC: resolver hit <=> identity_as_of says FIGI F valid (and the MIC of the day when given). Anchors make
    'both wrong in the same way' fail too. Pre-fix: FAILS on the anchors (both say F after the end). With only M1
    applied (resolver unfixed): FAILS on agreement; with only M2 applied: FAILS on agreement. Kills M1 and M2."""
    w = world
    s = w.s
    last = date(2019, 12, 31)
    lst = w.listing("FORC", "XNYS", "USD", "USFORC000001", date(2015, 1, 2))
    ins.add_identifier(s, lst, IdentifierType.FIGI, FIGI_OR, source=SRC, valid_from=date(2015, 1, 2))
    if how == "patch":
        lst.delisted_at = last   # real PATCH /assets: sets delisted_at only (is_active untouched)
    else:
        ins.end_listing(s, lst, last_session=last, source=SRC)
    s.flush()
    ident = listing_identity(s, lst.id)
    day = date(2019, 12, 16)
    while day <= date(2020, 1, 15):
        pit = identity_as_of(ident, day)
        figi_then, mic_then = pit["figi"]["value"], pit["mic"]["value"]
        # anchors (absolute truth, not just agreement)
        assert (figi_then == FIGI_OR) is (day <= last), (how, day)
        assert pit["listing_active"] is (day <= last), (how, day)
        if day > last:
            assert pit["figi"]["status"] == DATA_NOT_AVAILABLE, (how, day)
        # agreement
        assert _ids(s, "FIGI", FIGI_OR, day, None) == ([lst.id] if figi_then == FIGI_OR else "NotFoundError"), \
            (how, day)
        for mic in ("XNYS", "XNAS"):
            hit = figi_then == FIGI_OR and mic_then == mic
            assert _ids(s, "FIGI", FIGI_OR, day, mic) == ([lst.id] if hit else "NotFoundError"), (how, day, mic)
        day += timedelta(days=1)


def test_figi_resolutions_replay_from_the_snapshot_after_the_live_lifetime_changes(world):
    """Recorded while the listing was alive (incl. a D2021 hit and a recorded NotFoundError); afterwards the live
    record changes in three steps - (a) delisted_at set (PATCH) to 2020-12-31, before D2021; (b) the listing's MIC
    rows deleted; (c) the FIGI row deleted. Each step changes the LIVE answer; the replay never re-resolves.
    Pre-fix: FAILS at step (a) (live D2021 still hits, bare and on the open XSWX row). Kills M1."""
    w = world
    s = w.s
    lst = _six_listing(w, ticker="FSNP", isin="CHFSNP000001", figi=FIGI_SN)
    rec = RecordingMarketData(s, ProviderRegistry([]), today=TODAY)
    calls = [(BEFORE, "XVTX"), (D2021, "XSWX"), (D2021, None), (D2019, None)]
    live = {k: rec.resolve_identifier("FIGI", FIGI_SN, k[0], mic=k[1]) for k in calls}
    assert all(v["listing_id"] == lst.id for v in live.values())
    with pytest.raises(NotFoundError) as live_err:
        rec.resolve_identifier("FIGI", FIGI_SN, D2021, mic="XVTX")
    sid, _, _ = write_snapshot(rec.recording, w.root)
    replay = SnapshotMarketData(SnapshotData(w.root, sid))

    def replay_unchanged():
        for k in calls:
            assert replay.resolve_identifier("FIGI", FIGI_SN, k[0], mic=k[1]) == live[k], k
        with pytest.raises(NotFoundError) as rep_err:
            replay.resolve_identifier("FIGI", FIGI_SN, D2021, mic="XVTX")
        assert str(rep_err.value) == str(live_err.value)

    def now(day, mic):
        return _ids(s, "FIGI", FIGI_SN, day, mic)

    # (a) the end is learned later (PATCH-like): live D2021 no longer resolves; earlier history unchanged
    lst.delisted_at = date(2020, 12, 31)   # real PATCH /assets: sets delisted_at only (is_active untouched)
    s.flush()
    assert now(D2021, None) == "NotFoundError" and now(D2021, "XSWX") == "NotFoundError"
    assert now(BEFORE, "XVTX") == [lst.id] and now(D2019, None) == [lst.id]
    replay_unchanged()
    frozen = replay.listing_identity(lst)                     # the manifest recorded before the live PATCH
    assert frozen["listing"]["delisted_at"] is None
    assert identity_as_of(frozen, D2021)["figi"]["value"] == FIGI_SN
    assert identity_as_of(listing_identity(s, lst.id), D2021)["figi"]["status"] == DATA_NOT_AVAILABLE   # live
    # (b) the MIC history is lost: the historical-MIC lookup changes live
    for r in s.scalars(sa_select(AssetIdentifier).where(AssetIdentifier.asset_id == lst.id,
                                                        AssetIdentifier.id_type == "MIC")):
        s.delete(r)
    s.flush()
    assert now(BEFORE, "XVTX") == "NotFoundError"
    replay_unchanged()
    # (c) the FIGI row is lost: nothing resolves live
    for r in s.scalars(sa_select(AssetIdentifier).where(AssetIdentifier.asset_id == lst.id,
                                                        AssetIdentifier.id_type == "FIGI")):
        s.delete(r)
    s.flush()
    assert now(D2019, None) == "NotFoundError"
    replay_unchanged()


def test_figi_no_look_ahead_on_listing_start_validity_start_and_later_end(world):
    """(1) a FUTURE listing whose FIGI row starts before listed_at: no hit before listed_at (pre-fix: FAILS, M1);
    (2) a FIGI valid only from a later date: no hit before valid_from (pre-fix: passes);
    (3) a listing delisted LATER still resolves on earlier dates - the end must not erase earlier history, also on
        its historical MIC (pre-fix: passes; guards an over-fix by is_active / current state)."""
    w = world
    s = w.s
    # (1)
    fut = w.listing("FFUT", "XNYS", "USD", "USFFUT000001", date(2024, 3, 1))
    ins.add_identifier(s, fut, IdentifierType.FIGI, FIGI_LA, source=SRC, valid_from=date(2023, 1, 2))
    # (2)
    late = w.listing("FLAT", "XNYS", "USD", "USFLAT000001", date(2015, 1, 2))
    ins.add_identifier(s, late, IdentifierType.FIGI, "BBG000FIGLA2", source=SRC, valid_from=date(2018, 1, 2))
    # (3)
    gone = _six_listing(w, ticker="FGON", isin="CHFGON000001", figi="BBG000FIGLA3")
    ins.end_listing(s, gone, last_session=FIGI_END, source=SRC)
    s.flush()
    expect = {
        (FIGI_LA, date(2023, 6, 1), None): "NotFoundError",
        (FIGI_LA, date(2024, 2, 29), "XNYS"): "NotFoundError",
        (FIGI_LA, date(2024, 3, 1), None): [fut.id],
        ("BBG000FIGLA2", date(2017, 12, 29), None): "NotFoundError",
        ("BBG000FIGLA2", date(2018, 1, 2), None): [late.id],
        ("BBG000FIGLA3", D2019, None): [gone.id], ("BBG000FIGLA3", D2019, "XVTX"): [gone.id],
        ("BBG000FIGLA3", D2021, "XSWX"): [gone.id], ("BBG000FIGLA3", FIGI_END, None): [gone.id],
        ("BBG000FIGLA3", D2019, "XSWX"): "NotFoundError"}
    assert {k: _ids(s, "FIGI", *k) for k in expect} == expect
    assert gone.is_active is False                                    # inactive TODAY, alive on the dates asked


# --- decided: option (a) - identity_as_of floors FIGI at listed_at too
# With the planned fix the RESOLVER bounds F by listed_at (via _valid_on(listed_at, delisted_at, as_of)), but
# identity_as_of only gets owner_end: a FIGI row with explicit valid_from < listed_at is still "valid" in
# identity_as_of on listed_at-1, while the resolver says NotFoundError. Either (a) also bound the FIGI START in
# identity_as_of by listed_at (e.g. owner_start as a floor, not only as a default for valid_from=None) - this test
# then passes; or (b) accept the divergence and do NOT append this test. Note: TICKER has the same pre-existing
# gap in BOTH the resolver (_ticker_periods does not floor an explicit valid_from by listed_at) and identity_as_of.

def test_figi_before_listed_at_agrees_between_resolver_and_identity_as_of(world):
    """Fails with the planned fix as written (identity_as_of says FBDA valid on 2016-01-03); passes pre-fix (both
    say valid = both wrong) and with option (a)."""
    w = world
    s = w.s
    lst = w.listing("FBDA", "XNYS", "USD", "USFBDA000001", date(2016, 1, 4))
    ins.add_identifier(s, lst, IdentifierType.FIGI, "BBG000FIGBD2", source=SRC, valid_from=date(2010, 1, 4))
    s.flush()
    pit = identity_as_of(listing_identity(s, lst.id), date(2016, 1, 3))
    assert pit["listing_active"] is False
    assert _ids(s, "FIGI", "BBG000FIGBD2", date(2016, 1, 3), None) == "NotFoundError"
    assert pit["figi"]["status"] == DATA_NOT_AVAILABLE and pit["figi"]["value"] is None


# --- D3: an unknown / missing venue never becomes UTC and never gets a calendar (POLICY section 9) ------------------

def test_d3_listing_creation_never_invents_utc(world):
    w = world
    s = w.s
    with pytest.raises(ValidationError, match="never assumed to be UTC"):
        ins.create_listing(s, ticker="TOKY", venue="XFOO", currency="JPY", instrument_type=InstrumentType.STOCK,
                           instrument_type_source=SRC)
    assert s.query(Asset).filter(Asset.exchange == "XFOO").count() == 0
    tok = ins.create_listing(s, ticker="TOKY", venue="XFOO", currency="JPY", instrument_type=InstrumentType.STOCK,
                             instrument_type_source=SRC, timezone="Asia/Tokyo")
    assert (tok.timezone, tok.calendar, tok.listing_country) == ("Asia/Tokyo", None, None)   # zone known, calendar not
    assert resolve_calendar(tok.calendar or tok.exchange) == (None, "unknown venue 'XFOO' (not in the platform venue "
                                                                     "table)")
    # direct inserts: a KNOWN venue gets its own zone (it used to get the column default "UTC")
    bv = Asset(symbol="DBVM3", currency="BRL", asset_class="equity", exchange="BVMF")
    s.add(bv)
    s.flush()
    assert (bv.timezone, bv.calendar, bv.listing_country) == ("America/Sao_Paulo", "BVMF", "BR")
    # ... and a missing / unknown venue without a declared zone is refused at flush
    for exch in ("", "XFOO"):
        with pytest.raises(ValidationError, match="never assumed to be UTC"):
            with s.begin_nested():
                s.add(Asset(symbol=f"NOV{len(exch)}", currency="USD", asset_class="equity", exchange=exch))
                s.flush()


def test_d3_backtest_states_calendar_unavailable_and_keeps_its_numbers(world):
    w = world
    s = w.s
    tok = ins.create_listing(s, ticker="TOKY", venue="XFOO", currency="USD", instrument_type=InstrumentType.STOCK,
                             instrument_type_source=SRC, timezone="Asia/Tokyo", provider_id=w.prov.id,
                             provider_symbol="TOKY.XFOO", listed_at=date(2015, 1, 2))
    w.bars(tok, "2015-01-02", "2020-06-30", 7)
    s.flush()
    out = runner(s).run(cfg(["TOKY", "SPAN"], "2019-01-02", "2020-06-30"), persist=False)
    notes = [x for x in out.warnings if x["code"] == "calendar_unavailable"]
    assert len(notes) == 1 and "TOKY (unknown venue 'XFOO'" in notes[0]["message"] and "SPAN" not in notes[0]["message"]
    assert "No session schedule is generated" in notes[0]["message"]
    assert out.backtest.data_snapshot["annualization"]["periods_per_year"] == 252   # unchanged; assumption stated
    clean = runner(s).run(cfg(["SPAN"], "2019-01-02", "2020-06-30"), persist=False)
    assert not [x for x in clean.warnings if x["code"] == "calendar_unavailable"]


def test_d3_historical_mic_keeps_the_calendar_and_never_moves_into_an_unknown_one(world):
    w = world
    s = w.s
    lst = _six_listing(w, ticker="D3MC", isin="CHD3MC000001", figi=None)     # XVTX -> XSWX on MIC_DAY
    ident = listing_identity(s, lst.id)
    for day, mic in [(date(2020, 12, 4), "XVTX"), (MIC_DAY, "XSWX")]:
        assert identity_as_of(ident, day)["mic"]["value"] == mic
        assert resolve_calendar(mic)[0] == "XSWX" == lst.calendar           # the calendar of the MIC valid that day
    with pytest.raises(ValidationError, match="not a MIC change of the same venue"):
        ins.change_mic(s, lst, "XFOO", date(2022, 1, 3), source=SRC)       # unknown: never silently keeps XSWX
    with pytest.raises(ValidationError, match="not a MIC change of the same venue"):
        ins.change_mic(s, lst, "TESOURO_DIRETO", date(2022, 1, 3), source=SRC)   # known, calendar-less, other venue
    assert lst.exchange == "XSWX" and lst.calendar == "XSWX"


def test_d3_venue_migration_into_an_unknown_venue(world):
    w = world
    s = w.s
    old = _old_listing(w, "D3MV")
    with pytest.raises(ValidationError, match="never assumed to be UTC"):
        ins.move_listing(s, old, venue="XFOO", currency="USD", effective=MOVE, source=SRC)
    assert old.is_active and old.delisted_at is None and listing_end(old) is None     # nothing half-done
    new = ins.move_listing(s, old, venue="XFOO", currency="USD", effective=MOVE, source=SRC, timezone="Asia/Tokyo")
    assert (old.calendar, new.calendar, new.timezone) == ("XNYS", None, "Asia/Tokyo")   # own calendars
    assert new.security_id == old.security_id and listing_end(old)["successor_listing_id"] == new.id


def test_d3_snapshot_replay_keeps_the_recorded_calendar_after_the_venue_table_changes(world, monkeypatch):
    """A 24/7 listing annualizes with 365; if the platform later drops the venue/calendar, a LIVE lookup would give 252.
    The replay must keep 365: it uses the calendar frozen with the listing in the snapshot."""
    w = world
    s = w.s
    btc = ins.create_listing(s, ticker="BTCX", venue="BINANCE", currency="USD",
                             instrument_type=InstrumentType.CRYPTO_SPOT,
                             instrument_type_source=SRC, provider_id=w.prov.id, provider_symbol="BTCX.BINANCE",
                             listed_at=date(2015, 1, 2))
    w.bars(btc, "2015-01-02", "2020-06-30", 11)
    s.flush()
    spec = ResearchSpec.model_validate({"config": cfg(["BTCX"], "2019-01-02", "2020-06-30").model_dump(mode="json"),
                                        "study": {"type": "backtest"}})
    orig = svc.create(s, spec, "d3 replay")
    svc.submit(s, orig)
    svc.run(s, orig.id, workers=1)
    s.refresh(orig)
    assert orig.status == "succeeded", orig.error
    assert s.get(Backtest, orig.backtest_id).data_snapshot["annualization"]["periods_per_year"] == 365
    monkeypatch.delitem(calendars.VENUES, "BINANCE")
    monkeypatch.setattr(calendars, "SUPPORTED_CALENDARS", frozenset(calendars.SUPPORTED_CALENDARS - {"24/7"}))
    assert calendars.venue_calendar("BINANCE")[0] is None                     # a live lookup has changed
    rep = s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id)
    svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    assert rep.status == "succeeded", rep.error
    assert rep.reproduction["exact"] and rep.results == orig.results
    bt = s.get(Backtest, rep.backtest_id)
    assert bt.data_snapshot["annualization"]["periods_per_year"] == 365
    assert not [x for x in bt.warnings if x["code"] == "calendar_unavailable"]


def test_d3_calendar_name_as_venue_string_gets_no_calendar(world):
    """Audit F1: venue '24/7' / 'CMES' is not a venue - the listing has no calendar AND the backtest agrees (no silent
    365 or CME sessions), with the assumption stated."""
    w = world
    s = w.s
    for tick, venue in [("SEVN", "24/7"), ("CMEV", "CMES")]:
        lst = ins.create_listing(s, ticker=tick, venue=venue, currency="USD", instrument_type=InstrumentType.STOCK,
                                 instrument_type_source=SRC, timezone="UTC", provider_id=w.prov.id,
                                 provider_symbol=f"{tick}.X", listed_at=date(2015, 1, 2))
        w.bars(lst, "2015-01-02", "2020-06-30", 12)
        s.flush()
        assert (lst.calendar, lst.listing_country) == (None, None)
        out = runner(s).run(cfg([tick], "2019-01-02", "2020-06-30"), persist=False)
        assert out.backtest.data_snapshot["annualization"]["periods_per_year"] == 252
        assert [x for x in out.warnings if x["code"] == "calendar_unavailable" and tick in x["message"]]


def test_d3_replacement_on_a_known_venue_never_inherits_an_invented_utc(world):
    """Audit F2: a pre-D3 row may carry an invented 'UTC' on a known venue; a ticker hand-over must not copy it."""
    w = world
    s = w.s
    old = w.listing("LGCY3", "BVMF", "BRL", "BRLGCYACN001", date(2015, 1, 2))
    old.timezone = "UTC"                                   # legacy-shaped row (before_insert is not re-run on update)
    s.flush()
    new = ins.replace_listing(s, old, effective=date(2022, 1, 3), new_isin="BRLGCYACN002", source=SRC)
    assert new.timezone == "America/Sao_Paulo" and new.calendar == "BVMF"


# --- D3.1: a hand-over closes the old listing on a VERIFIED or EVIDENCED session, never on D-1 (POLICY section 9) ---

def _open_ticker_rows(s, lst):
    return list(s.scalars(sa_select(AssetIdentifier).where(AssetIdentifier.asset_id == lst.id,
                                                           AssetIdentifier.id_type == "TICKER",
                                                           AssetIdentifier.valid_to.is_(None))))


def test_d31_calendar_less_replacement_needs_an_evidenced_last_session(world):
    w = world
    s = w.s
    old = w.listing("TDRP", "TESOURO_DIRETO", "BRL", "BRTDRPACN001", date(2015, 1, 5))
    ins.change_ticker(s, old, "TDRQ", date(2016, 1, 4), source=SRC)          # an OPEN ticker row to be closed
    s.flush()
    with pytest.raises(DataUnavailableError, match="no supported trading calendar"):
        ins.replace_listing(s, old, effective=date(2024, 11, 4), new_isin="BRTDRPACN002", source=SRC)
    assert old.is_active and old.delisted_at is None and len(_open_ticker_rows(s, old)) == 1   # nothing half-done
    new = ins.replace_listing(s, old, effective=date(2024, 11, 4), new_isin="BRTDRPACN002", source=SRC,
                              last_session=date(2024, 10, 31))                # the source's evidence, verbatim
    assert old.delisted_at == date(2024, 10, 31) and not _open_ticker_rows(s, old)
    assert new.listed_at == date(2024, 11, 4)


def test_d31_calendar_less_migration_records_how_the_last_session_was_known(world):
    w = world
    s = w.s
    old = w.listing("SPOTX", "OTCSPOT", "USD", "USSPOTX00001", date(2015, 1, 2))
    with pytest.raises(DataUnavailableError, match="cannot be established"):
        ins.move_listing(s, old, venue="XNYS", currency="USD", effective=date(2024, 11, 4), source=SRC)
    assert old.is_active and old.delisted_at is None and listing_end(old) is None
    ins.move_listing(s, old, venue="XNYS", currency="USD", effective=date(2024, 11, 4), source="notice (synthetic)",
                     last_session=date(2024, 11, 1))
    end = listing_end(old)
    assert end["last_session"] == "2024-11-01"
    assert end["last_session_basis"] == "stated by the caller (notice (synthetic))"


def test_d31_supported_calendar_closes_on_its_session_and_rejects_a_non_session(world):
    w = world
    s = w.s
    old = _old_listing(w, "D31S")
    with pytest.raises(ValidationError, match="not a session of calendar XNYS"):
        ins.move_listing(s, old, venue="XNAS", currency="USD", effective=MOVE, source=SRC,
                         last_session=date(2019, 12, 29))                     # a Sunday
    assert old.is_active and old.delisted_at is None
    ins.move_listing(s, old, venue="XNAS", currency="USD", effective=MOVE, source=SRC)
    end = listing_end(old)
    assert old.delisted_at == date(2019, 12, 31)                               # 2020-01-01 is a holiday
    assert end["last_session_basis"] == "XNYS calendar: last session before 2020-01-02"


def test_d31_24_7_hand_over_closes_on_the_previous_calendar_day(world):
    w = world
    s = w.s
    old = w.listing("CRPX", "BINANCE", "USD", "XTCRPX000001", date(2018, 1, 1))
    ins.replace_listing(s, old, effective=date(2024, 11, 4), new_isin="XTCRPX000002", source=SRC)
    assert old.delisted_at == date(2024, 11, 3)                                # a Sunday IS a 24/7 session


def test_d31_replacement_records_its_closing_basis_and_refuses_a_closed_listing(world):
    """Audit M2/M3: a replacement records how its closing date was established, and never overwrites the
    established end of a listing that already closed."""
    w = world
    s = w.s
    ny = _old_listing(w, "D31R")
    ins.replace_listing(s, ny, effective=MOVE, new_isin="USD31R000009", source=SRC)
    assert ny.metadata_["closing_session"] == {"last_session": "2019-12-31", "effective": "2020-01-02", "source": SRC,
                                               "basis": "XNYS calendar: last session before 2020-01-02"}
    td = w.listing("TDBS", "TESOURO_DIRETO", "BRL", "BRTDBSACN001", date(2015, 1, 5))
    ins.replace_listing(s, td, effective=date(2024, 11, 4), new_isin="BRTDBSACN002", source="notice (synthetic)",
                        last_session=date(2024, 10, 31))
    assert td.metadata_["closing_session"]["basis"] == "stated by the caller (notice (synthetic))"
    done = w.listing("DONE", "XNYS", "USD", "USDONE000001", date(2015, 1, 2))
    ins.end_listing(s, done, last_session=date(2019, 12, 31), source=SRC)
    with pytest.raises(ValidationError, match="already closed"):
        ins.replace_listing(s, done, effective=date(2024, 11, 4), new_isin="USDONE000002", source=SRC)
    assert done.delisted_at == date(2019, 12, 31)                              # its established end is kept


# --- MIC-1: change_mic never represents a venue migration (POLICY case 12 vs case 3) -------------------------------

@pytest.mark.parametrize("old_mic, new_mic, ccy, why", [
    ("XNYS", "XNAS", "USD", "would cross venue identity"),    # same calendar, country and timezone - still two venues
    ("XNYS", "ARCX", "USD", "would cross venue identity"),
    ("XNAS", "BATS", "USD", "would cross venue identity"),
    ("XASE", "XNYS", "USD", "would cross venue identity"),
    ("XNYM", "XCME", "USD", "would cross venue identity"),    # CME Group exchanges share the CMES calendar
    ("XCBT", "XCEC", "USD", "would cross venue identity"),
    ("XNYS", "XLON", "USD", "would cross venue identity"),    # calendar, country and timezone change
    ("XNYS", "XTSE", "USD", "would cross venue identity"),    # country + timezone change
    ("XNYS", "XFOO", "USD", "unknown venue"),
    ("CCC", "BINANCE", "USD", "would cross venue identity"),     # 24/7, no country, UTC - a composite is not a venue
    ("BINANCE", "KRAKEN", "USD", "would cross venue identity"),
])
def test_mic1_change_mic_refuses_any_venue_migration(world, old_mic, new_mic, ccy, why):
    w = world
    s = w.s
    lst = w.listing("MIG1", old_mic, ccy, "USMIG1000001", date(2015, 1, 2))
    s.flush()
    with pytest.raises(ValidationError, match=why):
        ins.change_mic(s, lst, new_mic, date(2020, 1, 2), source=SRC)
    # nothing changed: same venue, no MIC history, still active, never converted into a migration
    assert (lst.exchange, lst.is_active, lst.delisted_at, listing_end(lst)) == (old_mic, True, None, None)
    assert not list(s.scalars(sa_select(AssetIdentifier).where(AssetIdentifier.asset_id == lst.id,
                                                               AssetIdentifier.id_type == "MIC")))
    assert s.query(Asset).filter(Asset.symbol == "MIG1").count() == 1


def test_mic1_a_refused_mic_change_is_done_as_an_explicit_venue_migration(world):
    """XNYS -> XNAS: refused by change_mic; the migration (two listings, one security) resolves each side in its own
    period and never stitches."""
    w = world
    s = w.s
    old = _old_listing(w, "MIG2")
    with pytest.raises(ValidationError, match="use move_listing"):
        ins.change_mic(s, old, "XNAS", MOVE, source=SRC)
    new = ins.move_listing(s, old, venue="XNAS", currency="USD", effective=MOVE, source="exchange notice (synthetic)")
    s.flush()
    assert (old.exchange, new.exchange, old.security_id == new.security_id) == ("XNYS", "XNAS", True)
    assert old.calendar == new.calendar == "XNYS"                               # same calendar, still two listings
    assert repo.resolve_symbol(s, "MIG2:XNYS", as_of=date(2019, 12, 31))[0].id == old.id
    assert repo.resolve_symbol(s, "MIG2:XNAS", as_of=MOVE)[0].id == new.id
    with pytest.raises(DataUnavailableError):
        repo.resolve_symbol(s, "MIG2:XNAS", as_of=date(2019, 12, 31))          # no look-ahead: before listed_at
    with pytest.raises(DataUnavailableError):
        repo.resolve_symbol(s, "MIG2:XNYS", as_of=MOVE)                         # the old listing has ended
    with pytest.raises(AmbiguousSymbolError):
        repo.resolve_symbol(s, "MIG2", period=(date(2019, 6, 3), date(2020, 6, 30)))   # never a silent pick
    for mic, day, lid in [("XNYS", date(2019, 12, 31), old.id), ("XNAS", MOVE, new.id)]:
        assert identity_as_of(listing_identity(s, lid), day)["mic"]["value"] == mic
        assert repo.resolve_identifier(s, "ISIN", "USMIG2000004", day, mic=mic)["listing_id"] == lid


def test_mic1_move_listing_refuses_a_same_venue_mic_succession(world):
    """The mirror of the change_mic guard: XVTX -> XSWX is ONE venue (SIX message no. 37/2020) - a 'migration' would
    close a listing that continues and record a false venue_migration. Refused, nothing changed."""
    w = world
    s = w.s
    lst = w.listing("SIXM", "XVTX", "CHF", "CHSIXM000001", date(2015, 1, 5))
    s.flush()
    with pytest.raises(ValidationError, match="use change_mic"):
        ins.move_listing(s, lst, venue="XSWX", currency="CHF", effective=MIC_DAY, source=SRC)
    assert (lst.exchange, lst.is_active, lst.delisted_at, listing_end(lst)) == ("XVTX", True, None, None)
    ins.change_mic(s, lst, "XSWX", MIC_DAY, source="SIX Swiss Exchange message no. 37/2020")   # the right operation
    assert (lst.exchange, lst.is_active) == ("XSWX", True)


def test_mic1_a_pre_2009_xvtx_to_xswx_move_is_a_venue_migration(world):
    """Audit F1: before 2009 XVTX was virt-x / SWX Europe (London), a different venue from XSWX. A pair of MICs is
    not evidence of one venue on every date: change_mic refuses it, move_listing (two listings) is allowed."""
    w = world
    s = w.s
    old = w.listing("VTXO", "XVTX", "CHF", "CHVTXO000001", date(2003, 1, 6))
    s.flush()
    with pytest.raises(ValidationError, match="would cross venue identity"):
        ins.change_mic(s, old, "XSWX", date(2005, 6, 1), source=SRC)
    assert (old.exchange, old.is_active) == ("XVTX", True)
    new = ins.move_listing(s, old, venue="XSWX", currency="CHF", effective=date(2005, 6, 1), source=SRC,
                           last_session=date(2005, 5, 31))
    assert (old.is_active, new.exchange, new.security_id == old.security_id) == (False, "XSWX", True)
    assert listing_end(old)["reason"] == "venue_migration"


def test_mic1_a_stored_exchange_with_whitespace_is_still_the_same_mic(world):
    """Audit F2: the stored exchange is compared stripped - ' XVTX' -> 'XVTX' is 'already trades under', never a
    MIC change or a venue migration."""
    w = world
    s = w.s
    lst = w.listing("WSPC", "XVTX", "CHF", "CHWSPC000001", date(2015, 1, 5))
    lst.exchange = " XVTX "
    s.flush()
    with pytest.raises(ValidationError, match="already trades under"):
        ins.change_mic(s, lst, "XVTX", MIC_DAY, source=SRC)
    with pytest.raises(ValidationError, match="Same venue"):
        ins.move_listing(s, lst, venue="xvtx", currency="CHF", effective=MIC_DAY, source=SRC)


# --- B3.5.3 Japan: an XTKS listing (calendar layer only; no Japanese source is registered) ---------------------------

def test_jp_xtks_listing_gets_its_venue_calendar_and_an_alphanumeric_code_resolves(world):
    """A TSE listing created on XTKS carries the venue's calendar, zone and country (never UTC, never a weekday grid).
    JPX securities codes are 4 characters and, since 2024, may be alphanumeric ('130A'): resolved as text, point in
    time, and its last session follows the Tokyo calendar."""
    w = world
    s = w.s
    lst = ins.create_listing(s, ticker="130A", venue="xtks", currency="JPY", instrument_type=InstrumentType.STOCK,
                             instrument_type_source=SRC, listed_at=date(2024, 3, 1))
    s.flush()
    assert (lst.exchange, lst.calendar, lst.timezone, lst.listing_country) == ("XTKS", "XTKS", "Asia/Tokyo", "JP")
    assert repo.resolve_symbol(s, "130A:XTKS", as_of=date(2024, 6, 3))[0].id == lst.id
    with pytest.raises(DataUnavailableError):
        repo.resolve_symbol(s, "130A:XTKS", as_of=date(2024, 2, 29))                # before listed_at: no look-ahead
    assert ins.last_session_before(lst, date(2024, 5, 7)) == date(2024, 5, 2)      # Golden Week, not D-1


# --- B3.5.3 hardening: a replay never picks up a calendar the venue table gained after the snapshot -----------------

def _record_and_replay(w, symbol, gain):
    """Run an experiment (snapshot recorded), then let the venue table change (``gain``) and replay it."""
    s = w.s
    spec = ResearchSpec.model_validate({"config": cfg([symbol], "2019-01-02", "2020-06-30").model_dump(mode="json"),
                                        "study": {"type": "backtest"}})
    orig = svc.create(s, spec, "calendar replay")
    svc.submit(s, orig)
    svc.run(s, orig.id, workers=1)
    s.refresh(orig)
    assert orig.status == "succeeded", orig.error
    gain()
    rep = s.get(Experiment, svc.reproduce(s, orig.id, "snapshot").id)
    svc.run(s, rep.id, workers=1)
    s.refresh(rep)
    assert rep.status == "succeeded", rep.error
    return s.get(Backtest, orig.backtest_id), s.get(Backtest, rep.backtest_id), orig, rep


def test_hardening_replay_keeps_no_calendar_when_the_venue_later_gains_a_24_7_calendar(world, monkeypatch):
    """Mirror of the D3 test above: recorded WITHOUT a calendar (252 bars/year); the venue later becomes 24/7. A live
    lookup would annualize with 365 and change the metrics - the replay keeps what the snapshot recorded."""
    w = world
    s = w.s
    lst = ins.create_listing(s, ticker="NEWV", venue="NEWX", currency="USD", instrument_type=InstrumentType.STOCK,
                             instrument_type_source=SRC, timezone="UTC", provider_id=w.prov.id,
                             provider_symbol="NEWV.NEWX", listed_at=date(2015, 1, 2))
    w.bars(lst, "2015-01-02", "2020-06-30", 13)
    s.flush()
    assert lst.calendar is None

    def gain():
        monkeypatch.setitem(calendars.VENUES, "NEWX", calendars.Venue(None, calendars.CONTINUOUS, "UTC"))
        assert calendars.venue_calendar("NEWX")[0] == calendars.CONTINUOUS     # a live lookup has changed

    bt0, bt1, orig, rep = _record_and_replay(w, "NEWV", gain)
    assert bt0.data_snapshot["annualization"]["periods_per_year"] == 252
    assert bt1.data_snapshot["annualization"]["periods_per_year"] == 252
    assert rep.reproduction["exact"] and rep.results == orig.results
    note = [x["message"] for x in bt1.warnings if x["code"] == "calendar_unavailable"]
    assert note and "calendar recorded in snapshot" in note[0] and "would give 24/7" in note[0]


def test_hardening_replay_of_a_tokyo_listing_recorded_before_xtks_was_a_venue(world, monkeypatch):
    """A listing on XTKS recorded while XTKS was not in the venue table (no calendar): after B3.5.3 added the venue, the
    replay still has no calendar - same warnings, same data-quality notes, same numbers."""
    w = world
    s = w.s
    xtks = calendars.VENUES["XTKS"]
    monkeypatch.delitem(calendars.VENUES, "XTKS")
    lst = ins.create_listing(s, ticker="7203", venue="XTKS", currency="USD", instrument_type=InstrumentType.STOCK,
                             instrument_type_source=SRC, timezone="Asia/Tokyo", provider_id=w.prov.id,
                             provider_symbol="7203.XTKS", listed_at=date(2015, 1, 2))
    w.bars(lst, "2015-01-02", "2020-06-30", 17)
    s.flush()
    assert lst.calendar is None
    bt0, bt1, orig, rep = _record_and_replay(w, "7203", lambda: monkeypatch.setitem(calendars.VENUES, "XTKS", xtks))
    assert calendars.venue_calendar("XTKS")[0] == "XTKS"                         # today's venue table
    assert rep.reproduction["exact"] and rep.results == orig.results
    for bt in (bt0, bt1):
        assert [x for x in bt.warnings if x["code"] == "calendar_unavailable"]
    quality = [[x["message"] for x in bt.warnings if x["code"] == "data_quality"] for bt in (bt0, bt1)]
    assert quality[0] == quality[1]


# --- B3.5.4 China / Hong Kong: two namespaces, code reuse -------------

def test_b354_mainland_code_resolves_only_with_its_venue_and_a_bare_code_is_ambiguous(world):
    """000001 is the SSE Composite on XSHG and a Shenzhen stock on XSHE: TICKER:MIC resolves each; a bare 000001 that
    matches both is AmbiguousSymbolError - never resolved by country, currency or timezone (both are CN, CNY, UTC+8)."""
    w = world
    s = w.s
    idx = ins.create_listing(s, ticker="000001", venue="XSHG", currency="CNY", instrument_type=InstrumentType.INDEX,
                             instrument_type_source=SRC, listed_at=date(1991, 7, 15), provider_id=w.prov.id,
                             provider_symbol="000001.SS")
    stock = w.listing("000001", "XSHE", "CNY", "CNSYNTH00001", date(1991, 4, 3))
    s.flush()
    assert (idx.calendar, idx.timezone, stock.calendar, stock.timezone) == ("XSHG", "Asia/Shanghai", None,
                                                                            "Asia/Shanghai")
    day, per = date(2024, 6, 3), (date(2024, 1, 2), date(2024, 6, 28))
    assert repo.resolve_symbol(s, "000001:XSHG", as_of=day)[0].id == idx.id
    assert repo.resolve_symbol(s, "000001:XSHE", period=per)[0].id == stock.id
    with pytest.raises(AmbiguousSymbolError):
        repo.resolve_symbol(s, "000001", period=per)
    assert idx.security_id is None and stock.security_id is not None             # never linked by the shared code


def test_b354_reused_hong_kong_code_resolves_point_in_time_to_each_holder(world):
    """HKEX reassigns codes after a delisting (0013 on Yahoo starts 2021-06-30: the current holder only). Two
    non-overlapping 0013:XHKG listings of two securities resolve by date; the gap between them is DATA NOT AVAILABLE,
    never the other holder; a period spanning both is ambiguous (nothing is spliced)."""
    w = world
    s = w.s
    old = w.listing("0013", "XHKG", "HKD", "HK00SYNTH013", date(2000, 1, 4), delisted=date(2015, 6, 2))
    new = w.listing("0013", "XHKG", "HKD", "KYSYNTH00013", date(2021, 6, 30))
    s.flush()
    assert old.security_id != new.security_id and old.calendar == new.calendar == "XHKG"
    assert repo.resolve_symbol(s, "0013:XHKG", as_of=date(2010, 3, 1))[0].id == old.id
    assert repo.resolve_symbol(s, "0013:XHKG", period=(date(2022, 1, 3), date(2022, 12, 30)))[0].id == new.id
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE"):
        repo.resolve_symbol(s, "0013:XHKG", as_of=date(2018, 6, 1))
    with pytest.raises(AmbiguousSymbolError):
        repo.resolve_symbol(s, "0013:XHKG", period=(date(2014, 1, 2), date(2022, 6, 30)))


# --- B3.5.5 Korea (D-KR1 A): one KRX code namespace, separate venues ------

def test_b355_kosdaq_to_kospi_transfer_is_a_venue_migration_resolved_point_in_time(world):
    """A KOSDAQ -> KOSPI transfer (이전상장; 068270 in 2018, code kept) is move_listing XKOS -> XKRX: the same security
    on a new listing, both on the XKRX calendar; each TICKER:MIC resolves in its own period, never stitched."""
    w = world
    s = w.s
    old = w.listing("068270", "XKOS", "KRW", "KRSYNTH68270", date(2005, 7, 19))
    eff = date(2018, 2, 9)                                       # a Friday session on XKRX
    new = ins.move_listing(s, old, venue="XKRX", currency="KRW", effective=eff,
                           source="KRX transfer notice (synthetic)")
    s.flush()
    assert old.security_id == new.security_id and old.id != new.id
    assert (old.calendar, new.calendar, old.timezone, new.timezone) == ("XKRX", "XKRX", "Asia/Seoul", "Asia/Seoul")
    assert old.delisted_at == date(2018, 2, 8) and listing_end(old)["reason"] == "venue_migration"
    assert repo.resolve_symbol(s, "068270:XKOS", as_of=date(2017, 6, 1))[0].id == old.id
    assert repo.resolve_symbol(s, "068270:XKRX", as_of=date(2019, 6, 3))[0].id == new.id
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE"):
        repo.resolve_symbol(s, "068270:XKRX", as_of=date(2017, 6, 1))           # no look-ahead into the new venue
    with pytest.raises(AmbiguousSymbolError):
        repo.resolve_symbol(s, "068270", period=(date(2017, 6, 1), date(2019, 6, 3)))


def test_b355_common_and_preferred_are_two_securities_and_alphanumeric_codes_resolve(world):
    w = world
    s = w.s
    common = w.listing("005930", "XKRX", "KRW", "KR7005930003", date(1975, 6, 11))
    pref = w.listing("005935", "XKRX", "KRW", "KR7005931001", date(1989, 9, 25))
    etf = w.listing("0091P0", "XKRX", "KRW", "KRSYNTH0091P", date(2025, 8, 19))
    s.flush()
    assert common.security_id != pref.security_id                           # never an alias of the common share
    day = date(2026, 3, 3)
    assert repo.resolve_symbol(s, "005930:XKRX", as_of=day)[0].id == common.id
    assert repo.resolve_symbol(s, "005935:XKRX", as_of=day)[0].id == pref.id
    assert repo.resolve_symbol(s, "0091P0:XKRX", as_of=day)[0].id == etf.id
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE"):
        repo.resolve_symbol(s, "0091P0:XKRX", as_of=date(2025, 8, 18))          # before its listing
    with pytest.raises(ValidationError, match="not registered"):
        repo.resolve_symbol(s, "005930:XKOS", as_of=day)                         # the market is part of identity


# --- B3.5.6 Taiwan (D-TW1): one code namespace, separate venues ---------

def test_b356_twse_and_tpex_are_separate_venues_and_a_bare_code_never_resolves_by_suffix(world):
    w = world
    s = w.s
    tsmc = w.listing("2330", "XTAI", "TWD", "TW0002330008", date(1994, 9, 5))
    ptt = w.listing("6488", "ROCO", "TWD", "TW0006488000", date(2014, 10, 30))
    s.flush()
    assert (tsmc.calendar, tsmc.timezone, tsmc.listing_country) == ("XTAI", "Asia/Taipei", "TW")
    assert (ptt.calendar, ptt.timezone, ptt.listing_country) == ("XTAI", "Asia/Taipei", "TW")      # one calendar, D-TW1
    day = date(2026, 3, 3)
    assert repo.resolve_symbol(s, "2330:XTAI", as_of=day)[0].id == tsmc.id
    assert repo.resolve_symbol(s, "6488:ROCO", as_of=day)[0].id == ptt.id
    with pytest.raises(ValidationError, match="not registered"):
        repo.resolve_symbol(s, "2330:ROCO", as_of=day)                          # the market is part of identity
    with pytest.raises(ValidationError, match="not registered"):
        repo.resolve_symbol(s, "6488:XTAI", as_of=day)
    with pytest.raises(ValidationError, match="not registered"):
        repo.resolve_symbol(s, "2330.TWO", as_of=day)                           # a suffix is not a venue


def test_b356_alphanumeric_codes_and_preferred_shares_resolve_and_are_separate_securities(world):
    w = world
    s = w.s
    etf = w.listing("00400A", "XTAI", "TWD", "TWSYNTH0400A", date(2026, 3, 30))
    pref = w.listing("8349A", "ROCO", "TWD", "TW0008349A03", date(2019, 1, 2))
    common = w.listing("8349", "ROCO", "TWD", "TW0008349003", date(2010, 1, 4))
    s.flush()
    assert pref.security_id != common.security_id
    assert repo.resolve_symbol(s, "00400A:XTAI", as_of=date(2026, 6, 1))[0].id == etf.id
    assert repo.resolve_symbol(s, "8349A:ROCO", as_of=date(2026, 6, 1))[0].id == pref.id
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE"):
        repo.resolve_symbol(s, "00400A:XTAI", as_of=date(2026, 3, 29))          # before its listing


def test_b356_tpex_to_twse_transfer_is_a_venue_migration_resolved_point_in_time(world):
    """A 上櫃 -> 上市 transfer is move_listing ROCO -> XTAI: the same security on a new listing, both on the XTAI calendar;
    each TICKER:MIC resolves in its own period, never stitched."""
    w = world
    s = w.s
    old = w.listing("3105", "ROCO", "TWD", "TW0003105003", date(1999, 11, 22))
    eff = date(2020, 6, 1)                                                      # a Monday session
    new = ins.move_listing(s, old, venue="XTAI", currency="TWD", effective=eff, source="TPEx / TWSE notice (synthetic)")
    s.flush()
    assert old.security_id == new.security_id and old.id != new.id
    assert (old.calendar, new.calendar, old.timezone, new.timezone) == ("XTAI", "XTAI", "Asia/Taipei", "Asia/Taipei")
    assert old.delisted_at == date(2020, 5, 29) and listing_end(old)["reason"] == "venue_migration"
    assert repo.resolve_symbol(s, "3105:ROCO", as_of=date(2019, 6, 3))[0].id == old.id
    assert repo.resolve_symbol(s, "3105:XTAI", as_of=date(2021, 6, 3))[0].id == new.id
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE"):
        repo.resolve_symbol(s, "3105:XTAI", as_of=date(2019, 6, 3))             # no look-ahead into the new venue
    with pytest.raises(AmbiguousSymbolError):
        repo.resolve_symbol(s, "3105", period=(date(2019, 6, 3), date(2021, 6, 3)))


def test_b356_a_code_change_keeps_the_listing_and_a_reused_code_is_two_securities(world):
    w = world
    s = w.s
    a = w.listing("9999", "XTAI", "TWD", "TWSYNTH9999A", date(2005, 1, 3), delisted=date(2015, 6, 2))
    b = w.listing("9999", "XTAI", "TWD", "TWSYNTH9999B", date(2018, 3, 1))
    s.flush()
    assert a.security_id != b.security_id
    assert repo.resolve_symbol(s, "9999:XTAI", as_of=date(2010, 1, 4))[0].id == a.id
    assert repo.resolve_symbol(s, "9999:XTAI", as_of=date(2020, 1, 2))[0].id == b.id
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE"):
        repo.resolve_symbol(s, "9999:XTAI", as_of=date(2016, 6, 1))             # the gap between the two holders
    with pytest.raises(AmbiguousSymbolError):
        repo.resolve_symbol(s, "9999:XTAI", period=(date(2010, 1, 4), date(2020, 1, 2)))
    c = w.listing("8888", "XTAI", "TWD", "TWSYNTH08888", date(2000, 1, 4))
    ins.change_ticker(s, c, "8889", date(2012, 1, 2), "TWSE notice (synthetic)")
    s.flush()
    assert repo.resolve_symbol(s, "8888:XTAI", as_of=date(2011, 1, 3))[0].id == c.id
    assert repo.resolve_symbol(s, "8889:XTAI", as_of=date(2013, 1, 3))[0].id == c.id
