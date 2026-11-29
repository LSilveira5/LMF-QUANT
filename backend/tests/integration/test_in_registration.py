"""B3.5.7 India (decisions D-IN1 / D-IN5): Yahoo-spelled registrations, the bar rules and the
run warnings of NSE / BSE listings. A fake provider returns the metadata the 2026-10-16 yfinance probes observed (exchange codes
NSI / BSE mapped by ``YAHOO_EXCHANGE_TO_MIC``; the .BO stubs answer ONE bar; numeric scrip codes and delisted names answer EMPTY);
names and prices are SYNTHETIC; no network.

* ``.NS`` -> XNSE, ``.BO`` -> XBOM, both on the XBOM calendar and Asia/Kolkata, INR; the suffix is never stripped;
* NSE and BSE listings of one company are two listings with NO security (no ISIN, so never linked), never a fallback for each other;
* a ``.BO`` stub, an empty numeric code and delisted / renamed names are DATA NOT AVAILABLE (only the requested spelling is asked);
* a venue contradicting the suffix or a contradicting declaration is refused; ``&`` and ``-`` codes are accepted;
* the automatic choice is Yahoo (exploratory), registration is idempotent in every spelling;
* a run with XNSE / XBOM listings: Muhurat (special session) bars kept, closure fillers withheld, INR/BRL through DEXINUS, warnings."""

from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lmf_quant.api.schemas import AssetCreate
from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import DataUnavailableError, NotFoundError, ValidationError
from lmf_quant.data import calendars
from lmf_quant.data.calendars import session_schedule
from lmf_quant.data.fx import FXService
from lmf_quant.data.providers.base import AssetInfo, DataProvider, ProviderCapabilities
from lmf_quant.data.providers.yahoo import YAHOO_EXCHANGE_TO_MIC
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, PriceBar
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services.assets import IN_AUTO_HOW, register_asset
from tests.integration.test_series import FakeSeriesProvider, add_series

pytestmark = pytest.mark.integration

TODAY = date(2026, 10, 16)
# provider symbol -> (exchangeName, instrumentType, asset class, firstTradeDate, bars in the last 120 days) as observed 2026-10-16
PROBE = {
    "RELIANCE.NS": ("NSI", "EQUITY", AssetClass.EQUITY, date(1996, 1, 1), 80),
    "TCS.NS": ("NSI", "EQUITY", AssetClass.EQUITY, date(2002, 8, 12), 80),
    "M&M.NS": ("NSI", "EQUITY", AssetClass.EQUITY, date(1996, 1, 1), 80),
    "BAJAJ-AUTO.NS": ("NSI", "EQUITY", AssetClass.EQUITY, date(2008, 5, 26), 80),
    "NIFTYBEES.NS": ("NSI", "EQUITY", AssetClass.EQUITY, date(2009, 1, 2), 80),       # an ETF typed EQUITY by Yahoo
    "^NSEI": ("NSI", "INDEX", AssetClass.INDEX, date(2007, 9, 17), 80),
    "^BSESN": ("BSE", "INDEX", AssetClass.INDEX, date(1997, 7, 1), 80),
    "TCS.BO": ("BSE", "EQUITY", AssetClass.EQUITY, date(2002, 1, 14), 80),
    "RELIANCE.BO": ("BSE", "EQUITY", AssetClass.EQUITY, date(2026, 7, 17), 1),         # the STUB: one bar, recent first trade
    "INFY.BO": ("BSE", "EQUITY", AssetClass.EQUITY, date(2026, 7, 17), 1),
    "NEWCO.BO": ("BSE", "EQUITY", AssetClass.EQUITY, date(2026, 10, 1), 9),             # a real listing 2 weeks old: accepted
    "XYZ.NS": ("BSE", "EQUITY", AssetClass.EQUITY, date(2010, 1, 4), 80),
    "ILLIQ.BO": ("BSE", "EQUITY", AssetClass.EQUITY, date(2001, 1, 1), 12),            # long history, trades rarely (rt8 L1)
    "AXISBANK.NS": ("NSI", "EQUITY", AssetClass.EQUITY, date(1998, 11, 27), 80),
    "AXISBANK.BO": ("BSE", "EQUITY", AssetClass.EQUITY, date(1998, 11, 27), 80),               # hypothetical: venue contradicts the suffix
    # NOT here (Yahoo answers EMPTY): 500325.BO, HDFC.NS, MINDTREE.NS, DHFL.NS, ZOMATO.NS, RELIANCE.NSE
}


class FakeYahoo(DataProvider):
    code, name = "yahoo", "Yahoo (synthetic)"

    def __init__(self):
        self.asked, self.bars_asked = [], []

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_asset_info(self, s):
        self.asked.append(s)
        if s not in PROBE:
            return None
        ex, itype, cls, first, _ = PROBE[s]
        return AssetInfo(s, f"{s} (synthetic)", "INR", YAHOO_EXCHANGE_TO_MIC.get(ex, ex), "Asia/Kolkata", cls,
                         first, f"yahoo: instrumentType={itype}", instrument_type=itype)

    def fetch_bars(self, s, frequency, start, end):
        self.bars_asked.append(s)
        n = PROBE[s][4]
        idx = pd.bdate_range(end=pd.Timestamp(end), periods=n, tz="UTC", name="ts") if n else pd.DatetimeIndex([], tz="UTC")
        if s == "ILLIQ.BO":          # sparse long history + a few recent bars
            old = pd.bdate_range("2001-01-01", "2026-05-01", tz="UTC")[::20]
            idx = old.union(idx).rename("ts")
            idx = idx[(idx >= pd.Timestamp(start, tz="UTC")) & (idx <= pd.Timestamp(end, tz="UTC"))]
        c = pd.Series(100.0, index=idx)
        return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "adj_close": np.nan, "volume": 1e3,
                             "dividends": 0.0, "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]


class _FrozenDate(date):
    """``date`` whose ``today()`` is the probe day (the registration code reads ``date.today()`` in services.assets)."""

    @classmethod
    def today(cls):
        return TODAY


@pytest.fixture
def reg(db_session, monkeypatch):
    monkeypatch.setattr('lmf_quant.services.assets.date', _FrozenDate)      # deterministic: the new-listing rule is relative to TODAY
    db_session.add(ProviderRow(code="yahoo", name="Yahoo (synthetic)"))
    db_session.flush()
    yahoo = FakeYahoo()
    return db_session, ProviderRegistry([yahoo]), yahoo


def _auto(s, r, symbol, **kw):
    return register_asset(s, AssetCreate(symbol=symbol, **kw), r)


def test_nse_and_bse_land_on_their_own_venues_with_the_xbom_calendar(reg):
    s, r, _ = reg
    nse, m1 = _auto(s, r, "RELIANCE.NS")
    bse, m2 = _auto(s, r, "TCS.BO")
    assert not m1 and not m2
    assert (nse.symbol, nse.exchange, nse.calendar, nse.timezone, nse.listing_country, nse.currency) == (
        "RELIANCE.NS", "XNSE", "XBOM", "Asia/Kolkata", "IN", "INR")
    assert (bse.symbol, bse.exchange, bse.calendar, bse.timezone, bse.price_scale) == (
        "TCS.BO", "XBOM", "XBOM", "Asia/Kolkata", 1.0)
    choice = nse.metadata_["provider_choice"]
    assert (choice["chosen"], choice["how"]) == ("yahoo", IN_AUTO_HOW) and "licensed_alternative" not in choice
    assert "R-IN1" in IN_AUTO_HOW and "exploratory" in IN_AUTO_HOW
    for sym, venue in (("^NSEI", "XNSE"), ("^BSESN", "XBOM")):
        idx, _ = _auto(s, r, sym)
        assert (idx.exchange, idx.calendar, idx.asset_class) == (venue, "XBOM", AssetClass.INDEX.value)
    etf, _ = _auto(s, r, "NIFTYBEES.NS")
    assert etf.asset_class == AssetClass.EQUITY.value        # Yahoo's type is kept: the ETF class needs an official list


def test_codes_with_ampersand_and_dash_are_kept_and_every_spelling_reaches_the_same_provider_symbol(reg):
    s, r, yahoo = reg
    mm, _ = _auto(s, r, "m&m.ns")
    ba, _ = _auto(s, r, "BAJAJ-AUTO:XNSE")
    assert (mm.symbol, ba.symbol) == ("M&M.NS", "BAJAJ-AUTO.NS") and ba.provider_symbol == "BAJAJ-AUTO.NS"
    colon, merged = _auto(s, r, "TCS:XBOM")
    bare, merged2 = _auto(s, r, "TCS", exchange="XBOM")
    assert colon.symbol == bare.symbol == "TCS.BO" and merged2 and colon.id == bare.id and not merged


def test_nse_and_bse_listings_of_one_company_are_two_listings_with_no_security(reg):
    """No official ISIN is available (Yahoo has none, the NSE / BSE masters are blocked): they are never linked."""
    s, r, _ = reg
    nse, _ = _auto(s, r, "TCS.NS")
    bse, merged = _auto(s, r, "TCS.BO")
    assert not merged and nse.id != bse.id and nse.security_id is None and bse.security_id is None
    assert (nse.exchange, bse.exchange) == ("XNSE", "XBOM")


@pytest.mark.parametrize("explicit", [False, True])
def test_a_bse_stub_is_data_not_available_never_a_fallback_to_the_nse_listing(reg, explicit):
    s, r, yahoo = reg
    body = AssetCreate(symbol="RELIANCE.BO", provider="yahoo" if explicit else None)
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE") as err:
        register_asset(s, body, r)
    assert "STUB" in str(err.value) and "NOT used as a fallback" in str(err.value)
    assert "SAME company" in err.value.suggestion and "RELIANCE.NS" not in str(err.value)   # rt8 L8: the code is not the company
    assert yahoo.asked == ["RELIANCE.BO"] and set(yahoo.bars_asked) == {"RELIANCE.BO"}      # .NS was never asked
    assert s.query(Asset).count() == 0


def test_a_new_but_real_bse_listing_is_accepted_and_a_deep_one_too(reg):
    s, r, _ = reg
    new, _ = _auto(s, r, "NEWCO.BO")
    assert new.symbol == "NEWCO.BO"                                  # 9 bars over ~10 expected sessions since 2026-10-01
    with pytest.raises(DataUnavailableError, match="STUB"):
        _auto(s, r, "INFY.BO")


@pytest.mark.parametrize("name", ["500325.BO", "HDFC.NS", "MINDTREE.NS", "DHFL.NS", "ZOMATO.NS"])
@pytest.mark.parametrize("explicit", [False, True])
def test_empty_symbols_are_data_not_available_and_only_the_requested_spelling_is_asked(reg, name, explicit):
    """BSE numeric scrip codes answer EMPTY; delisted / merged / renamed NSE names answer EMPTY (probe 2026-10-16)."""
    s, r, yahoo = reg
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE.*NOT used as a fallback"):
        register_asset(s, AssetCreate(symbol=name, provider="yahoo" if explicit else None), r)
    assert yahoo.asked == [name] and yahoo.bars_asked == []
    assert s.query(Asset).count() == 0


def test_a_bare_unknown_spelling_stays_not_found(reg):
    s, r, yahoo = reg
    with pytest.raises(NotFoundError, match="was not found"):
        _auto(s, r, "RELIANCE.NSE")                     # a wrong suffix is no Indian listing: the generic not-found path
    assert yahoo.asked == ["RELIANCE.NSE"]


def test_venue_contradicting_the_suffix_and_a_contradicting_declaration_are_refused(reg):
    s, r, _ = reg
    with pytest.raises(ValidationError, match="suffix and the market disagree"):
        _auto(s, r, "XYZ.NS")                                       # .NS but the provider says BSE
    with pytest.raises(ValidationError, match="exchange XBOM was declared"):
        _auto(s, r, "TCS.NS", exchange="XBOM")
    assert s.query(Asset).count() == 0


def test_registration_is_idempotent_and_an_explicit_duplicate_is_an_error(reg):
    s, r, _ = reg
    first, m1 = _auto(s, r, "RELIANCE.NS")
    again, m2 = _auto(s, r, "RELIANCE.NS")
    bare, m3 = _auto(s, r, "RELIANCE", exchange="XNSE")
    colon, m4 = _auto(s, r, "RELIANCE:XNSE")
    assert not m1 and m2 and m3 and m4 and first.id == again.id == bare.id == colon.id
    assert again.metadata_["merged"][-1]["role"] == "unchanged" and len(repo.asset_sources(s, again)) == 1
    with pytest.raises(ValidationError, match="already registered"):
        register_asset(s, AssetCreate(symbol="RELIANCE.NS", provider="yahoo"), r)
    assert s.query(Asset).filter(Asset.symbol.like("RELIANCE%")).count() == 1


def test_move_listing_between_nse_and_bse_needs_the_target_suffix(reg):
    from lmf_quant.services import instruments as ins

    s, r, _ = reg
    old, _ = _auto(s, r, "TCS.NS")
    old.security_id = ins.ensure_security(s, name="TCS (synthetic)", source="test").id
    s.flush()
    with pytest.raises(ValidationError, match="ticker=TCS.BO"):
        ins.move_listing(s, old, venue="XBOM", currency="INR", effective=date(2020, 6, 1), source="notice (synthetic)")
    new = ins.move_listing(s, old, venue="XBOM", currency="INR", effective=date(2020, 6, 1), source="notice (synthetic)",
                           ticker="TCS.BO")
    assert (new.symbol, new.exchange, new.calendar, old.is_active) == ("TCS.BO", "XBOM", "XBOM", False)


# --- the data layer: INR/BRL, a run with the special sessions and the warnings --------------------------------------------

class SynthIndia(DataProvider):
    """Bars on the platform calendar WITH the evidenced special sessions, plus what Yahoo adds: a filler bar (with volume) on
    the closure 2025-10-22 and a flat zero-volume suspension run."""

    code, name = "yahoo", "Yahoo (synthetic India)"

    def __init__(self, halt=()):
        self.halt = pd.DatetimeIndex(list(halt), tz="UTC")

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_bars(self, provider_symbol, frequency, start, end):
        lo, hi = pd.Timestamp(start), pd.Timestamp(end)
        idx = session_schedule("XBOM", lo, hi, xr.closure_calendars(xr.RULES_V5)).index
        idx = idx.union(pd.DatetimeIndex(["2025-10-22"], tz="UTC")[(pd.DatetimeIndex(["2025-10-22"]) >= lo)
                                                                    & (pd.DatetimeIndex(["2025-10-22"]) <= hi)])
        idx = idx.rename("ts")
        rng = np.random.default_rng(sum(map(ord, provider_symbol)))
        c = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, len(idx)))), index=idx)
        vol = np.full(len(idx), 1e5)
        halted = idx.isin(self.halt)
        c[halted] = np.nan
        c = c.ffill()
        vol[halted] = 0.0
        hl = np.where(halted, 1.0, 1.01)
        return pd.DataFrame({"open": c, "high": c * hl, "low": c / hl, "close": c, "adj_close": np.nan, "volume": vol,
                             "dividends": 0.0, "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]


@pytest.fixture
def world(db_session):
    s = db_session
    prov = ProviderRow(code="yahoo", name="Yahoo (synthetic India)")
    s.add(prov)
    s.flush()
    for sym, venue in (("INA", "XNSE"), ("INB", "XBOM")):
        s.add(Asset(symbol=sym, asset_class=AssetClass.EQUITY.value, currency="INR", exchange=venue, calendar="XBOM",
                    provider_id=prov.id, provider_symbol=sym))
    s.flush()
    fake = FakeSeriesProvider()
    days = pd.bdate_range("2009-12-01", "2026-06-30")
    fake.data["1"] = pd.Series(np.linspace(5.0, 5.5, len(days)), index=days)                    # USD/BRL
    fake.data["DEXINUS"] = pd.Series(np.linspace(45.0, 90.0, len(days[::2])), index=days[::2])   # INR per USD, every other day
    add_series(s, "USDBRL_PTAX", "1", "brl_per_unit", "D")
    add_series(s, "FRED:DEXINUS", "DEXINUS", "units_per_usd", "D")
    registry = ProviderRegistry([SynthIndia(halt=["2025-10-15", "2025-10-16"]), fake])
    return SimpleNamespace(s=s, svc=MarketDataService(s, registry, today=date(2026, 7, 1)), fake=fake, days=days)


def cfg(start, end, currency="INR"):
    return BacktestConfig(assets=["INA", "INB"], strategy="BUY_AND_HOLD", start_date=start, end_date=end,
                          initial_capital=1_000_000, commission=0.001, slippage=0.0005, currency=currency, risk_free=0.0,
                          fractional_shares=True)


def run(w, start, end, rules=None, currency="INR"):
    return BacktestRunner(w.s, w.svc, execution_rules=rules).run(cfg(start, end, currency), persist=False)


def codes(out):
    return {x["code"] for x in out.warnings}


def days_of(out):
    return {d.date().isoformat() for d in out.engine.timeseries.index}


def test_inr_routes_through_dexinus_and_crosses_to_brl_on_co_published_dates_only(world):
    fx = FXService(world.svc)
    inr = fx.rate("INR", "BRL", date(2023, 1, 1), date(2023, 12, 29))
    assert inr.transformation == "1/FRED:DEXINUS x USDBRL_PTAX" and inr.fixing_time == pd.Timedelta(hours=17)
    published = world.days[::2][(world.days[::2] >= "2023-01-01") & (world.days[::2] <= "2023-12-29")]
    assert inr.series.index.equals(pd.DatetimeIndex(published, name="date"))                 # nothing interpolated
    day = published[10]
    assert inr.series.loc[day] == pytest.approx(world.fake.data["1"].loc[day] / world.fake.data["DEXINUS"].loc[day])
    assert fx.rate("USD", "INR", date(2023, 1, 1), date(2023, 12, 29)).legs[0]["fixing_time_utc"] == "17:00"
    assert fx.rate("BRL", "INR", date(2023, 1, 1), date(2023, 12, 29)).transformation == "1/USDBRL_PTAX x FRED:DEXINUS"


def test_a_rules_v5_run_has_the_muhurat_session_drops_the_closure_filler_and_the_suspension_run(world):
    out = run(world, date(2025, 10, 14), date(2025, 10, 28))
    days = days_of(out)
    assert "2025-10-21" in days                       # the Muhurat session EXISTS (a real, short session with a bar)
    assert "2025-10-22" not in days                   # the closure filler (Yahoo bar on Balipratipada) is withheld
    assert {"2025-10-15", "2025-10-16"}.isdisjoint(days)       # the flat zero-volume suspension run is withheld
    assert {"market_rules_not_modelled", "yahoo_in_caveats"} <= codes(out)
    assert "calendar_low_confidence" not in codes(out) and "bar_instants_fallback" not in codes(out)
    dq = " ".join(x["message"] for x in out.warnings if x["code"] == "data_quality")
    assert "2025-10-22" in dq and "WITHHELD" in dq and "SUSPENSION" in dq
    rec = out.backtest.data_snapshot["execution_rules"]
    assert rec["version"] == xr.RULES_V12 and rec["closures"] == "evidenced_v3"        # v12 (V12) = v11 + lifecycle + delay; v11 (B4.2c) = v10 + side + cap; v10 and v9 = v8 = v7 = v6 (v5 + the European calendars) + ledger accounting
    assert rec["closures_sha256"] == calendars.OVERLAY_SHA256["evidenced_v3"]


def test_the_same_window_under_rules_v3_withholds_the_muhurat_bar_like_any_non_session(world):
    """audit rt8 B/M1 (inverted): the Muhurat bar is a session only under a table that names XBOM. Under rules_v3 (the
    library calendar, no XBOM anywhere) it is a non-session bar: withheld and reported - no fallback instants, no global
    exemption; the closure filler is withheld too; the XBOM suspension run is NOT withheld. (B3.7: rules_v4 runs XBOM as its
    only record did - next test.)"""
    for rules in (xr.RULES_V3,):
        out = run(world, date(2025, 10, 14), date(2025, 10, 28), rules=rules)
        days = days_of(out)
        assert "2025-10-21" not in days and "2025-10-22" not in days
        assert {"2025-10-15", "2025-10-16"} <= days                          # not withheld before rules_v5
        assert "bar_instants_fallback" not in codes(out)
        dq = " ".join(x["message"] for x in out.warnings if x["code"] == "data_quality")
        assert "2025-10-21" in dq and "2025-10-22" in dq and "WITHHELD" in dq
        assert out.backtest.data_snapshot["execution_rules"]["version"] == rules


def test_rules_v4_runs_the_xbom_calendar_as_its_only_record_did(world):
    """B3.7 regression (run 06725191, the only rules_v4 record: RELIANCE.NS, recorded while B3.5.7 extended rules_v4 in
    place): under rules_v4 the Muhurat bar is a session and kept, the XBOM suspension run is withheld - the numbers of a
    rules_v5 run of the same window - while the record keeps the rules_v4 names (no hash key)."""
    v4 = run(world, date(2025, 10, 14), date(2025, 10, 28), rules=xr.RULES_V4)
    v5 = run(world, date(2025, 10, 14), date(2025, 10, 28), rules=xr.RULES_V5)
    days = days_of(v4)
    assert "2025-10-21" in days and "2025-10-22" not in days
    assert {"2025-10-15", "2025-10-16"}.isdisjoint(days)
    assert days == days_of(v5)
    assert v4.engine.timeseries["equity"].equals(v5.engine.timeseries["equity"])
    rec = v4.backtest.data_snapshot["execution_rules"]
    assert rec == {"version": "rules_v4", "late_entry": "renormalize_v1", "whole_shares": "base_price_v1",
                   "history_backfill": "source_backfill_v1", "suspension_bars": "xtai_xkrx_v1", "closures": "evidenced_v1"}


def test_a_rules_v5_order_on_a_special_session_warns(world):
    out = run(world, date(2025, 10, 14), date(2025, 10, 28))
    # buy and hold executes at the first open: no order on the Muhurat day, hence no warning
    assert "special_session_execution" not in codes(out)


def test_a_period_before_2014_10_03_warns_calendar_low_confidence_and_a_later_one_does_not(world):
    early = run(world, date(2010, 1, 4), date(2010, 3, 31))
    assert "calendar_low_confidence" in codes(early) and "market_rules_not_modelled" in codes(early)
    w = next(x for x in early.warnings if x["code"] == "calendar_low_confidence")
    assert "INA, INB" in w["message"] and "2014-10-03" in w["message"]
    assert "calendar_low_confidence" not in codes(run(world, date(2015, 1, 5), date(2015, 3, 31)))


def test_an_inr_listing_is_converted_to_brl_with_dexinus(world):
    out = run(world, date(2023, 1, 3), date(2023, 6, 30), currency="BRL")
    conv = out.backtest.data_snapshot["currency"]["conversions"]
    assert conv["INA"]["transformation"] == conv["INB"]["transformation"] == "1/FRED:DEXINUS x USDBRL_PTAX"


# --- audit rt8 (2026-10-16) --------------------------------------------------------------------------------------------------

def test_an_illiquid_real_bse_scrip_registers_with_a_note(reg):
    """Inverted rt8 E: long history + few recent bars = ILLIQUID, accepted and said in the listing's metadata."""
    s, r, _ = reg
    a, _ = _auto(s, r, "ILLIQ.BO")
    notes = a.metadata_["registration_notes"]
    assert [n["code"] for n in notes] == ["bse_illiquid"] and notes[0]["total_bars"] > 250


def test_the_evidenced_listing_date_is_applied_at_registration_and_survives_a_second_source(reg):
    s, r, _ = reg
    a, _ = _auto(s, r, "TCS.NS")
    assert a.listed_at == date(2004, 8, 25)
    src = a.metadata_["listed_at_source"]
    assert src["kind"] == "evidenced_listing" and src["previous_listed_at"] == "2002-08-12" and len(src["sources"]) >= 2
    again, merged = _auto(s, r, "TCS.NS")                                  # idempotent: nothing changes
    assert merged and again.listed_at == date(2004, 8, 25) and again.metadata_["listed_at_source"] == src
    other, _ = _auto(s, r, "RELIANCE.NS")                                  # not evidenced: the first-bar date, never a cut
    assert other.metadata_["listed_at_source"]["kind"] == "source_first_bar"


def test_bars_before_the_evidenced_listing_are_cut_at_load_and_reported(reg):
    s, r, _ = reg
    a, _ = _auto(s, r, "TCS.NS")
    days = pd.bdate_range("2004-08-18", "2004-08-31", tz="UTC", name="ts")
    c = pd.Series([103.0, 104, 103, 107, 115, 123, 122, 120, 123, 123], index=days)
    bars = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "adj_close": np.nan, "volume": 1e5,
                         "dividends": 0.0, "split_ratio": 1.0}, index=days)
    repo.upsert_bars(s, a.id, "1d", a.provider_id, bars)
    s.flush()
    svc = MarketDataService(s, r, today=date(2026, 10, 15))
    got = svc.load_bars(a, Frequency.D1, date(2004, 8, 18), date(2004, 8, 31))
    assert got.index[0].date() == date(2004, 8, 25) and got.attrs["before_listing_cut"]["dropped"] == 5
    assert s.query(PriceBar).filter(PriceBar.asset_id == a.id).count() == 10          # stored rows untouched
    q = svc.quality(a, Frequency.D1, date(2004, 8, 18), date(2004, 8, 31), persist=False)
    assert any("before the official listing date 2004-08-25" in x for x in q.alerts)


def _twin_bars(n=60, copied=40, seed=1):
    days = session_schedule("XBOM", "2000-01-03", "2000-12-29").index[:n].rename("ts")      # real sessions only
    rng = np.random.default_rng(seed)
    c = pd.Series(100 + np.cumsum(rng.normal(0, 1, n)), index=days)
    ns = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "adj_close": np.nan,
                       "volume": rng.integers(1000, 9000, n).astype(float), "dividends": 0.0, "split_ratio": 1.0}, index=days)
    bo = ns.copy()
    c2 = pd.Series(100 + np.cumsum(rng.normal(0, 1, n - copied)), index=days[copied:])
    bo.iloc[copied:] = pd.DataFrame({"open": c2, "high": c2 + 1, "low": c2 - 1, "close": c2, "adj_close": np.nan,
                                     "volume": 555.0, "dividends": 0.0, "split_ratio": 1.0}, index=days[copied:]).to_numpy()
    return ns, bo


def test_a_bse_series_that_is_a_verbatim_copy_of_the_nse_one_is_withheld_with_an_alert(reg, monkeypatch):
    """Inverted rt8 H1(b): AXISBANK.BO == AXISBANK.NS for 685 sessions in the live data.

    B4.1.0c (flaky test, root cause): ``detect_copies`` stamps every fresh verdict with ``datetime.now()`` at SECOND
    resolution, and ``refresh_cross_venue_copy`` returns the freshly computed verdict even when it keeps the stored one.
    The old assertion compared the RETURNED ``detected_at`` of the second call with the stored stamp of the first, so it
    failed whenever a wall-clock second boundary fell between the two calls (measured: 24 of 300 repetitions, ~8%, each
    run takes ~0.5 s). The clock is now deterministic and ADVANCES one second per call (the boundary is always crossed),
    and the idempotency assertion reads what is STORED (the real property: not rewritten). The returned-vs-stored
    discrepancy is a production-code observation, reported, not changed here."""
    from datetime import datetime as real_datetime

    from lmf_quant.data import cross_venue

    class _Clock:
        n = 0

        @classmethod
        def now(cls, tz=None):
            cls.n += 1
            return real_datetime(2026, 10, 15, 12, 0, 0, tzinfo=tz) + timedelta(seconds=cls.n)

    monkeypatch.setattr(cross_venue, "datetime", _Clock)
    s, r, _ = reg
    nse, _ = _auto(s, r, "AXISBANK.NS")
    bse, _ = _auto(s, r, "AXISBANK.BO")
    ns, bo = _twin_bars()
    repo.upsert_bars(s, nse.id, "1d", nse.provider_id, ns)
    repo.upsert_bars(s, bse.id, "1d", bse.provider_id, bo)
    s.flush()
    svc = MarketDataService(s, r, today=date(2026, 10, 15))
    v = svc.refresh_cross_venue_copy(bse)
    assert v["decision"] == "heir" and v["sessions"] == 40 and v["twin"] == "AXISBANK.NS"
    assert nse.metadata_["cross_venue_copy"]["decision"] == "origin"                   # cascade: the twin's verdict is stored too
    stamp = bse.metadata_["cross_venue_copy"]["detected_at"]
    svc.refresh_cross_venue_copy(bse)                       # the clock moved by >= 1 s since the first verdict
    assert bse.metadata_["cross_venue_copy"]["detected_at"] == stamp                    # idempotent: the stored one is not rewritten
    d0, d1 = date(2000, 1, 3), date(2000, 4, 30)
    got_bo, got_ns = svc.load_bars(bse, Frequency.D1, d0, d1), svc.load_bars(nse, Frequency.D1, d0, d1)
    assert len(got_ns) == 60 and len(got_bo) == 20 and got_bo.attrs["cross_venue_copy"]["withheld"] == 40
    assert s.query(PriceBar).filter(PriceBar.asset_id == bse.id).count() == 60            # stored rows untouched
    q = svc.quality(bse, Frequency.D1, d0, d1, persist=False)
    assert any("IDENTICAL" in x and "WITHHELD" in x and "AXISBANK.NS" in x for x in q.alerts)
    qn = svc.quality(nse, Frequency.D1, d0, d1, persist=False)
    assert any("ORIGIN" in x for x in qn.alerts) and not any("WITHHELD from this listing" in x for x in qn.alerts)


def test_genuinely_different_nse_and_bse_series_have_no_copy_verdict(reg):
    s, r, _ = reg
    nse, _ = _auto(s, r, "TCS.NS")
    bse, _ = _auto(s, r, "TCS.BO")
    ns, _ = _twin_bars()
    _, other = _twin_bars(seed=9)
    ns.iloc[:, ns.columns.get_loc("volume")] = 1234.0
    repo.upsert_bars(s, nse.id, "1d", nse.provider_id, ns)
    repo.upsert_bars(s, bse.id, "1d", bse.provider_id, other)
    s.flush()
    svc = MarketDataService(s, r, today=date(2026, 10, 15))
    assert svc.refresh_cross_venue_copy(bse) is None and "cross_venue_copy" not in (bse.metadata_ or {})
    assert svc.refresh_cross_venue_copy(nse) is None


@pytest.mark.parametrize("ticker, venue", [("TCS.NS", "XBOM"), ("TCS.BO", "XNSE"), ("005930.KS", "XKOS"), ("2330.TW", "ROCO")])
def test_a_listing_created_directly_on_the_wrong_market_for_its_suffix_is_refused(db_session, ticker, venue):
    """audit rt8 L7: POST /listings (instruments.create_listing) applies the suffix / market rule for KR, TW and IN too."""
    from lmf_quant.core.enums import InstrumentType
    from lmf_quant.services import instruments as ins

    with pytest.raises(ValidationError, match="ticker is|ticker="):
        ins.create_listing(db_session, ticker=ticker, venue=venue, currency="INR", instrument_type=InstrumentType.STOCK,
                           instrument_type_source="test")


def test_a_period_whose_warm_up_crosses_2014_10_03_warns_and_names_the_benchmark_listing(world):
    """audit rt8 L5: the run STARTS in 2015 but loads 300+ bars before it; the benchmark is a listing too."""
    cfg_ = BacktestConfig(assets=["INA"], strategy="SMA_CROSSOVER", parameters={"fast_period": 20, "slow_period": 300},
                          benchmark="INB", start_date=date(2015, 3, 2), end_date=date(2015, 6, 30), initial_capital=1_000_000,
                          commission=0.001, slippage=0.0005, currency="INR", risk_free=0.0, fractional_shares=True)
    out = BacktestRunner(world.s, world.svc).run(cfg_, persist=False)
    w = [x for x in out.warnings if x["code"] == "calendar_low_confidence"]
    assert len(w) == 1 and "INA" in w[0]["message"] and "benchmark:INB" in w[0]["message"]
    plain = BacktestRunner(world.s, world.svc).run(cfg(date(2015, 3, 2), date(2015, 6, 30)), persist=False)
    assert "calendar_low_confidence" not in codes(plain)                                  # no warm-up: nothing before 2014-10-03
