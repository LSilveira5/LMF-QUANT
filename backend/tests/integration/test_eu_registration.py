"""B3.5.2 Europe via Yahoo (decision of the user 2026-10-17; the LICENSED gate stays BLOCKED): Yahoo-spelled registrations, identity of
multi-listed companies, the guards, pence -> GBP in a run, the six FX routes into BRL and rules_v6 against rules_v5 reruns. A fake
provider returns the metadata the 2026-10-17 yfinance probes observed; names and prices are SYNTHETIC; no network."""

from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lmf_quant.api.schemas import AssetCreate
from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import AssetClass, Frequency, InstrumentType
from lmf_quant.core.errors import DataUnavailableError, ValidationError
from lmf_quant.data.calendars import expected_sessions
from lmf_quant.data.providers.base import AssetInfo, DataProvider, ProviderCapabilities
from lmf_quant.data.providers.yahoo import YAHOO_EXCHANGE_TO_MIC
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import Asset
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services import instruments as ins
from lmf_quant.services.assets import EU_AUTO_HOW, register_asset
from tests.integration.test_series import FakeSeriesProvider, add_series

pytestmark = pytest.mark.integration

# provider symbol -> (exchangeName, currency, instrumentType, asset class, timezone) as observed 2026-10-17
PROBE = {
    "SHEL.L": ("LSE", "GBp", "EQUITY", AssetClass.EQUITY, "Europe/London"),
    "SHELL.AS": ("AMS", "EUR", "EQUITY", AssetClass.EQUITY, "Europe/Amsterdam"),
    "ULVR.L": ("LSE", "GBp", "EQUITY", AssetClass.EQUITY, "Europe/London"),
    "UNA.AS": ("AMS", "EUR", "EQUITY", AssetClass.EQUITY, "Europe/Amsterdam"),
    "VUKE.L": ("LSE", "GBP", "ETF", AssetClass.ETF, "Europe/London"),             # labelled GBP (pounds), not pence
    "IWDA.L": ("LSE", "USD", "ETF", AssetClass.ETF, "Europe/London"),
    "MC.PA": ("PAR", "EUR", "EQUITY", AssetClass.EQUITY, "Europe/Paris"),
    "SAN.PA": ("PAR", "EUR", "EQUITY", AssetClass.EQUITY, "Europe/Paris"),
    "SAN.MC": ("MCE", "EUR", "EQUITY", AssetClass.EQUITY, "Europe/Madrid"),
    "SAP.DE": ("GER", "EUR", "EQUITY", AssetClass.EQUITY, "Europe/Berlin"),
    "SAP.F": ("FRA", "EUR", "EQUITY", AssetClass.EQUITY, "Europe/Berlin"),
    "NESN.SW": ("EBS", "CHF", "EQUITY", AssetClass.EQUITY, "Europe/Zurich"),
    "VOLV-B.ST": ("STO", "SEK", "EQUITY", AssetClass.EQUITY, "Europe/Stockholm"),
    "NOVO-B.CO": ("CPH", "DKK", "EQUITY", AssetClass.EQUITY, "Europe/Copenhagen"),
    "EQNR.OL": ("OSL", "NOK", "EQUITY", AssetClass.EQUITY, "Europe/Oslo"),
    "OMV.VI": ("VIE", "EUR", "EQUITY", AssetClass.EQUITY, "Europe/Amsterdam"),    # Yahoo's own (odd) zone: the venue table wins
    "^FCHI": ("PAR", "EUR", "INDEX", AssetClass.INDEX, "Europe/Paris"),
    "^FTSE": ("FGI", "GBP", "INDEX", AssetClass.INDEX, "Europe/London"),            # FGI: an index family, NOT a venue
    "^STOXX50E": ("ZRH", None, "INDEX", AssetClass.INDEX, "Europe/Zurich"),         # no currency reported
    "^OMXS30": ("NIM", "SEK", "INDEX", AssetClass.INDEX, "America/New_York"),       # mapped to XNAS by NIM: refused
    "BAD.PA": ("AMS", "EUR", "EQUITY", AssetClass.EQUITY, "Europe/Amsterdam"),      # hypothetical phantom: venue contradicts the suffix
    "0P0000FUND.F": ("FRA", "EUR", "MUTUALFUND", AssetClass.OTHER, "Europe/Berlin"),
    # NOT here (Yahoo answers EMPTY / 404): CRH.IR, ROG.SW, SAP.PA, NESN.DE
}


class FakeYahoo(DataProvider):
    code, name = "yahoo", "Yahoo (synthetic)"

    def __init__(self):
        self.asked = []

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_asset_info(self, s):
        self.asked.append(s)
        if s not in PROBE:
            return None
        ex, cur, itype, cls, tz = PROBE[s]
        return AssetInfo(s, f"{s} (synthetic)", cur, YAHOO_EXCHANGE_TO_MIC.get(ex, ex), tz, cls, date(2000, 1, 3),
                         f"yahoo: instrumentType={itype}", instrument_type=itype)

    def fetch_bars(self, s, frequency, start, end):
        raise AssertionError("registration must not download bars for a European symbol")


@pytest.fixture
def reg(db_session):
    db_session.add(ProviderRow(code="yahoo", name="Yahoo (synthetic)"))
    db_session.flush()
    yahoo = FakeYahoo()
    return db_session, ProviderRegistry([yahoo]), yahoo


def _auto(s, r, symbol, **kw):
    return register_asset(s, AssetCreate(symbol=symbol, **kw), r)


def test_every_probed_venue_lands_on_its_own_mic_calendar_zone_and_currency(reg):
    s, r, _ = reg
    expect = {"MC.PA": ("XPAR", "XPAR", "Europe/Paris", "EUR", "FR"), "SHELL.AS": ("XAMS", "XAMS", "Europe/Amsterdam", "EUR", "NL"),
              "SAP.DE": ("XETR", "XETR", "Europe/Berlin", "EUR", "DE"), "SAP.F": ("XFRA", "XFRA", "Europe/Berlin", "EUR", "DE"),
              "NESN.SW": ("XSWX", "XSWX", "Europe/Zurich", "CHF", "CH"), "SAN.MC": ("XMAD", "XMAD", "Europe/Madrid", "EUR", "ES"),
              "VOLV-B.ST": ("XSTO", "XSTO", "Europe/Stockholm", "SEK", "SE"),
              "NOVO-B.CO": ("XCSE", "XCSE", "Europe/Copenhagen", "DKK", "DK"), "EQNR.OL": ("XOSL", "XOSL", "Europe/Oslo", "NOK", "NO"),
              "OMV.VI": ("XWBO", "XWBO", "Europe/Vienna", "EUR", "AT"), "^FCHI": ("XPAR", "XPAR", "Europe/Paris", "EUR", "FR")}
    for sym, (venue, cal, tz, ccy, country) in expect.items():
        a, merged = _auto(s, r, sym)
        assert not merged and a.symbol == sym                                  # the suffix is never stripped
        assert (a.exchange, a.calendar, a.timezone, a.currency, a.listing_country) == (venue, cal, tz, ccy, country), sym
        assert a.security_id is None and a.price_scale == 1.0
        choice = a.metadata_["provider_choice"]
        # an index without suffix and declared venue is only known to be European after the fetch: the generic exploratory text
        want = EU_AUTO_HOW if "." in sym else "auto: outside the licensed base (exploratory source)"
        assert (choice["chosen"], choice["how"]) == ("yahoo", want) and "licensed_alternative" not in choice
    assert "BLOCKED" in EU_AUTO_HOW and "2026-10-17" in EU_AUTO_HOW


def test_london_pence_are_registered_as_gbp_with_scale_001_and_other_london_labels_are_kept(reg):
    s, r, _ = reg
    shel, _ = _auto(s, r, "SHEL.L")
    assert (shel.currency, shel.price_scale, shel.exchange, shel.calendar) == ("GBP", 0.01, "XLON", "XLON")
    vuke, _ = _auto(s, r, "VUKE.L")
    iwda, _ = _auto(s, r, "IWDA.L")
    assert (vuke.currency, vuke.price_scale) == ("GBP", 1.0) and (iwda.currency, iwda.price_scale) == ("USD", 1.0)


def test_one_company_on_several_venues_is_several_listings_never_merged_or_linked(reg):
    s, r, _ = reg
    lse, _ = _auto(s, r, "SHEL.L")
    ams, merged = _auto(s, r, "SHELL.AS")
    assert not merged and lse.id != ams.id and lse.security_id is None and ams.security_id is None
    assert (lse.currency, ams.currency, lse.price_scale, ams.price_scale) == ("GBP", "EUR", 0.01, 1.0)
    ulvr, _ = _auto(s, r, "ULVR.L")
    una, m2 = _auto(s, r, "UNA.AS")
    assert not m2 and ulvr.id != una.id
    xetr, _ = _auto(s, r, "SAP.DE")
    fra, m3 = _auto(s, r, "SAP.F")
    assert not m3 and xetr.id != fra.id and (xetr.exchange, fra.exchange) == ("XETR", "XFRA")      # two MICs, two order books
    sp, _ = _auto(s, r, "SAN.PA")
    sm, m4 = _auto(s, r, "SAN.MC")
    assert not m4 and sp.id != sm.id and (sp.symbol, sm.symbol) == ("SAN.PA", "SAN.MC")             # same code, two companies
    assert s.query(Asset).count() == 8


def test_registration_is_idempotent_in_every_spelling(reg):
    s, r, _ = reg
    first, m1 = _auto(s, r, "MC.PA")
    again, m2 = _auto(s, r, "mc.pa")
    bare, m3 = _auto(s, r, "MC", exchange="XPAR")
    colon, m4 = _auto(s, r, "MC:XPAR")
    assert not m1 and m2 and m3 and m4 and first.id == again.id == bare.id == colon.id
    assert again.metadata_["merged"][-1]["role"] == "unchanged"
    with pytest.raises(ValidationError, match="already registered"):
        register_asset(s, AssetCreate(symbol="MC.PA", provider="yahoo"), r)
    assert s.query(Asset).count() == 1


@pytest.mark.parametrize("explicit", [False, True])
def test_a_wrong_suffix_phantom_a_fund_nav_and_a_contradicting_declaration_are_refused(reg, explicit):
    s, r, _ = reg
    prov = "yahoo" if explicit else None
    with pytest.raises(ValidationError, match="suffix and the market disagree"):
        _auto(s, r, "BAD.PA", provider=prov)
    with pytest.raises(ValidationError, match="fund"):
        _auto(s, r, "0P0000FUND.F", provider=prov)
    with pytest.raises(ValidationError, match="exchange XAMS was declared"):
        _auto(s, r, "MC.PA", exchange="XAMS", provider=prov)
    assert s.query(Asset).count() == 0


@pytest.mark.parametrize("name", ["CRH.IR", "ROG.SW", "SAP.PA", "NESN.DE"])
def test_symbols_yahoo_does_not_serve_are_data_not_available_with_no_fallback(reg, name):
    s, r, yahoo = reg
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE.*NOT used as a fallback"):
        _auto(s, r, name)
    assert yahoo.asked == [name] and s.query(Asset).count() == 0


def test_indexes_the_ftse_needs_a_declared_venue_stoxx_a_currency_and_nasdaq_nordic_is_refused(reg):
    s, r, _ = reg
    plain, _ = _auto(s, r, "^FTSE")
    assert plain.exchange == "FGI" and plain.calendar is None and plain.listing_country is None      # unknown venue: fail closed
    s.delete(plain)
    s.flush()
    ftse, _ = _auto(s, r, "^FTSE", exchange="XLON")
    assert (ftse.exchange, ftse.calendar, ftse.currency, ftse.price_scale) == ("XLON", "XLON", "GBP", 1.0)
    assert ftse.metadata_["registration_notes"][0]["code"] == "venue_declared_by_user"
    with pytest.raises(ValidationError, match="Currency could not be determined"):
        _auto(s, r, "^STOXX50E")                                                        # no currency reported: never guessed
    stoxx, _ = _auto(s, r, "^STOXX50E", currency="EUR")
    assert (stoxx.exchange, stoxx.calendar, stoxx.currency) == ("ZRH", None, "EUR")
    with pytest.raises(ValidationError, match="Nasdaq Nordic"):
        _auto(s, r, "^OMXS30")
    omx, _ = _auto(s, r, "^OMXS30", exchange="XSTO")
    assert (omx.exchange, omx.calendar) == ("XSTO", "XSTO")


@pytest.mark.parametrize("ticker, venue", [("SAP.DE", "XFRA"), ("SAN.PA", "XMAD"), ("SHEL.L", "XAMS")])
def test_create_listing_refuses_a_european_suffix_on_another_european_venue(db_session, ticker, venue):
    with pytest.raises(ValidationError, match="ticker="):
        ins.create_listing(db_session, ticker=ticker, venue=venue, currency="EUR", instrument_type=InstrumentType.STOCK,
                           instrument_type_source="test")
    ok = ins.create_listing(db_session, ticker=ticker, venue={"SAP.DE": "XETR", "SAN.PA": "XPAR", "SHEL.L": "XLON"}[ticker],
                            currency="GBp" if ticker == "SHEL.L" else "EUR", instrument_type=InstrumentType.STOCK,
                            instrument_type_source="test")
    assert ok.calendar == ok.exchange and (ok.price_scale == 0.01) == (ticker == "SHEL.L")


def test_move_listing_between_european_venues_needs_the_target_suffix(reg):
    s, r, _ = reg
    old, _ = _auto(s, r, "SAP.DE")
    old.security_id = ins.ensure_security(s, name="SAP (synthetic)", source="test").id
    s.flush()
    with pytest.raises(ValidationError, match="ticker=SAP.F"):
        ins.move_listing(s, old, venue="XFRA", currency="EUR", effective=date(2020, 6, 1), source="notice (synthetic)")


# --- a run: pence, six currencies into BRL, rules_v6 against rules_v5 ---------------------------------------------------------

CCY = {"SHL": ("GBP", "XLON", 0.01), "MCP": ("EUR", "XPAR", 1.0), "NES": ("CHF", "XSWX", 1.0), "VOL": ("SEK", "XSTO", 1.0),
       "EQN": ("NOK", "XOSL", 1.0), "NOV": ("DKK", "XCSE", 1.0)}


class SynthEurope(DataProvider):
    """Bars on each listing's calendar, plus what Yahoo adds: a zero-volume filler on 2025-12-25 and a stale flat zero-volume bar."""

    code, name = "yahoo", "Yahoo (synthetic Europe)"

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_bars(self, provider_symbol, frequency, start, end):
        venue = CCY[provider_symbol][1]
        lo, hi = pd.Timestamp(start), pd.Timestamp(end)
        idx = expected_sessions(venue, lo, hi)[0]
        extra = pd.DatetimeIndex(["2025-12-25"], tz="UTC")
        idx = idx.union(extra[(extra >= idx.min()) & (extra <= pd.Timestamp(hi, tz="UTC"))] if len(idx) else extra).rename("ts")
        rng = np.random.default_rng(sum(map(ord, provider_symbol)))
        base = 2000.0 if provider_symbol == "SHL" else 100.0                 # London in PENCE
        c = pd.Series(base * np.exp(np.cumsum(rng.normal(0.0003, 0.008, len(idx)))), index=idx)
        vol = np.full(len(idx), 1e5)
        filler = idx == pd.Timestamp("2025-12-25", tz="UTC")
        c[filler] = np.nan
        c = c.ffill()
        vol[filler] = 0.0
        hl = np.where(filler, 1.0, 1.01)
        div = np.zeros(len(idx))
        if provider_symbol == "SHL":
            div[len(idx) // 2] = 25.0                                        # 25 pence
        return pd.DataFrame({"open": c, "high": c * hl, "low": c / hl, "close": c, "adj_close": np.nan, "volume": vol,
                             "dividends": div, "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]


@pytest.fixture
def world(db_session):
    s = db_session
    prov = ProviderRow(code="yahoo", name="Yahoo (synthetic Europe)")
    s.add(prov)
    s.flush()
    for sym, (ccy, venue, scale) in CCY.items():
        s.add(Asset(symbol=sym, asset_class=AssetClass.EQUITY.value, currency=ccy, exchange=venue, calendar=venue,
                    price_scale=scale, provider_id=prov.id, provider_symbol=sym))
    s.flush()
    fake = FakeSeriesProvider()
    days = pd.bdate_range("2024-12-01", "2026-06-30")
    fake.data["1"] = pd.Series(np.linspace(5.0, 5.5, len(days)), index=days)               # USD/BRL
    fake.data["PTAX:EUR"] = pd.Series(np.linspace(6.0, 6.4, len(days)), index=days)
    fake.data["PTAX:GBP"] = pd.Series(np.linspace(7.0, 7.4, len(days)), index=days)
    fake.data["PTAX:CHF"] = pd.Series(np.linspace(6.2, 6.6, len(days)), index=days)
    fake.data["DEXSDUS"] = pd.Series(np.linspace(10.0, 9.5, len(days)), index=days)        # SEK per USD
    fake.data["DEXNOUS"] = pd.Series(np.linspace(10.5, 10.0, len(days)), index=days)
    fake.data["DEXDNUS"] = pd.Series(np.linspace(7.0, 6.6, len(days)), index=days)
    add_series(s, "USDBRL_PTAX", "1", "brl_per_unit", "D")
    add_series(s, "EURBRL_PTAX", "PTAX:EUR", "brl_per_unit", "D")
    add_series(s, "GBPBRL_PTAX", "PTAX:GBP", "brl_per_unit", "D")
    add_series(s, "CHFBRL_PTAX", "PTAX:CHF", "brl_per_unit", "D")
    for sid in ("DEXSDUS", "DEXNOUS", "DEXDNUS"):
        add_series(s, f"FRED:{sid}", sid, "units_per_usd", "D")
    registry = ProviderRegistry([SynthEurope(), fake])
    return SimpleNamespace(s=s, svc=MarketDataService(s, registry, today=date(2026, 7, 1)), fake=fake)


def cfg(assets, currency="BRL", start=date(2025, 12, 15), end=date(2026, 1, 30)):
    return BacktestConfig(assets=assets, strategy="BUY_AND_HOLD", start_date=start, end_date=end, initial_capital=1_000_000,
                          commission=0.001, slippage=0.0005, currency=currency, risk_free=0.0, fractional_shares=True)


def run(w, assets, rules=None, currency="BRL"):
    return BacktestRunner(w.s, w.svc, execution_rules=rules).run(cfg(assets, currency), persist=False)


def codes(out):
    return {x["code"] for x in out.warnings}


def test_six_currencies_convert_to_brl_through_the_right_routes(world):
    out = run(world, list(CCY))
    conv = out.backtest.data_snapshot["currency"]["conversions"]
    assert conv["SHL"]["transformation"] == "GBPBRL_PTAX" and conv["MCP"]["transformation"] == "EURBRL_PTAX"
    assert conv["NES"]["transformation"] == "CHFBRL_PTAX"
    assert conv["VOL"]["transformation"] == "1/FRED:DEXSDUS x USDBRL_PTAX"
    assert conv["EQN"]["transformation"] == "1/FRED:DEXNOUS x USDBRL_PTAX"
    assert conv["NOV"]["transformation"] == "1/FRED:DEXDNUS x USDBRL_PTAX"
    assert {"yahoo_eu_caveats", "market_rules_not_modelled", "license"} <= codes(out)


def test_pence_are_scaled_to_gbp_before_conversion_and_the_scale_is_recorded_and_warned(world):
    out = run(world, ["SHL"], currency="GBP")
    assert "price_scale" in codes(out)
    msg = next(x["message"] for x in out.warnings if x["code"] == "price_scale")
    assert "0.01" in msg and "GBP" in msg
    raw = world.svc.load_bars(world.s.query(Asset).filter_by(symbol="SHL").one(), Frequency.D1, date(2025, 12, 15), date(2026, 1, 30))
    assert raw["close"].iloc[0] > 1000                                                     # stored as delivered: pence
    got = world.svc.get_bars(world.s.query(Asset).filter_by(symbol="SHL").one(), Frequency.D1, date(2025, 12, 15),
                             date(2026, 1, 30))
    assert got["close"].iloc[0] == pytest.approx(raw["close"].iloc[0] * 0.01) and got.attrs["price_scale"] == 0.01
    assert got["volume"].tolist() == raw["volume"].tolist()                               # volume is never scaled
    pos = out.engine.timeseries["equity"]
    assert pos.iloc[0] == pytest.approx(1_000_000, rel=0.01) and abs(pos.iloc[-1] / pos.iloc[0] - 1) < 0.3   # not x100 / x0.01
    mc = world.s.query(Asset).filter_by(symbol="SHL").one()
    pre = world.svc.load_bars(mc, Frequency.D1, date(2025, 12, 15), date(2026, 1, 30))
    scaled_div = world.svc.get_bars(mc, Frequency.D1, date(2025, 12, 15), date(2026, 1, 30))["dividends"]
    assert scaled_div.sum() == pytest.approx(pre["dividends"].sum() * 0.01)


def test_rules_v6_withholds_the_european_filler_and_rules_v5_rerun_reads_the_bars_it_always_read(world):
    v6 = run(world, ["MCP", "SHL"], rules=xr.RULES_V6)        # explicit since engine 0.14.0 (default rules_v7)
    assert v6.backtest.data_snapshot["execution_rules"]["version"] == xr.RULES_V6
    days6 = {d.date().isoformat() for d in v6.engine.timeseries.index}
    assert "2025-12-25" not in days6                                                       # the Christmas filler is withheld
    dq = " ".join(x["message"] for x in v6.warnings if x["code"] == "data_quality")
    assert "2025-12-25" in dq and "WITHHELD" in dq
    v5 = run(world, ["MCP", "SHL"], rules=xr.RULES_V5)
    assert v5.backtest.data_snapshot["execution_rules"]["version"] == xr.RULES_V5
    assert "2025-12-25" in {d.date().isoformat() for d in v5.engine.timeseries.index}      # a rerun of an old run: unchanged
    again = run(world, ["MCP", "SHL"], rules=xr.RULES_V5)
    pd_ = pytest.importorskip("pandas").testing
    pd_.assert_frame_equal(v5.engine.timeseries, again.engine.timeseries, check_exact=True)
