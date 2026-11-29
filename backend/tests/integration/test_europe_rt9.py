"""Audit rt9 (B3.5.2 Europe via Yahoo, 2026-10-17): the reproductions R1-R11 turned into INVERTED regressions (each asserts the FIXED
behaviour). Fake providers, synthetic data, no network."""

from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lmf_quant.api.schemas import AssetCreate
from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import DataQualityError, ProviderError, ValidationError
from lmf_quant.data import calendars as C
from lmf_quant.data.calendars import expected_sessions
from lmf_quant.data.providers.base import AssetInfo, DataProvider, ProviderCapabilities
from lmf_quant.data.providers.yahoo import YAHOO_EXCHANGE_TO_MIC
from lmf_quant.data.quality import grave_data_errors, spliced_series, suspension_alert
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import Asset
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services import assets as A
from lmf_quant.services.assets import register_asset
from tests.integration import test_eu_registration as T
from tests.integration.test_eu_registration import reg  # noqa: F401  (fixture)

pytestmark = pytest.mark.integration
V5, V6 = xr.suspension_calendars(xr.RULES_V5), xr.suspension_calendars(xr.RULES_V6)


def flat(days, close, vol):
    idx = pd.DatetimeIndex(pd.to_datetime(days), tz="UTC", name="ts")
    c = np.asarray(close, dtype=float)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "adj_close": np.nan, "volume": np.asarray(vol, dtype=float),
                         "dividends": 0.0, "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]


# --- R1 / L1 / L3: the repeated-price filler never lives inside a close-only stretch; tolerance; honest text -----------------

def test_R1_unchanged_close_inside_a_close_only_stretch_is_kept_and_does_not_depend_on_the_frame_start():
    days = [d.date().isoformat() for d in expected_sessions("XLON", "1995-03-01", "1995-03-10")[0]]
    close = [100.0, 100.25, 100.25, 100.5, 100.5, 100.75, 101.0, 101.0][:len(days)]
    bars = flat(days, close, [0] * len(days))
    kept, rec = C.withhold_suspension_bars(bars, "XLON", V6)
    assert rec["withheld"] == 0 and len(kept) == len(days)                       # nothing deleted
    assert rec["close_only"]["bars"] == len(days) and rec["close_only"]["runs"][0][2] == len(days)
    assert kept[["open", "high", "low"]].isna().all().all() and kept["close"].tolist() == close[:len(days)]
    assert bars[["open", "high", "low"]].notna().all().all()                     # the input frame is not mutated
    cut_kept, _ = C.withhold_suspension_bars(bars.iloc[2:], "XLON", V6)          # the frame starts mid-stretch: same decision
    assert set(cut_kept.index) == set(bars.index[2:])


def test_R1_stale_filler_text_does_not_claim_nothing_traded_and_a_real_halt_is_still_withheld():
    days = [d.date().isoformat() for d in expected_sessions("XPAR", "2020-03-02", "2020-03-13")[0]]
    c = np.array([50.0, 51, 52, 52, 52, 52, 53, 54, 55, 56][:len(days)])
    vol = np.where(np.arange(len(days)) < 3, 1e5, 0.0)
    vol[6:] = 1e5
    m = (vol > 0)
    b = pd.DataFrame({"open": c, "high": c * np.where(m, 1.01, 1.0), "low": c / np.where(m, 1.01, 1.0), "close": c,
                      "adj_close": np.nan, "volume": vol, "dividends": 0.0, "split_ratio": 1.0},
                     index=pd.DatetimeIndex(pd.to_datetime(days), tz="UTC", name="ts"))[BAR_COLUMNS]
    kept, rec = C.withhold_suspension_bars(b, "XPAR", V6)
    assert rec["withheld"] == 3 and rec["stale_only"] is True and rec["close_only"] is None
    txt = suspension_alert(rec)
    assert "nothing traded" not in txt and "NOT VERIFIED" in txt and "repeats the previous bar's" in txt


def test_R8_float_noise_in_a_repeated_close_does_not_defeat_the_stale_rule():
    days = [d.date().isoformat() for d in expected_sessions("XPAR", "2020-03-02", "2020-03-06")[0]]
    idx = pd.DatetimeIndex(pd.to_datetime(days), tz="UTC", name="ts")
    c = np.array([50.0, 50.0 + 1e-9, 50.0 + 1e-9, 51.0, 52.0])
    m = np.array([1, 0, 0, 1, 1.0])
    b = pd.DataFrame({"open": c, "high": c * (1 + 0.02 * m), "low": c * (1 - 0.02 * m), "close": c, "adj_close": np.nan,
                      "volume": 1e5 * m, "dividends": 0.0, "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]
    kept, rec = C.withhold_suspension_bars(b, "XPAR", V6)
    assert len(kept) == 3 and rec["withheld"] == 2                              # both noisy repeats are fillers now


# --- R2 / L2: bars WITH volume on non-sessions inside the low-confidence span are kept and reported ---------------------------

def test_R2_volume_bar_on_a_library_holiday_in_the_low_confidence_span_is_kept_under_v6_with_an_alert():
    cl = xr.closure_calendars
    days = ["1997-04-30", "1997-05-01", "1997-05-02", "1997-05-04"]          # 05-01: library holiday; 05-04: Sunday filler (no volume)
    idx = pd.DatetimeIndex(pd.to_datetime(days), tz="UTC", name="ts")
    b = pd.DataFrame({"open": [50, 51, 52.0, 52], "high": [51, 53, 53.0, 52], "low": [49, 50, 51.0, 52], "close": [50.5, 52.5, 52.0, 52],
                      "adj_close": np.nan, "volume": [1e6, 8e5, 1e6, 0], "dividends": 0.0, "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]
    k6, r6 = C.withhold_non_session_bars(b, "XAMS", cl(xr.RULES_V6))
    assert "1997-05-01" in [d.date().isoformat() for d in k6.index]               # a real-looking trading day is NOT deleted
    assert r6["kept_low_confidence"] == ["1997-04-30", "1997-05-01"]            # Queen's Day and Labour Day, both with volume
    assert r6["withheld"] == 1 and r6["dates"] == ["1997-05-04"]
    from lmf_quant.data.quality import non_session_alert

    assert "KEPT" in non_session_alert(r6) and "low-confidence" in non_session_alert(r6)
    k5, r5 = C.withhold_non_session_bars(b, "XAMS", cl(xr.RULES_V5))
    assert r5 is None and len(k5) == 4                                               # rules_v5: untouched
    after = pd.DataFrame(b.iloc[[1]].to_numpy(), columns=b.columns,
                         index=pd.DatetimeIndex(["2010-05-01"], tz="UTC", name="ts"))           # past the span: withheld as ever
    assert C.withhold_non_session_bars(after, "XAMS", cl(xr.RULES_V6))[1]["withheld"] == 1


# --- R3 / R3b / M3 / M4: close-only data in a run -----------------------------------------------------------------------------

class CloseOnly(DataProvider):
    code, name = "yahoo", "Yahoo (synthetic close-only)"

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_bars(self, s, frequency, start, end):
        cal = {"NES": "XSWX", "STX": "XSWX"}[s]
        idx = expected_sessions(cal, pd.Timestamp(start), pd.Timestamp(end))[0].rename("ts")
        rng = np.random.default_rng(7 if s == "NES" else 9)
        c = pd.Series(40 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, len(idx)))), index=idx).round(2)
        real = np.asarray(idx >= pd.Timestamp("1999-04-01", tz="UTC"))       # close-only until 1999-03-31, real bars after
        hl = np.where(real, 1.01, 1.0)
        return pd.DataFrame({"open": c, "high": c * hl, "low": c / hl, "close": c, "adj_close": np.nan,
                             "volume": np.where(real, 1e5, 0.0), "dividends": 0.0, "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]


@pytest.fixture
def cw(db_session):
    s = db_session
    p = ProviderRow(code="yahoo", name="Yahoo (synthetic close-only)")
    s.add(p)
    s.flush()
    s.add(Asset(symbol="NES", asset_class="equity", currency="CHF", exchange="XSWX", calendar="XSWX", price_scale=1.0,
                provider_id=p.id, provider_symbol="NES"))
    s.add(Asset(symbol="STX", asset_class="index", currency="CHF", exchange="ZRH", calendar=None, timezone="Europe/Zurich",
                price_scale=1.0, provider_id=p.id, provider_symbol="STX"))
    s.flush()
    return SimpleNamespace(s=s, svc=MarketDataService(s, ProviderRegistry([CloseOnly()]), today=date(1999, 12, 31)))


def _cfg(assets, strategy="BUY_AND_HOLD", execution="next_open", benchmark=None, **kw):
    return BacktestConfig(assets=assets, strategy=strategy, start_date=date(1998, 6, 1), end_date=date(1999, 9, 30),
                          initial_capital=1_000_000, commission=0.001, slippage=0.0005, currency="CHF", risk_free=0.0,
                          fractional_shares=True, execution=execution, benchmark=benchmark, **kw)


def test_R3_a_next_open_run_across_close_only_bars_is_stopped_and_next_close_runs_with_a_strong_warning(cw):
    with pytest.raises(DataQualityError) as err:
        BacktestRunner(cw.s, cw.svc).run(_cfg(["NES"]), persist=False)
    assert "close_only_history" in str(err.value) and "next_close" in str(err.value)
    out = BacktestRunner(cw.s, cw.svc).run(_cfg(["NES"], execution="next_close"), persist=False)
    w = [x for x in out.warnings if x["code"] == "close_only_history"]
    assert len(w) == 1 and w[0]["level"] == "warning" and "NOT DATA" in w[0]["message"] and "UNKNOWN" in w[0]["message"]
    dq = " ".join(x["message"] for x in out.warnings if x["code"] == "data_quality")
    assert "CLOSE-ONLY" in dq
    rec = out.backtest.data_snapshot["assets"][0]
    assert rec["close_only"]["bars"] > 200 and out.engine.orders.shape[0] >= 1
    assert pd.Timestamp(out.engine.orders["exec_ts"].iloc[0]).date() <= date(1998, 6, 3)         # filled at the (real) close
    # the override runs next_open on the data as served: the order WAITS for the first real open - said, not silent
    ov = BacktestRunner(cw.s, cw.svc).run(_cfg(["NES"], data_quality_override=True), persist=False)
    assert {"close_only_history", "data_quality_grave"} <= {x["code"] for x in ov.warnings}
    assert pd.Timestamp(ov.engine.orders["exec_ts"].iloc[0]).date() >= date(1999, 4, 1)
    # a frame that is close-only from end to end publishes no open at all: the pre-existing refusal says so
    with pytest.raises(ValidationError, match="publishes no open price"):
        BacktestRunner(cw.s, cw.svc).run(_cfg(["NES"]).model_copy(update={"end_date": date(1998, 12, 30)}), persist=False)


def test_R3_high_low_strategy_gets_no_signal_on_close_only_bars_not_a_degenerate_one(cw):
    out = BacktestRunner(cw.s, cw.svc).run(_cfg(["NES"], strategy="BREAKOUT", execution="next_close"), persist=False)
    assert "close_only_history" in {x["code"] for x in out.warnings}
    assert out.engine.orders.shape[0] == 0 or pd.Timestamp(out.engine.orders["exec_ts"].min()).date() >= date(1999, 4, 1)


def test_R3b_an_index_without_a_calendar_gets_the_european_caveat_and_calendar_unavailable_as_asset_and_as_benchmark(cw):
    as_asset = BacktestRunner(cw.s, cw.svc).run(_cfg(["STX"], execution="next_close"), persist=False)
    codes = {x["code"] for x in as_asset.warnings}
    assert {"yahoo_eu_caveats", "calendar_unavailable"} <= codes
    as_bench = BacktestRunner(cw.s, cw.svc).run(_cfg(["NES"], execution="next_close", benchmark="STX"), persist=False)
    msgs = {x["code"]: x["message"] for x in as_bench.warnings}
    assert "calendar_unavailable" in msgs and "benchmark:STX" in msgs["calendar_unavailable"]
    assert "STX" in msgs["yahoo_eu_caveats"] or "benchmark:STX" in msgs["yahoo_eu_caveats"]


def test_R11_the_volume_of_close_only_bars_is_unknown_not_zero_for_adv(cw):
    cfg = _cfg(["NES"], execution="next_close", universe={"rebalance": "M", "filters": [
        {"criterion": "adv", "op": ">=", "value": 0.0, "window": 20}]}, portfolio={"method": "equal_weight", "rebalance": "M"})
    out = BacktestRunner(cw.s, cw.svc).run(cfg, persist=False)
    codes = {x["code"] for x in out.warnings}
    assert "close_only_volume_unknown" in codes and "backfill_volume_unavailable" not in codes
    sel = out.backtest.data_snapshot["universe"]["selections"]
    assert sel and all(not x["members"] for x in sel if x["date"][:10] < "1999-04-30")    # ADV is NaN on windows reaching a close-only bar


def test_caveat_names_the_rule_of_the_run_not_the_current_one():
    from lmf_quant.data.data_tier import eu_caveat

    assert "rules_v6" in eu_caveat("rules_v6") and "NOTHING of this is handled" not in eu_caveat("rules_v6")
    old = eu_caveat("rules_v5")
    assert "under rules_v5 NOTHING of this is handled" in old and "withheld by the platform under rules_v6" not in old


# --- M1 / M2 / M5 / L5 / L6: identity ----------------------------------------------------------------------------------------------

def test_R4_the_catalog_listing_is_the_twin_of_its_yahoo_spelling(reg):
    s, r, _ = reg
    cat = Asset(symbol="IWDA", asset_class="etf", currency="USD", exchange="XLON", calendar="XLON", price_scale=1.0)
    other = Asset(symbol="IWDA", asset_class="etf", currency="EUR", exchange="XAMS", calendar="XAMS", price_scale=1.0)
    s.add_all([cat, other])
    s.flush()
    a, merged = register_asset(s, AssetCreate(symbol="IWDA", exchange="XLON", provider_symbol="IWDA.L"), r)
    assert merged and a.id == cat.id and a.symbol == "IWDA"                         # merged, not a duplicate "IWDA.L"
    b, merged2 = register_asset(s, AssetCreate(symbol="IWDA.L"), r)
    assert merged2 and b.id == cat.id
    assert s.query(Asset).filter(Asset.symbol.like("IWDA%")).count() == 2            # the catalog listing + the Amsterdam homonym
    assert [x.provider_symbol for x in s.query(A.AssetSource).filter(A.AssetSource.asset_id == cat.id)] == ["IWDA.L"]


def test_a_twin_in_another_unit_is_never_merged(reg):
    s, r, _ = reg
    s.add(Asset(symbol="VUKE", asset_class="etf", currency="GBP", exchange="XLON", calendar="XLON", price_scale=0.01))
    s.flush()
    with pytest.raises(ValidationError, match="price_scale"):
        register_asset(s, AssetCreate(symbol="VUKE", exchange="XLON", provider_symbol="VUKE.L"), r)


def test_R9_a_platform_symbol_with_a_contradicting_european_suffix_is_refused(reg):
    s, r, _ = reg
    with pytest.raises(ValidationError, match="ticker=SHEL.AS"):
        register_asset(s, AssetCreate(symbol="SHEL.L", provider_symbol="SHELL.AS"), r)
    assert s.query(Asset).count() == 0
    real, merged = register_asset(s, AssetCreate(symbol="SHEL.L"), r)               # the real London line is not blocked
    assert real.exchange == "XLON" and not merged


def test_R5_a_nordic_index_is_refused_whatever_currency_yahoo_reports(reg, monkeypatch):
    s, r, _ = reg
    monkeypatch.setitem(T.PROBE, "^OMXH25", ("NIM", None, "INDEX", AssetClass.INDEX, "America/New_York"))
    with pytest.raises(ValidationError, match="Nasdaq Nordic"):
        register_asset(s, AssetCreate(symbol="^OMXH25", currency="EUR"), r)
    ok, _ = register_asset(s, AssetCreate(symbol="^OMXH25", currency="EUR", exchange="XHEL"), r)
    assert (ok.exchange, ok.calendar) == ("XHEL", "XHEL")


def test_R6_a_declared_european_venue_never_replaces_a_venue_the_provider_reports(reg, monkeypatch):
    s, r, _ = reg
    monkeypatch.setitem(T.PROBE, "^GDAXI", ("GER", "EUR", "INDEX", AssetClass.INDEX, "Europe/Berlin"))
    monkeypatch.setitem(T.PROBE, "AAPL", ("NMS", "USD", "EQUITY", AssetClass.EQUITY, "America/New_York"))
    with pytest.raises(ValidationError, match="a known venue is never replaced"):
        register_asset(s, AssetCreate(symbol="^GDAXI", exchange="XFRA"), r)
    with pytest.raises(ValidationError, match="a known venue is never replaced"):
        register_asset(s, AssetCreate(symbol="AAPL", exchange="XLON", provider_symbol="AAPL"), r)
    f, _ = register_asset(s, AssetCreate(symbol="^FTSE", exchange="XLON"), r)        # FGI is not a venue: the declaration is a note
    assert "did not confirm" in f.metadata_["registration_notes"][0]["message"]


def test_R7_fukuoka_dot_f_keeps_its_behaviour_from_before_europe(reg, monkeypatch):
    s, r, _ = reg
    monkeypatch.setitem(T.PROBE, "8354.F", ("FKA", "JPY", "EQUITY", AssetClass.EQUITY, "Asia/Tokyo"))
    assert A.eu_listing("8354.F") is None
    assert A.choose_provider(AssetCreate(symbol="8354.F"), r)[1]["how"] != A.EU_AUTO_HOW
    a, _ = register_asset(s, AssetCreate(symbol="8354.F"), r)
    assert (a.symbol, a.exchange, a.calendar, a.currency) == ("8354.F", "FKA", None, "JPY")   # an unknown venue, as before
    assert "FKA" not in YAHOO_EXCHANGE_TO_MIC
    fra, _ = register_asset(s, AssetCreate(symbol="SAP.F"), r)                         # the real Frankfurt line still works
    assert fra.exchange == "XFRA"


# --- H1: spliced series --------------------------------------------------------------------------------------------------------------

class Alternating(DataProvider):
    code, name = "yahoo", "Yahoo (synthetic ULVR-like)"

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_bars(self, s, frequency, start, end):
        idx = expected_sessions("XLON", pd.Timestamp(start), pd.Timestamp(end))[0].rename("ts")
        rng = np.random.default_rng(3)
        c = 1000 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, len(idx))))
        other = np.zeros(len(idx), dtype=bool)
        for k in range(20, len(idx) - 40, 37):          # ~every 37 sessions, a 3-session stretch of ANOTHER series (x 1/52)
            other[k:k + 3] = True
        c = pd.Series(np.where(other, c / 52.0, c), index=idx)
        return pd.DataFrame({"open": c, "high": c * 1.01, "low": c / 1.01, "close": c, "adj_close": np.nan, "volume": 1e5,
                             "dividends": 0.0, "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]


@pytest.fixture
def ulv(db_session):
    s = db_session
    p = ProviderRow(code="yahoo", name="Yahoo (synthetic ULVR-like)")
    s.add(p)
    s.flush()
    s.add(Asset(symbol="ULV", asset_class="equity", currency="GBP", exchange="XLON", calendar="XLON", price_scale=1.0,
                provider_id=p.id, provider_symbol="ULV"))
    s.flush()
    return SimpleNamespace(s=s, svc=MarketDataService(s, ProviderRegistry([Alternating()]), today=date(1999, 12, 31)))


def _ucfg(**kw):
    return BacktestConfig(assets=["ULV"], strategy="BUY_AND_HOLD", start_date=date(1995, 1, 3), end_date=date(1997, 8, 1),
                          initial_capital=1_000_000, commission=0.001, slippage=0.0005, currency="GBP", risk_free=0.0,
                          fractional_shares=True, **kw)


def test_R10_a_series_alternating_between_two_price_levels_stops_a_new_run(ulv):
    with pytest.raises(DataQualityError) as err:
        BacktestRunner(ulv.s, ulv.svc).run(_ucfg(), persist=False)
    assert "spliced_series" in str(err.value) and "ULV" in str(err.value)
    out = BacktestRunner(ulv.s, ulv.svc).run(_ucfg(data_quality_override=True), persist=False)
    assert "data_quality_grave" in {x["code"] for x in out.warnings}                   # the override runs it, loudly
    # a period that does not cross the stretch (before the first alternation) is not blocked: errors are dated
    early = BacktestConfig(assets=["ULV"], strategy="BUY_AND_HOLD", start_date=date(1995, 1, 3), end_date=date(1995, 1, 20),
                           initial_capital=1_000_000, commission=0.001, slippage=0.0005, currency="GBP", risk_free=0.0,
                           fractional_shares=True)
    assert BacktestRunner(ulv.s, ulv.svc).run(early, persist=False) is not None


def test_spliced_series_criterion_is_robust_a_single_crash_and_recovery_or_real_splits_are_not_flagged():
    idx = pd.bdate_range("2020-01-01", periods=300, tz="UTC", name="ts")
    px = pd.Series(100.0, index=idx)
    px.iloc[100:] = 40.0                                         # one -60% crash, never reversed
    px.iloc[150:] = 90.0                                         # recovers in a single +125% jump (a second jump)
    bars = pd.DataFrame({"close": px, "split_ratio": 1.0, "dividends": 0.0, "volume": 1e5})
    assert spliced_series(bars) == [] and not [e for e in grave_data_errors(bars) if e["type"] == "spliced_series"]
    two = px.copy()
    two.iloc[200:203] = 90.0 / 3.3                               # ONE moderate excursion pair (x3.3) is below both thresholds
    assert spliced_series(pd.DataFrame({"close": two, "split_ratio": 1.0, "dividends": 0.0})) == []
    strong = px.copy()
    strong.iloc[200:203] = 90.0 / 52                             # ONE excursion of x52 that is back within days is a splice
    assert len(spliced_series(pd.DataFrame({"close": strong, "split_ratio": 1.0, "dividends": 0.0}))) == 2


# --- L4: the provider ---------------------------------------------------------------------------------------------------------------

def test_L4_http_404_is_not_found_not_an_upstream_failure(monkeypatch):
    from lmf_quant.data.providers import yahoo as Y

    class T404:
        history_metadata = None

        def __init__(self, s):
            pass

        def history(self, **kw):
            raise RuntimeError("HTTP Error 404: ")

    monkeypatch.setattr(Y.yf, "Ticker", T404)
    assert Y.YahooFinanceProvider(rate_limit_per_minute=1000).fetch_asset_info("ROG.SW") is None


def test_L4_an_empty_yahoo_answer_for_a_recent_range_is_not_recorded_as_coverage(db_session):
    class Empty(DataProvider):
        code, name = "yahoo", "Yahoo (empty)"
        calls = 0

        @property
        def capabilities(self):
            return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

        def fetch_bars(self, s, frequency, start, end):
            Empty.calls += 1
            from lmf_quant.data.schema import empty_bars

            return empty_bars()

    s = db_session
    p = ProviderRow(code="yahoo", name="Yahoo (empty)")
    s.add(p)
    s.flush()
    a = Asset(symbol="ZZZ.L", asset_class="equity", currency="GBP", exchange="XLON", calendar="XLON", price_scale=1.0,
              provider_id=p.id, provider_symbol="ZZZ.L", listed_at=date(2010, 1, 4))
    s.add(a)
    s.flush()
    svc = MarketDataService(s, ProviderRegistry([Empty()]), today=date(2026, 10, 17))
    first = svc.ensure_bars(a, Frequency.D1, date(2026, 9, 1), date(2026, 9, 30))
    again = svc.ensure_bars(a, Frequency.D1, date(2026, 9, 1), date(2026, 9, 30))
    assert first.empty_ranges and again.empty_ranges and Empty.calls == 2           # asked again: not covered
    before = svc.ensure_bars(a, Frequency.D1, date(2009, 1, 5), date(2009, 3, 31))   # before the first trade: the empty answer is true
    again2 = svc.ensure_bars(a, Frequency.D1, date(2009, 1, 5), date(2009, 3, 31))
    assert not before.empty_ranges and not again2.downloaded_ranges and Empty.calls == 3


# --- L9: quotation unit ------------------------------------------------------------------------------------------------------------------

class UnitYahoo(DataProvider):
    code, name = "yahoo", "Yahoo (unit)"
    rebase_overlap_bars = 5
    rebase_tolerance = 0.005

    def __init__(self, label="GBp", level=2000.0):
        self.label, self.level = label, level

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_bars(self, s, frequency, start, end):
        idx = pd.bdate_range(start, end, tz="UTC", name="ts")
        c = pd.Series(self.level, index=idx)
        df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c / 1.01, "close": c, "adj_close": np.nan, "volume": 1e5,
                           "dividends": 0.0, "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]
        df.attrs["provider_currency"] = self.label
        return df


def _london(s):
    p = ProviderRow(code="yahoo", name="Yahoo (unit)")
    s.add(p)
    s.flush()
    a = Asset(symbol="SHL.L", asset_class="equity", currency="GBP", exchange="XLON", calendar="XLON", price_scale=0.01,
              provider_id=p.id, provider_symbol="SHL.L", listed_at=date(2000, 1, 3))
    s.add(a)
    s.flush()
    return a


def test_L9_a_currency_label_that_changes_the_unit_stops_the_download(db_session):
    a = _london(db_session)
    svc = MarketDataService(db_session, ProviderRegistry([UnitYahoo("GBP")]), today=date(2026, 10, 17))
    with pytest.raises(ProviderError, match="UNIT/CURRENCY CHANGE"):
        svc.ensure_bars(a, Frequency.D1, date(2026, 9, 1), date(2026, 9, 10))
    assert svc.load_bars(a, Frequency.D1, date(2026, 9, 1), date(2026, 9, 10)).empty            # nothing was stored
    ok = MarketDataService(db_session, ProviderRegistry([UnitYahoo("GBp")]), today=date(2026, 10, 17))
    assert ok.ensure_bars(a, Frequency.D1, date(2026, 9, 1), date(2026, 9, 10)).rows_written > 0


def test_L9_a_x100_move_of_the_overlap_is_a_unit_change_never_a_silent_rebase(db_session):
    a = _london(db_session)
    MarketDataService(db_session, ProviderRegistry([UnitYahoo("GBp", 2000.0)]), today=date(2026, 10, 17)).ensure_bars(
        a, Frequency.D1, date(2026, 9, 1), date(2026, 9, 10))
    flipped = MarketDataService(db_session, ProviderRegistry([UnitYahoo("GBp", 20.0)]), today=date(2026, 10, 17))
    with pytest.raises(ProviderError, match="UNIT CHANGE"):
        flipped.ensure_bars(a, Frequency.D1, date(2026, 9, 1), date(2026, 9, 25))
    bars = flipped.load_bars(a, Frequency.D1, date(2026, 9, 1), date(2026, 9, 25))
    assert bars["close"].max() == 2000.0 or bars["close"].max() == 2000.0 * 1.0 and (bars["close"] > 1000).all()   # untouched


# --- L8 / L12 -----------------------------------------------------------------------------------------------------------------------

def test_L8_the_adjusted_close_alert_of_a_pence_line_names_the_possible_unit_cause(db_session):
    a = _london(db_session)
    svc = MarketDataService(db_session, ProviderRegistry([UnitYahoo("GBp")]), today=date(2026, 10, 17))
    idx = pd.bdate_range("2026-01-05", periods=60, tz="UTC", name="ts")
    c = pd.Series(2000.0, index=idx)
    bars = pd.DataFrame({"open": c, "high": c * 1.01, "low": c / 1.01, "close": c, "adj_close": c * 0.7, "volume": 1e5,
                         "dividends": 0.0, "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]
    bars.loc[idx[30], "dividends"] = 30.0
    q = svc.quality(a, Frequency.D1, date(2026, 1, 5), date(2026, 3, 31), bars=bars, persist=False)
    txt = " ".join(q.warnings)
    assert "divided by 100" in txt and "NOT VERIFIED" in txt


def test_L12_one_table_drives_the_european_suffixes_codes_venues_and_caveat_set():
    from lmf_quant.data.data_tier import EU_VENUES
    from lmf_quant.services.instruments import _EU_YAHOO_SUFFIX_MIC

    table = C.EUROPE_YAHOO
    assert set(table) == C.EUROPE_CALENDARS == EU_VENUES == A.EU_VENUES
    for mic, (suffix, code) in table.items():
        assert C.VENUES[mic].calendar == mic and C.VENUES[mic].timezone.startswith("Europe/")
        assert A.EU_SUFFIX_MIC[suffix] == mic == YAHOO_EXCHANGE_TO_MIC[code] == _EU_YAHOO_SUFFIX_MIC["." + suffix]
    european_codes = {c: m for c, m in YAHOO_EXCHANGE_TO_MIC.items() if m in table}
    assert european_codes == {code: mic for mic, (_, code) in table.items()}
    assert not set(C.EUROPE_UNMAPPED_EXCHANGES) & set(YAHOO_EXCHANGE_TO_MIC)


def test_L10_prices_endpoint_reports_the_price_scale_and_valuation_prices_are_scaled(db_session):
    from lmf_quant.data.adjustments import apply_price_scale

    idx = pd.bdate_range("2026-01-05", periods=3, tz="UTC", name="ts")
    c = pd.Series(2000.0, index=idx)
    bars = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "adj_close": c, "volume": 1e5, "dividends": 0.0,
                         "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]
    assert apply_price_scale(bars, 0.01)["close"].iloc[0] == pytest.approx(20.0)
    import inspect

    from lmf_quant.api.routers import data as data_router
    from lmf_quant.api.routers import fundamentals as fund_router

    assert "price_scale" in inspect.getsource(data_router.prices)
    assert "apply_price_scale" in inspect.getsource(fund_router)
