"""Regression tests of the 2026-10-11 audit of the China portals block (attack tests C1-C9 inverted, plus the H2 /
M / L fixes). No network: trimmed live fixtures (tests/fixtures/cn) and SYNTHETIC payloads where stated."""

from __future__ import annotations

import json
from datetime import date
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError as PydanticValidationError

from lmf_quant.config.settings import Settings
from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import ProviderError
from lmf_quant.data.adjustments import ExRightEvent, apply_ex_right_events, ex_right_factor_check
from lmf_quant.data.data_tier import cn_run_warnings, price_limit_breaches
from lmf_quant.data.providers.cn_portal import PortalClient, SerialThrottle, parse_js_assignment
from lmf_quant.data.providers.sina import SinaProvider, check_equity_code, merge_same_day
from lmf_quant.data.providers.tencent import TencentProvider, rows_to_raw
from lmf_quant.data.schema import BAR_COLUMNS
from tests.unit.test_cn_providers import TABLE, FakeClock, at, routes


def mkprov(today, table=None):
    clock = FakeClock()
    th = SerialThrottle(4.0, clock.clock, clock.sleep)
    h = routes(table or TABLE)
    mk = lambda s: PortalClient(s, throttle=th, transport=httpx.MockTransport(h))  # noqa: E731
    return TencentProvider(client=mk("tencent"), events=SinaProvider(client=mk("sina")), today=today)


# --- C1: an ex-date on the first requested session is applied (download margin) -------------------------------------

def test_c1a_ex_date_on_the_first_requested_bar_is_applied():
    prov = mkprov(date(2016, 6, 30))
    full = prov.fetch_bars("sh600000", Frequency.D1, date(2016, 6, 20), date(2016, 6, 24))
    part = prov.fetch_bars("sh600000", Frequency.D1, date(2016, 6, 23), date(2016, 6, 24))
    assert list(part.index) == list(full.index[-2:])
    assert at(part, "2016-06-23", "split_ratio") == pytest.approx(1.1)
    assert at(part, "2016-06-23", "dividends") == pytest.approx(0.515 / 1.1)
    assert at(part, "2016-06-23", "close") == at(full, "2016-06-23", "close")
    assert part.attrs["event_dates"] == ["2016-06-23"]
    assert part.attrs["provider_lineage"]["fetched_from"] == "2016-05-24"   # 30 days before the requested start


def test_c9_event_without_a_previous_close_is_reported_as_such():
    idx = pd.DatetimeIndex(["2020-01-06", "2020-01-07"], tz="UTC")
    raw = pd.DataFrame({"open": 5.0, "high": 5.0, "low": 5.0, "close": 5.0, "adj_close": np.nan, "volume": 1.0,
                        "dividends": 0.0, "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]
    _, adj = apply_ex_right_events(raw, [ExRightEvent(pd.Timestamp("2020-01-06"), bonus=1.0)])
    assert adj["applied"] == [] and "no raw close before the ex-date" in adj["outside"][0]["why"]


# --- L2 / C8: a short answer that does not reach the requested start ------------------------------------------------

def test_c8_short_answer_not_reaching_from_raises():
    prov = mkprov(date(2016, 6, 30))
    with pytest.raises(ProviderError, match="not the series start"):
        prov.fetch_raw("sh600000", date(2015, 1, 1), date(2016, 6, 24))


def test_short_answer_at_the_series_start_is_accepted():
    prov = mkprov(date(2016, 6, 30))
    raw, rep = prov.fetch_raw("sh600000", date(2015, 1, 1), date(2016, 6, 24), series_start=date(2016, 6, 20))
    assert len(raw) == 5 and rep["series_start"] == "2016-06-20"


# --- M1 / C2: SZSE index codes are not equities ---------------------------------------------------------------------

@pytest.mark.parametrize("code,venue", [("399001", "XSHE"), ("399300", "XSHE"), ("000001", "XSHG"), ("000300", "XSHG")])
def test_c2_index_codes_are_refused(code, venue):
    with pytest.raises(ProviderError, match="not an equity code"):
        check_equity_code(code, venue)


@pytest.mark.parametrize("code,venue", [("600000", "XSHG"), ("688981", "XSHG"), ("900901", "XSHG"),
                                        ("000001", "XSHE"), ("300750", "XSHE"), ("200596", "XSHE")])
def test_equity_codes_are_accepted(code, venue):
    check_equity_code(code, venue)


# --- M4 / C5: an empty or shifted reference proves nothing ---------------------------------------------------------

def test_c5_factor_check_with_nothing_compared_is_inconclusive():
    steps = [{"bar": "2020-01-06", "step": 2.0}]
    assert ex_right_factor_check(steps, {})["within_tolerance"] is None
    shifted = ex_right_factor_check(steps, {"2020-01-01": 1.0, "2020-01-07": 1.5})
    assert shifted["compared"] == 0 and shifted["within_tolerance"] is None and "INCONCLUSIVE" in shifted["note"]
    assert ex_right_factor_check([], {})["within_tolerance"] is True      # no event, nothing to prove


# --- L4 / C6: duplicate rows and several rights issues on one day --------------------------------------------------

def test_c6_duplicate_rows_count_once_and_several_rights_are_unsupported():
    e = ExRightEvent(pd.Timestamp("2020-01-06"), cash=0.5)
    assert merge_same_day([e, e])[0].cash == 0.5
    r1 = ExRightEvent(pd.Timestamp("2020-01-06"), rights=0.2, rights_price=5.0, kind="rights")
    r2 = ExRightEvent(pd.Timestamp("2020-01-06"), rights=0.1, rights_price=8.0, kind="rights")
    m = merge_same_day([r1, r2])[0]
    assert m.unsupported and "several rights" in m.unsupported
    idx = pd.DatetimeIndex(["2020-01-03", "2020-01-06"], tz="UTC")
    raw = pd.DataFrame({"open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "adj_close": np.nan, "volume": 1.0,
                        "dividends": 0.0, "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]
    out, adj = apply_ex_right_events(raw, [m])
    assert adj["applied"] == [] and "several rights" in adj["unsupported"][0]["why"]
    assert out["split_ratio"].tolist() == [1.0, 1.0]


# --- L3 / C7: non-finite numbers ------------------------------------------------------------------------------------

def test_c7_nan_and_infinity_rows_are_invalid():
    rows = [["2016-06-20", "NaN", "17.85", "17.93", "17.75", "96814.95", {}, "0.05", "17250.72"],
            ["2016-06-21", "17.88", "17.78", "Infinity", "17.75", "158528.73", {}, "0.09", "28266.37"]]
    df, rep = rows_to_raw(rows, date(2016, 6, 1), date(2016, 6, 30))
    assert df.empty and rep["invalid"] == ["2016-06-20", "2016-06-21"]
    with pytest.raises(ProviderError, match="not strict JSON"):
        parse_js_assignment('kline_day={"a":NaN}', r"kline_day", "t")


# --- H2(b): a factor step without an event is applied from Sina's factor -------------------------------------------

def _synthetic_table():
    """SYNTHETIC: 600999, no event in the dividend table, a Sina factor step of 1.3 on 2006-05-12 (a reform-like
    consideration); raw close 10.00 -> 7.70 across it."""
    rows = [["2006-05-09", "10.0", "10.0", "10.1", "9.9", "1000", {}, "0", "100"],
            ["2006-05-10", "10.0", "10.0", "10.1", "9.9", "1000", {}, "0", "100"],
            ["2006-05-11", "10.0", "10.0", "10.1", "9.9", "1000", {}, "0", "100"],
            ["2006-05-12", "7.7", "7.7", "7.8", "7.6", "1000", {}, "0", "77"],
            ["2006-05-15", "7.7", "7.75", "7.8", "7.6", "1000", {}, "0", "77.5"]]
    kline = "kline_day=" + json.dumps({"code": 0, "msg": "", "data": {"sh600999": {"day": rows, "qt": {}}}})
    hfq = 'var sh600999hfq={"total":3,"data":[{"d":"2006-05-12","f":"1.3"},{"d":"2000-01-04","f":"1.0"},' \
          '{"d":"1900-01-01","f":"1.0"}]}'
    bonus = ("<html><head><title>X(600999)</title></head><body>"
             "<table id=\"sharebonus_1\"><thead></thead><tbody><tr><td colspan='9'>暂时没有数据！</td></tr></tbody>"
             "</table><table id=\"sharebonus_2\"><tbody><tr><td colspan='11'>暂时没有数据！</td></tr></tbody>"
             "</table></body></html>").encode("gbk")
    return {"newfqkline": kline.encode(), "ShareBonus/stockid/600999": bonus, "sh600999/hfq.js": hfq.encode()}


def test_h2b_reference_factor_step_without_event_is_applied_and_listed():
    prov = mkprov(date(2006, 5, 16), _synthetic_table())
    bars = prov.fetch_bars("sh600999", Frequency.D1, date(2006, 5, 10), date(2006, 5, 15))
    assert at(bars, "2006-05-12", "split_ratio") == pytest.approx(1.3)
    r = at(bars, "2006-05-12", "close") / at(bars, "2006-05-11", "close") - 1
    assert r == pytest.approx(7.7 * 1.3 / 10.0 - 1)                    # +0.1%, not the false -23%
    assert bars.attrs["cn_adjustment"]["derived_from_reference_factor"] == ["2006-05-12"]
    assert "FROM SINA'S FACTOR" in bars.attrs["provider_note"]
    assert bars.attrs["provider_lineage"]["derived_from_reference_factor"] == ["2006-05-12"]


# --- H2(a, c, d) and L1: per-run warnings ---------------------------------------------------------------------------

def _bars(closes, days, div=None):
    idx = pd.DatetimeIndex(days, tz="UTC")
    c = pd.Series(closes, index=idx, dtype="float64")
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "adj_close": np.nan, "volume": 1.0,
                         "dividends": div if div is not None else 0.0, "split_ratio": 1.0})[BAR_COLUMNS]


def test_price_limit_breach_flags_a_missed_adjustment_and_respects_boards_and_dates():
    days = ["2016-06-21", "2016-06-22", "2016-06-23"]
    assert price_limit_breaches("600000", _bars([18.0, 18.0, 16.0], days)) == ["2016-06-23"]   # -11%
    assert price_limit_breaches("600000", _bars([18.0, 18.0, 16.3], days)) == []             # -9.4%
    # a cash dividend lowers the reference: no false alarm
    assert price_limit_breaches("600000", _bars([18.0, 18.0, 15.9], days, [0, 0, 2.0])) == []
    star = ["2021-06-21", "2021-06-22", "2021-06-23"]
    assert price_limit_breaches("688981", _bars([50.0, 50.0, 41.0], star)) == []             # -18% < 20%
    chinext_old = ["2019-06-21", "2019-06-24", "2019-06-25"]
    assert price_limit_breaches("300750", _bars([50.0, 50.0, 44.0], chinext_old)) == ["2019-06-25"]
    early = ["1995-06-21", "1995-06-22", "1995-06-23"]
    assert price_limit_breaches("600000", _bars([10.0, 10.0, 5.0], early)) == []              # before 1996-12-16
    ipo = ["2016-06-20", "2016-06-21", "2016-06-22"]
    assert price_limit_breaches("600000", _bars([10.0, 14.4, 15.8], ipo), listed_at=date(2016, 6, 20)) == []
    gap = ["2016-06-01", "2016-06-30"]
    assert price_limit_breaches("600000", _bars([10.0, 5.0], gap)) == []                     # resumption skipped


def test_cn_run_warnings_list_dates_per_symbol_from_listing_metadata():
    hist = [{"downloaded": ["2016-01-01", "2016-12-31"],
             "unsupported": [{"ex_date": "2016-06-23", "why": "x"}, {"ex_date": "2010-01-04", "why": "old"}],
             "derived_from_reference_factor": ["2016-05-12"], "weekend_dropped": ["2016-07-02"],
             "factor_check": {"within_tolerance": False, "max_abs_diff": 0.01}}]
    a = SimpleNamespace(symbol="600000", provider=SimpleNamespace(code="tencent"), provider_symbol="sh600000",
                        listed_at=None, metadata_={"cn_adjustment": hist})
    b = SimpleNamespace(symbol="000001", provider=SimpleNamespace(code="tencent"), provider_symbol="sz000001",
                        listed_at=None, metadata_={"cn_adjustment": [{"factor_check": {"within_tolerance": None}}]})
    y = SimpleNamespace(symbol="Y", provider=SimpleNamespace(code="yahoo"), provider_symbol="Y", listed_at=None,
                        metadata_={})
    frames = {"600000": _bars([18.0, 18.0, 16.0], ["2016-06-21", "2016-06-22", "2016-06-24"])}
    w = {x["code"]: x for x in cn_run_warnings([a, b, y], frames, date(2016, 1, 1), date(2016, 12, 31))}
    assert w["cn_unadjusted_corporate_actions"]["message"].startswith("600000 [2016-06-23]")   # 2010 outside the run
    assert "600000 [2016-05-12]" in w["cn_adjustment_from_reference_factor"]["message"]
    assert w["cn_factor_check_failed"]["level"] == "warning" and "600000" in w["cn_factor_check_failed"]["message"]
    assert w["cn_factor_check_inconclusive"]["message"].startswith("000001")
    assert w["cn_weekend_bars_dropped"]["level"] == "info" and "NOT VERIFIED" in w["cn_weekend_bars_dropped"]["message"]
    assert "600000 [2016-06-24]" in w["cn_return_outside_price_limit"]["message"]
    assert all("Y" not in x["message"].split(":")[0] for x in w.values())


# --- L8 / L11: settings ---------------------------------------------------------------------------------------------

def test_minimum_interval_has_a_four_second_floor_and_the_user_agent_names_a_contact():
    with pytest.raises(PydanticValidationError, match=">= 4"):
        Settings(cn_portal_min_interval_seconds=3.0)
    s = Settings()
    assert s.cn_portal_min_interval_seconds >= 4.0 and "contato@exemplo.org" in s.cn_portal_user_agent
