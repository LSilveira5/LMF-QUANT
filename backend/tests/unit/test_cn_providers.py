"""China web sources (B3.5.4, decision 2026-10-11): tencent (raw bars), sina (corporate actions), sse_reference
(official SSE lists) and the platform's own ex-right adjustment. No network: trimmed live responses of 2026-10-11 in
``tests/fixtures/cn`` (see its README / SOURCES.json) served by an ``httpx.MockTransport``; synthetic frames where
stated. Real-network checks are the ``test_real_*`` tests (marker ``network``, deselected by default)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import ProviderError
from lmf_quant.data.adjustments import (
    ExRightEvent,
    apply_ex_right_events,
    ex_right_factor_check,
    total_return_factor,
)
from lmf_quant.data.data_tier import EXPLORATORY_WARNING_CODES, data_tier, exploratory_warnings
from lmf_quant.data.licensing import license_info
from lmf_quant.data.providers.cn_portal import (
    PortalClient,
    SerialThrottle,
    listing_currency,
    parse_js_assignment,
    portal_symbol,
)
from lmf_quant.data.providers.sina import SinaProvider, events_in_currency, parse_bonus_page, parse_factor_js
from lmf_quant.data.providers.sse_reference import SSEReferenceProvider
from lmf_quant.data.providers.tencent import TencentProvider, parse_kline, rows_to_raw, volume_in_shares
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.universe.engine import membership_panel

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "cn"


def at(df: pd.DataFrame, day: str, col: str) -> float:
    return float(df.loc[pd.Timestamp(day, tz="UTC"), col])


def fx(name: str) -> bytes:
    return (FIX / name).read_bytes()


class FakeClock:
    def __init__(self):
        self.t, self.sleeps = 0.0, []

    def clock(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def client(source: str, handler, clock: FakeClock | None = None) -> PortalClient:
    clock = clock or FakeClock()
    return PortalClient(source, throttle=SerialThrottle(4.0, clock.clock, clock.sleep),
                        transport=httpx.MockTransport(handler))


def routes(table: dict[str, bytes], seen: list | None = None):
    """Mock handler: the first key contained in the URL answers 200 with its body."""
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        for key, body in table.items():
            if key in str(request.url):
                return httpx.Response(200, content=body)
        return httpx.Response(404)
    return handler


# --- safe parsing --------------------------------------------------------------------------------------------------

def test_js_assignment_is_decoded_as_strict_json_never_executed():
    assert parse_js_assignment('var x_hfq={"a":[1,2]}; /* c */', r"x_hfq", "t") == {"a": [1, 2]}
    assert parse_js_assignment('kline_day={"code":0}', r"kline_day", "t") == {"code": 0}
    with pytest.raises(ProviderError, match="unexpected content after the JSON value"):
        parse_js_assignment('kline_day={"code":0};alert(1)', r"kline_day", "t")
    with pytest.raises(ProviderError, match="not strict JSON"):
        parse_js_assignment("kline_day={code:0}", r"kline_day", "t")             # JS object literal: refused
    with pytest.raises(ProviderError, match="no assignment"):
        parse_js_assignment('other={"code":0}', r"kline_day", "t")


def test_portal_symbols_need_the_venue_and_never_guess_it():
    assert portal_symbol("600000:XSHG") == "sh600000" and portal_symbol("SZ000001") == "sz000001"
    assert portal_symbol("000001", "XSHE") == "sz000001"
    with pytest.raises(ProviderError, match="venue .* is required"):
        portal_symbol("000001")                                     # SSE Composite or Ping An Bank? never guessed
    assert (listing_currency("900901", "XSHG"), listing_currency("200596", "XSHE"),
            listing_currency("600000", "XSHG")) == ("USD", "HKD", "CNY")


# --- access rules: serial throttle, honest UA, stop on refusal -----------------------------------------------------

def test_requests_are_serial_and_at_least_four_seconds_apart():
    clock = FakeClock()
    c = client("tencent", routes({"": b"ok"}), clock)
    for _ in range(3):
        c.get("https://example.test/x")
        clock.t += 1.0                                              # 1 s of work between calls
    assert clock.sleeps == [pytest.approx(3.0), pytest.approx(3.0)]  # topped up to 4 s start-to-start


def test_user_agent_is_honest_and_names_the_academic_project():
    seen = []
    client("sina", routes({"": b"ok"}, seen)).get("https://example.test/x")
    ua = seen[0].headers["User-Agent"]
    assert "lmf-quant" in ua and "academic" in ua and "Mozilla" not in ua


@pytest.mark.parametrize("status", [403, 429, 451, 456, 503])
def test_a_refusal_stops_with_provider_error_and_is_not_retried(status):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(status)
    with pytest.raises(ProviderError, match=f"HTTP {status} \\(refusal/block\\).*not retried"):
        client("tencent", handler).get("https://example.test/x")
    assert len(seen) == 1


def test_a_closed_connection_stops_with_provider_error():
    def handler(request):
        raise httpx.RemoteProtocolError("Server disconnected without sending a response.", request=request)
    with pytest.raises(ProviderError, match="refused or failed.*not retried, no header or route change"):
        client("tencent", handler).get("https://example.test/x")


def test_response_lineage_carries_url_and_content_hash():
    r = client("tencent", routes({"": b"abc"})).get("https://example.test/x", {"a": "1"})
    lin = r.lineage()
    assert lin["url"] == "https://example.test/x?a=1" and lin["bytes"] == 3
    assert lin["sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


# --- tencent: rows, volume unit, weekend rows ----------------------------------------------------------------------

def test_tencent_main_board_volume_is_in_lots_and_converted_to_shares():
    rows, qt = parse_kline(fx("tencent_sh600000_2016_trimmed.txt").decode(), "sh600000")
    raw, rep = rows_to_raw(rows, date(2016, 1, 1), date(2016, 12, 31))
    assert rep["units"] == {"lots": 5} and qt["sh600000"][1] == "浦发银行"
    row = next(r for r in rows if r[0] == "2016-06-24")
    assert at(raw, "2016-06-24", "volume") == pytest.approx(float(row[5]) * 100)
    assert at(raw, "2016-06-24", "close") == float(row[2])          # order is open, CLOSE, high, low
    assert rep["tencent_ex_dates"] == ["2016-06-23"]
    assert list(raw.columns) == BAR_COLUMNS and np.isnan(raw["adj_close"]).all()


def test_tencent_star_market_volume_is_already_in_shares():
    rows, _ = parse_kline(fx("tencent_sh688981_2026_trimmed.txt").decode(), "sh688981")
    raw, rep = rows_to_raw(rows, date(2026, 1, 1), date(2026, 12, 31))
    assert rep["units"] == {"shares": 3}
    assert raw["volume"].iloc[-1] == float(rows[-1][5])                   # 46,104,484 shares, not x100


def test_tencent_weekend_rows_are_dropped_and_unverifiable_volumes_are_nan_not_guessed():
    rows, _ = parse_kline(fx("tencent_sz000001_1991_trimmed.txt").decode(), "sz000001")
    raw, rep = rows_to_raw(rows, date(1991, 1, 1), date(1991, 12, 31))
    assert rep["weekend"] == ["1991-04-06", "1991-04-13"]                 # Saturdays: not sessions, listed
    assert all(d.weekday() < 5 for d in raw.index)
    assert rep["volume_unverified"] == ["1991-05-31", "1991-06-04"]
    assert np.isnan(at(raw, "1991-05-31", "volume"))                    # DATA NOT AVAILABLE, never x100 by default
    assert at(raw, "1991-04-03", "volume") == 100.0                # 1 lot verified by its amount


@pytest.mark.parametrize("vol,amt,lo,hi,expected", [
    (1037101.91, 100303.95, 9.57, 9.75, ("lots", 103710191.0)),
    (46104484.0, 486800.29, 102.8, 109.55, ("shares", 46104484.0)),
    (5.0, 999.0, 9.0, 10.0, ("unverified", None)),
    (0.0, 0.0, 9.0, 10.0, ("zero", 0.0)),
])
def test_volume_unit_rule(vol, amt, lo, hi, expected):
    shares, unit = volume_in_shares(vol, amt, lo, hi)
    assert unit == expected[0]
    assert (np.isnan(shares) if expected[1] is None else shares == pytest.approx(expected[1]))


def test_tencent_answer_without_the_symbol_gives_no_rows_and_an_error_code_raises():
    assert parse_kline('kline_day={"code":0,"msg":"","data":{}}', "sh600000") == ([], {})
    with pytest.raises(ProviderError, match="error code -1"):
        parse_kline('kline_day={"code":-1,"msg":"param error","data":[]}', "sh600000")


# --- sina: events --------------------------------------------------------------------------------------------------

def bonus(name):
    return fx(name).decode("gbk")


def test_sina_dividend_table_gives_implemented_events_per_share():
    events, rep = parse_bonus_page(bonus("sina_bonus_600000_trimmed.html"), "600000")
    assert len(events) == 26 and rep["dividend_rows"] == 26 and rep["rights_rows"] == 0
    e = {x.ex_date.date().isoformat(): x for x in events}
    assert e["2016-06-23"].bonus == pytest.approx(0.1) and e["2016-06-23"].cash == pytest.approx(0.515)  # 10转1派5.15
    assert e["2002-08-22"].bonus == pytest.approx(0.5) and e["2002-08-22"].cash == pytest.approx(0.2)


def test_sina_proposals_and_no_distribution_rows_are_skipped_and_counted():
    events, rep = parse_bonus_page(bonus("sina_bonus_600005_trimmed.html"), "600005")
    assert rep["skipped"] == {"不分配": 1}
    assert [e.kind for e in events] == ["rights", "dividend", "dividend"]   # 2011-04-07 rights 3 per 10 at 3.70


def test_sina_rights_table_is_parsed_and_the_page_must_belong_to_the_code():
    events, rep = parse_bonus_page(bonus("sina_bonus_600030_trimmed.html"), "600030")
    r = [x for x in events if x.kind == "rights"]
    assert len(r) == 1 and r[0].ex_date == pd.Timestamp("2022-01-27")
    assert (r[0].rights, r[0].rights_price) == (pytest.approx(0.15), 14.43)
    with pytest.raises(ProviderError, match="does not belong to 600031"):
        parse_bonus_page(bonus("sina_bonus_600030_trimmed.html"), "600031")


def test_b_share_cash_amounts_are_not_applied_but_bonus_ratios_are():
    ev = [ExRightEvent(pd.Timestamp("2020-06-01"), bonus=0.2, cash=0.1),
          ExRightEvent(pd.Timestamp("2021-06-01"), cash=0.05)]
    kept, dropped = events_in_currency(ev, "USD")
    assert [(k.bonus, k.cash) for k in kept] == [(0.2, 0.0)]
    assert [d["ex_date"] for d in dropped] == ["2020-06-01", "2021-06-01"] and "NOT VERIFIED" in dropped[0]["why"]


# --- own adjustment vs Sina's factor (the probe's reproduction, from fixtures) ------------------------------------

def _closes_from(prev: dict) -> pd.Series:
    """Raw closes on the session before each ex-date (fixture) + a bar ON each ex-date (close irrelevant)."""
    pts = {}
    for ex, p in prev.items():
        pts[pd.Timestamp(p["prev_session"], tz="UTC")] = float(p["prev_close"])
        pts.setdefault(pd.Timestamp(ex, tz="UTC"), float(p["prev_close"]))
    return pd.Series(pts).sort_index()


def _raw(close: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "adj_close": np.nan,
                         "volume": 1.0, "dividends": 0.0, "split_ratio": 1.0})[BAR_COLUMNS]


def test_own_ex_right_steps_reproduce_sinas_factor_for_600000_and_flag_the_2006_reform():
    prev = json.loads(fx("raw_prev_closes.json"))["600000"]
    events, _ = parse_bonus_page(bonus("sina_bonus_600000_trimmed.html"), "600000")
    raw = _raw(_closes_from(prev))
    _, adj = apply_ex_right_events(raw, events)
    ref = parse_factor_js(fx("sina_hfq_sh600000.js").decode(), "sh600000")
    check = ex_right_factor_check(adj["applied"], ref, start=raw.index[0].date().isoformat())
    assert check["compared"] == 26 and check["max_abs_diff"] < 1e-12 and check["within_tolerance"]
    # a Sina factor step with no event in its dividend table: the 2006 share-structure reform - NOT adjusted, listed
    assert check["reference_steps_without_event"] == ["2006-05-12"]
    assert check["events_without_reference_step"] == []


def test_rights_issue_formula_reproduces_sinas_factor_for_600030():
    prev = json.loads(fx("raw_prev_closes.json"))["600030"]
    events, _ = parse_bonus_page(bonus("sina_bonus_600030_trimmed.html"), "600030")
    rights = [e for e in events if e.kind == "rights"]
    raw = _raw(_closes_from(prev))
    out, adj = apply_ex_right_events(raw, rights)
    ref = parse_factor_js(fx("sina_hfq_sh600030.js").decode(), "sh600030")
    check = ex_right_factor_check(adj["applied"], ref, start=raw.index[0].date().isoformat(),
                                  end=raw.index[-1].date().isoformat())
    assert check["compared"] == 1 and check["max_abs_diff"] < 1e-12
    assert at(out, "2022-01-27", "split_ratio") == pytest.approx(adj["applied"][0]["step"])
    assert at(out, "2022-01-27", "dividends") == 0.0               # the subscription is not a dividend


def test_bonus_and_cash_give_the_exact_holder_return_on_the_platform_basis():
    """10送10派1: one old share (P=10) becomes 2 shares worth P_e each plus 0.1 cash."""
    idx = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06"], tz="UTC")
    raw = _raw(pd.Series([10.0, 10.0, 5.2], index=idx))
    out, adj = apply_ex_right_events(raw, [ExRightEvent(pd.Timestamp("2020-01-06"), bonus=1.0, cash=0.1)])
    assert out["split_ratio"].tolist() == [1.0, 1.0, 2.0] and out["close"].tolist()[:2] == [5.0, 5.0]
    assert out["dividends"].iloc[-1] == pytest.approx(0.05)                 # cash per NEW share
    factor, _ = total_return_factor(out["close"], out["dividends"])
    tr = out["close"] * factor
    assert tr.iloc[-1] / tr.iloc[-2] == pytest.approx((2 * 5.2 + 0.1) / 10.0)
    assert adj["applied"][0]["step"] == pytest.approx(10.0 / ((10.0 - 0.1) / 2.0))


def test_rights_on_the_same_day_as_a_dividend_are_not_applied_and_reported():
    idx = pd.DatetimeIndex(["2020-01-02", "2020-01-03"], tz="UTC")
    raw = _raw(pd.Series([10.0, 9.0], index=idx))
    ev = ExRightEvent(pd.Timestamp("2020-01-03"), cash=0.1, rights=0.3, rights_price=8.0, kind="rights")
    out, adj = apply_ex_right_events(raw, [ev])
    assert adj["applied"] == [] and "NOT applied" in adj["unsupported"][0]["why"]
    assert out["split_ratio"].tolist() == [1.0, 1.0] and out["dividends"].tolist() == [0.0, 0.0]


def test_an_ex_date_without_a_bar_is_applied_on_the_next_bar_and_said():
    idx = pd.DatetimeIndex(["2020-01-02", "2020-01-08"], tz="UTC")          # suspended 01-03..01-07
    _, adj = apply_ex_right_events(_raw(pd.Series([10.0, 4.0], index=idx)),
                                   [ExRightEvent(pd.Timestamp("2020-01-06"), bonus=1.0)])
    assert adj["applied"][0]["bar"] == "2020-01-08" and "next bar" in adj["applied"][0]["note"]


# --- tencent end to end (mock transport) --------------------------------------------------------------------------

def _providers(table, seen=None, today=date(2016, 6, 30)):
    h = routes(table, seen)
    clock = FakeClock()
    throttle = SerialThrottle(4.0, clock.clock, clock.sleep)
    mk = lambda src: PortalClient(src, throttle=throttle, transport=httpx.MockTransport(h))  # noqa: E731
    return TencentProvider(client=mk("tencent"), events=SinaProvider(client=mk("sina")), today=today), clock


TABLE = {"newfqkline": fx("tencent_sh600000_2016_trimmed.txt"),
         "ShareBonus/stockid/600000": fx("sina_bonus_600000_trimmed.html"),
         "sh600000/hfq.js": fx("sina_hfq_sh600000.js")}


def test_tencent_fetch_bars_applies_sina_events_and_records_lineage():
    seen = []
    prov, clock = _providers(TABLE, seen)
    bars = prov.fetch_bars("sh600000", Frequency.D1, date(2016, 6, 20), date(2016, 6, 24))
    assert len(bars) == 5 and len(seen) == 3 and len(clock.sleeps) == 2     # serial, throttled
    assert at(bars, "2016-06-23", "split_ratio") == pytest.approx(1.1)
    assert at(bars, "2016-06-23", "dividends") == pytest.approx(0.515 / 1.1)
    rows, _ = parse_kline(TABLE["newfqkline"].decode(), "sh600000")
    raw_prev = float(next(r for r in rows if r[0] == "2016-06-22")[2])
    assert at(bars, "2016-06-22", "close") == pytest.approx(raw_prev / 1.1)   # split-adjusted before
    lin = bars.attrs["provider_lineage"]
    assert lin["bars"][0]["sha256"] and "newfqkline" in lin["bars"][0]["url"]
    assert "sharebonus" in lin["corporate_actions"]["url"].lower() and lin["corporate_actions"]["sha256"]
    assert lin["factor_check"]["compared"] == 1 and lin["factor_check"]["within_tolerance"]
    assert lin["ex_date_crosscheck"]["tencent_ex_dates_not_in_sina"] == []
    assert "raw bars + sina events" in bars.attrs["provider_note"]


def test_tencent_fetch_bars_stops_when_sina_refuses():
    table = {**TABLE}
    table.pop("ShareBonus/stockid/600000")

    def handler(request):
        if "ShareBonus" in str(request.url):
            return httpx.Response(403)
        return routes(table)(request)
    clock = FakeClock()
    th = SerialThrottle(4.0, clock.clock, clock.sleep)
    prov = TencentProvider(client=PortalClient("tencent", throttle=th, transport=httpx.MockTransport(handler)),
                           events=SinaProvider(client=PortalClient("sina", throttle=th,
                                                                   transport=httpx.MockTransport(handler))),
                           today=date(2016, 6, 30))
    with pytest.raises(ProviderError, match="sina: HTTP 403"):
        prov.fetch_bars("sh600000", Frequency.D1, date(2016, 6, 20), date(2016, 6, 24))


def test_tencent_refuses_index_codes():
    prov, _ = _providers(TABLE)
    with pytest.raises(ProviderError, match="not an equity code"):
        prov.fetch_bars("sh000001", Frequency.D1, date(2016, 6, 20), date(2016, 6, 24))


def test_tencent_asset_info_from_the_qt_record():
    prov, _ = _providers(TABLE)
    info = prov.fetch_asset_info("600000:XSHG")
    assert (info.provider_symbol, info.name, info.exchange, info.currency, info.timezone) == (
        "sh600000", "浦发银行", "XSHG", "CNY", "Asia/Shanghai")


# --- SSE official lists -------------------------------------------------------------------------------------------

def sse_provider(delisted=None, listed=None):
    def handler(request):
        body = (delisted or fx("sse_delisted_trimmed.json")) if "COMPANY_STATUS=3" in str(request.url) \
            else (listed or fx("sse_listed_trimmed.json"))
        assert request.headers["Referer"] == "https://www.sse.com.cn/"
        return httpx.Response(200, content=body)
    return SSEReferenceProvider(client=client("sse_reference", handler))


def test_sse_lists_give_listings_with_official_listing_and_delisting_dates():
    df = sse_provider().fetch_all()
    rows = {(r.code, r.share_class): r for r in df.itertuples()}
    w = rows[("600005", "A")]
    assert (w.list_date, w.delist_date, w.list_status) == (date(1999, 8, 3), date(2017, 2, 14), "delisted")
    assert rows[("600000", "A")].delist_date is None and rows[("600000", "A")].list_status == "listed"
    # one company, two share classes = two listings with their own listing dates and currencies
    assert rows[("600190", "A")].list_date == date(1999, 6, 9) and rows[("900952", "B")].list_date == date(1998, 5, 19)
    assert rows[("900952", "B")].currency == "USD" and rows[("900935", "B")].board == "b_share"
    pages = df.attrs["provider_lineage"]["lists"]
    assert all(p["pages"][0]["sha256"] for p in pages)


def test_sse_list_whose_rows_do_not_add_up_to_the_total_is_refused():
    d = json.loads(fx("sse_delisted_trimmed.json"))
    d["pageHelp"]["total"] += 1
    with pytest.raises(ProviderError, match="inconsistent"):
        sse_provider(delisted=json.dumps(d).encode()).fetch_list("delisted")


def test_delisted_member_is_a_candidate_only_inside_its_official_span_no_look_ahead():
    """600005: listed 1999-08-03, last bar 2017-01-23, delisted 2017-02-14 (SSE list). Membership on a day uses only
    whether that day is inside [listing, delisting]: truncating the calendar never changes earlier rows."""
    rows = pd.DataFrame({"symbol": ["600005"], "start_date": ["1999-08-03"], "end_date": ["2017-02-14"]})
    idx = pd.bdate_range("2016-12-01", "2017-03-31", tz="UTC")
    full = membership_panel(rows, idx, ["600005"])
    assert full.loc["2017-01-23", "600005"] and full.loc["2017-02-14", "600005"]
    assert not full.loc["2017-02-15", "600005"] and not full.loc["2017-03-31", "600005"]
    cut = idx[idx <= pd.Timestamp("2017-01-10", tz="UTC")]
    assert membership_panel(rows, cut, ["600005"]).equals(full.loc[cut])
    before = membership_panel(rows, pd.bdate_range("1999-07-26", "1999-08-06", tz="UTC"), ["600005"])
    assert before["600005"].tolist() == [False] * 6 + [True] * 4


# --- licence, tier and warnings -----------------------------------------------------------------------------------

def test_licences_record_the_2026_10_11_decision():
    for p in ("tencent", "sina"):
        info = license_info(p)
        assert info["status"] == "accepted_risk_internal" and info["decided"] == "2026-10-11"
        assert "<responsavel>" in info["accepted_by"] and "no redistribution" in info["decision"]
    assert "NOT READ" in license_info("tencent")["terms"] and "written permission" in license_info("sina")["terms"]
    sse = license_info("sse_reference")
    assert sse["status"] == "academic_use_assumed" and sse["confidence"] == "PARTIAL" and "R-CN1" in sse["decision"]


def rec(symbol, venue, provider="tencent"):
    return {"symbol": symbol, "provider": provider, "currency": "CNY", "listing": {"venue": venue}}


def test_tier_is_exploratory_names_sina_and_survivorship_depends_on_the_venue():
    t = data_tier([rec("600000", "XSHG"), rec("000001", "XSHE")], dynamic_universe=True,
                  membership_set="SSE_OFFICIAL")
    assert t["tier"] == "exploratory" and t["exploratory_providers"] == ["sina", "tencent"]
    codes = {(r["code"], r["provider"]) for r in t["reasons"]}
    assert {("license_accepted_risk", "tencent"), ("license_accepted_risk", "sina"),
            ("survivorship_sse_official_list", "tencent"), ("survivorship_unverified", "tencent"),
            ("identity_not_point_in_time", "tencent"), ("provider_adjustment_retroactive", "tencent")} <= codes
    assert t["policy"]["license_status"] == {"sina": "accepted_risk_internal", "tencent": "accepted_risk_internal"}
    assert any("decision 2026-10-11" in r["message"] for r in t["reasons"] if r["code"] == "license_accepted_risk")


def test_xshg_through_the_complete_official_set_does_not_claim_unverified_survivorship():
    t = data_tier([rec("600000", "XSHG")], dynamic_universe=True, membership_set="SSE_OFFICIAL")
    assert "survivorship_unverified" not in {r["code"] for r in t["reasons"]}
    w = {x["code"]: x for x in exploratory_warnings([rec("600000", "XSHG")], dynamic_universe=True,
                                                    membership_set="SSE_OFFICIAL")}
    assert "cn_portal_survivorship_unverified" not in w and "universe_dynamic_cn_portal" not in w
    assert w["cn_portal_survivorship_official_list"]["level"] == "info"


@pytest.mark.parametrize("membership_set", [None, "SSE_OFFICIAL_SUBSET", "MY_PICKS"])
def test_hand_picked_xshg_universe_is_unverified_audit_c3(membership_set):
    """Regression of audit C3/H1: an XSHG listing is NOT survivorship-verified unless the run's universe is the
    complete official set SSE_OFFICIAL."""
    r = {"symbol": "600519", "provider": "tencent", "currency": "CNY", "listing": {"venue": "XSHG"}}
    codes = [x["code"] for x in data_tier([r], dynamic_universe=True, membership_set=membership_set)["reasons"]]
    w = {x["code"] for x in exploratory_warnings([r], dynamic_universe=True, candidate_providers={"600519": "tencent"},
                                                 membership_set=membership_set)}
    assert "survivorship_unverified" in codes and "survivorship_sse_official_list" not in codes
    assert {"cn_portal_survivorship_unverified", "universe_dynamic_cn_portal"} <= w


def test_xshe_run_warns_unverified_survivorship_and_strongly_for_a_dynamic_universe():
    w = {x["code"]: x for x in exploratory_warnings([rec("000001", "XSHE")], dynamic_universe=True)}
    assert w["cn_portal_survivorship_unverified"]["level"] == "warning"
    assert w["universe_dynamic_cn_portal"]["message"].startswith("STRONG WARNING")
    assert {"cn_portal_identity_not_pit", "cn_portal_own_adjustment"} <= set(w)
    lic = [x["message"] for x in exploratory_warnings([rec("000001", "XSHE")], False) if x["code"] == "license"]
    assert any("corporate actions applied to the prices from sina" in m for m in lic)
    assert set(w) <= EXPLORATORY_WARNING_CODES


# --- real network (deselected by default) -------------------------------------------------------------------------

@pytest.mark.network
def test_real_tencent_600005_delisted_history_ends_before_the_official_delisting():
    prov = TencentProvider()
    raw, rep = prov.fetch_raw("sh600005", date(2016, 11, 1), date(2017, 2, 28))
    assert raw.index[-1].date() == date(2017, 1, 23) and rep["units"].get("lots")


@pytest.mark.network
def test_real_sse_delisted_list_contains_600005():
    df = SSEReferenceProvider().fetch_list("delisted")
    row = df[df["code"] == "600005"].iloc[0]
    assert row["delist_date"] == date(2017, 2, 14)


@pytest.mark.network
def test_real_tencent_600000_own_adjustment_matches_sinas_factor():
    bars = TencentProvider().fetch_bars("sh600000", Frequency.D1, date(2014, 1, 1), date(2026, 10, 9))
    check = bars.attrs["provider_lineage"]["factor_check"]
    assert check["compared"] >= 13 and check["within_tolerance"] and check["reference_steps_without_event"] == []
    assert bars.attrs["provider_lineage"]["parse"]["units"].get("unverified", 0) == 0
