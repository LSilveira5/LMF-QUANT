"""B3.5.6 Taiwan: provider contract of the OFFICIAL TWSE OpenAPI (``twse_openapi``). Fixtures are excerpts of the real
responses (tests/fixtures/tw); the transport is a mock - no network, no database.

* strict parsing: exact field set of the daily file, plain decimals, one trading date, no duplicate code; the three date
  formats the API mixes (ROC 7 digits, ROC with slashes, AD 8 digits) with leap-year and year-100 boundaries;
* empty / partial prices are findings and NO bar (never a zero); an error object, an HTML page, an empty array, a
  collapsed row count and a Last-Modified that goes backwards are errors, never an empty frame;
* only openapi.twse.com.tw is ever requested (www.twse.com.tw/rwd and isin.twse.com.tw are refused before a socket);
* capabilities declare exactly what the OpenAPI offers; the licence entry cites the OGDL; the attribution travels."""

import json
from datetime import date
from pathlib import Path

import httpx
import pandas as pd
import pytest

from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data import licensing
from lmf_quant.data.providers import twse_openapi as tw
from lmf_quant.data.providers.base import InstrumentReferenceCapability, MarketDataCapability
from lmf_quant.data.providers.cn_portal import SerialThrottle
from lmf_quant.data.providers.twse_openapi import (
    DailySnapshot,
    TwseClient,
    TwseIdentityError,
    TwseIntegrityError,
    TWSEOpenAPIProvider,
    TwseRefusal,
    TwseSchemaError,
    TwseTransientError,
    assert_openapi_url,
    attribution,
    check_snapshot_integrity,
    parse_companies,
    parse_daily,
    parse_twse_date,
)

FIX = Path(__file__).parents[1] / "fixtures" / "tw"
DAILY = json.loads((FIX / "STOCK_DAY_ALL.sample.json").read_text("utf-8"))
COMPANIES = json.loads((FIX / "t187ap03_L.sample.json").read_text("utf-8"))
LAST_MODIFIED = "Wed, 14 Oct 2026 21:20:44 GMT"


def client_for(handler, calls=None):
    def wrapped(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(str(request.url))
            assert request.headers["user-agent"].startswith("asset-lmf/")      # honest, never a browser string
            assert "contato@exemplo.org" in request.headers["user-agent"]
        return handler(request)
    return TwseClient(throttle=SerialThrottle(0), transport=httpx.MockTransport(wrapped))


def json_response(payload, status=200, ctype="application/json", headers=None):
    body = json.dumps(payload).encode("utf-8") if not isinstance(payload, bytes) else payload
    return httpx.Response(status, content=body, headers={"content-type": ctype, "last-modified": LAST_MODIFIED,
                                                         "etag": '"6acff22c-4df52"', **(headers or {})})


# --- dates ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("1151014", date(2026, 10, 14)),          # STOCK_DAY_ALL Date, ROC compact
    ("115/09/01", date(2026, 9, 1)),          # delisting list, ROC with slashes
    ("090/01/20", date(2001, 1, 20)),         # earliest delisting row, leading zero
    ("19620209", date(1962, 2, 9)),           # 上市日期, AD compact
    ("0991231", date(2010, 12, 31)),          # year-100 boundary: ROC 99 ...
    ("1000101", date(2011, 1, 1)),            # ... and ROC 100
    ("1130229", date(2024, 2, 29)),           # leap day (ROC 113)
])
def test_the_three_date_formats_are_converted_with_roc_year_plus_1911(text, expected):
    assert parse_twse_date(text) == expected


@pytest.mark.parametrize("text", ["991231", "1150230", "1151314", "00000000", "20261301", "2026-10-14", "", "abc",
                                  "1151014 ", "115/9/1", "0000101"])
def test_ambiguous_or_impossible_dates_are_refused_never_guessed(text):
    if text == "1151014 ":           # surrounding blanks are stripped, nothing else
        assert parse_twse_date(text) == date(2026, 10, 14)
        return
    with pytest.raises(TwseSchemaError):
        parse_twse_date(text)


def test_non_leap_roc_year_rejects_feb_29():
    with pytest.raises(TwseSchemaError):
        parse_twse_date("1140229")             # 2025 is not a leap year


# --- hosts ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("url", [
    "https://www.twse.com.tw/rwd/zh/afterTrading/STOCK_DAY?date=20241001&stockNo=2330",      # site terms forbid automation
    "https://isin.twse.com.tw/isin/C_public.jsp?strMode=2",                                  # terms NOT VERIFIED
    "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes",                  # Cloudflare 403, not circumvented
    "http://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL",                            # not https
    "https://openapi.twse.com.tw.evil.example/v1/exchangeReport/STOCK_DAY_ALL",
    "https://user@openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL",
    "https://openapi.twse.com.tw/v2/exchangeReport/STOCK_DAY_ALL",
    "https://openapi.twse.com.tw/v1/swagger.json",
    "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL?x=1",
    "https://openapi.twse.com.tw/v1/exchangeReport/../admin",
])
def test_only_the_openapi_host_and_dataset_paths_are_ever_requested(url):
    with pytest.raises(TwseRefusal):
        assert_openapi_url(url)


def test_the_openapi_urls_of_the_two_datasets_are_allowed():
    for path in (tw.DAILY_PATH, tw.COMPANIES_PATH, "/holidaySchedule/holidaySchedule"):
        assert_openapi_url(tw.BASE + path)


def test_a_forbidden_path_never_reaches_the_transport():
    calls = []
    c = client_for(lambda r: json_response([]), calls)
    with pytest.raises(TwseRefusal):
        c.get_json("/../../rwd/zh/afterTrading/STOCK_DAY")
    assert calls == []


# --- daily file -------------------------------------------------------------------------------------------------

def test_daily_fixture_is_parsed_strictly_with_text_codes_raw_prices_and_findings():
    snap = parse_daily(DAILY, {"sha256": "x"})
    assert snap.trade_date == date(2026, 10, 14) and snap.row_count == len(DAILY) == 15
    assert {"2330", "0050", "00400A"} <= set(snap.bars.index)             # leading zeros and letters kept as TEXT
    r = snap.bars.loc["2330"]
    assert (r["open"], r["high"], r["low"], r["close"], r["volume"]) == (2505.0, 2535.0, 2490.0, 2490.0, 28111940.0)
    assert snap.bars.loc["0050", "close"] == 113.0
    # rows without a complete OHLC are findings and have NO bar (never a zero)
    assert {f["code"]: f["reason"] for f in snap.findings} == {"00625K": "no_complete_ohlc", "00682U": "no_complete_ohlc"}
    assert "00625K" not in snap.bars.index and "00682U" not in snap.bars.index
    assert snap.lineage["attribution"].startswith("Taiwan Stock Exchange") and "Open Government Data License" in \
        snap.lineage["attribution"]


def test_bar_frame_is_a_canonical_raw_bar_at_the_utc_session_date():
    snap = parse_daily(DAILY)
    bar = snap.bar_frame("2330")
    assert list(bar.index) == [pd.Timestamp("2026-10-14", tz="UTC")]
    assert bar.iloc[0].to_dict()["close"] == 2490.0 and bar["split_ratio"].iloc[0] == 1.0
    assert bar["dividends"].iloc[0] == 0.0 and pd.isna(bar["adj_close"].iloc[0])      # raw: nothing adjusted
    assert snap.bar_frame("00625K").empty and snap.bar_frame("9999").empty            # no bar, never a zero row


def mutate(**changes):
    rows = [dict(r) for r in DAILY]
    rows[0].update(changes)
    return rows


@pytest.mark.parametrize("rows, exc, match", [
    ([], TwseIntegrityError, "empty array"),
    ([{**DAILY[0], "Extra": "1"}], TwseSchemaError, "extra \\['Extra'\\]"),
    ([{k: v for k, v in DAILY[0].items() if k != "Change"}], TwseSchemaError, "missing \\['Change'\\]"),
    (mutate(ClosingPrice="1,234.50"), TwseSchemaError, "plain decimal"),
    (mutate(ClosingPrice="+15.0"), TwseSchemaError, "plain decimal"),
    (mutate(TradeVolume="12.5"), TwseSchemaError, "plain integer"),
    (mutate(Change="abc"), TwseSchemaError, "signed decimal"),
    (mutate(Code="00400a"), TwseSchemaError, "upper-case"),
    (mutate(Code="12"), TwseSchemaError, "upper-case"),
    (mutate(Date="2026-10-14"), TwseSchemaError, "known date format"),
    ([DAILY[0], DAILY[0]], TwseIntegrityError, "twice"),
    ([{**DAILY[0], "Date": "1151013"}, {**DAILY[1], "Date": "1151014"}], TwseIntegrityError, "2 trading dates"),
    ([{**DAILY[0], "TradeVolume": 5}], TwseSchemaError, "non-string"),
])
def test_daily_schema_drift_and_suspicious_content_are_errors_never_an_empty_frame(rows, exc, match):
    with pytest.raises(exc, match=match):
        parse_daily(rows)


def test_inconsistent_ohlc_and_missing_volume_are_findings_not_bars():
    rows = [dict(r) for r in DAILY]
    by = {r["Code"]: r for r in rows}
    by["2330"].update(HighestPrice="2400.00")                      # high below the open
    by["2317"].update(TradeVolume="")
    snap = parse_daily(rows)
    reasons = {f["code"]: f["reason"] for f in snap.findings}
    assert reasons["2330"] == "inconsistent_ohlc" and reasons["2317"] == "no_volume"
    assert "2330" not in snap.bars.index and "2317" not in snap.bars.index


def test_integrity_gates_against_the_previous_archived_day():
    snap = parse_daily(DAILY, {"last_modified": LAST_MODIFIED})
    check_snapshot_integrity(snap, previous_rows=15, previous_last_modified="Tue, 13 Oct 2026 21:20:44 GMT")
    with pytest.raises(TwseIntegrityError, match="suspicious collapse"):
        check_snapshot_integrity(snap, previous_rows=1400)
    with pytest.raises(TwseIntegrityError, match="OLDER"):
        check_snapshot_integrity(snap, previous_rows=15, previous_last_modified="Thu, 15 Oct 2026 21:20:44 GMT")


# --- client -----------------------------------------------------------------------------------------------------

def test_client_returns_the_lineage_of_the_real_response():
    calls = []
    c = client_for(lambda r: json_response(DAILY), calls)
    resp = c.get_json(tw.DAILY_PATH)
    assert calls == ["https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"]
    lin = resp.lineage()
    assert lin["url"] == calls[0] and len(lin["sha256"]) == 64 and lin["bytes"] == len(resp.content)
    assert lin["last_modified"] == LAST_MODIFIED and lin["etag"] == '"6acff22c-4df52"' and lin["retrieved_at"]


@pytest.mark.parametrize("status, exc", [(403, TwseRefusal), (401, TwseRefusal), (418, TwseRefusal),
                                         (451, TwseRefusal), (302, TwseRefusal), (429, TwseTransientError),
                                         (500, TwseTransientError), (503, TwseTransientError),
                                         (404, TwseSchemaError)])
def test_a_refusal_stops_without_retry_and_is_classified(status, exc):
    calls = []
    c = client_for(lambda r: httpx.Response(status, content=b"nope", headers={"location": "https://x.example/"}), calls)
    with pytest.raises(exc):
        c.get_json(tw.DAILY_PATH)
    assert len(calls) == 1                                             # never retried


def test_connection_errors_are_transient_and_stop():
    def boom(request):
        raise httpx.ConnectError("unreachable")
    with pytest.raises(TwseTransientError, match="not retried"):
        client_for(boom).get_json(tw.DAILY_PATH)


@pytest.mark.parametrize("response, exc, match", [
    (lambda r: json_response(b"<html>Attention Required! | Cloudflare</html>", ctype="text/html"), TwseRefusal,
     "not JSON"),
    (lambda r: json_response({"message": "error"}), TwseSchemaError, "not an array of objects"),
    (lambda r: json_response(b"[1, 2]"), TwseSchemaError, "not an array of objects"),
    (lambda r: json_response(b"[{'a': NaN}]"), TwseSchemaError, "not strict JSON"),
])
def test_error_objects_html_pages_and_non_json_are_never_data(response, exc, match):
    with pytest.raises(exc, match=match):
        client_for(response).get_json(tw.DAILY_PATH)


def test_an_empty_array_is_a_suspicious_empty_integrity_error_not_an_empty_frame():
    p = TWSEOpenAPIProvider(client_for(lambda r: json_response([])))
    with pytest.raises(TwseIntegrityError, match="suspiciously empty"):
        p.fetch_snapshot()
    with pytest.raises(TwseIntegrityError, match="suspiciously empty"):
        p.fetch_companies()


def test_the_settings_floor_the_interval_and_name_the_liga():
    from pydantic import ValidationError as PydanticError

    from lmf_quant.config.settings import Settings

    with pytest.raises(PydanticError):
        Settings(twse_min_interval_seconds=0.5)
    s = Settings()
    assert s.twse_min_interval_seconds >= 1.0 and "contato@exemplo.org" in s.twse_user_agent


# --- companies --------------------------------------------------------------------------------------------------

def test_company_list_fixture_is_parsed_without_isin_and_marks_depositary_receipts():
    df = parse_companies(COMPANIES, {"sha256": "x"})
    assert "isin" not in df.columns
    r = df[df["code"] == "2330"].iloc[0]
    assert (r["name_zh"], r["name_en"], r["industry_code"], r["listed_at"]) == ("台積電", "TSMC", "24", date(1994, 9, 5))
    assert r["report_date"] == date(2026, 10, 14) and not r["is_depositary_receipt"] and r["foreign_registration"] is None
    drs = df[df["is_depositary_receipt"]]
    assert sorted(drs["code"]) == ["910322", "910861"] and set(drs["industry_code"]) == {"91"}
    assert df[df["code"] == "1589"].iloc[0]["foreign_registration"].startswith("KY")        # a Cayman-registered name
    lin = df.attrs["provider_lineage"]
    assert lin["dataset"] == "t187ap03_L" and "Open Government Data License" in lin["attribution"]


@pytest.mark.parametrize("mutate_row, exc, match", [
    ({"上市日期": "1940209"}, TwseSchemaError, "AD 8-digit"),             # a ROC compact date where AD is expected
    ({"上市日期": "19621309"}, TwseSchemaError, "real calendar date"),
    ({"產業別": "1"}, TwseSchemaError, "2 digits"),
    ({"公司代號": "23"}, TwseSchemaError, "upper-case"),
])
def test_company_list_drift_is_an_error(mutate_row, exc, match):
    rows = [dict(r) for r in COMPANIES]
    rows[0].update(mutate_row)
    with pytest.raises(exc, match=match):
        parse_companies(rows)


def test_company_list_missing_field_and_duplicates_are_errors():
    rows = [{k: v for k, v in r.items() if k != "上市日期"} for r in COMPANIES]
    with pytest.raises(TwseSchemaError, match="lacks"):
        parse_companies(rows)
    with pytest.raises(TwseIntegrityError, match="twice"):
        parse_companies([COMPANIES[0], COMPANIES[0]])


# --- provider ---------------------------------------------------------------------------------------------------

def provider():
    def handler(request):
        return json_response(COMPANIES if request.url.path.endswith("t187ap03_L") else DAILY)
    return TWSEOpenAPIProvider(client_for(handler))


def test_capabilities_declare_exactly_what_the_openapi_offers():
    p = TWSEOpenAPIProvider()
    caps = p.capabilities
    assert p.supports(MarketDataCapability) and p.supports(InstrumentReferenceCapability)
    assert caps.instrument_reference.supported_identifiers == ("TICKER",)          # no ISIN: the dataset has none
    assert caps.market_data.native_frequencies == {Frequency.D1: None} and not caps.market_data.supplies_adjusted_close
    assert not caps.market_data.bars_include_events and not caps.requires_api_key
    assert not p.supports_series and caps.corporate_actions is None and caps.fundamentals is None
    assert "latest" in caps.notes.lower() and "no history" in caps.notes.lower()
    json.dumps(caps.to_dict())


def test_asset_info_is_the_official_company_without_a_first_trade_date():
    p = provider()
    info = p.fetch_asset_info("2330")
    assert (info.currency, info.exchange, info.timezone, info.asset_class) == ("TWD", "XTAI", "Asia/Taipei",
                                                                           AssetClass.EQUITY)
    assert info.name == "台積電 (TSMC)" and info.first_trade_date is None            # the listing date is not a first bar
    assert p.fetch_asset_info("0050") is None                      # an ETF is not in the company list: NOT FOUND
    assert p.fetch_asset_info("6488") is None                      # TPEx is not in this dataset


def test_instrument_reference_is_point_in_time_and_carries_the_attribution():
    p = provider()
    ref = p.fetch_instrument_reference("TICKER", "2330")[0]
    assert (ref.identifier_value, ref.valid_from, ref.valid_to, ref.dataset, ref.source) == (
        "2330", date(1994, 9, 5), None, "t187ap03_L", "twse_openapi")
    assert ref.classification == "24" and len(ref.normalized_hash) == 64 and "Open Government Data" in \
        ref.metadata["attribution"]
    assert p.fetch_instrument_reference("TICKER", "2330", as_of=date(1994, 9, 4)) == []     # not listed yet
    with pytest.raises(TwseIdentityError, match="no ISIN"):
        p.fetch_instrument_reference("ISIN", "TW0002330008")
    with pytest.raises(TwseIdentityError, match="not in the TWSE listed-company list"):
        p.fetch_instrument_reference("TICKER", "9998")


@pytest.mark.parametrize("bad", ["2330.TW", "2330.TWO", "23", "abc!", "2330:XTAI"])
def test_a_symbol_with_a_suffix_or_a_bad_shape_is_an_identity_error(bad):
    p = provider()
    with pytest.raises(TwseIdentityError):
        p.fetch_instrument_reference("TICKER", bad)


def test_bars_exist_only_for_the_latest_day_and_history_is_data_not_available():
    p = provider()
    day = date(2026, 10, 14)
    bar = p.fetch_bars("2330", Frequency.D1, day, day)
    assert bar["close"].iloc[0] == 2490.0 and bar.attrs["provider_lineage"]["dataset"] == "STOCK_DAY_ALL"
    assert p.fetch_bars("00625K", Frequency.D1, day, day).empty            # a real "no bar" (no OHLC that day)
    for start, end in [(date(2015, 1, 2), day), (date(2026, 10, 1), date(2026, 10, 13)), (day, date(2026, 10, 15))]:
        with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE.*latest trading day"):
            p.fetch_bars("2330", Frequency.D1, start, end)
    with pytest.raises(DataUnavailableError, match="daily bars only"):
        p.fetch_bars("2330", Frequency.H1, day, day)


def test_licence_entries_cite_the_ogdl_and_keep_the_standard_tier():
    info = licensing.license_info("twse_openapi")
    assert info["status"] == "permitted" and info["confidence"] == "CONFIRMED"
    assert "Open Government Data License" in info["terms"] and "ATTRIBUTION" in info["terms"]
    assert "www.twse.com.tw" in info["terms"] and "isin.twse.com.tw" in info["terms"]       # what is NOT used, said
    assert not licensing.is_exploratory_source("twse_openapi")                            # tier standard
    for dataset in ("STOCK_DAY_ALL", "t187ap03_L"):
        d = licensing.dataset_license_info("twse_openapi", dataset)
        assert d["status"] == "permitted" and d["confidence"] == "CONFIRMED" and "OGDL" in d["decision"] + d["terms"]
    assert "Open Government Data License" in attribution("STOCK_DAY_ALL", 2026) and "2026" in attribution("t187ap03_L", 2026)


def test_snapshot_dataclass_keeps_the_raw_bytes_out_of_comparisons():
    a = DailySnapshot(date(2026, 10, 14), pd.DataFrame(), [], 0, {}, raw=b"a")
    b = DailySnapshot(date(2026, 10, 14), pd.DataFrame(), [], 0, {}, raw=b"b")
    assert a.raw != b.raw and "raw" not in repr(a)
    assert issubclass(TwseTransientError, ProviderError) and TwseRefusal.kind == "refusal"
