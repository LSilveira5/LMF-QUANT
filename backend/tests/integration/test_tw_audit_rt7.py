"""Audit rt7 (2026-10-16) regressions for Taiwan, inverted from the attacks:

* M5/M6 through the data service: suspension fillers (0050.TW 2025-06-11..17) and the bars before the official listing
  date (3711.TW: ASE 2311 before 2018-04-30, merger ratio 0.5) are not in the tradable series; nothing is deleted;
* M7: a company that leaves the official list gets its membership CLOSED, never erased;
* M8: the raw payload is written before it is parsed; a bad row is a finding, not an aborted day; the revision rule;
* L1: the provider cache has a TTL and the gates also guard ``fetch_bars``; L2: the policy is on the production paths;
* L3: a code absent from the file gets no coverage. Fixtures are the real excerpts; no network."""

import json
from datetime import date

import httpx
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import func, select

from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data import twse_archive as arch
from lmf_quant.data.providers import twse_openapi as tw
from lmf_quant.data.providers.base import ProviderCapabilities
from lmf_quant.data.providers.cn_portal import SerialThrottle
from lmf_quant.data.providers.twse_openapi import (
    TwseClient,
    TwseIntegrityError,
    TWSEOpenAPIProvider,
    TwseSchemaError,
    TwseTransientError,
    parse_daily,
)
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, DataIngestion, SourceBar, UniverseMembership
from lmf_quant.services.universes import TWSE_SET_CODE, register_twse_listings
from tests.integration.test_tw_registration import FakeYahoo
from tests.integration.test_tw_universe_archive import archive_env, env, make_provider, sources  # noqa: F401
from tests.unit.test_twse_openapi import DAILY, LAST_MODIFIED, client_for, json_response

pytestmark = pytest.mark.integration


def put_bars(s, a, days, close, volume, events=None):
    idx = pd.DatetimeIndex(days, tz="UTC", name="ts")
    c = np.asarray(close, dtype="float64")
    df = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "adj_close": np.nan, "volume": volume,
                       "dividends": 0.0, "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]
    for (col, pos), v in (events or {}).items():
        df.iloc[pos, df.columns.get_loc(col)] = v
    repo.upsert_bars(s, a.id, "1d", a.provider_id, df)
    s.flush()


# --- M5 ---------------------------------------------------------------------------------------------------------------

def test_m5_the_split_halt_fillers_are_not_tradable_through_the_service_and_the_alert_says_so(archive_env):
    s, _ = archive_env
    a, _ = sources(s, "2330.TW")
    days = ["2025-06-10", "2025-06-11", "2025-06-12", "2025-06-13", "2025-06-16", "2025-06-17", "2025-06-18"]
    put_bars(s, a, days, [45.33, 47.16, 47.16, 47.16, 47.16, 47.16, 47.57], [1e6, 0, 0, 0, 0, 0, 2e6])
    svc = MarketDataService(s, ProviderRegistry([FakeYahoo()]), today=date(2026, 10, 15))
    got = svc.load_bars(a, Frequency.D1, date(2025, 6, 10), date(2025, 6, 18))
    assert [d.date().isoformat() for d in got.index] == ["2025-06-10", "2025-06-18"]
    assert got.attrs["suspension_withheld"]["runs"] == [["2025-06-11", "2025-06-17"]]
    assert s.query(SourceBar).count() == 0 and repo.load_bars(s, a.id, "1d").shape[0] == 7      # stored rows untouched
    q = svc.quality(a, Frequency.D1, date(2025, 6, 10), date(2025, 6, 18), persist=False)
    assert any("SUSPENSION" in x and "2025-06-11..2025-06-17" in x for x in q.alerts)


# --- M6 ---------------------------------------------------------------------------------------------------------------

def test_m6_bars_before_the_official_listing_are_cut_and_the_merger_ratio_is_not_applied(archive_env):
    s, _ = archive_env
    a, _ = sources(s, "2308.TW")                      # listed 1988-12-19 in the fixture: move the listing to 2018-04-30
    a.listed_at = date(2018, 4, 30)
    days = ["2018-04-26", "2018-04-27", "2018-04-30", "2018-05-02"]
    put_bars(s, a, days, [89.0, 89.0, 80.3, 75.7], [5.0, 5.0, 3.8e7, 3.3e7], events={("split_ratio", 2): 0.5})
    svc = MarketDataService(s, ProviderRegistry([FakeYahoo()]), today=date(2026, 10, 15))
    got = svc.load_bars(a, Frequency.D1, date(2018, 4, 20), date(2018, 5, 2))
    assert [d.date().isoformat() for d in got.index] == ["2018-04-30", "2018-05-02"]
    assert got["split_ratio"].tolist() == [1.0, 1.0] and got.attrs["before_listing_cut"]["dropped"] == 2
    assert repo.load_bars(s, a.id, "1d")["split_ratio"].tolist() == [1.0, 1.0, 0.5, 1.0]      # the stored rows stay
    q = svc.quality(a, Frequency.D1, date(2018, 4, 20), date(2018, 5, 2), persist=False)
    assert any("CUT" in x and "official listing date 2018-04-30" in x for x in q.alerts)


def test_m6_a_first_bar_listing_date_cuts_nothing_through_the_service(archive_env):
    s, _ = archive_env
    a, _ = sources(s, "2317.TW")
    a.listed_at = date(2018, 4, 30)
    a.metadata_ = {**a.metadata_, "listed_at_source": {"kind": "source_first_bar", "provider": "yahoo"}}
    put_bars(s, a, ["2018-04-26", "2018-04-30"], [89.0, 80.3], [5.0, 5.0])
    got = MarketDataService(s, ProviderRegistry([FakeYahoo()]), today=date(2026, 10, 15)).load_bars(
        a, Frequency.D1, date(2018, 4, 20), date(2018, 5, 2))
    assert len(got) == 2 and "before_listing_cut" not in got.attrs


# --- M7 ---------------------------------------------------------------------------------------------------------------

def test_m7_a_company_that_leaves_the_list_gets_its_membership_closed_never_erased(env):
    s, df = env
    register_twse_listings(s, df)
    a = s.scalar(select(Asset).where(Asset.symbol == "2330.TW"))
    df2 = df[df["code"] != "2330"].copy()
    df2.attrs = df.attrs
    df2["report_date"] = date(2026, 10, 20)
    out = register_twse_listings(s, df2)
    rows = s.scalars(select(UniverseMembership).where(UniverseMembership.set_code == TWSE_SET_CODE,
                                                      UniverseMembership.asset_id == a.id)).all()
    assert [(m.start_date, m.end_date) for m in rows] == [(date(1994, 9, 5), date(2026, 10, 20))]
    assert out["membership"] == "updated" and out["membership_closed"] == 1 and out["members"] == 12
    assert [f["code"] for f in out["membership_findings"]] == ["membership_closed"]
    assert "2330.TW" in out["membership_findings"][0]["message"] and "NOT concluded" in out["membership_findings"][0]["message"]
    assert s.scalar(select(func.count()).select_from(UniverseMembership)) == 13       # no row was erased
    s.refresh(a)
    assert a.is_active and a.delisted_at is None                  # silence is not a delisting
    again = register_twse_listings(s, df2)
    assert again["membership"] == "unchanged" and again["membership_closed"] == 0     # idempotent


def test_m7_a_company_that_comes_back_gets_a_new_row_and_the_closed_one_stays(env):
    s, df = env
    register_twse_listings(s, df)
    gone = df[df["code"] != "2330"].copy()
    gone.attrs = df.attrs
    gone["report_date"] = date(2026, 10, 20)
    register_twse_listings(s, gone)
    back = df.copy()
    back.attrs = df.attrs
    back["report_date"] = date(2026, 11, 3)
    out = register_twse_listings(s, back)
    a = s.scalar(select(Asset).where(Asset.symbol == "2330.TW"))
    rows = sorted((m.start_date, m.end_date) for m in s.scalars(select(UniverseMembership).where(
        UniverseMembership.set_code == TWSE_SET_CODE, UniverseMembership.asset_id == a.id)))
    assert rows == [(date(1994, 9, 5), date(2026, 10, 20)), (date(2026, 11, 3), None)]
    assert out["membership_reopened"] == 1 and out["membership_findings"][0]["code"] == "membership_reappeared"


def test_m7_a_partial_run_closes_nothing(env):
    s, df = env
    register_twse_listings(s, df)
    out = register_twse_listings(s, df, codes=["2317"], set_code=TWSE_SET_CODE)
    assert out["membership_closed"] == 0 and s.scalar(select(func.count()).select_from(UniverseMembership).where(
        UniverseMembership.end_date.is_not(None))) == 0


# --- M8 ---------------------------------------------------------------------------------------------------------------

def raw_provider(body: bytes, ctype="application/json"):
    return TWSEOpenAPIProvider(client_for(lambda r: json_response(body, ctype=ctype)))


def test_m8_the_raw_payload_is_on_disk_before_it_is_parsed_and_a_rejected_file_is_marked(archive_env):
    s, data_dir = archive_env
    bad = json.dumps([{"unexpected": "shape"}] * 50).encode("utf-8")            # every row violates the schema
    with pytest.raises(TwseSchemaError, match="schema drift"):
        arch.archive_daily(s, raw_provider(bad), data_dir, today=date(2026, 10, 15))
    root = arch.archive_dir(data_dir)
    files = list((root / "received").glob("*.json"))
    raw = [f for f in files if not f.name.endswith(".rejected.json")]
    side = [f for f in files if f.name.endswith(".rejected.json")]
    assert len(raw) == 1 and raw[0].read_bytes() == bad                         # exactly as received, kept
    assert json.loads(side[0].read_text("utf-8"))["kind"] == "schema"
    assert not list(root.glob("????-??-??.json")) and s.scalar(select(func.count()).select_from(SourceBar)) == 0


def test_m8_a_payload_that_is_not_json_is_kept_and_marked_too(archive_env):
    s, data_dir = archive_env
    junk = b'[{"Date": "1151014", '
    with pytest.raises(TwseSchemaError, match="not strict JSON"):
        arch.archive_daily(s, raw_provider(junk), data_dir, today=date(2026, 10, 15))
    received = list((arch.archive_dir(data_dir) / "received").glob("*.json"))
    assert any(f.read_bytes() == junk for f in received) and any(f.name.endswith(".rejected.json") for f in received)


def test_m8_one_bad_row_is_a_finding_and_the_day_is_archived(archive_env):
    s, data_dir = archive_env
    rows = [dict(r) for r in DAILY] + [{**DAILY[4], "Code": f"{3000 + i}"} for i in range(300)]
    next(r for r in rows if r["Code"] == "2317")["ClosingPrice"] = "1,234.5"        # a thousands separator
    out = arch.archive_daily(s, make_provider(rows), data_dir, today=date(2026, 10, 15))
    assert out["file"]["status"] == "stored" and out["trade_date"] == "2026-10-14"
    assert [f["code"] for f in out["row_findings"]] == ["2317"] and out["row_findings"][0]["reason"] == "row_schema"
    assert out["database"]["written"] == 10                          # the other listings of the day were archived
    a, src = sources(s, "2317.TW")
    assert repo.load_source_bars(s, a.id, src["twse_openapi"].provider_id, "1d").empty      # the bad row gave no bar
    manifest = json.loads((arch.archive_dir(data_dir) / "2026-10-14.manifest.json").read_text("utf-8"))
    assert manifest["row_findings_count"] == 3 and "2317" in {f["code"] for f in manifest["row_findings"]}   # + 2 without OHLC


def test_m8_row_noise_below_the_threshold_does_not_abort_the_day():
    rows = []
    for i in range(300):
        r = dict(DAILY[4])
        r["Code"] = f"{1000 + i}"
        rows.append(r)
    rows[7]["ClosingPrice"] = "1,234.5"
    rows[9] = {**rows[9], "Extra": "x"}
    snap = parse_daily(rows, {}, lenient=True)
    reasons = sorted(f["reason"] for f in snap.findings)
    assert reasons == ["row_schema", "row_schema"] and len(snap.bars) == 298 and snap.row_count == 300
    with pytest.raises(TwseSchemaError):
        parse_daily(rows, {})                                                      # strict mode is unchanged
    rows2 = rows + [dict(rows[0])]                                                 # a duplicated code
    assert "duplicate_code" in {f["reason"] for f in parse_daily(rows2, {}, lenient=True).findings}
    rows3 = [dict(r) for r in rows]
    rows3[3]["Date"] = "1151013"
    s3 = parse_daily(rows3, {}, lenient=True)
    assert s3.trade_date == date(2026, 10, 14) and any(f["reason"] == "other_date" for f in s3.findings)


def test_m8_revision_rule_first_canonical_later_ones_kept_and_flagged_database_untouched(archive_env):
    s, data_dir = archive_env
    first = arch.archive_daily(s, make_provider(DAILY), data_dir, today=date(2026, 10, 15))
    rows = [dict(r) for r in DAILY]
    next(r for r in rows if r["Code"] == "2330")["ClosingPrice"] = "2491.00"
    second = arch.archive_daily(s, make_provider(rows), data_dir, today=date(2026, 10, 15))
    third = arch.archive_daily(s, make_provider(rows), data_dir, today=date(2026, 10, 15))
    root = arch.archive_dir(data_dir)
    m1 = json.loads((root / "2026-10-14.manifest.json").read_text("utf-8"))
    rev = next(f for f in root.glob("2026-10-14.rev-*.manifest.json"))
    m2 = json.loads(rev.read_text("utf-8"))
    assert first["file"]["status"] == "stored" and m1["canonical"] is True
    assert second["file"]["status"] == "revision" and m2["canonical"] is False and m2["revision_of"]["sha256"] == \
        m1["sha256"]
    assert third["file"]["status"] == "revision" and len(list(root.glob("2026-10-14.rev-*.manifest.json"))) == 1
    assert "database" not in second and "database" not in third
    assert "first accepted" in arch.__doc__.lower() and "REVISION RULE" in arch.__doc__


# --- L1 / L3 / L2 -----------------------------------------------------------------------------------------------------

class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def counting_provider(handler):
    calls = []
    client = client_for(lambda r: (calls.append(1), handler(r))[1])
    clock = Clock()
    return TWSEOpenAPIProvider(client, clock=clock), calls, clock


def test_l1_the_latest_day_is_cached_for_a_ttl_then_requested_again():
    p, calls, clock = counting_provider(lambda r: json_response(DAILY))
    day = date(2026, 10, 14)
    p.fetch_bars("2330", Frequency.D1, day, day)
    p.fetch_bars("2317", Frequency.D1, day, day)
    assert len(calls) == 1                                          # one request serves the whole TTL
    clock.t = TWSEOpenAPIProvider.snapshot_ttl_seconds + 1
    p.fetch_bars("2330", Frequency.D1, day, day)
    assert len(calls) == 2
    p.invalidate()
    p.fetch_bars("2330", Frequency.D1, day, day)
    assert len(calls) == 3


def test_l1_the_gates_also_guard_fetch_bars():
    full = [{**DAILY[4], "Code": f"{1000 + i}"} for i in range(100)]
    state = {"rows": full}
    p, calls, clock = counting_provider(lambda r: json_response(state["rows"]))
    p.fetch_bars("1000", Frequency.D1, date(2026, 10, 14), date(2026, 10, 14))
    clock.t = TWSEOpenAPIProvider.snapshot_ttl_seconds + 1
    state["rows"] = full[:30]                                        # the next file collapses to 30%
    with pytest.raises(TwseIntegrityError, match="suspicious collapse"):
        p.fetch_bars("1000", Frequency.D1, date(2026, 10, 14), date(2026, 10, 14))
    # Last-Modified going backwards
    p2, _, clock2 = counting_provider(lambda r: json_response(full, headers={"last-modified": LAST_MODIFIED}))
    p2.fetch_bars("1000", Frequency.D1, date(2026, 10, 14), date(2026, 10, 14))
    clock2.t = TWSEOpenAPIProvider.snapshot_ttl_seconds + 1
    p2.client._transport = httpx.MockTransport(lambda r: json_response(full, headers={
        "last-modified": "Tue, 13 Oct 2026 21:20:44 GMT"}))
    with pytest.raises(TwseIntegrityError, match="OLDER"):
        p2.fetch_bars("1000", Frequency.D1, date(2026, 10, 14), date(2026, 10, 14))


def test_l3_a_code_absent_from_the_file_is_data_not_available_and_leaves_no_coverage(archive_env):
    p = make_provider(DAILY)
    day = date(2026, 10, 14)
    with pytest.raises(DataUnavailableError, match="not in the official STOCK_DAY_ALL"):
        p.fetch_bars("1589", Frequency.D1, day, day)
    assert p.fetch_bars("00625K", Frequency.D1, day, day).empty       # listed without OHLC: a real "no bar" day
    s, data_dir = archive_env
    out = arch.archive_daily(s, make_provider(DAILY), data_dir, today=date(2026, 10, 15))
    assert out["database"]["absent_from_file"] == ["1589", "4155"]
    cov = {r.source_id for r in s.scalars(select(DataIngestion).where(DataIngestion.provider_code == "twse_openapi"))}
    assert not {"1589", "4155"} & cov                                  # no coverage recorded for them
    codes = {f["code"] for f in out["findings"]}
    assert "tw_registered_absent_from_file" in codes


def test_l2_the_policy_is_on_the_production_paths(archive_env, monkeypatch, capsys):
    s, data_dir = archive_env
    # archive: a transient failure is the error itself - never a substitute
    def boom(r):
        raise httpx.ConnectError("down")
    with pytest.raises(TwseTransientError):
        arch.archive_daily(s, TWSEOpenAPIProvider(TwseClient(throttle=SerialThrottle(0),
                                                             transport=httpx.MockTransport(boom))), data_dir)
    # universe CLI: a transient failure of the reference is a structured warning, nothing is registered, exit 3
    from lmf_quant.services import universes

    def failing(self):
        raise TwseTransientError("HTTP 503")
    monkeypatch.setattr(TWSEOpenAPIProvider, "fetch_companies", failing)
    assert universes._cli_twse([]) == 3
    out = json.loads(capsys.readouterr().out)
    assert out["registered"] is False and out["warnings"][0]["code"] == "tw_reference_unavailable"
    # a refusal / schema error is NOT softened into a warning
    def refuse(self):
        raise tw.TwseRefusal("HTTP 403")
    monkeypatch.setattr(TWSEOpenAPIProvider, "fetch_companies", refuse)
    with pytest.raises(tw.TwseRefusal):
        universes._cli_twse([])


def test_capabilities_object_is_still_valid():
    assert isinstance(TWSEOpenAPIProvider().capabilities, ProviderCapabilities)
