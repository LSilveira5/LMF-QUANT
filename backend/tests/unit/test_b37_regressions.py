"""B3.7 freeze audit - regressions of the corrections (engine 0.15.1). Pure tests, no network, no database.

* recorded meanings restored (``backtest.execution_rules`` notes): rules_v2 runs recorded before the XTAI suspension rule
  (run 8099e4d8) resolve by their recorded instant to ``RULES_V2_NO_SUSPENSION``; rules_v4 runs the XBOM calendar as its only
  record (run 06725191) did. The records themselves are byte-identical.
* PIT-4: a listing inactive TODAY whose delisting date is after the run's end is not written off in that run.
* risk_free_tail: bars after the last risk-free observation inside the 7-day tolerance are stated (numbers unchanged).
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest import execution_rules as xr
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.data import calendars as C
from lmf_quant.data.calendars import expected_sessions, withhold_non_session_bars, withhold_suspension_bars

# the execution_rules records exactly as the live database holds them (data_snapshot.execution_rules)
REC_8099E4D8 = {"version": "rules_v2", "late_entry": "renormalize_v1", "whole_shares": "base_price_v1",
                "history_backfill": "source_backfill_v1"}
REC_27F26A19 = dict(REC_8099E4D8)
REC_06725191 = {"version": "rules_v4", "closures": "evidenced_v1", "late_entry": "renormalize_v1",
                "whole_shares": "base_price_v1", "suspension_bars": "xtai_xkrx_v1", "history_backfill": "source_backfill_v1"}
CREATED_8099E4D8 = datetime(2026, 10, 16, 2, 51, 43, 612714, tzinfo=UTC)
CREATED_27F26A19 = datetime(2026, 10, 16, 17, 33, 15, 644365, tzinfo=UTC)


def flat_bars(days, flat_days, volume=1e5):
    idx = pd.DatetimeIndex(pd.to_datetime(days), tz="UTC")
    c = pd.Series(np.linspace(100, 110, len(idx)), index=idx)
    flat = idx.isin(pd.DatetimeIndex(pd.to_datetime(flat_days), tz="UTC"))
    return pd.DataFrame({"open": c * np.where(flat, 1.0, 0.995), "high": c * np.where(flat, 1.0, 1.01),
                         "low": c * np.where(flat, 1.0, 0.99), "close": c, "adj_close": np.nan,
                         "volume": np.where(flat, 0.0, volume), "dividends": 0.0, "split_ratio": 1.0}, index=idx)


# --- rules_v2 recorded before the XTAI suspension rule (8099e4d8 vs 27f26a19) ---------------------------------------------

def test_the_two_recorded_rules_v2_taiwan_runs_resolve_by_their_recorded_instant():
    assert REC_8099E4D8 == xr.record(xr.RULES_V2)                         # both records are the plain rules_v2 record
    assert xr.version_of_record(REC_8099E4D8, recorded_at=CREATED_8099E4D8) == xr.RULES_V2_NO_SUSPENSION
    assert xr.version_of_record(REC_27F26A19, recorded_at=CREATED_27F26A19) == xr.RULES_V2
    assert xr.version_of_record(REC_8099E4D8) == xr.RULES_V2               # no instant: as before (snapshots, paper)
    # the instant as stored (naive UTC) or as ISO text
    assert xr.version_of_record(REC_8099E4D8, recorded_at=CREATED_8099E4D8.replace(tzinfo=None)) == xr.RULES_V2_NO_SUSPENSION
    assert xr.version_of_record(REC_8099E4D8, recorded_at="2026-10-16T02:51:43.612714+00:00") == xr.RULES_V2_NO_SUSPENSION
    assert CREATED_8099E4D8 < xr.XTAI_SUSPENSION_RECORDED_FROM <= CREATED_27F26A19


def test_the_restored_rules_v2_withholds_no_suspension_filler_and_its_record_says_so():
    v = xr.RULES_V2_NO_SUSPENSION
    assert xr.suspension_calendars(v) == frozenset() and xr.suspension_calendars(xr.RULES_V2) == frozenset({"XTAI"})
    rec = xr.record(v)
    assert rec == {**xr.record(xr.RULES_V2), "suspension_bars": "none_v0"} and rec["version"] == "rules_v2"
    # a rerun recorded NOW keeps the meaning: the explicit key decides, whatever the instant
    assert xr.version_of_record(rec, recorded_at=datetime(2030, 1, 1, tzinfo=UTC)) == v
    assert xr.version_of_record(rec) == v
    # everything else is rules_v2
    for f in (xr.closure_calendars, xr.history_backfill, xr.ledger_accounting, xr.knowledge_rule, xr.bar_load_rules):
        assert f(v) == f(xr.RULES_V2)
    assert xr.VERSIONS[v]["late_entry"] == xr.VERSIONS[xr.RULES_V2]["late_entry"]
    assert xr.DEFAULT_RULES_NEW_RUNS == xr.RULES_V12      # V12; B4.2c; F0.3; C9: rules_v9 = rules_v8 + the calendar pin


def test_the_internal_version_is_never_a_label_and_none_v0_belongs_to_rules_v2_only():
    with pytest.raises(ValueError, match="internal"):
        xr.version_of_record({"version": xr.RULES_V2_NO_SUSPENSION})
    with pytest.raises(ValueError, match="only in rules_v2"):
        xr.version_of_record({**xr.record(xr.RULES_V3), "suspension_bars": "none_v0"})
    # a version that already names its suspension rule is never re-interpreted by the instant
    for v in (xr.RULES_V3, xr.RULES_V4, xr.RULES_V5, xr.RULES_V8):
        assert xr.version_of_record(xr.record(v), recorded_at=CREATED_8099E4D8) == v
    assert xr.version_of_record(None, recorded_at=CREATED_8099E4D8) == xr.RULES_V0       # rules_v0 / v1 untouched


def test_the_2021_08_17_style_filler_is_traded_under_the_restored_rules_v2_and_withheld_under_rules_v2():
    days = ["2021-08-13", "2021-08-16", "2021-08-17", "2021-08-18"]
    bars = flat_bars(days, ["2021-08-17"])
    kept, rec = withhold_suspension_bars(bars, "XTAI", xr.suspension_calendars(xr.RULES_V2_NO_SUSPENSION))
    assert rec is None and len(kept) == 4                                # 8099e4d8: 2,859 rows, the bar traded
    out, rec = withhold_suspension_bars(bars, "XTAI", xr.suspension_calendars(xr.RULES_V2))
    assert rec["dates"] == ["2021-08-17"] and len(out) == 3              # 27f26a19 and every later run


# --- rules_v4 and XBOM (06725191) ------------------------------------------------------------------------------------------

def test_rules_v4_runs_the_xbom_calendar_as_its_only_record_did_and_the_record_is_unchanged():
    assert xr.record(xr.RULES_V4) == REC_06725191 and "closures_sha256" not in xr.record(xr.RULES_V4)
    assert xr.version_of_record(REC_06725191, recorded_at=datetime(2026, 10, 16, 20, 36, 33, tzinfo=UTC)) == xr.RULES_V4
    v4, v5 = xr.closure_calendars(xr.RULES_V4), xr.closure_calendars(xr.RULES_V5)
    assert v4 == v5 and v4.table == "evidenced_v2"                       # the content the run was recorded with
    assert xr.suspension_calendars(xr.RULES_V4) == xr.suspension_calendars(xr.RULES_V5) == frozenset({"XTAI", "XKRX", "XBOM"})
    # the Muhurat sessions the rerun had dropped are sessions again; the 2026-01-15 closure filler is still withheld
    lo, hi = "2017-10-16", "2025-10-24"
    sessions = set(expected_sessions("XBOM", lo, hi, v4)[0].date)
    for d in (date(2017, 10, 19), date(2018, 11, 7), date(2019, 10, 27), date(2020, 11, 14), date(2021, 11, 4),
              date(2022, 10, 24), date(2024, 11, 1), date(2025, 10, 21)):
        assert d in sessions
    bars = flat_bars(["2017-10-18", "2017-10-19", "2017-10-23", "2026-01-14", "2026-01-15", "2026-01-16"], [])
    out, rec = withhold_non_session_bars(bars, "XNSE", v4)
    assert rec["dates"] == ["2026-01-15"] and "2017-10-19" in {d.date().isoformat() for d in out.index}
    # the 2025-03-18 suspension filler the run withheld is withheld again
    susp = flat_bars(["2025-03-17", "2025-03-18", "2025-03-19"], ["2025-03-18"])
    assert withhold_suspension_bars(susp, "XNSE", xr.suspension_calendars(xr.RULES_V4))[1]["dates"] == ["2025-03-18"]


def test_rules_v4_changes_nothing_for_xtai_and_xkrx_and_rules_v3_has_no_xbom():
    v1 = C.Overlay({"XTAI", "XKRX"})                                      # the evidenced_v1 table
    v4 = xr.closure_calendars(xr.RULES_V4)
    for code in ("XTAI", "XKRX"):
        assert expected_sessions(code, "2021-01-01", "2026-10-15", v4)[0].equals(
            expected_sessions(code, "2021-01-01", "2026-10-15", v1)[0])
    assert C.overlay_table(v4).closures == C.OVERLAY_TABLES["evidenced_v1"].closures
    assert C.OVERLAY_SHA256["evidenced_v2"] == C.OVERLAY_TABLES["evidenced_v2"].sha256()     # the pinned table it reads
    assert "XBOM" not in xr.closure_calendars(xr.RULES_V3) and "XBOM" not in xr.suspension_calendars(xr.RULES_V3)


# --- PIT-4: a future delisting never writes off a run that ends before it --------------------------------------------------

def _redeem(asset, delisting_value="zero", end="2020-12-31", cut=1):
    idx = pd.DatetimeIndex(pd.bdate_range("2020-12-21", end), tz="UTC")
    close = np.full((len(idx), 1), 10.0)
    close[-cut:, 0] = np.nan                      # the data ends ``cut`` bars before the run's end
    stub = SimpleNamespace(_xr=xr.RULES_V8, _red_pay={})
    warnings: list[dict] = []
    out, value, info = BacktestRunner._redemptions(stub, [asset], idx, close,
                                                   SimpleNamespace(delisting_value=delisting_value), warnings, frames=None)
    return idx, out, value, info, warnings


def _listing(delisted_at, is_active):
    return SimpleNamespace(symbol="ILIQ3", delisted_at=delisted_at, is_active=is_active, asset_class="equity",
                           metadata_={}, security_id=None, id=1)


@pytest.mark.parametrize("rules", [xr.RULES_V0, xr.RULES_V6, xr.RULES_V7, xr.RULES_V8])
def test_an_inactive_listing_delisted_after_the_run_is_not_written_off(rules):
    """The audit's FINDING (b37 pit) as a regression: inactive today, delisted 2025-06-30, run ending 2020-12-31 - the
    position stays marked at its last price (no write-off with delisting_value="zero"), under every rules version."""
    idx = pd.DatetimeIndex(pd.bdate_range("2020-12-21", "2020-12-31"), tz="UTC")
    close = np.full((len(idx), 1), 10.0)
    close[-1, 0] = np.nan
    stub = SimpleNamespace(_xr=rules, _red_pay={})
    out, value, info = BacktestRunner._redemptions(stub, [_listing(date(2025, 6, 30), False)], idx, close,
                                                   SimpleNamespace(delisting_value="zero"), [], frames=None)
    assert out[0] == -1 and np.isnan(value[0]) and info == {}


def test_a_delisting_inside_the_window_is_still_written_off():
    idx, out, value, info, w = _redeem(_listing(date(2020, 12, 30), False))
    assert out[0] == len(idx) - 2 and value[0] == 0.0 and info["ILIQ3"]["delisted"] == "2020-12-30"
    assert any(x["code"] == "delisted" for x in w)


def test_an_inactive_listing_without_a_date_whose_data_ends_in_the_window_is_delisted_as_before():
    idx, out, value, info, w = _redeem(_listing(None, False))
    assert out[0] == len(idx) - 2 and value[0] == 0.0 and info["ILIQ3"]["delisted"] == "inactive"


def test_an_active_listing_whose_data_ends_is_not_delisted():
    idx, out, value, info, w = _redeem(_listing(None, True), end="2021-01-29", cut=15)
    assert out[0] == -1 and info == {}
    # an inactive listing with a FUTURE date gets the same data_ends notice as an active one (never a write-off)
    idx, out, value, info, w2 = _redeem(_listing(date(2025, 6, 30), False), end="2021-01-29", cut=15)
    assert out[0] == -1 and info == {}
    assert [x["code"] for x in w] == [x["code"] for x in w2] == ["data_ends"]


# --- risk_free_tail ---------------------------------------------------------------------------------------------------------

def _rf(last_obs: str, index_end: str = "2026-10-14"):
    index = pd.DatetimeIndex(pd.bdate_range("2026-09-01", index_end), tz="UTC")
    obs_days = pd.bdate_range("2026-08-20", last_obs)
    growth = pd.Series(np.cumprod(np.full(len(obs_days), 1.0005)), index=obs_days.tz_localize("UTC"))
    data = SimpleNamespace(data_series=lambda code: SimpleNamespace(provider_code="bcb", source_id="12", unit="pct"),
                           rate_growth=lambda code, s, e: growth)
    stub = SimpleNamespace(data=data)
    cfg = SimpleNamespace(risk_free="CDI", currency="BRL")
    warnings: list[dict] = []
    rf, info = BacktestRunner._risk_free(stub, cfg, index, warnings)
    return index, rf, warnings


def test_the_bars_after_the_last_rate_inside_the_tolerance_are_stated_and_still_accrue_zero():
    index, rf, w = _rf("2026-10-12")
    tail = [x for x in w if x["code"] == "risk_free_tail"]
    assert len(tail) == 1 and tail[0]["level"] == "warning" and "risk_free_coverage" not in {x["code"] for x in w}
    assert "after 2026-10-12" in tail[0]["message"] and "last 2 bar(s) (2026-10-13..2026-10-14)" in tail[0]["message"]
    assert (rf.loc["2026-10-13":] == 0.0).all() and (rf.loc["2026-09-02":"2026-10-12"] > 0).all()   # numbers unchanged


def test_full_coverage_says_nothing_and_a_long_gap_keeps_the_coverage_warning_only():
    _, _, w = _rf("2026-10-14")
    assert not {x["code"] for x in w} & {"risk_free_tail", "risk_free_coverage"}
    _, _, w = _rf("2026-09-30")
    assert {x["code"] for x in w} & {"risk_free_tail", "risk_free_coverage"} == {"risk_free_coverage"}
