"""Audit rt7 M5 / M6 / H2 (2026-10-16), pure functions, no database, no network:

* M5 - a trading SUSPENSION filler (volume 0, open = high = low = close, on a real session) is not tradable on XTAI /
  ROCO: withheld with a record, never deleted, events kept, a missing volume is not zero, other calendars untouched;
* M6 - bars before an OFFICIAL listing date are cut (a predecessor's spliced history), the merger ratio on the listing
  day is not applied; a first-bar date never cuts anything;
* H2 - the Taiwanese +-10% return check (``tw_run_warnings``) as a warning."""

from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd

from lmf_quant.data import calendars
from lmf_quant.data.calendars import expected_sessions, withhold_suspension_bars
from lmf_quant.data.data_tier import DATA_WARNING_CODES, tw_run_warnings
from lmf_quant.data.listing_bounds import cut_before_official_listing, official_listing_date
from lmf_quant.data.quality import listing_cut_alert, suspension_alert
from lmf_quant.data.schema import BAR_COLUMNS


def frame(days, close, volume, **extra):
    idx = pd.DatetimeIndex(days, tz="UTC", name="ts")
    c = np.asarray(close, dtype="float64")
    df = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "adj_close": np.nan, "volume": volume,
                       "dividends": 0.0, "split_ratio": 1.0}, index=idx)[BAR_COLUMNS]
    for k, v in extra.items():
        df[k] = v
    return df


# --- M5 ---------------------------------------------------------------------------------------------------------------

def test_the_0050_halt_of_june_2025_is_withheld_but_the_library_calls_those_days_sessions():
    days = ["2025-06-10", "2025-06-11", "2025-06-12", "2025-06-13", "2025-06-16", "2025-06-17", "2025-06-18"]
    sessions = {d.date().isoformat() for d in expected_sessions("XTAI", "2025-06-09", "2025-06-18")[0]}
    assert set(days) <= sessions                          # why withhold_non_session_bars never saw them (rt7 M5)
    bars = frame(days, [45.33, 47.16, 47.16, 47.16, 47.16, 47.16, 47.57], [1e6, 0, 0, 0, 0, 0, 2e6])
    bars.attrs["source"] = "x"
    out, rec = withhold_suspension_bars(bars, "XTAI")
    assert [d.date().isoformat() for d in out.index] == ["2025-06-10", "2025-06-18"]
    assert rec["withheld"] == 5 and rec["runs"] == [["2025-06-11", "2025-06-17"]] and rec["calendar"] == "XTAI"
    assert len(bars) == 7 and out.attrs["source"] == "x"             # the input (the stored rows) is untouched
    text = suspension_alert(rec)
    assert "SUSPENSION" in text and "2025-06-11..2025-06-17" in text and "never filled" in text


def test_roco_uses_the_same_calendar_so_the_same_rule():
    bars = frame(["2025-06-10", "2025-06-11"], [10.0, 10.0], [100.0, 0.0])
    assert withhold_suspension_bars(bars, "ROCO")[1]["withheld"] == 1


def test_only_zero_volume_flat_bars_are_suspensions():
    days = ["2025-06-10", "2025-06-11", "2025-06-12", "2025-06-13", "2025-06-16"]
    bars = frame(days, [10.0, 10.0, 10.0, 10.0, 10.0], [100.0, 0.0, np.nan, 5.0, 0.0])
    bars.loc[bars.index[4], "high"] = 10.5                       # zero volume but a range: not a plain filler
    out, rec = withhold_suspension_bars(bars, "XTAI")
    assert rec["dates"] == ["2025-06-11"]                         # NaN volume is NOT zero; a traded flat day is kept
    assert len(out) == 4


def test_a_dividend_or_split_on_a_suspension_like_bar_is_kept_and_reported():
    bars = frame(["2025-06-10", "2025-06-11", "2025-06-12"], [10.0, 10.0, 10.0], [100.0, 0.0, 0.0])
    bars.loc[bars.index[1], "dividends"] = 0.5
    out, rec = withhold_suspension_bars(bars, "XTAI")
    assert rec["withheld"] == 1 and rec["kept_with_events"] == ["2025-06-11"] and len(out) == 2
    assert "KEPT" in suspension_alert(rec)


def test_other_calendars_and_clean_series_are_untouched():
    bars = frame(["2025-06-10", "2025-06-11"], [10.0, 10.0], [100.0, 0.0])
    same, none = withhold_suspension_bars(bars, "XNYS")
    assert none is None and same is bars
    clean = frame(["2025-06-10", "2025-06-11"], [10.0, 11.0], [100.0, 50.0])
    assert withhold_suspension_bars(clean, "XTAI") == (clean, None) or withhold_suspension_bars(clean, "XTAI")[1] is None


def test_the_rule_is_scoped_to_xtai_and_xkrx_is_not_silently_included():
    assert calendars.SUSPENSION_BARS_WITHHELD == frozenset({"XTAI"})
    assert "XTAI" in calendars.NON_SESSION_BARS_WITHHELD


# --- M6 ---------------------------------------------------------------------------------------------------------------

def asset(kind, listed=date(2018, 4, 30)):
    return SimpleNamespace(listed_at=listed, metadata_={"listed_at_source": {"kind": kind}} if kind else {})


def test_bars_before_the_official_listing_are_cut_and_the_merger_ratio_is_not_applied():
    days = ["2018-04-26", "2018-04-27", "2018-04-30", "2018-05-02"]
    bars = frame(days, [89.0, 89.0, 80.3, 75.7], [0, 0, 3.8e7, 3.3e7])
    bars.loc[bars.index[0], "dividends"] = 1.5
    bars.loc[bars.index[2], "split_ratio"] = 0.5                  # the ASE 2311 -> 3711 conversion ratio
    out, rec = cut_before_official_listing(bars, asset("official_list"))
    assert [d.date().isoformat() for d in out.index] == ["2018-04-30", "2018-05-02"]
    assert out["split_ratio"].tolist() == [1.0, 1.0]
    assert rec["dropped"] == 2 and rec["first"] == "2018-04-26" and rec["last"] == "2018-04-27"
    assert rec["events_dropped"] == {"dividends": 1} and rec["split_reset"] == {"date": "2018-04-30", "was": 0.5}
    assert bars.loc[bars.index[2], "split_ratio"] == 0.5          # the stored frame is untouched
    text = listing_cut_alert(rec)
    assert "CUT" in text and "2018-04-30" in text and "NOT applied" in text


def test_a_first_bar_date_or_no_provenance_never_cuts_anything():
    bars = frame(["2018-04-26", "2018-04-30"], [89.0, 80.3], [5.0, 5.0])
    for kind in ("source_first_bar", "source_first_bar_legacy", "user", None):
        out, rec = cut_before_official_listing(bars, asset(kind))
        assert rec is None and out is bars
    assert official_listing_date(asset("official_list")) == date(2018, 4, 30)
    assert official_listing_date(asset("source_first_bar")) is None


def test_a_series_that_starts_on_or_after_the_listing_is_unchanged():
    bars = frame(["2018-04-30", "2018-05-02"], [80.3, 75.7], [5.0, 5.0])
    out, rec = cut_before_official_listing(bars, asset("official_list"))
    assert rec is None and out is bars


# --- H2: the +-10% return check ---------------------------------------------------------------------------------------

def listing(symbol, venue="XTAI", cls="equity", listed=date(2015, 1, 5)):
    return SimpleNamespace(symbol=symbol, exchange=venue, asset_class=cls, listed_at=listed)


def prices(values):
    days = pd.bdate_range("2025-01-02", periods=len(values), tz="UTC", name="ts")
    return frame(days, values, 10.0)


def test_a_return_beyond_the_daily_limit_is_a_warning_naming_the_date():
    frames = {"0050.TW": prices([180.0] * 5 + [45.0] * 5), "OK.TW": prices([100.0, 105.0, 99.0, 104.0, 100.0])}
    out = tw_run_warnings([listing("0050.TW", cls="etf"), listing("OK.TW")], frames, "2025-01-01", "2025-12-31")
    assert len(out) == 1 and out[0]["code"] == "tw_return_outside_price_limit" and out[0]["level"] == "warning"
    assert "0050.TW [2025-01-09]" in out[0]["message"] and "OK.TW" not in out[0]["message"]
    assert "NOT VERIFIED" in out[0]["message"] and "data NOT changed" in out[0]["message"]
    assert "tw_return_outside_price_limit" in DATA_WARNING_CODES


def test_indexes_other_venues_ipo_days_and_the_period_are_not_flagged():
    big = prices([100.0] * 8 + [50.0] * 4)                        # the drop is the 9th bar
    frames = {"^TWII": big, "AAPL": big, "NEW.TW": big, "OLD.TW": big}
    assets = [listing("^TWII", cls="index"), listing("AAPL", venue="XNAS"), listing("NEW.TW", listed=date(2025, 1, 10)),
              listing("OLD.TW")]
    out = tw_run_warnings(assets, frames, "2025-01-01", "2025-12-31")
    assert len(out) == 1 and out[0]["message"].startswith("OLD.TW [")
    assert tw_run_warnings(assets, frames, "2026-01-01", "2026-12-31") == []        # outside the run period
