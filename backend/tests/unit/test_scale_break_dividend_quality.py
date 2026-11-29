"""Generic provider safeguards (2026-10-12, Yahoo JP ETFs) under the data-quality policy of the same day: grave data
errors (price-scale break with no split, implausible dividend, pre-split-unit dividend) are REPORTED and stop new runs
(tests/integration/test_data_quality_gate.py) - nothing is corrected. No network. SYNTHETIC frames with the values
Yahoo served on 2026-10-12 for 1306.T (TOPIX ETF: 10:1 split of 2015-01 not recorded, 1442 -> 143.3; 2026-03-30/31
printed in a tenth of the scale) and 1321.T (Nikkei 225 ETF: Yahoo split 1:100 on 2026-10-05 applied to the prices
but not to the 2013-2025 dividends)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lmf_quant.core.enums import Frequency, PriceAdjustment
from lmf_quant.data.adjustments import apply_price_adjustment, implausible_dividends
from lmf_quant.data.quality import build_quality_report, dividend_checks, grave_data_errors, scale_breaks
from lmf_quant.data.schema import BAR_COLUMNS


def _bars(closes, days, div=None, split=None):
    c = pd.Series(closes, index=pd.DatetimeIndex(days, tz="UTC"), dtype="float64")
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "adj_close": np.nan, "volume": 1000.0,
                         "dividends": div if div is not None else 0.0,
                         "split_ratio": split if split is not None else 1.0})[BAR_COLUMNS]


DAYS_1306 = ["2014-12-26", "2014-12-29", "2014-12-30", "2015-01-05", "2015-01-06", "2026-03-26", "2026-03-27",
             "2026-03-30", "2026-03-31", "2026-04-01", "2026-04-02"]
CLOSE_1306 = [1461.0, 1459.0, 1442.0, 143.3, 139.4, 382.6, 382.7, 37.64, 37.14, 389.2, 383.0]


def test_power_of_ten_breaks_without_a_split_are_found_with_their_reversal():
    breaks, mask = scale_breaks(_bars(CLOSE_1306, DAYS_1306))
    assert [(b["ts"][:10], b["power_of_ten"]) for b in breaks] == [("2015-01-05", -1), ("2026-03-30", -1),
                                                                  ("2026-04-01", 1)]
    assert breaks[0]["reverted_on"] is None                       # the 2015 split never adjusted: not reverted
    assert breaks[1]["reverted_on"] == "2026-04-01" and breaks[2]["reverts"] == "2026-03-30"
    assert int(mask.sum()) == 3


def test_a_recorded_split_or_an_ordinary_move_is_not_a_scale_break():
    days = ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"]
    split = pd.Series([1.0, 1.0, 10.0, 1.0], index=pd.DatetimeIndex(days, tz="UTC"))
    assert scale_breaks(_bars([100.0, 100.0, 10.0, 10.0], days, split=split))[0] == []
    # -50% / +300% are not powers of ten; x0.085 is outside the 10% tolerance
    assert scale_breaks(_bars([100.0, 50.0, 200.0, 200.0], days))[0] == []
    assert scale_breaks(_bars([100.0, 100.0, 8.5, 8.5], days))[0] == []


def test_quality_report_alerts_say_possible_unrecorded_event_and_the_stop_rule():
    q = build_quality_report(_bars(CLOSE_1306, DAYS_1306), Frequency.D1, None, profile="equity")
    alert = next(a for a in q.alerts if "price-scale break" in a)
    assert alert.startswith("DATA QUALITY (grave): 3 price-scale break(s) with no split recorded")
    assert "possible unrecorded split or unit change" in alert and "data_quality_override" in alert
    assert "2015-01-05 (x0.0994, not reverted)" in alert and "2026-03-30 (x0.0984, reverted 2026-04-01)" in alert
    assert "WRONG" not in alert and len(q.scale_breaks) == 3


DAYS_1321 = ["2025-07-07", "2025-07-08", "2025-07-09", "2026-07-07", "2026-07-08", "2026-07-09"]
CLOSE_1321 = [407.7, 409.3, 410.0, 710.6, 696.4, 700.0]
DIV_1321 = [0.0, 723.0, 0.0, 0.0, 8.12, 0.0]                     # 723 per pre-split unit; 8.12 after Yahoo's split


def test_implausible_dividend_is_a_grave_error_and_is_never_corrected():
    bars = _bars(CLOSE_1321, DAYS_1321, div=pd.Series(DIV_1321, index=pd.DatetimeIndex(DAYS_1321, tz="UTC")))
    assert implausible_dividends(bars).tolist() == [False, True, False, False, False, False]
    for mode in PriceAdjustment:                                   # no exclusion in any mode (policy 2026-10-12)
        res = apply_price_adjustment(bars, mode)
        assert res.bars["dividends"].tolist() == DIV_1321
        assert not any("DATA QUALITY" in w for w in res.warnings)
    assert grave_data_errors(bars) == [{"type": "implausible_dividend", "date": "2025-07-08",
                                        "detail": "2025-07-08 (723 vs close 407.7, 177%)"}]
    assert grave_data_errors(bars, start="2026-01-01") == []      # outside the period: not counted
    q = build_quality_report(bars, Frequency.D1, None, profile="equity")
    alert = next(a for a in q.alerts if "previous close" in a)
    assert alert.startswith("DATA QUALITY (grave): 1 dividend(s) above 50% of the previous close")
    assert "Not corrected" in alert


def test_a_dividend_in_a_pre_split_unit_after_a_scale_break_is_grave():
    """1306.T 2015-07-10: 23 JPY per pre-split unit on a post-split close of ~161 (14%), after the unrecorded 10:1
    split of 2015-01-05, among ~1.6% yields."""
    days = ["2013-07-09", "2013-07-10", "2014-07-09", "2014-07-10", "2014-12-30", "2015-01-05", "2015-01-06",
            "2015-07-09", "2015-07-10", "2015-07-13"]
    closes = [1200.0, 1212.0, 1270.0, 1278.0, 1442.0, 143.3, 139.4, 161.0, 161.2, 162.0]
    divs = [0.0, 19.4, 0.0, 20.6, 0.0, 0.0, 0.0, 0.0, 23.0, 0.0]
    idx = pd.DatetimeIndex(days, tz="UTC")
    bars = _bars(closes, days, div=pd.Series(divs, index=idx))
    implausible, suspect, pre_split = dividend_checks(bars, scale_breaks(bars)[0])
    assert implausible == [] and suspect == []
    assert [(d["ts"][:10], d["scale_break"]) for d in pre_split] == [("2015-07-10", "2015-01-05")]
    assert [e["type"] for e in grave_data_errors(bars)] == ["scale_break", "pre_split_unit_dividend"]


def test_a_high_dividend_without_a_scale_break_is_only_suspect():
    days = pd.date_range("2013-07-08", periods=9, freq="91D", tz="UTC")
    closes = [161.0, 162.0, 160.0, 161.2, 122.7, 164.8, 175.8, 161.1, 158.3]
    divs = [0.0, 2.6, 0.0, 23.0, 2.73, 2.6, 3.05, 3.33, 3.29]
    bars = _bars(closes, days, div=pd.Series(divs, index=days))
    _, suspect, pre_split = dividend_checks(bars, scale_breaks(bars)[0])
    assert pre_split == [] and suspect == []        # only ONE earlier dividend at 2015: median needs 2 (causal)
    divs[1], divs[2] = 2.6, 2.5
    bars = _bars(closes, days, div=pd.Series(divs, index=days))
    _, suspect, pre_split = dividend_checks(bars, scale_breaks(bars)[0])
    assert pre_split == [] and [s["ts"][:10] for s in suspect] == [days[3].date().isoformat()]
    assert grave_data_errors(bars) == []
    q = build_quality_report(bars, Frequency.D1, None, profile="equity")
    assert any("far above the listing's usual yield" in a and "Used as served" in a for a in q.alerts)
