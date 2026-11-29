"""Regression tests of the 2026-10-12 adjustment fix (China portals): ex-dates inside a suspension, several events on
one bar, the bar-by-bar factor check and its relative tolerances. No network: trimmed live fixtures (tests/fixtures/cn,
SOURCES.json) and SYNTHETIC frames where stated.

Before the fix the factor check was keyed by DATE: an event whose ex-date fell inside a suspension was applied on the
resumption bar AND its own Sina step (dated on the ex-date, with no bar) was read as "a Sina step with no event" and
applied again ("derived") - 300059 2015-04-16 showed +54% (split 1.96) instead of +10%, 600519 2006-05-25 +79% (split
4.07) instead of -12%. Two events inside one suspension were also each computed on the raw close before it (not in
sequence)."""

from __future__ import annotations

import json
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lmf_quant.core.enums import Frequency
from lmf_quant.data.adjustments import (
    FACTOR_CHECK_MATERIAL,
    FACTOR_CHECK_TOL,
    ExRightEvent,
    apply_ex_right_events,
    ex_right_factor_check,
    reference_steps_by_bar,
    total_return_factor,
)
from lmf_quant.data.data_tier import cn_run_warnings
from lmf_quant.data.schema import BAR_COLUMNS
from tests.unit.test_cn_audit_regressions import mkprov
from tests.unit.test_cn_providers import at, fx


def _tr(bars: pd.DataFrame, day: str) -> float:
    """Total-return (exact reinvestment) of the bar ``day`` against the previous bar, on the platform basis."""
    factor, _ = total_return_factor(bars["close"], bars["dividends"])
    tr = bars["close"] * factor
    i = bars.index.get_loc(pd.Timestamp(day, tz="UTC"))
    return float(tr.iloc[i] / tr.iloc[i - 1] - 1)


def _raw(closes: list[float], days: list[str]) -> pd.DataFrame:
    c = pd.Series(closes, index=pd.DatetimeIndex(days, tz="UTC"), dtype="float64")
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "adj_close": np.nan, "volume": 1.0,
                         "dividends": 0.0, "split_ratio": 1.0})[BAR_COLUMNS]


# --- 300059 (ChiNext): one ex-date inside a suspension is applied ONCE ----------------------------------------------

TABLE_300059 = {"newfqkline": fx("tencent_sz300059_2015_trimmed.txt"),
                "ShareBonus/stockid/300059": fx("sina_bonus_300059_trimmed.html"),
                "sz300059/hfq.js": fx("sina_hfq_sz300059.js")}


def test_300059_ex_date_inside_a_suspension_is_applied_once_on_the_resumption_bar():
    prov = mkprov(date(2015, 4, 25), TABLE_300059)
    bars = prov.fetch_bars("sz300059", Frequency.D1, date(2015, 2, 2), date(2015, 4, 24))
    # 10送2 + 10转2 + 10派0.6 (ex 2015-03-20, suspended 2015-02-09..2015-04-15): split 1.4, never 1.4 x 1.402
    assert at(bars, "2015-04-16", "split_ratio") == pytest.approx(1.4)
    assert at(bars, "2015-04-16", "dividends") == pytest.approx(0.06 / 1.4)
    adj = bars.attrs["cn_adjustment"]
    assert adj["derived_from_reference_factor"] == []
    assert adj["factor_check"]["compared"] == 1 and adj["factor_check"]["within_tolerance"] is True
    lin = bars.attrs["provider_lineage"]
    assert lin["factor_check"]["reference_steps_without_event"] == []
    assert lin["factor_check"]["events_without_reference_step"] == []
    assert lin["ex_date_crosscheck"]["tencent_ex_dates_not_in_sina"] == []      # Tencent's cqr 2015-03-20 is known
    # raw 41.25 (2015-02-06) -> 32.36 (one-price limit-up day): ((1.4 x 32.36 + 0.06) / 41.25) - 1 = +9.97%
    # (Yahoo 300059.SZ over the same gap, an independent exploratory source: +9.99%; the old double count: +54%)
    assert _tr(bars, "2015-04-16") == pytest.approx((1.4 * 32.36 + 0.06) / 41.25 - 1, abs=1e-12)
    assert _tr(bars, "2015-04-16") == pytest.approx(0.0999, abs=0.001)


# --- 600519: two ex-dates inside one suspension, applied in sequence -------------------------------------------------

TABLE_600519 = {"newfqkline": fx("tencent_sh600519_2006_trimmed.txt"),
                "ShareBonus/stockid/600519": fx("sina_bonus_600519_trimmed.html"),
                "sh600519/hfq.js": fx("sina_hfq_sh600519.js")}


def test_600519_two_ex_dates_in_one_suspension_are_chained_and_match_sinas_factor():
    prov = mkprov(date(2006, 6, 30), TABLE_600519)
    bars = prov.fetch_bars("sh600519", Frequency.D1, date(2006, 4, 20), date(2006, 6, 5))
    # ex 05-19: 10转10 + 10派3; ex 05-24: 10派5.91 (record 05-23, on the post-bonus shares); suspended 04-26..05-24.
    # Sina's factor has THREE steps mapped to the resumption bar 05-25: 05-19 and 05-24 (reproduced by the chained
    # events) and 05-25 itself (x1.15798, no event in the dividend table: the share-structure reform consideration)
    reform = 4.6360351263692 / 4.003548949725
    applied = [e for e in bars.attrs["provider_lineage"]["corporate_actions"]["applied"] if e["bar"] == "2006-05-25"]
    assert [e["ex_date"] for e in applied] == ["2006-05-19", "2006-05-24", "2006-05-25"]   # 05-19 rows merged
    # the ex-right reference left by 05-19, (91.41 - 0.3) / 2 = 45.555, rounded half-up to the 0.01 CNY tick
    assert applied[1]["chained_on"] == 45.56
    assert applied[2]["kind"] == "reference_factor" and applied[2]["step"] == pytest.approx(reform)
    check = bars.attrs["provider_lineage"]["factor_check"]       # the check of the FINAL adjustment (red team L5)
    assert check["compared"] == 1 and check["max_rel_diff"] < 1e-12          # events x derived = Sina's 3 steps
    assert check["reference_steps_without_event"] == []
    assert bars.attrs["provider_lineage"]["derived_detail"]["2006-05-25"]["partial"] is True
    assert bars.attrs["cn_adjustment"]["derived_from_reference_factor"] == ["2006-05-25"]
    assert check["material_disagreements"] == []
    # split: 2 (bonus) x the derived reform step - never the old 4.07 (events + their own steps applied twice)
    assert at(bars, "2006-05-25", "split_ratio") == pytest.approx(2.0 * reform)
    # cash per FINAL share: 0.3 per old share + 0.591 per post-bonus share = 1.482 per old share
    assert at(bars, "2006-05-25", "dividends") == pytest.approx(1.482 / (2.0 * reform))
    # holder of 1 old share at 91.41: 2 x 1.158 shares at 39.59 + 1.482 cash = +1.9% (old double count: +79%;
    # without the reform step -11.8%; Yahoo 600519.SS, which records neither the reform nor the cash, -13.1%)
    assert _tr(bars, "2006-05-25") == pytest.approx((2 * reform * 39.59 + 1.482) / 91.41 - 1, abs=1e-12)


def test_sequence_cash_is_per_final_share_and_bar_step_is_the_product():
    """SYNTHETIC: suspension 01-03..01-09; ex 01-06 10送5派1, ex 01-08 10送10派2 -> one bar (01-10)."""
    raw = _raw([10.0, 3.0], ["2020-01-02", "2020-01-10"])
    out, adj = apply_ex_right_events(raw, [ExRightEvent(pd.Timestamp("2020-01-06"), bonus=0.5, cash=0.1),
                                           ExRightEvent(pd.Timestamp("2020-01-08"), bonus=1.0, cash=0.2)])
    assert out["split_ratio"].iloc[-1] == pytest.approx(3.0)
    # 1 old share -> 1.5 shares + 0.1 cash -> 3 shares + 0.1 + 1.5 x 0.2 cash: 0.4 per old share = 0.4 / 3 per share
    assert out["dividends"].iloc[-1] == pytest.approx(0.4 / 3)
    factor, _ = total_return_factor(out["close"], out["dividends"])
    tr = out["close"] * factor
    assert tr.iloc[-1] / tr.iloc[-2] == pytest.approx((3 * 3.0 + 0.4) / 10.0)
    ref1 = (10.0 - 0.1) / 1.5
    assert adj["applied"][1]["chained_on"] == pytest.approx(ref1)
    steps = [a["step"] for a in adj["applied"]]
    assert steps[0] * steps[1] == pytest.approx(10.0 / ((ref1 - 0.2) / 2.0))


def test_rights_sharing_a_bar_with_another_event_blocks_the_bar_and_the_reference_step_covers_it():
    """SYNTHETIC: a rights issue (ex 01-06) and a bonus (ex 01-08) inside one suspension: the sequence is not
    validated - both reported unsupported, with their bar; the bar then has no applied event, so a Sina step on it is
    listed as a reference step without event (tencent applies it as a derived adjustment)."""
    raw = _raw([10.0, 10.0, 6.0], ["2020-01-02", "2020-01-03", "2020-01-10"])
    evs = [ExRightEvent(pd.Timestamp("2020-01-06"), rights=0.3, rights_price=5.0, kind="rights"),
           ExRightEvent(pd.Timestamp("2020-01-08"), bonus=0.5)]
    out, adj = apply_ex_right_events(raw, evs)
    assert adj["applied"] == [] and len(adj["unsupported"]) == 2
    assert all(u["bar"] == "2020-01-10" and "sequence not validated" in u["why"] for u in adj["unsupported"])
    assert out["split_ratio"].tolist() == [1.0, 1.0, 1.0]
    ref = {"1900-01-01": 1.0, "2020-01-02": 1.0, "2020-01-07": 1.2, "2020-01-08": 1.8}
    check = ex_right_factor_check(adj["applied"], ref, start="2020-01-02", end="2020-01-10", bars=raw.index)
    assert check["reference_steps_without_event"] == ["2020-01-10"]
    detail = check["reference_steps_without_event_detail"]["2020-01-10"]
    assert detail["step"] == pytest.approx(1.8) and detail["dates"] == ["2020-01-07", "2020-01-08"]
    # a derived step on that bar is applied even though the bar's own events are unsupported
    out2, adj2 = apply_ex_right_events(raw, evs + [ExRightEvent(pd.Timestamp("2020-01-10"), kind="reference_factor",
                                                                factor_step=1.8)])
    assert out2["split_ratio"].iloc[-1] == pytest.approx(1.8) and len(adj2["unsupported"]) == 2


def test_reference_dates_without_a_bar_map_to_the_next_bar_and_multiply():
    bars = pd.DatetimeIndex(["2020-01-02", "2020-01-10", "2020-01-13"], tz="UTC")
    ref = {"1900-01-01": 1.0, "2020-01-02": 1.0, "2020-01-06": 1.5, "2020-01-08": 3.0, "2020-01-13": 3.3}
    steps = reference_steps_by_bar(ref, bars, start="2020-01-02", end="2020-01-13")
    assert steps["2020-01-10"]["step"] == pytest.approx(3.0) and steps["2020-01-10"]["dates"] == ["2020-01-06",
                                                                                                   "2020-01-08"]
    assert steps["2020-01-13"]["step"] == pytest.approx(1.1)


# --- tolerances: relative, agreement 1e-6, materiality 1e-3 -----------------------------------------------------------

def test_factor_check_tolerance_is_relative_with_minor_and_material_tiers():
    assert FACTOR_CHECK_TOL == 1e-6 and FACTOR_CHECK_MATERIAL == 1e-3
    ref = {"1900-01-01": 1.0, "2020-01-02": 1.0, "2020-02-03": 2.0, "2020-03-02": 4.0, "2020-04-01": 8.0}
    steps = [{"bar": "2020-02-03", "step": 2.0 * (1 + 5e-7)},      # rounding of a 5-decimal cash amount: agreement
             {"bar": "2020-03-02", "step": 2.0 * (1 + 2.4e-5)},     # Sina implies another previous close: minor
             {"bar": "2020-04-01", "step": 2.0 * (1 - 1.5e-2)}]     # a special dividend missing in one table: material
    c = ex_right_factor_check(steps, ref, start="2020-01-02")
    assert c["within_tolerance"] is False and c["compared"] == 3
    assert c["material_disagreements"] == ["2020-04-01"] and c["minor_disagreements"] == ["2020-03-02"]
    assert c["max_rel_diff"] == pytest.approx(1.5e-2)
    ok = ex_right_factor_check(steps[:1], ref, start="2020-01-02", end="2020-02-03")
    assert ok["within_tolerance"] is True and ok["disagreements"] == []


def test_run_warning_lists_material_dates_and_minor_ones_are_informational():
    a = SimpleNamespace(symbol="300750", provider=SimpleNamespace(code="tencent"), provider_symbol="sz300750",
                        listed_at=None, metadata_={"cn_adjustment": [{"factor_check": {
                            "within_tolerance": False, "material_disagreements": ["2024-04-30", "2019-01-02"],
                            "minor_disagreements": ["2025-01-24"]}}]})
    b = SimpleNamespace(symbol="000858", provider=SimpleNamespace(code="tencent"), provider_symbol="sz000858",
                        listed_at=None, metadata_={"cn_adjustment": [{"factor_check": {
                            "within_tolerance": False, "material_disagreements": [],
                            "minor_disagreements": ["2024-07-16"]}}]})
    w = {x["code"]: x for x in cn_run_warnings([a, b], {}, date(2024, 1, 1), date(2025, 12, 31))}
    assert w["cn_factor_check_failed"]["level"] == "warning"
    assert w["cn_factor_check_failed"]["message"].startswith("300750 [2024-04-30]")   # 2019 outside the run
    assert w["cn_factor_check_minor"]["level"] == "info"
    assert w["cn_factor_check_minor"]["message"].startswith("000858 [2024-07-16]")


# --- policy C (user decision 2026-10-12): a special dividend Sina's table omits, confirmed by Yahoo -------------------

def _special_table(table_cash_per10: str, ref_cash: float):
    """SYNTHETIC 300999 (codes and amounts shaped on 300750 2024-04-30: Sina's table 20.11 per 10, Sina's factor and
    Yahoo 5.028 per share): raw close 209.63 the day before the ex-date."""
    rows = [["2024-04-25", "205.0", "205.0", "206.0", "204.0", "1000", {}, "0", "20500"],
            ["2024-04-26", "209.0", "209.63", "210.0", "208.0", "1000", {}, "0", "20963"],
            ["2024-04-29", "209.0", "209.63", "210.0", "208.0", "1000", {}, "0", "20963"],
            ["2024-04-30", "203.0", "202.6", "204.0", "202.0", "1000", {}, "0", "20260"],
            ["2024-05-06", "203.0", "203.0", "204.0", "202.0", "1000", {}, "0", "20300"]]
    kline = "kline_day=" + json.dumps({"code": 0, "msg": "", "data": {"sz300999": {"day": rows, "qt": {}}}})
    step = 209.63 / (209.63 - ref_cash)
    hfq = ('var sz300999hfq={"total":3,"data":[{"d":"2024-04-30","f":"' + repr(step) + '"},'
           '{"d":"2024-04-25","f":"1.0"},{"d":"1900-01-01","f":"1.0"}]}')
    bonus = ("<html><head><title>X(300999)</title></head><body><table id=\"sharebonus_1\"><thead></thead><tbody>"
             f"<tr><td>2024-04-23</td><td>0</td><td>0</td><td>{table_cash_per10}</td><td>实施</td><td>2024-04-30</td>"
             "<td>2024-04-29</td><td>--</td><td>x</td></tr></tbody></table><table id=\"sharebonus_2\"><tbody><tr>"
             "<td colspan='11'>暂时没有数据！</td></tr></tbody></table></body></html>").encode("gbk")
    return {"newfqkline": kline.encode(), "ShareBonus/stockid/300999": bonus, "sz300999/hfq.js": hfq.encode()}, step


def _prov(table, confirmer):
    prov = mkprov(date(2024, 5, 7), table)
    prov._confirmer = confirmer
    return prov


@pytest.mark.parametrize("yahoo,applied", [(5.028, True), (None, False), (2.011, False)])
def test_special_dividend_uses_sinas_step_only_when_yahoo_confirms_it(yahoo, applied):
    table, step = _special_table("20.11", 5.028)
    seen = []

    def confirmer(psym, dates):
        seen.append((psym, dates))
        return {d: yahoo for d in dates}, {"provider": "fake-yahoo"}

    bars = _prov(table, confirmer).fetch_bars("sz300999", Frequency.D1, date(2024, 4, 26), date(2024, 5, 6))
    assert seen == [("sz300999", ["2024-04-30"])]
    lin, adj = bars.attrs["provider_lineage"], bars.attrs["cn_adjustment"]
    assert lin["special_dividend_confirmation"][0]["applied"] is applied
    if applied:     # derived from Sina's factor (as a split), listed with the derived steps; check now agrees
        assert at(bars, "2024-04-30", "split_ratio") == pytest.approx(step)
        assert at(bars, "2024-04-30", "dividends") == 0.0
        assert adj["derived_from_reference_factor"] == ["2024-04-30"]
        assert adj["factor_check"]["material_disagreements"] == []
    else:           # table kept, material disagreement stays in the run warning
        assert at(bars, "2024-04-30", "dividends") == pytest.approx(2.011)
        assert adj["derived_from_reference_factor"] == []
        assert adj["factor_check"]["material_disagreements"] == ["2024-04-30"]


def test_no_confirmation_is_requested_when_table_and_factor_agree():
    table, _ = _special_table("50.28", 5.028)
    called = []
    bars = _prov(table, lambda p, d: called.append(d) or ({}, {})).fetch_bars(
        "sz300999", Frequency.D1, date(2024, 4, 26), date(2024, 5, 6))
    assert called == [] and bars.attrs["cn_adjustment"]["factor_check"]["material_disagreements"] == []
