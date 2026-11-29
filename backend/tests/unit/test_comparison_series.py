"""B4.1.5 S5a: aligned series, common-window metrics and subperiod stability of ``analytics.comparison`` on the OHLCV world
(``tests/ohlcv_world.py``: business days with an exchange closure, a 24/7 calendar, different windows). DB-free."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from lmf_quant.analytics.comparison import (
    WINDOW_METRICS,
    ComparedRun,
    RunRecord,
    aligned_series,
    common_window,
    comparison_payload,
    subperiod_stability,
    subperiods,
    window_metrics,
)
from lmf_quant.analytics.performance import build_report
from lmf_quant.risk.drawdown import drawdown_series
from tests.comparison import assert_close, assert_identical_bits
from tests.ohlcv_world import adjust, world

pytestmark = pytest.mark.strategy_research


def stored(close: pd.Series, start: int = 0, stop: int | None = None, rf: float = 0.0001) -> pd.DataFrame:
    """A stored-timeseries-like frame (the columns ``_timeseries`` serves) from a world close series."""
    c = close.iloc[start:stop].astype("float64")
    k = np.arange(len(c))
    eq = 100_000.0 * (c / c.iloc[0])
    rfs = pd.Series(rf, index=c.index)
    rfs.iloc[0] = 0.0
    exp = np.where(k % 3 == 0, 0.0, 0.9)
    return pd.DataFrame({"equity": eq, "cash": eq * 0.1, "gross_exposure": exp, "net_exposure": exp, "leverage": exp,
                         "drawdown": drawdown_series(eq), "benchmark_equity": np.nan,
                         "turnover": np.where(k % 10 == 0, 0.5, 0.0), "risk_free": rfs}, index=c.index)


W = world()
EQ_A = stored(adjust(W["EQ_A"])["close"])           # business days, closure 2020-07-13..22
CRY = stored(W["CRY"]["close"])                      # 24/7 calendar, longer
EQ_C = stored(W["EQ_C"]["close"], start=40)          # business days, starts later


def report_full(f: pd.DataFrame, ppy: float) -> dict:
    empty_trades = pd.DataFrame(columns=["is_open", "exit_ts", "pnl", "return_pct", "holding_bars"])
    return build_report(f, empty_trades, pd.DataFrame(), ppy, f["risk_free"])["strategy"]["full"]


def test_common_window_and_union_of_instants_without_filling():
    s = aligned_series([EQ_A, CRY])
    start, end = common_window([EQ_A, CRY])
    assert start == max(EQ_A.index[0], CRY.index[0]) and end == min(EQ_A.index[-1], CRY.index[-1])
    dates = pd.DatetimeIndex(s["dates"])
    inside = lambda f: f.index[(f.index >= start) & (f.index <= end)]        # noqa: E731
    assert dates.equals(inside(EQ_A).union(inside(CRY)))
    a, c = s["equity"]
    for d, va, vc in zip(dates, a, c, strict=True):
        assert (va is None) == (d not in EQ_A.index)          # weekends and the closure: null, never carried over
        assert vc is not None
    closure = [v for d, v in zip(dates, a, strict=True) if pd.Timestamp("2020-07-13", tz="UTC") <= d <= pd.Timestamp("2020-07-22", tz="UTC")]
    assert closure and all(v is None for v in closure)
    assert all(len(s[k][i]) == len(dates) for k in ("equity", "drawdown", "net_exposure", "gross_exposure", "turnover")
               for i in range(2))


def test_rebased_equity_is_equity_over_its_first_common_bar_exactly():
    s = aligned_series([EQ_A, EQ_C])                       # EQ_C starts 40 bars later: the common start is its first bar
    start = EQ_C.index[0]
    assert pd.Timestamp(s["dates"][0]) == start
    for f, values in ((EQ_A, s["equity"][0]), (EQ_C, s["equity"][1])):
        sl = f[(f.index >= start) & (f.index <= EQ_C.index[-1])]
        expected = (sl["equity"] / sl["equity"].iloc[0]).reindex(pd.DatetimeIndex(s["dates"]))
        assert values[0] == 1.0
        got = pd.Series([np.nan if v is None else v for v in values], index=expected.index)
        assert_identical_bits(got.to_numpy(), expected.to_numpy(), "rebased")


def test_drawdown_is_measured_from_the_common_start():
    s = aligned_series([EQ_A, EQ_C])
    start, end = common_window([EQ_A, EQ_C])
    sl = EQ_A[(EQ_A.index >= start) & (EQ_A.index <= end)]
    got = np.array([np.nan if v is None else v for v in s["drawdown"][0]])
    assert_identical_bits(got, drawdown_series(sl["equity"]).to_numpy(), "common-window drawdown")
    # identical windows: the stored drawdown itself
    same = aligned_series([EQ_A, EQ_A])
    assert_identical_bits(np.array(same["drawdown"][0]), EQ_A["drawdown"].to_numpy(), "stored drawdown")


def test_common_window_metrics_equal_the_stored_metrics_when_the_windows_are_identical():
    full = report_full(EQ_A, 252.0)
    wm = window_metrics(EQ_A, 252.0)
    for k in (*WINDOW_METRICS, "annual_turnover", "average_exposure", "time_in_market"):
        assert wm[k] == full[k], k
    assert wm["observations"] == len(EQ_A) - 1


def test_each_backtest_keeps_its_own_annualization():
    out = comparison_payload([run("a", EQ_A, 252.0), run("b", CRY, 365.0)])
    start, end = common_window([EQ_A, CRY])
    sl = CRY[(CRY.index >= start) & (CRY.index <= end)]
    assert out["metrics"]["common_window"][1]["annualized_volatility"] == window_metrics(sl, 365.0)["annualized_volatility"]
    assert out["metrics"]["common_window"][1]["annualized_volatility"] != window_metrics(sl, 252.0)["annualized_volatility"]


def _hand_frame(dates: list[str], equity: list[float]) -> pd.DataFrame:
    idx = pd.DatetimeIndex(dates, tz="UTC")
    eq = pd.Series(equity, index=idx)
    return pd.DataFrame({"equity": eq, "gross_exposure": 1.0, "net_exposure": 1.0, "turnover": 0.0,
                         "drawdown": drawdown_series(eq), "risk_free": 0.0}, index=idx)


def test_subperiods_hand_checked():
    """2020: 100 -> 110 -> 99 (returns +10%, -10%); 2021 measured from the last 2020 bar (99): 108.9 -> 54.45
    (returns +10%, -50%). Halves split at the calendar midpoint (2021-01-01 12:00): the same two samples here."""
    f = _hand_frame(["2020-12-29", "2020-12-30", "2020-12-31", "2021-01-04", "2021-01-05"], [100, 110, 99, 108.9, 54.45])
    st = subperiod_stability([f], [252.0])
    y2020, y2021 = st["yearly"]
    assert (y2020["label"], y2021["label"]) == ("2020", "2021")
    a, b = y2020["values"][0], y2021["values"][0]
    sd = math.sqrt(0.02 / 1)                                   # returns +0.1, -0.1: mean 0, deviations 0.1 -> var 0.02
    assert_close(a["total_return"], 99 / 100 - 1, rtol=1e-13, atol=0)
    assert_close(a["max_drawdown"], 99 / 110 - 1, rtol=1e-13, atol=0)
    assert_close(a["annualized_volatility"], sd * math.sqrt(252), rtol=1e-12, atol=0)
    assert abs(a["sharpe"]) < 1e-12                            # mean excess return 0 (up to rounding)
    assert a["observations"] == 2 and a["first_bar"].startswith("2020-12-29")
    sd2 = math.sqrt(((0.1 + 0.2) ** 2 + (-0.5 + 0.2) ** 2) / 1)     # returns +0.1, -0.5: mean -0.2
    assert_close(b["total_return"], 54.45 / 99 - 1, rtol=1e-13, atol=0)
    assert_close(b["max_drawdown"], 54.45 / 108.9 - 1, rtol=1e-13, atol=0)
    assert_close(b["annualized_volatility"], sd2 * math.sqrt(252), rtol=1e-12, atol=0)
    assert_close(b["sharpe"], -0.2 / sd2 * math.sqrt(252), rtol=1e-12, atol=0)
    assert b["observations"] == 2 and b["first_bar"].startswith("2020-12-31")     # anchored at the last 2020 bar
    h1, h2 = st["halves"]
    assert (h1["label"], h2["label"]) == ("H1", "H2")
    assert h1["values"] == y2020["values"] and h2["values"] == y2021["values"]
    assert h2["start"] == "2021-01-01T12:00:00+00:00"


def test_subperiod_bounds():
    s, e = pd.Timestamp("2020-03-15", tz="UTC"), pd.Timestamp("2022-02-01", tz="UTC")
    p = subperiods(s, e)
    assert [x[0] for x in p["yearly"]] == ["2020", "2021", "2022"]
    assert p["yearly"][0][1] == s and p["yearly"][-1][2] == e
    assert p["yearly"][1][1] == pd.Timestamp("2021-01-01", tz="UTC")
    assert p["halves"][1][1] == s + (e - s) / 2


def test_a_subperiod_does_not_depend_on_bars_after_it():
    """No look-ahead: the 2020 figures are the same with the series cut at 2020-12-31 and with the whole series."""
    cut = pd.Timestamp("2020-12-31", tz="UTC")
    full = subperiod_stability([EQ_A, CRY], [252.0, 365.0])["yearly"][0]
    short = subperiod_stability([EQ_A[EQ_A.index <= cut], CRY[CRY.index <= cut]], [252.0, 365.0])["yearly"][0]
    assert full["label"] == short["label"] == "2020"
    assert full["values"] == short["values"]


def test_no_overlap_gives_no_series():
    a, c = EQ_A.iloc[:100], EQ_C.iloc[200:]
    assert common_window([a, c]) is None
    out = comparison_payload([run("a", a, 252.0), run("c", c, 252.0)])
    assert out["series"] is None and out["stability"] is None and out["common_window"] is None
    assert out["metrics"]["common_window"] is None
    assert out["comparability"]["blocking"] == ["window_requested"]


def run(id_: str, f: pd.DataFrame, ppy: float) -> ComparedRun:
    cfg = {"assets": ["X"], "strategy": "BUY_AND_HOLD", "parameters": {}, "start_date": f.index[0].date().isoformat(),
           "end_date": f.index[-1].date().isoformat(), "frequency": "1d", "initial_capital": 100_000.0,
           "commission": 0.0, "slippage": 0.0}
    return ComparedRun(RunRecord.of(id_, cfg, {}, "h", "0.16.2", f.index), f, ppy, report_full(f, ppy), name=id_)


def test_payload_is_json_and_ordered_like_the_ids():
    out = comparison_payload([run("a", EQ_A, 252.0), run("b", CRY, 365.0), run("c", EQ_C, 252.0)])
    json.dumps(out, allow_nan=False)
    assert out["ids"] == [b["id"] for b in out["backtests"]] == ["a", "b", "c"]
    assert len(out["series"]["equity"]) == 3 and len(out["metrics"]["full"]) == 3 and len(out["trades"]) == 3
    assert out["common_window"]["start"] == EQ_C.index[0].isoformat()
    assert out["common_window"]["bars"][0] == int(((EQ_A.index >= EQ_C.index[0]) & (EQ_A.index <= CRY.index[-1])).sum())
    assert out["backtests"][1]["window"]["bars"] == len(CRY) and out["backtests"][1]["periods_per_year"] == 365.0
    assert {r["label"] for r in out["stability"]["yearly"]} == {"2020", "2021"}
    assert all(len(r["values"]) == 3 for r in out["stability"]["yearly"] + out["stability"]["halves"])
    assert out["trades"][0]["number_of_trades"] == 0 and isinstance(out["trades"][0]["number_of_trades"], int)
    assert out["note"] == "Values side by side; no ranking or score is computed."


# --- audit M2: samples and benchmark-relative metrics (stored + common window, existing analytics only) ----------------

def full_report(f: pd.DataFrame, ppy: float, oos: str | None = None, bench: bool = False) -> dict:
    empty_trades = pd.DataFrame(columns=["is_open", "exit_ts", "pnl", "return_pct", "holding_bars"])
    return build_report(f, empty_trades, pd.DataFrame(), ppy, f["risk_free"],
                        f["benchmark_equity"] if bench else None, pd.Timestamp(oos, tz="UTC") if oos else None)


def run_m2(id_: str, f: pd.DataFrame, ppy: float, oos: str | None = None, benchmark: str | None = None) -> ComparedRun:
    cfg = {"assets": ["X"], "strategy": "BUY_AND_HOLD", "parameters": {}, "start_date": f.index[0].date().isoformat(),
           "end_date": f.index[-1].date().isoformat(), "frequency": "1d", "initial_capital": 100_000.0,
           "commission": 0.0, "slippage": 0.0, "out_of_sample_start": oos, "benchmark": benchmark}
    rep = full_report(f, ppy, oos, benchmark is not None)
    return ComparedRun(RunRecord.of(id_, cfg, {}, "h", "0.16.2", f.index), f, ppy, rep["strategy"]["full"], name=id_,
                       stored_all=rep)


def with_benchmark(f: pd.DataFrame) -> pd.DataFrame:
    out = f.copy()
    b = W["EQ_B"]["close"].reindex(f.index).ffill().bfill()
    out["benchmark_equity"] = 100_000.0 * b / b.iloc[0]
    return out


def test_samples_are_given_only_when_every_backtest_has_the_same_split():
    oos = "2020-09-01"
    out = comparison_payload([run_m2("a", EQ_A, 252.0, oos), run_m2("b", EQ_C, 252.0, oos)])
    s = out["metrics"]["samples"]
    assert s["status"] == "ok" and s["out_of_sample_start"] == oos
    assert s["out_of_sample"][0]["sharpe"] == full_report(EQ_A, 252.0, oos)["strategy"]["out_of_sample"]["sharpe"]
    assert s["in_sample"][1]["total_return"] == full_report(EQ_C, 252.0, oos)["strategy"]["in_sample"]["total_return"]
    assert "drawdowns" not in s["full"][0]                     # scalars only
    other = comparison_payload([run_m2("a", EQ_A, 252.0, oos), run_m2("b", EQ_C, 252.0, "2020-10-01")])
    assert other["metrics"]["samples"] == {"status": "not_comparable", "reason": "samples differs",
                                           "out_of_sample_start": ["2020-09-01", "2020-10-01"]}
    none = comparison_payload([run_m2("a", EQ_A, 252.0), run_m2("b", EQ_C, 252.0)])["metrics"]["samples"]
    assert none["status"] == "ok" and none["in_sample"] is None and none["out_of_sample"] is None


def test_relative_metrics_only_with_the_same_benchmark_and_equal_to_build_report_on_identical_windows():
    a, c = with_benchmark(EQ_A), with_benchmark(EQ_C)
    out = comparison_payload([run_m2("a", a, 252.0, benchmark="IBOV"), run_m2("c", c, 252.0, benchmark="IBOV")])
    rel = out["metrics"]["relative"]
    assert rel["status"] == "ok" and rel["benchmark"] == "IBOV" and list(rel["stored"]) == ["full"]
    assert rel["stored"]["full"][0]["beta"] == full_report(a, 252.0, bench=True)["relative"]["full"]["beta"]
    same = comparison_payload([run_m2("a", a, 252.0, benchmark="IBOV"), run_m2("b", a, 252.0, benchmark="IBOV")])
    stored = full_report(a, 252.0, bench=True)["relative"]["full"]
    for k, v in same["metrics"]["relative"]["common_window"][0]["relative"].items():
        assert v == stored[k], k                                # identical window: the stored computation, bit for bit
    diff = comparison_payload([run_m2("a", a, 252.0, benchmark="IBOV"), run_m2("c", c, 252.0, benchmark="SPX")])
    assert diff["metrics"]["relative"] == {"status": "not_comparable", "reason": "benchmark differs (benchmark)"}
    assert comparison_payload([run_m2("a", EQ_A, 252.0), run_m2("c", EQ_C, 252.0)])["metrics"]["relative"] == \
        {"status": "no_benchmark"}
