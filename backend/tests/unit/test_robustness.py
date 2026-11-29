"""B4.3 robustness - DB-free: PSR / DSR against the published reference values (Bailey & Lopez de Prado 2014), Ulcer index and
recovery, crisis windows (coverage), causal regimes (independent naive evaluator + truncation invariance), the start x horizon
heatmap, the break-even interpolation, the linear shock, the criteria panel and the cost-study submission checks. Hand-computed
worlds; sources in docs/ROBUSTNESS.md."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest
from fastapi.exceptions import RequestValidationError

from lmf_quant.analytics import robustness as rb
from lmf_quant.analytics.performance import performance_metrics
from lmf_quant.core.errors import ValidationError
from lmf_quant.research import cost_sensitivity as cs
from lmf_quant.research import crisis_windows as cw
from lmf_quant.research.overfitting import deflated_sharpe, expected_max_sharpe, probabilistic_sharpe, sharpe_moments
from lmf_quant.services.robustness import parse_overrides

pytestmark = pytest.mark.strategy_research


# --- R5: published reference values ----------------------------------------------------------------------------------------
# Bailey, D. H. & Lopez de Prado, M. (2014), "The Deflated Sharpe Ratio", J. Portfolio Management - section "A numerical
# example" (version of July 31, 2014, davidhbailey.com/dhbpapers/deflated-sharpe.pdf, pp. 9-10): annualized SR 2.5 over a daily
# sample of 5 years, T = 1250, 250 observations per year, N = 100 trials, V[SR_n] = 1/2 (annualized), skewness -3, kurtosis 10
# -> SR0 = 0.1132 (non-annualized) and DSR = 0.9004; "had he run only N=46 trials ... would have been 0.9505"; with Normal
# returns (skewness 0, kurtosis 3) DSR = 0.9505 "after N=88 independent trials". (The equation glyphs of that PDF have no
# text mapping; N, V, skewness and kurtosis were read from the glyph sequence of the Cambria Math digits and are confirmed by
# the readable values T=1250, N=46 -> 0.9505, N=88 -> 0.9505 and "only a 90% chance".)
SR_DAILY = 2.5 / math.sqrt(250)
V_DAILY = 0.5 / 250


def _dsr(n: int, skew: float, kurt: float) -> tuple[float, float]:
    sr0 = expected_max_sharpe(n, V_DAILY)
    return sr0, probabilistic_sharpe(SR_DAILY, 1250, skew, kurt, sr0)


def test_dsr_reproduces_the_published_numerical_example():
    sr0, dsr = _dsr(100, -3.0, 10.0)
    assert round(SR_DAILY, 4) == 0.1581
    assert round(sr0, 4) == 0.1132
    assert round(dsr, 4) == 0.9004


def test_dsr_reproduces_the_published_trial_counts():
    assert round(_dsr(46, -3.0, 10.0)[1], 4) == 0.9505
    assert round(_dsr(88, 0.0, 3.0)[1], 4) == 0.9505
    assert _dsr(47, -3.0, 10.0)[1] < 0.95 < _dsr(46, -3.0, 10.0)[1]      # 46 is the last N above the 95% level


def test_psr_is_dsr_with_one_trial_and_matches_deflated_sharpe_bit_for_bit():
    rng = np.random.default_rng(7)
    r = rng.standard_t(4, 900) * 0.01 + 0.0006
    m = sharpe_moments(r)
    for n, v in ((1, 0.0), (30, 0.0004), (200, 0.001)):
        ref = deflated_sharpe(r, n, v)
        sr0 = expected_max_sharpe(n, v)
        assert probabilistic_sharpe(m["sharpe_per_period"], m["observations"], m["skewness"], m["kurtosis"], sr0) == ref["dsr"]
        assert (m["sharpe_per_period"], m["skewness"], m["kurtosis"]) == (ref["sharpe_per_period"], ref["skewness"],
                                                                          ref["kurtosis"])
    assert sharpe_moments(np.ones(10)) is None and sharpe_moments([0.01, 0.02]) is None


def _equity(values, start="2021-01-04", freq="B") -> pd.Series:
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq=freq, tz="UTC"), dtype=float)


def test_sharpe_block_matches_the_stored_sharpe_and_counts_trials():
    rng = np.random.default_rng(3)
    eq = _equity(100 * np.cumprod(1 + rng.normal(0.0005, 0.01, 400)))
    rf = pd.Series(0.0001, index=eq.index)
    rf.iloc[0] = 0.0
    stored = performance_metrics(eq, 252.0, rf)["sharpe"]
    b = rb.sharpe_block(eq, rf, 252.0, stored, {"n_trials": 5, "sharpes_per_period": [0.01, 0.03, 0.05, None], "backtests": 2})
    assert b["status"] == "ok" and b["sharpe_annualized"] == pytest.approx(stored, rel=1e-12)
    ex = eq.pct_change().iloc[1:] - rf.iloc[1:]
    m = sharpe_moments(ex.to_numpy())
    assert b["psr"] == probabilistic_sharpe(m["sharpe_per_period"], m["observations"], m["skewness"], m["kurtosis"], 0.0)
    d = b["dsr"]
    v = float(np.var([0.01, 0.03, 0.05], ddof=1))
    assert d["status"] == "ok" and d["n_trials"] == 5 and d["sharpe_variance_per_period"] == pytest.approx(v)
    assert d["expected_max_sharpe_per_period"] == pytest.approx(expected_max_sharpe(5, v))
    assert d["value"] < b["psr"] and "sharpes_per_period" not in d["trials"]
    one = rb.sharpe_block(eq, rf, 252.0, stored, {"n_trials": 1, "sharpes_per_period": [0.02]})
    assert one["dsr"]["status"] == "not_available" and "N = 1" in one["dsr"]["reason"]
    few = rb.sharpe_block(eq, rf, 252.0, stored, {"n_trials": 9, "sharpes_per_period": [0.02]})
    assert few["dsr"]["status"] == "not_available" and "MESMA amostra" in few["dsr"]["reason"] and few["dsr"]["n_trials"] == 9
    flat = rb.sharpe_block(eq, rf, 252.0, stored, {"n_trials": 50, "sharpes_per_period": [0.02] * 50})     # audit L4
    assert flat["dsr"]["status"] == "not_available" and flat["dsr"]["value"] is None and "variância zero" in flat["dsr"]["reason"]


def test_ruin_makes_sharpe_regimes_and_heatmap_stop_at_the_last_solvent_bar():          # audit L3
    rng = np.random.default_rng(4)
    vals = 100 * np.cumprod(1 + rng.normal(0.0003, 0.01, 700))
    vals[600:] = np.linspace(-10, -40, 100)
    eq = _equity(vals, start="2019-01-01")
    b = rb.sharpe_block(eq, None, 252.0, None, {"n_trials": 5, "sharpes_per_period": [0.1, 0.2]})
    assert b["status"] == "not_available" and b["psr"] is None and b["reason"].startswith("ruína")
    assert b["dsr"]["status"] == "not_available"
    cut, at = rb.ruin_cut(eq)
    assert len(cut) == 600 and at == eq.index[600]
    h = rb.heatmap(eq, date(2019, 1, 1), date(2021, 12, 31), "1d", "BRL", None, "x")
    assert h["ruin_note"].startswith("ruína")
    assert all(p is None or p["end"] < at.date().isoformat() for r in h["periods"] for p in r)
    reg = rb.regime_block(eq, None, _bench(700, 3), 252.0)
    assert reg["ruin_note"].startswith("ruína") and sum(r["bars"] for r in reg["regimes"]) + reg["unclassified_bars"] == 599
    dd = rb.drawdown_block(eq, None)
    assert dd["ruin_date"].startswith(at.date().isoformat())
    w = rb.window_metrics(eq, None, [{"key": "r", "label": "R", "start": "2021-04-01", "end": "2021-06-30"}], date(2021, 12, 31),
                          "1d")[0]
    assert w["return"] is None                                     # no return across a ruin


# --- Ulcer index and recovery ----------------------------------------------------------------------------------------------

def test_ulcer_index_and_recovery_hand_computed():
    eq = pd.Series([100, 90, 95, 100, 80, 100, 120], index=pd.DatetimeIndex(
        ["2021-01-01", "2021-02-01", "2021-03-01", "2021-04-01", "2021-05-01", "2021-07-01", "2021-08-01"], tz="UTC"), dtype=float)
    dd = np.array([0, -0.1, -0.05, 0, -0.2, 0, 0])
    assert rb.ulcer_index(eq) == pytest.approx(math.sqrt(np.mean(dd ** 2)), abs=1e-15)
    b = rb.drawdown_block(eq, None)
    assert b["max_drawdown"] == pytest.approx(-0.2) and b["recovered"] is True
    assert b["peak"].startswith("2021-04-01") and b["trough"].startswith("2021-05-01") and b["recovery"].startswith("2021-07-01")
    assert b["months_to_recovery"] == pytest.approx(61 / 30.4375) and b["months_peak_to_trough"] == pytest.approx(30 / 30.4375)
    under = rb.drawdown_block(eq.iloc[:5], eq.iloc[:5] * 0 + 100)
    assert under["recovered"] is False and under["months_to_recovery"] is None
    assert under["months_underwater"] == pytest.approx(30 / 30.4375)
    assert {k: under["benchmark"][k] for k in ("max_drawdown", "ulcer_index", "bars")} == {"max_drawdown": 0.0,
                                                                                           "ulcer_index": 0.0, "bars": 5}


def test_equal_depth_drawdown_open_at_the_end_is_the_one_reported():      # audit L1
    eq = _equity([100, 80, 100, 110, 88, 90], freq="MS", start="2021-01-01")
    b = rb.drawdown_block(eq, None)
    assert b["max_drawdown"] == pytest.approx(-0.2) and b["recovered"] is False and b["recovery"] is None
    assert b["peak"].startswith("2021-04-01")
    row = next(r for r in rb.criteria({"psr": None}, b, [], {}, None, None) if r["key"] == "recovery")
    assert row["status"] == "attention"


def test_benchmark_comparison_on_the_same_bars():                         # audit M2
    vals = np.r_[np.linspace(100, 60, 100), np.linspace(60, 61, 100)]
    eq = _equity(vals)
    bench = _equity(np.r_[[np.nan] * 120, np.linspace(100, 70, 80)])
    b = rb.drawdown_block(eq, bench)["benchmark"]
    assert b["bars"] == 80 and b["max_drawdown"] == pytest.approx(-0.3) and b["strategy_max_drawdown"] == 0.0
    row = next(r for r in rb.criteria({"psr": None}, rb.drawdown_block(eq, bench), [], {}, None, None)
               if r["key"] == "max_drawdown")
    assert row["status"] == "ok" and row["value"] == 0.0 and "80 barras" in row["reason"]


# --- R1: crisis windows ----------------------------------------------------------------------------------------------------

def test_crisis_catalog_is_versioned_cited_and_pinned():
    c = cw.catalog()
    assert c["version"] == "crisis_windows_v1"
    pinned = {w["key"]: (w["start"], w["end"]) for w in c["windows"]}
    assert pinned == {"gfc_2008": ("2008-09-15", "2009-06-30"), "taper_2013": ("2013-05-22", "2013-09-18"),
                      "br_recession_2014_2016": ("2014-04-01", "2016-12-31"), "joesley_2017": ("2017-05-18", "2017-05-18"),
                      "covid_2020": ("2020-02-01", "2020-04-30"), "fed_hikes_2022": ("2022-03-16", "2023-07-26")}
    for w in c["windows"]:
        assert w["sources"] and all(s["url"].startswith("https://") and s["publisher"] for s in w["sources"])
        assert w["region"] in ("global", "BR") and w["label"] and w["definition"]


WIN = [{"key": "a", "label": "A", "start": "2021-01-06", "end": "2021-01-08"},
       {"key": "b", "label": "B", "start": "2021-01-12", "end": "2021-01-20"},
       {"key": "c", "label": "C", "start": "2020-06-01", "end": "2020-06-30"},
       {"key": "d", "label": "D", "start": "2021-01-01", "end": "2021-01-05"},
       {"key": "e", "label": "E", "start": "2021-01-04", "end": "2021-01-04"}]


def test_window_metrics_hand_computed_with_coverage():
    eq = _equity([100, 110, 99, 120, 108, 130, 117])            # 2021-01-04 .. 2021-01-12 (business days)
    bench = _equity([50, 50, 49, 51, 52, 50, 51])
    out = {w["key"]: w for w in rb.window_metrics(eq, bench, WIN, date(2021, 1, 12), "1d")}
    a = out["a"]                                                   # base = 2021-01-05 (110); bars 01-06, 01-07, 01-08
    assert a["coverage"] == "full" and a["bars"] == 3 and a["effective_start"].startswith("2021-01-05")
    assert a["return"] == pytest.approx(108 / 110 - 1) and a["max_drawdown"] == pytest.approx(99 / 110 - 1)
    assert a["benchmark_return"] == pytest.approx(52 / 50 - 1) and a["excess_return"] == pytest.approx(108 / 110 - 52 / 50)
    b = out["b"]                                                   # the run ends 2021-01-12, the window 2021-01-20
    assert b["coverage"] == "partial" and "termina antes" in b["coverage_note"] and b["return"] == pytest.approx(117 / 130 - 1)
    assert out["c"]["coverage"] == "none" and out["c"]["return"] is None
    d = out["d"]                                                   # starts before the run: measured from its first bar
    assert d["coverage"] == "partial" and "começa depois" in d["coverage_note"] and d["return"] == pytest.approx(0.1)
    e = out["e"]                                                   # one bar, no base: nothing measurable
    assert e["coverage"] == "partial" and e["return"] is None and "única barra" in e["coverage_note"]


def test_window_end_reached_by_config_end_and_tolerance():
    eq = _equity([100, 101, 102], start="2016-12-27")             # 27, 28, 29 Dec 2016 (the window ends on a Saturday)
    w = [{"key": "x", "label": "X", "start": "2016-12-28", "end": "2016-12-31"}]
    assert rb.window_metrics(eq, None, w, date(2016, 12, 31), "1d")[0]["coverage"] == "full"
    assert rb.window_metrics(eq, None, w, date(2016, 12, 29), "1d")[0]["coverage"] == "partial"


def test_one_session_window_on_a_weekly_run_uses_the_containing_bar():     # audit L7
    eq = _equity([100, 101, 99, 103], start="2017-05-05", freq="W-FRI")       # 05, 12, 19, 26 May 2017
    w = [{"key": "j", "label": "J", "start": "2017-05-18", "end": "2017-05-18"}]
    item = rb.window_metrics(eq, None, w, date(2017, 5, 31), "1w")[0]
    assert item["coverage"] == "partial" and item["return"] == pytest.approx(99 / 101 - 1)
    assert "barra que a contém" in item["coverage_note"]
    assert rb.window_metrics(eq, None, w, date(2017, 5, 31), "1d")[0]["coverage"] == "none"


# --- R3: causal regimes ----------------------------------------------------------------------------------------------------

def _naive_labels(b: np.ndarray, lookback: int, min_history: int) -> list:
    """Independent loop: at each t only b[:t+1] is visible."""
    out = []
    sig_hist = []
    for t in range(len(b)):
        seen = b[:t + 1]
        r = seen[1:] / seen[:-1] - 1.0
        w = r[-lookback:]
        sig = float(np.std(w, ddof=1)) if len(r) >= lookback else None
        informative = sig is not None and sig > abs(float(np.mean(w))) and float(np.mean(w == 0)) <= 0.5
        if informative:
            sig_hist.append(sig)
        if not informative or len(sig_hist) < min_history:
            out.append(None)
            continue
        q1, q2 = np.quantile(sig_hist, [1 / 3, 2 / 3])
        out.append("low" if sig <= q1 else "mid" if sig <= q2 else "high")
    return out


def _bench(n: int, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    vol = np.where(np.arange(n) % 90 < 30, 0.004, np.where(np.arange(n) % 90 < 60, 0.012, 0.025))
    return _equity(100 * np.cumprod(1 + rng.normal(0, 1, n) * vol))


def test_regime_labels_equal_an_independent_naive_evaluator():
    b = _bench(160, 11)
    got = rb.regime_labels(b, lookback=10, min_history=20).tolist()
    assert got == _naive_labels(b.to_numpy(), 10, 20)
    assert {"low", "mid", "high"} <= set(got)


def test_regime_labels_are_truncation_invariant():
    b = _bench(400, 5)
    full = rb.regime_labels(b, lookback=20, min_history=40)
    for cut in (61, 150, 299, 399):
        part = rb.regime_labels(b.iloc[:cut], lookback=20, min_history=40)
        assert part.tolist() == full.iloc[:cut].tolist(), cut
        corrupted = b.copy()
        corrupted.iloc[cut:] *= np.linspace(0.3, 3.0, len(b) - cut)       # the future rewritten: the past labels do not move
        assert rb.regime_labels(corrupted, lookback=20, min_history=40).iloc[:cut].tolist() == full.iloc[:cut].tolist()


def test_regimes_not_available_on_rate_and_step_benchmarks():            # audit H2
    rng = np.random.default_rng(2)
    eq = _equity(100 * np.cumprod(1 + rng.normal(0.0004, 0.01, 600)))
    cdi = _equity(100 * np.cumprod(np.full(600, 1.0004)))               # deterministic accrual: std is float noise
    blk = rb.regime_block(eq, None, cdi, 252.0)
    assert blk["status"] == "not_available" and "não é informativa" in blk["reason"]
    steps = pd.Series(100 * 1.005 ** np.arange(600)[::21].repeat(21)[:600], index=eq.index)     # monthly steps held flat
    assert rb.regime_block(eq, None, steps, 252.0)["status"] == "not_available"
    sel = _equity(100 * np.cumprod(1 + 0.0004 + rng.normal(0, 1e-6, 600)))          # a priced rate asset (tiny noise)
    assert rb.regime_block(eq, None, sel, 252.0)["status"] == "not_available"
    static = rb.regime_block(eq, None, _bench(600, 9), 252.0, "o benchmark CDI é uma série de taxa")
    assert static["status"] == "not_available" and static["reason"] == "o benchmark CDI é uma série de taxa"
    market = _bench(600, 9)
    tail = market.copy()
    tail.iloc[450:] = tail.iloc[449]                                   # held flat after its data end
    fr = rb.regime_frame(tail)
    assert fr["label"].iloc[520:].isna().all() and fr["label"].iloc[:450].notna().any()
    full = rb.regime_frame(market)
    for cut in (320, 451, 599):                                       # the informativeness decision is causal too
        part = rb.regime_frame(market.iloc[:cut])
        assert part["informative"].tolist() == full["informative"].iloc[:cut].tolist()
        assert part["label"].tolist() == full["label"].iloc[:cut].tolist()


def test_regime_block_classifies_the_next_return():
    b = _bench(500, 9)
    rng = np.random.default_rng(2)
    eq = _equity(100 * np.cumprod(1 + rng.normal(0.0004, 0.01, 500)))
    blk = rb.regime_block(eq, None, b, 252.0)
    assert blk["status"] == "ok"
    labels = rb.regime_labels(b)
    rets = eq.pct_change().iloc[1:]
    for reg in blk["regimes"]:
        mask = np.array([labels.iloc[i - 1] == reg["key"] for i in range(1, len(eq))])
        assert reg["bars"] == int(mask.sum())
        if reg["bars"]:
            assert reg["total_return"] == pytest.approx(float(np.prod(1 + rets[mask]) - 1))
            assert reg["annualized_return"] == pytest.approx(float(rets[mask].mean() * 252))
    assert sum(r["bars"] for r in blk["regimes"]) + blk["unclassified_bars"] == len(rets)
    assert rb.regime_block(eq, None, None, 252.0)["status"] == "not_available"
    short = rb.regime_block(eq.iloc[:200], None, b.iloc[:200], 252.0)
    assert short["status"] == "not_available" and "histórico curto" in short["reason"]


# --- start x horizon heatmap -----------------------------------------------------------------------------------------------

def _yearly_world() -> pd.Series:
    days = pd.bdate_range("2018-01-02", "2021-06-30", tz="UTC")
    eq = pd.Series(np.nan, index=days)
    lv = {2017: 100.0, 2018: 110.0, 2019: 99.0, 2020: 118.8}            # year-end levels (2017 = the start)
    for y in (2018, 2019, 2020, 2021):
        ix = days[days.year == y]
        start = lv[y - 1]
        end = lv.get(y, start * 1.05)
        eq[ix] = np.linspace(start, end, len(ix) + 1)[1:]
    eq.iloc[0] = 100.0
    return eq


def test_heatmap_hand_computed_nominal_and_real():
    eq = _yearly_world()
    ipca = {f"{y}-{m:02d}": 0.5 for y in range(2017, 2022) for m in range(1, 13)}
    h = rb.heatmap(eq, date(2018, 1, 2), date(2021, 6, 30), "1d", "BRL", ipca)
    assert h["status"] == "ok" and h["start_years"] == [2018, 2019, 2020] and h["horizons"] == [1, 2, 3]   # 2021 incomplete
    n = h["nominal"]
    assert n[0][0] == pytest.approx(110 / 100 - 1) and n[0][1] == pytest.approx((99 / 100) ** 0.5 - 1)
    assert n[0][2] == pytest.approx((118.8 / 100) ** (1 / 3) - 1) and n[1][0] == pytest.approx(99 / 110 - 1)
    assert n[2][0] == pytest.approx(118.8 / 99 - 1) and n[1][2] is None and n[2][1] is None
    infl = 1.005 ** 12
    assert h["basis"] == "real" and h["real"][0][0] == pytest.approx(1.10 / infl - 1)
    assert h["real"][0][2] == pytest.approx((1.188 / infl ** 3) ** (1 / 3) - 1)
    assert h["periods"][0][0] == {"start": "2018-01-02", "end": "2018-12-31"}
    assert h["deflator"]["months"] == ["2018-01", "2020-12"]


def test_heatmap_nominal_when_not_brl_or_ipca_missing_and_first_year_rule():
    eq = _yearly_world()
    usd = rb.heatmap(eq, date(2018, 1, 2), date(2021, 6, 30), "1d", "USD", {"2018-01": 0.5})
    assert usd["basis"] == "nominal" and usd["real"] is None and "USD" in usd["basis_note"]
    gap = {f"{y}-{m:02d}": 0.5 for y in range(2018, 2021) for m in range(1, 13) if (y, m) != (2019, 7)}
    miss = rb.heatmap(eq, date(2018, 1, 2), date(2021, 6, 30), "1d", "BRL", gap)
    assert miss["basis"] == "nominal" and "2019-07" in miss["basis_note"]
    late = rb.heatmap(eq.loc["2018-03-01":], date(2018, 3, 1), date(2021, 6, 30), "1d", "BRL", None, "x")
    assert late["start_years"] == [2019, 2020]                       # 2018 started in March: not a calendar year
    none = rb.heatmap(eq.loc[:"2018-11-30"], date(2018, 1, 2), date(2018, 11, 30), "1d", "BRL", None)
    assert none["status"] == "not_available"


# --- R2: break-even --------------------------------------------------------------------------------------------------------

def test_break_even_interpolation_hand_computed():
    r = rb.break_even_axis([0.0, 0.001, 0.002], [0.05, 0.01, -0.03])
    assert r["status"] == "crossed" and r["between"] == [0.001, 0.002]
    assert r["value"] == pytest.approx(0.001 + 0.001 * 0.01 / 0.04)
    assert rb.break_even_axis([0.0, 0.001], [0.02, 0.01])["status"] == "always_positive"
    assert rb.break_even_axis([0.0, 0.001], [0.0, -0.01])["status"] == "always_non_positive"
    assert rb.break_even_axis([0.0, 0.001, 0.002], [-0.01, 0.02, 0.03])["status"] == "not_computable"
    assert rb.break_even_axis([0.0, 0.001, 0.002], [0.02, None, -0.01])["status"] == "not_computable"   # never across a gap
    assert rb.break_even_axis([0.0, 0.001, 0.002], [-0.01, 0.02, -0.01])["status"] == "not_computable"  # audit M3
    assert rb.break_even_axis([0.0, 0.001, 0.002], [0.01, -0.01, 0.02])["status"] == "not_computable"
    assert rb.break_even_axis([0.0, 0.001, 0.002], [0.03, 0.01, 0.0])["value"] == pytest.approx(0.002)
    b = cs.break_even([0.0, 0.001], [0.0, 0.002], [[0.02, -0.02], [0.01, 0.005]])
    assert b["label"] == "interpolado" and b["along_commission"][0]["commission"] == pytest.approx(0.0005)
    assert b["along_commission"][1]["status"] == "always_positive"
    assert b["along_slippage"][1]["status"] == "not_computable" and b["along_slippage"][0]["status"] == "always_positive"


# --- R1: linear shock ------------------------------------------------------------------------------------------------------

def test_linear_shock_hand_computed():
    s = rb.shock({"A": 0.5, "B": -0.2, "C": 0.1}, 1000.0, -0.1, {"B": 0.3})
    assert s["pnl_fraction"] == pytest.approx(0.5 * -0.1 + -0.2 * 0.3 + 0.1 * -0.1)
    assert s["pnl"] == pytest.approx(-120.0) and s["equity_after"] == pytest.approx(880.0)
    assert [p["symbol"] for p in s["positions"]] == ["B", "A", "C"] and s["gross_exposure"] == pytest.approx(0.8)
    assert "LINEAR" in s["method"] and "PREÇO" in s["method"] and s["ruin"] is False and s["ruin_note"] is None
    lev = rb.shock({"FUT": 4.0}, 100000.0, -0.3, {})                 # audit L2
    assert lev["equity_after"] == pytest.approx(-20000.0) and lev["ruin"] is True and lev["ruin_note"]
    assert parse_overrides(["petr4:-0.3"]) == {"PETR4": -0.3}
    for bad in (["PETR4"], ["PETR4:x"], ["PETR4:-1.5"], [":0.1"], ["A:0.1", "a:0.2"]):
        with pytest.raises(ValidationError):
            parse_overrides(bad)


# --- R4: criteria panel ----------------------------------------------------------------------------------------------------

def _blocks(psr=0.97, dsr=0.4, mdd=-0.1, bmdd=-0.2, recovered=True, reg_signs=(1, 1)):
    sharpe = {"psr": psr, "reason": None, "dsr": {"value": dsr, "n_trials": 9, "reason": None}}
    dd = {"status": "ok", "reason": None, "max_drawdown": mdd, "ulcer_index": 0.05, "recovered": recovered,
          "months_to_recovery": 2.0 if recovered else None, "months_underwater": 7.0,
          "benchmark": {"max_drawdown": bmdd, "ulcer_index": 0.04, "bars": 200, "strategy_max_drawdown": mdd,
                        "strategy_ulcer_index": 0.05}}
    wins = [{"label": "W", "coverage": "full", "return": -0.1, "benchmark_return": -0.2},
            {"label": "P", "coverage": "partial", "return": -0.5, "benchmark_return": 0.0}]
    regs = {"status": "ok", "regimes": [{"enough_bars": True, "annualized_excess_return": 0.1 * s, "sharpe": 0.5 * s}
                                        for s in reg_signs]}
    return sharpe, dd, wins, regs


def test_criteria_rows_statuses_and_no_score():
    rows = rb.criteria(*_blocks(), {"value": 0.62, "study_id": "s1"}, {"status": "crossed", "value": 0.0012, "study_id": "c1"})
    # V12: + delay_break_even, appended last (the execution-delay study; not_available without one)
    assert [r["key"] for r in rows] == ["psr", "dsr", "pbo", "max_drawdown", "ulcer_index", "recovery", "worst_window",
                                        "cost_break_even", "regime_dispersion", "delay_break_even"]
    st = {r["key"]: r["status"] for r in rows}
    assert st == {"psr": "ok", "dsr": "attention", "pbo": "attention", "max_drawdown": "ok", "ulcer_index": "attention",
                  "recovery": "ok", "worst_window": "ok", "cost_break_even": "attention", "regime_dispersion": "ok",
                  "delay_break_even": "not_available"}
    assert all(r["reason"] and r["threshold"] and r["source"] for r in rows)
    assert {r["study_id"] for r in rows if r["key"] in ("pbo", "cost_break_even")} == {"s1", "c1"}
    assert not any(k in r for r in rows for k in ("score", "rank", "winner"))
    worst = next(r for r in rows if r["key"] == "worst_window")
    assert worst["value"] == pytest.approx(-0.1)                  # the partial window (-50%) is not used
    rows2 = rb.criteria(*_blocks(psr=0.9, dsr=None, mdd=-0.3, recovered=False, reg_signs=(1, -1)), None, None)
    st2 = {r["key"]: r["status"] for r in rows2}
    assert st2 == {"psr": "attention", "dsr": "not_available", "pbo": "not_available", "max_drawdown": "attention",
                   "ulcer_index": "attention", "recovery": "attention", "worst_window": "ok", "cost_break_even": "not_available",
                   "regime_dispersion": "attention", "delay_break_even": "not_available"}
    sharpe, dd, wins, regs = _blocks()
    dd["benchmark"] = None
    st3 = {r["key"]: r["status"] for r in rb.criteria(sharpe, dd, [], regs, None, {"status": "always_positive", "study_id": "c"})}
    assert st3["max_drawdown"] == st3["ulcer_index"] == "info" and st3["worst_window"] == "not_available"
    assert st3["cost_break_even"] == "ok"
    for r in rows + rows2:                                             # the invariant the frontend relies on
        assert r["value"] is None or r["status"] != "not_available"
        assert r["status"] in ("ok", "attention", "info", "not_available")
    w = [{"label": "W", "coverage": "full", "return": -0.1, "benchmark_return": None}]
    ww = next(r for r in rb.criteria(sharpe, dd, w, regs, None, None) if r["key"] == "worst_window")
    assert ww["status"] == "info" and ww["value"] == pytest.approx(-0.1) and ww["reason"].startswith("sem referência")


def test_reason_texts_never_contradict_the_status():                      # audit L8
    sharpe, dd, wins, regs = _blocks(psr=0.9496)
    rows = {r["key"]: r for r in rb.criteria(sharpe, dd, wins, regs, {"value": 0.4996, "study_id": "s"}, None)}
    assert rows["psr"]["status"] == "attention" and "PSR 0.9496 < 0.95" in rows["psr"]["reason"]
    assert rows["pbo"]["status"] == "ok" and "49.96%" in rows["pbo"]["reason"]
    at = {r["key"]: r for r in rb.criteria(sharpe, dd, wins, regs, {"value": 0.5, "study_id": "s"}, None)}
    assert at["pbo"]["status"] == "attention" and "50.00%" in at["pbo"]["reason"]
    assert rb.fmt_vs(0.94999, 0.95) == "0.94999" and rb.fmt_vs(0.95, 0.95) == "0.9500"


# --- R2: submission checks -------------------------------------------------------------------------------------------------

CONFIG = {"assets": ["AAA"], "strategy": "BUY_AND_HOLD", "parameters": {}, "start_date": "2021-01-04",
          "end_date": "2021-06-30", "initial_capital": 100000.0}


def test_cost_request_validation():
    body = cs.validate_request({"config": CONFIG, "commissions": [0.002, 0.0], "slippages": [0.001]})
    assert body.commissions == [0.0, 0.002] and body.grid() == [(0.0, 0.001), (0.002, 0.001)]
    cfgs = body.cell_configs()
    assert [(c.commission, c.slippage, c.name) for c in cfgs] == [(0.0, 0.001, None), (0.002, 0.001, None)]
    assert cs.common_config(cfgs[0]) == cs.common_config(cfgs[1])
    for params in ({"config": {**CONFIG, "commission": 0.001}, "commissions": [0.0, 0.001], "slippages": [0.0]},
                   {"config": {**CONFIG, "name": "x"}, "commissions": [0.0, 0.001], "slippages": [0.0]},
                   {"config": CONFIG, "commissions": [0.001], "slippages": [0.0]},
                   {"config": CONFIG, "commissions": [0.0, 0.0], "slippages": [0.0]},
                   {"config": CONFIG, "commissions": [0.0, 0.2], "slippages": [0.0]},
                   {"config": CONFIG, "commissions": [0.0, 0.001], "slippages": [0.0], "metric": "calmar"},
                   {"config": {**CONFIG, "initial_capital": -1}, "commissions": [0.0, 0.001], "slippages": [0.0]},
                   {"config": CONFIG, "commissions": [i / 1000 for i in range(6)], "slippages": [i / 1000 for i in range(5)]}):
        with pytest.raises(RequestValidationError):
            cs.validate_request(params)
    with pytest.raises(ValidationError):
        cs.validate_request({"config": {**CONFIG, "strategy": "SMA_CROSSOVER", "parameters": {"fast_period": -3}},
                             "commissions": [0.0, 0.001], "slippages": [0.0]})


def test_regime_static_reason_from_the_recorded_benchmark():               # audit H2 (static facts)
    from types import SimpleNamespace

    from lmf_quant.services.robustness import regime_static_reason

    def bt(info):
        return SimpleNamespace(data_snapshot={"benchmark": info}, config={"benchmark": "X"})
    assert "série de taxa" in regime_static_reason(bt({"type": "series", "code": "CDI", "unit": "percent_per_business_day"}))
    assert "série de taxa" in regime_static_reason(bt({"type": "series", "code": "IPCA", "unit": "percent_change"}))
    assert regime_static_reason(bt({"type": "series", "code": "NEFIN:MKT", "unit": "return_decimal"})) is None
    assert "sintético" in regime_static_reason(bt({"type": "asset", "symbol": "CDI+3", "provider": "model"}))
    assert regime_static_reason(bt({"type": "asset", "symbol": "IBOV", "provider": "yahoo"})) is None
    assert regime_static_reason(SimpleNamespace(data_snapshot={}, config={})) is None
