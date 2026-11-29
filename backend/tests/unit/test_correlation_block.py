"""Correlation matrix of the risk report: pure computation (hand-computed values, real bars, edge cases)."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from lmf_quant.risk.correlation import MIN_OVERLAP, correlation_block
from lmf_quant.risk.report import json_safe


def _levels(rets, start=100.0):
    """Price levels whose simple returns are exactly ``rets`` (first level = start)."""
    return start * np.concatenate([[1.0], np.cumprod(1.0 + np.asarray(rets, dtype=float))])


def _series(rets, days):
    return pd.Series(_levels(rets), index=days)


DAYS5 = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")


def test_three_assets_by_hand():
    # simple returns over 4 intervals; every value below is computed by hand (sums of centred products)
    rP = [0.02, 0.00, -0.01, 0.02]      # portfolio
    rA = [0.01, 0.02, -0.01, 0.03]
    rB = [0.02, 0.04, -0.02, 0.06]      # 2 * rA            -> corr(A, B) = +1
    rD = [0.01, -0.01, 0.01, -0.01]
    blk = correlation_block(_series(rP, DAYS5), {"A": _series(rA, DAYS5), "B": _series(rB, DAYS5),
                                                   "D": _series(rD, DAYS5)}, min_overlap=4)
    assert blk["status"] == "ok" and blk["method"] == "pearson" and blk["min_overlap"] == 4
    assert [s["key"] for s in blk["series"]] == ["portfolio", "A", "B", "D"]
    assert blk["series"][0]["label"] == "Carteira"
    m = blk["matrix"]
    # means: P .0075, A .0125, D 0. centred A = [-.0025, .0075, -.0225, .0175]  (sum sq = 8.75e-4)
    #        centred D = [.01, -.01, .01, -.01] (sum sq = 4e-4); sum of products A.D = -5e-4
    assert m[1][3] == pytest.approx(-5e-4 / math.sqrt(8.75e-4 * 4e-4), abs=1e-12)        # = -0.845154...
    assert m[1][3] == pytest.approx(-5 / math.sqrt(35), abs=1e-12)
    # centred P = [.0125, -.0075, -.0175, .0125] (sum sq = 6.75e-4); sum of products P.A = 5.25e-4
    assert m[0][1] == pytest.approx(5.25e-4 / math.sqrt(6.75e-4 * 8.75e-4), abs=1e-12)   # = 0.683130...
    assert m[1][2] == pytest.approx(1.0, abs=1e-12)
    # cross-check against numpy
    assert m[0][3] == pytest.approx(np.corrcoef(rP, rD)[0, 1], abs=1e-12)
    assert m[2][3] == pytest.approx(np.corrcoef(rB, rD)[0, 1], abs=1e-12)
    # structure: symmetric, diagonal 1.0, 4 return pairs everywhere
    assert all(m[i][i] == 1.0 for i in range(4))
    assert all(m[i][j] == m[j][i] for i in range(4) for j in range(4))
    assert blk["observations"] == [[4] * 4 for _ in range(4)]
    assert blk["window"] == {"start": DAYS5[0].isoformat(), "end": DAYS5[-1].isoformat()}


def _mixed_world(weeks=8, seed=3):
    """A 7-day asset X and a 5-day asset Y that equals X on weekdays (same level at every Y bar)."""
    days = pd.date_range("2024-01-01", periods=7 * weeks, freq="D", tz="UTC")       # Monday start
    rng = np.random.default_rng(seed)
    x = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, len(days)))), index=days)
    weekdays = days[days.dayofweek < 5]
    y = x.reindex(weekdays)                                                          # real bars only
    return days, x, y


def test_weekend_is_not_a_zero_return_and_the_naive_ffill_is_different():
    days, x, y = _mixed_world()
    # the portfolio is the 24/7 asset (equity moves on every bar of the union calendar)
    blk = correlation_block(x.copy(), {"X": x, "Y": y})
    m, obs = blk["matrix"], blk["observations"]
    # Y's levels are X's levels on Y's bars: over the same interval the two legs are identical -> exactly 1
    assert m[1][2] == pytest.approx(1.0, abs=1e-12) and m[0][2] == pytest.approx(1.0, abs=1e-12)
    assert obs[1][2] == obs[0][2] == len(y) - 1                    # one return per consecutive real Y bar
    assert obs[0][1] == len(x) - 1
    # naive computation on the forward-filled panel: weekend = 0% for Y while X moves -> clearly below 1
    y_ff = y.reindex(days).ffill()
    naive = np.corrcoef(x.pct_change().iloc[1:].to_numpy(), y_ff.pct_change().iloc[1:].to_numpy())[0, 1]
    assert naive < 0.9 and m[1][2] - naive > 0.1
    n_naive = int((y_ff.pct_change().iloc[1:].notna() & x.pct_change().iloc[1:].notna()).sum())
    assert n_naive == len(days) - 1 and obs[1][2] < n_naive          # the naive path counts the filled days
    # independent reference: X compounded between consecutive Y bars, correlated with Y's own returns
    ref = np.corrcoef(x.reindex(y.index).pct_change().iloc[1:], y.pct_change().iloc[1:])[0, 1]
    assert m[1][2] == pytest.approx(ref, abs=1e-12)


def test_mixed_calendar_with_independent_noise_matches_an_independent_reference():
    days, x, _ = _mixed_world()
    rng = np.random.default_rng(11)
    weekdays = days[days.dayofweek < 5]
    y = pd.Series(50 * np.exp(np.cumsum(rng.normal(0, 0.02, len(weekdays)))), index=weekdays)
    blk = correlation_block(x.copy(), {"X": x, "Y": y})
    xs = x.reindex(weekdays)                    # X's level at the bars where both exist
    ref = np.corrcoef(xs.pct_change().iloc[1:], y.pct_change().iloc[1:])[0, 1]
    assert blk["matrix"][1][2] == pytest.approx(ref, abs=1e-12)
    # portfolio (24/7) vs the 5-day asset: equity compounded over the same Fri -> Mon interval
    assert blk["matrix"][0][2] == pytest.approx(ref, abs=1e-12)


def test_insufficient_overlap_is_null_and_counted():
    days = pd.date_range("2024-01-01", periods=16, freq="D", tz="UTC")      # 15 returns < 20
    rng = np.random.default_rng(1)
    a = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 16))), index=days)
    b = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 16))), index=days)
    blk = correlation_block(a, {"A": a, "B": b})
    assert MIN_OVERLAP == 20 and blk["min_overlap"] == 20
    assert blk["matrix"][1][2] is None and blk["matrix"][0][1] is None
    assert blk["observations"][1][2] == 15
    assert blk["status"] == "DATA NOT AVAILABLE" and "20" in blk["reason"]        # no computable pair at all
    # the same data passes with a lower threshold; the boundary is inclusive
    assert correlation_block(a, {"A": a, "B": b}, min_overlap=15)["matrix"][1][2] is not None
    assert correlation_block(a, {"A": a, "B": b}, min_overlap=16)["matrix"][1][2] is None


def test_assets_that_do_not_overlap_in_time_are_null():
    days = pd.date_range("2024-01-01", periods=60, freq="D", tz="UTC")
    rng = np.random.default_rng(5)
    eq = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 60))), index=days)
    early = eq.iloc[:25] * 0.5 + rng.normal(0, 0.1, 25)           # delisted on day 25
    late = eq.iloc[40:] * 2 + rng.normal(0, 0.1, 20)              # listed on day 41
    blk = correlation_block(eq, {"E": early, "L": late}, min_overlap=5)
    m, obs = blk["matrix"], blk["observations"]
    assert m[2][1] is None and obs[1][2] == 0                      # no common bar
    assert m[0][1] is not None and obs[0][1] == 24                 # portfolio vs the delisted asset: its own bars
    assert m[0][2] is not None and obs[0][2] == 19
    assert m[1][1] == 1.0 and m[2][2] == 1.0 and obs[1][1] == 24


def test_constant_price_and_a_series_without_bars_are_null_with_unit_diagonal():
    days = pd.date_range("2024-01-01", periods=40, freq="D", tz="UTC")
    rng = np.random.default_rng(2)
    eq = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 40))), index=days)
    const = pd.Series(10.0, index=days)
    growth = pd.Series(100 * 1.01 ** np.arange(40), index=days)      # constant NONZERO return: no variance either
    empty = pd.Series(dtype=float)
    blk = correlation_block(eq, {"C": const, "G": growth, "N": empty})
    m = blk["matrix"]
    assert m[0][1] is None and m[0][2] is None and m[0][3] is None
    assert [m[i][i] for i in range(4)] == [1.0] * 4
    assert blk["observations"][0][1] == 39 and blk["observations"][0][3] == 0
    assert m[0][0] == 1.0 and blk["status"] == "DATA NOT AVAILABLE"


def test_non_finite_data_never_reaches_the_json():
    days = pd.date_range("2024-01-01", periods=60, freq="D", tz="UTC")
    rng = np.random.default_rng(9)
    eq = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 60))), index=days)
    a = pd.Series(50 * np.exp(np.cumsum(rng.normal(0, 0.01, 60))), index=days)
    bad = a.copy()
    bad.iloc[10] = np.inf
    bad.iloc[20] = np.nan
    bad.iloc[30] = -np.inf
    zero = a.copy()
    zero.iloc[40] = 0.0                  # the return out of a zero price is infinite: dropped, not a number
    blk = correlation_block(eq, {"A": a, "BAD": bad, "Z": zero})
    text = json.dumps(json_safe(blk), allow_nan=False)             # raises on NaN / Infinity
    assert "Infinity" not in text and "NaN" not in text
    m = blk["matrix"]
    for row in m:
        assert all(v is None or (math.isfinite(v) and -1.0 <= v <= 1.0) for v in row)
    # the non-finite bars are not real bars: BAD (index 2) has 57 real bars; over the gaps the return spans the interval
    assert blk["observations"][1][1] == 59 and blk["observations"][2][2] == 56 and m[0][2] is not None
    assert blk["observations"][0][3] == 58            # 59 returns; only the one OUT of the zero price (x/0) is infinite and dropped (into it: -100%)
    assert blk["observations"][0][3] == blk["observations"][3][0]


def test_portfolio_row_is_the_correlation_of_equity_and_asset_returns_on_a_shared_calendar():
    days = pd.date_range("2024-01-01", periods=80, freq="D", tz="UTC")
    rng = np.random.default_rng(4)
    a = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 80))), index=days)
    b = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 80))), index=days)
    eq = 1000 * (0.6 * a / a.iloc[0] + 0.4 * b / b.iloc[0])
    blk = correlation_block(eq, {"A": a, "B": b})
    assert blk["status"] == "ok"
    for j, asset in ((1, a), (2, b)):
        expected = np.corrcoef(eq.pct_change().iloc[1:], asset.pct_change().iloc[1:])[0, 1]
        assert blk["matrix"][0][j] == pytest.approx(expected, abs=1e-12)
        assert blk["matrix"][j][0] == blk["matrix"][0][j]
    assert blk["matrix"][0][1] > 0.5


def test_window_and_too_short_or_too_large():
    one = pd.Series([100.0], index=pd.date_range("2024-01-01", periods=1, tz="UTC"))
    blk = correlation_block(one, {"A": one})
    assert blk["status"] == "DATA NOT AVAILABLE" and "matrix" not in blk
    days = pd.date_range("2024-01-01", periods=30, freq="D", tz="UTC")
    eq = pd.Series(np.linspace(100, 130, 30), index=days)
    big = correlation_block(eq, {f"S{i}": eq for i in range(3)}, max_series=3)
    assert big["status"] == "DATA NOT AVAILABLE" and "limit" in big["reason"]
    assert len(big["series"]) == 4 and "matrix" not in big
