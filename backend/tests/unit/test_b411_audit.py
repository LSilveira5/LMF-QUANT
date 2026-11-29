"""B4.1.1 independent adversarial audit (red team), kept as a PERMANENT regression file (always collected).

Independent references: pure-Python loops written for the audit from the textbook definitions (statistics, math.fsum),
NOT tests/indicator_reference.py and not the library helpers. The audit's findings, after the fixes:

* fixed (M1 performance, M2 unknown volume, M3 RSI worksheet closes, L1 booleans, L3 immutability, L5 one catalog shape):
  the test asserts the FIXED behaviour; L2 (inf bar under default present) is covered by
  tests/unit/test_indicators_core.py::test_an_infinite_bar_is_a_missing_bar_under_default_and_explicit_present;
* documented and accepted (L4 FX envelope, L6 panels from forward-filled bars, L7 unserved sessions bridged): a
  ``test_documented_*`` pins the documented behaviour (docs/INDICATORS.md, docs/API.md "Painéis crus no backtest")."""

from __future__ import annotations

import json
import math
import statistics
import time
from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.strategies.base import MarketData, Strategy, StrategyParams
from lmf_quant.strategies.identity import implementation_identity
from lmf_quant.strategies.indicators.panels import FIELDS, RawPanels
from lmf_quant.strategies.indicators.raw_strategy import RawMarketData, RawPanelStrategy
from lmf_quant.strategies.indicators.registry import INDICATORS, compute

NAN = float("nan")
SR = pytest.mark.strategy_research


# Independent references (one column, inputs without NaN: the restart driver below splits the series into runs)

def _nanlist(n):
    return [NAN] * n


def r_sma(c, n):
    return [statistics.fmean(c[i - n + 1:i + 1]) if i >= n - 1 else NAN for i in range(len(c))]


def r_ema(c, n):
    out = _nanlist(len(c))
    if len(c) < n:
        return out
    a = 2.0 / (n + 1)
    e = statistics.fmean(c[:n])
    out[n - 1] = e
    for i in range(n, len(c)):
        e = a * c[i] + (1.0 - a) * e
        out[i] = e
    return out


def r_wma(c, n):
    den = n * (n + 1) / 2.0
    return [math.fsum((k + 1) * c[i - n + 1 + k] for k in range(n)) / den if i >= n - 1 else NAN
            for i in range(len(c))]


def r_roc(c, n):
    return [100.0 * (c[i] - c[i - n]) / c[i - n] if i >= n and c[i] > 0 and c[i - n] > 0 else NAN
            for i in range(len(c))]


def r_rsi(c, n):
    out = _nanlist(len(c))
    if len(c) < n + 1:
        return out
    g = [max(c[i] - c[i - 1], 0.0) for i in range(1, len(c))]
    lo = [max(c[i - 1] - c[i], 0.0) for i in range(1, len(c))]
    G, L = statistics.fmean(g[:n]), statistics.fmean(lo[:n])

    def f(G, L):
        if L == 0:
            return 100.0 if G > 0 else NAN
        return 100.0 * G / (G + L)

    out[n] = f(G, L)
    for i in range(n + 1, len(c)):
        G = (G * (n - 1) + g[i - 1]) / n
        L = (L * (n - 1) + lo[i - 1]) / n
        out[i] = f(G, L)
    return out


def r_macd(c, fast, slow, sig):
    ef, es = r_ema(c, fast), r_ema(c, slow)
    line = [ef[i] - es[i] if i >= slow - 1 else NAN for i in range(len(c))]
    signal = _nanlist(len(c))
    if len(c) >= slow - 1:
        signal[slow - 1:] = r_ema(line[slow - 1:], sig)
    hist = [line[i] - signal[i] for i in range(len(c))]
    return {"line": line, "signal": signal, "hist": hist}


def r_stoch(h, lo, c, k, d):
    K = _nanlist(len(c))
    for i in range(k - 1, len(c)):
        hh, ll = max(h[i - k + 1:i + 1]), min(lo[i - k + 1:i + 1])
        K[i] = 100.0 * (c[i] - ll) / (hh - ll) if hh > ll else NAN
    D = _nanlist(len(c))
    for i in range(k + d - 2, len(c)):
        w = K[i - d + 1:i + 1]
        D[i] = NAN if any(math.isnan(x) for x in w) else statistics.fmean(w)
    return {"k": K, "d": D}


def r_std(w, ddof):
    return statistics.pstdev(w) if ddof == 0 else statistics.stdev(w)


def r_boll(c, n, m, ddof):
    out = {k: _nanlist(len(c)) for k in ("mid", "upper", "lower", "percent_b", "bandwidth")}
    for i in range(n - 1, len(c)):
        w = c[i - n + 1:i + 1]
        mid, sd = statistics.fmean(w), r_std(w, ddof)
        up, dn = mid + m * sd, mid - m * sd
        out["mid"][i], out["upper"][i], out["lower"][i] = mid, up, dn
        out["percent_b"][i] = (c[i] - dn) / (up - dn) if up - dn > 0 else NAN
        out["bandwidth"][i] = (up - dn) / mid if mid > 0 else NAN
    return out


def r_tr(h, lo, c):
    return [max(h[i] - lo[i], abs(h[i] - c[i - 1]), abs(lo[i] - c[i - 1])) if i >= 1 else NAN for i in range(len(c))]


def r_atr(h, lo, c, n):
    tr = r_tr(h, lo, c)
    out = _nanlist(len(c))
    if len(c) < n + 1:
        return out
    a = statistics.fmean(tr[1:n + 1])
    out[n] = a
    for i in range(n + 1, len(c)):
        a = (a * (n - 1) + tr[i]) / n
        out[i] = a
    return out


def r_vol(c, n, kind, ddof, ppy):
    r = _nanlist(len(c))
    for i in range(1, len(c)):
        if c[i] > 0 and c[i - 1] > 0:
            r[i] = math.log(c[i] / c[i - 1]) if kind == "log" else c[i] / c[i - 1] - 1.0
    out = _nanlist(len(c))
    for i in range(n, len(c)):
        w = r[i - n + 1:i + 1]
        if not any(math.isnan(x) for x in w):
            out[i] = r_std(w, ddof) * (math.sqrt(ppy) if ppy is not None else 1.0)
    return out


def r_z(c, n, ddof):
    out = _nanlist(len(c))
    for i in range(n - 1, len(c)):
        w = c[i - n + 1:i + 1]
        sd = r_std(w, ddof)
        out[i] = (c[i] - statistics.fmean(w)) / sd if sd > 0 else NAN
    return out


def r_max(x, n):
    return [max(x[i - n + 1:i + 1]) if i >= n - 1 else NAN for i in range(len(x))]


def r_min(x, n):
    return [min(x[i - n + 1:i + 1]) if i >= n - 1 else NAN for i in range(len(x))]


def r_obv(c, v):
    out = [0.0] * len(c)
    for i in range(1, len(c)):
        out[i] = out[i - 1] + (v[i] if c[i] > c[i - 1] else -v[i] if c[i] < c[i - 1] else 0.0)
    return out


def r_rvol(v, n):
    out = _nanlist(len(v))
    for i in range(n, len(v)):
        m = statistics.fmean(v[i - n:i])
        out[i] = v[i] / m if m > 0 else NAN
    return out


def reference(code, p, x):
    """{output: list} for one run (no NaN inside); x: field -> list."""
    c, h, lo, v = x.get("close"), x.get("high"), x.get("low"), x.get("volume")
    table = {
        "SMA": lambda: {"value": r_sma(c, p["period"])},
        "EMA": lambda: {"value": r_ema(c, p["period"])},
        "WMA": lambda: {"value": r_wma(c, p["period"])},
        "ROC": lambda: {"value": r_roc(c, p["period"])},
        "RSI": lambda: {"value": r_rsi(c, p["period"])},
        "MACD": lambda: r_macd(c, p["fast"], p["slow"], p["signal"]),
        "STOCHASTIC": lambda: r_stoch(h, lo, c, p["k_period"], p["d_period"]),
        "BOLLINGER": lambda: r_boll(c, p["period"], p["num_std"], p["ddof"]),
        "TRUE_RANGE": lambda: {"value": r_tr(h, lo, c)},
        "ATR": lambda: {"value": r_atr(h, lo, c, p["period"])},
        "VOLATILITY": lambda: {"value": r_vol(c, p["period"], p["returns"], p["ddof"], p["periods_per_year"])},
        "ZSCORE": lambda: {"value": r_z(c, p["period"], p["ddof"])},
        "DONCHIAN": lambda: (lambda up, dn: {"upper": up, "lower": dn,
                                             "mid": [(a + b) / 2.0 for a, b in zip(up, dn, strict=True)]})(
            r_max(h, p["period"]), r_min(lo, p["period"])),
        "ROLLING_MAX": lambda: {"value": r_max(c, p["period"])},
        "ROLLING_MIN": lambda: {"value": r_min(c, p["period"])},
        "OBV": lambda: {"value": r_obv(c, v)},
        "VOLUME_SMA": lambda: {"value": r_sma(v, p["period"])},
        "RELATIVE_VOLUME": lambda: {"value": r_rvol(v, p["period"])},
    }
    return table[code]()


def reference_panel(code, params, panels):
    """Restart driver written for the audit: per column, the present rows only; a present row with any input NaN ends
    the run; each run is computed from scratch by reference()."""
    spec = INDICATORS[code]
    p = spec.parse(params).model_dump()
    out = {o: np.full((len(panels.index), len(panels.columns)), np.nan) for o in spec.outputs}
    pres = panels.present.to_numpy()
    cols = {f: panels.field(f).to_numpy() for f in spec.inputs}
    for j in range(len(panels.columns)):
        runs, cur = [], []
        for t in range(len(panels.index)):
            if not pres[t, j]:
                continue
            if any(math.isnan(cols[f][t, j]) for f in spec.inputs):
                if cur:
                    runs.append(cur)
                cur = []
                continue
            cur.append(t)
        if cur:
            runs.append(cur)
        for run in runs:
            res = reference(code, p, {f: [float(cols[f][t, j]) for t in run] for f in spec.inputs})
            for o in spec.outputs:
                for t, val in zip(run, res[o], strict=True):
                    out[o][t, j] = val
    return {o: pd.DataFrame(a, index=panels.index, columns=panels.columns) for o, a in out.items()}


# Synthetic panels (SYNTHETIC prices)

def audit_panels(T=260, seed=11):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=T, freq="D", tz="UTC")
    cols = ["A", "B", "C", "D", "E"]
    o, h, lo, c, v = (np.full((T, len(cols)), np.nan) for _ in range(5))
    present = np.ones((T, len(cols)), dtype=bool)
    for j in range(len(cols)):
        base = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, T)))
        if j == 3:                                       # additive futures: crosses zero, negative levels
            base = np.cumsum(rng.normal(0, 1.5, T)) + 3.0
        cl = np.round(base, 4)
        if j == 1:
            cl[T * 4 // 26:T * 7 // 26] = cl[T * 4 // 26]   # a flat stretch (std exactly 0)
        op = np.round(cl * (1 + rng.normal(0, 0.003, T)), 4) if j != 3 else cl + rng.normal(0, 0.2, T)
        hi = np.maximum(op, cl) + np.abs(rng.normal(0, 0.5, T))
        lw = np.minimum(op, cl) - np.abs(rng.normal(0, 0.5, T))
        if j == 1:
            fl = slice(T * 4 // 26, T * 7 // 26)
            hi[fl], lw[fl], op[fl] = cl[fl], cl[fl], cl[fl]
        vol = np.round(rng.uniform(1e4, 1e5, T))
        if j == 2:
            vol[T * 10 // 26:T * 23 // 52] = 0.0         # zero volume stretch
            vol[T * 15 // 26] = np.nan                   # volume missing, price present
        o[:, j], h[:, j], lo[:, j], c[:, j], v[:, j] = op, hi, lw, cl, vol
    for j, t in ((0, T * 5 // 26), (0, T * 5 // 26 + 1), (0, T // 2), (2, T * 9 // 26), (4, T * 20 // 26)):
        o[t, j] = h[t, j] = lo[t, j] = c[t, j] = v[t, j] = np.nan
    present[:, 1] = idx.dayofweek < 5                   # B: an exchange calendar inside a 7-day index
    present[:T * 3 // 26, 4] = False                     # E: starts late
    present[T * 235 // 260:, 4] = False                  # ... and stops early
    for j in (1, 4):
        for arr in (o, h, lo, c, v):
            arr[~present[:, j], j] = np.nan
    fr = {n: pd.DataFrame(a, index=idx, columns=cols) for n, a in zip(FIELDS, (o, h, lo, c, v), strict=True)}
    return RawPanels(**fr, present=pd.DataFrame(present, index=idx, columns=cols))


CASES = [
    ("SMA", {"period": 1}), ("SMA", {"period": 7}), ("SMA", {}),
    ("EMA", {"period": 1}), ("EMA", {"period": 6}), ("EMA", {}),
    ("WMA", {"period": 1}), ("WMA", {"period": 9}),
    ("ROC", {"period": 1}), ("ROC", {"period": 5}),
    ("RSI", {"period": 2}), ("RSI", {"period": 5}), ("RSI", {}),
    ("MACD", {"fast": 1, "slow": 2, "signal": 1}), ("MACD", {"fast": 3, "slow": 7, "signal": 4}), ("MACD", {}),
    ("STOCHASTIC", {"k_period": 1, "d_period": 1}), ("STOCHASTIC", {"k_period": 5, "d_period": 3}),
    ("BOLLINGER", {"period": 5, "num_std": 2.0, "ddof": 0}), ("BOLLINGER", {"period": 6, "num_std": 1.5, "ddof": 1}),
    ("TRUE_RANGE", {}), ("ATR", {"period": 1}), ("ATR", {"period": 5}),
    ("VOLATILITY", {"period": 5}), ("VOLATILITY", {"period": 4, "returns": "log", "ddof": 0, "periods_per_year": 252.0}),
    ("ZSCORE", {"period": 5}), ("ZSCORE", {"period": 5, "ddof": 0}),
    ("DONCHIAN", {"period": 1}), ("DONCHIAN", {"period": 5}),
    ("ROLLING_MAX", {"period": 3}), ("ROLLING_MIN", {"period": 3}),
    ("OBV", {}), ("VOLUME_SMA", {"period": 1}), ("VOLUME_SMA", {"period": 5}),
    ("RELATIVE_VOLUME", {"period": 1}), ("RELATIVE_VOLUME", {"period": 5}),
]
IDS = [c + "-" + ("-".join(k + str(v) for k, v in p.items()) or "default") for c, p in CASES]


def _same_nan_and_close(got, want, rtol=1e-9, atol=1e-9, what=""):
    g, w = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    gn, wn = np.isnan(g), np.isnan(w)
    bad = np.argwhere(gn != wn)
    assert not len(bad), f"{what}: NaN pattern differs at {bad[:5].tolist()} (lib NaN={gn[tuple(bad[0])]})"
    np.testing.assert_allclose(g[~gn], w[~wn], rtol=rtol, atol=atol, err_msg=what)


# (1) numerical correctness against the audit's own references ---------------------------------------------------------

@SR
@pytest.mark.parametrize(("code", "params"), CASES, ids=IDS)
def test_every_indicator_matches_the_audit_reference(code, params):
    panels = audit_panels()
    got = compute(code, panels, params)
    want = reference_panel(code, params, panels)
    for o in INDICATORS[code].outputs:
        _same_nan_and_close(got[o].to_numpy(), want[o].to_numpy(), what=f"{code}.{o}")


# The 4-decimal closes of the StockCharts cs-rsi worksheet as published by an open-source TA suite
# (github.com/bukosabino/ta, test/data/cs-rsi.csv). They round to the 2-decimal closes of the text reproduction.
TA_SUITE_CLOSES = [
    44.3389, 44.0902, 44.1497, 43.6124, 44.3278, 44.8264, 45.0955, 45.4245, 45.8433, 46.0826, 45.8931, 46.0328, 45.6140,
    46.2820, 46.2820, 46.0028, 46.0328, 46.4116, 46.2222, 45.6439, 46.2122, 46.2521, 45.7137, 46.4515, 45.7835, 45.3548,
    44.0288, 44.1783, 44.2181, 44.5672, 43.4205, 42.6628, 43.1314,
]
PUBLISHED_RSI = [70.53, 66.32, 66.55, 69.41, 66.36, 57.97, 62.93, 63.26, 56.06, 62.38, 54.71, 50.42, 39.99, 41.46,
                 41.87, 45.46, 37.30, 33.08, 37.77]


def _rsi_of(closes):
    p = RawPanels.from_bars({"X": pd.DataFrame({f: closes for f in FIELDS},
                                               index=pd.date_range("2009-12-14", periods=len(closes), freq="B"))})
    return compute("RSI", p, {"period": 14})["value"]["X"].to_numpy()


@SR
def test_rsi_published_table_with_the_ta_suite_closes():
    got = _rsi_of(TA_SUITE_CLOSES)
    assert np.isnan(got[:14]).all()
    assert max(abs(g - w) for g, w in zip(got[14:], PUBLISHED_RSI, strict=True)) <= 0.005


@SR
def test_embedded_4dp_closes_are_the_ta_suite_closes_and_round_to_the_published_ones():
    """M3 fixed: tests/unit/test_indicators_values.py embeds exactly the ta-suite closes, which round to the 2-decimal
    closes of the text reproduction, and give the 19 printed RSI values within 0.005."""
    from tests.unit.test_indicators_values import STOCKCHARTS_RSI, STOCKCHARTS_RSI_CLOSES_4DP

    assert STOCKCHARTS_RSI_CLOSES_4DP == TA_SUITE_CLOSES
    two_dp = [c for c, _ in STOCKCHARTS_RSI]
    assert max(abs(a - b) for a, b in zip(STOCKCHARTS_RSI_CLOSES_4DP, two_dp, strict=True)) <= 0.005 + 1e-12
    got = _rsi_of(STOCKCHARTS_RSI_CLOSES_4DP)
    assert max(abs(g - w) for g, w in zip(got[14:], PUBLISHED_RSI, strict=True)) <= 0.005


# (2) look-ahead: truncation at EVERY bar, with missing bars, non-present rows, a calendar inside a 7-day index ------

@SR
@pytest.mark.parametrize(("code", "params"), CASES[::2], ids=IDS[::2])
def test_truncation_invariance_every_bar_on_the_audit_panels(code, params):
    panels = audit_panels(T=90, seed=5)
    full = compute(code, panels, params)
    for end in panels.index:
        cut = compute(code, panels.truncate(end), params)
        for o, df in cut.items():
            pd.testing.assert_frame_equal(df, full[o].loc[:end], check_exact=True, check_freq=False)


def _md_with_raw(seed=3, T=70):
    """A MarketData exactly as the runner builds it (forward-filled union) plus RawMarketData.attach."""
    rng = np.random.default_rng(seed)
    idx7 = pd.date_range("2022-01-01", periods=T, freq="D", tz="UTC")
    idxb = idx7[idx7.dayofweek < 5]
    frames = {}
    for sym, idx in (("EQ", idxb), ("CRY", idx7), ("LATE", idxb[10:-5])):
        c = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, len(idx))))
        f = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c,
                          "volume": rng.uniform(1e3, 1e4, len(idx))}, index=idx)
        if sym == "EQ":
            f.iloc[7, :] = np.nan                           # a served row with NaN values: present, missing bar
        frames[sym] = f
    full = idx7
    md = MarketData({s: f.reindex(full).ffill() for s, f in frames.items()}, 252.0)
    return RawMarketData.attach(md, frames), frames


@SR
@pytest.mark.parametrize(("code", "params"), CASES[1::3], ids=IDS[1::3])
def test_truncation_through_raw_market_data(code, params):
    md, _ = _md_with_raw()
    full = compute(code, md.raw, params)
    for end in md.index:
        cut = md.truncate(end)
        assert type(cut) is RawMarketData
        got = compute(code, cut.raw, params)
        for o, df in got.items():
            pd.testing.assert_frame_equal(df, full[o].loc[:end], check_exact=True, check_freq=False)


# (6) determinism: column order / subset / larger panel ---------------------------------------------------------------

@SR
@pytest.mark.parametrize(("code", "params"), CASES[::2], ids=IDS[::2])
def test_results_identical_alone_permuted_and_in_a_larger_panel(code, params):
    panels = audit_panels(T=120, seed=9)
    full = compute(code, panels, params)
    cols = list(panels.columns)
    perm = cols[::-1]
    pp = RawPanels(**{f: panels.field(f)[perm] for f in FIELDS}, present=panels.present[perm])
    gotp = compute(code, pp, params)
    for o in full:
        pd.testing.assert_frame_equal(gotp[o][cols], full[o], check_exact=True)
    for s in cols:
        one = RawPanels(**{f: panels.field(f)[[s]] for f in FIELDS}, present=panels.present[[s]])
        got1 = compute(code, one, params)
        for o in full:
            pd.testing.assert_series_equal(got1[o][s], full[o][s], check_exact=True)


# (3) edge cases --------------------------------------------------------------------------------------------------------

def _one(close, idx=None, **extra):
    idx = idx if idx is not None else pd.date_range("2020-01-01", periods=len(close), freq="D")
    cols = {f: extra.get(f, close) for f in FIELDS}
    return RawPanels(**{f: pd.DataFrame({"X": cols[f]}, index=idx) for f in FIELDS})


@SR
@pytest.mark.parametrize("code", sorted(INDICATORS))
def test_tiny_panels_never_crash(code):
    for n in (0, 1, 2):
        p = _one(np.linspace(10, 11, n))
        out = compute(code, p)
        for df in out.values():
            assert df.shape == (n, 1)
            w = INDICATORS[code].warmup()
            assert df.iloc[:w].isna().all().all()
    z = RawPanels(**{f: pd.DataFrame(index=pd.date_range("2020-01-01", periods=5, freq="D")) for f in FIELDS})
    for df in compute(code, z).values():
        assert df.shape == (5, 0)
    idx = pd.date_range("2020-01-01", periods=30, freq="D")
    nanp = RawPanels(**{f: pd.DataFrame({"X": np.nan}, index=idx) for f in FIELDS},
                     present=pd.DataFrame({"X": True}, index=idx))
    for df in compute(code, nanp).values():
        assert df.isna().all().all()


@SR
def test_window_one_is_the_input_itself():
    rng = np.random.default_rng(1)
    c = 100 + np.cumsum(rng.normal(0, 1, 50))
    h, lo, v = c + 1, c - 1, rng.uniform(1, 2, 50)
    p = _one(c, high=h, low=lo, volume=v)
    eq = np.testing.assert_array_equal
    eq(compute("SMA", p, {"period": 1})["value"]["X"], c)
    eq(compute("WMA", p, {"period": 1})["value"]["X"], c)
    eq(compute("ROLLING_MAX", p, {"period": 1})["value"]["X"], c)
    eq(compute("VOLUME_SMA", p, {"period": 1})["value"]["X"], v)
    d = compute("DONCHIAN", p, {"period": 1})
    eq(d["upper"]["X"], h)
    eq(d["lower"]["X"], lo)
    eq(compute("ATR", p, {"period": 1})["value"]["X"], compute("TRUE_RANGE", p)["value"]["X"])
    ema1 = compute("EMA", p, {"period": 1})["value"]["X"].to_numpy()
    assert np.max(np.abs(ema1 - c)) <= 1e-12 * np.max(np.abs(c))


@SR
def test_non_float_dtypes():
    idx = pd.date_range("2020-01-01", periods=6, freq="D")
    ints = pd.DataFrame({"X": [1, 2, 3, 4, 5, 6]}, index=idx)
    nullable = pd.DataFrame({"X": pd.array([1, 2, None, 4, 5, 6], dtype="Int64")}, index=idx)
    obj = pd.DataFrame({"X": pd.Series([1.0, None, 3.0, 4.0, 5.0, 6.0], dtype=object).to_numpy()}, index=idx)
    for fr in (ints, nullable, obj):
        p = RawPanels(**{f: fr for f in FIELDS})
        assert all(dt == np.float64 for dt in p.close.dtypes)
        compute("SMA", p, {"period": 2})
    assert np.isnan(RawPanels(**{f: nullable for f in FIELDS}).close.iloc[2, 0])
    b = pd.DataFrame({"X": [True, False, True, True, False, True]}, index=idx)
    pb = RawPanels(**{f: b for f in FIELDS})
    assert pb.close["X"].tolist() == [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]       # booleans silently become prices 0/1
    s = pd.DataFrame({"X": ["a"] * 6}, index=idx)
    with pytest.raises((ValueError, TypeError)):
        RawPanels(**{f: s for f in FIELDS})


@SR
def test_microsecond_and_tz_aware_indexes():
    idx_us = pd.date_range("2020-01-01", periods=40, freq="D", tz="UTC", unit="us")
    c = np.linspace(10, 20, 40) + np.sin(np.arange(40))
    p = _one(c, idx=idx_us)
    full = compute("RSI", p, {"period": 5})["value"]
    assert "us" in str(full.index.dtype)
    for end in idx_us[::7]:
        pd.testing.assert_frame_equal(compute("RSI", p.truncate(end), {"period": 5})["value"], full.loc[:end],
                                      check_exact=True, check_freq=False)
    end_ns = pd.Timestamp(idx_us[20]).as_unit("ns")
    assert p.truncate(end_ns).index[-1] == idx_us[20]


@SR
def test_mixed_resolution_attach_ns_bars_us_frames():
    """attach with a ns MarketData index and a us listing frame: refused loudly or aligned - never silently absent."""
    idx_ns = pd.date_range("2022-01-03", periods=20, freq="B", tz="UTC", unit="ns")
    f = pd.DataFrame({k: np.linspace(1, 2, 20) for k in FIELDS}, index=idx_ns.as_unit("us"))
    md = MarketData({"X": f.reindex(idx_ns).ffill()}, 252.0)
    try:
        r = RawMarketData.attach(md, {"X": f})
    except ValueError:
        return
    assert r.raw.present["X"].all()
    np.testing.assert_array_equal(r.raw.close["X"].to_numpy(), f["close"].to_numpy())


# (5) params validation -------------------------------------------------------------------------------------------------

PARAM_PROBES = [
    ("P01", "BOLLINGER", {"ddof": True}), ("P02", "ZSCORE", {"ddof": True}), ("P03", "VOLATILITY", {"ddof": False}),
    ("P04", "BOLLINGER", {"num_std": True}), ("P05", "VOLATILITY", {"periods_per_year": True}),
    ("P06", "SMA", {"period": True}), ("P07", "SMA", {"period": np.int64(5)}), ("P08", "SMA", {"period": 5.0}),
    ("P09", "SMA", {"period": "5"}), ("P10", "SMA", {"period": 5, "extra": 1}), ("P11", "MACD", {"fast": 26, "slow": 26}),
    ("P12", "BOLLINGER", {"num_std": float("nan")}), ("P13", "VOLATILITY", {"periods_per_year": 252}),
]


@SR
def test_params_strictness_probes():
    from pydantic import ValidationError as PVE

    outcomes = {}
    for label, code, prm in PARAM_PROBES:
        try:
            got = INDICATORS[code].parse(prm)
            outcomes[label] = "accepted " + repr(got.model_dump())
        except PVE:
            outcomes[label] = "refused"
    print("PARAM_PROBES", json.dumps(outcomes, indent=1))
    # L1 fixed: no boolean anywhere (P01-P06), numpy ints refused (P07, documented), int accepted for a float (P13)
    for label in ("P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08", "P09", "P10", "P11", "P12"):
        assert outcomes[label] == "refused", label
    assert outcomes["P13"].startswith("accepted")


# (5) warm-up exactness at the parameter extremes ----------------------------------------------------------------------

EXTREMES = [
    ("SMA", {"period": 1000}), ("EMA", {"period": 1000}), ("WMA", {"period": 1000}), ("ROC", {"period": 2000}),
    ("RSI", {"period": 2}), ("RSI", {"period": 500}), ("MACD", {"fast": 1, "slow": 2, "signal": 1}),
    ("MACD", {"fast": 500, "slow": 1000, "signal": 500}), ("MACD", {"fast": 499, "slow": 500, "signal": 1}),
    ("STOCHASTIC", {"k_period": 500, "d_period": 100}), ("STOCHASTIC", {"k_period": 1, "d_period": 100}),
    ("BOLLINGER", {"period": 1000}), ("BOLLINGER", {"period": 2}), ("ATR", {"period": 500}),
    ("VOLATILITY", {"period": 2000}), ("VOLATILITY", {"period": 2}), ("ZSCORE", {"period": 1000}),
    ("ZSCORE", {"period": 2}), ("DONCHIAN", {"period": 1000}), ("ROLLING_MAX", {"period": 1000}),
    ("ROLLING_MIN", {"period": 1000}), ("VOLUME_SMA", {"period": 1000}), ("RELATIVE_VOLUME", {"period": 1000}),
    ("TRUE_RANGE", {}), ("OBV", {}),
]
EXT_IDS = [c + "-" + "-".join(str(v) for v in p.values()) for c, p in EXTREMES]


@SR
@pytest.mark.parametrize(("code", "params"), EXTREMES, ids=EXT_IDS)
def test_warmup_exact_at_extremes(code, params):
    spec = INDICATORS[code]
    w = spec.output_warmups(params)
    T = max(w.values()) + 6
    rng = np.random.default_rng(2)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, T)))
    p = _one(c, high=c * 1.01, low=c * 0.99, volume=rng.uniform(1, 2, T))
    out = compute(code, p, params)
    for o, df in out.items():
        x = df["X"].to_numpy()
        first = int(np.flatnonzero(~np.isnan(x))[0])
        assert first == w[o], (o, first, w[o])
        assert not np.isnan(x[first:]).any(), o
    assert spec.warmup(params) == max(w.values())


# (8) RawPanels immutability / shared memory ---------------------------------------------------------------------------

@SR
def test_raw_panels_on_the_runner_route_are_immutable_and_share_no_memory():
    """L3 fixed: a strategy cannot overwrite the raw bars or present (writes raise; replacing a column of a returned frame
    changes only that frame), truncate() sees the original values, and nothing is shared with md.bars or the frames."""
    md, frames = _md_with_raw()
    raw = md.raw
    assert not np.shares_memory(raw.close.to_numpy(), md.bars["EQ"]["close"].to_numpy())
    assert not np.shares_memory(raw.close.to_numpy(), frames["EQ"]["close"].to_numpy())
    t0 = raw.index[raw.present["EQ"]][0]
    original = raw.close.loc[t0, "EQ"]
    with pytest.raises(ValueError, match="read-only"):
        raw.close.loc[t0, "EQ"] = 1e9
    with pytest.raises(ValueError, match="read-only"):
        raw.present.loc[raw.index[1], "CRY"] = False
    tmp = raw.close
    tmp["EQ"] = 1e9
    assert raw.close.loc[t0, "EQ"] == original
    assert raw.truncate(raw.index[5]).close.loc[t0, "EQ"] == original
    assert md.truncate(raw.index[5]).raw.close.loc[t0, "EQ"] == original
    assert raw.present.loc[raw.index[1], "CRY"]


@SR
def test_documented_panels_from_forward_filled_bars_are_accepted_silently():
    """L6, documented (docs/INDICATORS.md "Dados com ffill"): a plain Strategy can build RawPanels from md.bars
    (forward-filled): carried weekend values become bars (present by default), silently; the runner route
    (RawPanelStrategy.raw_panels) is the only sanctioned source. A footgun, not a gate bypass."""
    md, frames = _md_with_raw()
    filled = RawPanels.from_bars(md.bars)
    weekend = md.index[md.index.dayofweek >= 5]
    assert filled.present.loc[weekend, "EQ"].iloc[2:].all()
    assert not md.raw.present.loc[weekend, "EQ"].any()
    a = compute("SMA", filled, {"period": 5})["value"]["EQ"]
    b = compute("SMA", md.raw, {"period": 5})["value"]["EQ"]
    common = b.dropna().index
    assert (a.loc[common] != b.loc[common]).any()


@SR
def test_documented_unserved_sessions_are_bridged_not_restarted_on_the_runner_route():
    """L7, documented (raw_strategy.py, docs/API.md "Painéis crus no backtest"): present = the listing's own served rows.
    A session the data layer does not serve is not present: windows span it (bridged); only a served row with NaN
    inputs restarts an indicator."""
    md, frames = _md_with_raw()
    eq = frames["EQ"]
    gap = eq.index[20]
    served = eq.drop(index=gap)                                   # a business day the data layer did not serve
    bars = {s: (served if s == "EQ" else f) for s, f in frames.items()}
    rmd = RawMarketData.attach(MarketData({s: f.reindex(md.index).ffill() for s, f in bars.items()}, 252.0), bars)
    assert not rmd.raw.present.loc[gap, "EQ"]
    sma = compute("SMA", rmd.raw, {"period": 3})["value"]["EQ"]
    after = served.index[served.index > gap][0]
    own = served["close"]
    want = (own.loc[:after].iloc[-3:]).to_numpy()
    assert sma.loc[after] == pytest.approx(want.mean(), rel=1e-12)  # the window bridges the unserved session
    assert np.isnan(sma.loc[gap])


# (7) identity --------------------------------------------------------------------------------------------------------

HASHES_AFTER = {
    "BREAKOUT": "427726389654271f7809ec1f017f3c8491151a3c67d108b7c6996e16200a7ae8",
    "BUY_AND_HOLD": "bbe75a55884033b85d59adc755f8a6efd37de234746be847898c471067d4a038",
    "DUAL_MOMENTUM": "e6e4e79bab09ea6262f63b473808494a3b328601ebbfce226ed66a996a442c4c",
    "FUNDAMENTAL_FILTER": "302fbfbb0b36d3db48d2865638b0f39792d87a3aa4d4841cc0e51b849f6ff791",
    "MEAN_REVERSION": "68d201b224aaae4ea17a2506821b18c9976628e8f2a6707b8e3f86d2627014ad",
    "MOMENTUM": "f1fe1e3faf9cc75cc6b3bf8599a403122ba79b44241dfc3ac23660a8c892e7ed",
    "RSI": "977c4ceb2e4a8c8fd7af74f9f8508e930feeb16d0b71b4f763114940792b76dd",
    "SMA_CROSSOVER": "24a8945e144c9c0e6ebe347e92371f06cf9d06dc678be11a7ddf309922a661d0",
    "VOL_TARGET": "a6326948acc188c47e6885af2716e9977f0352c006107563eb6f98283079b4d4",
}


@SR
def test_nine_hashes_equal_b410c_baseline_after_importing_everything():
    import lmf_quant.backtest.runner  # noqa: F401  (imports raw_strategy, as a real process does)
    import lmf_quant.api.routers.indicators  # noqa: F401
    from lmf_quant.strategies.registry import all_strategies

    got = {c.code: implementation_identity(c)["implementation_hash"] for c in all_strategies()
           if c.code != "RULE_BUILDER"}             # B4.1.3a: the 10th strategy has its own pins
    assert got == HASHES_AFTER


class _RawProbe(RawPanelStrategy):
    code = "AUDIT_RAW_PROBE"
    name = "audit"
    version = "0.0.0"
    Params = StrategyParams

    def generate_signals(self, data):
        raw = self.raw_panels(data)
        return compute("RSI", raw, {"period": 14})["value"] > 50


@SR
def test_raw_strategy_identity_contains_the_route_the_registry_and_every_kernel():
    comps = {c["component"] for c in implementation_identity(_RawProbe)["components"]}
    pkg = "lmf_quant.strategies.indicators"
    for need in ("raw_strategy:RawMarketData", "raw_strategy:RawPanelStrategy", "panels:RawPanels",
                 "panels:_raw_values", "registry:compute", "registry:get_indicator", "registry:INDICATORS",
                 "spec:IndicatorSpec", "_core:recursive_average", "momentum:_rsi", "volume:_obv"):
        assert f"{pkg}.{need}" in comps, need
    assert "lmf_quant.strategies.base:MarketData" in comps


# (9) catalog -----------------------------------------------------------------------------------------------------------

@SR
def test_one_catalog_shape_strict_json_with_the_cross_field_rules():
    """L5 fixed: one serializer (api/routers/indicators.describe; IndicatorSpec.catalog() is gone), strict JSON, and the
    MACD rule fast < slow (invisible in the JSON Schema) published as a constraint."""
    from lmf_quant.api.routers.indicators import CONSTRAINTS, describe

    for spec in INDICATORS.values():
        assert not hasattr(spec, "catalog")
        json.dumps(describe(spec), allow_nan=False)
    macd = INDICATORS["MACD"].Params.model_json_schema()
    assert "allOf" not in macd                                         # still not in the schema itself ...
    assert describe(INDICATORS["MACD"])["constraints"] == CONSTRAINTS["MACD"]   # ... but published by the catalog
    assert CONSTRAINTS["MACD"][0]["left"] == "fast" and CONSTRAINTS["MACD"][0]["right"] == "slow"
    vol = INDICATORS["VOLATILITY"].Params.model_json_schema()["properties"]["periods_per_year"]
    assert "anyOf" in vol                                              # float | None (documented in the API schema)


# (6) performance ------------------------------------------------------------------------------------------------------

@SR
def test_performance_report_T5000_N500():
    T, N = 5000, 500
    rng = np.random.default_rng(0)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (T, N)), axis=0))
    idx = pd.date_range("2000-01-01", periods=T, freq="D")
    cols = [f"S{j}" for j in range(N)]
    timings = {}

    def timed(label, panels, code, prm):
        t0 = time.perf_counter()
        compute(code, panels, prm)
        timings[label] = round(time.perf_counter() - t0, 3)

    uniform = RawPanels(**{f: pd.DataFrame(c, index=idx, columns=cols) for f in FIELDS})
    for code in ("SMA", "EMA", "RSI", "MACD", "BOLLINGER", "ATR", "STOCHASTIC", "OBV", "ROC"):
        timed(f"uniform N=500 {code}", uniform, code, {})
    sub = RawPanels(**{f: pd.DataFrame(c[:, :50], index=idx, columns=cols[:50]) for f in FIELDS})
    for code, prm in (("BOLLINGER", {"period": 1000}), ("VOLATILITY", {"period": 2000}), ("ROC", {"period": 2000}),
                      ("WMA", {"period": 1000})):
        timed(f"uniform N=50 {code} {prm}", sub, code, prm)
    stag = c[:, :50].copy()
    for j in range(50):
        stag[:j * 20, j] = np.nan                      # every listing starts on its own day: 50 distinct masks
    staggered = RawPanels(**{f: pd.DataFrame(stag, index=idx, columns=cols[:50]) for f in FIELDS})
    for code in ("SMA", "EMA", "RSI", "MACD", "OBV"):
        timed(f"staggered N=50 {code}", staggered, code, {})
        timed(f"same-mask N=50 {code}", sub, code, {})
    print("PERF", json.dumps(timings, indent=1))
    assert all(v < 60 for v in timings.values()), timings                # generous
    # M1 fixed: distinct present masks cost (almost) nothing extra - was ~40x slower per mask group
    for code in ("SMA", "EMA", "RSI", "MACD", "OBV"):
        assert timings[f"staggered N=50 {code}"] <= 3 * timings[f"same-mask N=50 {code}"] + 0.5, timings


# (8) raw route through the real runner: FX conversion and the rules_v8 gross signal basis ------------------------------

from tests.integration.test_rules_v8_runs import _cfg as v8_cfg
from tests.integration.test_rules_v8_runs import w8  # noqa: F401  (fixture)
from tests.raw_panels_world import RAW_CODE, RawOwnBars


@pytest.mark.integration
def test_fx_listing_raw_panels_are_the_converted_frames_with_the_documented_fx_envelope(db_session, tmp_path, monkeypatch):
    from lmf_quant.backtest.config import BacktestConfig
    from lmf_quant.backtest.runner import BacktestRunner
    from lmf_quant.data.service import MarketDataService
    from lmf_quant.strategies import registry
    from tests.integration.multi_asset_world import build_world

    monkeypatch.setenv("LMF_DATA_DIR", str(tmp_path))
    build_world(db_session, tmp_path)
    monkeypatch.setitem(registry._REGISTRY, RAW_CODE, RawOwnBars)
    cfg = BacktestConfig.model_validate({
        "assets": ["TSTB3", "TSTUS", "BTCUSD"], "strategy": RAW_CODE, "parameters": {"fast": 3, "slow": 8},
        "start_date": "2022-06-01", "end_date": "2023-06-30", "initial_capital": 100000, "commission": 0.0005,
        "slippage": 0.0005, "currency": "BRL", "fractional_shares": True})
    runner = BacktestRunner(db_session, MarketDataService(db_session, today=date(2026, 9, 1)))
    p = runner.prepare(cfg, False, [])
    assert type(p.md) is RawMarketData
    raw, idx = p.md.raw, p.full_index
    for s, b in p.adjusted.items():
        f = runner._br_signal.get(s, b)
        own = idx.isin(f.index)
        np.testing.assert_array_equal(raw.present[s].to_numpy(), own)
        for fld in FIELDS:
            np.testing.assert_array_equal(raw.field(fld)[s][own].to_numpy(), f[fld].to_numpy(dtype="float64"))
            assert raw.field(fld)[s][~own].isna().all()
        pd.testing.assert_frame_equal(p.md.bars[s], f.reindex(idx).ffill(), check_exact=True)
    # TSTUS (USD) converted to BRL: raw close / local close = the fixing used; volume never converted
    rows = raw.index[raw.present["TSTUS"]]
    loc = p.local["TSTUS"].reindex(rows)
    ratio = raw.close.loc[rows, "TSTUS"] / loc["close"]
    assert ratio.between(4.5, 6.5).all() and ratio.nunique() > 50
    np.testing.assert_array_equal(raw.volume.loc[rows, "TSTUS"].to_numpy(), loc["volume"].to_numpy(dtype="float64"))
    hi_ratio = raw.high.loc[rows, "TSTUS"] / loc["high"]
    lo_ratio = raw.low.loc[rows, "TSTUS"] / loc["low"]
    assert (hi_ratio >= ratio * (1 - 1e-12)).all() and (lo_ratio <= ratio * (1 + 1e-12)).all()
    widened = int((hi_ratio > ratio * (1 + 1e-12)).sum() + (lo_ratio < ratio * (1 - 1e-12)).sum())
    print("FX_ENVELOPE widened high/low on", widened, "of", 2 * len(rows), "TSTUS high/low values")
    # exchange listings are not present on the 7-day labels of BTCUSD; nothing carried
    weekend = idx[idx.dayofweek >= 5]
    assert len(weekend) > 50 and not raw.present.loc[weekend, "TSTUS"].any()
    assert raw.present.loc[weekend, "BTCUSD"].all()
    pd.testing.assert_frame_equal(p.signals, RawOwnBars({"fast": 3, "slow": 8}).generate_signals(p.md),
                                  check_exact=True)


@pytest.mark.integration
def test_rules_v8_gross_signal_basis_reaches_the_raw_panels(w8, monkeypatch):
    from lmf_quant.backtest.runner import BacktestRunner
    from lmf_quant.strategies import registry

    monkeypatch.setitem(registry._REGISTRY, RAW_CODE, RawOwnBars)
    runner = BacktestRunner(w8.s, w8.data)
    p = runner.prepare(v8_cfg(["PRIM4"], strategy=RAW_CODE, parameters={"fast": 3, "slow": 8}), False, [])
    assert type(p.md) is RawMarketData and "PRIM4" in runner._br_signal
    sig, raw = runner._br_signal["PRIM4"], p.md.raw
    own = raw.present["PRIM4"].to_numpy()
    for fld in FIELDS:
        np.testing.assert_array_equal(raw.field(fld)["PRIM4"].to_numpy()[own], sig[fld].to_numpy(dtype="float64"))
    net = p.adjusted["PRIM4"]["close"].to_numpy(dtype="float64")
    assert (raw.close["PRIM4"].to_numpy()[own] != net).any()          # the GROSS basis, not the accounting net
    pd.testing.assert_frame_equal(p.md.bars["PRIM4"], sig.reindex(p.full_index).ffill(), check_exact=True)


@SR
def test_close_only_unknown_volume_reaches_the_panels_as_nan_and_volume_indicators_restart():
    """M2 fixed: RawMarketData.attach(volume_unknown=...) (the runner passes the data layer's not-recorded volume: the 0
    served on a close-only stretch, a backfilled span): the volume is NaN there, so the volume indicators treat those
    bars as missing bars and restart after them, like ATR (O/H/L NaN); a 0 outside them stays a real zero."""
    idx = pd.date_range("2022-01-03", periods=30, freq="B", tz="UTC")
    rng = np.random.default_rng(4)
    c = 20 * np.exp(np.cumsum(rng.normal(0, 0.02, 30)))
    f = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": rng.uniform(1e4, 2e4, 30)},
                     index=idx)
    co = idx[10:20]
    f.loc[co, ["open", "high", "low"]] = np.nan                  # what calendars.py does on a close-only stretch
    f.loc[co, "volume"] = 0.0                                    # ... served as 0, marked not recorded
    f.iloc[25, f.columns.get_loc("volume")] = 0.0               # a genuine zero outside the stretch
    md = RawMarketData.attach(MarketData({"X": f}, 252.0), {"X": f}, volume_unknown={"X": co})
    assert md.raw.volume.loc[co, "X"].isna().all() and md.raw.present.loc[co, "X"].all()
    assert md.raw.volume["X"].iloc[25] == 0.0
    vsma = compute("VOLUME_SMA", md.raw, {"period": 5})["value"]["X"]
    assert vsma.loc[co].isna().all() and vsma.iloc[20:24].isna().all() and vsma.iloc[24] == pytest.approx(
        f["volume"].iloc[20:25].mean(), rel=1e-12)              # restarted: first value 4 bars after the stretch
    obv = compute("OBV", md.raw)["value"]["X"]
    assert obv.loc[co].isna().all() and obv.iloc[20] == 0.0      # re-anchored at 0 after the stretch
    rvol = compute("RELATIVE_VOLUME", md.raw, {"period": 5})["value"]["X"]
    assert rvol.iloc[20:25].isna().all() and rvol.iloc[25] == 0.0
    atr = compute("ATR", md.raw, {"period": 3})["value"]["X"]
    assert atr.loc[co].isna().all()
