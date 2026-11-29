from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.core.enums import Frequency, PriceAdjustment
from lmf_quant.core.errors import DataUnavailableError, ValidationError
from lmf_quant.data.adjustments import (
    apply_price_adjustment,
    provider_adjustment_deviation,
    split_adjust,
    total_return_factor,
)
from lmf_quant.data.normalization import normalize_bars
from lmf_quant.data.providers.csv_provider import parse_csv
from lmf_quant.data.providers.yahoo import YahooFinanceProvider
from lmf_quant.data.quality import build_quality_report
from lmf_quant.data.resample import resample_bars
from lmf_quant.data.schema import BAR_COLUMNS


def make_bars(closes, start="2024-01-01", freq="B", dividends=None, splits=None):
    idx = pd.date_range(start, periods=len(closes), freq=freq, tz="UTC", name="ts")
    c = np.asarray(closes, dtype=float)
    df = pd.DataFrame(
        {"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "adj_close": np.nan,
         "volume": 1000.0, "dividends": 0.0, "split_ratio": 1.0},
        index=idx,
    )
    for i, d in (dividends or {}).items():
        df.iloc[i, df.columns.get_loc("dividends")] = d
    for i, s in (splits or {}).items():
        df.iloc[i, df.columns.get_loc("split_ratio")] = s
    return df


# --- normalization ---------------------------------------------------------------------------

def test_normalize_sorts_dedups_and_drops_empty():
    df = make_bars([10, 11, 12, 13])
    shuffled = pd.concat([df.iloc[[2, 0, 1]], df.iloc[[1]].assign(close=99.0), df.iloc[[3]]])
    shuffled.iloc[-1, :4] = np.nan  # last row has no prices at all
    out, rep = normalize_bars(shuffled)
    assert rep.was_unsorted and rep.duplicates_removed == 1 and rep.empty_rows_removed == 1
    assert out.index.is_monotonic_increasing and out.index.is_unique
    assert out["close"].tolist() == [10, 99, 12]  # duplicate keeps last
    assert str(out.index.tz) == "UTC"


# --- adjustments -----------------------------------------------------------------------------

def test_total_return_factor_hand_computed():
    # closes 100, 102, 99, 100; dividend 2.0 on bar 2 (ex-date close 99)
    # factor before ex-date = 99 / (99 + 2) ; on/after ex-date = 1
    bars = make_bars([100, 102, 99, 100], dividends={2: 2.0})
    factor, warns = total_return_factor(bars["close"], bars["dividends"])
    f = 99 / 101
    assert factor.tolist() == pytest.approx([f, f, 1.0, 1.0])
    assert warns == []
    adj = apply_price_adjustment(bars, PriceAdjustment.TOTAL_RETURN).bars["close"]
    # adjusted return on ex-date equals (C + D) / C_prev - 1 = (99 + 2)/102 - 1
    assert adj.iloc[2] / adj.iloc[1] - 1 == pytest.approx((99 + 2) / 102 - 1)


def test_total_return_factor_compounds_multiple_dividends():
    bars = make_bars([50, 50, 49, 49, 48], dividends={2: 1.0, 4: 1.0})
    factor, _ = total_return_factor(bars["close"], bars["dividends"])
    r1, r2 = 49 / 50, 48 / 49
    assert factor.tolist() == pytest.approx([r1 * r2, r1 * r2, r2, r2, 1.0])


def test_dividend_on_first_bar_does_not_affect_returns():
    # a holder from bar 0 bought on the ex-date and is not entitled to the dividend
    bars = make_bars([100, 101], dividends={0: 1.0})
    factor, warns = total_return_factor(bars["close"], bars["dividends"])
    assert factor.tolist() == [1.0, 1.0] and warns == []


def test_dividend_with_missing_close_is_reported():
    bars = make_bars([100, 101, 102], dividends={1: 1.0})
    bars.iloc[1, bars.columns.get_loc("close")] = np.nan
    _, warns = total_return_factor(bars["close"], bars["dividends"])
    assert "ignored" in warns[0]


def test_split_only_mode_warns_and_keeps_prices():
    bars = make_bars([100, 102, 99], dividends={2: 2.0})
    res = apply_price_adjustment(bars, PriceAdjustment.SPLIT_ONLY)
    assert res.bars["close"].tolist() == [100, 102, 99]
    assert any("NOT included" in w for w in res.warnings)


def test_split_adjust():
    # 2-for-1 split on bar 2: prices before are halved, volume doubled
    bars = make_bars([100, 100, 50, 51], splits={2: 2.0})
    out = split_adjust(bars)
    assert out["close"].tolist() == pytest.approx([50, 50, 50, 51])
    assert out["volume"].tolist() == pytest.approx([2000, 2000, 1000, 1000])


def test_provider_adjustment_deviation_zero_when_consistent():
    bars = make_bars([100, 102, 99, 100], dividends={2: 2.0})
    factor, _ = total_return_factor(bars["close"], bars["dividends"])
    bars["adj_close"] = bars["close"] * factor * 0.5  # any constant scale is fine
    assert provider_adjustment_deviation(bars, factor) == pytest.approx(0.0, abs=1e-12)


# --- resample --------------------------------------------------------------------------------

def test_resample_weekly_uses_last_session_timestamp():
    # Mon 2024-01-01 .. Fri 2024-01-12 (10 business days)
    bars = make_bars(list(range(1, 11)), dividends={3: 0.5})
    w = resample_bars(bars, Frequency.W1)
    assert [d.date() for d in w.index] == [date(2024, 1, 5), date(2024, 1, 12)]
    assert w["open"].tolist() == [1, 6] and w["close"].tolist() == [5, 10]
    assert w["high"].iloc[0] == pytest.approx(5 * 1.01)
    assert w["volume"].tolist() == [5000, 5000]
    assert w["dividends"].tolist() == [0.5, 0.0]


def test_resample_monthly_partial_last_month():
    bars = make_bars([1.0] * 25, start="2024-01-25")
    m = resample_bars(bars, Frequency.MO1)
    assert m.index[0].date() == date(2024, 1, 31)
    assert m.index[-1] == bars.index[-1]  # never later than the last observation


# --- quality ---------------------------------------------------------------------------------

def test_quality_detects_b3_missing_session_and_problems():
    # B3 sessions 2024-11-11 .. 2024-11-22; 15/11 and 20/11 are holidays -> 8 sessions
    idx = pd.DatetimeIndex(
        ["2024-11-11", "2024-11-12", "2024-11-13", "2024-11-14", "2024-11-18",
         "2024-11-19", "2024-11-21"], tz="UTC", name="ts")  # 22/11 missing
    closes = [10, 10.1, 0.0, 10.2, 10.3, 20.0, 10.4]
    bars = pd.DataFrame({"open": closes, "high": closes, "low": closes, "close": closes,
                         "adj_close": np.nan, "volume": 1.0, "dividends": 0.0, "split_ratio": 1.0},
                        index=idx)
    bars.loc[idx[1], "high"] = 9.0  # high below close -> inconsistent
    rep = build_quality_report(bars, Frequency.D1, "BVMF", start="2024-11-11", end="2024-11-22")
    assert rep.expected_observations == 8
    assert rep.missing_sessions == 1 and rep.missing_sessions_sample == ["2024-11-22"]
    assert rep.non_positive_prices == 1
    assert rep.ohlc_inconsistent == 1
    assert rep.completeness == pytest.approx(7 / 8)
    # 10.3 -> 20.0 -> 10.4 is a spike reversed next bar: a probable bad tick
    assert [t["ts"][:10] for t in rep.bad_ticks] == ["2024-11-19"]
    # 3 hard-error rows out of 7 (zero price, inconsistent OHLC, bad tick)
    assert rep.score == pytest.approx(round(100 * 7 / 8 * (1 - 3 / 7), 2))


def test_quality_flags_extreme_jump():
    rng = np.random.default_rng(1)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 200)))
    closes[150:] *= 1.6  # +60% jump that is not a split
    rep = build_quality_report(make_bars(closes), Frequency.D1, None)
    assert len(rep.outliers) == 1
    assert rep.outliers[0]["log_return"] == pytest.approx(np.log(1.6), abs=0.05)


# --- CSV -------------------------------------------------------------------------------------

def test_parse_csv_standard_format():
    text = "Date,Open,High,Low,Close,Volume\n2024-01-02,10,11,9,10.5,100\nbad,1,1,1,1,1\n2024-01-03,10.5,11,10,,50\n"
    res = parse_csv(text, timezone="America/Sao_Paulo")
    assert len(res.bars) == 1
    assert res.bars.index[0] == pd.Timestamp("2024-01-02", tz="UTC")
    assert list(res.bars.columns) == BAR_COLUMNS
    assert [r["reason"] for r in res.rejected_rows] == ["invalid date", "missing close"]
    assert any("adjusted close" in w for w in res.warnings)


def test_parse_csv_missing_columns():
    with pytest.raises(ValidationError):
        parse_csv("Date,Close\n2024-01-02,10\n")


def test_parse_csv_brazilian_decimal():
    text = "Date;Open;High;Low;Close;Volume\n2024-01-02;10,5;11;9;10,25;100\n"
    res = parse_csv(text, decimal=",")
    assert res.bars["close"].iloc[0] == 10.25


# --- provider capabilities -------------------------------------------------------------------

def test_yahoo_rejects_old_intraday_with_suggestion():
    yp = YahooFinanceProvider()
    with pytest.raises(DataUnavailableError) as ei:
        yp.check_availability(Frequency.M1, date(2019, 1, 1), date(2019, 2, 1), today=date(2026, 9, 22))
    assert "1d" in ei.value.suggestion


def test_yahoo_derived_frequencies():
    yp = YahooFinanceProvider()
    assert yp.check_availability(Frequency.W1, date(2010, 1, 1), date(2020, 1, 1)) == Frequency.D1
    assert yp.check_availability(Frequency.H4, date(2026, 9, 1), date(2026, 9, 20),
                                 today=date(2026, 9, 22)) == Frequency.H1


def test_yahoo_to_canonical_daily():
    idx = pd.DatetimeIndex(["2024-08-21", "2024-08-22"]).tz_localize("America/Sao_Paulo")
    raw = pd.DataFrame({"Open": [1.0, 2.0], "High": [1.0, 2.0], "Low": [1.0, 2.0], "Close": [1.0, 2.0],
                        "Adj Close": [0.9, 2.0], "Volume": [10, 20], "Dividends": [0.0, 1.05],
                        "Stock Splits": [0.0, 0.0]}, index=idx)
    df = YahooFinanceProvider._to_canonical(raw, Frequency.D1)
    assert df.index[0] == pd.Timestamp("2024-08-21", tz="UTC")
    assert df["split_ratio"].tolist() == [1.0, 1.0]
    assert df["dividends"].tolist() == [0.0, 1.05]


def test_normalize_drops_bar_without_close():
    # provider row for a session not consolidated yet: open/high/low present, close missing
    df = make_bars([10, 11, 12])
    df.iloc[2, df.columns.get_loc("close")] = np.nan
    out, rep = normalize_bars(df)
    assert len(out) == 2 and out["close"].notna().all()
    assert rep.incomplete_timestamps == [df.index[2].isoformat()]


def test_yahoo_classifies_b3_etfs_by_official_name():
    from lmf_quant.core.enums import AssetClass
    from lmf_quant.data.providers.yahoo import classify
    assert classify("EQUITY", "ISHARES IBOVESPA CLASSE DE ÍNDICE - RESPONSABILIDADE LIMITADA") == AssetClass.ETF
    assert classify("EQUITY", "IT NOW ID ETF IMA-B FUNDO DE ÍNDICE") == AssetClass.ETF
    assert classify("EQUITY", "Petróleo Brasileiro S.A. - Petrobras") == AssetClass.EQUITY
    assert classify("ETF", "SPDR S&P 500") == AssetClass.ETF


def test_quality_detects_bad_tick_and_stale_prices():
    closes = [100.0] * 30 + [133.3, 100.0] + [100.0] * 8 + list(np.linspace(100, 110, 60))
    rep = build_quality_report(make_bars(closes), Frequency.D1, None)
    assert len(rep.bad_ticks) == 1 and rep.bad_ticks[0]["log_return"] == pytest.approx(np.log(1.333))
    assert any("bad tick" in a for a in rep.alerts)
    # 29 repeats in the flat start, 8 after the spike, +1 where the ramp starts at 100 again
    assert rep.stale_share == pytest.approx(38 / 99)
    assert any("repeat the previous close" in a for a in rep.alerts)


def test_quality_genuine_crash_is_not_a_bad_tick():
    rng = np.random.default_rng(3)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 100)))
    closes[50:] *= 0.7  # -30% and it stays down: a real move, not reversed
    rep = build_quality_report(make_bars(closes), Frequency.D1, None)
    assert rep.bad_ticks == [] and len(rep.outliers) == 1


def test_quality_crisis_regime_reversal_is_not_a_bad_tick():
    # high-volatility regime (5% daily) then -15% / +14%: large but consistent with local vol
    rng = np.random.default_rng(7)
    calm = rng.normal(0, 0.01, 60)
    crisis = rng.normal(0, 0.05, 25)
    lr = np.r_[calm, crisis, [np.log(0.85), np.log(1.14)], rng.normal(0, 0.03, 10)]
    rep = build_quality_report(make_bars(100 * np.exp(np.cumsum(lr))), Frequency.D1, None)
    assert rep.bad_ticks == []
