import numpy as np
import pandas as pd
import pytest

from lmf_quant.core.errors import ValidationError
from lmf_quant.strategies.base import MarketData
from lmf_quant.strategies.registry import all_strategies, build_strategy


def _facts(ebit: float, avail: str) -> pd.DataFrame:
    """SEC-like facts of one fiscal year (FY2019, available ``avail``): ROIC = ebit x 0.8 / 800."""
    from datetime import date

    from lmf_quant.fundamentals.pit import FACT_COLUMNS

    d, a = date(2019, 12, 31), date.fromisoformat(avail)
    rows = []
    for tag, v, flow in (("OperatingIncomeLoss", ebit, True), ("IncomeTaxExpenseBenefit", 50.0, True),
                         ("IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                          250.0, True), ("StockholdersEquity", 700.0, False), ("LongTermDebt", 200.0, False),
                         ("CashAndCashEquivalentsAtCarryingValue", 100.0, False)):
        rows.append({"statement": "us-gaap", "scope": "con", "account_code": tag, "account_name": tag,
                     "period_start": date(2019, 1, 1) if flow else None, "period_end": d, "comparative": False,
                     "value": v, "currency": "USD", "report_date": d, "filing_date": a, "availability_date": a,
                     "regulator": "SEC", "form_type": "10-K", "document_id": f"acc-{ebit}", "version": 1,
                     "accepted_at": None, "filing_id": int(ebit)})
    return pd.DataFrame(rows, columns=FACT_COLUMNS)


def with_fundamentals(data: MarketData) -> MarketData:
    """AAA: ROIC 30%, BBB: 5%, both available from 2020-03-02 (inside the sample)."""
    from lmf_quant.fundamentals.view import FundamentalsView

    view = FundamentalsView({"AAA": {"company_id": 1}, "BBB": {"company_id": 2}},
                            {1: _facts(300.0, "2020-03-02"), 2: _facts(50.0, "2020-03-02")}, {},
                            max_as_of=data.index[-1].date())
    return MarketData(data.bars, data.periods_per_year, data.risk_free, view)


def market(n=300, seed=7, symbols=("AAA", "BBB")):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n, tz="UTC", name="ts")
    bars = {}
    for i, s in enumerate(symbols):
        c = 100 * np.exp(np.cumsum(rng.normal(0.0003 * (i + 1), 0.015, n)))
        bars[s] = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0,
                                "dividends": 0.0, "split_ratio": 1.0}, index=idx)
    return MarketData(bars)


def test_registry_discovers_mvp_strategies():
    codes = {s.code for s in all_strategies()}
    assert {"BUY_AND_HOLD", "SMA_CROSSOVER"} <= codes


# the coded strategies (default parameters, forward-filled MarketData); RULE_BUILDER has no default tree and reads raw
# panels: its truncation and shape tests are in test_rule_builder.py (B4.1.3a)
CODED = [c for c in all_strategies() if c.code != "RULE_BUILDER"]


@pytest.mark.parametrize("cls", CODED, ids=lambda c: c.code)
def test_no_lookahead_truncation_invariance(cls):
    """Signal at t computed with data up to t must equal the full-sample signal at t."""
    data = market()
    if cls.uses_fundamentals:
        data = with_fundamentals(data)
    strat = cls()
    full = strat.generate_signals(data)
    for t in data.index[[5, 60, 150, 299]]:
        partial = strat.generate_signals(data.truncate(t))
        pd.testing.assert_series_equal(partial.loc[t], full.loc[t], check_names=False)


@pytest.mark.parametrize("cls", CODED, ids=lambda c: c.code)
def test_signals_shape_and_range(cls):
    data = market()
    if cls.uses_fundamentals:
        data = with_fundamentals(data)
    sig = cls().generate_signals(data)
    assert sig.index.equals(data.index) and list(sig.columns) == data.symbols
    assert sig.notna().all().all()
    assert ((sig >= -1) & (sig <= 1)).all().all()


@pytest.mark.parametrize("cls", all_strategies(), ids=lambda c: c.code)
def test_param_schema_is_json_schema(cls):
    d = cls.describe()
    assert d["param_schema"]["type"] == "object" and len(d["source_hash"]) == 64


def test_sma_crossover_known_values():
    # rising then falling prices: fast(2) vs slow(3)
    c = [1, 2, 3, 4, 5, 4, 3, 2, 1]
    idx = pd.bdate_range("2021-01-01", periods=len(c), tz="UTC")
    data = MarketData({"X": pd.DataFrame({"close": c}, index=idx, dtype=float)})
    sig = build_strategy("SMA_CROSSOVER", {"fast_period": 2, "slow_period": 3}).generate_signals(data)["X"]
    # t=2: fast=2.5 slow=2 -> 1 ; t=5: fast=4.5 slow=4.33 -> 1 ; t=6: fast=3.5 slow=4 -> 0
    assert sig.tolist() == [0, 0, 1, 1, 1, 1, 0, 0, 0]


def test_sma_crossover_short_mode():
    c = [5, 4, 3, 2, 1]
    idx = pd.bdate_range("2021-01-01", periods=len(c), tz="UTC")
    data = MarketData({"X": pd.DataFrame({"close": c}, index=idx, dtype=float)})
    sig = build_strategy("SMA_CROSSOVER", {"fast_period": 2, "slow_period": 3,
                                           "allow_short": True}).generate_signals(data)["X"]
    assert sig.tolist() == [0, 0, -1, -1, -1]


def test_invalid_params_rejected():
    with pytest.raises(ValidationError):
        build_strategy("SMA_CROSSOVER", {"fast_period": 50, "slow_period": 20})
    with pytest.raises(ValidationError):
        build_strategy("SMA_CROSSOVER", {"unknown": 1})
    with pytest.raises(ValidationError):
        build_strategy("NOPE", {})


def test_default_positions_equal_weight():
    sig = pd.DataFrame({"A": [1.0, 0.0], "B": [1.0, -1.0]})
    pos = build_strategy("BUY_AND_HOLD", {}).generate_positions(sig)
    assert pos.to_numpy().tolist() == [[0.5, 0.5], [0.0, -0.5]]


def test_truncation_check_catches_a_cheating_strategy():
    """Meta-test: the look-ahead check must fail for a strategy that peeks at tomorrow."""
    from lmf_quant.strategies.base import Strategy

    class Cheater(Strategy):
        code, name, version = "CHEAT", "Cheater", "0"

        def generate_signals(self, data):
            tomorrow_up = data.close.shift(-1) > data.close
            return tomorrow_up.astype(float)

    data = market()
    full = Cheater().generate_signals(data)
    mismatches = sum(
        not Cheater().generate_signals(data.truncate(t)).loc[t].equals(full.loc[t])
        for t in data.index[10:60]
    )
    assert mismatches > 0


def test_fundamental_filter_selects_only_after_availability():
    data = with_fundamentals(market())
    sig = build_strategy("FUNDAMENTAL_FILTER", {"metric": "roic", "threshold": 0.15}).generate_signals(data)
    assert (sig.loc[:"2020-03-01", "AAA"] == 0).all()                 # nothing known before 2020-03-02
    assert sig.loc["2020-03-02", "AAA"] == 1.0 and (sig["BBB"] == 0).all()
    w = build_strategy("FUNDAMENTAL_FILTER", {}).generate_positions(sig)
    assert w.loc["2020-03-02", "AAA"] == 1.0                          # all the capital in the selected asset
