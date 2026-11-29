"""End-to-end look-ahead audit through the real runner (data layer, price adjustment,
strategies, allocators, engine).

Two universes share the same prices up to CUT. After CUT the "perturbed" universe has
different prices, an extra dividend and a 2:1 split. Because the provider back-adjusts
history for splits (as Yahoo does) and our total-return adjustment scales past prices by
future dividends, the PAST PRICE LEVELS of the perturbed universe differ by a constant
factor. A causal backtest must produce the same equity on every bar before CUT, for every
strategy and every allocator: no information from the future (prices, dividends, splits) may
leak into earlier decisions, fills or valuations.

Fundamentals (phase C): every listing has an issuer whose SEC 10-Ks give ROIC 30% (so the FUNDAMENTAL_FILTER
strategy is invested and the audit is not trivial). ``test_future_filings_do_not_change_the_past`` adds the
cross-domain case: two issuers identical up to CUT, one with an amended 10-K/A accepted AFTER CUT.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.data.providers.base import DataProvider, ProviderCapabilities
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.schema import BAR_COLUMNS
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import Asset, Security
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.fundamentals.sec import SECEdgarProvider
from lmf_quant.services import fundamentals as fsvc
from lmf_quant.strategies.registry import all_strategies
from tests import rules_trees as rt

pytestmark = pytest.mark.integration
CUT = pd.Timestamp("2022-06-01", tz="UTC")
DAYS = pd.bdate_range("2019-01-01", "2023-12-29", tz="UTC", name="ts")


def path(symbol: str) -> pd.DataFrame:
    base, perturbed = symbol.split("_")[0], symbol.endswith("_P")
    rng = np.random.default_rng(int(base[1:]))
    close = 40 * np.exp(np.cumsum(rng.normal(0.0003, 0.018, len(DAYS))))
    opn = close * np.exp(rng.normal(0, 0.004, len(DAYS)))
    div = np.zeros(len(DAYS))
    div[[200, 450, 700]] = close[[200, 450, 700]] * 0.03          # dividends before CUT (shared)
    split = np.ones(len(DAYS))
    volume = np.full(len(DAYS), 1e5)
    if perturbed:
        after = DAYS >= CUT
        k = np.exp(np.cumsum(np.random.default_rng(99 + int(base[1:])).normal(0, 0.03, after.sum())))
        close[after] *= k
        opn[after] *= k
        e = np.flatnonzero(after)[40]
        div[e] = close[e] * 0.08                                     # future dividend
        s = np.flatnonzero(after)[90]
        split[s] = 2.0                                              # future 2:1 split, back-adjusted
        close[:s] /= 2.0
        opn[:s] /= 2.0
        div[:s] /= 2.0
        volume[:s] *= 2.0
    if symbol.endswith("_D"):   # delisted at the end of January 2022
        keep = DAYS <= pd.Timestamp("2022-01-31", tz="UTC")
        opn, close, div, split, volume = opn[keep], close[keep], div[keep], split[keep], volume[keep]
    days = DAYS[: len(close)]
    df = pd.DataFrame({"open": opn, "high": np.maximum(opn, close) * 1.01, "low": np.minimum(opn, close) * 0.99,
                       "close": close, "adj_close": np.nan, "volume": volume, "dividends": div, "split_ratio": split},
                      index=days)
    return df[BAR_COLUMNS]


class Synth(DataProvider):
    code, name = "synth", "Synthetic"

    @property
    def capabilities(self):
        return ProviderCapabilities(native_frequencies={Frequency.D1: None}, supplies_corporate_actions=True)

    def fetch_bars(self, provider_symbol, frequency, start, end):
        b = path(provider_symbol)
        return b[(b.index >= pd.Timestamp(start, tz="UTC")) & (b.index <= pd.Timestamp(end, tz="UTC"))]


@pytest.fixture(scope="module")
def runner_env(db_engine):
    from sqlalchemy.orm import Session

    conn = db_engine.connect()
    trans = conn.begin()
    s = Session(bind=conn, join_transaction_mode="create_savepoint", expire_on_commit=False)
    prov = ProviderRow(code="synth", name="Synth")
    s.add(prov)
    s.flush()
    for i in (1, 2, 3):
        for suffix in ("", "_P"):
            s.add(Asset(symbol=f"U{i}{suffix.replace('_', 'X')}", asset_class=AssetClass.EQUITY.value, currency="BRL",
                        exchange="BVMF", provider_id=prov.id, provider_symbol=f"S{i}{suffix}"))
    s.add(Asset(symbol="U1D", asset_class=AssetClass.EQUITY.value, currency="BRL", exchange="BVMF",
                provider_id=prov.id, provider_symbol="S1_D", delisted_at=date(2022, 1, 31), is_active=False))
    for sym in ("F1", "F2"):          # same prices, different issuers (future-filing audit)
        s.add(Asset(symbol=sym, asset_class=AssetClass.EQUITY.value, currency="BRL", exchange="BVMF",
                    provider_id=prov.id, provider_symbol="S1"))
    s.flush()
    _issuers(s)
    svc = MarketDataService(s, ProviderRegistry([Synth()]), today=date(2024, 6, 1))
    yield BacktestRunner(s, svc)
    s.close()
    trans.rollback()
    conn.close()


def _issuers(s):
    """SEC issuers with ROIC 30% every year (10-Ks accepted 10:00 ET in February); F2's issuer also files a FY2021
    10-K/A with ROIC 5%, accepted 2022-08-01 - after CUT."""
    from tests.fundamentals_world import sec_filer

    sec = SECEdgarProvider(user_agent="lmf-quant test@example.org")
    good = dict(ebit=300.0, tax=50.0, pretax=250.0, equity=700.0, debt=200.0, cash=100.0)
    years = [dict(fy=y, accepted=f"{y + 1}-02-20T15:00:00.000Z", **good) for y in (2019, 2020, 2021, 2022)]
    late = dict(fy=2021, accepted="2022-08-01T14:00:00.000Z", accn="0000000905-22-000099", form="10-K/A",
                **{**good, "ebit": 50.0})
    links = {901: ["U1", "U1XP"], 902: ["U2", "U2XP"], 903: ["U3", "U3XP"], 904: ["F1"], 905: ["F2"]}
    for cik, symbols in links.items():
        raw = sec_filer(str(cik), f"000000{cik}", f"ISSUER {cik}", years + ([late] if cik == 905 else []))
        cid = fsvc.ingest_sec_company(s, sec, raw=raw)["company_id"]
        for sym in symbols:
            a = s.query(Asset).filter(Asset.symbol == sym).one()
            sec_row = Security(name=sym)
            s.add(sec_row)
            s.flush()
            a.security_id = sec_row.id
            fsvc.link_security(s, sec_row.id, cid, "test issuer")
    s.flush()


# B4.1.3a: a tree that trades (SMA cross with an RSI filter, capacity 2, volatility sizing, weekly rebalance)
RULE_TREE = rt.tree(rt.all_of(rt.cmp(rt.ind("SMA", period=10), "crosses_above", rt.ind("SMA", period=40)),
                              rt.cmp(rt.ind("RSI", period=14), "<", rt.const(80))),
                    rt.cmp(rt.ind("SMA", period=10), "crosses_below", rt.ind("SMA", period=40)),
                    sizing=rt.volatility_scaled(0.2, rt.ind("VOLATILITY", period=20, returns="simple", ddof=1,
                                                            periods_per_year=None), 0.6, max_positions=2),
                    rebalance="W")

ALLOCATORS = [None, {"method": "equal_weight", "rebalance": "M"},
              {"method": "inverse_vol", "rebalance": "M", "lookback": 63},
              {"method": "risk_parity", "rebalance": "M", "lookback": 63},
              {"method": "momentum", "rebalance": "M", "lookback": 63},
              {"method": "vol_target", "rebalance": "W", "lookback": 63, "target_vol": 0.1},
              {"method": "min_variance", "rebalance": "M", "lookback": 63,
               "constraints": {"max_weight": 0.6, "max_turnover": 0.5}},
              {"method": "max_sharpe", "rebalance": "M", "lookback": 63, "covariance": {"method": "ledoit_wolf"}},
              {"method": "max_diversification", "rebalance": "M", "lookback": 63,
               "covariance": {"method": "ewma", "halflife": 21}},
              {"method": "hrp", "rebalance": "M", "lookback": 63}]


@pytest.mark.parametrize("strategy", [s.code for s in all_strategies()])
@pytest.mark.parametrize("portfolio", ALLOCATORS, ids=lambda p: p["method"] if p else "strategy")
@pytest.mark.parametrize("execution", ["next_open", "next_close"])
def test_future_prices_dividends_and_splits_do_not_change_the_past(runner_env, strategy, portfolio, execution):
    # B4.1.3a: RULE_BUILDER runs a rule tree (no default parameters) and refuses an allocator (it sizes its own positions)
    if strategy == "RULE_BUILDER" and portfolio is not None:
        pytest.skip("RULE_BUILDER refuses a portfolio allocator by design (BacktestConfig validation)")
    params = RULE_TREE if strategy == "RULE_BUILDER" else {}

    def run(assets):
        cfg = BacktestConfig(assets=assets, strategy=strategy, start_date=date(2020, 1, 2), end_date=date(2023, 12, 29),
                             initial_capital=100_000, commission=0.0005, slippage=0.0005, fixed_fee=1.0,
                             risk_free=0.0, fractional_shares=True, execution=execution,
                             portfolio=portfolio, parameters=params)
        return runner_env.run(cfg, persist=False).engine.timeseries["equity"]

    a = run(["U1", "U2", "U3"])
    b = run(["U1XP", "U2XP", "U3XP"])
    past = a.index < CUT
    assert past.sum() > 500
    assert np.allclose(a[past].to_numpy(), b[past].to_numpy(), rtol=1e-10, atol=1e-8), \
        f"first difference at {a.index[past][~np.isclose(a[past], b[past], rtol=1e-10)][0]}"
    assert not np.allclose(a[~past].to_numpy(), b[~past].to_numpy())   # the future really differs


@pytest.mark.parametrize("strategy", ["SMA_CROSSOVER", "BUY_AND_HOLD", "MOMENTUM"])
def test_integer_shares_are_causal(runner_env, strategy):
    """AUDIT B3 (fixed): whole shares are rounded in shares as traded, not in adjusted units."""
    def run(assets):
        cfg = BacktestConfig(assets=assets, strategy=strategy, start_date=date(2020, 1, 2),
                             end_date=date(2023, 12, 29), initial_capital=100_000, commission=0.0005,
                             slippage=0.0005, risk_free=0.0, fractional_shares=False)
        return runner_env.run(cfg, persist=False).engine

    ea, eb = run(["U1", "U2", "U3"]), run(["U1XP", "U2XP", "U3XP"])
    a, b = ea.timeseries["equity"], eb.timeseries["equity"]
    past = a.index < CUT
    assert np.allclose(a[past].to_numpy(), b[past].to_numpy(), rtol=1e-10)
    # quantities are whole shares as traded on the fill day: same orders in both universes
    oa = ea.orders[ea.orders["exec_ts"] < CUT]
    ob = eb.orders[eb.orders["exec_ts"] < CUT]
    assert len(oa) == len(ob) and np.allclose(oa["quantity"] * oa["fill_price"], ob["quantity"] * ob["fill_price"])


@pytest.mark.parametrize("value", ["last_price", "zero"])
def test_delisted_position_is_converted_to_cash(runner_env, value):
    cfg = BacktestConfig(assets=["U1D", "U2"], strategy="BUY_AND_HOLD", start_date=date(2020, 1, 2),
                         end_date=date(2023, 12, 29), initial_capital=100_000, commission=0.0, slippage=0.0,
                         risk_free=0.0, fractional_shares=False, delisting_value=value)
    out = runner_env.run(cfg, persist=False)
    eng = out.engine
    last = pd.Timestamp("2022-01-31", tz="UTC")
    held = eng.quantities["U1D"].loc[:last].iloc[-2]
    assert held > 0 and (eng.quantities["U1D"].loc[last:] == 0).all()
    red = eng.events[eng.events["type"] == "redemption"].iloc[0]
    assert red["ts"] == last and red["symbol"] == "U1D"
    px = path("S1_D")["close"].iloc[-1]
    assert red["amount"] == pytest.approx(0.0 if value == "zero" else held * px)
    eq = eng.timeseries["equity"]
    prev = eq.index[eq.index.get_loc(last) - 1]
    if value == "zero":   # the whole position is lost on the delisting bar
        drop = eq[prev] - eq[last]
        u2 = eng.quantities["U2"].loc[last] * (path("S2")["close"].loc[last] - path("S2")["close"].loc[prev])
        assert drop == pytest.approx(held * path("S1_D")["close"].loc[prev] - u2, rel=1e-9)
    assert (eng.orders["symbol"].eq("U1D") & (eng.orders["exec_ts"] > last)).sum() == 0
    assert any(w["code"] == "delisted" for w in out.warnings)
    assert out.backtest.data_snapshot["redemptions"]["U1D"]["value"] == value


@pytest.mark.parametrize("method", ["min_variance", "max_sharpe", "max_diversification", "hrp"])
def test_optimizer_decisions_are_recorded(runner_env, method):
    """Every rebalance of an optimizer is recorded (status, covariance, weights) and the
    budgets the engine received are the recorded weights."""
    portfolio = {"method": method, "rebalance": "M", "lookback": 63}
    if method == "min_variance":
        portfolio["constraints"] = {"max_weight": 0.5, "groups": [{"name": "g", "assets": ["U1", "U2"], "max": 0.6}]}
    cfg = BacktestConfig(assets=["U1", "U2", "U3"], strategy="BUY_AND_HOLD", start_date=date(2020, 1, 2),
                         end_date=date(2021, 12, 30), initial_capital=100_000, commission=0.0005,
                         slippage=0.0005, risk_free=0.02, fractional_shares=True, portfolio=portfolio)
    out = runner_env.run(cfg, persist=True)            # JSONB-safe record
    snap = out.backtest.data_snapshot
    info = snap["portfolio_optimizer"]
    assert snap["portfolio"]["covariance"]["method"] == "sample"          # resolved default, recorded
    assert info["rebalances_total"] == len(info["rebalances"]) > 20
    solved = [d for d in info["rebalances"] if "weights" in d]
    assert solved and all(d["covariance"]["observations"] == 63 for d in solved)
    for d in solved:
        w = d["weights"]
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-8)
        if method == "min_variance":
            assert max(w.values()) <= 0.5 + 1e-8 and w["U1"] + w["U2"] <= 0.6 + 1e-8
    if method == "max_sharpe":
        assert all("expected_excess_return" in d for d in info["rebalances"])
    failed = [d for d in info["rebalances"] if d.get("action")]
    codes = {w["code"] for w in out.warnings}
    assert ("optimizer_failed" in codes) == bool(failed)


def test_risk_report_is_recorded_with_its_settings(runner_env):
    base = dict(assets=["U1", "U3"], strategy="BUY_AND_HOLD", start_date=date(2020, 1, 2), end_date=date(2021, 12, 30),
                initial_capital=100_000, commission=0.0005, slippage=0.0005, risk_free=0.02, fractional_shares=True,
                portfolio={"method": "equal_weight", "rebalance": "M"})
    plain = runner_env.run(BacktestConfig(**base), persist=False)
    rep = plain.report["risk"]["full"]
    assert rep["settings"]["lookback"] == 252 and rep["settings"]["covariance"]["method"] == "sample"
    assert rep["factors"]["status"] == "not configured"
    assert rep["ex_ante"]["status"] == "ok" and {a["symbol"] for a in rep["ex_ante"]["assets"]} == {"U1", "U3"}
    vol = plain.engine.timeseries["equity"].pct_change().iloc[1:].std(ddof=1) * np.sqrt(252)
    assert sum(c["volatility_contribution"] for c in rep["ex_post"]["contributions"]) == pytest.approx(vol, rel=1e-9)

    cfg = BacktestConfig(**base, risk={"lookback": 126, "confidence": 0.99, "factors": ["U2"],
                                       "covariance": {"method": "ledoit_wolf"}})
    out = runner_env.run(cfg, persist=True)
    rep = out.report["risk"]["full"]
    assert rep["factors"]["status"] == "ok" and rep["factors"]["exposures"][0]["factor"] == "U2"
    assert rep["factors"]["sources"]["U2"]["type"] == "asset"
    assert rep["ex_ante"]["covariance_estimate"]["method"] == "ledoit_wolf"
    assert rep["ex_ante"]["window_bars"] == 126 and rep["ex_ante"]["confidence"] == 0.99
    # the factor's data is part of the dataset; the portfolio itself is unchanged
    assert out.backtest.dataset_hash != plain.backtest.dataset_hash
    assert np.allclose(out.engine.timeseries["equity"], plain.engine.timeseries["equity"])


UNIVERSES = [
    {"type": "static", "rebalance": "M"},
    {"rebalance": "M", "filters": [{"criterion": "adv", "op": ">=", "value": 1e5, "window": 42},
                                   {"criterion": "price", "op": ">=", "value": 5}],
     "ranking": {"criterion": "momentum", "window": 126, "skip": 21, "select": "top", "n": 2}},
    {"rebalance": "W", "filters": [{"criterion": "volatility", "op": "<=", "value": 0.6, "window": 63}],
     "ranking": {"criterion": "momentum", "window": 63, "select": "long_short", "quantiles": 2}},
    {"rebalance": "W", "filters": [{"criterion": "adv", "op": ">=", "value": 4e6, "window": 21},
                                   {"criterion": "price", "op": ">=", "value": 35}]},
]


@pytest.mark.parametrize("universe", UNIVERSES, ids=["static", "top_momentum", "long_short", "adv_price"])
@pytest.mark.parametrize("strategy", ["BUY_AND_HOLD", "SMA_CROSSOVER"])
@pytest.mark.parametrize("execution", ["next_open", "next_close"])
def test_universe_selection_does_not_look_ahead(runner_env, universe, strategy, execution):
    """Membership decided before CUT cannot depend on prices, dividends or splits after CUT."""
    def run(assets):
        cfg = BacktestConfig(assets=assets, strategy=strategy, start_date=date(2020, 1, 2), end_date=date(2023, 12, 29),
                             initial_capital=100_000, commission=0.0005, slippage=0.0005, fixed_fee=1.0,
                             risk_free=0.0, fractional_shares=True, execution=execution, max_leverage=2.0,
                             portfolio={"method": "equal_weight", "rebalance": "M"}, universe=universe)
        return runner_env.run(cfg, persist=False)

    a, b = run(["U1", "U2", "U3"]), run(["U1XP", "U2XP", "U3XP"])
    ea, eb = a.engine.timeseries["equity"], b.engine.timeseries["equity"]
    past = ea.index < CUT
    assert np.allclose(ea[past].to_numpy(), eb[past].to_numpy(), rtol=1e-10, atol=1e-8),         f"first difference at {ea.index[past][~np.isclose(ea[past], eb[past], rtol=1e-10)][0]}"
    sa = [(s["date"], [m[:2] for m in s["members"]]) for s in a.backtest.data_snapshot["universe"]["selections"]]
    sb = [(s["date"], [m[:2] for m in s["members"]]) for s in b.backtest.data_snapshot["universe"]["selections"]]
    before = [x for x in sa if pd.Timestamp(x[0]) < CUT]
    assert before == sb[: len(before)]
    if universe is UNIVERSES[3]:   # these filters really bind before CUT (the test is not vacuous)
        sel = [s for s in a.backtest.data_snapshot["universe"]["selections"] if pd.Timestamp(s["date"]) < CUT]
        assert any(k.startswith("filter") for s in sel for k in s["excluded"])


@pytest.mark.parametrize("universe", UNIVERSES[:2], ids=["static", "top_momentum"])
def test_delisted_candidate_is_selectable_only_while_it_trades(runner_env, universe):
    cfg = BacktestConfig(assets=["U2", "U3", "U1D"], strategy="BUY_AND_HOLD", start_date=date(2020, 1, 2),
                         end_date=date(2023, 12, 29), initial_capital=100_000, commission=0.0005, slippage=0.0005,
                         risk_free=0.0, fractional_shares=True, portfolio={"method": "equal_weight", "rebalance": "M"},
                         universe=universe)
    out = runner_env.run(cfg, persist=False)
    info = out.backtest.data_snapshot["universe"]
    assert "U1D" in info["ever_members"]
    after = [s for s in info["selections"] if pd.Timestamp(s["date"]) > pd.Timestamp("2022-02-15", tz="UTC")]
    assert after and all("U1D" not in s["members"] for s in after)
    assert all("U1D" in s["excluded"]["not trading"]["symbols"] for s in after)
    held = out.engine.quantities["U1D"]
    assert (held[held.index > pd.Timestamp("2022-02-15", tz="UTC")] == 0).all()
    assert info["survivorship"]["delisted_or_stopped"] == ["U1D"]
    assert not any(w["code"] == "universe_survivorship" for w in out.warnings)


def test_universe_needs_explicit_portfolio_and_records_exclusions(runner_env):
    base = dict(assets=["U1", "U2", "U3"], strategy="BUY_AND_HOLD", start_date=date(2020, 1, 2),
                end_date=date(2021, 12, 30), initial_capital=100_000, commission=0.0005, slippage=0.0005,
                risk_free=0.0, fractional_shares=True)
    with pytest.raises(Exception, match="explicit portfolio"):
        BacktestConfig(**base, universe={"type": "static"})
    out = runner_env.run(BacktestConfig(**base, portfolio={"method": "equal_weight", "rebalance": "M"},
                                        universe={"rebalance": "M", "filters": [
                                            {"criterion": "sector", "op": "in", "value": ["Energy"]}]}),
                         persist=False)
    assert any(w["code"] == "universe_attribute_missing" for w in out.warnings)
    assert any(w["code"] == "universe_empty" for w in out.warnings)
    assert out.engine.timeseries["gross_exposure"].max() == 0.0          # nothing passes: all cash
    first = out.backtest.data_snapshot["universe"]["selections"][0]
    assert first["excluded"]["no data: sector"]["count"] == 3


def test_future_filings_do_not_change_the_past(runner_env):
    """Cross-domain look-ahead audit: F1 and F2 have the same prices and issuers identical up to CUT; F2's issuer
    files a 10-K/A (ROIC 5%) accepted after CUT. Equity must be identical before CUT and differ after it."""
    def run(sym):
        cfg = BacktestConfig(assets=[sym], strategy="FUNDAMENTAL_FILTER", parameters={"metric": "roic",
                             "threshold": 0.15}, start_date=date(2020, 1, 2), end_date=date(2023, 12, 29),
                             initial_capital=100_000, commission=0.0005, slippage=0.0005, risk_free=0.0,
                             fractional_shares=True, execution="next_close")
        return runner_env.run(cfg, persist=False)

    a, b = run("F1"), run("F2")
    ea, eb = a.engine.timeseries["equity"], b.engine.timeseries["equity"]
    cut = pd.Timestamp("2022-08-01", tz="UTC")
    past = ea.index < cut
    assert np.allclose(ea[past].to_numpy(), eb[past].to_numpy(), rtol=1e-12, atol=1e-8)
    assert not np.allclose(ea[~past].to_numpy(), eb[~past].to_numpy())
    photo = {v["as_of"]: v for v in b.backtest.data_snapshot["fundamentals"]["values"]}
    assert photo["2022-08-01"]["value"] == pytest.approx(40 / 800)       # the 10-K/A is usable that session
    assert photo["2022-07-01"]["value"] == pytest.approx(240 / 800)
