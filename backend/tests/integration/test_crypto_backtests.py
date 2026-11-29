"""Crypto spot end to end (multi-asset block 7): Binance archive -> listing on the BINANCE venue ->
24/7 backtest annualized with 365; equities keep 252; mixed portfolios say so. SYNTHETIC prices."""

from datetime import date

import numpy as np
import pytest
from sqlalchemy import select

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import InstrumentType
from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import DataIngestion
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services import instruments as ins
from tests.integration.test_instruments import SyntheticProvider
from tests.unit.test_binance_public import FakeArchive, _publish

pytestmark = pytest.mark.integration


def _days(y, m, n):
    return [date(y, m, d) for d in range(1, n + 1)]


def _prices(days, seed):
    rng = np.random.default_rng(seed)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, len(days))))
    return [(d, float(p)) for d, p in zip(days, px, strict=True)]


def _rows(pairs):
    import pandas as pd
    out = []
    for d, p in pairs:
        ms = int(pd.Timestamp(d, tz="UTC").value // 1_000_000)
        out.append(f"{ms},{p},{p * 1.01},{p * 0.99},{p},100,{ms + 86_399_999},1,1,1,1,0")
    return "\n".join(out) + "\n"


@pytest.fixture
def env(db_session, tmp_path):
    s = db_session
    rows = {c: ProviderRow(code=c, name=c) for c in ("binance_public", "synthetic")}
    s.add_all(rows.values())
    s.flush()
    files = {}
    for m, n in ((5, 31), (6, 30), (7, 31), (8, 31), (9, 30)):
        _publish(files, "monthly", "BTCUSDT", f"2024-{m:02d}", _rows(_prices(_days(2024, m, n), m)))
    registry = ProviderRegistry([FakeArchive(tmp_path, files), SyntheticProvider()])
    btc = ins.create_listing(s, ticker="BTCUSDT", venue="BINANCE", currency="USDT",
                             instrument_type=InstrumentType.CRYPTO_SPOT, instrument_type_source="test",
                             provider_id=rows["binance_public"].id, provider_symbol="BTCUSDT")
    eq = ins.create_listing(s, ticker="EQTY", venue="XNYS", currency="USDT", instrument_type=InstrumentType.STOCK,
                            instrument_type_source="test (synthetic, quoted in USDT only to share a currency)",
                            provider_id=rows["synthetic"].id, provider_symbol="EQTY")
    return s, registry, btc, eq


def _run(env, assets, currency="USDT"):
    s, registry, *_ = env
    svc = MarketDataService(s, registry, today=date(2024, 10, 15))
    cfg = BacktestConfig(assets=assets, strategy="BUY_AND_HOLD", start_date=date(2024, 6, 1),
                         end_date=date(2024, 9, 30), initial_capital=10_000, commission=0.001, slippage=0.0,
                         currency=currency, risk_free=0.0, fractional_shares=True)
    return BacktestRunner(s, svc).run(cfg)


def test_crypto_backtest_is_24_7_and_annualizes_with_365(env):
    out = _run(env, ["BTCUSDT"])
    ts = out.engine.timeseries
    assert len(ts) == (date(2024, 9, 30) - date(2024, 6, 1)).days + 1       # every calendar day, weekends included
    assert out.backtest.data_snapshot["annualization"]["periods_per_year"] == 365
    r = ts["equity"].pct_change().dropna()
    vol = out.report["strategy"]["full"]["annualized_volatility"]
    assert vol == pytest.approx(r.std(ddof=1) * np.sqrt(365), rel=1e-9)
    # the ingestion lineage names the archives and their hashes
    t = env[0].scalars(select(DataIngestion.transformation).where(DataIngestion.asset_id == env[2].id)).first()
    assert "binance public archive BTCUSDT" in t and "sha256=" in t


def test_equity_backtest_keeps_252(env):
    out = _run(env, ["EQTY"])
    assert out.backtest.data_snapshot["annualization"]["periods_per_year"] == 252
    r = out.engine.timeseries["equity"].pct_change().dropna()
    assert out.report["strategy"]["full"]["annualized_volatility"] == pytest.approx(r.std(ddof=1) * np.sqrt(252))
    assert not any(w["code"] == "mixed_calendars" for w in out.warnings)


def test_mixed_portfolio_is_annualized_365_and_says_so(env):
    out = _run(env, ["BTCUSDT", "EQTY"])
    assert out.backtest.data_snapshot["annualization"]["periods_per_year"] == 365
    assert "mixed" in out.backtest.data_snapshot["annualization"]["basis"]
    assert any(w["code"] == "mixed_calendars" for w in out.warnings)


def test_usd_account_cannot_trade_a_usdt_price_without_a_rate(env):
    with pytest.raises(DataUnavailableError, match="USDT is a crypto monetary asset distinct from USD"):
        _run(env, ["BTCUSDT"], currency="USD")
