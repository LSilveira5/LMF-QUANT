"""FX routing, lineage and multi-currency backtests (fake providers, no network)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import AssetClass
from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data.availability import BY_DATE_V0, INSTANT_V1
from lmf_quant.data.fx import FXRate, FXService
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import Asset
from lmf_quant.database.models import DataProvider as ProviderRow
from tests.integration.test_data_service import FakeProvider
from tests.integration.test_series import FakeSeriesProvider, add_series

pytestmark = pytest.mark.integration
DAYS = pd.bdate_range("2022-12-01", "2024-07-31")


def test_as_of_uses_last_fixing_and_strictly_before_for_the_open():
    fx = FXRate("USD", "BRL", pd.Series([5.0, 5.2], index=pd.DatetimeIndex(["2024-01-02", "2024-01-04"])))
    bars = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"], tz="UTC")
    close, stale = fx.as_of(bars)
    assert np.isnan(close.iloc[0]) and close.iloc[1:].tolist() == [5.0, 5.0, 5.2]
    assert stale == 1
    opn, _ = fx.as_of(bars, strictly_before=True)
    assert np.isnan(opn.iloc[:2]).all() and opn.iloc[2:].tolist() == [5.0, 5.0]


@pytest.fixture
def env(db_session):
    fake = FakeSeriesProvider()
    usd = pd.Series(np.linspace(5.0, 5.5, len(DAYS)), index=DAYS)        # USD/BRL +10%
    fake.data["1"] = usd
    fake.data["DEXKOUS"] = pd.Series(1300.0, index=DAYS[::2])             # KRW per USD, every other day
    add_series(db_session, "USDBRL_PTAX", "1", "brl_per_unit", "D")
    add_series(db_session, "FRED:DEXKOUS", "DEXKOUS", "units_per_usd", "D")
    prov = ProviderRow(code="fake", name="Fake")
    db_session.add(prov)
    db_session.flush()
    db_session.add(Asset(symbol="USX", asset_class=AssetClass.EQUITY.value, currency="USD", exchange="XNYS",
                         provider_id=prov.id, provider_symbol="USX"))
    db_session.flush()
    return MarketDataService(db_session, ProviderRegistry([FakeProvider(), fake]), today=date(2025, 1, 1)), usd


def test_routes_inverse_and_cross_with_lineage(env):
    data, usd = env
    fx = FXService(data)
    inv = fx.rate("BRL", "USD", date(2023, 1, 1), date(2023, 12, 31))
    assert inv.transformation == "1/USDBRL_PTAX" and inv.legs[0]["provider"] == "fakeseries"
    assert inv.series.iloc[0] == pytest.approx(1 / usd.loc["2023-01-02"])
    krw = fx.rate("KRW", "BRL", date(2023, 1, 1), date(2023, 12, 31))
    assert krw.transformation == "1/FRED:DEXKOUS x USDBRL_PTAX"
    assert len(krw.series) == len(fake_days := DAYS[::2][(DAYS[::2] >= "2023-01-01") & (DAYS[::2] <= "2023-12-31")])
    assert krw.series.index.equals(pd.DatetimeIndex(fake_days, name="date"))   # no filled-in days
    with pytest.raises(DataUnavailableError, match="DATA NOT AVAILABLE"):
        fx.rate("USD", "ARS", date(2023, 1, 1), date(2023, 12, 31))


@pytest.mark.parametrize("rule", [BY_DATE_V0, INSTANT_V1])
def test_usd_asset_in_brl_portfolio(env, db_session, rule):
    """by_date_v0 (legacy): every bar at the fixing dated <= its date. instant_v1 (engine 0.7.0): the synthetic bar of
    2023-01-02 is NOT an XNYS session (New Year observed): its close is bounded at 00:00 UTC (previous fixing,
    2022-12-30); every session bar closes after the PTAX (17:00 UTC) - same fixing as by date."""
    data, usd = env
    cfg = BacktestConfig(assets=["USX"], strategy="BUY_AND_HOLD", start_date=date(2023, 1, 2),
                         end_date=date(2024, 6, 28), initial_capital=100_000, commission=0.0, slippage=0.0,
                         risk_free=0.0, currency="BRL", fractional_shares=True)
    out = BacktestRunner(db_session, data, availability_rule=rule).run(cfg, persist=False)
    cur = out.backtest.data_snapshot["currency"]
    assert cur["conversions"]["USX"]["transformation"] == "USDBRL_PTAX"
    dec = cur["decomposition"]["assets"]["USX"]
    first = "2023-01-02" if rule == BY_DATE_V0 else "2022-12-30"
    fx_ret = usd.loc["2024-06-28"] / usd.loc[first] - 1
    assert dec["fx_return"] == pytest.approx(fx_ret)
    assert (1 + dec["local_return"]) * (1 + dec["fx_return"]) == pytest.approx(1 + dec["total_return"])
    # bought at the first open with the fixing of the previous business day, held to the end
    asset = db_session.query(Asset).filter_by(symbol="USX").one()
    bars = data.get_bars(asset, cfg.frequency, date(2023, 1, 2), date(2024, 6, 28))
    qty = out.engine.quantities["USX"].iloc[-1]
    first_fill = out.engine.orders.iloc[0]
    assert first_fill["fill_price"] == pytest.approx(bars.loc[first_fill["exec_ts"], "open"] *
                                                usd[usd.index < first_fill["exec_ts"].tz_convert(None)].iloc[-1])
    final = qty * bars["close"].iloc[-1] * usd.loc["2024-06-28"]
    assert out.engine.timeseries["equity"].iloc[-1] == pytest.approx(final + out.engine.timeseries["cash"].iloc[-1])
    assert cur["decomposition"]["portfolio_fx_contribution"] > 0
