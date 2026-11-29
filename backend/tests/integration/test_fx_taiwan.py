"""B3.5.6: the TWD FX route and the run warnings of Taiwanese listings.
Fake providers, synthetic series and prices, no network.

* TWD routes through FRED H.10 DEXTAUS (TWD per 1 USD, the DEXKOUS convention: 17:00 UTC fixing instant) and crosses
  to BRL via USD only on dates both legs were published (nothing interpolated);
* a run with XTAI / ROCO listings warns ``market_rules_not_modelled`` (limit, T+2: NOT VERIFIED) and converts with
  DEXTAUS."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import AssetClass
from lmf_quant.data.availability import BY_DATE_V0, INSTANT_V1, SERIES_PUBLICATION
from lmf_quant.data.fx import DIRECT, FIXING_TIME_UTC, FRED_H10_FIXING_TIME, SUPPORTED, FXService
from lmf_quant.data.providers.fred import CATALOG
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database.models import Asset
from lmf_quant.database.models import DataProvider as ProviderRow
from tests.integration.test_data_service import FakeProvider
from tests.integration.test_series import FakeSeriesProvider, add_series

pytestmark = pytest.mark.integration
DAYS = pd.bdate_range("2022-12-01", "2024-07-31")


@pytest.fixture
def env(db_session):
    fake = FakeSeriesProvider()
    fake.data["1"] = pd.Series(np.linspace(5.0, 5.5, len(DAYS)), index=DAYS)          # USD/BRL
    fake.data["DEXTAUS"] = pd.Series(np.linspace(30.0, 32.0, len(DAYS[::2])), index=DAYS[::2])   # TWD per USD, every other day
    add_series(db_session, "USDBRL_PTAX", "1", "brl_per_unit", "D")
    add_series(db_session, "FRED:DEXTAUS", "DEXTAUS", "units_per_usd", "D")
    prov = ProviderRow(code="fake", name="Fake")
    db_session.add(prov)
    db_session.flush()
    for symbol, ccy, venue in [("2330", "TWD", "XTAI"), ("6488", "TWD", "ROCO")]:
        db_session.add(Asset(symbol=symbol, asset_class=AssetClass.EQUITY.value, currency=ccy, exchange=venue,
                             calendar="XTAI", provider_id=prov.id, provider_symbol=symbol))
    db_session.flush()
    return MarketDataService(db_session, ProviderRegistry([FakeProvider(), fake]), today=date(2025, 1, 1)), fake


def test_twd_routes_through_fred_h10_dextaus_with_the_h10_fixing_instant(env):
    data, fake = env
    assert "TWD" in SUPPORTED and DIRECT[("USD", "TWD")] == "FRED:DEXTAUS"
    assert FIXING_TIME_UTC["FRED:DEXTAUS"] == FRED_H10_FIXING_TIME == pd.Timedelta(hours=17)
    assert SERIES_PUBLICATION["FRED:DEXTAUS"].time_utc == FRED_H10_FIXING_TIME
    cat = next(s for s in CATALOG if s.code == "FRED:DEXTAUS")
    assert cat.currency == "TWD" and cat.unit == "units_per_usd" and cat.extra == {"base": "USD", "quote": "TWD"}
    fx = FXService(data)
    twd = fx.rate("TWD", "BRL", date(2023, 1, 1), date(2023, 12, 29))
    assert twd.transformation == "1/FRED:DEXTAUS x USDBRL_PTAX" and twd.fixing_time == pd.Timedelta(hours=17)
    published = DAYS[::2][(DAYS[::2] >= "2023-01-01") & (DAYS[::2] <= "2023-12-29")]
    assert twd.series.index.equals(pd.DatetimeIndex(published, name="date"))        # only co-published dates
    day = published[10]
    assert twd.series.loc[day] == pytest.approx(fake.data["1"].loc[day] / fake.data["DEXTAUS"].loc[day])
    assert fx.rate("USD", "TWD", date(2023, 1, 1), date(2023, 12, 29)).legs[0]["fixing_time_utc"] == "17:00"
    inv = fx.rate("BRL", "TWD", date(2023, 1, 1), date(2023, 12, 29))
    assert inv.transformation == "1/USDBRL_PTAX x FRED:DEXTAUS"


@pytest.mark.parametrize("rule", [BY_DATE_V0, INSTANT_V1])
def test_taiwan_run_warns_unmodelled_market_rules_and_converts_with_dextaus(env, db_session, rule):
    data, _ = env
    cfg = BacktestConfig(assets=["2330", "6488"], strategy="BUY_AND_HOLD", start_date=date(2023, 1, 3),
                         end_date=date(2024, 6, 28), initial_capital=100_000, commission=0.0, slippage=0.0,
                         risk_free=0.0, currency="USD", fractional_shares=True)
    out = BacktestRunner(db_session, data, availability_rule=rule).run(cfg, persist=False)
    conv = out.backtest.data_snapshot["currency"]["conversions"]
    assert conv["2330"]["transformation"] == conv["6488"]["transformation"] == "1/FRED:DEXTAUS"
    by_code = {}
    for w in out.backtest.warnings:
        by_code.setdefault(w["code"], []).append(w)
    rules = by_code["market_rules_not_modelled"]
    assert len(rules) == 1 and rules[0]["level"] == "warning"
    assert "XTAI (2330)" in rules[0]["message"] and "ROCO (6488)" in rules[0]["message"]
    assert "NOT VERIFIED" in rules[0]["message"] and "T+2" in rules[0]["message"]
    assert "fx_onshore_proxy_for_offshore_rmb" not in by_code
