"""B3.5.4 (decision 2026-10-09): CNY / HKD FX routes and the China / Hong Kong
run warnings. Fake providers, synthetic series and prices, no network.

* CNY and HKD route through FRED H.10 DEXCHUS / DEXHKUS (17:00 UTC fixing instant, as every H.10 leg) and cross to BRL
  via USD only on dates both legs were published;
* CNH (offshore renminbi) is not an ISO 4217 code: rejected, never mapped to CNY;
* a run with XSHG / XSHE / XHKG listings warns ``market_rules_not_modelled``; an XHKG listing in CNY (an RMB counter)
  converted with the onshore rate warns ``fx_onshore_proxy_for_offshore_rmb``."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import AssetClass
from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data.availability import BY_DATE_V0, INSTANT_V1, SERIES_PUBLICATION
from lmf_quant.data.fx import FIXING_TIME_UTC, FRED_H10_FIXING_TIME, SUPPORTED, FXService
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
    fake.data["1"] = pd.Series(np.linspace(5.0, 5.5, len(DAYS)), index=DAYS)      # USD/BRL
    fake.data["DEXCHUS"] = pd.Series(np.linspace(7.0, 7.3, len(DAYS)), index=DAYS)  # CNY per USD
    fake.data["DEXHKUS"] = pd.Series(7.8, index=DAYS[::2])                         # HKD per USD, every other day
    add_series(db_session, "USDBRL_PTAX", "1", "brl_per_unit", "D")
    add_series(db_session, "FRED:DEXCHUS", "DEXCHUS", "units_per_usd", "D")
    add_series(db_session, "FRED:DEXHKUS", "DEXHKUS", "units_per_usd", "D")
    prov = ProviderRow(code="fake", name="Fake")
    db_session.add(prov)
    db_session.flush()
    for symbol, ccy, venue in [("80700", "CNY", "XHKG"), ("0700", "HKD", "XHKG"), ("600519", "CNY", "XSHG")]:
        db_session.add(Asset(symbol=symbol, asset_class=AssetClass.EQUITY.value, currency=ccy, exchange=venue,
                             calendar=venue, provider_id=prov.id, provider_symbol=symbol))
    db_session.flush()
    return MarketDataService(db_session, ProviderRegistry([FakeProvider(), fake]), today=date(2025, 1, 1)), fake


def test_cny_and_hkd_route_through_fred_h10_with_the_h10_fixing_instant(env):
    data, fake = env
    assert {"CNY", "HKD"} <= set(SUPPORTED)
    for code in ("FRED:DEXCHUS", "FRED:DEXHKUS"):
        assert FIXING_TIME_UTC[code] == FRED_H10_FIXING_TIME == pd.Timedelta(hours=17)
        assert SERIES_PUBLICATION[code].time_utc == FRED_H10_FIXING_TIME            # instant_v1 availability table
    assert {s.code for s in CATALOG} >= {"FRED:DEXCHUS", "FRED:DEXHKUS"}
    fx = FXService(data)
    cny = fx.rate("CNY", "BRL", date(2023, 1, 1), date(2023, 12, 29))
    assert cny.transformation == "1/FRED:DEXCHUS x USDBRL_PTAX"
    assert cny.fixing_time == pd.Timedelta(hours=17)
    day = pd.Timestamp("2023-06-01")
    assert cny.series.loc[day] == pytest.approx(fake.data["1"].loc[day] / fake.data["DEXCHUS"].loc[day])
    hkd = fx.rate("HKD", "BRL", date(2023, 1, 1), date(2023, 12, 29))
    assert hkd.transformation == "1/FRED:DEXHKUS x USDBRL_PTAX"
    published = DAYS[::2][(DAYS[::2] >= "2023-01-01") & (DAYS[::2] <= "2023-12-29")]
    assert hkd.series.index.equals(pd.DatetimeIndex(published, name="date"))          # no filled-in days
    assert fx.rate("CNY", "HKD", date(2023, 1, 1), date(2023, 12, 29)).transformation == \
        "1/FRED:DEXCHUS x FRED:DEXHKUS"
    assert fx.rate("USD", "CNY", date(2023, 1, 1), date(2023, 12, 29)).legs[0]["fixing_time_utc"] == "17:00"


@pytest.mark.parametrize("base, quote", [("CNH", "BRL"), ("BRL", "CNH"), ("CNH", "CNY"), ("cnh", "USD")])
def test_cnh_is_rejected_never_taken_from_the_onshore_rate(env, base, quote):
    data, _ = env
    with pytest.raises(DataUnavailableError, match="'CNH' .* is not an ISO 4217 currency code"):
        FXService(data).rate(base, quote, date(2023, 1, 1), date(2023, 12, 29))


@pytest.mark.parametrize("rule", [BY_DATE_V0, INSTANT_V1])
def test_china_hk_run_warns_unmodelled_market_rules_and_the_onshore_proxy(env, db_session, rule):
    data, _ = env
    cfg = BacktestConfig(assets=["80700", "0700", "600519"], strategy="BUY_AND_HOLD", start_date=date(2023, 1, 3),
                         end_date=date(2024, 6, 28), initial_capital=100_000, commission=0.0, slippage=0.0,
                         risk_free=0.0, currency="USD", fractional_shares=True)
    out = BacktestRunner(db_session, data, availability_rule=rule).run(cfg, persist=False)
    conv = out.backtest.data_snapshot["currency"]["conversions"]
    assert conv["80700"]["transformation"] == conv["600519"]["transformation"] == "1/FRED:DEXCHUS"
    assert conv["0700"]["transformation"] == "1/FRED:DEXHKUS"
    by_code = {}
    for w in out.backtest.warnings:
        by_code.setdefault(w["code"], []).append(w)
    rules = by_code["market_rules_not_modelled"]
    assert len(rules) == 1 and rules[0]["level"] == "warning"
    assert "XHKG (0700, 80700)" in rules[0]["message"] and "XSHG (600519)" in rules[0]["message"]
    assert "T+1" in rules[0]["message"]
    proxy = by_code["fx_onshore_proxy_for_offshore_rmb"]
    assert len(proxy) == 1 and proxy[0]["message"].startswith("80700:")                # the RMB counter only
    assert "600519" not in proxy[0]["message"] and "0700," not in proxy[0]["message"]


def test_cny_base_rmb_counter_is_held_without_conversion_and_says_so(env, db_session):
    """A run in CNY holding the RMB counter converts nothing - the offshore CNH price is taken 1:1 as onshore CNY, which
    the same code now states (audit 2026-10-11, LOW: it was silent before); market rules still warned."""
    data, _ = env
    cfg = BacktestConfig(assets=["80700"], strategy="BUY_AND_HOLD", start_date=date(2023, 1, 3),
                         end_date=date(2023, 12, 29), initial_capital=100_000, commission=0.0, slippage=0.0,
                         risk_free=0.0, currency="CNY", fractional_shares=True)
    out = BacktestRunner(db_session, data).run(cfg, persist=False)
    by_code = {w["code"]: w for w in out.backtest.warnings}
    assert "market_rules_not_modelled" in by_code
    assert "WITHOUT conversion" in by_code["fx_onshore_proxy_for_offshore_rmb"]["message"]
    assert out.backtest.data_snapshot["currency"]["conversions"] == {}          # still no conversion
