"""Real Coinbase Exchange public endpoints (marker ``network``, deselected by default). No account, no key; serial
requests through the provider's own throttle (>= 1 s)."""

from datetime import date, timedelta

import pytest

from lmf_quant.core.enums import Frequency
from lmf_quant.data.providers.cn_portal import SerialThrottle
from lmf_quant.data.providers.coinbase_public import FIRST_CANDLE, CoinbasePublicProvider

pytestmark = pytest.mark.network


def _p():
    return CoinbasePublicProvider(throttle=SerialThrottle(1.5))


@pytest.mark.parametrize("product", ["BTC-USD", "ETH-USD", "USDT-USD", "USDT-USDC"])
def test_first_daily_candle_is_the_documented_one(product):
    """FIRST_CANDLE (verified 2026-10-15): nothing before it, a candle on it."""
    first = date.fromisoformat(FIRST_CANDLE[product])
    bars = _p().fetch_bars(product, Frequency.D1, first - timedelta(days=40), first + timedelta(days=5))
    assert bars.index[0].date() == first


def test_usdc_usd_is_not_a_coinbase_product():
    assert _p().fetch_asset_info("USDC-USD") is None


def test_usdt_usd_fx_series_is_dated_by_the_close():
    p = _p()
    df = p.fetch_series("USDT-USD", date(2024, 12, 2), date(2024, 12, 12))
    assert len(df) == 11 and df["value"].between(0.9, 1.1).all()    # sanity band, not a peg assumption
    bars = p.fetch_bars("USDT-USD", Frequency.D1, date(2024, 12, 1), date(2024, 12, 1))
    assert df.loc["2024-12-02", "value"] == bars["close"].iloc[0]
