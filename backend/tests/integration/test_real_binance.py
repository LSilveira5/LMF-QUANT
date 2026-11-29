from datetime import date, timedelta

import pytest

from lmf_quant.core.enums import Frequency
from lmf_quant.data.providers.binance_public import BinancePublicDataProvider

pytestmark = pytest.mark.network


def test_binance_spot_smoke():
    provider = BinancePublicDataProvider()
    reference = provider.fetch_instrument_reference("SYMBOL", "BTCUSDT")[0]
    end = date.today() - timedelta(days=4)
    bars = provider.fetch_bars("BTCUSDT", Frequency.D1, end, end)
    assert reference.metadata["market_type"] == "SPOT"
    assert reference.metadata["quote_asset"] == "USDT"
    assert not bars.empty and bars.index.tz is not None
