from __future__ import annotations

import httpx

from lmf_quant.data.providers.binance_public import BinancePublicDataProvider


def test_spot_reference_preserves_base_quote_and_usdt(monkeypatch, tmp_path):
    payload = {
        "symbols": [{
            "symbol": "BTCUSDT",
            "status": "TRADING",
            "baseAsset": "BTC",
            "quoteAsset": "USDT",
            "baseAssetPrecision": 8,
            "quotePrecision": 8,
            "orderTypes": ["LIMIT"],
            "isSpotTradingAllowed": True,
            "isMarginTradingAllowed": False,
        }]
    }
    monkeypatch.setattr(
        "lmf_quant.data.providers.binance_public.httpx.get",
        lambda *args, **kwargs: httpx.Response(200, json=payload),
    )
    ref = BinancePublicDataProvider(cache_dir=tmp_path).fetch_instrument_reference("SYMBOL", "BTCUSDT")[0]
    assert ref.owner_type == "trading_pair"
    assert ref.metadata["market_type"] == "SPOT"
    assert ref.metadata["base_asset"] == "BTC"
    assert ref.metadata["quote_asset"] == "USDT"
    assert ref.metadata["quote_asset"] != "USD"
