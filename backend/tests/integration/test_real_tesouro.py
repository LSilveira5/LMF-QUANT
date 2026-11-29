"""Tesouro Direto provider on the real dataset (network). Run with: pytest -m network"""

from datetime import date

import numpy as np
import pytest

from lmf_quant.core.enums import Frequency, PriceAdjustment
from lmf_quant.data.adjustments import apply_price_adjustment
from lmf_quant.data.providers.tesouro_direto import TesouroDiretoProvider

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def provider():
    return TesouroDiretoProvider()


def test_ntnf_coupons_and_redemption(provider):
    b = provider.fetch_bars("NTNF-20170101", Frequency.D1, date(2004, 1, 1), date(2026, 9, 22))
    coupons = b[b["dividends"] > 0]
    assert np.allclose(coupons["dividends"], 1000 * (1.1**0.5 - 1))
    assert b.index[-1].date() == date(2017, 1, 1) and b["close"].iloc[-1] == 1000.0


def test_total_return_is_continuous_over_coupons(provider):
    b = provider.fetch_bars("NTNB-20350515", Frequency.D1, date(2004, 1, 1), date(2026, 9, 22))
    tr = apply_price_adjustment(b, PriceAdjustment.TOTAL_RETURN).bars["close"].pct_change()
    ex = [d for d in b.index[b["dividends"] > 0] if d != b.index[-1]]
    typical = tr.drop(ex).abs().quantile(0.99)
    assert np.median(np.abs(b["close"].pct_change().loc[ex])) > 0.02   # price-only drops by the coupon
    assert tr.loc[ex].abs().max() <= typical * 1.5                     # total return does not jump
    assert all(x["method"] == "official prices" for x in provider.ex_date_log if x["symbol"] == "NTNB-20350515")


def test_symbols_and_bid_ask(provider):
    b = provider.fetch_bars("LTN-20290101", Frequency.D1, date(2024, 1, 1), date(2024, 3, 1))
    assert {"bid", "ask"} <= set(b.columns) and (b["ask"] >= b["bid"]).all()
