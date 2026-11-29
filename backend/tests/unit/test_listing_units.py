"""Listing units and venues (multi-asset B2): currency sub-units, stablecoins, venue calendars,
price scale, B3 BDI classification. Synthetic inputs only."""

import numpy as np
import pandas as pd
import pytest

from lmf_quant.core.currencies import is_stablecoin, normalize_currency
from lmf_quant.core.enums import CLASS_TO_TYPE, TYPE_TO_CLASS, AssetClass, InstrumentType
from lmf_quant.core.errors import ValidationError
from lmf_quant.data.adjustments import apply_price_scale
from lmf_quant.data.calendars import expected_sessions, venue_info
from lmf_quant.data.providers.b3_cotahist import BDI_CLASS, BDI_TYPE, bdi_source
from lmf_quant.data.providers.yahoo import classification_source, classify
from lmf_quant.data.schema import BAR_COLUMNS


@pytest.mark.parametrize("code,expected", [
    ("GBp", ("GBP", 0.01)), ("GBX", ("GBP", 0.01)), ("gbx", ("GBP", 0.01)), ("GBP", ("GBP", 1.0)),
    ("USD", ("USD", 1.0)), ("usd", ("USD", 1.0)), ("ZAc", ("ZAR", 0.01)), ("ILA", ("ILS", 0.01)),
    ("USDT", ("USDT", 1.0)),
])
def test_currency_codes_map_to_trading_currency_and_scale(code, expected):
    assert normalize_currency(code) == expected


def test_unknown_currency_is_rejected_not_guessed():
    for bad in ("", "US$", "POUNDSTERLING"):
        with pytest.raises(ValidationError):
            normalize_currency(bad)


def test_stablecoins_are_not_their_reference_currency():
    assert is_stablecoin("USDT") and is_stablecoin("usdc")
    assert not is_stablecoin("USD")
    assert normalize_currency("USDT")[0] != "USD"


def _bars(n=3):
    idx = pd.date_range("2025-01-06", periods=n, freq="D", tz="UTC", name="ts")
    df = pd.DataFrame({c: np.arange(1.0, n + 1) * 100 for c in BAR_COLUMNS}, index=idx)
    df["volume"], df["split_ratio"], df["dividends"] = 5.0, 1.0, [0.0, 10.0, 0.0][:n]
    return df


def test_price_scale_converts_prices_and_income_not_volume():
    raw = _bars()
    out = apply_price_scale(raw, 0.01)
    for c in ("open", "high", "low", "close", "adj_close"):
        assert out[c].tolist() == pytest.approx((raw[c] * 0.01).tolist())
    assert out["dividends"].tolist() == pytest.approx([0.0, 0.1, 0.0])
    assert out["volume"].tolist() == raw["volume"].tolist()
    assert out["split_ratio"].tolist() == raw["split_ratio"].tolist()
    assert out.attrs["price_scale"] == 0.01
    assert raw["close"].iloc[0] == 100.0          # input untouched


def test_unit_price_scale_is_identity():
    raw = _bars()
    assert apply_price_scale(raw, 1.0) is raw
    assert apply_price_scale(raw, None) is raw
    with pytest.raises(ValueError):
        apply_price_scale(raw, 0.0)


def test_calendar_belongs_to_venue():
    assert venue_info("XLON").calendar == "XLON" and venue_info("XLON").country == "GB"
    assert venue_info("XNAS").calendar == "XNYS" and venue_info("XNAS").country == "US"
    assert venue_info("XDUB").country == "IE"
    for crypto in ("BINANCE", "COINBASE", "KRAKEN", "CCC"):
        v = venue_info(crypto)
        assert v.calendar == "24/7" and v.country is None and v.timezone == "UTC"
    assert venue_info("NOWHERE") is None


def test_expected_sessions_per_calendar():
    # 2025-12-24..2025-12-29: London closed 25th and 26th (Boxing Day); NYSE closed 25th only
    lon, label = expected_sessions("XLON", "2025-12-24", "2025-12-29")
    nyse, _ = expected_sessions("XNYS", "2025-12-24", "2025-12-29")
    cont, clabel = expected_sessions("24/7", "2025-12-24", "2025-12-29")
    assert [d.day for d in lon] == [24, 29] and "XLON" in label
    assert [d.day for d in nyse] == [24, 26, 29]
    assert len(cont) == 6 and "24/7" in clabel
    # venue codes are accepted too, and the legacy CRYPTO code keeps its 24/7 behaviour
    assert len(expected_sessions("BINANCE", "2025-12-24", "2025-12-29")[0]) == 6
    assert len(expected_sessions("CRYPTO", "2025-12-24", "2025-12-29")[0]) == 6
    unknown, ulabel = expected_sessions("NOWHERE", "2025-12-24", "2025-12-29")
    assert "no holiday calendar" in ulabel and len(unknown) == 4


def test_bdi_code_alone_never_makes_an_etf():
    assert BDI_TYPE["14"] == InstrumentType.FUND and BDI_CLASS["14"] == AssetClass.FUND
    assert BDI_TYPE["02"] == InstrumentType.STOCK and BDI_TYPE["34"] == InstrumentType.BDR
    assert "not confirmed" in bdi_source("14")


def test_yahoo_classification_records_its_basis():
    assert classify("ETF", "Anything") == AssetClass.ETF
    assert "heuristic" not in classification_source("ETF", "Anything")
    assert classify("EQUITY", "ISHARES BOVA CI") == AssetClass.ETF
    assert "heuristic" in classification_source("EQUITY", "ISHARES BOVA CI")


def test_type_and_class_maps_are_consistent():
    for cls, itype in CLASS_TO_TYPE.items():
        if itype != InstrumentType.OTHER:
            assert TYPE_TO_CLASS[itype] == cls
    assert TYPE_TO_CLASS[InstrumentType.CRYPTO_SPOT] != TYPE_TO_CLASS[InstrumentType.CRYPTO_FUTURE]
    assert TYPE_TO_CLASS[InstrumentType.COMMODITY_SPOT] != TYPE_TO_CLASS[InstrumentType.COMMODITY_FUTURE]
