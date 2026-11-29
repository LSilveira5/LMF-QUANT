"""Unit tests for DataProvider architecture, capability checks, identity, and snapshot compatibility."""

from __future__ import annotations

import dataclasses
from datetime import date

import pytest

from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data.providers.b3_cotahist import B3CotahistProvider
from lmf_quant.data.providers.base import (
    CorporateActionsCapability,
    DataProvider,
    FundamentalsCapability,
    FuturesCapability,
    InstrumentReferenceCapability,
    MarketDataCapability,
    ProviderCapabilities,
    SeriesCapability,
)
from lmf_quant.data.providers.bcb_sgs import BCBProvider
from lmf_quant.data.providers.tesouro_direto import TesouroDiretoProvider
from lmf_quant.data.providers.yahoo import YahooFinanceProvider


class AdvancedDummyProvider(DataProvider):
    """Provider implementing specific sub-capabilities for rigorous testing."""

    @property
    def code(self) -> str:
        return "adv_dummy"

    @property
    def name(self) -> str:
        return "Advanced Dummy Provider"

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            market_data=MarketDataCapability(
                native_frequencies={Frequency.D1: 365},
                asset_classes=(AssetClass.EQUITY,),
                supplies_adjusted_close=True,
            ),
            instrument_reference=InstrumentReferenceCapability(
                supported=True,
                supported_identifiers=("ticker", "isin"),
            ),
            corporate_actions=CorporateActionsCapability(
                supported=True,
                actions_supported=("splits", "dividends"),
            ),
        )


def test_provider_sub_capabilities():
    p = AdvancedDummyProvider()
    assert p.supports(MarketDataCapability) is True
    assert p.supports(InstrumentReferenceCapability) is True
    assert p.supports(CorporateActionsCapability) is True
    assert p.supports(FundamentalsCapability) is False
    assert p.supports(FuturesCapability) is False


def test_require_capability_raises_data_unavailable():
    p = AdvancedDummyProvider()
    # Fundamentals is not supported
    with pytest.raises(DataUnavailableError) as exc_info:
        p.require_capability(FundamentalsCapability, "fetch_fundamentals", "AAPL")
    assert "FundamentalsCapability" in str(exc_info.value)
    assert "AAPL" in str(exc_info.value)


def test_adjusted_price_is_not_corporate_actions():
    """Verify that adjusted price support does not equal explicit corporate actions dataset."""
    p = AdvancedDummyProvider()
    # Market data supplies adjusted close
    assert p.capabilities.market_data.supplies_adjusted_close is True
    # But corporate actions is explicitly a separate capability dataset
    assert p.supports(CorporateActionsCapability) is True
    assert p.capabilities.corporate_actions.actions_supported == ("splits", "dividends")


# --- real providers (no network: constructors only) -----------------------------------------

_DAILY = {"1d": {"source": "1d", "max_lookback_days": None},
          "1w": {"source": "1d", "max_lookback_days": None},
          "1mo": {"source": "1d", "max_lookback_days": None}}

# to_dict() of the HEAD (pre-B3.1) ProviderCapabilities for these providers, minus "notes"
HEAD_TO_DICT = {
    "yahoo": {
        "frequencies": {
            "1m": {"source": "1m", "max_lookback_days": 29},
            "5m": {"source": "5m", "max_lookback_days": 59},
            "15m": {"source": "15m", "max_lookback_days": 59},
            "30m": {"source": "30m", "max_lookback_days": 59},
            "1h": {"source": "1h", "max_lookback_days": 729},
            "4h": {"source": "1h", "max_lookback_days": 729},
            **_DAILY,
        },
        "asset_classes": ["equity", "etf", "index", "fx", "crypto", "future"],
        "requires_api_key": False, "rate_limit_per_minute": 60,
        "supplies_adjusted_close": True, "supplies_corporate_actions": True,
    },
    "b3_cotahist": {
        "frequencies": _DAILY, "asset_classes": ["equity", "etf", "fund"],
        "requires_api_key": False, "rate_limit_per_minute": 10,
        "supplies_adjusted_close": False, "supplies_corporate_actions": False,
    },
    "tesouro_direto": {
        "frequencies": _DAILY, "asset_classes": ["fixed_income"],
        "requires_api_key": False, "rate_limit_per_minute": 10,
        "supplies_adjusted_close": False, "supplies_corporate_actions": True,
    },
    "bcb_sgs": {
        "frequencies": {}, "asset_classes": [],
        "requires_api_key": False, "rate_limit_per_minute": 30,
        "supplies_adjusted_close": False, "supplies_corporate_actions": False,
    },
}


@pytest.fixture
def real_providers(tmp_path):
    return {
        "yahoo": YahooFinanceProvider(),
        "b3_cotahist": B3CotahistProvider(cache_dir=tmp_path),
        "tesouro_direto": TesouroDiretoProvider(cache_dir=tmp_path),
        "bcb_sgs": BCBProvider(),
    }


def test_real_providers_market_and_series_capabilities_are_coherent(real_providers):
    for code, p in real_providers.items():
        assert p.supports(MarketDataCapability) is p.supports_bars, code
        assert p.supports(SeriesCapability) is bool(p.supports_series), code
    assert real_providers["yahoo"].supports(MarketDataCapability)
    assert real_providers["b3_cotahist"].supports(MarketDataCapability)
    assert real_providers["tesouro_direto"].supports(MarketDataCapability)
    assert not real_providers["bcb_sgs"].supports(MarketDataCapability)
    assert real_providers["bcb_sgs"].supports(SeriesCapability)
    assert not real_providers["yahoo"].supports(SeriesCapability)


def test_legacy_corporate_actions_flag_means_events_in_bars_not_a_dataset(real_providers):
    for code in ("yahoo", "tesouro_direto"):
        p = real_providers[code]
        assert p.capabilities.market_data.bars_include_events is True, code
        assert p.capabilities.supplies_corporate_actions is True, code   # legacy reader unchanged
        assert p.capabilities.corporate_actions is None, code
        assert p.supports(CorporateActionsCapability) is False, code
    b3 = real_providers["b3_cotahist"]
    assert b3.capabilities.market_data.bars_include_events is False
    assert b3.capabilities.supplies_corporate_actions is False


def test_real_providers_to_dict_keeps_head_keys_and_values(real_providers):
    for code, p in real_providers.items():
        d = p.capabilities.to_dict()
        expected = HEAD_TO_DICT[code]
        for key, value in expected.items():
            assert d[key] == value, (code, key)
        assert d["notes"] == p.capabilities.notes
        assert set(expected) | {"notes"} <= set(d)
        summary = d["capabilities"]
        assert summary["market_data"]["declared"] is (code != "bcb_sgs")
        assert summary["corporate_actions"] == {"declared": False}
    md = real_providers["yahoo"].capabilities.to_dict()["capabilities"]["market_data"]
    assert md["bars_include_events"] is True
    assert md["native_frequencies"]["1m"] == 29


def test_check_availability_preserved_on_real_providers(real_providers):
    yp = real_providers["yahoo"]
    with pytest.raises(DataUnavailableError) as ei:
        yp.check_availability(Frequency.M1, date(2019, 1, 1), date(2019, 2, 1), today=date(2026, 9, 22))
    assert "only keeps 1m bars for the last 29 days" in str(ei.value)
    assert ei.value.suggestion.startswith("Use a start date on/after 2026-08-24 or one of: ")
    assert "1d" in ei.value.suggestion
    assert yp.check_availability(Frequency.W1, date(2010, 1, 1), date(2020, 1, 1)) == Frequency.D1
    assert real_providers["b3_cotahist"].check_availability(
        Frequency.MO1, date(2000, 1, 1), date(2001, 1, 1)) == Frequency.D1
    with pytest.raises(DataUnavailableError) as ei:
        real_providers["tesouro_direto"].check_availability(Frequency.H1, date(2020, 1, 1), date(2020, 2, 1))
    assert ei.value.suggestion == "Supported frequencies: 1d, 1w, 1mo."
    with pytest.raises(DataUnavailableError) as ei:
        real_providers["bcb_sgs"].check_availability(Frequency.D1, date(2020, 1, 1), date(2020, 2, 1))
    assert "does not provide 1d bars" in str(ei.value)
    with pytest.raises(DataUnavailableError, match="End date is before start date"):
        yp.check_availability(Frequency.D1, date(2020, 2, 1), date(2020, 1, 1))


def test_fetch_asset_info_default_is_none():
    assert AdvancedDummyProvider().fetch_asset_info("X") is None


def test_market_data_with_legacy_market_fields_raises():
    md = MarketDataCapability(native_frequencies={Frequency.D1: None})
    with pytest.raises(ValueError, match="legacy market fields"):
        ProviderCapabilities(market_data=md, native_frequencies={Frequency.H1: 30})
    with pytest.raises(ValueError, match="supplies_corporate_actions"):
        ProviderCapabilities(market_data=md, supplies_corporate_actions=True)
    # the exact mirror (what dataclasses.replace passes back in) is not ambiguous
    caps = ProviderCapabilities(market_data=md)
    assert dataclasses.replace(caps, notes="x").market_data == md


def test_legacy_fields_without_native_frequencies_are_not_lost():
    caps = ProviderCapabilities(supplies_adjusted_close=True, asset_classes=(AssetClass.EQUITY,))
    assert caps.market_data is not None
    assert caps.market_data.supplies_adjusted_close is True
    assert caps.market_data.asset_classes == (AssetClass.EQUITY,)
    # a derived frequency without its native source is rejected instead of silently dropped
    with pytest.raises(ValueError, match="derived_frequencies"):
        ProviderCapabilities(derived_frequencies={Frequency.W1: Frequency.D1})


def test_new_style_market_data_mirrors_legacy_readers():
    caps = ProviderCapabilities(market_data=MarketDataCapability(
        native_frequencies={Frequency.D1: None}, bars_include_events=True, supplies_adjusted_close=True))
    assert caps.supplies_corporate_actions is True
    assert caps.supplies_adjusted_close is True
    assert caps.native_frequencies == {Frequency.D1: None}
    assert caps.to_dict()["supplies_corporate_actions"] is True


def test_supports_unknown_capability_raises():
    class NotACapability:
        pass

    with pytest.raises(ValueError, match="Unknown capability class"):
        AdvancedDummyProvider().supports(NotACapability)


def test_declared_series_capability_drives_supports_series():
    class SeriesOnly(DataProvider):
        code = "series_only"
        name = "Series only"

        @property
        def capabilities(self):
            return ProviderCapabilities(series=SeriesCapability(supported=True))

    class Contradiction(SeriesOnly):
        supports_series = False

    assert SeriesCapability().supported is False
    assert SeriesOnly().supports_series is True
    assert SeriesOnly().supports(SeriesCapability) is True
    with pytest.raises(ValueError, match="contradicts"):
        Contradiction().supports(SeriesCapability)
