from __future__ import annotations

import json

import pytest

from lmf_quant.core.errors import DataUnavailableError
from lmf_quant.data.providers.alpaca import AlpacaProvider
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
from lmf_quant.data.providers.bls import BLSProvider
from lmf_quant.data.providers.boj import BOJProvider
from lmf_quant.data.providers.cftc import CFTCProvider
from lmf_quant.data.providers.cvm import CVMInstrumentReferenceProvider
from lmf_quant.data.providers.ecb import ECBProvider
from lmf_quant.data.providers.eia import EIAProvider
from lmf_quant.data.providers.eurostat import EurostatProvider
from lmf_quant.data.providers.factor_libraries import KenFrenchProvider, NEFINProvider
from lmf_quant.data.providers.frb import FederalReserveBoardProvider
from lmf_quant.data.providers.fred import FREDProvider
from lmf_quant.data.providers.nyfed import NYFedProvider
from lmf_quant.data.providers.sec import SECProvider
from lmf_quant.data.providers.us_treasury import USTreasuryProvider
from lmf_quant.data.registry import default_registry


def test_registered_providers_have_valid_capabilities():
    providers = default_registry().all()
    assert {p.code for p in providers} == {
        "yahoo", "b3_cotahist", "tesouro_direto", "bcb", "cvm", "sec", "fred",
        "us_treasury", "nefin", "french", "alpaca", "binance_public", "eia", "ecb",
        "nyfed", "cftc", "gleif", "eurostat", "boj", "openfigi", "binance_fx",
        "bls", "frb", "tencent", "sina", "sse_reference", "coinbase_public", "twse_openapi",
        "cvm_funds", "ons", "aneel",
    }
    for provider in providers:
        capabilities = provider.capabilities
        assert isinstance(capabilities, ProviderCapabilities)
        serialized = capabilities.to_dict()
        assert json.loads(json.dumps(serialized, sort_keys=True)) == serialized
        assert provider.supports(MarketDataCapability) is provider.supports_bars
        assert provider.supports(SeriesCapability) is bool(provider.supports_series)


@pytest.mark.parametrize("provider", [BCBProvider(), FREDProvider(), NEFINProvider(), KenFrenchProvider(),
                                      ECBProvider(), NYFedProvider(),
                                      CFTCProvider(), EurostatProvider(), BOJProvider(),
                                      BLSProvider(), FederalReserveBoardProvider()])
def test_series_providers_declare_series_capability(provider):
    assert provider.capabilities.series == SeriesCapability(supported=True)
    assert provider.supports(SeriesCapability)


def test_alpaca_declares_the_corporate_actions_it_consumes():
    provider = AlpacaProvider(key_id="key", secret="secret")
    assert provider.supports(CorporateActionsCapability)
    assert provider.capabilities.corporate_actions.actions_supported == (
        "splits", "dividends", "other"
    )


def test_cvm_declares_instrument_reference_only():
    provider = CVMInstrumentReferenceProvider()
    assert provider.supports(InstrumentReferenceCapability)
    assert provider.supports(FundamentalsCapability)
    assert provider.capabilities.fundamentals.point_in_time
    assert not provider.supports(FuturesCapability)


def test_sec_declares_pit_fundamentals():
    provider = SECProvider(user_agent="LMF Test test@example.edu")
    assert provider.supports(FundamentalsCapability)
    assert provider.capabilities.fundamentals.point_in_time


def test_binance_declares_spot_market_data_and_reference():
    provider = next(p for p in default_registry().all() if p.code == "binance_public")
    assert provider.supports(MarketDataCapability)
    assert provider.supports(InstrumentReferenceCapability)
    assert not provider.supports(FundamentalsCapability)
    assert not provider.supports(FuturesCapability)


def test_twse_openapi_declares_reference_and_raw_latest_day_market_data_only():
    provider = next(p for p in default_registry().all() if p.code == "twse_openapi")
    assert provider.supports(MarketDataCapability) and provider.supports(InstrumentReferenceCapability)
    assert provider.capabilities.instrument_reference.supported_identifiers == ("TICKER",)      # no ISIN in the dataset
    assert not provider.capabilities.market_data.supplies_adjusted_close
    assert not provider.supports(CorporateActionsCapability) and not provider.supports(FundamentalsCapability)
    assert not provider.supports(SeriesCapability) and not provider.capabilities.requires_api_key


def test_macro_series_providers_declare_series_capability():
    for provider in (EIAProvider(api_key="test"), FREDProvider(), USTreasuryProvider()):
        assert provider.supports(SeriesCapability)


class DeclaredWithoutImplementation(DataProvider):
    code = "invalid"
    name = "Invalid"

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            fundamentals=FundamentalsCapability(supported=True),
        )


def test_unsupported_capability_is_an_explicit_data_unavailable_error():
    provider = BCBProvider()
    with pytest.raises(DataUnavailableError, match="FuturesCapability"):
        provider.require_capability(FuturesCapability, "fetch_contract", "CLZ6")


def test_capability_declaration_does_not_create_a_silent_method():
    provider = DeclaredWithoutImplementation()
    assert provider.supports(FundamentalsCapability)
    with pytest.raises(AttributeError):
        provider.fetch_fundamentals("security-1", None)


def test_identity_capabilities_are_separate_from_market_data():
    provider = FREDProvider()
    assert provider.supports(MarketDataCapability)
    assert not provider.supports(InstrumentReferenceCapability)
    assert not provider.supports(CorporateActionsCapability)
