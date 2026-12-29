"""Provider registry: the only place that knows concrete provider classes.

Add a provider by implementing ``DataProvider`` and listing it here (plus a seed row).
"""

from __future__ import annotations

from functools import lru_cache

from lmf_quant.core.errors import ValidationError
from lmf_quant.data.providers.alpaca import AlpacaProvider
from lmf_quant.data.providers.aneel import ANEELProvider
from lmf_quant.data.providers.b3_cotahist import B3CotahistProvider
from lmf_quant.data.providers.base import DataProvider
from lmf_quant.data.providers.bcb_sgs import BCBProvider
from lmf_quant.data.providers.binance_fx import BinanceStablecoinFXProvider
from lmf_quant.data.providers.binance_public import BinancePublicDataProvider
from lmf_quant.data.providers.bls import BLSProvider
from lmf_quant.data.providers.boj import BOJProvider
from lmf_quant.data.providers.cftc import CFTCProvider
from lmf_quant.data.providers.coinbase_public import CoinbasePublicProvider
from lmf_quant.data.providers.cvm import CVMInstrumentReferenceProvider
from lmf_quant.data.providers.cvm_funds import CVMFundsProvider
from lmf_quant.data.providers.ecb import ECBProvider
from lmf_quant.data.providers.eia import EIAProvider
from lmf_quant.data.providers.eurostat import EurostatProvider
from lmf_quant.data.providers.factor_libraries import KenFrenchProvider, NEFINProvider
from lmf_quant.data.providers.frb import FederalReserveBoardProvider
from lmf_quant.data.providers.fred import FREDProvider
from lmf_quant.data.providers.gleif import GLEIFProvider
from lmf_quant.data.providers.nyfed import NYFedProvider
from lmf_quant.data.providers.ons import ONSProvider
from lmf_quant.data.providers.openfigi import OpenFIGIProvider
from lmf_quant.data.providers.sec import SECProvider
from lmf_quant.data.providers.sina import SinaProvider
from lmf_quant.data.providers.sse_reference import SSEReferenceProvider
from lmf_quant.data.providers.tencent import TencentProvider
from lmf_quant.data.providers.tesouro_direto import TesouroDiretoProvider
from lmf_quant.data.providers.twse_openapi import TWSEOpenAPIProvider
from lmf_quant.data.providers.us_treasury import USTreasuryProvider
from lmf_quant.data.providers.yahoo import YahooFinanceProvider


class ProviderRegistry:
    def __init__(self, providers: list[DataProvider]):
        from lmf_quant.data.licensing import is_blocked

        # a provider whose licence record is BLOCKED (data/licensing.py, e.g. b3_company_events) is never registered
        blocked = sorted(p.code for p in providers if is_blocked(p.code))
        if blocked:
            raise ValidationError(f"Provider(s) {blocked} are BLOCKED by the licence record (data/licensing.py): "
                                  "record a licence decision before registering them.")
        self._providers = {p.code: p for p in providers}

    def get(self, code: str) -> DataProvider:
        try:
            p = self._providers[code]
        except KeyError:
            raise ValidationError(
                f"Unknown or unconfigured data provider '{code}'. Available: {sorted(self._providers)}"
            ) from None
        if not p.is_configured():
            raise ValidationError(f"Provider '{code}' requires credentials that are not configured.")
        return p

    def all(self) -> list[DataProvider]:
        return list(self._providers.values())

    def series_providers(self) -> list[DataProvider]:
        return [p for p in self._providers.values() if p.supports_series]


@lru_cache
def default_registry() -> ProviderRegistry:
    sina = SinaProvider()          # tencent reads its events from it; every CN source shares one serial throttle
    return ProviderRegistry([YahooFinanceProvider(), B3CotahistProvider(), TesouroDiretoProvider(), BCBProvider(),
                             CVMInstrumentReferenceProvider(), SECProvider(),
                             FREDProvider(), USTreasuryProvider(), NEFINProvider(), KenFrenchProvider(),
                             AlpacaProvider(), BinancePublicDataProvider(), EIAProvider(), ECBProvider(),
                             NYFedProvider(), CFTCProvider(), GLEIFProvider(),
                             EurostatProvider(), BOJProvider(), OpenFIGIProvider(),
                             BinanceStablecoinFXProvider(), BLSProvider(), FederalReserveBoardProvider(),
                             # B3.5.4 China (decision 2026-10-11): exploratory portal bars + events, SSE official lists
                             TencentProvider(events=sina), sina, SSEReferenceProvider(),
                             # decision 2026-10-15: Coinbase public market data (exploratory; stablecoin/USD FX)
                             CoinbasePublicProvider(),
                             # B3.5.6 Taiwan: official TWSE OpenAPI (OGDL v1.0): reference + forward raw daily archive
                             TWSEOpenAPIProvider(),
                             # v2.0 (2026-12-10): CVM daily fund reports - quota of funds that are not exchange-listed
                             CVMFundsProvider(),
                             # 2026-12-28: Brazilian power sector series (ONS, CC-BY; ANEEL, ODbL)
                             ONSProvider(), ANEELProvider()])
