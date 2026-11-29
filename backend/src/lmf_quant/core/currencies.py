"""Currency codes of listings: ISO 4217 codes, quotation sub-units and crypto monetary assets.

Sub-units: some venues quote in a fraction of the currency (the London Stock Exchange quotes
many lines in pence, reported by providers as ``GBp`` or ``GBX``). A listing then keeps the ISO
currency (``GBP``) as its trading currency and ``price_scale = 0.01``: prices as delivered x
price_scale = prices in the trading currency. The scale is applied once, when bars are loaded
for a backtest, and reported. Nothing is guessed: an unknown code is rejected.

Crypto monetary assets (USDT, USDC, ...) are DISTINCT currencies. A stablecoin is not the
currency it tracks; it can depeg. Conversion needs a registered rate series; until one exists
the FX layer answers DATA NOT AVAILABLE.
"""

from __future__ import annotations

from lmf_quant.core.errors import ValidationError

# provider code -> (ISO currency, price_scale); case-sensitive on purpose: GBP != GBp
SUBUNITS: dict[str, tuple[str, float]] = {
    "GBp": ("GBP", 0.01), "GBX": ("GBP", 0.01),
    "ZAc": ("ZAR", 0.01), "ZAC": ("ZAR", 0.01),
    "ILA": ("ILS", 0.01),
}
STABLECOINS = {"USDT": "USD", "USDC": "USD", "DAI": "USD", "BUSD": "USD", "EURC": "EUR"}  # coin -> reference
CRYPTO_CURRENCIES = {"BTC", "ETH", *STABLECOINS}
# Market conventions that are NOT ISO 4217 codes and are rejected, never normalized (B3.5.4 decision a6, 2026-10-09).
# CNH (offshore renminbi): ISO 4217 has CNY only. Mapping CNH -> CNY would silently equate the offshore and onshore
# rates; an HK RMB counter is registered in CNY (as Yahoo reports it) and warned when converted with the onshore rate.
NON_ISO_REJECTED = {
    "CNH": "'CNH' (offshore renminbi) is a market convention, not an ISO 4217 currency code; it is rejected, never "
           "mapped to CNY. Register the listing in CNY (the ISO code): conversions then use the onshore CNY fixing "
           "and say so.",
}


def normalize_currency(code: str) -> tuple[str, float]:
    """(trading currency, price_scale) of a quotation currency code as a provider reports it."""
    raw = (code or "").strip()
    if not raw:
        raise ValidationError("Currency is required.")
    if raw in SUBUNITS:
        return SUBUNITS[raw]
    up = raw.upper()
    if up in SUBUNITS:               # GBX / ZAC / ILA in any case
        return SUBUNITS[up]
    if up in NON_ISO_REJECTED:
        raise ValidationError(NON_ISO_REJECTED[up])
    if not (3 <= len(up) <= 5 and up.isalnum()):
        raise ValidationError(f"Unrecognized currency code '{code}'.")
    return up, 1.0


def is_stablecoin(code: str) -> bool:
    return code.upper() in STABLECOINS
