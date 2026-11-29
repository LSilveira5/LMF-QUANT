"""Commodity spot prices with free, approved sources.

Every entry was checked on 2026-09-24: the FRED series exist, their units and copyright labels are
those shown on the series pages; the EIA series ids are those of EIA's spot-price table. A commodity
without a free daily source is listed in ``NOT_AVAILABLE`` with the reason and answers DATA NOT
AVAILABLE; its futures (CSV of individual contracts) are the alternative.

A spot price here is an ASSESSMENT at a delivery location, not an exchange: listings use the venue
code ``OTCSPOT`` (no trading calendar), bars are close-only, and backtests on them must execute at
the next close (no open is published).
"""

from __future__ import annotations

from dataclasses import dataclass

from lmf_quant.core.errors import DataUnavailableError


@dataclass(frozen=True)
class SpotCommodity:
    code: str
    name: str
    location: str
    quote_unit: str           # the price is USD per this unit
    currency: str
    sources: tuple[tuple[str, str, str], ...]   # (provider, provider_symbol, licence label) in order of use


PD = "Public Domain: Citation Requested (FRED label); origin EIA (spot assessments from Refinitiv/LSEG)"
SPOT: dict[str, SpotCommodity] = {c.code: c for c in [
    SpotCommodity("WTI", "Crude oil WTI", "Cushing, Oklahoma (FOB)", "bbl", "USD",
                  (("fred", "DCOILWTICO", PD), ("eia", "petroleum/pri/spt:RWTC", "EIA API v2, public domain"))),
    SpotCommodity("BRENT", "Crude oil Brent", "Europe (FOB)", "bbl", "USD",
                  (("fred", "DCOILBRENTEU", PD), ("eia", "petroleum/pri/spt:RBRTE", "EIA API v2, public domain"))),
    SpotCommodity("HENRY_HUB", "Natural gas", "Henry Hub, Louisiana", "MMBtu", "USD", (("fred", "DHHNGSP", PD),)),
    SpotCommodity("HEATING_OIL_NYH", "No. 2 heating oil", "New York Harbor", "gal", "USD", (("fred", "DHOILNYH", PD),)),
    SpotCommodity("GASOLINE_NYH", "Conventional gasoline, regular", "New York Harbor", "gal", "USD",
                  (("fred", "DGASNYH", PD),)),
    SpotCommodity("PROPANE_MB", "Propane", "Mont Belvieu, Texas", "gal", "USD", (("fred", "DPROPANEMBTX", PD),)),
]}

NOT_AVAILABLE: dict[str, str] = {
    "GOLD": "LBMA gold prices are licensed; the former FRED series GOLDAMGBD228NLBM no longer exists (checked "
            "2026-09-24). Use gold futures (COMEX GC) imported as CSV.",
    "SILVER": "no free daily spot source among the approved ones; use silver futures (COMEX SI) as CSV.",
    "COPPER": "only a MONTHLY global price (IMF, FRED PCOPPUSDM, 'Copyrighted: Citation Required') - not a daily "
              "spot; use copper futures (COMEX HG) as CSV, or the monthly series as research data.",
    "WHEAT": "only a MONTHLY global price (IMF, FRED PWHEAMTUSDM, 'Copyrighted: Citation Required'); use wheat "
             "futures (CBOT ZW) as CSV.",
    "CORN": "no free daily spot source among the approved ones; use corn futures (CBOT ZC) as CSV.",
    "SOYBEANS": "no free daily spot source among the approved ones; use soybean futures (CBOT ZS) as CSV.",
}


def spot_commodity(code: str) -> SpotCommodity:
    c = code.strip().upper()
    if c in SPOT:
        return SPOT[c]
    reason = NOT_AVAILABLE.get(c, "not in the list of commodities with an approved free source")
    raise DataUnavailableError(f"DATA NOT AVAILABLE: spot price of {c}: {reason}",
                               suggestion=f"Available spot commodities: {', '.join(sorted(SPOT))}.")
