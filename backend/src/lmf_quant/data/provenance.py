"""Timestamp provenance of each provider: the ORIGINAL zone and convention of the timestamps it
delivers, before the platform turns them into session dates (00:00 UTC of the session's local date).

Recorded in every dataset snapshot (``listing_context`` items, multi-asset block 13) together with
the calendar used for the listing, so a reader of the snapshot knows how "a day" was defined for
each series. Every entry restates what the provider module documents (and what was checked against
the provider's documentation when the provider was written); a provider missing here is reported as
"not documented", never guessed.
"""

from __future__ import annotations

PROVIDER_TIMESTAMPS: dict[str, dict[str, str]] = {
    "b3_cotahist": {"timezone": "America/Sao_Paulo",
                    "convention": "trading date of the record (DATA, positions 3-10); no time of day"},
    "alpaca": {"timezone": "America/New_York",
               "convention": "RFC 3339 UTC timestamps; a daily bar is stamped at New York midnight "
                             "(04:00Z in EDT, 05:00Z in EST): session = New York date"},
    "binance_public": {"timezone": "UTC",
                       "convention": "epoch open time (ms, µs from 2025); a 1d kline covers [00:00, 24:00) UTC: "
                                     "session = UTC date of the open time"},
    "coinbase_public": {"timezone": "UTC",
                        "convention": "epoch seconds of the candle bucket START (UTC); a daily candle covers [00:00, "
                                      "24:00) UTC: session = UTC date of the bucket start"},
    "fred": {"timezone": "America/New_York",
             "convention": "observation date (no time of day), as published by FRED/the source agency"},
    "eia": {"timezone": "America/New_York",
            "convention": "period date (no time of day), as published by the EIA API v2"},
    "twse_openapi": {"timezone": "Asia/Taipei",
                     "convention": "trading date of STOCK_DAY_ALL (ROC year + 1911, no time of day); the file is "
                                   "regenerated overnight (Last-Modified), first-publication instant NOT VERIFIED"},
    "tesouro_direto": {"timezone": "America/Sao_Paulo", "convention": "reference date of the price (no time of day)"},
    "cvm_funds": {"timezone": "America/Sao_Paulo",
                  "convention": "DT_COMPTC, the reference date of the quota (no time of day); delivered to the CVM by "
                                "the next business day and published the morning after"},
    "ons": {"timezone": "America/Sao_Paulo", "convention": "reference date of the file (no time of day)"},
    "aneel": {"timezone": "America/Sao_Paulo",
              "convention": "flag: first day of the month; tariff: later of start of validity and resolution date"},
    "bcb_sgs": {"timezone": "America/Sao_Paulo", "convention": "observation date dd/mm/yyyy (no time of day)"},
    "us_treasury": {"timezone": "America/New_York", "convention": "record date (no time of day)"},
    "yahoo": {"timezone": "exchange timezone of the listing (exchangeTimezoneName)",
              "convention": "epoch timestamps converted to the exchange's local date"},
    "nefin": {"timezone": "America/Sao_Paulo", "convention": "date / month of the factor return"},
    "french": {"timezone": "America/New_York", "convention": "date / month of the factor return"},
    "continuous": {"timezone": "venue timezone of the contracts",
                   "convention": "built at run time from the contracts' session dates"},
}


def provider_timestamps(provider_code: str | None, csv_sources: list[dict] | None = None,
                        venue_timezone: str | None = None) -> dict:
    """Original timezone and convention of a listing's stored timestamps.

    A CSV-backed listing takes them from the import mapping of each file (``CsvSpec.timezone``, the
    venue zone when not given); offset-aware timestamps in a file are converted to the venue zone."""
    if provider_code == "csv" or csv_sources:
        files = []
        for f in csv_sources or []:
            m = f.get("mapping") or {}
            files.append({"sha256": f.get("sha256"), "timezone": m.get("timezone") or venue_timezone,
                          "date_format": m.get("date_format")})
        return {"timezone": sorted({str(f["timezone"]) for f in files}) or [venue_timezone],
                "convention": "structured CSV: dates are session dates; naive timestamps read in the declared zone "
                              "(venue zone by default); offset-aware timestamps converted to the venue zone",
                "files": files}
    info = PROVIDER_TIMESTAMPS.get(provider_code or "")
    if info is None:
        return {"timezone": "not documented", "convention": f"no timestamp note for provider {provider_code!r}"}
    return dict(info)
