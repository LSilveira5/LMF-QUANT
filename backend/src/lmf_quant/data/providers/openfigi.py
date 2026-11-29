"""OpenFIGI - map a listing's ISIN + MIC to its exchange-level FIGI (enrichment, not point in time).

API (verified 2026-10-07): ``POST https://api.openfigi.com/v3/mapping`` with a JSON array of jobs
``[{"idType": "ID_ISIN", "idValue": <ISIN>, "micCode": <MIC>}]``; one answer per job, ``{"data": [...]}`` or
``{"warning": "No identifier found."}`` / ``{"error": "..."}``. Each data item has ``figi`` (exchange level),
``compositeFIGI``, ``shareClassFIGI``, ``ticker``, ``exchCode``, ``securityType``, ... Optional key header
``X-OPENFIGI-APIKEY`` (setting ``LMF_OPENFIGI_API_KEY``; never in code). Limits (API documentation): without a key
25 mapping requests/minute and 10 jobs/request; with a key 25 requests/6 s and 100 jobs. 429 = rate limited.

Terms (CONFIRMED, read 2026-10-07): OpenFIGI Terms of Service (last updated 2018-11-27),
https://www.openfigi.com/docs/terms-of-service - Bloomberg "dedicates FIGI Identifiers to the public domain";
they "may be freely reproduced, distributed, transmitted, used, modified, built upon, or otherwise exploited by
anyone for any purpose". The dedication covers the FIGI IDENTIFIERS only: the related security descriptions
(ticker, exchCode, names, types) are not dedicated - they are used here transiently to report a match and are never
stored. Only the FIGI string is stored.

Not point in time: the mapping is the CURRENT one. One ISIN on one MIC can map to several exchange-level FIGIs
(verified: PETR4 ISIN BRPETRACNPR6 on BVMF -> two FIGIs, exchange codes BS and BN); that is ambiguous and nothing is
chosen. See ``services.figi`` for the storage rule (FIGI is listing-level and resolves
only while the listing is alive).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import httpx

from lmf_quant.config import get_settings
from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.providers.base import (
    DataProvider,
    IdentifierMappingCapability,
    ProviderCapabilities,
    RateLimiter,
)

MAPPING_URL = "https://api.openfigi.com/v3/mapping"
TERMS_URL = "https://www.openfigi.com/docs/terms-of-service"
_FIGI = re.compile(r"^BBG[0-9BCDFGHJKLMNPQRSTVWXYZ]{8}[0-9]$")
_ISIN = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")
_MIC = re.compile(r"^[A-Z0-9]{4}$")


@dataclass(frozen=True)
class FigiMatch:
    """One mapping answer. Only ``figi`` may be stored (public domain); the rest is for reporting only."""

    figi: str
    composite_figi: str | None
    ticker: str | None
    exch_code: str | None
    security_type: str | None


class OpenFIGIProvider(DataProvider):
    code = "openfigi"
    name = "OpenFIGI (Bloomberg) mapping API"

    def __init__(self, api_key: str | None = None, timeout: float = 60.0):
        key = api_key
        if key is None:
            secret = get_settings().openfigi_api_key
            key = secret.get_secret_value() if secret else None
        self._key = key or None
        self._timeout = timeout
        per_minute = 250 if self._key else 25
        self._limiter = RateLimiter(per_minute)
        self._caps = ProviderCapabilities(
            identifier_mapping=IdentifierMappingCapability(supported=True, temporal_resolution=False),
            rate_limit_per_minute=per_minute,
            notes="ISIN + MIC -> exchange-level FIGI (public domain). Current mapping only (not PIT); ambiguous "
                  "answers are reported, never resolved. Only the FIGI string is stored.")

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def _post(self, jobs: list[dict]) -> httpx.Response:
        self._limiter.acquire()
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["X-OPENFIGI-APIKEY"] = self._key
        try:
            return httpx.post(MAPPING_URL, json=jobs, headers=headers, timeout=self._timeout)
        except httpx.HTTPError as exc:
            raise ProviderError(f"OpenFIGI request failed: {exc}") from exc

    def map_isin_on_mic(self, isin: str, mic: str) -> list[FigiMatch]:
        """Exchange-level FIGIs of an ISIN on a MIC (empty list: none found)."""
        isin, mic = (isin or "").strip().upper(), (mic or "").strip().upper()
        if not _ISIN.match(isin) or not _MIC.match(mic):
            raise DataUnavailableError(f"OpenFIGI: '{isin}' / '{mic}' is not an ISIN / MIC.")
        resp = self._post([{"idType": "ID_ISIN", "idValue": isin, "micCode": mic}])
        if resp.status_code != 200:
            raise ProviderError(f"OpenFIGI returned HTTP {resp.status_code}: {resp.text[:160]}")
        try:
            (answer,) = resp.json()
        except (ValueError, TypeError) as exc:
            raise ProviderError(f"OpenFIGI: unexpected answer: {resp.text[:160]!r}") from exc
        if not isinstance(answer, dict):
            raise ProviderError(f"OpenFIGI: unexpected answer: {str(answer)[:160]}")
        if "error" in answer:
            raise ProviderError(f"OpenFIGI mapping error for {isin}/{mic}: {answer['error']}")
        if "data" not in answer:
            if "No identifier found" in str(answer.get("warning", "")):
                return []
            raise ProviderError(f"OpenFIGI: unexpected answer for {isin}/{mic}: {str(answer)[:160]}")
        out = []
        for item in answer["data"]:
            figi = item.get("figi") if isinstance(item, dict) else None
            if not isinstance(figi, str) or not _FIGI.match(figi):
                raise ProviderError(f"OpenFIGI: invalid FIGI {figi!r} for {isin}/{mic}.")
            out.append(FigiMatch(figi, item.get("compositeFIGI"), item.get("ticker"), item.get("exchCode"),
                                 item.get("securityType")))
        return out
