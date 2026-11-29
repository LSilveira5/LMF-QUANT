"""GLEIF - Legal Entity Identifier (LEI) of an issuer, looked up by its official registration number.

API (no key; verified 2026-10-07): ``https://api.gleif.org/api/v1/lei-records?filter[entity.registeredAs]=<id>``
(JSON:API, ``application/vnd.api+json``). Each record: ``attributes.lei``, ``entity.legalName.name``,
``entity.registeredAt.id`` (the registration authority, e.g. ``RA000681`` = Receita Federal do Brasil, Cadastro
Nacional da Pessoa Juridica), ``entity.registeredAs`` (the number AS WRITTEN by that authority - for the CNPJ the
punctuated form ``33.000.167/0001-01``), ``entity.jurisdiction``, ``entity.status`` and ``registration``
(``status`` ISSUED/LAPSED/..., ``initialRegistrationDate``, ``lastUpdateDate``, ``corroborationLevel``).
``meta.goldenCopy.publishDate`` dates the data set served. ``filter[entity.registeredAt.id]`` is rejected (HTTP 400),
so the authority is checked here on every record.

Terms (CONFIRMED, read 2026-10-07): GLEIF "Terms of Use" for the LEI data access service,
https://www.gleif.org/en/meta/lei-data-terms-of-use - the access service is free and "The data available through
the Access Service are provided under the CC0 licence". GLEIF may suspend or modify the service.

Matching rule: an LEI is linked to a company ONLY through an exact official identifier - the registration authority
of the company's tax id (CNPJ -> RA000681, jurisdiction BR) and ``registeredAs`` equal to the formatted CNPJ.
Never by name. Zero matches = no link; more than one = ambiguous, no link (reported). The ISIN-to-LEI relationship
files (GLEIF + ANNA) are NOT used: their licence was not stated on the download page read on 2026-10-07.

Not point in time: the API serves the CURRENT golden copy. ``initialRegistrationDate`` is history; every other field
describes the record on the retrieval date. Enrichment only: an LEI never creates a company, security or listing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

import httpx

from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.providers.base import (
    DataProvider,
    IdentifierMappingCapability,
    ProviderCapabilities,
    RateLimiter,
)

API_URL = "https://api.gleif.org/api/v1/lei-records"
TERMS_URL = "https://www.gleif.org/en/meta/lei-data-terms-of-use"
CNPJ_AUTHORITY = "RA000681"     # Receita Federal do Brasil - Cadastro Nacional da Pessoa Juridica (verified)
_LEI = re.compile(r"^[A-Z0-9]{18}[0-9]{2}$")


def format_cnpj(digits: str) -> str:
    """'33000167000101' -> '33.000.167/0001-01' (the form GLEIF stores for RA000681)."""
    if not re.fullmatch(r"\d{14}", digits or ""):
        raise DataUnavailableError(f"'{digits}' is not a 14-digit CNPJ.")
    return f"{digits[:2]}.{digits[2:5]}.{digits[5:8]}/{digits[8:12]}-{digits[12:]}"


def lei_checksum_ok(lei: str) -> bool:
    """ISO 17442 check digits (ISO 7064 MOD 97-10, as for IBAN)."""
    if not _LEI.match(lei or ""):
        return False
    return int("".join(str(int(ch, 36)) for ch in lei)) % 97 == 1


@dataclass(frozen=True)
class LEIRecord:
    lei: str
    legal_name: str
    registration_authority: str | None
    registered_as: str | None
    jurisdiction: str | None
    entity_status: str | None
    registration_status: str | None
    initial_registration: date | None
    last_update: str | None
    corroboration: str | None
    golden_copy: str | None


def _date(value) -> date | None:
    return date.fromisoformat(value[:10]) if isinstance(value, str) and len(value) >= 10 else None


def parse_records(payload) -> list[LEIRecord]:
    try:
        data = payload["data"]
        golden = (payload.get("meta") or {}).get("goldenCopy", {}).get("publishDate")
        out = []
        for item in data:
            a = item["attributes"]
            e, r = a["entity"], a["registration"]
            out.append(LEIRecord(
                lei=a["lei"], legal_name=(e.get("legalName") or {}).get("name") or "",
                registration_authority=(e.get("registeredAt") or {}).get("id"), registered_as=e.get("registeredAs"),
                jurisdiction=e.get("jurisdiction"), entity_status=e.get("status"), registration_status=r.get("status"),
                initial_registration=_date(r.get("initialRegistrationDate")), last_update=r.get("lastUpdateDate"),
                corroboration=r.get("corroborationLevel"), golden_copy=golden))
    except (KeyError, TypeError, AttributeError) as exc:
        raise ProviderError(f"GLEIF API: unexpected payload ({exc!r}).") from exc
    bad = [x.lei for x in out if not lei_checksum_ok(x.lei)]
    if bad:
        raise ProviderError(f"GLEIF API: invalid LEI check digits {bad[:3]}.")
    return out


class GLEIFProvider(DataProvider):
    code = "gleif"
    name = "GLEIF - Global Legal Entity Identifier Foundation (LEI API)"

    def __init__(self, timeout: float = 60.0, rate_limit_per_minute: int = 30):
        self._timeout = timeout
        self._limiter = RateLimiter(rate_limit_per_minute)
        self._caps = ProviderCapabilities(
            identifier_mapping=IdentifierMappingCapability(supported=True, temporal_resolution=False),
            rate_limit_per_minute=rate_limit_per_minute,
            notes="LEI of an issuer by exact official registration number (CNPJ: RA000681). CC0. Current golden copy "
                  "only (not point in time); enrichment, never creates identity. Self-imposed rate limit.")

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def _get(self, url: str, params: dict) -> httpx.Response:
        self._limiter.acquire()
        try:
            return httpx.get(url, params=params, timeout=self._timeout, follow_redirects=True)
        except httpx.HTTPError as exc:
            raise ProviderError(f"GLEIF request failed: {exc}") from exc

    def records_registered_as(self, registered_as: str) -> list[LEIRecord]:
        """Every LEI record whose ``entity.registeredAs`` equals ``registered_as`` (any authority)."""
        resp = self._get(API_URL, {"filter[entity.registeredAs]": registered_as, "page[size]": "50"})
        if resp.status_code != 200:
            raise ProviderError(f"GLEIF API returned HTTP {resp.status_code}: {resp.text[:160]}")
        try:
            payload = resp.json()
        except ValueError as exc:
            raise ProviderError(f"GLEIF API: non-JSON answer: {resp.text[:120]!r}") from exc
        records = parse_records(payload)
        total = ((payload.get("meta") or {}).get("pagination") or {}).get("total")
        if isinstance(total, int) and total > len(records):
            raise ProviderError(f"GLEIF API: {total} records for '{registered_as}', more than one page; not handled.")
        return records

    def leis_for_cnpj(self, cnpj_digits: str) -> list[LEIRecord]:
        """LEI records registered with the Brazilian CNPJ authority under exactly this CNPJ (jurisdiction BR)."""
        formatted = format_cnpj(cnpj_digits)
        return [r for r in self.records_registered_as(formatted)
                if r.registration_authority == CNPJ_AUTHORITY and r.registered_as == formatted
                and r.jurisdiction == "BR"]
