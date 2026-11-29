"""SEC EDGAR fundamentals adapter for the canonical DataProvider contract."""

from __future__ import annotations

from lmf_quant.core.errors import ValidationError
from lmf_quant.data.providers.base import DataProvider, FundamentalsCapability, ProviderCapabilities
from lmf_quant.fundamentals.base import DocumentRef, FilingRecord, ParsedFinancials, RawFile
from lmf_quant.fundamentals.sec import SecCompany, SECEdgarProvider


class SECProvider(DataProvider):
    """Official SEC submissions and Company Facts provider, keyed by CIK."""

    code = "sec"
    name = "SEC EDGAR fundamentals"

    def __init__(
        self,
        user_agent: str | None = None,
        per_second: float | None = None,
        client=None,
        limiter=None,
    ):
        self._provider = SECEdgarProvider(
            user_agent=user_agent,
            per_second=per_second,
            client=client,
            limiter=limiter,
        )
        self._caps = ProviderCapabilities(
            fundamentals=FundamentalsCapability(supported=True, point_in_time=True),
            notes=(
                "Official SEC EDGAR submissions and Company Facts. CIK is the regulatory identity; "
                "ticker, exchange, ISIN and listing history are not used as identity."
            ),
            rate_limit_per_minute=600,
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def fetch_company(self, cik: str | int) -> RawFile:
        self.require_capability(FundamentalsCapability, "fetch_company", str(cik))
        return self._provider.fetch_company(cik)

    @staticmethod
    def parse_company(raw: RawFile) -> tuple[SecCompany, ParsedFinancials]:
        return SECEdgarProvider.parse_company(raw)

    def fetch_financials(self, cik: str | int) -> RawFile:
        return self.fetch_company(cik)

    def parse_financials(self, raw: RawFile, form: str | None = None) -> ParsedFinancials:
        return self.parse_company(raw)[1]

    def document_ref(self, filing: FilingRecord) -> DocumentRef:
        return self._provider.document_ref(filing)

    @staticmethod
    def supported_identifier(identifier: str) -> str:
        value = identifier.strip()
        if not value.isdigit() or len(value) > 10:
            raise ValidationError(f"SEC provider requires a numeric CIK, got {identifier!r}.")
        return value.zfill(10)
