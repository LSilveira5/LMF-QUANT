"""Domain exceptions. The API layer maps these to HTTP status codes."""


class LMFError(Exception):
    """Base class for all domain errors."""


class ValidationError(LMFError):
    """User input is inconsistent (dates, parameters, configuration)."""


class AmbiguousSymbolError(ValidationError):
    """A ticker matches more than one listing: the caller must say which (TICKER:MIC)."""


class StrategyVersionError(ValidationError):
    """A NEW run or study of a strategy whose implementation differs from the one registered for its (code, version):
    the version must be bumped (``strategies.identity``). A reproduction or a snapshot replay is never refused."""


class DataQualityError(ValidationError):
    """A NEW run crosses GRAVE data errors (``data.quality.grave_data_errors``) or imported attributes that are not point in time
    (``data.attribute_pit``) and its configuration does not set the permission of each. ``errors``: {symbol: [{type, date,
    detail}]}, every block the run met; ``override_fields``: the permissions that would release them, one per kind of block -
    one never releases the other."""

    def __init__(self, message: str, errors: dict | None = None, override_fields: list[str] | None = None):
        super().__init__(message)
        self.errors = errors or {}
        self.override_fields = list(override_fields or [OVERRIDE_FIELD])

    def __reduce__(self):
        """Pickle with the structure: the default exception pickle rebuilds from ``args`` (the message only) and
        would drop ``errors`` crossing a process boundary (research grid cells run in a process pool)."""
        return type(self), (self.args[0] if self.args else "", self.errors, self.override_fields), self.__dict__

    def payload(self) -> dict:
        """Structured, JSON-safe form shared by the HTTP 422 body and failed jobs/experiments (the full error
        list, never truncated - the text message lists at most 10 per symbol)."""
        return {"error_type": type(self).__name__, "data_quality_errors": self.errors,
                "override_field": self.override_fields[0], "override_fields": self.override_fields}


OVERRIDE_FIELD = "data_quality_override"
ATTRIBUTES_OVERRIDE_FIELD = "attributes_pit_override"


def structured_error(exc: BaseException) -> dict | None:
    """The machine-readable detail of a failure, stored next to the text ``error`` of a job / experiment; None
    when the failure has no structure beyond its message."""
    if isinstance(exc, DataQualityError):
        return exc.payload()
    # B4.1.3a (audit L12): an invalid rule tree / grid (``strategies.rules.grammar.RuleValidationError``, a domain
    # ValidationError carrying ``issues``) stores its issues by path, as the 422 body does; every other error: None
    if isinstance(exc, ValidationError) and hasattr(exc, "issues") and callable(getattr(exc, "payload", None)):
        out = dict(exc.payload())
        if getattr(exc, "location", None):
            out["location"] = exc.location
        return out
    return None


class DataUnavailableError(LMFError):
    """The provider cannot supply the requested data.

    ``suggestion`` carries a user-facing alternative (e.g. another frequency).
    ``coverage_start`` (optional): the first date the provider CAN serve when the request starts before it (a coverage
    limit of the source, e.g. Alpaca feed iex before 2020-07-27) - the late-entry rule loads from it.
    ``no_bars``: True when the request was valid but no bar exists in the window (``MarketDataService.get_bars``).
    """

    def __init__(self, message: str, suggestion: str | None = None, coverage_start=None, no_bars: bool = False):
        super().__init__(message)
        self.suggestion = suggestion
        self.coverage_start = coverage_start
        self.no_bars = no_bars

    def __reduce__(self):
        """Pickle with the structure (process pools of research studies): the default rebuilds from ``args`` only."""
        return type(self), (self.args[0] if self.args else "", self.suggestion, self.coverage_start,
                            self.no_bars), self.__dict__


class ProviderError(LMFError):
    """A data provider failed (network, rate limit, unexpected payload)."""


class JobCancelled(LMFError):
    """Raised inside a long computation when its job was cancelled."""


class NotFoundError(LMFError):
    """Requested entity does not exist."""


class PayloadTooLargeError(LMFError):
    """An upload / request body is larger than the configured limit (HTTP 413)."""


class QueueFullError(LMFError):
    """The job queue holds ``job_queue_max_pending`` queued jobs: nothing more is accepted until it drains (HTTP 429)."""


class OperationTimeoutError(LMFError):
    """A synchronous request ran past its time limit and was stopped without saving anything (HTTP 504)."""
