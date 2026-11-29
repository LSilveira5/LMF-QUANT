"""A backtest run as a background job (B4.1.0b): the same engine call as ``POST /backtests``, with

* submission checks that give the SAME errors as the synchronous endpoint (config -> FastAPI 422 body, strategy version gate
  -> 422 ``StrategyVersionError``) so a bad request is refused up front, never queued;
* the submit instant recorded as the PREFERRED knowledge instant (``_knowledge_as_of`` in the stored params, never
  client-settable): the runner uses it unless ledger rows of the run's listings were written or withdrawn after it (the job's own
  downloads, or another writer), in which case the knowledge instant is the DB clock after the downloads, as for a synchronous
  run; the effective instant is recorded in the result;
* progress STAGES (no migration: the stage rides in the existing ``jobs.message`` text as a stable prefix and the API derives
  ``stage`` from it, see ``job_stage``): written by the data-service ``stage_hook`` (planning / fetching / persisting of a
  download, called by ``MarketDataService.ensure_*``), by a data-service subclass around ``get_bars`` and by the handler
  around ``run()`` (no hook inside the runner: its functions are pinned). A percentage is only ever a REAL count
  (listing k of N); an unknown extent leaves the stored fraction untouched (the UI shows an indeterminate bar);
* cooperative cancellation before each listing load and once more after the engine returns, before the commit. The runner
  never commits (the handler / worker do), so a cancelled or failed job leaves no backtest (all-or-nothing).

The job stores ``params`` as submitted (the config itself, or ``{"config": {...}}``) plus the reserved pin key; ``GET /jobs``
never returns ``params``."""

from __future__ import annotations

import re
from datetime import UTC, datetime

import pandas as pd
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy import text
from sqlalchemy.orm import Session

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.core.errors import (
    DataQualityError,
    DataUnavailableError,
    JobCancelled,
    LMFError,
    NotFoundError,
    OperationTimeoutError,
    ProviderError,
    ValidationError,
)
from lmf_quant.data.service import MarketDataService
from lmf_quant.jobs.queue import JobContext

PIN_KEY = "_knowledge_as_of"          # reserved key of the stored params: ISO-8601 UTC instant fixed at submit
INTERNAL_ERROR_TEXT = "Erro interno inesperado; detalhes no log da API."     # the sync endpoint's 500 body
CANCEL_TEXT = "Cancelled by the user."


def config_params(params: dict) -> dict:
    """The BacktestConfig payload of a job's params: the params themselves, or ``params["config"]`` when that is the only
    key (the shape the other study kinds use). The reserved pin key is never part of the config."""
    p = {k: v for k, v in params.items() if k != PIN_KEY}
    if set(p) == {"config"} and isinstance(p["config"], dict):
        return p["config"]
    return p


def parse_config(params: dict) -> BacktestConfig:
    return BacktestConfig.model_validate(config_params(params))


def prepare_submit(session: Session, params: dict, now: datetime | None = None) -> dict:
    """Validate a backtest submission exactly as ``POST /backtests`` would and return the params to store (the pin added).

    * an invalid config -> ``RequestValidationError`` with FastAPI's own error list (``loc`` prefixed with ``body``), which
      the API renders as the same 422 body the synchronous endpoint gives;
    * the strategy version gate (``strategy_gate``, a NEW run) -> ``StrategyVersionError`` (422) / unknown strategy
      ``ValidationError`` (422).
    A client-supplied pin key is discarded."""
    from lmf_quant.strategies.identity import strategy_gate
    from lmf_quant.strategies.registry import get_strategy_class

    try:
        cfg = parse_config(params)
    except PydanticValidationError as exc:
        raise RequestValidationError([{**e, "loc": ("body", *e.get("loc", ()))} for e in exc.errors(include_url=False)]) from None
    strategy_gate(session, get_strategy_class(cfg.strategy))
    stored = {k: v for k, v in params.items() if k != PIN_KEY}
    # the DATABASE clock (``clock_timestamp()``), the one ``first_seen_at`` / ``ingested_at`` use (and the runner's own "now",
    # B4.1.0b): a skew between the API host and the database must not move the instant relative to the stored knowledge
    stored[PIN_KEY] = (now or session.scalar(text("SELECT clock_timestamp()"))).astimezone(UTC).isoformat()
    return stored


def _pinned(params: dict):
    v = params.get(PIN_KEY)
    if not v:
        return None                       # a job enqueued without the pin (tests / direct enqueue): the runner's own now()
    t = pd.Timestamp(v)
    return t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")


_STAGE_MSG = re.compile(r"^(planning|fetching|persisting): (bars|series) (.*)$", re.S)
_LOAD_MSG = re.compile(r"^loading data: (.+?) \((?:listing )?(\d+)(?: of (\d+))?\)")


def job_stage(kind: str, status: str, message: str | None) -> dict | None:
    """The stage of a backtest job derived from its stored status and ``message`` (None for other kinds).

    ``{"stage": queued|planning|fetching|persisting|running|succeeded|failed|cancelled, "label": symbol/series or None,
    "current": k or None, "total": N or None, "determinate": bool}``. ``determinate`` is True only when ``current``/``total``
    are a real count (listing k of N); otherwise a client shows an indeterminate indicator."""
    if kind != "backtest":
        return None
    out = {"stage": None, "label": None, "current": None, "total": None, "determinate": False}
    if status in ("queued", "succeeded", "failed", "cancelled"):
        out["stage"] = status
        return out
    m = message or ""
    if (hit := _STAGE_MSG.match(m)):
        out["stage"], out["label"] = hit.group(1), hit.group(3)
    elif (hit := _LOAD_MSG.match(m)):
        out["stage"], out["label"], out["current"] = "fetching", hit.group(1), int(hit.group(2))
        if hit.group(3):
            out["total"] = int(hit.group(3))
            out["determinate"] = True
    elif m.startswith("loading data"):
        out["stage"] = "fetching"
    elif m.startswith("running the engine"):
        out["stage"] = "running"
    else:
        out["stage"] = "planning"          # "validating" (and a job that has not reported anything yet)
    return out


class JobMarketData(MarketDataService):
    """The data service of a backtest job: reports "loading data: SYMBOL (k of N)" the first time each listing is read and
    checks the cancel flag before each load. Behaviour otherwise identical (``get_bars`` delegates to the parent)."""

    def __init__(self, session: Session, ctx: JobContext, total: int | None, **kw):
        super().__init__(session, **kw)
        self._job_ctx, self._job_total, self._job_seen = ctx, total, set()
        self.cancel_check = ctx.cancelled     # B4.1.0b: polled by ensure_bars between provider calls / lock waits
        self.stage_hook = self._on_stage      # B4.1.0b: planning / fetching / persisting of a download (set per instance)
        self._last_stage: tuple | None = None
        self._engine_started, self._depth = False, 0

    def _set_running(self, fraction: float | None = None) -> None:
        """The engine is running (the listings are loaded): report it, unless it is already the reported stage."""
        self._engine_started = True
        if self._last_stage == ("running", None, None):
            return
        self._last_stage = ("running", None, None)
        self._job_ctx.progress(fraction, "running the engine", force=True)

    def _nested(self, fn, *a, engine: bool = False, **kw):
        """Run a data call of the engine phase. A download inside it reports planning/fetching/persisting through the hook
        (``ensure_*``); when the call returns at the top level and the engine had started, the stage goes back to "running"
        (the hook has no "done" event). ``engine``: a call only the engine makes after the listings are loaded
        (``rate_growth`` / ``benchmark_growth``): the engine is running even for a universe (N unknown)."""
        top = self._depth == 0
        if top and engine:
            self._set_running()
        self._depth += 1
        try:
            return fn(*a, **kw)
        finally:
            self._depth -= 1
            if top and self._engine_started:
                self._set_running()

    def ensure_bars(self, *a, **kw):
        self._depth += 1                 # a series download nested in a bars download is not an engine-phase call
        try:
            return super().ensure_bars(*a, **kw)
        finally:
            self._depth -= 1

    def ensure_series(self, *a, **kw):
        return self._nested(super().ensure_series, *a, **kw)

    def load_series(self, *a, **kw):
        return self._nested(super().load_series, *a, **kw)

    def rate_growth(self, *a, **kw):
        return self._nested(super().rate_growth, *a, engine=True, **kw)

    def benchmark_growth(self, *a, **kw):
        return self._nested(super().benchmark_growth, *a, engine=True, **kw)

    def _on_stage(self, stage: str, info: dict) -> None:
        """Record a download phase. Same (stage, kind, label) again is skipped (cheap); a change forces one write. The cancel
        flag is checked here, so a cancel lands between phases (JobCancelled propagates out of ensure_*)."""
        key = (stage, info.get("kind"), info.get("label"))
        if self._job_ctx.cancelled():
            raise JobCancelled(CANCEL_TEXT)
        if key == self._last_stage:
            return
        self._last_stage = key
        self._job_ctx.progress(None, f"{stage}: {info.get('kind', 'bars')} {info.get('label', '')}".rstrip(), force=True)

    def get_bars(self, asset, *args, **kwargs):
        key = getattr(asset, "id", None) or getattr(asset, "symbol", None)
        new = key not in self._job_seen
        if new:
            if self._job_ctx.cancelled():
                raise JobCancelled(CANCEL_TEXT)
            self._job_seen.add(key)
            k, n = len(self._job_seen), self._job_total
            label = f"loading data: {asset.symbol} ({k} of {n})" if n and k <= n else f"loading data: {asset.symbol} (listing {k})"
            # a fraction only from a REAL count (listing k of N); a universe (N unknown) leaves the stored fraction as is
            self._job_ctx.progress(0.05 + 0.55 * min(k, n) / n if n else None, label, force=True)
        bars = super().get_bars(asset, *args, **kwargs)
        if new and self._job_total and len(self._job_seen) == self._job_total:
            self._set_running(0.65)
        return bars


def run_backtest_job(s: Session, params: dict, ctx: JobContext) -> dict:
    from lmf_quant.backtest.runner import BacktestRunner

    ctx.progress(0.02, "validating", force=True)
    cfg = parse_config(params)
    if ctx.cancelled():
        raise JobCancelled(CANCEL_TEXT)
    total = None if cfg.universe is not None else len(cfg.assets)
    # B4.1.0b (review H1): the submit instant is PREFERRED, not imposed - it governs unless the run's own download phase
    # brought ledger rows first seen after it; then the instant is the database clock after the downloads (as POST /backtests)
    runner = BacktestRunner(s, data=JobMarketData(s, ctx, total), knowledge_floor=_pinned(params))
    out = runner.run(cfg)
    # the runner persisted into the session only (nothing is committed yet): a cancel or a timeout here still leaves nothing
    if ctx.cancelled(fresh=True):
        raise JobCancelled(CANCEL_TEXT)
    s.commit()
    bt = out.backtest
    return {"backtest_id": str(bt.id), "config_hash": bt.config_hash, "dataset_hash": bt.dataset_hash,
            "knowledge_as_of": runner.knowledge_as_of_iso()}


# --- structured failure (the body the synchronous endpoint would have returned) --------------------------------

def http_status_of(exc: BaseException) -> int:
    if isinstance(exc, (ValidationError, DataQualityError, DataUnavailableError)):
        return 422
    if isinstance(exc, NotFoundError):
        return 404
    if isinstance(exc, ProviderError):
        return 502
    if isinstance(exc, OperationTimeoutError):
        return 504
    return 500


def failure_detail(exc: BaseException) -> dict:
    """``job.error_detail`` of a failed backtest job: ``error``/``detail`` as in the sync body, ``error_type`` (the key the
    other job kinds use), the HTTP status the sync endpoint would have answered, ``suggestion`` when the error has one, and
    for a data-quality block the unchanged payload (full error list + override fields). Never a traceback / SQL / path:
    an error that is not a domain error (``LMFError``) is the generic internal-error text."""
    from lmf_quant.core.errors import structured_error

    if not isinstance(exc, LMFError):
        return {"error": "InternalServerError", "error_type": "InternalServerError", "detail": INTERNAL_ERROR_TEXT,
                "http_status": 500}
    name = type(exc).__name__
    out = {"error": name, "error_type": name, "detail": str(exc), "http_status": http_status_of(exc)}
    if getattr(exc, "suggestion", None):
        out["suggestion"] = exc.suggestion
    out.update(structured_error(exc) or {})
    if getattr(exc, "study_candidate", None):          # B4.1.5: the candidate of a strategy_comparison study that failed
        out["candidate"] = exc.study_candidate
    return out


def timeout_detail(message: str) -> dict:
    return {"error": "JobTimeout", "error_type": "JobTimeout", "detail": message, "http_status": 504}
