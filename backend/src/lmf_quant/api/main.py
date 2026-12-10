"""FastAPI application. OpenAPI docs at /docs (Swagger) and /redoc."""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from psycopg import errors as pg_errors
from sqlalchemy.exc import DBAPIError

from lmf_quant.api.routers import (
    assets,
    backtests,
    curves,
    data,
    experiments,
    fixed_income,
    frontier,
    fundamentals,
    futures,
    fx,
    indicators,
    jobs,
    meta,
    paper,
    portfolio_research,
    reports,
    research,
    risk,
    robustness,
    search,
    securities,
    unified_comparison,
    universes,
    valuation,
    covenants,
    series,
    strategies,
    strategy_definitions,
)
from lmf_quant.config import get_settings
from lmf_quant.config.logging import configure_logging
from lmf_quant.api import auth, policy
from lmf_quant.api.routers import org
from lmf_quant.api.json_guard import JsonBodyGuardMiddleware
from lmf_quant.api.limits import BodySizeLimitMiddleware
from lmf_quant.core.numbers import json_safe
from lmf_quant.core.errors import (
    DataUnavailableError,
    NotFoundError,
    OperationTimeoutError,
    PayloadTooLargeError,
    ProviderError,
    QueueFullError,
    DataQualityError,
    ValidationError,
)
from lmf_quant.core.version import APP_VERSION
from lmf_quant.database.seed import seed_reference_data
from lmf_quant.database.session import ROLE_ENV, _session_factory, set_role
from lmf_quant.strategies.rules.grammar import RuleValidationError

log = logging.getLogger("lmf_quant.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    prev_role = os.environ.get(ROLE_ENV)
    set_role("api")      # PostgreSQL statement / lock / idle-in-transaction limits of the API (database.session)
    with _session_factory()() as session:
        seed_reference_data(session)
        session.commit()
    log.info("api started", extra={"version": APP_VERSION})
    try:
        yield
    finally:     # no leak into later tests / spawned children of the same process
        set_role(prev_role)


def _idle_in_transaction_timeout(orig) -> bool:
    """The server terminated the connection for ``idle_in_transaction_session_timeout`` (SQLSTATE 25P03; psycopg may only
    surface the server's message once the connection is gone)."""
    cls = getattr(pg_errors, "IdleInTransactionSessionTimeout", None)
    return (cls is not None and isinstance(orig, cls)) or "idle-in-transaction timeout" in str(orig)


def create_app() -> FastAPI:
    settings = get_settings()
    jwt_mode = auth.auth_mode(settings) == "jwt"        # B4.4 U6 (api/auth.py); "off" = everything below exactly as before
    app = FastAPI(
        title="LMF Quant API",
        version=APP_VERSION,
        description=(
            "Quantitative research and backtesting platform. Every backtest stores its full "
            "configuration, dataset hash and engine version so that it can be reproduced."
        ),
        lifespan=lifespan,
        **({"dependencies": [Depends(policy.enforce)]} if jwt_mode else {}),
    )
    app.add_middleware(JsonBodyGuardMiddleware)         # inside the size limit: NaN / Infinity / absurd nesting -> 422
    app.add_middleware(BodySizeLimitMiddleware, limits=lambda: (
        get_settings().upload_max_archive_bytes, get_settings().request_max_bytes))    # 413 before the body is read
    if jwt_mode:      # fail closed: an incomplete / unsafe configuration raises here and the API does not start
        app.add_middleware(auth.AuthMiddleware, verifier=auth.build_verifier(settings),
                           account_claim=settings.auth_account_claim.strip(), admin_claim=settings.auth_admin_claim,
                           admin_value=settings.auth_admin_value, legacy_account=settings.auth_legacy_account or None,
                           account_body_limit=lambda: get_settings().account_request_max_bytes)
        app.add_middleware(CORSMiddleware, allow_origins=auth.check_cors(settings), allow_methods=auth.JWT_CORS_METHODS,
                           allow_headers=auth.JWT_CORS_HEADERS, expose_headers=auth.JWT_CORS_EXPOSE)
    else:
        app.add_middleware(
            CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"],
        )

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        log.info("request", extra={"method": request.method, "path": request.url.path,
                                   "status": response.status_code,
                                   "ms": round((time.perf_counter() - t0) * 1000, 1)})
        return response

    def _err(status: int, exc: Exception, headers: dict | None = None, **extra):
        return JSONResponse(status_code=status, headers=headers, content={"error": type(exc).__name__,
                                                                          "detail": str(exc), **extra})

    @app.exception_handler(PayloadTooLargeError)
    async def _too_large(_, exc):
        return _err(413, exc)

    @app.exception_handler(QueueFullError)
    async def _queue_full(_, exc):
        return _err(429, exc, headers={"Retry-After": "60"})

    @app.exception_handler(OperationTimeoutError)
    async def _op_timeout(_, exc):
        return _err(504, exc)

    @app.exception_handler(policy.ForbiddenError)        # B4.4 U6 (jwt mode only in practice)
    async def _forbidden(_, exc):
        return JSONResponse(status_code=403, content={"error": "Forbidden", "detail": str(exc)})

    @app.exception_handler(policy.UnauthorizedError)
    async def _unauthorized(_, exc):
        return JSONResponse(status_code=401, headers={"WWW-Authenticate": 'Bearer realm="lmf"'},
                            content={"error": "Unauthorized", "detail": str(exc)})

    @app.exception_handler(RequestValidationError)
    async def _request_validation(_, exc: RequestValidationError):
        # FastAPI's own 422 echoes the input: a NaN / Infinity in it cannot be serialized (a 500); same body otherwise
        return JSONResponse(status_code=422, content={"detail": jsonable_encoder(json_safe(exc.errors()))})

    @app.exception_handler(ValidationError)
    async def _validation(_, exc):
        return _err(422, exc)

    @app.exception_handler(RuleValidationError)
    async def _rule_tree(_, exc: RuleValidationError):
        # B4.1.3a: an invalid rule tree (RULE_BUILDER parameters) - every error by path inside the tree, code, message
        return _err(422, exc, rule_errors=exc.payload()["rule_errors"], location=getattr(exc, "location", None))

    @app.exception_handler(DataQualityError)
    async def _data_quality(_, exc):
        p = exc.payload()
        return _err(422, exc, data_quality_errors=p["data_quality_errors"], override_field=p["override_field"],
                    override_fields=p["override_fields"])

    @app.exception_handler(DataUnavailableError)
    async def _unavailable(_, exc):
        return _err(422, exc, suggestion=exc.suggestion)

    @app.exception_handler(NotFoundError)
    async def _not_found(_, exc):
        return _err(404, exc)

    @app.exception_handler(ProviderError)
    async def _provider(_, exc):
        log.warning("provider error", extra={"detail": str(exc)})
        return _err(502, exc)

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception):
        # Full exception (message, traceback) stays server-side only - it may contain SQL text,
        # file paths or other internals. The client gets a generic message and nothing else.
        log.exception("unhandled error", extra={"path": request.url.path})
        return JSONResponse(status_code=500, content={"error": "InternalServerError",
                            "detail": "Erro interno inesperado; detalhes no log da API."})

    @app.exception_handler(DBAPIError)
    async def _db_error(request: Request, exc: DBAPIError):
        # a lock / statement timeout (database.session limits) is a clear, retryable 503, not a generic 500
        orig = exc.orig
        if isinstance(orig, (pg_errors.LockNotAvailable, pg_errors.QueryCanceled)):
            log.warning("database limit hit", extra={"path": request.url.path, "error": type(orig).__name__})
            kind = "lock wait" if isinstance(orig, pg_errors.LockNotAvailable) else "statement"
            return JSONResponse(status_code=503, headers={"Retry-After": "30"}, content={
                "error": "DatabaseTimeout", "detail": f"The database {kind} timeout was reached (LMF_DB_API_*_TIMEOUT_MS); "
                "another operation may be holding the data. Try again shortly."})
        if _idle_in_transaction_timeout(orig):
            # B4.1.0b: the server closed a connection left idle in a transaction longer than
            # LMF_DB_API_IDLE_IN_TRANSACTION_TIMEOUT_MS; its transaction was rolled back (nothing of it saved). The pool drops
            # the dead connection, so a retry gets a fresh one.
            log.warning("database limit hit", extra={"path": request.url.path, "error": "idle_in_transaction_timeout"})
            return JSONResponse(status_code=503, headers={"Retry-After": "30"}, content={
                "error": "DatabaseTimeout", "detail": "The database idle-in-transaction timeout was reached "
                "(LMF_DB_API_IDLE_IN_TRANSACTION_TIMEOUT_MS): the connection was closed and nothing of this request was "
                "saved. Try again."})
        return await _unexpected(request, exc)

    for r in (meta.router, assets.router, data.router, series.router, fixed_income.router, curves.router, fx.router, search.router, jobs.router, experiments.router, strategies.router,
              backtests.router, research.router, risk.router, universes.router, paper.router, securities.router,
              futures.router, fundamentals.router, indicators.router, strategy_definitions.router,
              portfolio_research.router, robustness.router, unified_comparison.router, reports.router,
              frontier.router, valuation.router, covenants.router):
        app.include_router(r)
    app.include_router(org.router)       # B4.4 U3: projects, tags, notes, favourites
    if jwt_mode and (missing := policy.missing_policies(app)):    # B4.4 U6: every endpoint has an ownership decision
        raise auth.AuthConfigError(f"endpoints without an ownership policy (api/policy.py): {missing}")
    return app


app = create_app()
