"""B4.4 U6: authentication of API requests.

``LMF_AUTH_MODE=off`` (default): nothing here is installed - the API is the local single-user API it always was.
``LMF_AUTH_MODE=jwt``: ``AuthMiddleware`` requires ``Authorization: Bearer <JWT>`` on every request except ``GET /health``
(and CORS preflights, answered by the CORS middleware outside it), validates it with ``api.jwt_verify.JwtVerifier`` and
runs the request as that account: ``request.state.principal`` (read by ``api.policy``) and the ownership scope of
``database.ownership`` (rows filtered to the account, new rows owned by it). A non-admin account's body is capped at
``LMF_ACCOUNT_REQUEST_MAX_BYTES`` (413).

Fail closed: ``auth_config`` raises ``AuthConfigError`` for any missing / unsafe setting and ``create_app`` lets it
propagate (the API does not start). Tokens and secrets are never logged: a refusal logs its reason code and the path only.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from urllib.parse import urlparse

import anyio
from starlette.responses import JSONResponse

from lmf_quant.api.jwt_verify import JwtError, JwtVerifier, KeyConfigError, rsa_key_from_pem, strict_json
from lmf_quant.api.limits import BodySizeLimitMiddleware
from lmf_quant.database.ownership import owner_scope, scope_for

log = logging.getLogger("lmf_quant.api.auth")
MODES = ("off", "jwt")
PUBLIC_PATHS = frozenset({("GET", "/health"), ("HEAD", "/health")})
JWKS_MAX_BYTES = 1024 * 1024
JWT_CORS_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE"]
JWT_CORS_HEADERS = ["Authorization", "Content-Type", "Idempotency-Key"]
JWT_CORS_EXPOSE = ["Retry-After", "Content-Disposition", "X-Report-Sha256", "X-Report-Version"]   # read by the SPA (reports: audit M1)


class AuthConfigError(RuntimeError):
    """The auth configuration is missing or unsafe: the API refuses to start."""


@dataclass(frozen=True)
class Principal:
    """Who is calling. ``account_id`` None only in off mode (the local user, who is also the admin)."""

    account_id: str | None
    admin: bool
    mode: str


LOCAL = Principal(account_id=None, admin=True, mode="off")


def auth_mode(settings) -> str:
    mode = (settings.auth_mode or "").strip().lower()
    if mode not in MODES:
        raise AuthConfigError(f"LMF_AUTH_MODE must be one of {MODES} (got {settings.auth_mode!r})")
    return mode


def _jwks_fetcher(url: str, timeout: float):
    import httpx

    def fetch():
        with httpx.Client(timeout=timeout, follow_redirects=False) as c, \
                c.stream("GET", url, headers={"Accept": "application/json"}) as r:
            r.raise_for_status()
            body = bytearray()
            for chunk in r.iter_bytes():           # audit L6: stop at the cap instead of reading the whole body first
                body += chunk
                if len(body) > JWKS_MAX_BYTES:
                    raise ValueError("JWKS document too large")
            return strict_json(bytes(body))
    return fetch


def build_verifier(settings, jwks_fetch=None) -> JwtVerifier:
    """The verifier of jwt mode from the settings (``AuthConfigError`` for anything missing or unsafe). ``jwks_fetch``: a
    test hook replacing the HTTPS fetch of ``LMF_AUTH_JWT_JWKS_URL``."""
    keys = []
    if settings.auth_jwt_public_key is not None and settings.auth_jwt_public_key.get_secret_value().strip():
        try:
            keys.append(rsa_key_from_pem(settings.auth_jwt_public_key.get_secret_value()))
        except KeyConfigError as exc:
            raise AuthConfigError(f"LMF_AUTH_JWT_PUBLIC_KEY: {exc}") from None
    fetch = None
    if settings.auth_jwt_jwks_url:
        u = urlparse(settings.auth_jwt_jwks_url)
        if u.scheme != "https" or not u.netloc:
            raise AuthConfigError("LMF_AUTH_JWT_JWKS_URL must be an https URL")
        fetch = jwks_fetch or _jwks_fetcher(settings.auth_jwt_jwks_url, min(10.0, settings.http_timeout_seconds))
    secret = settings.auth_jwt_hs_secret.get_secret_value().encode() if settings.auth_jwt_hs_secret is not None else None
    try:
        return JwtVerifier(
            issuer=(settings.auth_jwt_issuer or "").strip(), audience=(settings.auth_jwt_audience or "").strip(),
            algorithms=frozenset(a.strip().upper() if a.strip().lower() != "none" else "none"
                                 for a in settings.auth_jwt_algorithms),
            account_claim=(settings.auth_account_claim or "").strip(), hs_secret=secret, rsa_keys=keys, jwks_fetch=fetch,
            jwks_cache_seconds=settings.auth_jwks_cache_seconds, leeway=settings.auth_jwt_leeway_seconds,
            max_lifetime=settings.auth_jwt_max_lifetime_seconds)
    except KeyConfigError as exc:
        raise AuthConfigError(f"jwt auth configuration: {exc}") from None


def check_cors(settings) -> list[str]:
    origins = list(settings.cors_origins)
    if any(o.strip() == "*" for o in origins):
        raise AuthConfigError("LMF_CORS_ORIGINS must list the site's origins explicitly in jwt mode ('*' refused)")
    return origins


def is_admin(claims: dict, claim: str, value: str) -> bool:
    v = claims.get(claim)
    return v == value or (isinstance(v, list) and value in v)


def _unauthorized(detail: str, invalid: bool) -> JSONResponse:
    challenge = 'Bearer realm="lmf"' + (', error="invalid_token"' if invalid else "")
    return JSONResponse(status_code=401, content={"error": "Unauthorized", "detail": detail},
                        headers={"WWW-Authenticate": challenge})


def bearer_token(scope) -> tuple[str | None, str | None]:
    """(token, problem): exactly one ``Authorization: Bearer <token>`` header."""
    values = [v for k, v in scope.get("headers") or [] if k.lower() == b"authorization"]
    if not values:
        return None, "missing"
    if len(values) > 1:
        return None, "malformed"
    try:
        raw = values[0].decode("ascii")
    except UnicodeDecodeError:
        return None, "malformed"
    scheme, _, token = raw.partition(" ")
    if scheme.lower() != "bearer" or not token or token != token.strip() or " " in token:
        return None, "malformed"
    return token, None


class AuthMiddleware:
    """Pure ASGI middleware of jwt mode (see the module docstring)."""

    def __init__(self, app, verifier: JwtVerifier, account_claim: str, admin_claim: str, admin_value: str,
                 legacy_account: str | None, account_body_limit):
        self.app, self.verifier = app, verifier
        self.account_claim, self.admin_claim, self.admin_value = account_claim, admin_claim, admin_value
        self.legacy_account = legacy_account
        self.limited = BodySizeLimitMiddleware(app, limits=lambda: (account_body_limit(), account_body_limit()),
                                               names=("LMF_ACCOUNT_REQUEST_MAX_BYTES", "LMF_ACCOUNT_REQUEST_MAX_BYTES"))
        self.account_body_limit = account_body_limit

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.app(scope, receive, send)
        if scope["type"] != "http":          # no websocket endpoint exists: refuse anything else
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            return
        method, path = scope["method"], scope["path"]
        if (method, path) in PUBLIC_PATHS:
            return await self.app(scope, receive, send)
        token, problem = bearer_token(scope)
        if token is None:
            log.warning("auth refused", extra={"reason": problem, "path": path})
            return await _unauthorized("Missing bearer token." if problem == "missing" else "Malformed Authorization header.",
                                       invalid=problem != "missing")(scope, receive, send)
        try:
            claims = await anyio.to_thread.run_sync(self.verifier.verify, token)
        except JwtError as exc:
            log.warning("auth refused", extra={"reason": exc.reason, "path": path})
            return await _unauthorized(str(exc), invalid=True)(scope, receive, send)
        principal = Principal(account_id=claims[self.account_claim], mode="jwt",
                              admin=is_admin(claims, self.admin_claim, self.admin_value))
        scope.setdefault("state", {})["principal"] = principal
        with owner_scope(scope_for(principal.account_id, self.legacy_account)):
            if not principal.admin and self.account_body_limit() > 0:
                await self.limited(scope, receive, send)
            else:
                await self.app(scope, receive, send)


def principal_of(request) -> Principal | None:
    """The request's principal: set by ``AuthMiddleware`` in jwt mode; None otherwise."""
    state = request.scope.get("state") or {}
    return state.get("principal") if isinstance(state, dict) else getattr(state, "principal", None)
