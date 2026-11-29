"""Hard guard for the test database (B4.1.0b step 1).

The integration fixtures run ``Base.metadata.drop_all`` on the test database, so the test target must be provably
NOT the live database. Everything here is a pure function over strings / mappings (no connection is ever made);
``tests/conftest.py`` calls it before the first connection and ``pytest.exit`` s on any violation.

Rules (all must hold):

1. ``LMF_TEST_DATABASE_URL`` is set explicitly (there is no derivation from the application URL any more).
2. It is a PostgreSQL URL with exactly one explicit host, no libpq overrides in the query (host, hostaddr, port,
   dbname, service ...) and no ``PGHOSTADDR`` / ``PGSERVICE`` / ``PGSERVICEFILE`` in the environment.
3. Its host is in the allow-list ``LMF_TEST_DB_ALLOWED_HOSTS`` (comma separated, default ``lmf-testpg``) AND is not in
   the hard deny-list (``db``, the live compose container names, anything starting with ``lmf-quant``, loopback on the
   live port 5433). The deny-list wins over the allow-list.
4. Its database name is ``lmf_quant_test<digits>`` or ends with ``_test``, and is never the live name ``lmf_quant``.
5. The application URL (``settings.database_url``, what ``get_engine()`` uses inside the tests) must satisfy rules 2-3
   as well (host allowed, not denied, database not the live name).
6. After connecting to the (already allowed) server, and before any CREATE/DROP, the server must not contain a
   database named like the live one (``assert_server_is_not_live``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import ArgumentError

LIVE_DB_NAMES = frozenset({"lmf_quant"})
LIVE_PORT = 5433
DEFAULT_ALLOWED_HOSTS = "lmf-testpg"
TEST_DB_NAME = re.compile(r"^lmf_quant_test\d*$|^.+_test$")
FORBIDDEN_QUERY_KEYS = frozenset({"host", "hostaddr", "port", "dbname", "service", "servicefile", "passfile", "options"})
FORBIDDEN_ENV = ("PGHOSTADDR", "PGSERVICE", "PGSERVICEFILE")
DENIED_HOSTS = frozenset({"db", "lmf-quant-db-1", "lmf-quant-db"})
LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0", "host.docker.internal"})


class UnsafeTestDatabase(Exception):
    """The configured test database is not provably isolated from the live one."""


def _describe(url: URL) -> str:
    """host:port/database only: never the user or the password."""
    return f"{url.host}:{url.port or ''}/{url.database}"


def _parse(raw: str, what: str) -> URL:
    try:
        url = make_url(raw)
    except (ArgumentError, ValueError):
        raise UnsafeTestDatabase(f"{what} is not a parseable database URL") from None
    if not url.drivername.startswith("postgresql"):
        raise UnsafeTestDatabase(f"{what} must be a PostgreSQL URL")
    return url


def allowed_hosts(env: Mapping[str, str]) -> frozenset[str]:
    raw = env.get("LMF_TEST_DB_ALLOWED_HOSTS") or DEFAULT_ALLOWED_HOSTS
    return frozenset(h.strip().lower().rstrip(".") for h in raw.split(",") if h.strip())


def _check_host(url: URL, what: str, env: Mapping[str, str]) -> None:
    if not url.host:
        raise UnsafeTestDatabase(f"{what} has no explicit host (libpq defaults / PGHOST are not accepted)")
    if "," in url.host:
        raise UnsafeTestDatabase(f"{what} lists several hosts")
    bad = sorted(k for k in url.query if k.lower() in FORBIDDEN_QUERY_KEYS)
    if bad:
        raise UnsafeTestDatabase(f"{what} carries connection overrides in its query string: {bad}")
    host = url.host.strip().lower().rstrip(".")
    live_like = (host in DENIED_HOSTS or host.startswith("lmf-quant")
                 or (host in LOOPBACK and (url.port or 5432) == LIVE_PORT) or url.port == LIVE_PORT)
    if live_like:
        raise UnsafeTestDatabase(f"{what} targets a live-looking server ({_describe(url)}): refused")
    if host not in allowed_hosts(env):
        raise UnsafeTestDatabase(
            f"{what} host '{host}' is not in LMF_TEST_DB_ALLOWED_HOSTS ({sorted(allowed_hosts(env))})")


def resolve_test_target(env: Mapping[str, str], app_database_url: str) -> str:
    """Return the verified test URL, or raise UnsafeTestDatabase. Pure: no connection, no settings access."""
    for name in FORBIDDEN_ENV:
        if env.get(name):
            raise UnsafeTestDatabase(f"{name} is set in the environment: it can silently redirect the connection")
    raw = env.get("LMF_TEST_DATABASE_URL")
    if not raw or not raw.strip():
        raise UnsafeTestDatabase(
            "LMF_TEST_DATABASE_URL is not set. The test database is never derived from the application URL; "
            "point it at a DISPOSABLE PostgreSQL (host lmf-testpg by default, database lmf_quant_test<N>); see the README, section \"Testes\"")
    test = _parse(raw.strip(), "LMF_TEST_DATABASE_URL")
    _check_host(test, "LMF_TEST_DATABASE_URL", env)
    db = (test.database or "").strip()
    if not db:
        raise UnsafeTestDatabase("LMF_TEST_DATABASE_URL has no database name")
    if db in LIVE_DB_NAMES:
        raise UnsafeTestDatabase(f"database name '{db}' is the live database")
    if not TEST_DB_NAME.match(db):
        raise UnsafeTestDatabase(f"database name '{db}' must be lmf_quant_test<N> or end with _test")
    app = _parse(app_database_url, "LMF_DATABASE_URL (application URL)")
    _check_host(app, "LMF_DATABASE_URL (application URL)", env)
    if (app.database or "") in LIVE_DB_NAMES:
        raise UnsafeTestDatabase("LMF_DATABASE_URL (application URL) names the live database")
    return test.render_as_string(hide_password=False)


def assert_server_is_not_live(datnames: Iterable[str]) -> None:
    """``datnames``: the database names reported by the (already allowed) server. A server that also holds the live
    database is the live server, whatever its hostname says."""
    present = sorted(set(datnames) & LIVE_DB_NAMES)
    if present:
        raise UnsafeTestDatabase(f"the server holds the live database {present}: it is the live server, refused")


def assert_safe_to_drop(url: URL | str, env: Mapping[str, str]) -> None:
    """Last line before ``drop_all`` / ``DROP DATABASE``: re-validates the exact target (host allowed, name a test name)."""
    u = make_url(url) if isinstance(url, str) else url
    _check_host(u, "drop target", env)
    db = u.database or ""
    if db in LIVE_DB_NAMES or not TEST_DB_NAME.match(db):
        raise UnsafeTestDatabase(f"drop target database '{db}' is not a test database")
