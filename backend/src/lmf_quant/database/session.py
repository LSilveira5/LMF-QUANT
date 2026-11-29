"""Engine / session factory."""

from __future__ import annotations

import os
from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from lmf_quant.config import get_settings

ROLE_ENV = "LMF_DB_ROLE"
ROLES = ("api", "worker")


def set_role(role: str | None) -> None:
    """Pick the PostgreSQL limits of this process (``api`` / ``worker``). Kept in the environment so the pool
    children spawned by the worker inherit it. Unset = no limits (CLI scripts, ingestions, migrations)."""
    if role is None:
        os.environ.pop(ROLE_ENV, None)
        return
    if role not in ROLES:
        raise ValueError(f"unknown database role '{role}'; use one of {ROLES}")
    os.environ[ROLE_ENV] = role


def connect_options(role: str | None, settings=None) -> str | None:
    """libpq ``options`` string with the role's statement / lock / idle-in-transaction timeouts (ms; 0 = off)."""
    if role not in ROLES:
        return None
    s = settings or get_settings()
    return (f"-c statement_timeout={int(getattr(s, f'db_{role}_statement_timeout_ms'))} "
            f"-c lock_timeout={int(getattr(s, f'db_{role}_lock_timeout_ms'))} "
            f"-c idle_in_transaction_session_timeout={int(getattr(s, f'db_{role}_idle_in_transaction_timeout_ms'))}")


def get_engine(url: str | None = None) -> Engine:
    return _engine(url, os.environ.get(ROLE_ENV))


@lru_cache
def _engine(url: str | None, role: str | None) -> Engine:
    opts = connect_options(role)
    return create_engine(url or get_settings().database_url, pool_pre_ping=True,
                         connect_args={"options": opts} if opts else {})


def _session_factory(url: str | None = None) -> sessionmaker[Session]:
    return _factory(url, os.environ.get(ROLE_ENV))


@lru_cache
def _factory(url: str | None, role: str | None) -> sessionmaker[Session]:
    return sessionmaker(bind=_engine(url, role), expire_on_commit=False)


def get_session() -> Iterator[Session]:
    """FastAPI dependency: one session per request.

    Write endpoints commit explicitly before returning: the code after ``yield`` may run
    after the response is sent, and a client's immediate follow-up request must already
    see the data. The commit here is a safety net for anything left pending.
    """
    session = _session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
