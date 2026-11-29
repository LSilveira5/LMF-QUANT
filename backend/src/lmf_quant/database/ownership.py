"""B4.4 U6: per-account ownership of user-created rows (docs/HOSTING.md).

A row of an OWNED model (``owner_id`` column) belongs to one account. While an ownership SCOPE is active - an authenticated
request in ``LMF_AUTH_MODE=jwt`` (``api.auth``), or a job of an account in the worker (``jobs.worker``) - two global session
hooks apply:

* every ORM SELECT / UPDATE / DELETE that touches an owned model is filtered to the rows the scope may see
  (``with_loader_criteria``): ``session.get`` returns None for another account's row, lists contain only the account's rows,
  a bulk delete cannot reach another account's rows;
* every owned row INSERTED through the ORM without an owner gets the scope's account (``before_flush``).

No scope (``LMF_AUTH_MODE=off``, CLI scripts, scheduled / legacy jobs whose owner is NULL): both hooks do nothing, so the
behaviour and the SQL are exactly those of before this module existed. Raw ``text()`` SQL is never filtered: request paths
must read owned tables through the ORM (a test enumerates the routes).

Visibility: ``owner_id = account`` or (``owner_id IS NULL`` and the account is ``LMF_AUTH_LEGACY_ACCOUNT``) - NULL is the
legacy / admin account, never "everyone". Owners never enter a hash, a snapshot or a reproduction.
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
from dataclasses import dataclass

from sqlalchemy import event, or_
from sqlalchemy.orm import Session, with_loader_criteria

MAX_ACCOUNT_ID = 200        # = the width of every owner_id column


@dataclass(frozen=True)
class OwnerScope:
    """The account rows are created for and filtered to. ``sees_legacy``: the account also owns the NULL-owner rows."""

    owner_id: str
    sees_legacy: bool = False


_SCOPE: ContextVar[OwnerScope | None] = ContextVar("lmf_owner_scope", default=None)


def current_scope() -> OwnerScope | None:
    return _SCOPE.get()


def scope_for(owner_id: str | None, legacy_account: str | None) -> OwnerScope | None:
    """The scope of an account id (None -> no scope: the system / legacy behaviour)."""
    if owner_id is None:
        return None
    return OwnerScope(owner_id=owner_id, sees_legacy=legacy_account is not None and owner_id == legacy_account)


@contextlib.contextmanager
def owner_scope(scope: OwnerScope | None):
    """Run a block under ``scope`` (None = no ownership: nothing filtered, nothing filled). Always restored."""
    token = _SCOPE.set(scope)
    try:
        yield scope
    finally:
        _SCOPE.reset(token)


_OWNED: tuple[type, ...] | None = None


def owned_models() -> tuple[type, ...]:
    """Every mapped class with an ``owner_id`` column (computed once from the mapping, so a new owned table is covered)."""
    global _OWNED
    if _OWNED is None:
        from lmf_quant.database.models import Base

        _OWNED = tuple(sorted((m.class_ for m in Base.registry.mappers if "owner_id" in m.columns),
                              key=lambda c: c.__tablename__))
    return _OWNED


def visible_clause(model, scope: OwnerScope):
    col = model.owner_id
    return or_(col == scope.owner_id, col.is_(None)) if scope.sees_legacy else col == scope.owner_id


def is_visible(owner_id: str | None, scope: OwnerScope | None) -> bool:
    if scope is None:
        return True
    return owner_id == scope.owner_id or (owner_id is None and scope.sees_legacy)


@event.listens_for(Session, "do_orm_execute")
def _filter_owned(state) -> None:
    scope = _SCOPE.get()
    if scope is None or not (state.is_select or state.is_update or state.is_delete):
        return
    state.statement = state.statement.options(*[
        with_loader_criteria(m, visible_clause(m, scope), include_aliases=True) for m in owned_models()])


@event.listens_for(Session, "before_flush")
def _fill_owner(session, flush_context, instances) -> None:
    scope = _SCOPE.get()
    if scope is None:
        return
    owned = owned_models()
    for obj in session.new:
        if isinstance(obj, owned) and getattr(obj, "owner_id", None) is None:
            obj.owner_id = scope.owner_id
