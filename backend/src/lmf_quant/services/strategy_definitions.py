"""B4.1.3b: the library of saved RULE_BUILDER strategies (application service, callable without HTTP).

Append-only: a save is a NEW row of ``strategy_definitions`` (``version`` = latest + 1 within the ``key`` of the strategy),
nothing is updated or deleted; ``archived_at`` is the only mutable column and moves on every row of a key together. A tree is
accepted only if RULE_BUILDER would run it (``rule_builder.canonical_parameters``: the validation and the frozen
canonical form ``BacktestConfig`` applies to ``parameters``), and is stored in that canonical form with its
``definition_hash`` (the value a run records in ``data_snapshot.strategy.definition_hash``). The library is a convenience: a
run carries its whole tree and nothing here enters any hash.

Concurrency: every write of a key (new version, archive, unarchive) first takes a transaction-scoped advisory lock of that key,
so two saves never read the same "latest" and never insert the same (key, version); the unique constraint stays as the
database's own backstop. A new version of an archived strategy stays archived (the state of the key is uniform).
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import and_, func, select, text
from sqlalchemy.orm import Session

from lmf_quant.core.errors import NotFoundError, ValidationError
from lmf_quant.core.import_text import CONTROL, _format_chars
from lmf_quant.database.models import StrategyDefinition
from lmf_quant.strategies.rule_builder import canonical_parameters, interpreter_report
from lmf_quant.strategies.rules.canonical import definition_hash as canonical_hash
from lmf_quant.strategies.rules.grammar import RuleValidationError

NAME_MAX = 120
DESCRIPTION_MAX = 2000
_KEY = re.compile(r"[0-9a-f]{32}")
_HASH = re.compile(r"[0-9a-f]{64}")
_WARNINGS: dict[str, int] = {}          # definition_hash -> number of warnings (a pure function of the tree; bounded below)
_WARNINGS_MAX = 2048


def new_key() -> str:
    return uuid.uuid4().hex


def _no_invisible(value: str, what: str) -> None:
    """No Unicode format characters (bidi controls, ZWSP, ZWNJ, ZWJ, BOM, soft hyphen ...), no NBSP / other Unicode spaces and no
    line / paragraph separators (U+2028, U+2029): they are invisible or blank-looking, so two entries of the library could look
    identical. The plain space is allowed."""
    if _format_chars().search(value) or "\u2028" in value or "\u2029" in value:
        raise ValidationError(f"{what}: invisible, blank-looking or bidirectional characters (zero-width, no-break space, "
                              "line / paragraph separator, bidi controls) are not allowed.")


def clean_name(value: str) -> str:
    name = value.strip(" ")                       # only the plain space is trimmed; any other blank-looking edge is refused below
    if not 1 <= len(name) <= NAME_MAX:
        raise ValidationError(f"name must have 1 to {NAME_MAX} characters (got {len(name)}).")
    if CONTROL.search(name) or any(c in name for c in "\r\n\t\u2028\u2029\x85"):
        raise ValidationError("name must be a single line without control characters.")
    _no_invisible(name, "name")
    return name


def clean_description(value: str | None) -> str:
    text_ = (value or "").strip(" \r\n\t")
    if len(text_) > DESCRIPTION_MAX:
        raise ValidationError(f"description must have at most {DESCRIPTION_MAX} characters (got {len(text_)}).")
    if CONTROL.search(text_):
        raise ValidationError("description must not contain control characters.")
    _no_invisible(text_, "description")
    return text_


def validated_tree(tree: Any) -> tuple[dict, str]:
    """(canonical object, definition_hash) of a tree RULE_BUILDER runs; ``RuleValidationError`` (every error by path,
    ``location`` "tree") otherwise - the same check and the same canonical form as ``BacktestConfig``."""
    try:
        canon = canonical_parameters(tree)
    except RuleValidationError as exc:
        exc.location = "tree"
        raise
    return canon, canonical_hash(canon)


def _lock(session: Session, key: str) -> None:
    session.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))"), {"k": f"strategy_definitions:{key}"})


def _shown(value: str) -> str:
    return value if len(value) <= 40 else value[:40] + "..."


def _rows(session: Session, key: str) -> list[StrategyDefinition]:
    if not _KEY.fullmatch(key):
        return []
    # populate_existing: a read under the key's lock must see what was committed since this session's first read of the
    # same rows (an archive in between), not the copies already in its identity map
    return list(session.scalars(select(StrategyDefinition).where(StrategyDefinition.key == key)
                                .order_by(StrategyDefinition.version).execution_options(populate_existing=True)))


def _require(session: Session, key: str) -> list[StrategyDefinition]:
    rows = _rows(session, key)
    if not rows:
        raise NotFoundError(f"Strategy '{_shown(key)}' not found in the library.")
    return rows


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt is not None else None


# B4.1.4: asset-dependent notes the list does not count as warnings (``additive_exit_fraction`` is on every fraction stop
# and matters only with an additively adjusted continuous future; POST /strategies/rules/validate still returns it)
NOT_COUNTED = frozenset({"additive_exit_fraction"})


def _warnings_count(row: StrategyDefinition) -> int:
    n = _WARNINGS.get(row.definition_hash)
    if n is None:
        n = sum(1 for w in interpreter_report(row.tree).warnings if w.code not in NOT_COUNTED)
        if len(_WARNINGS) >= _WARNINGS_MAX:
            _WARNINGS.clear()
        _WARNINGS[row.definition_hash] = n
    return n


def _free_parameters(tree: dict) -> list[dict]:
    return [{"name": n, "type": p["type"], "default": p["default"]} for n, p in sorted((tree.get("parameters") or {}).items())]


def summary(latest: StrategyDefinition, versions: int) -> dict:
    return {"key": latest.key, "version": latest.version, "versions": versions, "name": latest.name,
            "description": latest.description, "definition_hash": latest.definition_hash, "created_at": latest.created_at,
            "archived": latest.archived_at is not None, "free_parameters": _free_parameters(latest.tree),
            "warnings_count": _warnings_count(latest)}


def version_object(row: StrategyDefinition, parent_version: int | None) -> dict:
    return {"key": row.key, "version": row.version, "name": row.name, "description": row.description,
            "definition_hash": row.definition_hash, "grammar_version": row.grammar_version, "created_at": row.created_at,
            "parent_version": parent_version, "archived": row.archived_at is not None, "tree": row.tree}


def _parent_versions(rows: list[StrategyDefinition]) -> dict[int, int]:
    return {r.id: r.version for r in rows}


# --- reads ------------------------------------------------------------------------------------------------------------

def list_library(session: Session, include_archived: bool = False) -> list[dict]:
    """One summary per strategy (its latest version), newest first."""
    agg = (select(StrategyDefinition.key, func.max(StrategyDefinition.version).label("v"), func.count().label("n"))
           .group_by(StrategyDefinition.key).subquery())
    q = (select(StrategyDefinition, agg.c.n)
         .join(agg, and_(StrategyDefinition.key == agg.c.key, StrategyDefinition.version == agg.c.v))
         .order_by(StrategyDefinition.created_at.desc(), StrategyDefinition.id.desc()))
    if not include_archived:
        q = q.where(StrategyDefinition.archived_at.is_(None))
    return [summary(latest, n) for latest, n in session.execute(q)]


def get_strategy(session: Session, key: str) -> dict:
    """Every version of one strategy, latest first."""
    rows = _require(session, key)
    parents = _parent_versions(rows)
    return {"key": key, "archived": rows[-1].archived_at is not None,
            "versions": [{"version": r.version, "name": r.name, "description": r.description,
                          "definition_hash": r.definition_hash, "created_at": r.created_at,
                          "parent_version": parents.get(r.parent_id) if r.parent_id is not None else None}
                         for r in reversed(rows)]}


def get_version(session: Session, key: str, version: int) -> dict:
    rows = _require(session, key)
    row = next((r for r in rows if r.version == version), None)
    if row is None:
        raise NotFoundError(f"Version {version} of strategy '{_shown(key)}' not found in the library.")
    return version_object(row, _parent_versions(rows).get(row.parent_id) if row.parent_id is not None else None)


def by_hash(session: Session, definition_hash: str) -> list[dict]:
    """Every saved version (archived ones included) whose tree has this ``definition_hash``, OLDEST first (the original strategy
    names a run; a later duplicate of the tree does not rename it); ``[]`` when none."""
    if not _HASH.fullmatch(definition_hash):
        return []
    rows = session.scalars(select(StrategyDefinition).where(StrategyDefinition.definition_hash == definition_hash)
                           .order_by(StrategyDefinition.created_at.asc(), StrategyDefinition.id.asc()))
    return [{"key": r.key, "version": r.version, "name": r.name} for r in rows]


# --- writes (the caller commits) -------------------------------------------------------------------------------------

def create_strategy(session: Session, name: str, description: str | None, tree: Any) -> dict:
    """A NEW strategy, version 1."""
    name, description = clean_name(name), clean_description(description)
    canon, h = validated_tree(tree)
    row = StrategyDefinition(key=new_key(), version=1, name=name, description=description, grammar_version=canon["grammar_version"],
                             tree=canon, definition_hash=h, parent_id=None)
    session.add(row)
    session.flush()
    session.refresh(row)
    return version_object(row, None)


def add_version(session: Session, key: str, tree: Any, name: str | None = None, description: str | None = None,
                parent_version: int | None = None) -> tuple[dict, bool]:
    """(version object, created). Version latest + 1, or - when tree hash, name and description equal the latest version's -
    that version unchanged and nothing written. ``name`` / ``description`` omitted = the latest version's. ``parent_version``
    omitted = the latest version (the one this save was made from); it must be a version of this key."""
    _require(session, key)                                     # 404 before 422
    name = None if name is None else clean_name(name)
    description = None if description is None else clean_description(description)
    canon, h = validated_tree(tree)
    _lock(session, key)
    rows = _require(session, key)                              # re-read under the lock: this is the true latest
    latest = rows[-1]
    name = latest.name if name is None else name
    description = latest.description if description is None else description
    parents = _parent_versions(rows)
    if parent_version is None:
        parent = latest
    else:
        parent = next((r for r in rows if r.version == parent_version), None)
        if parent is None:
            raise ValidationError(f"parent_version {parent_version} is not a version of strategy '{key}'.")
    if latest.definition_hash == h and latest.name == name and latest.description == description:
        return version_object(latest, parents.get(latest.parent_id) if latest.parent_id is not None else None), False
    row = StrategyDefinition(key=key, version=latest.version + 1, name=name, description=description,
                             grammar_version=canon["grammar_version"], tree=canon, definition_hash=h, parent_id=parent.id,
                             archived_at=latest.archived_at)
    session.add(row)
    session.flush()
    session.refresh(row)
    return version_object(row, parent.version), True


def set_archived(session: Session, key: str, archived: bool) -> dict:
    """Archive / unarchive every version of a key (idempotent: an already archived strategy keeps its archived_at)."""
    _require(session, key)
    _lock(session, key)
    rows = _require(session, key)
    for r in rows:
        if archived and r.archived_at is None:
            r.archived_at = func.now()
        elif not archived and r.archived_at is not None:
            r.archived_at = None
    session.flush()
    for r in rows:
        session.refresh(r)
    return summary(rows[-1], len(rows))
