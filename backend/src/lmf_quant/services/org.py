"""B4.4 U3: research organisation - projects, tags, notes (incl. decision notes), favourites - over backtests, studies
(research runs, experiments) and saved strategies. Contract: docs/contracts/b44_org.md section 2.

Everything here is a convenience next to the research record: NOTHING enters config_hash / spec_hash / dataset_hash, a
snapshot or a reproduction, and no research table is written. Rows are per account through ``owner_id`` (filled and
filtered by ``database.ownership`` in jwt mode; NULL for the single local user in off mode). An object is referenced by
``(object_type, object_id)``; an object that no longer exists (or is not visible) is skipped by every read.
"""

from __future__ import annotations

import uuid
from collections import defaultdict

from sqlalchemy import String, and_, cast, delete, false, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from lmf_quant.core.errors import NotFoundError, ValidationError
from lmf_quant.database.models import (
    ORG_OBJECT_TYPES,
    Backtest,
    Experiment,
    OrgFavorite,
    OrgNote,
    OrgProject,
    OrgProjectItem,
    OrgTag,
    ResearchRun,
    StrategyDefinition,
)

MAX_TAGS_PER_OBJECT = 20
MAX_TAG_LEN = 40
MAX_PROJECTS = 200
MAX_ITEMS_PER_PROJECT = 1000
MAX_NOTES_PER_OBJECT = 200
MAX_NOTE_LEN = 10_000
MAX_NAME_LEN = 120
MAX_DESCRIPTION_LEN = 2000
MAX_BATCH_IDS = 500
NOTE_KINDS = ("note", "decision")
LABEL = {"backtest": "Backtest", "research_run": "Research run", "experiment": "Experiment",
         "strategy_definition": "Strategy"}


# --- objects ---------------------------------------------------------------------------------------------------------

def _id_column(object_type: str):
    """The column whose text is ``object_id`` (UUID text is PostgreSQL's canonical lower-case form)."""
    return {"backtest": cast(Backtest.id, String), "research_run": cast(ResearchRun.id, String),
            "experiment": cast(Experiment.id, String), "strategy_definition": StrategyDefinition.key}[object_type]


def canonical_id(object_type: str, raw: str) -> str:
    if object_type not in ORG_OBJECT_TYPES:
        raise ValidationError(f"object_type must be one of {list(ORG_OBJECT_TYPES)}")
    if object_type == "strategy_definition":
        if not isinstance(raw, str) or not 1 <= len(raw) <= 64 or not raw.isprintable():
            raise ValidationError("object_id of a strategy_definition is its library key (1..64 printable characters)")
        return raw
    try:
        return str(uuid.UUID(str(raw)))
    except ValueError:
        raise ValidationError(f"object_id of a {object_type} must be a UUID") from None


def existing_ids(session: Session, object_type: str, ids) -> set[str]:
    """The ids (canonical text) among ``ids`` whose object exists and is visible to the current account."""
    ids = list(dict.fromkeys(ids))
    if not ids:
        return set()
    col = _id_column(object_type)
    return set(session.scalars(select(col).where(col.in_(ids)).distinct()))


def object_visible(session: Session, object_type: str | None, raw: str) -> bool | None:
    """For ``api.policy``: True / False, or None when the reference is not even well formed (the handler answers 422)."""
    try:
        oid = canonical_id(object_type, raw)
    except ValidationError:
        return None
    return oid in existing_ids(session, object_type, [oid])


def require_object(session: Session, object_type: str, raw: str) -> str:
    oid = canonical_id(object_type, raw)
    if oid not in existing_ids(session, object_type, [oid]):
        raise NotFoundError(f"{LABEL[object_type]} {oid} not found")
    return oid


# --- normalisation ---------------------------------------------------------------------------------------------------

def norm_tag(raw) -> str:
    if not isinstance(raw, str):
        raise ValidationError("A tag must be a string.")
    t = " ".join(raw.split()).lower()
    if not 1 <= len(t) <= MAX_TAG_LEN or not t.isprintable():
        raise ValidationError(f"A tag has 1 to {MAX_TAG_LEN} printable characters (got {raw[:60]!r}).")
    return t


def _norm_name(raw) -> str:
    n = " ".join((raw or "").split())
    if not 1 <= len(n) <= MAX_NAME_LEN or not n.isprintable():
        raise ValidationError(f"A project name has 1 to {MAX_NAME_LEN} printable characters.")
    return n


def _norm_description(raw) -> str:
    d = (raw or "").strip()
    if len(d) > MAX_DESCRIPTION_LEN:
        raise ValidationError(f"A project description has at most {MAX_DESCRIPTION_LEN} characters.")
    return d


def _norm_body(raw) -> str:
    b = (raw or "").strip()
    if not 1 <= len(b) <= MAX_NOTE_LEN:
        raise ValidationError(f"A note has 1 to {MAX_NOTE_LEN} characters (after trimming).")
    return b


# --- shapes ----------------------------------------------------------------------------------------------------------

def note_out(n: OrgNote) -> dict:
    return {"id": n.id, "object_type": n.object_type, "object_id": n.object_id, "kind": n.kind, "body": n.body,
            "created_at": n.created_at, "updated_at": n.updated_at}


def _items_by_project(session: Session, project_ids: list[int]) -> dict[int, list[OrgProjectItem]]:
    rows = session.scalars(select(OrgProjectItem).where(OrgProjectItem.project_id.in_(project_ids))
                           .order_by(OrgProjectItem.added_at, OrgProjectItem.id)).all() if project_ids else []
    alive: dict[str, set[str]] = {t: existing_ids(session, t, [r.object_id for r in rows if r.object_type == t])
                                  for t in ORG_OBJECT_TYPES}
    out: dict[int, list[OrgProjectItem]] = defaultdict(list)
    for r in rows:
        if r.object_id in alive[r.object_type]:
            out[r.project_id].append(r)
    return out


def project_out(p: OrgProject, items: list[OrgProjectItem], with_items: bool = False) -> dict:
    out = {"id": p.id, "name": p.name, "description": p.description, "created_at": p.created_at,
           "updated_at": p.updated_at, "item_count": len(items)}
    if with_items:
        out["items"] = [{"object_type": i.object_type, "object_id": i.object_id, "added_at": i.added_at} for i in items]
    return out


# --- projects --------------------------------------------------------------------------------------------------------

def _in_bigint(i) -> bool:
    """Audit L2: an id beyond PostgreSQL's bigint cannot exist; looking it up would be a database error (500)."""
    return isinstance(i, int) and -(2 ** 63) <= i <= 2 ** 63 - 1


def _project(session: Session, project_id: int) -> OrgProject:
    p = session.get(OrgProject, project_id) if _in_bigint(project_id) else None
    if p is None:
        raise NotFoundError(f"Project {project_id} not found")
    return p


def list_projects(session: Session) -> list[dict]:
    rows = session.scalars(select(OrgProject).order_by(OrgProject.created_at.desc(), OrgProject.id.desc())).all()
    items = _items_by_project(session, [p.id for p in rows])
    return [project_out(p, items.get(p.id, [])) for p in rows]


def get_project(session: Session, project_id: int) -> dict:
    p = _project(session, project_id)
    return project_out(p, _items_by_project(session, [p.id]).get(p.id, []), with_items=True)


def _name_taken(session: Session, name: str, except_id: int | None = None) -> bool:
    q = select(OrgProject.id).where(func.lower(OrgProject.name) == name.lower())
    if except_id is not None:
        q = q.where(OrgProject.id != except_id)
    return session.scalar(q.limit(1)) is not None


def _flush_unique(session: Session, name: str) -> None:
    try:
        with session.begin_nested():
            session.flush()
    except IntegrityError:
        raise ValidationError(f"A project named {name!r} already exists.") from None


def create_project(session: Session, name, description=None) -> dict:
    name, description = _norm_name(name), _norm_description(description)
    if session.scalar(select(func.count()).select_from(OrgProject)) >= MAX_PROJECTS:
        raise ValidationError(f"At most {MAX_PROJECTS} projects per account.")
    if _name_taken(session, name):
        raise ValidationError(f"A project named {name!r} already exists.")
    p = OrgProject(name=name, description=description)
    session.add(p)
    _flush_unique(session, name)
    session.refresh(p)
    return project_out(p, [])


def update_project(session: Session, project_id: int, name=None, description=None) -> dict:
    p = _project(session, project_id)
    if name is not None:
        name = _norm_name(name)
        if _name_taken(session, name, except_id=p.id):
            raise ValidationError(f"A project named {name!r} already exists.")
        p.name = name
    if description is not None:
        p.description = _norm_description(description)
    p.updated_at = func.now()
    _flush_unique(session, p.name)
    session.refresh(p)
    return project_out(p, _items_by_project(session, [p.id]).get(p.id, []))


def delete_project(session: Session, project_id: int) -> None:
    _project(session, project_id)
    session.execute(delete(OrgProject).where(OrgProject.id == project_id))      # items: ON DELETE CASCADE


def add_item(session: Session, project_id: int, object_type: str, object_id: str) -> dict:
    p = _project(session, project_id)
    oid = require_object(session, object_type, object_id)
    exists = session.scalar(select(OrgProjectItem.id).where(
        OrgProjectItem.project_id == p.id, OrgProjectItem.object_type == object_type, OrgProjectItem.object_id == oid))
    if exists is None:
        n = session.scalar(select(func.count()).select_from(OrgProjectItem).where(OrgProjectItem.project_id == p.id))
        if n >= MAX_ITEMS_PER_PROJECT:
            raise ValidationError(f"At most {MAX_ITEMS_PER_PROJECT} items per project.")
        session.add(OrgProjectItem(project_id=p.id, object_type=object_type, object_id=oid))
        p.updated_at = func.now()
        session.flush()
    return get_project(session, p.id)


def remove_item(session: Session, project_id: int, object_type: str, object_id: str) -> dict:
    p = _project(session, project_id)
    oid = canonical_id(object_type, object_id)
    session.execute(delete(OrgProjectItem).where(OrgProjectItem.project_id == p.id,
                                                 OrgProjectItem.object_type == object_type, OrgProjectItem.object_id == oid))
    return get_project(session, p.id)


# --- tags / favourites / notes ---------------------------------------------------------------------------------------

def annotations(session: Session, object_type: str, object_id: str) -> dict:
    oid = require_object(session, object_type, object_id)
    tags = sorted(session.scalars(select(OrgTag.tag).where(OrgTag.object_type == object_type, OrgTag.object_id == oid)))
    fav = session.scalar(select(OrgFavorite.id).where(OrgFavorite.object_type == object_type,
                                                      OrgFavorite.object_id == oid)) is not None
    notes = session.scalars(select(OrgNote).where(OrgNote.object_type == object_type, OrgNote.object_id == oid)
                            .order_by(OrgNote.created_at, OrgNote.id)).all()
    projects = session.execute(
        select(OrgProject.id, OrgProject.name).join(OrgProjectItem, OrgProjectItem.project_id == OrgProject.id)
        .where(OrgProjectItem.object_type == object_type, OrgProjectItem.object_id == oid)
        .order_by(OrgProject.name, OrgProject.id)).all()
    return {"object_type": object_type, "object_id": oid, "tags": tags, "favorite": fav,
            "notes": [note_out(n) for n in notes], "projects": [{"id": i, "name": n} for i, n in projects]}


def set_tags(session: Session, object_type: str, object_id: str, tags) -> dict:
    oid = require_object(session, object_type, object_id)
    if not isinstance(tags, list):
        raise ValidationError("tags must be a list of strings.")
    wanted = sorted(set(norm_tag(t) for t in tags))
    if len(wanted) > MAX_TAGS_PER_OBJECT:
        raise ValidationError(f"At most {MAX_TAGS_PER_OBJECT} tags per object.")
    current = set(session.scalars(select(OrgTag.tag).where(OrgTag.object_type == object_type, OrgTag.object_id == oid)))
    gone = current - set(wanted)
    if gone:
        session.execute(delete(OrgTag).where(OrgTag.object_type == object_type, OrgTag.object_id == oid,
                                             OrgTag.tag.in_(sorted(gone))))
    for t in wanted:
        if t not in current:
            session.add(OrgTag(object_type=object_type, object_id=oid, tag=t))
    session.flush()
    return annotations(session, object_type, oid)


def set_favorite(session: Session, object_type: str, object_id: str, favorite: bool) -> dict:
    oid = require_object(session, object_type, object_id)
    row = session.scalar(select(OrgFavorite).where(OrgFavorite.object_type == object_type, OrgFavorite.object_id == oid))
    if favorite and row is None:
        session.add(OrgFavorite(object_type=object_type, object_id=oid))
    elif not favorite and row is not None:
        session.execute(delete(OrgFavorite).where(OrgFavorite.id == row.id))
    session.flush()
    return annotations(session, object_type, oid)


def add_note(session: Session, object_type: str, object_id: str, body, kind: str = "note") -> dict:
    oid = require_object(session, object_type, object_id)
    if kind not in NOTE_KINDS:
        raise ValidationError(f"kind must be one of {list(NOTE_KINDS)}")
    n = session.scalar(select(func.count()).select_from(OrgNote).where(OrgNote.object_type == object_type,
                                                                        OrgNote.object_id == oid))
    if n >= MAX_NOTES_PER_OBJECT:
        raise ValidationError(f"At most {MAX_NOTES_PER_OBJECT} notes per object.")
    note = OrgNote(object_type=object_type, object_id=oid, kind=kind, body=_norm_body(body))
    session.add(note)
    session.flush()
    session.refresh(note)
    return note_out(note)


def _note(session: Session, note_id: int) -> OrgNote:
    n = session.get(OrgNote, note_id) if _in_bigint(note_id) else None
    if n is None or n.object_id not in existing_ids(session, n.object_type, [n.object_id]):
        raise NotFoundError(f"Note {note_id} not found")
    return n


def update_note(session: Session, note_id: int, body) -> dict:
    n = _note(session, note_id)
    n.body = _norm_body(body)
    n.updated_at = func.now()
    session.flush()
    session.refresh(n)
    return note_out(n)


def delete_note(session: Session, note_id: int) -> None:
    """Also allowed when the annotated object was deleted since (removes a leftover)."""
    if not _in_bigint(note_id) or session.get(OrgNote, note_id) is None:
        raise NotFoundError(f"Note {note_id} not found")
    session.execute(delete(OrgNote).where(OrgNote.id == note_id))


def tag_counts(session: Session) -> list[dict]:
    rows = session.execute(select(OrgTag.object_type, OrgTag.object_id, OrgTag.tag)).all()
    alive = {t: existing_ids(session, t, [r.object_id for r in rows if r.object_type == t]) for t in ORG_OBJECT_TYPES}
    counts: dict[str, int] = defaultdict(int)
    for t, oid, tag in rows:
        if oid in alive[t]:
            counts[tag] += 1
    return [{"tag": t, "count": counts[t]} for t in sorted(counts)]


def batch(session: Session, object_type: str, ids: list[str]) -> dict[str, dict]:
    if object_type not in ORG_OBJECT_TYPES:
        raise ValidationError(f"object_type must be one of {list(ORG_OBJECT_TYPES)}")
    if len(ids) > MAX_BATCH_IDS:
        raise ValidationError(f"At most {MAX_BATCH_IDS} ids per request.")
    canon = []
    for raw in ids:
        try:
            canon.append(canonical_id(object_type, raw))
        except ValidationError:
            continue                    # a malformed id cannot exist: omitted like an unknown one
    alive = sorted(existing_ids(session, object_type, canon))
    if not alive:
        return {}
    out = {i: {"tags": [], "favorite": False, "note_count": 0, "decision_count": 0, "project_ids": []} for i in alive}
    for oid, tag in session.execute(select(OrgTag.object_id, OrgTag.tag).where(
            OrgTag.object_type == object_type, OrgTag.object_id.in_(alive)).order_by(OrgTag.tag)):
        out[oid]["tags"].append(tag)
    for oid in session.scalars(select(OrgFavorite.object_id).where(OrgFavorite.object_type == object_type,
                                                                   OrgFavorite.object_id.in_(alive))):
        out[oid]["favorite"] = True
    for oid, kind, n in session.execute(select(OrgNote.object_id, OrgNote.kind, func.count()).where(
            OrgNote.object_type == object_type, OrgNote.object_id.in_(alive)).group_by(OrgNote.object_id, OrgNote.kind)):
        out[oid]["note_count"] += n
        if kind == "decision":
            out[oid]["decision_count"] += n
    for oid, pid in session.execute(select(OrgProjectItem.object_id, OrgProjectItem.project_id).where(
            OrgProjectItem.object_type == object_type, OrgProjectItem.object_id.in_(alive))
            .order_by(OrgProjectItem.project_id)):
        out[oid]["project_ids"].append(pid)
    return out


# --- list filters (additive query params of the list endpoints) -------------------------------------------------------

def filter_clause(object_type: str, id_column, tag: str | None, project_id: int | None, favorite: bool | None):
    """A WHERE clause restricting ``id_column`` (the object's id as text) to the U3 filters, or None when no filter is
    given (the list endpoint then runs exactly its previous query)."""
    conds = []
    if tag is not None:
        conds.append(id_column.in_(select(OrgTag.object_id).where(OrgTag.object_type == object_type,
                                                                   OrgTag.tag == norm_tag(tag))))
    if project_id is not None and not _in_bigint(project_id):
        conds.append(false())          # audit L2: no project can have that id (never a database error)
    elif project_id is not None:
        conds.append(id_column.in_(select(OrgProjectItem.object_id).where(OrgProjectItem.object_type == object_type,
                                                                           OrgProjectItem.project_id == project_id)))
    if favorite is not None:
        fav = id_column.in_(select(OrgFavorite.object_id).where(OrgFavorite.object_type == object_type))
        conds.append(fav if favorite else ~fav)
    if not conds:
        return None
    return and_(*conds)


def filtered_keys(session: Session, object_type: str, tag: str | None, project_id: int | None,
                  favorite: bool | None) -> set[str] | None:
    """The ids (text) passing the filters among the visible objects of ``object_type``; None when no filter is given."""
    col = _id_column(object_type)
    clause = filter_clause(object_type, col, tag, project_id, favorite)
    if clause is None:
        return None
    return set(session.scalars(select(col).where(clause).distinct()))
