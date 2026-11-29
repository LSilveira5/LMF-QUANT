"""B4.4 U3: research organisation - projects, tags, notes, favourites (contract: docs/contracts/b44_org.md section 2).
Thin: the rules are in ``services.org``. Nothing here enters a hash or a reproduction. Per account in jwt mode (api/policy.py
declares each route; database/ownership.py filters and fills owner_id)."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Query, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from lmf_quant.database.session import get_session
from lmf_quant.services import org as svc

router = APIRouter(prefix="/org", tags=["research organisation"])
ObjectType = Literal["backtest", "research_run", "experiment", "strategy_definition"]


class ProjectCreate(BaseModel):
    name: str = Field(..., max_length=400)
    description: str | None = Field(None, max_length=4000)


class ProjectUpdate(BaseModel):
    name: str | None = Field(None, max_length=400)
    description: str | None = Field(None, max_length=4000)


class TagsPut(BaseModel):
    tags: list[str] = Field(..., max_length=100)


class NoteCreate(BaseModel):
    body: str = Field(..., max_length=20_000)
    kind: Literal["note", "decision"] = "note"


class NoteUpdate(BaseModel):
    body: str = Field(..., max_length=20_000)


@router.get("/projects")
def list_projects(session: Session = Depends(get_session)):
    return svc.list_projects(session)


@router.post("/projects", status_code=201)
def create_project(body: ProjectCreate, session: Session = Depends(get_session)):
    out = svc.create_project(session, body.name, body.description)
    session.commit()
    return out


@router.get("/projects/{project_id}")
def get_project(project_id: int, session: Session = Depends(get_session)):
    return svc.get_project(session, project_id)


@router.patch("/projects/{project_id}")
def update_project(project_id: int, body: ProjectUpdate, session: Session = Depends(get_session)):
    out = svc.update_project(session, project_id, body.name, body.description)
    session.commit()
    return out


@router.delete("/projects/{project_id}", status_code=204)
def delete_project(project_id: int, session: Session = Depends(get_session)):
    svc.delete_project(session, project_id)
    session.commit()
    return Response(status_code=204)


@router.put("/projects/{project_id}/items/{object_type}/{object_id}")
def add_item(project_id: int, object_type: ObjectType, object_id: str, session: Session = Depends(get_session)):
    out = svc.add_item(session, project_id, object_type, object_id)
    session.commit()
    return out


@router.delete("/projects/{project_id}/items/{object_type}/{object_id}")
def remove_item(project_id: int, object_type: ObjectType, object_id: str, session: Session = Depends(get_session)):
    out = svc.remove_item(session, project_id, object_type, object_id)
    session.commit()
    return out


@router.get("/tags")
def tags(session: Session = Depends(get_session)):
    """Every tag of the account with the number of (existing) objects carrying it, sorted by tag."""
    return svc.tag_counts(session)


@router.get("/objects/{object_type}")
def objects(object_type: ObjectType, ids: list[str] = Query(default_factory=list), session: Session = Depends(get_session)):
    """Annotation summary of many objects at once (for list pages): only ids that exist and are visible are returned."""
    return svc.batch(session, object_type, ids)


@router.get("/objects/{object_type}/{object_id}")
def annotations(object_type: ObjectType, object_id: str, session: Session = Depends(get_session)):
    return svc.annotations(session, object_type, object_id)


@router.put("/objects/{object_type}/{object_id}/tags")
def put_tags(object_type: ObjectType, object_id: str, body: TagsPut, session: Session = Depends(get_session)):
    out = svc.set_tags(session, object_type, object_id, body.tags)
    session.commit()
    return out


@router.put("/objects/{object_type}/{object_id}/favorite")
def favorite(object_type: ObjectType, object_id: str, session: Session = Depends(get_session)):
    out = svc.set_favorite(session, object_type, object_id, True)
    session.commit()
    return out


@router.delete("/objects/{object_type}/{object_id}/favorite")
def unfavorite(object_type: ObjectType, object_id: str, session: Session = Depends(get_session)):
    out = svc.set_favorite(session, object_type, object_id, False)
    session.commit()
    return out


@router.post("/objects/{object_type}/{object_id}/notes", status_code=201)
def add_note(object_type: ObjectType, object_id: str, body: NoteCreate, session: Session = Depends(get_session)):
    out = svc.add_note(session, object_type, object_id, body.body, body.kind)
    session.commit()
    return out


@router.patch("/notes/{note_id}")
def update_note(note_id: int, body: NoteUpdate, session: Session = Depends(get_session)):
    out = svc.update_note(session, note_id, body.body)
    session.commit()
    return out


@router.delete("/notes/{note_id}", status_code=204)
def delete_note(note_id: int, session: Session = Depends(get_session)):
    svc.delete_note(session, note_id)
    session.commit()
    return Response(status_code=204)
