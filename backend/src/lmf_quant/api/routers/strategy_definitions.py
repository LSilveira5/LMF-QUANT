"""B4.1.3b: the library of saved RULE_BUILDER strategies (append-only versions; docs/API.md "Biblioteca de estratégias").
Thin: the rules are in ``services.strategy_definitions``."""

from fastapi import APIRouter, Depends, Response
from sqlalchemy.orm import Session

from lmf_quant.api.schemas import (
    StrategyDefinitionCreate,
    StrategyDefinitionHistory,
    StrategyDefinitionSummary,
    StrategyDefinitionVersion,
    StrategyDefinitionVersionCreate,
    StrategyHashMatch,
)
from lmf_quant.database.session import get_session
from lmf_quant.services import org
from lmf_quant.services import strategy_definitions as svc

router = APIRouter(prefix="/strategy-definitions", tags=["strategy-definitions"])


@router.get("", response_model=list[StrategyDefinitionSummary])
def list_strategies(include_archived: bool = False, tag: str | None = None, project_id: int | None = None,
                    favorite: bool | None = None, session: Session = Depends(get_session)):
    """One entry per saved strategy (its latest version), newest first; archived ones only with ``include_archived``.
    B4.4 U3 (additive): ``tag`` / ``project_id`` / ``favorite`` keep only the strategies (keys) annotated so."""
    out = svc.list_library(session, include_archived)
    keys = org.filtered_keys(session, "strategy_definition", tag, project_id, favorite)
    return out if keys is None else [s for s in out if s["key"] in keys]


@router.get("/by-hash/{definition_hash}", response_model=list[StrategyHashMatch])
def by_hash(definition_hash: str, session: Session = Depends(get_session)):
    """Saved versions whose tree has this ``definition_hash`` (what a RULE_BUILDER run records in
    ``data_snapshot.strategy.definition_hash``), OLDEST first; ``[]`` when none."""
    return svc.by_hash(session, definition_hash)


@router.get("/{key}", response_model=StrategyDefinitionHistory)
def get_strategy(key: str, session: Session = Depends(get_session)):
    return svc.get_strategy(session, key)


@router.get("/{key}/versions/{version}", response_model=StrategyDefinitionVersion)
def get_version(key: str, version: int, session: Session = Depends(get_session)):
    return svc.get_version(session, key, version)


@router.post("", status_code=201, response_model=StrategyDefinitionVersion)
def create_strategy(body: StrategyDefinitionCreate, session: Session = Depends(get_session)):
    """A new strategy (version 1). The tree must be valid for RULE_BUILDER (warnings allowed): otherwise 422
    ``RuleValidationError`` with ``rule_errors`` (paths inside the tree) and ``location: "tree"``."""
    out = svc.create_strategy(session, body.name, body.description, body.tree)
    session.commit()
    return out


@router.post("/{key}/versions", response_model=StrategyDefinitionVersion)
def add_version(key: str, body: StrategyDefinitionVersionCreate, response: Response,
                session: Session = Depends(get_session)):
    """201 with the new version (latest + 1); 200 with the latest version when tree hash, name and description equal it
    (nothing written)."""
    out, created = svc.add_version(session, key, body.tree, body.name, body.description, body.parent_version)
    session.commit()
    response.status_code = 201 if created else 200
    return out


@router.post("/{key}/archive", response_model=StrategyDefinitionSummary)
def archive(key: str, session: Session = Depends(get_session)):
    out = svc.set_archived(session, key, True)
    session.commit()
    return out


@router.post("/{key}/unarchive", response_model=StrategyDefinitionSummary)
def unarchive(key: str, session: Session = Depends(get_session)):
    out = svc.set_archived(session, key, False)
    session.commit()
    return out
