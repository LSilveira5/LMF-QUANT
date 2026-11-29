"""Persist a research study and its individual cells (queryable across studies)."""

from __future__ import annotations

from sqlalchemy.orm import Session

from lmf_quant.core.version import APP_VERSION, ENGINE_VERSION
from lmf_quant.database.models import ResearchCell, ResearchRun


def save_study(session: Session, kind: str, name: str | None, base_config: dict, study_params: dict, result: dict,
               seed: int | None, duration_ms: int, cells: list[tuple[int | None, dict]] = ()) -> ResearchRun:
    run = ResearchRun(kind=kind, name=name, base_config=base_config, study_params=study_params, result=result,
                      engine_version=ENGINE_VERSION, app_version=APP_VERSION, random_seed=seed,
                      duration_ms=duration_ms)
    session.add(run)
    session.flush()
    session.add_all([ResearchCell(research_run_id=run.id, fold=fold, strategy=base_config.get("strategy", ""),
                                  params=c["params"], config_hash=c.get("config_hash") or "",
                                  dataset_hash=c.get("dataset_hash"), valid=bool(c.get("valid")),
                                  error=c.get("error"), metrics=c.get("metrics"), in_sample=c.get("in_sample"),
                                  out_of_sample=c.get("out_of_sample"), engine_version=ENGINE_VERSION)
                     for fold, c in cells])
    session.flush()
    return run
