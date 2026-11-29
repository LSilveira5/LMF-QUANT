from typing import Any

from fastapi import APIRouter, Body

from lmf_quant.api.schemas import StrategyOut
from lmf_quant.strategies.registry import all_strategies, get_strategy_class

router = APIRouter(prefix="/strategies", tags=["strategies"])


@router.get("", response_model=list[StrategyOut])
def list_strategies():
    """Registered strategies with the JSON Schema of their parameters (drives the UI form)."""
    return [cls.describe() for cls in all_strategies()]


@router.post("/rules/validate")
def validate_rule_tree(tree: Any = Body(..., description="A rule tree (grammar v1, docs/STRATEGY_RULES.md)")):
    """B4.1.3a, read-only (no database, nothing stored): what RULE_BUILDER makes of a rule tree. Never a 422 for an
    invalid TREE - the answer lists its errors (``ok`` false). ``errors`` / ``warnings``: ``{path, code, message}`` with
    the path inside the tree; ``warmup`` / ``warmup_max``: bars of history before the tree is defined, free parameters at
    their defaults / upper bounds; ``definition_hash`` and ``canonical`` (the frozen canonical form stored as
    ``config.parameters``) only for a valid tree; ``free_parameters``: the declared ones with the key a sensitivity /
    walk-forward grid uses (``"$name"``); ``indicator_calls``: distinct indicator calls (free parameters unresolved)."""
    from lmf_quant.strategies.rule_builder import RuleBuilder, interpreter_report
    from lmf_quant.strategies.rules.canonical import canonical_json

    report = interpreter_report(tree)
    ok = report.tree is not None and not report.errors
    params = report.tree.parameters if report.tree is not None else {}
    return {"ok": ok, "interpreter": {"code": RuleBuilder.code, "version": RuleBuilder.version},
            "errors": [i.as_dict() for i in report.errors], "warnings": [i.as_dict() for i in report.warnings],
            "warmup": report.warmup if ok else None, "warmup_max": report.warmup_max if ok else None,
            "definition_hash": report.definition_hash if ok else None,
            "canonical": canonical_json(report.tree) if ok else None,
            "free_parameters": [{"name": n, "grid_key": f"${n}", **p.model_dump(mode="json")}
                                for n, p in sorted(params.items())],
            "indicator_calls": report.indicator_calls if ok else None}


@router.get("/{code}", response_model=StrategyOut)
def get_strategy(code: str):
    return get_strategy_class(code).describe()
