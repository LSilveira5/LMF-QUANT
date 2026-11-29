"""Strategy registry with automatic discovery of modules in this package."""

from __future__ import annotations

import importlib
import pkgutil

from pydantic import ValidationError as PydanticValidationError

from lmf_quant.core.errors import ValidationError
from lmf_quant.strategies.base import Strategy

_REGISTRY: dict[str, type[Strategy]] = {}
_DISCOVERED = False


def register(cls: type[Strategy]) -> type[Strategy]:
    code = cls.code.upper()
    if code in _REGISTRY and _REGISTRY[code] is not cls:
        raise ValueError(f"Strategy code '{code}' registered twice")
    _REGISTRY[code] = cls
    return cls


def _discover() -> None:
    global _DISCOVERED
    if _DISCOVERED:
        return
    import lmf_quant.strategies as pkg

    for mod in pkgutil.iter_modules(pkg.__path__):
        if mod.name not in {"base", "registry", "helpers", "identity"}:
            importlib.import_module(f"{pkg.__name__}.{mod.name}")
    _DISCOVERED = True


def all_strategies() -> list[type[Strategy]]:
    _discover()
    return [_REGISTRY[k] for k in sorted(_REGISTRY)]


def get_strategy_class(code: str) -> type[Strategy]:
    _discover()
    try:
        return _REGISTRY[code.upper()]
    except KeyError:
        raise ValidationError(f"Unknown strategy '{code}'. Available: {sorted(_REGISTRY)}") from None


def build_strategy(code: str, params: dict | None) -> Strategy:
    cls = get_strategy_class(code)
    try:
        return cls(params)
    except PydanticValidationError as exc:
        details = "; ".join(
            f"{'.'.join(map(str, e['loc'])) + ': ' if e['loc'] else ''}{e['msg'].removeprefix('Value error, ')}"
            for e in exc.errors()
        )
        raise ValidationError(f"Invalid parameters for {cls.code}: {details}") from exc
