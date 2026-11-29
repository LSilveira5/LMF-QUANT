"""Static guard for the implementation identity (B4.1.2, audit H1): what ``strategies/identity.py`` cannot see must not
exist.

The identity closure follows names: a module imported only for its side effects, or code in a package ``__init__``, runs
on import without being an identity component, so it could change behaviour with no identity change. The rule enforced
here keeps that blind spot empty, without touching ``identity.py`` (the 9 pinned hashes):

1. a package ``__init__.py`` holds only a docstring, plain imports and ``__all__``;
2. in a module, every module-level import of a project module (``lmf_quant.*`` or relative) binds a name that the
   module's code READS (``__all__`` does not count: a re-export is not a use) - no side-effect-only import;
3. no module-level statement mutates state: only docstrings, imports, function / class definitions (decorators limited
   to ``dataclass``), assignments to plain names, and ``<Class>.model_rebuild()`` of a class defined in the same module.

Pure ``ast``: usable on any directory (the real packages and renamed attack copies).
"""

from __future__ import annotations

import ast
from pathlib import Path

ALLOWED_DECORATORS = frozenset({"dataclass", "dataclasses.dataclass"})


def _dotted(node: ast.expr) -> str:
    if isinstance(node, ast.Call):
        return _dotted(node.func)
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return node.id if isinstance(node, ast.Name) else type(node).__name__


def _is_docstring(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)


def _is_all(stmt: ast.stmt) -> bool:
    return (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == "__all__")


def _project_import(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.ImportFrom):
        return stmt.level > 0 or (stmt.module or "").split(".")[0] == "lmf_quant"
    return isinstance(stmt, ast.Import) and any(a.name.split(".")[0] == "lmf_quant" for a in stmt.names)


def _bound(stmt: ast.Import | ast.ImportFrom) -> list[str]:
    if isinstance(stmt, ast.Import):
        return [a.asname or a.name.split(".")[0] for a in stmt.names]
    return [a.asname or a.name for a in stmt.names]


def violations(path: Path) -> list[str]:
    """Rule violations of one source file (empty list = compliant)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    name = path.name
    out: list[str] = []
    if name == "__init__.py":
        for stmt in tree.body:
            if not (_is_docstring(stmt) or isinstance(stmt, ast.Import | ast.ImportFrom) or _is_all(stmt)):
                out.append(f"{name}:{stmt.lineno}: executable statement in a package __init__ ({type(stmt).__name__})")
        return out
    loads = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    loads |= {n.value.id for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)}
    classes = {s.name for s in tree.body if isinstance(s, ast.ClassDef)}
    for stmt in tree.body:
        where = f"{name}:{stmt.lineno}"
        if _is_docstring(stmt):
            continue
        if isinstance(stmt, ast.Import | ast.ImportFrom):
            if _project_import(stmt):
                unused = [b for b in _bound(stmt) if b not in loads and b != "*"]
                if unused or any(a.name == "*" for a in stmt.names):
                    out.append(f"{where}: project import not read by the module (side effect only): {unused or '*'}")
            continue
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            bad = [_dotted(d) for d in stmt.decorator_list if _dotted(d) not in ALLOWED_DECORATORS]
            if bad:
                out.append(f"{where}: decorator {bad} on {stmt.name} (registration / mutation at import)")
            continue
        if isinstance(stmt, ast.Assign | ast.AnnAssign):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            if all(isinstance(t, ast.Name) for t in targets):
                continue
            out.append(f"{where}: assignment to {[_dotted(t) for t in targets]} (mutates another object at import)")
            continue
        if (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute)
                and stmt.value.func.attr == "model_rebuild" and isinstance(stmt.value.func.value, ast.Name)
                and stmt.value.func.value.id in classes and not stmt.value.args and not stmt.value.keywords):
            continue
        out.append(f"{where}: module-level {type(stmt).__name__} statement (runs at import)")
    return out


def package_violations(directory: Path) -> dict[str, list[str]]:
    """Violations of every ``*.py`` directly in ``directory`` (file name -> violations), compliant files omitted."""
    out = {}
    for path in sorted(directory.glob("*.py")):
        v = violations(path)
        if v:
            out[path.name] = v
    return out
