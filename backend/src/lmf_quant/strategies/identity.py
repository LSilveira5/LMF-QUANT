"""Implementation identity of a strategy and the version gate (B4 F0.1).

``Strategy.source_hash`` covers the text of the class only: a change in a helper, in the base class or in what the
strategy is given (``FundamentalsView``) was invisible, and a comment changed it. ``implementation_identity`` hashes what
actually decides the signals, as a list of named components.

Components (resolved explicitly, never "the repository"):

* every class of the strategy's MRO that is project code, and ``MarketData`` (the strategy's input);
* the transitive closure of the top-level names they use, per SYMBOL: a helper the strategy does not call is not part
  of its identity. A name that cannot be resolved falls back to its whole module, never to nothing;
* ``INJECTED``: objects handed to the strategy at run time, which no static reading finds (``uses_fundamentals``);
* module level: a name is bound by ANY statement that stores it (``if``, ``try``, ``for``, ``with``, ``A, *B = ...``,
  ``K = o.v = ...``, ``global K`` in a function). In a module the closure touches, statements bound to no name always
  count (they run at import), and so does an assignment that reads a name in use (``Y = mutate(X)``).

Code a static reading cannot follow: ``globals()`` / ``vars()`` pull in the whole module; dynamic loading (``__import__``,
``import_module``, ``exec``, ``eval``, ``compile``, ``runpy``, ``sys.modules``) refuses the identification, because hashing
the file that names the target says nothing about the target. Not followed: a function that mutates a name in use and is
called only from code outside the closure.

Boundaries (``OUTSIDE``, ``INFRASTRUCTURE_MEMBERS``, ``METADATA_MEMBERS``): the registry, errors, the database models, and
the data layer are not implementation - what the data layer serves is pinned by the dataset hash, the availability rule
and the execution rules, and the engine by ``ENGINE_VERSION``. Third-party libraries are the environment, not the
strategy. The strategy's own ``version``, ``name`` and ``description`` are the label, not the implementation.

Normalization (``IDENTITY_SCHEME``): the AST, so comments, formatting and line endings do not count; docstrings and other
no-op statements are dropped. The serialization is our own (``ast.dump`` changes between Python versions).

Gate (``strategy_gate``): for a NEW run, the identity must be the one registered for (code, version) in
``strategies.source_hash``; a different one is refused until the version is bumped. A reproduction of a stored run or a
snapshot replay is never refused: it must go on reproducing, and only reports the divergence. This identity is
informational for every stored hash: it enters neither ``config_hash`` nor ``spec_hash``.

Memo: the identity is computed once per class OBJECT in a process, from the source on disk at that moment. A module
reloaded with its class (``--reload``, a new worker) is a new class and is read again; a file edited under a running
process is not seen until then, which is also when the process starts running it. Reloading only a helper module, with
the strategy class kept, is not seen either: restart the process.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
import weakref
from pathlib import Path

from lmf_quant.core.errors import StrategyVersionError, ValidationError
from lmf_quant.strategies.base import MarketData, Strategy

IDENTITY_SCHEME = "ast_v1"

OUTSIDE = ("lmf_quant.strategies.registry", "lmf_quant.strategies.identity", "lmf_quant.core", "lmf_quant.config",
           "lmf_quant.database", "lmf_quant.data")
METADATA_MEMBERS = frozenset({"version", "name", "description"})
INFRASTRUCTURE_MEMBERS = {"lmf_quant.strategies.base:Strategy": frozenset({"source_hash", "describe"})}
INJECTED = (("uses_fundamentals", "lmf_quant.fundamentals.view", "FundamentalsView"),)

_WHOLE_MODULE = "*"
_MODULE_LEVEL = "<module-level>"
_DYNAMIC_LOADERS = frozenset({"__import__", "import_module", "exec", "eval", "compile", "run_path", "run_module"})
_ATTRIBUTE_LOADERS = frozenset({"import_module", "run_path", "run_module"})   # ``re.compile`` is not a loader
_NAMESPACE_READERS = frozenset({"globals", "vars"})
_LISTED_COMPONENTS = 12
_MEMO: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()     # class -> identity (module notes)


def _is_noop(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Pass) or (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant))


def _strip_noops(tree: ast.AST) -> None:
    """Docstrings, ``pass``, ``...``: a body without them runs the same."""
    for node in ast.walk(tree):
        for attr in ("body", "orelse", "finalbody"):
            stmts = getattr(node, attr, None)
            if isinstance(stmts, list):
                setattr(node, attr, [s for s in stmts if not _is_noop(s)])


def _canon(value) -> str:
    """Stable text of an AST: fields that are empty or absent are skipped, so a Python release that only adds an empty
    field (``type_params``) or changes ``ast.dump`` does not change the identity."""
    if isinstance(value, ast.AST):
        parts = []
        for name in value._fields:
            if name in ("type_comment", "kind"):
                continue
            item = getattr(value, name, None)
            if item is not None and item != []:
                parts.append(f"{name}={_canon(item)}")
        return f"{type(value).__name__}({','.join(parts)})"
    if isinstance(value, list):
        return "[" + ",".join(_canon(v) for v in value) + "]"
    return f"{type(value).__name__}:{value!r}"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _targets(target: ast.expr) -> list[str] | None:
    """Plain names assigned by ``target``; None when it assigns anything else (``X[k] = ...``, ``a.b = ...``)."""
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, ast.Tuple | ast.List):
        names = [_targets(t) for t in target.elts]
        return None if any(n is None for n in names) else [x for n in names for x in n]
    return None


def _bound_here(stmt: ast.stmt) -> tuple[list[str], list[ast.stmt]]:
    """Names a module-level statement binds, at any depth of ``if`` / ``try`` / ``for`` / ``with`` / ``match``, and the
    imports inside it. A nested function or class binds its own name only: its body is another scope."""
    names: list[str] = []
    imports: list[ast.stmt] = []
    stack: list[ast.AST] = [stmt]
    while stack:
        n = stack.pop()
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.append(n.name)
            continue
        if isinstance(n, ast.Lambda):
            continue
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store | ast.Del):
            names.append(n.id)
        elif isinstance(n, ast.MatchAs | ast.MatchStar) and n.name:     # ``except E as K``: K ends with the handler
            names.append(n.name)
        elif isinstance(n, ast.MatchMapping) and n.rest:
            names.append(n.rest)
        elif isinstance(n, ast.Import | ast.ImportFrom):
            imports.append(n)
        stack.extend(ast.iter_child_nodes(n))
    return names, imports


class _Module:
    """Top level of one source file: what each name binds to, and the statements that belong to no name."""

    def __init__(self, name: str, path: str, is_package: bool):
        self.name = name
        self.package = name if is_package else name.rpartition(".")[0]
        self.tree = ast.parse(Path(path).read_bytes(), filename=path)
        _strip_noops(self.tree)
        self.bindings: dict[str, list[ast.stmt]] = {}
        self.imports: dict[str, tuple[str, str | None]] = {}
        self.stars: list[str] = []
        self.side: list[ast.stmt] = []         # bound to no name, or not only to names: they count with the module
        self.plain: list[ast.stmt] = []        # ``X = ...``: they count when they read a name in use
        for stmt in self.tree.body:
            self._add(stmt)
        for stmt in self.tree.body:            # ``global K`` inside a function: that function binds K too
            for n in ast.walk(stmt):
                if isinstance(n, ast.Global):
                    self._bind(n.names, stmt)

    def _bind(self, names: list[str], stmt: ast.stmt) -> None:
        for n in dict.fromkeys(names):
            nodes = self.bindings.setdefault(n, [])
            if stmt not in nodes:
                nodes.append(stmt)

    def _add(self, stmt: ast.stmt) -> None:
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            self._bind([stmt.name], stmt)
        elif isinstance(stmt, ast.Import | ast.ImportFrom):
            self.imports.update(self.imported(stmt))
        else:
            names, imports = _bound_here(stmt)
            self._bind(names, stmt)
            for i in imports:
                self.imports.update(self.imported(i))
            plain = ((isinstance(stmt, ast.Assign) and all(_targets(t) is not None for t in stmt.targets))
                     or (isinstance(stmt, ast.AnnAssign | ast.AugAssign) and isinstance(stmt.target, ast.Name)))
            (self.plain if plain else self.side).append(stmt)

    def imported(self, stmt: ast.Import | ast.ImportFrom) -> dict[str, tuple[str, str | None]]:
        """Local name -> (module, symbol); symbol None: the name is the module itself."""
        out: dict[str, tuple[str, str | None]] = {}
        if isinstance(stmt, ast.Import):
            for a in stmt.names:
                out[a.asname or a.name.partition(".")[0]] = (a.name if a.asname else a.name.partition(".")[0], None)
            return out
        source = importlib.util.resolve_name("." * stmt.level + (stmt.module or ""), self.package or ".") \
            if stmt.level else stmt.module
        for a in stmt.names:
            if a.name == "*":
                self.stars.append(source)
            else:
                out[a.asname or a.name] = (source, a.name)
        return out


def _member_names(stmt: ast.stmt) -> list[str]:
    if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return [stmt.name]
    if isinstance(stmt, ast.Assign):
        return [n for t in stmt.targets for n in (_targets(t) or [])]
    if isinstance(stmt, ast.AnnAssign):
        return _targets(stmt.target) or []
    return []


def _without_members(node: ast.ClassDef, drop: frozenset[str]) -> ast.ClassDef:
    """Copy of a class without the members ``drop``, also from ``code, name, version = "X", "Y", "1"``."""
    body = []
    for stmt in node.body:
        names = _member_names(stmt)
        if not drop.intersection(names):
            body.append(stmt)
        elif (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Tuple)
              and isinstance(stmt.value, ast.Tuple) and len(names) == len(stmt.value.elts)):
            kept = [(t, v) for t, v in zip(stmt.targets[0].elts, stmt.value.elts, strict=True)
                    if not (isinstance(t, ast.Name) and t.id in drop)]
            if kept:
                part = copy.copy(stmt)
                part.targets = [ast.Tuple(elts=[t for t, _ in kept], ctx=ast.Store())]
                part.value = ast.Tuple(elts=[v for _, v in kept], ctx=ast.Load())
                body.append(part)
    clone = copy.copy(node)
    clone.body = body
    return clone


class _Closure:
    def __init__(self, cls: type[Strategy]):
        self.cls = cls
        self.roots = {"lmf_quant", cls.__module__.partition(".")[0]}
        self.modules: dict[str, _Module | None] = {}
        self.parts: dict[str, list[ast.AST]] = {}      # component id -> nodes
        self.seen: set[tuple[str, str]] = set()
        self.labels = {c.__name__ for c in cls.__mro__ if isinstance(c, type) and issubclass(c, Strategy)}

    def inside(self, module: str) -> bool:
        if module.partition(".")[0] not in self.roots:
            return False
        return not any(module == o or module.startswith(o + ".") for o in OUTSIDE)

    def module(self, name: str) -> _Module | None:
        if name not in self.modules:
            try:
                spec = importlib.util.find_spec(name)
            except (ImportError, ValueError, AttributeError):
                spec = None
            origin = getattr(spec, "origin", None)
            self.modules[name] = (_Module(name, origin, spec.submodule_search_locations is not None)
                                  if origin and origin.endswith(".py") else None)
        return self.modules[name]

    def visit_module(self, name: str) -> None:
        """The whole file: the fail-safe of a name that could not be resolved to a symbol."""
        if not self.inside(name) or (name, _WHOLE_MODULE) in self.seen:
            return
        m = self.module(name)
        if m is None:
            return
        self.seen.add((name, _WHOLE_MODULE))
        self.parts[f"{name}:{_WHOLE_MODULE}"] = [m.tree]
        self.walk(m, m.tree)

    def visit(self, name: str, symbol: str) -> None:
        if not self.inside(name) or (name, symbol) in self.seen:
            return
        self.seen.add((name, symbol))
        m = self.module(name)
        if m is None:
            return
        if symbol in m.bindings:
            nodes = [self.prepared(name, symbol, n) for n in m.bindings[symbol]]
            self.parts[f"{name}:{symbol}"] = nodes
            for n in nodes:
                self.walk(m, n)
        elif symbol in m.imports:
            self.follow(*m.imports[symbol])
        elif self.module(f"{name}.{symbol}") is not None:
            self.visit_module(f"{name}.{symbol}")
        else:
            for star in m.stars:
                self.visit_module(star)
            if not m.stars:
                self.visit_module(name)

    def prepared(self, module: str, symbol: str, node: ast.stmt) -> ast.stmt:
        if not isinstance(node, ast.ClassDef):
            return node
        drop = INFRASTRUCTURE_MEMBERS.get(f"{module}:{symbol}", frozenset())
        if symbol in self.labels:
            drop = drop | METADATA_MEMBERS
        return _without_members(node, drop)

    def follow(self, module: str, symbol: str | None) -> None:
        if symbol is None:
            self.visit_module(module)
        else:
            self.visit(module, symbol)

    def is_module(self, ref: tuple[str, str | None]) -> str | None:
        """Dotted name when ``ref`` is a module: ``import x.y as z``, ``from x import y`` with y a submodule."""
        module, symbol = ref
        if symbol is None:
            return module
        if not self.inside(module):
            return None
        source = self.module(module)
        if source is not None and symbol in source.bindings:
            return None
        return f"{module}.{symbol}" if self.module(f"{module}.{symbol}") is not None else None

    def walk(self, m: _Module, node: ast.AST) -> None:
        """Resolve what ``node`` references. Over-approximates: a local that shadows a module-level name pulls it in."""
        self.dynamic(m, node)
        scope = dict(m.imports)
        for n in ast.walk(node):
            if isinstance(n, ast.Import | ast.ImportFrom):
                scope.update(m.imported(n))
        consumed: set[int] = set()
        for n in ast.walk(node):
            if isinstance(n, ast.Attribute):
                chain, base = [n.attr], n.value
                while isinstance(base, ast.Attribute):
                    chain.append(base.attr)
                    base = base.value
                if not isinstance(base, ast.Name) or base.id not in scope:
                    continue
                dotted = self.is_module(scope[base.id])
                if dotted is None:
                    continue
                consumed.add(id(base))
                self.chain(dotted, list(reversed(chain)))
        for n in ast.walk(node):
            if isinstance(n, ast.Name):
                if n.id in m.bindings:
                    self.visit(m.name, n.id)
                if n.id in scope and id(n) not in consumed:     # ``try: from x import y / except: y = None``: both
                    self.follow(*scope[n.id])
            elif isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names):
                self.visit_module(importlib.util.resolve_name("." * n.level + (n.module or ""), m.package or ".")
                                  if n.level else n.module)

    def dynamic(self, m: _Module, node: ast.AST) -> None:
        """What a static reading cannot follow (module notes): refuse a dynamic loader, take the whole module for a read
        of its namespace."""
        for n in ast.walk(node):
            loader = None
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                loader = n.id if n.id in _DYNAMIC_LOADERS else None
                if n.id in _NAMESPACE_READERS:
                    self.visit_module(m.name)
            elif isinstance(n, ast.Attribute):
                if n.attr in _ATTRIBUTE_LOADERS:
                    loader = n.attr
                elif n.attr == "modules" and isinstance(n.value, ast.Name) and n.value.id == "sys":
                    loader = "sys.modules"
            if loader is not None:
                raise ValidationError(f"Strategy {self.cls.code}: {m.name} uses {loader}, which loads code that the "
                                      "implementation identity cannot follow, so its implementation cannot be identified. "
                                      "Import the dependency statically.")

    def chain(self, module: str, attrs: list[str]) -> None:
        """``module.a.b``: the deepest submodule, then the symbol read from it."""
        for i, a in enumerate(attrs):
            if self.inside(module) and self.module(f"{module}.{a}") is not None:
                module = f"{module}.{a}"
                if i == len(attrs) - 1:
                    self.visit_module(module)
            else:
                self.visit(module, a)
                return

    def statements(self) -> None:
        """Of a module the closure touches: every statement that is not only an assignment to plain names (it runs at
        import: ``del MarketData.series_source``), and an assignment that reads a name in use (``Y = mutate(X)``)."""
        done: set[int] = set()
        grew = True
        while grew:
            grew = False
            for m in [x for x in self.modules.values() if x is not None and self.inside(x.name)]:
                used = {sym for mod, sym in self.seen if mod == m.name}
                if not used:
                    continue
                reads = [s for s in m.plain if used.intersection(
                    n.id for n in ast.walk(s) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load))
                    and not used.intersection(_bound_here(s)[0])]
                for stmt in [*m.side, *reads]:
                    if id(stmt) in done:
                        continue
                    done.add(id(stmt))
                    self.parts.setdefault(f"{m.name}:{_MODULE_LEVEL}", []).append(stmt)
                    self.walk(m, stmt)
                    grew = True
        for key, nodes in self.parts.items():
            if key.endswith(f":{_MODULE_LEVEL}"):
                nodes.sort(key=lambda n: n.lineno)

    def local_class(self, c: type) -> None:
        """A class that is not at the top level of its module (nested, or defined inside a function)."""
        m = self.module(c.__module__)
        found = [n for n in ast.walk(m.tree) if isinstance(n, ast.ClassDef) and n.name == c.__name__] if m else []
        if not found:
            raise ValidationError(f"Strategy class {c.__qualname__}: its source cannot be located in {c.__module__}, so "
                                  "its implementation cannot be identified.")
        nodes = [self.prepared(c.__module__, c.__name__, n) for n in found]
        self.parts[f"{c.__module__}:{c.__qualname__}"] = nodes
        for n in nodes:
            self.walk(m, n)


def implementation_identity(cls: type[Strategy]) -> dict:
    """``{code, version, source_hash, implementation_scheme, implementation_hash, components}``. ``components``:
    ``[{component: "module:symbol", hash}]`` in sorted order. Deterministic, and independent of comments, docstrings,
    formatting and line endings. Fails closed: a strategy whose source cannot be read, or that loads code dynamically,
    cannot be identified. Memoized per class object (module notes); the caller gets its own copy."""
    identity = _MEMO.get(cls)
    if identity is None:
        identity = _MEMO[cls] = _compute_identity(cls)
    return copy.deepcopy(identity)


def _compute_identity(cls: type[Strategy]) -> dict:
    closure = _Closure(cls)
    for c in cls.__mro__:
        if not isinstance(c, type) or not closure.inside(c.__module__):
            continue
        if "." in c.__qualname__:
            closure.local_class(c)
        else:
            closure.visit(c.__module__, c.__name__)
    closure.visit(MarketData.__module__, MarketData.__name__)
    for flag, module, symbol in INJECTED:
        if getattr(cls, flag, False):
            closure.visit(module, symbol)
    closure.statements()
    if closure.module(cls.__module__) is None:
        raise ValidationError(f"Strategy {cls.code}: the source of {cls.__module__} cannot be read, so its "
                              "implementation cannot be identified.")
    components = [{"component": key, "hash": _sha(_canon(closure.parts[key]))} for key in sorted(closure.parts)]
    digest = _sha(json.dumps({"scheme": IDENTITY_SCHEME, "components": components}, sort_keys=True))
    return {"code": cls.code, "version": cls.version, "source_hash": cls.source_hash(),
            "implementation_scheme": IDENTITY_SCHEME, "implementation_hash": digest, "components": components}


def strategy_gate(session, cls: type[Strategy], *, enforce: bool = True) -> dict:
    """The identity of ``cls``, checked against the one registered for (code, version). Read-only: the run that goes on
    writes the row (``BacktestRunner._strategy_record``).

    Accepted: nothing registered yet; the registered identity; or a row older than this gate that holds the hash of the
    class text (``source_hash``) when that text is still byte-identical. Anything else is a change without a version bump:
    ``StrategyVersionError`` when ``enforce`` (a new run), the identity otherwise (the caller reports the divergence)."""
    identity = implementation_identity(cls)
    rec = _registered(session, cls)
    if enforce and rec is not None and rec.source_hash not in (identity["implementation_hash"], identity["source_hash"]):
        raise StrategyVersionError(
            f"Strategy {cls.code} v{cls.version}: the implementation changed without a version bump (registered "
            f"{rec.source_hash[:12]}, current {identity['implementation_hash'][:12]}). {_what_changed(session, rec, identity)} "
            "Bump `version` on the strategy class to run it as a new version, or restore the previous code. Stored runs "
            "and their reruns are not affected.")
    return identity


def _registered(session, cls: type[Strategy]):
    from sqlalchemy import select

    from lmf_quant.database.models import StrategyRecord

    return session.scalar(select(StrategyRecord).where(StrategyRecord.code == cls.code,
                                                       StrategyRecord.version == cls.version))


def _listed(names: list[str]) -> str:
    more = len(names) - _LISTED_COMPONENTS
    return ", ".join(names[:_LISTED_COMPONENTS]) + (f" and {more} more" if more > 0 else "")


def _what_changed(session, rec, identity: dict) -> str:
    """The components that differ when a stored backtest recorded the registered identity; else the current ones (a
    version registered by a run that stored nothing, or a row older than the gate, has no list to compare with)."""
    from sqlalchemy import select

    from lmf_quant.database.models import Backtest

    strategy = Backtest.data_snapshot["strategy"]
    recorded = session.scalar(select(strategy["components"]).where(
        Backtest.strategy_id == rec.id, strategy["implementation_hash"].astext == rec.source_hash).limit(1))
    now = {c["component"]: c["hash"] for c in identity["components"]}
    if recorded:
        before = {c["component"]: c["hash"] for c in recorded}
        return f"Changed: {_listed(sorted(k for k in before.keys() | now.keys() if before.get(k) != now.get(k)))}."
    return f"Current components: {_listed(sorted(now))}."


def anchor_identity(session, cls: type[Strategy], identity: dict, *, upgrade: bool = True):
    """The row of (code, version), which holds the registered implementation hash in ``source_hash``: created at the first
    execution of a version; a row older than the gate (the hash of the class text, still byte-identical) moves to the
    implementation hash when ``upgrade`` (a new run, never a reproduction). A different identity is left as it is."""
    from lmf_quant.database.models import StrategyRecord

    rec = _registered(session, cls)
    if rec is None:
        rec = StrategyRecord(code=cls.code, version=cls.version, name=cls.name, description=cls.description,
                             param_schema=cls.Params.model_json_schema(), source_hash=identity["implementation_hash"])
        session.add(rec)
        session.flush()
    elif upgrade and rec.source_hash == identity["source_hash"]:
        rec.source_hash = identity["implementation_hash"]
    return rec


def compare_identities(original: dict | None, current: dict) -> dict:
    """Divergence between the identity recorded by an original and the one of its reproduction - a note, never a
    refusal. ``identical`` None: the original recorded nothing comparable. ``basis``: ``implementation``, or
    ``class_source`` for an original older than this identity (only the text of the class was recorded)."""
    brief = {k: current.get(k) for k in ("code", "version", "source_hash", "implementation_hash")}
    out = {"identical": None, "basis": None, "original": None, "current": brief, "changed_components": None}
    if not original:
        return out
    out["original"] = {k: original.get(k) for k in brief}
    if original.get("implementation_hash"):
        a = {c["component"]: c["hash"] for c in original.get("components") or []}
        b = {c["component"]: c["hash"] for c in current.get("components") or []}
        return {**out, "basis": "implementation",
                "identical": original["implementation_hash"] == current.get("implementation_hash"),
                "changed_components": sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))}
    if original.get("source_hash"):
        return {**out, "basis": "class_source", "identical": original["source_hash"] == current.get("source_hash")}
    return out


def divergence_note(comparison: dict, reader: str = "reproduction") -> str:
    """Sentence for a verdict or a warning; empty unless the recorded identity is known to differ."""
    if comparison["identical"] is not False:
        return ""
    a, b = comparison["original"], comparison["current"]
    key = "implementation_hash" if comparison["basis"] == "implementation" else "source_hash"
    return (f"Strategy implementation differs: {a['code']} v{a['version']} {(a.get(key) or '?')[:12]} (original) vs "
            f"v{b['version']} {(b.get(key) or '?')[:12]} ({reader}).")
