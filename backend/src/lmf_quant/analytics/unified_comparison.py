"""Unified comparison (B4.4 U1): the config diff of N stored runs (backtests and study cells) - pure functions.

``analytics.comparison.comparability`` already says WHICH dimension differs and how it is classified (strategy / data / execution /
allocation, blocking / caveat / info, explained_by); this module says WHAT differs, value by value: the leaf of the configuration
(``parameters.fast_period``: 10 vs 5), the recorded dimension (``execution_rules.version``: rules_v10 vs rules_v11), the data tier.
Nothing is classified here a second time: every entry takes its class / effect / explained_by from the comparability call of the
SAME items, through a fixed table (``KEY_DIMENSION``: top-level config key -> dimension). No ranking, no score, no direction
("better" / "worse"): values side by side.

Semantics (docs: contract_report.md, docs/API.md "Comparação unificada"):

* CONFIG entries - the stored configurations normalized by ``comparison.normalized_configs``; dicts are walked to dotted paths, lists
  are leaves; a path absent from some items counts as ``null`` there and is listed in ``absent_in``; ``name`` and the execution
  permissions are not configuration (as in comparability).
* RECORDED entries - every comparability dimension that does not come from the configuration, when it is ``different`` (flattened to
  its differing leaves) or ``unknown`` (-> ``not_recorded``, with the items that did not record it).
* DERIVED entries - the data tier (informational: it is not a comparability dimension).
* Order: class (strategy, allocation, execution, data), then source (config, recorded, derived), then path: stable.
"""

from __future__ import annotations

import json
from typing import Any

from lmf_quant.analytics.comparison import COVERED_KEYS, NOT_COMPARED_KEYS

CLASS_ORDER = ("strategy", "allocation", "execution", "data")
SOURCE_ORDER = ("config", "recorded", "derived")

# top-level BacktestConfig key -> the comparability dimension it feeds. Every key of COVERED_KEYS is mapped (guard test); a key
# absent from here falls in ``other_config`` exactly as in ``comparison._other``. ``portfolio`` feeds ``allocator`` (class
# allocation): the older ``portfolio`` dimension (class strategy) carries the same value and is explained_by it.
KEY_DIMENSION: dict[str, str] = {
    "strategy": "strategy", "parameters": "strategy", "portfolio": "allocator",
    "start_date": "window_requested", "end_date": "window_requested",
    "assets": "assets", "universe": "assets",
    "commission": "costs", "slippage": "costs", "fixed_fee": "costs",
    "interest_on_cash": "financing", "financing_spread": "financing", "short_borrow_rate": "financing",
    "short_rebate": "financing", "maintenance_margin": "financing",
    "tax_model": "tax_model", "currency": "currency", "price_adjustment": "price_basis", "frequency": "frequency",
    "execution": "execution_timing",
    "fractional_shares": "trading_rules", "max_leverage": "trading_rules", "rebalance_threshold": "trading_rules",
    "full_rebalance_on_change": "trading_rules", "delisting_value": "trading_rules",
    "initial_capital": "initial_capital", "benchmark": "benchmark", "extra_benchmarks": "benchmark",
    "risk_free": "risk_free", "event_knowledge_bases": "knowledge", "out_of_sample_start": "samples", "risk": "risk_report",
}
OTHER = "other_config"
# dimensions fed by the configuration (their differences are CONFIG entries); every other dimension is a RECORDED one
CONFIG_DIMENSIONS = frozenset(KEY_DIMENSION.values()) | {"portfolio", OTHER}
# recorded dimensions whose value is a per-input digest, not a value to flatten (the inputs that differ are listed instead)
DIGEST_DIMENSIONS = frozenset({"period_data", "data_evidence"})
# leaves of the ``knowledge`` record already shown as the config key ``event_knowledge_bases``
KNOWLEDGE_CONFIG_LEAF = "knowledge.event_knowledge_bases"
TIER_FIELDS = ("tier", "providers", "exploratory_providers")
NOTE = ("Diferenças valor a valor, na classificação da comparabilidade; nenhum ranking, nota ou direção "
        "(melhor / pior) é calculado.")


class _Absent:
    def __repr__(self) -> str:
        return "ABSENT"


ABSENT = _Absent()


def _canon(v: Any) -> str:
    return json.dumps(v, sort_keys=True, separators=(",", ":"), default=str)


def _equal(values: list) -> bool:
    return len({_canon(v) for v in values if v is not ABSENT}) <= 1 and not (
        any(v is ABSENT for v in values) and any(v is not ABSENT for v in values))


def walk(values: list, path: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], list]]:
    """The leaves where ``values`` (one per item, ``ABSENT`` where the key does not exist) differ. Dicts present in every item that
    has the key are walked; anything else (scalars, lists, a dict against a non-dict) is a leaf compared by canonical JSON."""
    present = [v for v in values if v is not ABSENT]
    if present and all(isinstance(v, dict) for v in present):
        keys = sorted({k for v in present for k in v})
        out: list[tuple[tuple[str, ...], list]] = []
        for k in keys:
            out += walk([v[k] if isinstance(v, dict) and k in v else ABSENT for v in values], (*path, k))
        return out
    return [] if _equal(values) else [(path, values)]


def walk_present(values: list, missing: list[int], path: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], list]]:
    """``walk`` over the items that RECORDED the value only (``missing`` = indices that did not): a leaf is a difference only when
    the recording items disagree - an item that recorded nothing is never read as "the key is absent"; its slot is ``ABSENT``."""
    idx = [i for i in range(len(values)) if i not in missing]
    out = []
    for p, vals in walk([values[i] for i in idx], path):
        full: list = [ABSENT] * len(values)
        for i, v in zip(idx, vals, strict=True):
            full[i] = v
        out.append((p, full))
    return out


def _scalar_list(v: Any) -> bool:
    return isinstance(v, list) and all(x is None or isinstance(x, str | int | float | bool) for x in v)


def _list_diff(values: list) -> dict | None:
    """For leaves that are lists of scalars (assets, symbols...): what each item adds / removes against item 0."""
    ref = values[0]
    if not _scalar_list(ref) or not all(_scalar_list(v) for v in values[1:]):
        return None
    out = {}
    for i, v in enumerate(values[1:], 1):
        if _canon(v) == _canon(ref):
            continue
        added = [x for x in v if _canon(x) not in {_canon(r) for r in ref}]
        removed = [x for x in ref if _canon(x) not in {_canon(r) for r in v}]
        out[str(i)] = {"added": added, "removed": removed, "order_only": not added and not removed
                       and sorted(map(_canon, v)) == sorted(map(_canon, ref))}
    return out or None


def _entry(path: str, source: str, dim: dict | None, dimension: str | None, values: list, *, cls: str | None = None) -> dict:
    absent = [i for i, v in enumerate(values) if v is ABSENT]
    shown = [None if v is ABSENT else v for v in values]
    out = {"path": path, "source": source, "dimension": dimension,
           "class": (dim or {}).get("class") or cls, "effect": (dim or {}).get("effect") or "info",
           "status": "different", "values": shown, "absent_in": absent if source == "config" else [],
           "missing_items": [], "explained_by": list((dim or {}).get("explained_by") or [])}
    if source == "config":
        ld = _list_diff([None if v is ABSENT else v for v in values])
        if ld:
            out["list_diff"] = ld
    return out


def config_entries(configs: list[dict], dims: dict[str, dict]) -> list[dict]:
    """CONFIG entries: the leaves of the normalized configurations that differ, each in the dimension its top-level key feeds."""
    skip = NOT_COMPARED_KEYS
    keys = sorted({k for c in configs for k in c if k not in skip})
    out = []
    for key in keys:
        dimension = KEY_DIMENSION.get(key, OTHER) if key in COVERED_KEYS else OTHER
        dim = dims.get(dimension)
        for path, values in walk([c[key] if key in c else ABSENT for c in configs], (key,)):
            out.append(_entry(".".join(path), "config", dim, dimension, values))
    return out


def _not_recorded(path: str, dim: dict, missing: list[int], values: list, reason: str) -> dict:
    """A dimension some items did not record: what the others recorded stays in ``values`` (null for the items that did not)."""
    return {"path": path, "source": "recorded", "dimension": dim["key"], "class": dim["class"], "effect": dim["effect"],
            "status": "not_recorded", "values": [None if v is ABSENT else v for v in values], "absent_in": [],
            "missing_items": missing, "explained_by": [], "reason": reason}


def recorded_entries(dims: dict[str, dict], n: int, labels: list[str]) -> list[dict]:
    """RECORDED entries from the comparability dimensions that do not come from the configuration."""
    out = []
    for key, dim in dims.items():
        if key in CONFIG_DIMENSIONS or dim["status"] == "equal":
            continue
        missing = list(dim.get("missing") or [])
        who = ", ".join(labels[i] for i in missing)
        if dim["status"] == "unknown":
            out.append(_not_recorded(key, dim, missing, list(dim["values"]), f"não gravado por: {who}"))
            continue
        values = [ABSENT if i in missing else v for i, v in enumerate(dim["values"])]
        if key in DIGEST_DIMENSIONS:
            e = _entry(key, "recorded", dim, key, values)
            e["fields"] = list(dim.get("differing_fields") or [])
            e["missing_items"] = missing
            e["absent_in"] = []
            out.append(e)
            continue
        known = [v for v in values if v is not ABSENT]
        leaves = walk_present(values, missing, (key,)) if known and all(isinstance(v, dict) for v in known) else [((key,), values)]
        for path, vals in leaves:
            dotted = ".".join(path)
            if dotted.startswith(KNOWLEDGE_CONFIG_LEAF):
                continue
            e = _entry(dotted, "recorded", dim, key, vals)
            e["missing_items"] = missing
            e["absent_in"] = []
            out.append(e)
        if missing:
            out.append(_not_recorded(key, dim, missing, values, f"não gravado por: {who}"))
    return out


def tier_entries(tiers: list[dict | None], labels: list[str]) -> list[dict]:
    """DERIVED entries: the data tier of each item (informational, class data)."""
    n = len(tiers)
    missing = [i for i, t in enumerate(tiers) if not t]
    out = []
    if len(missing) == n:
        return out
    dim = {"key": "data_tier", "class": "data", "effect": "info"}
    for f in TIER_FIELDS:
        values = [ABSENT if not t else t.get(f) for t in tiers]
        for path, vals in walk_present(values, missing, ("data_tier", f)):
            e = _entry(".".join(path), "derived", dim, None, vals, cls="data")
            e["missing_items"] = missing
            e["absent_in"] = []
            out.append(e)
    if missing:
        out.append({**_not_recorded("data_tier", dim, missing, [None if not t else t.get("tier") for t in tiers],
                                    f"não gravado por: {', '.join(labels[i] for i in missing)}"),
                    "source": "derived", "dimension": None})
    return out


def config_diff(configs: list[dict], comparability: dict, tiers: list[dict | None], labels: list[str]) -> dict:
    """The diff of ``configs`` (normalized, one per item, the reference first) in the classification of ``comparability`` (the
    payload of ``comparison.comparability`` for the same items, same order). ``tiers``: per item ``{tier, providers,
    exploratory_providers}`` or None (not recorded)."""
    dims = {d["key"]: d for d in comparability["dimensions"]}
    n = len(configs)
    entries = [*config_entries(configs, dims), *recorded_entries(dims, n, labels), *tier_entries(tiers, labels)]
    entries.sort(key=lambda e: (CLASS_ORDER.index(e["class"]) if e["class"] in CLASS_ORDER else len(CLASS_ORDER),
                                SOURCE_ORDER.index(e["source"]), e["path"], e["status"]))
    by_class = {c: sum(1 for e in entries if e["class"] == c and e["status"] == "different") for c in CLASS_ORDER}
    return {"reference": 0, "equal": not any(e["status"] == "different" for e in entries), "entries": entries,
            "by_class": by_class, "note": NOTE}
