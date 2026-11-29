"""Warnings of a study made of runs (B4.0.2): where a point-in-time condition (``PIT_WARNING_CODES``) is kept and said.

One list decides what a cell of a study carries from its run: ``data_tier.DATA_WARNING_CODES`` (``PIT_WARNING_CODES`` are part of it
by construction); walk-forward folds and experiment wrappers use ``pit_warnings`` for the same four codes. Nothing else here
filters.

A study warning keeps the code, level, message and ``rows`` of the run's own warning and gains ``context``::

    {"study": "sensitivity" | "walk_forward" | "backtest" | "monte_carlo",
     "count": n,                       # places it occurred (identical warnings of many cells are ONE entry)
     "where": [{"cell": {...}} | {"fold": k, "phase": "train" | "test" | "static", "start": d, "end": d, ...}, ...],
     ...}                              # + study-level keys (``window``)

Identical means the same level, code, message and ``rows``; the places are listed in the study's own order (cell order of the
grid, fold order and phase order), never in completion order, so a serial and a parallel study give the same list. A warning
that is not a PIT warning is merged as before (first occurrence, no context): the data tier carries the rest.

The context lives in the study's ``warnings`` and in ``results.display`` of an experiment, never in the compared record of a
reproduction, and only PIT codes (emitted under rules_v10) get one: the records of rules_v0..v9 are untouched.
"""

from __future__ import annotations

import json
from collections.abc import Iterable

from lmf_quant.data.attribute_pit import PIT_WARNING_CODES
from lmf_quant.data.data_tier import DATA_WARNING_CODES


def pit_warnings(warnings: Iterable[dict] | None) -> list[dict]:
    """The point-in-time warnings among ``warnings``, in order."""
    return [w for w in warnings or [] if w.get("code") in PIT_WARNING_CODES]


def cell_warnings(warnings: Iterable[dict] | None) -> list[dict]:
    """What a cell of a study keeps of its run's warnings: the data-source warnings (``DATA_WARNING_CODES``)."""
    return [w for w in warnings or [] if w.get("code") in DATA_WARNING_CODES]


def empty_universe(warnings: Iterable[dict] | None) -> list[dict]:
    """rules_v10: the warning that says why a cell had nothing to hold; the cause a study reports (``universe_empty``)."""
    return [w for w in warnings or [] if w.get("code") == "universe_empty"]


def study_cell_warnings(warnings: Iterable[dict] | None) -> list[dict]:
    """What a cell that failed keeps of what its run had gathered: as a cell that finished, and why it had nothing to hold."""
    return cell_warnings(warnings) + empty_universe(warnings)


def tagged(warnings: Iterable[dict] | None, **where) -> list[tuple[dict, list[dict]]]:
    """Each warning with the places it occurred: ``where`` for a run's own warning; the places a lower study recorded, each
    extended with ``where`` (a fold's sensitivity, walk-forward on top of it)."""
    out = []
    for w in warnings or []:
        places = (w.get("context") or {}).get("where") or [{}]
        out.append((w, [{**where, **p} for p in places]))
    return out


def _key(w: dict) -> tuple:
    return (w.get("level"), w.get("code"), w.get("message"), json.dumps(w.get("rows"), sort_keys=True, default=str))


def merge_study_warnings(items: Iterable[tuple[dict, list[dict]]], study: str, **context) -> list[dict]:
    """Warnings of the runs of a study, in first-seen order. A PIT warning is merged by level, code, message and rows into one
    entry whose ``context`` counts and lists every place; any other warning by level, code and message, first one kept."""
    out: list[dict] = []
    pit: dict[tuple, tuple[dict, list[dict]]] = {}
    seen: set[tuple] = set()
    for w, places in items:
        if w.get("code") in PIT_WARNING_CODES:
            key = _key(w)
            if key not in pit:
                entry = ({k: v for k, v in w.items() if k != "context"}, [])
                pit[key] = entry
                out.append(entry[0])
            pit[key][1].extend(places)
        else:
            key = _key({**w, "rows": None})
            if key not in seen:
                seen.add(key)
                out.append(w)
    for base, places in pit.values():
        base["context"] = {"study": study, "count": len(places), "where": places, **context}
    return out


def in_study(warnings: Iterable[dict] | None, study: str, **where) -> list[dict]:
    """PIT warnings of ONE run (a backtest-based experiment, a factor study) with their context."""
    return merge_study_warnings(tagged(pit_warnings(warnings), **where), study)
