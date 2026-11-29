"""Point-in-time reading of imported asset attributes (rules_v10, B4 F0.3; policy in docs/B4.0_PHASE0_PIT_POLICY.md).

Three clocks, never mixed
-------------------------
* valid time - ``valid_from`` / ``valid_to``: the period the value describes (``valid_to`` inclusive, empty = until the next
  row). A value is never used on a bar before its ``valid_from``, or after its ``valid_to``.
* knowledge time - ``available_at``: the instant the value became public, with ``availability_status``:
  ``evidenced`` (instant + a reference to the document that proves it), ``declared`` (instant without a reference: a claim),
  ``unknown`` (nothing said). A date without a time means the END of that UTC day: the value is not assumed known at any
  close of that day that happens before it.
* system time - ``imported_at``: when this platform received the row, the one instant the platform proves by itself.

Rule of a decision at bar t (decided at the close of t, executed at T+1)
------------------------------------------------------------------------
``D(t)`` = the run's decision instant of the bar (``BacktestRunner._decision_instants``: the close instant; the EARLIEST close
of the label over the run's listings). A version is VISIBLE at t when its known-at instant <= D(t) and its valid_from <= the
date of t: known-at = ``available_at`` for an evidenced row, ``imported_at`` for any other row (nothing else is proved). For
each valid_from the highest visible version counts (a correction changes the past only from the instant it is known); the
value of t is that of the latest visible valid_from, or none after its valid_to (never an older row).

The strict reading above can never look ahead. What it can do is lose decisions: a current version that is not evidenced and
that a decision of the run would use, but that reached the platform more than one bar after that decision, is NOT point in time
(``not_pit_rows``; a decision = a selection bar of the run, warm-up excluded but for the selection carried into the period).
The run refuses it (``runner._attributes_pit``: DataQualityError, type ``attributes_not_pit``); with ``attributes_pit_override`` -
and on a reproduction or a snapshot replay - it goes on under an explicit assumption on exactly the versions listed (``assumed``):
a declared row from its ``available_at``, an unknown row from its ``valid_from`` (the reading of rules_v0..v9), always with the
warning ``attributes_not_pit``; every other row stays strict. An existing paper account always reads strictly (it trades new bars
only), with the warning. Prospective collection is not blocked: a row with no decision before its import, or received by the
close of the bar after the decision (collected the same evening, or the next morning), is simply read from ``imported_at``.

The type of a value belongs to its VERSION, never to the attribute: ``value_num`` present = a number, else ``value_text`` = text.
Panels hold each cell as its own row typed it (float, str or NaN), whatever other rows - future ones included - hold. A reader that
needs a number gets NaN for a text cell and a reader that needs a category gets NaN for a number (``numeric_cells``, ``text_cells``):
never a conversion, never a zero. The asset is then not eligible on that decision (reason ``incompatible_value``) unless the criterion
resolves without the value - a derived criterion from another input, a score with ``missing = available`` from its other factors - and
the row is named in the warning ``attribute_value_incompatible`` (``incompatible_rows``). The attributes the engine reads as numbers are refused
at the import when they are not (``DECLARED_NUMERIC``); a row that reached the ledger some other way is handled as above.

A stored ``value_num`` of inf, -inf or NaN (the import refuses them; the migration or an old writer may have left one) is not a value:
the row still counts as the row of its valid_from - not zero, and no older row takes its place - but its cell is NaN, so the attribute
has no value for that asset at those decisions and the others are not touched. ``frame_of`` holds it in the JSON-safe column
``value_nonfinite`` (text), never as a float; such a row costs no decision (``not_pit_rows`` ignores it) and is named in the warning
``attribute_value_nonfinite`` (``nonfinite_rows``) only when a decision of the run reads it.

``asset_class`` is read here like any attribute: the cadastre (``assets.asset_class``) has no history and classifies nothing under
rules_v10 (``runner._asset_class_known``). The same holds for the criterion ``country`` (rules_v10, ``country_pit``): it means the
LISTING country and reads only the ledger attribute ``listing_country`` (``CRITERION_ATTRIBUTE``), never the register's ``market``
(``runner._country_known``). The four country attributes (``COUNTRY_ATTRIBUTES``) are distinct facts - listing, issuer domicile,
country of risk, country of incorporation - none is ever read for, or inferred from, another; the other three are plain attributes.

What this does not cover: fundamentals of regulatory filings (``fundamentals.pit``: their own availability rule, untouched);
the ``evidence`` of a manual import is recorded, not checked against the document.
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, time

import numpy as np
import pandas as pd

AVAILABILITY_RULE = "available_at_v2"
EVIDENCED, DECLARED, UNKNOWN = "evidenced", "declared", "unknown"
SOURCE_KINDS = ("manual_import", "derived", "provider")     # + ``legacy_import``, written only by the migration
NOT_PIT_CODE = "attributes_not_pit"
INCOMPATIBLE_CODE = "attribute_value_incompatible"
INCOMPATIBLE_REASON = "incompatible_value"      # the exclusion reason of a selection
ASSET_CLASS_UNKNOWN_CODE = "asset_class_unknown"
NONFINITE_CODE = "attribute_value_nonfinite"
PRICE_NONFINITE_CODE = "price_bar_nonfinite"    # data.invalid_values.clean_bars: invalid stored values of a bar
SERIES_INVALID_CODE = "series_observation_invalid"     # data.invalid_values.ObservationGuard: risk-free, FX, benchmark, risk factor
SCORE_OVERFLOW_CODE = "score_value_overflow"    # factors.scoring: a value whose magnitude overflows the z-score, missing
RESULT_NONFINITE_CODE = "result_value_nonfinite"    # runner: a non-finite number in a result block, null with its path
COUNTRY_UNKNOWN_CODE = "country_unknown"         # runner: decisions where no listing_country row is valid and known (rules_v10)
PIT_WARNING_CODES = frozenset({NOT_PIT_CODE, INCOMPATIBLE_CODE, ASSET_CLASS_UNKNOWN_CODE, NONFINITE_CODE, PRICE_NONFINITE_CODE,
                               SERIES_INVALID_CODE, SCORE_OVERFLOW_CODE, RESULT_NONFINITE_CODE,
                               COUNTRY_UNKNOWN_CODE})        # kept by every derived study
# four distinct country facts (B4.0.3), each an ISO 3166-1 alpha-2 text (``core.countries``, checked at the import); never equivalent,
# never inferred from one another, never from the venue or the register
COUNTRY_ATTRIBUTES = ("listing_country", "domicile_country", "risk_country", "incorporation_country")
# rules_v10: the ledger attribute a register-named criterion reads (``country`` = the listing country, nothing else)
CRITERION_ATTRIBUTE = {"country": "listing_country"}
VALUE_TYPES = ("numeric", "text")               # optional CSV column ``value_type``: the type a row declares
DECISION_RULE = ("known at the bar's decision instant: the close of t (the earliest close of the label over the run's "
                 "listings); the decision is executed at T+1")
VERSION_COLUMNS = ["attribute", "valid_from", "valid_to", "version", "value_num", "value_text", "value_nonfinite", "available_at",
                   "availability_status", "availability_evidence", "source", "source_kind", "file_sha256", "note",
                   "imported_at"]

# imported attributes each derived criterion reads (universe.engine.Panels): the status of a criterion is that of its inputs
DERIVED_INPUTS = {"market_cap": {"market_cap", "shares_outstanding"},
                  "book_to_market": {"book_equity", "market_cap", "shares_outstanding"},
                  "roe": {"roe", "net_income", "book_equity"}}
# attributes whose type is declared by the platform: the engine reads them as numbers (the import refuses anything else)
DECLARED_NUMERIC = frozenset().union(*DERIVED_INPUTS.values())


def attribute_inputs(criteria: set[str], price_criteria: set[str]) -> set[str]:
    """The imported attributes a universe's criteria read; ``asset_class`` only when asked (a history of its own); ``country`` reads
    ``listing_country`` (``CRITERION_ATTRIBUTE``)."""
    out: set[str] = set()
    for c in criteria:
        if c in DERIVED_INPUTS:
            out |= DERIVED_INPUTS[c]
        elif c in CRITERION_ATTRIBUTE:
            out.add(CRITERION_ATTRIBUTE[c])
        elif c == "asset_class" or c not in price_criteria:
            out.add(c)
    return out


def criterion_attributes(names: set[str]) -> set[str]:
    """``names`` (criteria or attributes) with each register-named criterion replaced by the ledger attribute it reads."""
    return {CRITERION_ATTRIBUTE.get(n, n) for n in names}


def parse_available_at(text: str) -> datetime:
    """ISO date (the END of that UTC day: conservative) or ISO date-time WITH offset (a naive time is ambiguous)."""
    try:
        return datetime.combine(date.fromisoformat(text), time(23, 59, 59, 999999), tzinfo=UTC)
    except ValueError:
        pass
    try:
        ts = datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(f"'{text}' is neither an ISO date nor an ISO date-time") from None
    if ts.tzinfo is None:
        raise ValueError(f"'{text}' has no UTC offset (a time without one is ambiguous)")
    return ts.astimezone(UTC)


def availability_status(available_at: datetime | None, evidence: str | None) -> str:
    return UNKNOWN if available_at is None else EVIDENCED if evidence else DECLARED


def _iso(t: datetime | None) -> str:
    return t.astimezone(UTC).isoformat() if t is not None else ""


def _nonfinite_text(num: float | None, text: str | None) -> str:
    """'inf', '-inf' or 'nan' for a stored ``value_num`` that is not a number, else ''. NaN beside a text is the empty number of a
    text row (an old writer), not an invalid value."""
    if num is None or math.isfinite(num) or (math.isnan(num) and text):
        return ""
    return str(float(num))


def frame_of(rows: list) -> pd.DataFrame:
    """The stored versions as a frame of JSON-safe columns (the snapshot item ``attribute_versions:<listing>``)."""
    return pd.DataFrame({"attribute": [r.attribute for r in rows],
                         "valid_from": [r.valid_from.isoformat() for r in rows],
                         "valid_to": [r.valid_to.isoformat() if r.valid_to else "" for r in rows],
                         "version": pd.array([r.version for r in rows], dtype="int64"),
                         "value_num": pd.array([r.value_num if r.value_num is not None and math.isfinite(r.value_num) else None
                                                for r in rows], dtype="Float64"),
                         "value_text": [r.value_text or "" for r in rows],
                         "value_nonfinite": [_nonfinite_text(r.value_num, r.value_text) for r in rows],
                         "available_at": [_iso(r.available_at) for r in rows],
                         "availability_status": [r.availability_status for r in rows],
                         "availability_evidence": [r.availability_evidence or "" for r in rows],
                         "source": [r.source for r in rows], "source_kind": [r.source_kind for r in rows],
                         "file_sha256": [r.file_sha256 or "" for r in rows], "note": [r.note or "" for r in rows],
                         "imported_at": [_iso(r.imported_at) for r in rows]},
                        columns=VERSION_COLUMNS)


def _days(values) -> np.ndarray:
    """ISO dates ('' = none) as datetime64[D] (NaT for none)."""
    return np.array([np.datetime64(v, "D") if v else np.datetime64("NaT", "D") for v in values], dtype="datetime64[D]")


def _ns(values) -> np.ndarray:
    """ISO instants or dates as UTC nanoseconds."""
    return np.array([pd.Timestamp(v).tz_localize("UTC").value if pd.Timestamp(v).tz is None else pd.Timestamp(v).value
                     for v in values], dtype="int64")


def _known_at(d: pd.DataFrame, assumed: set[tuple[str, int]] | None = None) -> np.ndarray:
    """Instant (ns) from which each version is visible (module notes). ``assumed``: the (valid_from, version) read under the
    assumption of an override: a declared row from its claim, an unknown row from its valid_from (rules_v0..v9). Only those."""
    status = d["availability_status"].to_numpy(dtype=object)
    imported = _ns(d["imported_at"])
    available = np.array([_ns([a])[0] if a else i for a, i in zip(d["available_at"], imported, strict=True)], dtype="int64")
    known = np.where(status == EVIDENCED, available, imported)
    if assumed:
        hit = np.array([(v, int(k)) in assumed for v, k in zip(d["valid_from"], d["version"], strict=True)], dtype=bool)
        stated = np.where(status == UNKNOWN, np.minimum(_ns(d["valid_from"]), imported), available)
        known = np.where(hit, stated, known)
    return known


def _chosen(d: pd.DataFrame, known: np.ndarray, days: np.ndarray, decisions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(row used on each bar, usable?) with ``d`` ordered by (valid_from, version): rows x bars, so the LAST visible row is the
    latest valid_from at its highest visible version."""
    since, until = _days(d["valid_from"]), _days(d["valid_to"])
    visible = (known[:, None] <= decisions[None, :]) & (since[:, None] <= days[None, :])
    chosen = len(d) - 1 - visible[::-1].argmax(axis=0)
    ended = ~np.isnat(until[chosen]) & (days > until[chosen])
    return chosen, visible.any(axis=0) & ~ended


def _row_values(d: pd.DataFrame) -> np.ndarray:
    """The value of each ROW, as that row typed it: a float, a str, or NaN (a row holding neither, or a non-finite number)."""
    out = np.empty(len(d), dtype=object)
    for i, (num, text, bad) in enumerate(zip(d["value_num"], d["value_text"], d["value_nonfinite"], strict=True)):
        out[i] = np.nan if bad else float(num) if pd.notna(num) else (text or np.nan)
    return out


def _column(d: pd.DataFrame, days: np.ndarray, decisions: np.ndarray, assumed: set[tuple[str, int]] | None = None) -> np.ndarray:
    """The value known on each bar of one attribute of one listing (object: each cell typed by the row it came from). Which type a
    cell has depends only on the row visible at that bar, never on another row of the attribute."""
    d = d.sort_values(["valid_from", "version"]).reset_index(drop=True)
    chosen, usable = _chosen(d, _known_at(d, assumed), days, decisions)
    out = np.full(len(days), np.nan, dtype=object)
    out[usable] = _row_values(d)[chosen[usable]]
    return out


_only_numbers = np.frompyfunc(lambda v: v if isinstance(v, float) else np.nan, 1, 1)
_only_text = np.frompyfunc(lambda v: v if isinstance(v, str) and v else np.nan, 1, 1)
_is_text = np.frompyfunc(lambda v: isinstance(v, str) and bool(v), 1, 1)
_is_number = np.frompyfunc(lambda v: isinstance(v, float) and not math.isnan(v), 1, 1)


def numeric_cells(panel: pd.DataFrame) -> pd.DataFrame:
    """T x N float: the numbers of a typed panel; NaN elsewhere. A text cell is not converted, whatever it looks like."""
    return pd.DataFrame(_only_numbers(panel.to_numpy(dtype=object)).astype(float), index=panel.index, columns=panel.columns)


def text_cells(panel: pd.DataFrame) -> pd.DataFrame:
    """T x N object: the text of a typed panel; NaN elsewhere. A number is not turned into a label."""
    return pd.DataFrame(_only_text(panel.to_numpy(dtype=object)), index=panel.index, columns=panel.columns, dtype=object)


def is_text(panel: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(_is_text(panel.to_numpy(dtype=object)).astype(bool), index=panel.index, columns=panel.columns)


def is_number(panel: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(_is_number(panel.to_numpy(dtype=object)).astype(bool), index=panel.index, columns=panel.columns)


def _clock(index: pd.DatetimeIndex, decisions: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    return (np.array([t.date() for t in index], dtype="datetime64[D]"),
            pd.DatetimeIndex(decisions).tz_convert("UTC").as_unit("ns").asi8)


def pit_panels(rows: dict[str, pd.DataFrame], index: pd.DatetimeIndex, decisions: pd.DatetimeIndex, symbols: list[str],
               names: set[str], assumed: dict[str, list[dict]] | None = None) -> dict[str, pd.DataFrame]:
    """{attribute: T x N, object} of the values known at each bar's decision instant, each cell typed by its row (the same shape as
    ``universe.engine.attribute_panels``, the reading of rules_v0..v9, but never a dtype chosen over a whole column: that would
    let a future row reach an earlier decision). ``assumed``: the listing of ``not_pit_rows`` the run reads under an override
    (nothing else is assumed)."""
    days, at = _clock(index, decisions)
    out = {}
    for name in sorted(names):
        cols = {}
        for s, df in rows.items():
            d = df[df["attribute"] == name]
            if d.empty:
                continue
            keys = {(e["date"], e["version"]) for e in (assumed or {}).get(s, []) if e["attribute"] == name}
            cols[s] = _column(d, days, at, keys)
        if cols:
            out[name] = pd.DataFrame(cols, index=index, dtype=object).reindex(columns=symbols).astype(object)
    return out


def incompatible_rows(rows: dict[str, pd.DataFrame], index: pd.DatetimeIndex, decisions: pd.DatetimeIndex, numeric: set[str],
                      text: set[str], decide_on: np.ndarray | None = None,
                      assumed: dict[str, list[dict]] | None = None) -> dict[str, list[dict]]:
    """{symbol: [{attribute, version, valid_from, value, source, first_decision}]}: the rows a decision of the run would read whose
    type is not the one its criterion needs (``numeric`` / ``text``: attribute names, ``universe.engine.attribute_usage``). The other
    rows of the attribute and the other listings are not affected. Only rows known at such a decision: a later row is not listed."""
    days, at = _clock(index, decisions)
    mask = np.ones(len(days), dtype=bool) if decide_on is None else np.asarray(decide_on, dtype=bool)
    out: dict[str, list[dict]] = {}
    for s, df in sorted(rows.items()):
        for name in sorted((numeric | text) & set(df["attribute"])):
            d = df[df["attribute"] == name].sort_values(["valid_from", "version"]).reset_index(drop=True)
            keys = {(e["date"], e["version"]) for e in (assumed or {}).get(s, []) if e["attribute"] == name}
            chosen, usable = _chosen(d, _known_at(d, keys), days, at)
            values = _row_values(d)
            for i in np.unique(chosen[usable & mask]):
                v = values[i]
                if (isinstance(v, str) and name in numeric) or (isinstance(v, float) and v == v and name in text):
                    bar = int(np.flatnonzero((chosen == i) & usable & mask)[0])
                    r = d.iloc[int(i)]
                    out.setdefault(s, []).append({"attribute": name, "version": int(r["version"]), "valid_from": r["valid_from"],
                                                  "value": v, "source": r["source"], "source_kind": r["source_kind"],
                                                  "needed": "numeric" if name in numeric else "text",
                                                  "first_decision": str(days[bar])})
    return out


def nonfinite_rows(rows: dict[str, pd.DataFrame], index: pd.DatetimeIndex, decisions: pd.DatetimeIndex, names: set[str],
                   decide_on: np.ndarray | None = None, assumed: dict[str, list[dict]] | None = None) -> dict[str, list[dict]]:
    """{symbol: [{attribute, version, valid_from, value, source, source_kind, first_decision}]}: the rows with a non-finite number
    that a decision of the run reads; ``value`` is text, JSON-safe. A row known only after those decisions, or superseded by then, is
    not listed: it had no effect."""
    days, at = _clock(index, decisions)
    mask = np.ones(len(days), dtype=bool) if decide_on is None else np.asarray(decide_on, dtype=bool)
    out: dict[str, list[dict]] = {}
    for s, df in sorted(rows.items()):
        for name in sorted(names & set(df["attribute"])):
            d = df[df["attribute"] == name].sort_values(["valid_from", "version"]).reset_index(drop=True)
            keys = {(e["date"], e["version"]) for e in (assumed or {}).get(s, []) if e["attribute"] == name}
            chosen, usable = _chosen(d, _known_at(d, keys), days, at)
            for i in np.unique(chosen[usable & mask]):
                r = d.iloc[int(i)]
                if r["value_nonfinite"]:
                    bar = int(np.flatnonzero((chosen == i) & usable & mask)[0])
                    out.setdefault(s, []).append({"attribute": name, "version": int(r["version"]), "valid_from": r["valid_from"],
                                                  "value": r["value_nonfinite"], "source": r["source"],
                                                  "source_kind": r["source_kind"], "first_decision": str(days[bar])})
    return out


def first_known(df: pd.DataFrame, name: str, assumed: list[dict] | None = None) -> int | None:
    """The instant (ns) the first row of an attribute of one listing became visible; None without rows."""
    d = df[df["attribute"] == name]
    if d.empty:
        return None
    keys = {(e["date"], e["version"]) for e in assumed or [] if e["attribute"] == name}
    return int(_known_at(d, keys).min())


def _lost_decisions(d: pd.DataFrame, days: np.ndarray, at: np.ndarray, decide_on: np.ndarray) -> list[tuple[int, int]]:
    """[(row, bar of its first lost decision)] of one attribute of one listing, ``d`` ordered by (valid_from, version): the current
    versions without evidence that a decision would use if they were known as stated, and that reached the platform after the
    close of the bar AFTER that decision. The last bar of a run has no bar after it: nothing it decides is executed. A row with a
    non-finite number holds no value a decision could use: it costs none."""
    last = d.groupby("valid_from", sort=False)["version"].transform("max") == d["version"]
    candidates = [i for i in np.flatnonzero(last.to_numpy())
                  if d["availability_status"].iloc[i] != EVIDENCED and not d["value_nonfinite"].iloc[i]]
    if not candidates:
        return []
    stated = {(d["valid_from"].iloc[i], int(d["version"].iloc[i])) for i in candidates}
    chosen, usable = _chosen(d, _known_at(d, stated), days, at)
    imported = _ns(d["imported_at"])
    deadline = np.r_[at[1:], np.iinfo("int64").max]     # the close of the bar after each decision
    out = []
    for i in candidates:
        hit = np.flatnonzero((chosen == i) & usable & decide_on & (deadline < imported[i]))
        if len(hit):
            out.append((int(i), int(hit[0])))
    return out


def not_pit_rows(rows: dict[str, pd.DataFrame], index: pd.DatetimeIndex, decisions: pd.DatetimeIndex, names: set[str],
                 decide_on: np.ndarray | None = None) -> dict[str, list[dict]]:
    """{symbol: [{type, date, detail, ...}]} (the ``DataQualityError`` shape): what the strict reading would lose (``_lost_decisions``).
    ``decide_on``: bool per bar, the bars whose decisions count (``universe.engine.effective_selection_bars``; None = every bar).
    Not listed: a row with no decision before its import (proved known by ``imported_at``), a row valid only after the run, a
    version superseded by an evidenced one."""
    days, at = _clock(index, decisions)
    mask = np.ones(len(days), dtype=bool) if decide_on is None else np.asarray(decide_on, dtype=bool)
    out: dict[str, list[dict]] = {}
    for s, df in sorted(rows.items()):
        for name in sorted(names & set(df["attribute"])):
            d = df[df["attribute"] == name].sort_values(["valid_from", "version"]).reset_index(drop=True)
            for i, bar in _lost_decisions(d, days, at, mask):
                r = d.iloc[i]
                out.setdefault(s, []).append({
                    "type": NOT_PIT_CODE, "date": r["valid_from"], "attribute": name, "version": int(r["version"]),
                    "availability_status": r["availability_status"], "source_kind": r["source_kind"],
                    "imported_at": r["imported_at"], "first_decision": str(days[bar]),
                    "detail": (f"{name} valid from {r['valid_from']}: "
                               + (f"available_at {r['available_at']} has no evidence reference" if r["available_at"]
                                  else "no available_at")
                               + f"; first imported here at {r['imported_at']}, after the decision of {days[bar]}")})
    return out


def pit_record(rows: dict[str, pd.DataFrame], names: set[str], not_pit: dict[str, list[dict]],
               incompatible: dict[str, list[dict]] | None = None, nonfinite: dict[str, list[dict]] | None = None) -> dict:
    """What the run read and how it is classified: goes into the snapshot (hashed, derived from the frames) and into
    ``data_snapshot.universe`` / the factor study's result. ``point_in_time``: no row is listed in ``not_pit``. It says nothing of how those
    rows were read: ``assumed_known`` (``runner._attributes_pit``) says that (a paper account lists them and still reads them strictly)."""
    attrs: dict[str, dict] = {}
    for df in rows.values():
        d = df[df["attribute"].isin(names)]
        for name, g in d.groupby("attribute", sort=True):
            cur = g.sort_values("version").groupby("valid_from", sort=True).tail(1)
            a = attrs.setdefault(str(name), {"listings": 0, "rows": 0, "versions": 0, EVIDENCED: 0, DECLARED: 0, UNKNOWN: 0,
                                             "source_kinds": set()})
            a["listings"] += 1
            a["rows"] += len(cur)
            a["versions"] += len(g)
            a["source_kinds"] |= set(cur["source_kind"])
            for status, n in cur["availability_status"].value_counts().items():
                a[str(status)] += int(n)
    for a in attrs.values():
        a["source_kinds"] = sorted(a["source_kinds"])
    return {"rule": AVAILABILITY_RULE, "decision": DECISION_RULE, "criteria_attributes": sorted(names),
            "attributes": dict(sorted(attrs.items())), "point_in_time": not not_pit,
            "not_pit": {s: [{k: e[k] for k in ("attribute", "date", "version", "availability_status", "source_kind")}
                            for e in errs] for s, errs in sorted(not_pit.items())},
            **({"incompatible": dict(sorted(incompatible.items()))} if incompatible else {}),
            **({"nonfinite": dict(sorted(nonfinite.items()))} if nonfinite else {}),
            "evidence_note": "an evidence reference is recorded as imported; the platform does not check it against the "
                             "document"}


def summary_status(evidenced: int, other: int) -> str:
    """Status of an attribute as a whole, as the API lists it (the UI warns on anything but ``pit``)."""
    return "pit" if evidenced and not other else "partial" if evidenced else "not_pit"
