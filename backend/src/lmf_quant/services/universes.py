"""Universe data: point-in-time attributes, membership sets and bulk registration of B3
instruments from COTAHIST (application service, callable without HTTP).

Imports are all-or-nothing: an unknown symbol or an invalid row rejects the whole file, so a
set is never half-loaded. Nothing is inferred: values, dates and sources come from the file.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import re
from datetime import UTC, date, datetime

import pandas as pd
from sqlalchemy import delete, func, insert, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from lmf_quant.core.countries import is_iso_country
from lmf_quant.core.enums import AssetClass, InstrumentType
from lmf_quant.core.errors import AmbiguousSymbolError, DataUnavailableError, ValidationError
from lmf_quant.core.import_text import no_bidi, no_controls, no_format_chars
from lmf_quant.core.numbers import NONFINITE, NumberFormatError, is_ambiguous_thousands, looks_numeric, parse_number
from lmf_quant.data import attribute_pit as ap
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import Asset, AssetAttribute, AssetAttributeVersion, AssetSource, UniverseMembership

ATTRIBUTE_COLUMNS = ("symbol", "attribute", "valid_from", "value")
MEMBERSHIP_COLUMNS = ("symbol", "start_date", "end_date")
# asset_class is importable (B3.2.1): a point-in-time classification history read by the universe criterion;
# exchange / currency are structural to a listing (a new venue / currency is a new listing); country is the criterion, which reads the
# attribute listing_country under rules_v10 (B4.0.3; ``attribute_pit.COUNTRY_ATTRIBUTES``: four distinct country facts, ISO codes)
RESERVED = {"price", "adv", "presence", "history", "volatility", "momentum", "exchange", "currency", "country"}

# Column sizes of asset_attributes / asset_attribute_versions / universe_memberships (database.models): a longer cell is refused
# with its row and column, never cut and never left to the database to reject
LIMITS = {"symbol": 50, "attribute": 40, "value": 200, "source": 200, "availability_evidence": 500, "note": 500,
          "source_kind": 20, "set_code": 40}
MAX_ROWS = 200_000                      # rows of one file (the byte limit alone admits millions of one-character rows)
# dates the engine can hold as timestamps (pandas ns: 1677-2262); an open end is an EMPTY end_date / valid_to, not 9999-12-31
DATE_MIN, DATE_MAX = date(1800, 1, 1), date(2200, 12, 31)
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
LINE = "\x00line"                       # hidden column: the file line a record starts on


def _clip(v: str, n: int = 40) -> str:
    return repr(v if len(v) <= n else v[:n] + "...")


def _where(r, column: str) -> str:
    return f"Row {r[LINE]}, column '{column}'"


_no_controls = no_controls


def _check_default_source(source: str | None) -> str | None:
    if source is None or source.strip() == "":
        return None
    source = source.strip()
    _no_controls(source, "Parameter 'source'")
    no_format_chars(source, "Parameter 'source'", single_line=True)
    if len(source) > LIMITS["source"]:
        raise ValidationError(f"Parameter 'source': {len(source)} characters; at most {LIMITS['source']} are stored.")
    return source


def _read_csv(content: bytes, required: tuple[str, ...]) -> pd.DataFrame:
    """The file as a frame of stripped strings (one row per record; ``LINE`` = the line it starts on). Everything that is
    structurally wrong - not UTF-8, a control character, an empty file, a repeated or missing column, a ragged record, too many
    rows - is a ValidationError (422) before anything else runs."""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValidationError(f"The file is not UTF-8 text (byte {exc.start} is not valid UTF-8); save it as CSV UTF-8.") from None
    _no_controls(text, "The file")
    rows, lines = [], []
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        header = None
        last = 0
        for rec in reader:
            start, last = last + 1, reader.line_num
            if not any(c.strip() for c in rec):
                continue                                         # blank line
            if header is None:
                header = [c.strip().lower() for c in rec]
                continue
            if len(rows) >= MAX_ROWS:
                raise ValidationError(f"Row {start}: the file has more than {MAX_ROWS} rows, the limit of one import; split it into files of at "
                                      f"most {MAX_ROWS} rows (nothing was imported).")
            if len(rec) != len(header):
                raise ValidationError(f"Row {start}: {len(rec)} field(s) but the header has {len(header)} "
                                      "(a value with a comma or a line break must be in double quotes).")
            rows.append([c.strip() for c in rec])
            lines.append(start)
    except csv.Error as exc:
        raise ValidationError(f"Could not read the CSV near line {reader.line_num}: {exc} (check the double quotes).") from None
    if header is None:
        raise ValidationError("CSV is empty (no header line).")
    named = [h for h in header if h]
    dup = sorted({h for h in named if named.count(h) > 1})
    if dup:
        raise ValidationError(f"CSV has repeated column(s) {dup}; each column may appear once.")
    missing = [c for c in required if c not in header]
    if missing:
        raise ValidationError(f"CSV is missing column(s) {missing}; expected {list(required)} (+ optional 'source').")
    if not rows:
        raise ValidationError("CSV has no rows.")
    cols = [h or f"\x00col{k}" for k, h in enumerate(header)]
    df = pd.DataFrame(rows, columns=cols, dtype=str)
    df[LINE] = lines
    return df


def _check_limits(df: pd.DataFrame, columns: tuple[str, ...]) -> None:
    """The size of every cell of ``columns`` against the database column, BEFORE any lookup or write."""
    for col in columns:
        if col not in df.columns:
            continue
        limit = LIMITS[col if col in LIMITS else "value"]
        too_long = df[col].str.len() > limit
        if too_long.any():
            r = df[too_long].iloc[0]
            raise ValidationError(f"{_where(r, col)}: {len(r[col])} characters, at most {limit} are stored "
                                  f"({int(too_long.sum())} row(s) too long; nothing was imported).")


IDENTIFIER_COLUMNS = ("symbol", "attribute", "source", "source_kind", "value_type")     # one line, no format characters
FREE_TEXT_COLUMNS = ("value", "note", "availability_evidence")                         # bidi controls refused only


def _check_chars(df: pd.DataFrame) -> None:
    """Invisible characters (core.import_text): none in an identifier (symbol, attribute, source ...), no bidi control in free
    text. The value of a text attribute may keep the zero-width joiner of an emoji sequence or of a Persian word."""
    for col in IDENTIFIER_COLUMNS:
        if col in df.columns:
            for line, v in zip(df[LINE], df[col], strict=True):
                if v:
                    no_format_chars(v, f"Row {line}, column '{col}'", single_line=True)
    for col in FREE_TEXT_COLUMNS:
        if col in df.columns:
            for line, v in zip(df[LINE], df[col], strict=True):
                if v:
                    no_bidi(v, f"Row {line}, column '{col}'")


def _assets(session: Session, keys: list[tuple[str, date, date]]) -> dict[tuple[str, date, date], Asset]:
    """Listing of each (symbol, start, end) of a file - HISTORICAL resolution (B3.2.1): the listing that
    carried the symbol in that period (an attribute row on its valid_from, a membership row over its
    span), never today's carrier of a re-used ticker. The row's period must lie ENTIRELY inside one validity of
    ONE carrier: a span that starts before the carrier took the ticker or ends after it gave it up (e.g. an open
    membership that would run into another listing's period) is rejected, never cut or reassigned. An unknown
    validity start (no valid_from / listed_at) is not a bound (UNBOUNDED, as in the resolution). Any symbol not
    carried then (or never registered), ambiguous, or not contained rejects the whole file. Attribute rows are a
    single date, so containment is the as_of match itself."""
    out, problems = {}, []
    # one carrier over the whole span of a symbol's rows answers for each of them (a span with two carriers raises, and any
    # doubt falls to the row-by-row check below): thousands of dates need no resolution each
    by_symbol: dict[str, list] = {}
    for key in set(keys):
        by_symbol.setdefault(key[0], []).append(key)
    for sym, group in by_symbol.items():
        if len(group) < 2:
            continue
        lo, hi = min(k[1] for k in group), max(k[2] for k in group)
        try:
            asset, _, how = repo.resolve_symbol_explained(session, sym, period=(lo, hi))
        except (DataUnavailableError, ValidationError):
            continue
        if any(c["listing_id"] == asset.id and c["in_period"] and (c["valid_from"] is None or c["valid_from"] <= lo)
               and (c["valid_to"] is None or c["valid_to"] >= hi) for c in how["candidates"]):
            out.update(dict.fromkeys(group, asset))
    for key in sorted(set(keys) - set(out)):
        sym, start, end = key
        try:
            asset, _, how = repo.resolve_symbol_explained(session, sym, period=(start, end))
        except (DataUnavailableError, ValidationError) as exc:     # ambiguous / not registered incl.
            problems.append(f"{sym}: {exc}")
            continue
        mine = [c for c in how["candidates"] if c["listing_id"] == asset.id and c["in_period"]]
        if not any((c["valid_from"] is None or c["valid_from"] <= start)
                   and (c["valid_to"] is None or c["valid_to"] >= end) for c in mine):
            carriers = "; ".join(f"listing {c['listing_id']} {c['symbol']}:{c['venue'] or '?'} "
                                 f"[{c['valid_from'] or 'start unknown'}, {c['valid_to'] or 'open'}]"
                                 for c in how["candidates"])
            problems.append(f"{sym}: row period [{start}, {end}] is not inside the validity of one carrier of the "
                            f"symbol (carriers: {carriers}); split the row at the hand-over")
            continue
        out[key] = asset
    if problems:
        raise ValidationError(f"{len(problems)} row symbol(s) do not name one registered listing in their period "
                              f"(nothing was imported): {'; '.join(problems[:5])}{' ...' if len(problems) > 5 else ''}")
    return out


def _date(r, column: str, optional: bool = False) -> date | None:
    v = r.get(column) or ""
    if not v and optional:
        return None
    if not _ISO_DATE.fullmatch(v):
        raise ValidationError(f"{_where(r, column)}: {_clip(v)} is not an ISO date (YYYY-MM-DD).")
    try:
        d = date.fromisoformat(v)
    except ValueError:
        raise ValidationError(f"{_where(r, column)}: {_clip(v)} is not a calendar date.") from None
    if not DATE_MIN <= d <= DATE_MAX:
        raise ValidationError(f"{_where(r, column)}: {v} is outside {DATE_MIN}..{DATE_MAX}"
                              + ("; leave it empty for an open end, not a far date." if optional else "."))
    return d


def _typed_value(r, name: str) -> tuple[float | None, str | None]:
    """(value_num, value_text) of one row; the type is the row's own. The number grammar is ``core.numbers`` (ASCII, a dot,
    finite, no underflow to zero); a value that is not of the type its attribute declares (``attribute_pit.DECLARED_NUMERIC``,
    or the optional column ``value_type``) rejects the file: nothing is converted or written.

    * ``value_type=text``: the text as written, whatever it looks like (``nan``, ``1_000``, ``007``) - except for a numeric attribute;
    * ``value_type=numeric`` or a numeric attribute: must be a number of the grammar (``1.000`` is 1.0 only when declared);
    * neither: a number of the grammar is a number, except the pt-BR thousands form (``1.000``) which is ambiguous; a
      number-like text outside the grammar (``1_000``, ``1,5``, ``nan``) is refused rather than guessed; anything else is text."""
    raw = r["value"]
    declared = (r.get("value_type") or "").lower()
    if declared and declared not in ap.VALUE_TYPES:
        raise ValidationError(f"{_where(r, 'value_type')}: value_type {_clip(declared)} is not one of {list(ap.VALUE_TYPES)}.")
    where = _where(r, "value")
    if raw == "":
        raise ValidationError(f"{where}: empty value.")
    numeric_attribute = name in ap.DECLARED_NUMERIC
    if numeric_attribute and declared == "text":
        raise ValidationError(f"{_where(r, 'value_type')}: attribute '{name}' is numeric; it cannot be declared as text.")
    if declared == "text":
        return None, raw
    try:
        num = parse_number(raw)
    except NumberFormatError as exc:
        if declared == "numeric" or numeric_attribute:
            raise ValidationError(f"{where}: attribute '{name}' is numeric and the value {exc} (nothing was imported).") from None
        if exc.reason == NONFINITE or looks_numeric(raw):
            raise ValidationError(f"{where}: the value {exc}; if it is a label, set value_type=text on the row "
                                  "(nothing was imported).") from None
        return None, raw
    if declared != "numeric" and is_ambiguous_thousands(raw):
        raise ValidationError(f"{where}: {_clip(raw)} is ambiguous (1.000 may be one thousand or one); declare "
                              "value_type=numeric (it is read as a decimal number) or write the number without it "
                              "(1000 or 1.0), or value_type=text for a label (nothing was imported).")
    return num, None


def _field(r, column: str) -> str | None:
    """An optional CSV column ('' or absent = none), never cut (the limit is checked by ``_check_limits``)."""
    v = r.get(column)
    return v if v else None


def _availability(r, day: date, now: datetime) -> dict:
    """The temporal and provenance columns of one row of the attribute file (optional columns; nothing is inferred)."""
    valid_to = _date(r, "valid_to", optional=True)
    if valid_to is not None and valid_to < day:
        raise ValidationError(f"{_where(r, 'valid_to')}: valid_to {valid_to} is before valid_from {day}.")
    available_at = None
    if r.get("available_at"):
        try:
            available_at = ap.parse_available_at(r["available_at"])
        except (ValueError, OverflowError) as exc:
            raise ValidationError(f"{_where(r, 'available_at')}: {_clip(r['available_at'])} is not an ISO date or an ISO "
                                  f"date-time with offset ({exc if isinstance(exc, ValueError) else 'out of range'}).") from None
        if not DATE_MIN <= available_at.date() <= DATE_MAX:
            raise ValidationError(f"{_where(r, 'available_at')}: {r['available_at']} is outside {DATE_MIN}..{DATE_MAX}.")
        if available_at > now and r["available_at"] != now.date().isoformat():
            raise ValidationError(f"{_where(r, 'available_at')}: {r['available_at']} is in the future of this import: "
                                  "nothing can have been published then yet.")
    evidence = _field(r, "availability_evidence")
    if evidence and available_at is None:
        raise ValidationError(f"{_where(r, 'availability_evidence')}: availability_evidence without available_at.")
    kind = r.get("source_kind") or "manual_import"
    if kind not in ap.SOURCE_KINDS:
        raise ValidationError(f"{_where(r, 'source_kind')}: {_clip(kind)} is not one of {list(ap.SOURCE_KINDS)}.")
    return dict(valid_to=valid_to, available_at=available_at, availability_status=ap.availability_status(available_at, evidence),
                availability_evidence=evidence, source_kind=kind, note=_field(r, "note"))


_VERSION_IDENTITY = ("value_num", "value_text", "valid_to", "available_at", "availability_evidence", "source", "source_kind")
ATTRIBUTE_IMPORT_LOCK = 0x4c4d4641_5454          # one attribute import at a time, until its transaction ends (version numbers)
UPSERT_CHUNK = 2000


def _upsert_current(session: Session, rows: list[dict], now: datetime) -> None:
    """``asset_attributes``, the table rules_v0..v9 read: the current value per key, overwritten as ``session.merge`` did."""
    session.flush()
    for k in range(0, len(rows), UPSERT_CHUNK):
        stmt = pg_insert(AssetAttribute).values([{**x, "imported_at": now} for x in rows[k:k + UPSERT_CHUNK]])
        session.execute(stmt.on_conflict_do_update(
            index_elements=["asset_id", "attribute", "valid_from"],
            set_={c: stmt.excluded[c] for c in ("value_num", "value_text", "source", "imported_at")}))
    for obj in list(session.identity_map.values()):
        if isinstance(obj, AssetAttribute):
            session.expire(obj)


def _append_versions(session: Session, rows: list[dict], extras: list[dict], digest: str, now: datetime) -> tuple[int, int]:
    """Append-only ledger of the file's rows (rules_v10): a row equal to the key's latest version adds nothing (a re-import is
    idempotent); any difference is a NEW version. No version is ever updated or deleted. (added, unchanged)."""
    v = AssetAttributeVersion
    query = (select(v.asset_id, v.attribute, v.valid_from, v.version, *[getattr(v, k) for k in _VERSION_IDENTITY])
             .where(v.asset_id.in_({x["asset_id"] for x in rows}), v.attribute.in_({x["attribute"] for x in rows}))
             .distinct(v.asset_id, v.attribute, v.valid_from).order_by(v.asset_id, v.attribute, v.valid_from, v.version.desc()))
    latest = {(r.asset_id, r.attribute, r.valid_from): r for r in session.execute(query)}
    new, unchanged = [], 0
    for x, extra in zip(rows, extras, strict=True):
        row = {**x, **extra}
        last = latest.get((x["asset_id"], x["attribute"], x["valid_from"]))
        if last is not None and all(getattr(last, k) == row[k] for k in _VERSION_IDENTITY):
            unchanged += 1
            continue
        new.append({**row, "version": (last.version + 1) if last is not None else 1, "file_sha256": digest, "imported_at": now})
    if new:
        try:
            session.execute(insert(v), new)
        except IntegrityError as exc:
            if "uq_asset_attribute_version" not in str(exc):
                raise
            raise ValidationError("Another import wrote a version of the same attribute at the same time (nothing was imported "
                                  "from this file): send the file again.") from None
    return len(new), unchanged


def import_attributes(session: Session, content: bytes, default_source: str | None, imported_at: datetime | None = None) -> dict:
    """CSV ``symbol,attribute,valid_from,value`` + optional ``source``, ``valid_to``, ``available_at``, ``availability_evidence``,
    ``source_kind``, ``note``. Every row goes to the append-only ledger (``asset_attribute_versions``, read by rules_v10) and
    to ``asset_attributes`` (the current value per key, read by rules_v0..v9, as before). A row without ``available_at`` and
    ``availability_evidence`` is accepted and is NOT point in time for decisions before its import (``data.attribute_pit``).
    ``imported_at``: the system instant (default now; given by tests and by a batch that fixes one instant)."""
    now = imported_at or datetime.now(UTC)
    default_source = _check_default_source(default_source)
    df = _read_csv(content, ATTRIBUTE_COLUMNS)
    _check_limits(df, ("symbol", "attribute", "value", "source", "availability_evidence", "note", "source_kind"))
    _check_chars(df)
    classes = {c.value for c in AssetClass}
    parsed, extras = [], []
    for _, r in df.iterrows():          # everything that needs no lookup is validated first: a bad row stops the file here
        name = r["attribute"].lower()
        if len(name) > LIMITS["attribute"]:
            raise ValidationError(f"{_where(r, 'attribute')}: {len(name)} characters, at most {LIMITS['attribute']} are stored.")
        if name == "country":       # B4.0.3: the criterion country reads listing_country; the other country facts have names of their own
            raise ValidationError(f"{_where(r, 'attribute')}: attribute 'country' is reserved (the criterion); import one of "
                                  f"{list(ap.COUNTRY_ATTRIBUTES)} - each is a different fact.")
        if not name or name in RESERVED:
            raise ValidationError(f"{_where(r, 'attribute')}: attribute {_clip(name)} is empty or reserved (computed from prices).")
        day = _date(r, "valid_from")
        source = r.get("source") or default_source
        if not source:
            raise ValidationError(f"{_where(r, 'source')}: no source; give a 'source' column or the source parameter.")
        if name == "asset_class":   # a classification: text, normalized like assets.asset_class
            if r["value"].lower() not in classes:
                raise ValidationError(f"{_where(r, 'value')}: asset_class {_clip(r['value'])} is not one of {sorted(classes)}.")
            if (r.get("value_type") or "").lower() == "numeric":
                raise ValidationError(f"{_where(r, 'value_type')}: asset_class is a class word; it cannot be numeric.")
            num, text = None, r["value"].lower()
        elif name in ap.COUNTRY_ATTRIBUTES:     # B4.0.3: an ISO 3166-1 alpha-2 code as written, nothing normalized or guessed
            if (r.get("value_type") or "").lower() == "numeric":
                raise ValidationError(f"{_where(r, 'value_type')}: {name} is a country code; it cannot be numeric.")
            if not is_iso_country(r["value"]):
                raise ValidationError(f"{_where(r, 'value')}: {name} {_clip(r['value'])} is not an ISO 3166-1 alpha-2 country code "
                                      "(two uppercase letters, officially assigned, e.g. BR, US; nothing was imported).")
            num, text = None, r["value"]
        else:
            num, text = _typed_value(r, name)
        extras.append(_availability(r, day, now))
        parsed.append((r["symbol"].upper(), dict(attribute=name, valid_from=day, value_num=num, value_text=text, source=source),
                       int(r[LINE])))
    assets = _assets(session, [(sym, x["valid_from"], x["valid_from"]) for sym, x, _ in parsed])
    rows = [dict(asset_id=assets[(sym, x["valid_from"], x["valid_from"])].id, **x) for sym, x, _ in parsed]
    seen: dict[tuple, int] = {}
    for x, (_, _, line) in zip(rows, parsed, strict=True):
        key = (x["asset_id"], x["attribute"], x["valid_from"])
        if key in seen:
            raise ValidationError(f"Row {line}: duplicate (symbol, attribute, valid_from) - the same key is on row {seen[key]} "
                                  "(nothing was imported).")
        seen[key] = line
    session.execute(select(func.pg_advisory_xact_lock(ATTRIBUTE_IMPORT_LOCK)))     # a concurrent import waits for this one
    _upsert_current(session, rows, now)
    added, unchanged = _append_versions(session, rows, extras, hashlib.sha256(content).hexdigest(), now)
    by_status = pd.Series([e["availability_status"] for e in extras]).value_counts()
    return {"rows": len(rows), "assets": len({a.id for a in assets.values()}), "attributes": sorted({x["attribute"] for x in rows}),
            "versions_added": added, "unchanged": unchanged,
            "availability": {k: int(by_status.get(k, 0)) for k in (ap.EVIDENCED, ap.DECLARED, ap.UNKNOWN)}}


def attribute_value(num: float | None, text: str | None) -> dict:
    """``value`` and ``value_invalid`` of a stored row. A stored inf/-inf/NaN number is shown as its text ("inf", "-inf", "nan") and
    flagged: JSON has no such number, and it must not turn into 0 or disappear. NaN beside a text is a text row's empty number."""
    bad = ap._nonfinite_text(num, text)
    if bad:
        return {"value": bad, "value_invalid": True}
    return {"value": num if num is not None and not math.isnan(num) else text, "value_invalid": False}


def attribute_history(session: Session, symbol: str, attribute: str | None = None) -> list[dict]:
    """Every version of a symbol's attributes, oldest first: the correction history."""
    q = (select(AssetAttributeVersion).join(Asset, Asset.id == AssetAttributeVersion.asset_id)
         .where(Asset.symbol == symbol.upper()))
    if attribute:
        q = q.where(AssetAttributeVersion.attribute == attribute.lower())
    rows = session.scalars(q.order_by(AssetAttributeVersion.attribute, AssetAttributeVersion.valid_from,
                                      AssetAttributeVersion.version, AssetAttributeVersion.id)).all()     # total (B4.0.3)
    return [{"attribute": r.attribute, "valid_from": r.valid_from, "valid_to": r.valid_to, "version": r.version,
             **attribute_value(r.value_num, r.value_text), "available_at": r.available_at,
             "availability_status": r.availability_status, "availability_evidence": r.availability_evidence,
             "source": r.source, "source_kind": r.source_kind, "file_sha256": r.file_sha256, "note": r.note,
             "imported_at": r.imported_at} for r in rows]


def import_membership(session: Session, code: str, content: bytes, default_source: str | None) -> dict:
    code = code.strip().upper()
    if not code or len(code) > LIMITS["set_code"]:
        raise ValidationError(f"Set code must have 1 to {LIMITS['set_code']} characters.")
    _no_controls(code, "Set code")
    default_source = _check_default_source(default_source)
    df = _read_csv(content, MEMBERSHIP_COLUMNS)
    _check_limits(df, ("symbol", "source"))
    _check_chars(df)
    today = date.today()
    spans, parsed = [], []
    for _, r in df.iterrows():
        source = r.get("source") or default_source
        if not source:
            raise ValidationError(f"{_where(r, 'source')}: no source; give a 'source' column or the source parameter.")
        start = _date(r, "start_date")
        end = _date(r, "end_date", optional=True)
        if end is not None and end < start:
            raise ValidationError(f"{_where(r, 'end_date')}: end_date {end} is before start_date {start}.")
        # an open membership: carried at some time until today
        spans.append((r["symbol"].upper(), start, max(start, end or today)))
        parsed.append((start, end, source))
    assets = _assets(session, spans)
    rows = [dict(set_code=code, asset_id=assets[span].id, start_date=start, end_date=end, source=source)
            for span, (start, end, source) in zip(spans, parsed, strict=True)]
    by_asset: dict[int, list] = {}
    for x in rows:
        by_asset.setdefault(x["asset_id"], []).append((x["start_date"], x["end_date"] or date.max))
    for spans in by_asset.values():
        spans.sort()
        if any(b[0] <= a[1] for a, b in zip(spans, spans[1:], strict=False)):
            raise ValidationError("Overlapping membership periods for the same asset in the file.")
    session.execute(delete(UniverseMembership).where(UniverseMembership.set_code == code))
    session.add_all([UniverseMembership(**x) for x in rows])
    session.flush()
    return {"set_code": code, "rows": len(rows), "assets": len(assets),
            "first": min(x["start_date"] for x in rows).isoformat(),
            "open_memberships": sum(1 for x in rows if x["end_date"] is None)}


def membership_sets(session: Session) -> list[dict]:
    q = (select(UniverseMembership.set_code, func.count(), func.count(func.distinct(UniverseMembership.asset_id)),
                func.min(UniverseMembership.start_date), func.max(UniverseMembership.end_date),
                func.max(UniverseMembership.imported_at))
         .group_by(UniverseMembership.set_code).order_by(UniverseMembership.set_code))
    return [{"set_code": c, "rows": n, "assets": na, "first_start": s, "last_end": e, "imported_at": t}
            for c, n, na, s, e, t in session.execute(q)]


def attribute_summary(session: Session) -> list[dict]:
    q = (select(AssetAttribute.attribute, func.count(func.distinct(AssetAttribute.asset_id)), func.count(),
                func.min(AssetAttribute.valid_from), func.max(AssetAttribute.valid_from))
         .group_by(AssetAttribute.attribute).order_by(AssetAttribute.attribute))
    counts: dict[str, dict[str, int]] = {}
    for r in session.execute(select(AssetAttributeVersion.attribute, AssetAttributeVersion.availability_status,
                                    AssetAttributeVersion.asset_id, AssetAttributeVersion.valid_from)
                             .distinct(AssetAttributeVersion.asset_id, AssetAttributeVersion.attribute,
                                       AssetAttributeVersion.valid_from)
                             .order_by(AssetAttributeVersion.asset_id, AssetAttributeVersion.attribute,
                                       AssetAttributeVersion.valid_from, AssetAttributeVersion.version.desc())):
        c = counts.setdefault(r.attribute, {ap.EVIDENCED: 0, ap.DECLARED: 0, ap.UNKNOWN: 0})
        c[r.availability_status] += 1
    empty = {ap.EVIDENCED: 0, ap.DECLARED: 0, ap.UNKNOWN: 0}

    def pit(attr: str) -> dict:     # additive (B4 F0.3): the UI warns on anything but "pit" (DATA NOT AVAILABLE is not PIT)
        c = counts.get(attr, empty)
        return {"pit_status": ap.summary_status(c[ap.EVIDENCED], c[ap.DECLARED] + c[ap.UNKNOWN]), "availability": dict(c)}
    return [{"attribute": a, "assets": na, "rows": n, "first_valid_from": f, "last_valid_from": last, **pit(a)}
            for a, na, n, f, last in session.execute(q)]


DELISTING_SILENCE_DAYS = 30        # no session for this long before the end of the scanned data = inactive (observed)
SPORADIC_GAP_FACTOR = 3            # ... and ambiguous when not longer than this many typical gaps between sessions
DELISTING_RULE = "cotahist-inactivity-v2"


def _typical_gap_days(year_rows: pd.DataFrame) -> float | None:
    """Mean calendar days between sessions over the instrument's last two year rows (``list_instruments`` gives one
    row per (ticker, ISIN, year)); None when those rows hold fewer than 2 sessions."""
    rows = year_rows.sort_values("last_date").tail(2)
    n = int(rows["sessions"].sum())
    if n < 2:
        return None
    return (rows["last_date"].max() - rows["first_date"].min()).days / (n - 1)


def register_b3_instruments(session: Session, provider, start_year: int, end_year: int, bdi: list[str],
                            min_sessions: int, progress=None) -> dict:
    """Register every B3 cash-market instrument that traded in [start_year, end_year] with the
    given BDI codes (02 = shares, 12 = FII, 14 = ETF/fund quotas, 34 = BDR), DELISTED ONES
    INCLUDED, with provider b3_cotahist (raw prices). Existing assets get COTAHIST as a
    secondary source. An instrument whose last session is more than 30 days before the end of
    the scanned data has had no trading for that long: that is an OBSERVATION, not a delisting (it may be a
    ticker change, a corporate event, a suspension - COTAHIST carries no suspension flag - or just an illiquid
    share). B3.7 C4: the registration separates the facts and never writes a confirmed delisting:

    * ``cotahist_last_seen`` - the last session observed (cash lot market only);
    * ``delisting_status`` = ``inactive_observed`` - the silence is long compared with the instrument's own trading
      rhythm: the legacy treatment is kept (``delisted_at`` = last session, ``is_active`` False), recorded as
      ``delisting_inferred`` ("not verified") with ``delisting_evidence``;
    * ``delisting_status`` = ``ambiguous`` - the silence is NOT longer than ``SPORADIC_GAP_FACTOR`` times the
      instrument's typical gap between sessions (an illiquid share that trades in bursts): the listing is left OPEN
      (``delisted_at`` None, ``is_active`` True; the runner's ``data_ends`` warning applies) and the case goes to
      ``delisting_review``;
    * a CONFIRMED delisting needs a primary source (B3 / CVM notice) and is never set here.

    Limits (measured on the 2026-09-23 scan): no rule on the cash-lot
    session history alone separates a pause from a delisting - 6 of the 8 listings that resumed trading afterwards
    had a silence of 4.6-15.8 typical gaps, like listings that are still silent (up to ~15) - so ``inactive_observed``
    stays an inference that must be re-checked against newer archives (the C4 check), not a fact."""
    from lmf_quant.data.providers.b3_cotahist import CLASSIFICATION_RULE
    from lmf_quant.services.instruments import ensure_security

    prov_row = repo.get_provider(session, "b3_cotahist")
    if prov_row is None:
        raise ValidationError("Provider b3_cotahist is not registered.")
    years = list(range(start_year, end_year + 1))
    parts = []
    for k, y in enumerate(years):
        if progress:
            progress(0.05 + 0.6 * k / len(years), f"reading COTAHIST {y}")
        parts.append(provider.list_instruments(y))
    lst_all = pd.concat(parts)
    # B3.7 ID-3: ``list_instruments`` gives ONE row per (ticker, ISIN, year) carrying the LAST BDI of the year. An
    # instrument that moved to another BDI late in the year (02 -> 07 / 08: recuperacao judicial / extrajudicial) had
    # that whole year dropped by a row-level BDI filter, so its last session read as the previous year's and it was
    # registered as an inferred delisting while still trading (AALR3, BHIA3, BRKM*, PCAR3, ...). The filter now selects
    # the INSTRUMENTS (some year row with a requested BDI); all their year rows count for the dates, the sessions and
    # the end of the scanned data.
    keys = lst_all[lst_all["bdi"].isin(bdi)][["codneg", "isin"]].drop_duplicates()
    lst = lst_all.merge(keys, on=["codneg", "isin"], how="inner")
    # one row per (ticker, ISIN): a ticker re-used by another instrument (new ISIN) is another listing
    g = lst.groupby(["codneg", "isin"]).agg(name=("name", "last"), specification=("specification", "last"),
                                            bdi=("bdi", "last"), first_date=("first_date", "min"),
                                            last_date=("last_date", "max"), sessions=("sessions", "sum")).reset_index()
    # the recorded BDI (instrument type) stays the last REQUESTED one, not the special-regime BDI of the final sessions
    sel = (lst_all[lst_all["bdi"].isin(bdi)].groupby(["codneg", "isin"])["bdi"].last().rename("bdi_sel").reset_index())
    g = g.merge(sel, on=["codneg", "isin"], how="left")
    g["bdi"] = g["bdi_sel"]
    g = g.drop(columns="bdi_sel")
    g = g[g["sessions"] >= min_sessions]
    data_end = lst_all["last_date"].max()
    typical_gap = {k: _typical_gap_days(rows_) for k, rows_ in lst.groupby(["codneg", "isin"])}
    created, sourced, skipped, conflicts, chains = [], [], [], [], []
    inferred_count = ambiguous_count = 0
    kinds: dict[str, int] = {}
    for sym, chain in g.sort_values(["codneg", "first_date"]).groupby("codneg", sort=True):
        rows = list(chain.itertuples(index=False))
        if len(rows) > 1:
            chains.append({"ticker": sym, "isins": [r.isin for r in rows]})
        for k, r in enumerate(rows):
            psym = f"{sym}@{r.isin}" if r.isin else sym
            name = f"{r.name} {r.specification}".strip()
            itype, aclass, type_source, kind = _b3_type(r.bdi, r.name, r.specification)
            if kind:
                kinds[kind] = kinds.get(kind, 0) + 1
            sec = ensure_security(session, isin=r.isin, name=name,
                                  source="b3_cotahist reference data") if r.isin else None
            if sec is not None and kind and sec.classification is None:
                sec.classification, sec.classification_source = kind, type_source
            existing = _existing_b3_listing(session, sym, sec, single=len(rows) == 1)
            if isinstance(existing, str):
                conflicts.append({"ticker": sym, "isin": r.isin, "reason": existing})
                continue
            if existing is not None:
                if sec is not None and existing.security_id is None:
                    existing.security_id = sec.id    # the ISIN is now known for this listing
                if any(src.provider_id == prov_row.id for src in repo.asset_sources(session, existing)):
                    skipped.append(sym)
                    continue
                # the alias pins the RAW COTAHIST bars of a listing priced by another primary (PETR4.B3: the
                # existing alias mechanism, ``PinnedAsset``); the primary is unchanged (2026-10-18)
                session.add(AssetSource(asset_id=existing.id, provider_id=prov_row.id, provider_symbol=psym,
                                        role="secondary", price_basis="raw_unadjusted",
                                        alias=_free_cotahist_alias(session, existing), metadata_={}))
                sourced.append(sym)
                continue
            last = r.last_date.date()
            replaced = k < len(rows) - 1
            silent = not replaced and r.last_date < data_end - pd.Timedelta(days=DELISTING_SILENCE_DAYS)
            silence_days = int((data_end - r.last_date).days)
            gap = typical_gap.get((sym, r.isin))
            # ambiguous: the pause is within the instrument's own rhythm (or its rhythm is unknown: < 2 recent sessions)
            ambiguous = silent and (gap is None or silence_days <= SPORADIC_GAP_FACTOR * gap)
            inferred = silent and not ambiguous
            meta = {"price_basis": "raw_unadjusted", "isin": r.isin, "specification": r.specification,
                    "bdi": r.bdi, "cotahist_first_seen": r.first_date.date().isoformat(),
                    "cotahist_last_seen": last.isoformat(), "cotahist_scan": [start_year, end_year]}
            if kind:
                meta["fund_kind"] = {"kind": kind, "rule": CLASSIFICATION_RULE, "status": "provisional"}
            if silent:
                evidence = {"last_observed_session": last.isoformat(), "scan_end": data_end.date().isoformat(),
                            "silence_days": silence_days,
                            "typical_gap_days": None if gap is None else round(float(gap), 1),
                            "min_silence_days": DELISTING_SILENCE_DAYS, "sporadic_gap_factor": SPORADIC_GAP_FACTOR,
                            "bdi": r.bdi, "markets_read": "cash lot market (TPMERC 010) only",
                            "suspension": "unknown (COTAHIST carries no suspension flag)",
                            "confirmed_by": None, "rule": DELISTING_RULE}
                meta["delisting_status"] = "ambiguous" if ambiguous else "inactive_observed"
                meta["delisting_evidence"] = evidence
            if inferred:
                meta["delisting_inferred"] = (f"no COTAHIST session after {last} (scan ends {data_end.date()}); may "
                                              "be a ticker change or corporate event - not verified")
            elif ambiguous:
                meta["delisting_review"] = [{
                    "at": datetime.now(UTC).isoformat(timespec="seconds"), "classification": "ambiguous",
                    "reason": (f"no session for {silence_days} days, not more than {SPORADIC_GAP_FACTOR}x the typical"
                               f" gap between sessions ({'unknown' if gap is None else round(float(gap), 1)} days): a "
                               "pause in an illiquid share is not evidence of a delisting; left open"),
                    "evidence": {"last_session": last.isoformat(), "sessions_after": 0, "bdi": r.bdi}}]
            if replaced:
                meta["replaced_by"] = {"isin": rows[k + 1].isin, "from": rows[k + 1].first_date.date().isoformat(),
                                       "basis": "same ticker traded under another ISIN in COTAHIST"}
            asset = Asset(symbol=sym, name=name, asset_class=aclass.value, market="BR", currency="BRL",
                          exchange="BVMF", timezone="America/Sao_Paulo", provider_id=prov_row.id,
                          provider_symbol=psym,
                          # a later ISIN of a re-used ticker starts at its first session; otherwise unknown
                          listed_at=r.first_date.date() if k > 0 else None,
                          delisted_at=last if (inferred or replaced) else None,
                          is_active=not (inferred or replaced), metadata_=meta, security_id=sec.id if sec else None,
                          instrument_type=itype.value, instrument_type_source=type_source, listing_country="BR",
                          calendar="BVMF")
            session.add(asset)
            session.flush()
            session.add(AssetSource(asset_id=asset.id, provider_id=prov_row.id, provider_symbol=psym, role="primary",
                                    price_basis="raw_unadjusted", alias=None, metadata_={}))
            created.append(psym)
            inferred_count += int(inferred)
            ambiguous_count += int(ambiguous)
    session.flush()
    return {"years": [start_year, end_year], "bdi": bdi, "instruments": len(g), "created": len(created),
            "added_as_source": len(sourced), "already_registered": len(skipped),
            "inferred_delisted": inferred_count, "ambiguous_inactivity": ambiguous_count,
            "fund_kinds_provisional": kinds,
            "tickers_with_several_isins": chains[:200], "conflicts": conflicts[:200],
            "symbols_created": created[:500],
            "note": "COTAHIST prices are RAW (no split, bonus or dividend adjustment): returns across corporate "
                    "events are wrong for these assets; backtests warn about it. Fund kinds (ETF, FIAGRO, ...) are "
                    f"PROVISIONAL ({CLASSIFICATION_RULE}) until confirmed by the CVM fund registry."}


COTAHIST_ALIAS_SUFFIX = ".B3"     # PETR4.B3 = PETR4 as published (raw) by B3 COTAHIST


def _free_cotahist_alias(session: Session, asset: Asset) -> str | None:
    """``<SYMBOL>.B3`` when no source alias and no listing symbol uses it yet (an alias is never reassigned), else
    None."""
    alias = f"{asset.symbol}{COTAHIST_ALIAS_SUFFIX}".upper()
    taken = (session.scalar(select(AssetSource.id).where(AssetSource.alias == alias))
             or session.scalar(select(Asset.id).where(Asset.symbol == alias)))
    return None if taken else alias


def alias_cotahist_secondaries(session: Session) -> dict:
    """Give every COTAHIST SECONDARY source without an alias (a listing whose primary is another provider, e.g. BBAS3
    priced by Yahoo .SA) the alias ``<SYMBOL>.B3`` (decision of the user 2026-10-18), so that a run can choose the RAW
    COTAHIST bars explicitly through the existing alias mechanism (``runner.PinnedAsset``; then the
    ``br_unadjusted_event_in_window`` warning applies). The primary, its bars and every other row are unchanged.
    Idempotent; an alias already used by another source or listing is not assigned (reported)."""
    prov_row = repo.get_provider(session, "b3_cotahist")
    if prov_row is None:
        return {"assigned": [], "taken": [], "already": 0}
    rows = session.scalars(select(AssetSource).where(AssetSource.provider_id == prov_row.id,
                                                     AssetSource.role == "secondary").order_by(AssetSource.id))
    out = {"assigned": [], "taken": [], "already": 0}
    for src in rows:
        if src.alias:
            out["already"] += 1
            continue
        asset = session.get(Asset, src.asset_id)
        alias = _free_cotahist_alias(session, asset)
        if alias is None:
            out["taken"].append(asset.symbol)
            continue
        src.alias = alias
        # audit 2026-10-19 LOW-3: ``added_at`` is when the SOURCE was added; the alias has its own date (identity lineage)
        src.metadata_ = {**(src.metadata_ or {}), "alias_assigned": {
            "alias": alias, "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "by": "services.universes.alias_cotahist_secondaries", "decision": "user 2026-10-18 (COTAHIST alias)"}}
        session.flush()
        out["assigned"].append(alias)
    return out


def _b3_type(bdi: str, name: str, specification: str):
    """(instrument type, asset class, type source, provisional fund kind or None) of a COTAHIST record."""
    from lmf_quant.data.providers.b3_cotahist import (
        BDI_CLASS,
        BDI_TYPE,
        CLASSIFICATION_RULE,
        FUND_BDIS,
        bdi_source,
        classify_fund,
    )

    if bdi not in FUND_BDIS:
        return BDI_TYPE.get(bdi, InstrumentType.OTHER), BDI_CLASS.get(bdi, AssetClass.OTHER), bdi_source(bdi), None
    kind, reason = classify_fund(name, specification, bdi)
    source = (f"provisional ({CLASSIFICATION_RULE}): {reason}; b3_cotahist BDI {bdi}; definitive classification "
              "pending the CVM fund registry")
    if kind == "ETF":
        return InstrumentType.ETF, AssetClass.ETF, source, kind
    return InstrumentType.FUND, AssetClass.FUND, source, kind


def _existing_b3_listing(session: Session, ticker: str, sec, single: bool):
    """The listing this COTAHIST instrument already has, None, or a reason string on conflict."""
    if sec is not None:
        mine = list(session.scalars(select(Asset).where(Asset.security_id == sec.id, Asset.exchange == "BVMF")))
        if len(mine) == 1:
            return mine[0]
        if len(mine) > 1:
            return f"security {sec.isin} already has {len(mine)} BVMF listings"
    if not single:
        return None           # several ISINs under this ticker: each gets its own listing
    try:
        existing = repo.get_asset_by_symbol(session, ticker)
    except AmbiguousSymbolError as exc:
        return str(exc)
    if existing is None:
        return None
    if sec is not None and existing.security_id not in (None, sec.id):
        return f"{ticker} is registered for another security ({existing.security_id})"
    return existing


# --- SSE official lists -> XSHG listings + a survivorship-free membership set (B3.5.4, decision 2026-10-11) ---------

SSE_SET_CODE = "SSE_OFFICIAL"                 # ONLY the complete official lists (listed + delisted): trusted by
                                              # data_tier as survivorship-verified
SSE_SUBSET_CODE = "SSE_OFFICIAL_SUBSET"       # a code subset of them (never read as survivorship-free)


def register_sse_listings(session: Session, reference: pd.DataFrame, bar_provider: str = "tencent",
                          set_code: str | None = None, codes: list[str] | None = None) -> dict:
    """XSHG listings and the membership set ``set_code`` from the OFFICIAL SSE lists (``SSEReferenceProvider.
    fetch_all``: listed AND delisted companies, one row per share class).

    * one listing per share code on XSHG, ``listed_at`` = LIST_DATE and ``delisted_at`` = DELIST_DATE (delisted rows:
      inactive), primary source ``bar_provider`` (tencent: raw bars + own adjustment), board / share class / SSE
      company code and the list's lineage in ``metadata_["sse_reference"]``;
    * an EXISTING listing of the code on XSHG (spelled ``600000`` or ``600000.SS``) is reused: ``bar_provider`` is
      added as a SECONDARY source when absent (its primary never changes - H3), its listing dates are filled only
      when unset and a disagreement is reported, never overwritten;
    * the set's rows are [LIST_DATE, DELIST_DATE] (open for listed companies) and REPLACE the set (all-or-nothing).
      A member is a candidate only on dates inside its official span - its delisting date is used only from that
      date on, never before (no look-ahead); trading presence is still required by the universe engine (a history can
      end before the delisting date, e.g. 600005: last bar 2017-01-23, delisted 2017-02-14);
    * a row without LIST_DATE is skipped and reported (no date is invented);
    * ``SSE_OFFICIAL`` (the set ``data_tier`` reads as survivorship-verified) is written ONLY from the complete
      reference (both official lists, ``SSEReferenceProvider.fetch_all``) without ``codes``; a code subset goes to
      ``SSE_OFFICIAL_SUBSET`` (or another given code) and asking for ``SSE_OFFICIAL`` with a subset is refused (M2).

    Hand-registered XSHG listings are NOT checked against a stored SSE list at registration (the lists are not stored
    as a table; schema = ``database``): running this registration reuses them and fills their dates (L9)."""
    from lmf_quant.data.calendars import venue_info
    from lmf_quant.services.assets import _cn_twins

    prov_row = repo.get_provider(session, bar_provider)
    if prov_row is None:
        raise ValidationError(f"Provider {bar_provider} is not registered.")
    lineage = reference.attrs.get("provider_lineage") or {}
    complete = codes is None and {lst.get("dataset") for lst in lineage.get("lists", [])} == {
        "sse_listed_companies", "sse_delisted_companies"}
    set_code = (set_code or (SSE_SET_CODE if codes is None else SSE_SUBSET_CODE)).strip().upper()
    if set_code == SSE_SET_CODE and not complete:
        raise ValidationError(f"{SSE_SET_CODE} is written only from the COMPLETE official lists (listed + delisted, "
                              f"no code subset); use {SSE_SUBSET_CODE} or another set code for a subset.")
    df = reference if codes is None else reference[reference["code"].isin(codes)]
    if df.empty:
        raise ValidationError("No SSE reference rows to register.")
    pages = [p for lst in lineage.get("lists", [lineage]) for p in lst.get("pages", [])]
    lineage_note = {"provider": "sse_reference", "pages": [{"url": p.get("url"), "sha256": p.get("sha256"),
                                                            "retrieved_at": p.get("retrieved_at")} for p in pages]}
    venue = venue_info("XSHG")
    multi = [c for c in sorted(df["code"]) if len(_cn_twins(session, c, "XSHG", include_self=True)) > 1]
    if multi:       # checked BEFORE any change: never attach to one of several homonyms by chance
        raise ValidationError(f"SSE registration stopped (nothing changed): several XSHG listings carry code(s) "
                              f"{multi[:10]} - resolve by hand.")
    created, reused, skipped, conflicts, members = [], [], [], [], []
    for r in df.sort_values("code").itertuples(index=False):
        if r.list_date is None or pd.isna(r.list_date):
            skipped.append({"code": r.code, "why": "no LIST_DATE in the official list"})
            continue
        ref = {"board": r.board, "share_class": r.share_class, "company_code": r.company_code,
               "state_code": r.state_code, "list_date": r.list_date.isoformat(),
               "delist_date": r.delist_date.isoformat() if r.delist_date else None, "list_status": r.list_status,
               "lineage": lineage_note}
        twins = _cn_twins(session, r.code, "XSHG", include_self=True)
        if twins:
            a = twins[0]
            if not any(s.provider_id == prov_row.id for s in repo.asset_sources(session, a)):
                session.add(AssetSource(asset_id=a.id, provider_id=prov_row.id,
                                        provider_symbol=f"sh{r.code}", role="secondary", price_basis="provider",
                                        alias=None, metadata_={}))
            for attr, value in (("listed_at", r.list_date), ("delisted_at", r.delist_date)):
                cur = getattr(a, attr)
                if cur is None and value is not None:
                    setattr(a, attr, value)
                    if attr == "delisted_at":
                        a.is_active = False           # L9: an officially delisted listing is not active
                elif value is not None and cur != value:
                    conflicts.append({"code": r.code, "why": f"{attr} {cur} kept; official list says {value}"})
            a.metadata_ = {**(a.metadata_ or {}), "sse_reference": ref}
            reused.append(r.code)
        else:
            a = Asset(symbol=r.code, name=r.name, asset_class=AssetClass.EQUITY.value, market="CN",
                      currency=r.currency, exchange="XSHG", timezone=venue.timezone, provider_id=prov_row.id,
                      provider_symbol=f"sh{r.code}", listed_at=r.list_date, delisted_at=r.delist_date,
                      is_active=r.delist_date is None,
                      metadata_={"sse_reference": ref,
                                 "provider_choice": {"policy": "2026-10-11", "chosen": bar_provider,
                                                     "how": "sse_reference registration (official SSE lists)"}},
                      instrument_type=InstrumentType.STOCK.value,
                      instrument_type_source=f"sse_reference: STOCK_TYPE board {r.board}",
                      listing_country="CN", calendar=venue.calendar)
            session.add(a)
            session.flush()
            session.add(AssetSource(asset_id=a.id, provider_id=prov_row.id, provider_symbol=f"sh{r.code}",
                                    role="primary", price_basis="provider", alias=None, metadata_={}))
            created.append(r.code)
        members.append(dict(set_code=set_code, asset_id=a.id, start_date=r.list_date, end_date=r.delist_date,
                            source=f"sse_reference official {r.list_status} list"[:200]))
    session.flush()
    session.execute(delete(UniverseMembership).where(UniverseMembership.set_code == set_code))
    session.add_all([UniverseMembership(**m) for m in members])
    session.flush()
    return {"set_code": set_code, "rows": len(df), "members": len(members), "created": len(created),
            "reused": len(reused), "skipped": skipped[:200], "conflicts": conflicts[:200],
            "delisted_members": sum(1 for m in members if m["end_date"] is not None), "lineage": lineage_note,
            "note": "Exploratory reference (SSE terms PARTIAL, written confirmation R-CN1 pending); prices of these "
                    f"listings come from {bar_provider} (exploratory)."}


# --- TWSE official company list -> XTAI listings + a CURRENT-only membership set (B3.5.6) -----------------------------

TWSE_SET_CODE = "TWSE_CURRENT_SUBSET"     # the CURRENT TWSE list: delisted companies are absent, so it is NEVER read as
                                          # survivorship-free (data_tier trusts only SSE_OFFICIAL); a complete TWSE
                                          # set needs a series of snapshots plus the delisted list (not integrated)
TWSE_LISTED_AT_KIND = "official_list"


def register_twse_listings(session: Session, companies: pd.DataFrame, include_drs: bool = False,
                           codes: list[str] | None = None, set_code: str = TWSE_SET_CODE) -> dict:
    """XTAI listings and the membership set ``set_code`` from the OFFICIAL TWSE company list
    (``TWSEOpenAPIProvider.fetch_companies``: t187ap03_L, OGDL v1.0), IDEMPOTENT:

    * platform symbol ``CODE.TW`` (Yahoo's spelling, suffix kept, text); PRIMARY source ``yahoo`` (exploratory, prices
      on demand - nothing is downloaded here and the Yahoo symbol is NOT verified until the first download), SECONDARY
      source ``twse_openapi`` (provider symbol = the bare code, raw prices, the forward archive);
    * ``listed_at`` = 上市日期 with ``listed_at_source = {"kind": "official_list"}``; an existing listing whose date came
      from a provider's first bar (Yahoo) is UPGRADED to the official date (the previous value is recorded), a date given
      by the user is kept and any disagreement reported;
    * no ISIN (the dataset has none; the ISIN host is not used): the listing has no security link;
    * depositary receipts (industry code 91, 6-digit codes) are skipped unless ``include_drs``; a row whose ``CODE.TWO``
      twin is already registered is a CONFLICT (one TWSE / TPEx code namespace) and is skipped, reported;
    * a re-run with the same file changes nothing (``unchanged``); only differing stable fields are updated.

    The caller commits (or rolls back for a dry run)."""
    from lmf_quant.data.calendars import venue_info
    from lmf_quant.data.providers.twse_openapi import attribution
    from lmf_quant.services.assets import TW_AUTO_HOW, _same_instrument

    yahoo, twse = repo.get_provider(session, "yahoo"), repo.get_provider(session, "twse_openapi")
    if yahoo is None or twse is None:
        raise ValidationError("Providers yahoo and twse_openapi must be registered (seed the reference data).")
    lineage = companies.attrs.get("provider_lineage") or {}
    lineage_note = {"provider": "twse_openapi", "dataset": "t187ap03_L", "url": lineage.get("url"),
                    "sha256": lineage.get("sha256"), "retrieved_at": lineage.get("retrieved_at"),
                    "last_modified": lineage.get("last_modified"), "attribution": lineage.get("attribution")
                    or attribution("t187ap03_L")}
    df = companies if codes is None else companies[companies["code"].isin(codes)]
    venue = venue_info("XTAI")
    out = {"created": [], "unchanged": [], "updated": [], "skipped_depositary_receipts": [], "conflicts": []}
    members = []
    for r in df.sort_values("code").itertuples(index=False):
        if r.is_depositary_receipt and not include_drs:
            out["skipped_depositary_receipts"].append(r.code)
            continue
        symbol = f"{r.code}.TW"
        twin = session.scalar(select(Asset).where(Asset.symbol == f"{r.code}.TWO", Asset.is_active.is_(True)))
        if twin is not None:
            out["conflicts"].append({"code": r.code, "why": f"{twin.symbol} is registered on {twin.exchange} "
                                     f"(listing {twin.id}): one TWSE / TPEx code is one instrument at a time"})
            continue
        name = f"{r.name_zh} ({r.name_en})" if r.name_en else r.name_zh
        stable = {"name_zh": r.name_zh, "name_zh_full": r.name_zh_full, "name_en": r.name_en,
                  "industry_code": r.industry_code, "listed_at": r.listed_at.isoformat(),
                  "foreign_registration": r.foreign_registration, "depositary_receipt": bool(r.is_depositary_receipt)}
        ref = {**stable, "report_date": r.report_date.isoformat(), "lineage": lineage_note}
        listed_src = {"kind": TWSE_LISTED_AT_KIND, "provider": "twse_openapi", "dataset": "t187ap03_L",
                      "date": r.listed_at.isoformat(), "note": "上市日期 of the official TWSE list of listed companies"}
        existing = _same_instrument(session, symbol, "XTAI", "TWD")
        if existing is None:
            a = Asset(symbol=symbol, name=name, asset_class=AssetClass.EQUITY.value, market="TW", currency="TWD",
                      exchange="XTAI", timezone=venue.timezone, provider_id=yahoo.id, provider_symbol=symbol,
                      listed_at=r.listed_at, is_active=True,
                      metadata_={"provider_choice": {
                                     "policy": "2026-10-09", "chosen": "yahoo",
                                     "how": TW_AUTO_HOW + "; universe registration from the official TWSE list: "
                                            "the Yahoo symbol is NOT verified until the first download (an empty "
                                            "answer is DATA NOT AVAILABLE, never a fallback to another suffix)",
                                     "licensed_alternative": "twse_openapi",
                                     "note": "twse_openapi is registered as the SECONDARY raw archive source"},
                                 "twse_reference": ref, "listed_at_source": listed_src},
                      instrument_type=InstrumentType.STOCK.value,
                      instrument_type_source=f"twse_openapi: t187ap03_L listed company (industry {r.industry_code})",
                      listing_country=venue.country, calendar=venue.calendar)
            session.add(a)
            session.flush()
            session.add(AssetSource(asset_id=a.id, provider_id=yahoo.id, provider_symbol=symbol, role="primary",
                                    price_basis="provider", alias=None, metadata_={}))
            session.add(AssetSource(asset_id=a.id, provider_id=twse.id, provider_symbol=r.code, role="secondary",
                                    price_basis="raw_unadjusted", alias=None, metadata_={}))
            out["created"].append(r.code)
        else:
            a, changed = existing, []
            if not any(s.provider_id == twse.id for s in repo.asset_sources(session, a)):
                session.add(AssetSource(asset_id=a.id, provider_id=twse.id, provider_symbol=r.code, role="secondary",
                                        price_basis="raw_unadjusted", alias=None, metadata_={}))
                changed.append("twse_openapi source added")
            meta = dict(a.metadata_ or {})
            cur_src = meta.get("listed_at_source") or {}
            kind = cur_src.get("kind") if isinstance(cur_src, dict) else None
            if a.listed_at is None or kind == TWSE_LISTED_AT_KIND or (
                    kind is None or str(kind).startswith("source_first_bar")):
                if a.listed_at != r.listed_at or kind != TWSE_LISTED_AT_KIND:
                    prev = a.listed_at.isoformat() if a.listed_at else None
                    a.listed_at = r.listed_at
                    meta["listed_at_source"] = {**listed_src, **({"previous_listed_at": prev,
                                                                 "previous_source": cur_src} if prev else {})}
                    changed.append(f"listed_at {prev} -> {r.listed_at}")
            elif a.listed_at != r.listed_at:
                out["conflicts"].append({"code": r.code, "why": f"listed_at {a.listed_at} (given by the user) kept; "
                                         f"the official list says {r.listed_at}"})
            old_ref = meta.get("twse_reference") or {}
            if {k: old_ref.get(k) for k in stable} != stable:
                meta["twse_reference"] = ref
                changed.append("twse_reference")
            if changed:
                a.metadata_ = meta
                out["updated"].append({"code": r.code, "changes": changed})
            else:
                out["unchanged"].append(r.code)
            session.flush()
        members.append(dict(set_code=set_code, asset_id=a.id, start_date=r.listed_at, end_date=None,
                            source="twse_openapi t187ap03_L current list (survivors only)"))
    session.flush()
    # MEMBERSHIP HISTORY IS NEVER ERASED (audit rt7 M7): rows are only ADDED (a company new to the list), CLOSED (a
    # company that left the official list: end = the date of the snapshot it is missing from, a finding is recorded) or
    # re-added from the snapshot date (a company that came back). A different official listing date never rewrites an
    # open row (reported). A partial run (``codes``) closes nothing.
    snapshot_day = max(df["report_date"]) if len(df) else date.today()
    rows_by_asset: dict[int, list] = {}
    for m_ in session.scalars(select(UniverseMembership).where(UniverseMembership.set_code == set_code)):
        rows_by_asset.setdefault(m_.asset_id, []).append(m_)
    added = reopened = closed = 0
    findings = []
    for m in members:
        mine = rows_by_asset.get(m["asset_id"], [])
        open_row = next((x for x in mine if x.end_date is None), None)
        if open_row is not None:
            if open_row.start_date != m["start_date"]:
                findings.append({"asset_id": m["asset_id"], "code": "membership_start_differs",
                                 "message": f"open membership starts {open_row.start_date}, the official list now says "
                                            f"{m['start_date']}: the row is kept (history is never rewritten)"})
            continue
        if mine:                                   # it left the list earlier and is listed again
            session.add(UniverseMembership(**{**m, "start_date": max(snapshot_day, m["start_date"])}))
            reopened += 1
            findings.append({"asset_id": m["asset_id"], "code": "membership_reappeared",
                             "message": f"listed again in the snapshot of {snapshot_day}: a new membership row starts "
                                        "then; the earlier closed row is kept"})
        else:
            session.add(UniverseMembership(**m))
            added += 1
    if codes is None:
        listed_symbols = {f"{c}.TW" for c in df["code"]}
        listed_ids = {a_id for (a_id,) in session.execute(select(Asset.id).where(Asset.symbol.in_(listed_symbols)))}
        for asset_id, rows_ in rows_by_asset.items():
            for x in rows_:
                if x.end_date is None and asset_id not in listed_ids:
                    x.end_date = max(snapshot_day, x.start_date)
                    closed += 1
                    sym = session.scalar(select(Asset.symbol).where(Asset.id == asset_id))
                    findings.append({"asset_id": asset_id, "symbol": sym, "code": "membership_closed",
                                     "message": f"{sym} is not in the official list of {snapshot_day}: membership "
                                                f"CLOSED on that date (not deleted). Whether it was delisted is NOT "
                                                "concluded from this (the TWSE delisted list is not integrated)."})
    session.flush()
    membership = "unchanged" if not (added or closed or reopened) else "updated"
    return {"set_code": set_code, "rows": len(df), "members": len(members), "membership": membership,
            "membership_added": added, "membership_closed": closed, "membership_reopened": reopened,
            "membership_findings": findings[:200],
            "created": len(out["created"]), "unchanged": len(out["unchanged"]), "updated": len(out["updated"]),
            "skipped_depositary_receipts": len(out["skipped_depositary_receipts"]),
            "conflicts": out["conflicts"][:200], "updated_detail": out["updated"][:50],
            "skipped_codes": out["skipped_depositary_receipts"], "lineage": lineage_note,
            "note": "Current list only (no delisted companies, no ISIN): the set is NOT survivorship-free. Prices of "
                    "these listings come from Yahoo (exploratory) on demand; twse_openapi is the secondary raw "
                    "archive (forward only). " + lineage_note["attribution"]}


def _cli_twse(argv: list[str]) -> int:
    """``python -m lmf_quant.services.universes twse [--apply] [--include-drs] [--codes C1,C2]``: read the OFFICIAL TWSE
    company list from openapi.twse.com.tw (one request), register the XTAI listings and the membership set. WITHOUT
    ``--apply`` the registration runs in a transaction that is ROLLED BACK (a dry run with the real counts)."""
    import argparse
    import json

    from lmf_quant.data.providers.twse_openapi import TWSEOpenAPIProvider
    from lmf_quant.database.session import _session_factory

    ap = argparse.ArgumentParser(prog="python -m lmf_quant.services.universes twse")
    ap.add_argument("--apply", action="store_true", help="commit (default: dry run, rolled back)")
    ap.add_argument("--include-drs", action="store_true")
    ap.add_argument("--codes", default=None)
    args = ap.parse_args(argv)
    from lmf_quant.data.tw_policy import run_capability

    # per-capability policy: the reference never takes Yahoo as a substitute - a transient failure is a structured
    # warning and nothing is registered; refusal / schema / integrity errors propagate
    res = run_capability("reference", TWSEOpenAPIProvider().fetch_companies)
    if res.value is None:
        print(json.dumps({"applied": False, "registered": False, "source": res.source, "how": res.how,
                          "warnings": res.warnings}, indent=1, ensure_ascii=False))
        return 3
    companies = res.value
    codes = [c.strip().upper() for c in args.codes.split(",") if c.strip()] if args.codes else None
    session = _session_factory()()
    try:
        out = register_twse_listings(session, companies, include_drs=args.include_drs, codes=codes,
                                     set_code=TWSE_SET_CODE if codes is None else TWSE_SET_CODE + "_PARTIAL")
        if args.apply:
            session.commit()
        else:
            session.rollback()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
    print(json.dumps({"applied": args.apply, **out}, default=str, indent=1, ensure_ascii=False))
    return 0


def _cli_sse(argv: list[str]) -> int:
    """``python -m lmf_quant.services.universes sse [--codes C1,C2] [--set CODE] [--bar-provider tencent]``: download
    the official SSE lists (serial, >= 4 s, honest User-Agent; stops on refusal), register the XSHG listings and the
    membership set (``SSE_OFFICIAL`` only for the complete lists), commit, print the summary as JSON."""
    import argparse
    import json

    from lmf_quant.data.providers.sse_reference import SSEReferenceProvider
    from lmf_quant.database.session import _session_factory

    ap = argparse.ArgumentParser(prog="python -m lmf_quant.services.universes sse")
    ap.add_argument("--codes", default=None, help="comma-separated share codes (a subset: set SSE_OFFICIAL_SUBSET)")
    ap.add_argument("--set", dest="set_code", default=None)
    ap.add_argument("--bar-provider", default="tencent")
    args = ap.parse_args(argv)
    reference = SSEReferenceProvider().fetch_all()
    codes = [c.strip() for c in args.codes.split(",") if c.strip()] if args.codes else None
    session = _session_factory()()
    try:
        out = register_sse_listings(session, reference, bar_provider=args.bar_provider, set_code=args.set_code,
                                    codes=codes)
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
    print(json.dumps(out, default=str, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 2 and sys.argv[1] == "twse":
        sys.exit(_cli_twse(sys.argv[2:]))
    if len(sys.argv) < 2 or sys.argv[1] != "sse":
        sys.exit("usage: python -m lmf_quant.services.universes sse [--codes C1,C2] [--set CODE] "
                 "[--bar-provider tencent] | twse [--apply] [--include-drs] [--codes C1,C2]")
    sys.exit(_cli_sse(sys.argv[2:]))
