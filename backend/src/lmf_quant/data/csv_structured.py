"""Structured CSV bars: an explicit column mapping and timestamp rules instead of guessed headers.

Used for sources the platform cannot download (exports from Economatica, Bloomberg, WRDS/CRSP made
by LMF members under their institution's licence; futures files). The file itself is the source:
its SHA-256 identifies it in the lineage and in dataset snapshots, and a copy is kept.

Rules (schema ``lmf-csv-bars-v1``)
* Columns are named in ``CsvSpec.columns``; Date/Open/High/Low/Close/Volume are required; Dividends,
  Splits and Adj Close are optional. Unknown columns are ignored and listed.
* Dates: ``date_format='epoch'`` reads Unix time (s / ms / us by magnitude) in UTC; files without a
  header (``has_header=False``, e.g. Binance klines) name columns by position ('0', '1', ...).
* Dates: a pure date is the session date as written. A timestamp with a UTC offset (``...Z``,
  ``-05:00``) is converted to the listing venue's time zone and its LOCAL date is the session - so a
  US close stamped ``21:00Z`` in winter and ``20:00Z`` in summer (daylight saving) both map to the
  New York date. A timestamp without offset is read in ``CsvSpec.timezone`` (default: the venue's).
* Splits: a ratio (2 = 2-for-1, 0.1 = 1-for-10) or ``a:b`` / ``a/b`` text (``2:1``, ``1:10``). Empty,
  0 or 1 = no split.
* Rows with an invalid date or no close are rejected and reported; nothing is filled; two rows on the
  same session are an error (never "keep the last").
* Prices: ``prices_split_adjusted=False`` (default) means raw prices; they are back-adjusted with the
  Splits column (dividends too), which is the platform's provider basis.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import re
import sys

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from lmf_quant.core.errors import ValidationError
from lmf_quant.core.import_text import no_controls
from lmf_quant.core.numbers import (
    ABSENT_TOKENS,
    NumberFormatError,
    absent_token_counts,
    is_absent_token,
    numeric_cells,
    parse_number,
)
from lmf_quant.data.schema import BAR_COLUMNS

SCHEMA_VERSION = "lmf-csv-bars-v1"


class ColumnMap(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: str = "Date"
    open: str = "Open"
    high: str = "High"
    low: str = "Low"
    close: str = "Close"
    volume: str = "Volume"
    dividends: str | None = "Dividends"
    splits: str | None = "Splits"
    adj_close: str | None = None
    open_interest: str | None = Field(None, description="futures: contracts open at the close")


class CsvSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    columns: ColumnMap = Field(default_factory=ColumnMap)
    date_format: str | None = Field(None, description="strptime format; None = ISO 8601 / pandas inference; "
                                                      "'epoch' = Unix time in s, ms or us (by magnitude), UTC")
    has_header: bool = Field(True, description="False: columns are referred to by position, '0', '1', ...")
    timezone: str | None = Field(None, description="zone of timestamps WITHOUT offset; default = venue zone")
    delimiter: str = ","
    decimal: str = "."
    prices_split_adjusted: bool = Field(False, description="True if prices are already split-adjusted")


def file_sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def epoch_timestamp(v: int) -> pd.Timestamp:
    """Unix time -> UTC timestamp; unit by magnitude: < 1e11 seconds, < 1e14 milliseconds, else
    microseconds (Binance spot archives switched from ms to us on 2025-01-01)."""
    unit = "s" if abs(v) < 10**11 else "ms" if abs(v) < 10**14 else "us"
    return pd.Timestamp(v, unit=unit, tz="UTC")


_RATIO = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*[:/]\s*([0-9]+(?:\.[0-9]+)?)\s*$")


SPLIT_MIN, SPLIT_MAX = 1e-6, 1e6        # a split ratio outside this is not a split (1:1,000,000 / 1,000,000:1): refused, not stored
# bars dated outside this are refused (the runner holds instants as ns timestamps, 1677-2262; same limit as the universe imports)
DATE_MIN_YEAR, DATE_MAX_YEAR = 1800, 2200
DATE_RANGE = f"{DATE_MIN_YEAR}-01-01..{DATE_MAX_YEAR}-12-31"
SPLIT_RANGE = (f"outside [{SPLIT_MIN:g}, {SPLIT_MAX:g}] (not accepted as a split: a currency redenomination or a unit change is "
               "not a split; send the series already in the new unit or currency)")


def _split_cell(value) -> tuple[float | None, str | None]:
    """(ratio, None) or (None, why). Empty / 0 = no split (1.0). Finite, positive and within [SPLIT_MIN, SPLIT_MAX]."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return 1.0, None
    s = str(value).strip()
    if is_absent_token(s):                # "", "-", "NA", "null" ...: no split
        return 1.0, None
    m = _RATIO.match(s)
    try:
        if m:
            a, b = parse_number(m.group(1)), parse_number(m.group(2))
            if a <= 0 or b <= 0:
                return None, f"{s!r}: both terms of a:b must be positive"
            r = a / b
        else:
            r = parse_number(s)           # the grammar of core.numbers: no 1_000, no inf, no underflow to zero
            if r == 0:
                return 1.0, None
            if r < 0:
                return None, f"{s!r}: a split ratio must be positive"
    except NumberFormatError as exc:
        return None, str(exc)
    if not math.isfinite(r) or not SPLIT_MIN <= r <= SPLIT_MAX:
        return None, f"{s!r}: the ratio {r:.10g} is {SPLIT_RANGE}"
    return r, None


def parse_split(value) -> float | None:
    """Split ratio from a number or 'a:b' / 'a/b' text; None if unparseable."""
    return _split_cell(value)[0]


def read_price_csv(content: bytes | str, *, sep: str, header: int | None = 0) -> pd.DataFrame:
    """The cells of a price CSV as text (``dtype=str``, no NA tokens: a cell is what the file says). Everything that made the
    parsers fail with a raw exception is a ValidationError (422): not UTF-8, a control character (NUL), an empty file, a record with
    more fields than the header, unbalanced quotes, an unreadable table."""
    if isinstance(content, bytes):
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValidationError(f"The file is not UTF-8 text (byte {exc.start} is not valid UTF-8); save it as CSV UTF-8.") from None
    else:
        text = content
    no_controls(text, "The file")
    if not text.strip():
        raise ValidationError("CSV is empty (no header line).")
    if len(sep) == 1:
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=sep, strict=True)
        width, start = None, 0
        try:
            for rec in reader:
                start, last = start + 1, reader.line_num
                if not any(c.strip() for c in rec):
                    start = last
                    continue
                width = len(rec) if width is None else width
                if len(rec) > width:
                    raise ValidationError(f"Row {start}: {len(rec)} fields but the header has {width} (a value with a comma "
                                          "or a line break must be in double quotes).")
                start = last
        except csv.Error as exc:
            raise ValidationError(f"Could not read the CSV near line {reader.line_num}: {exc} (check the double quotes).") from None
    try:
        return pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False, header=header)
    except pd.errors.EmptyDataError:
        raise ValidationError("CSV is empty (no header line).") from None
    except (pd.errors.ParserError, ValueError, TypeError, UnicodeError) as exc:
        raise ValidationError(f"Could not read the CSV: {exc}") from None


def split_adjust_checked(bars: pd.DataFrame, adjust) -> pd.DataFrame:
    """``adjust(bars)`` (the split back-adjustment) refused when the ratios make a value non-finite or zero a price that was
    positive: a cumulative ratio beyond the float range must never be stored as inf or 0.0."""
    out = adjust(bars)
    for col in out.columns:
        before, after = bars[col].to_numpy(dtype="float64"), out[col].to_numpy(dtype="float64")
        bad = np.isfinite(before) & ~np.isfinite(after)
        if col != "split_ratio":      # a positive value (price, volume, dividend) never becomes zero or a subnormal (precision lost)
            bad |= np.isfinite(before) & (before > 0) & ~(after >= np.finfo("float64").tiny)
        if bad.any():
            day = bars.index[int(bad.argmax())].date().isoformat()
            raise ValidationError(f"Split adjustment makes '{col}' non-finite, zero or subnormal on {day}: the Splits column holds a "
                                  "cumulative ratio beyond the range of a number (nothing was imported).")
    return out


PRICE_LIKE = ("open", "high", "low", "close", "adj_close")


def parse_structured_csv(content: bytes, spec: CsvSpec, venue_timezone: str) -> tuple[pd.DataFrame, dict]:
    """Canonical daily bars (session dates at 00:00 UTC) and a report (rejected rows, ignored
    columns, timestamp handling). Raises ValidationError on structural problems."""
    raw = read_price_csv(content, sep=spec.delimiter, header=0 if spec.has_header else None)
    raw.columns = [str(c).strip() for c in raw.columns]
    cols = spec.columns
    wanted = {"date": cols.date, "open": cols.open, "high": cols.high, "low": cols.low, "close": cols.close,
              "volume": cols.volume}
    optional = {"dividends": cols.dividends, "split_ratio": cols.splits, "adj_close": cols.adj_close,
                "open_interest": cols.open_interest}
    missing = [f"{k}={v!r}" for k, v in wanted.items() if v not in raw.columns]
    if missing:
        raise ValidationError(f"CSV is missing mapped columns: {', '.join(missing)}. Header: {list(raw.columns)}")
    used = set(wanted.values()) | {v for v in optional.values() if v and v in raw.columns}
    report: dict = {"schema_version": SCHEMA_VERSION, "input_rows": len(raw),
                    "ignored_columns": [c for c in raw.columns if c not in used],
                    "optional_columns_absent": [v for v in optional.values() if v and v not in raw.columns],
                    "rejected_rows": []}

    invalid: list[tuple[str, str, pd.Series]] = []        # (what, column, reasons): a NON-EMPTY cell outside the grammar

    absent_cells: dict[str, dict[str, int]] = {}          # vendor "no value" tokens read as empty, per optional column

    def num(col: str, what: str) -> pd.Series:
        s = raw[col].str.strip()
        if spec.decimal != ".":
            s = s.str.replace(".", "", regex=False).str.replace(spec.decimal, ".", regex=False)
        # an empty cell is NaN (absent); in an OPTIONAL column so is a vendor absent token ("-", "null", "NA"), counted in the
        # report; an invalid one is reported. In the close an absent token is "missing close" (the row is rejected, not counted).
        values, why = numeric_cells(s, ABSENT_TOKENS)
        if what != "close":
            hits = absent_token_counts(raw[col])
            if hits:
                absent_cells[col] = hits
        invalid.append((what, col, why))
        return values

    stamp = raw[cols.date].str.strip()

    def one(s: str):
        try:
            if spec.date_format == "epoch":
                return epoch_timestamp(int(s))
            return pd.to_datetime(s, format=spec.date_format) if spec.date_format else pd.Timestamp(s)
        except (ValueError, TypeError, OverflowError):
            return pd.NaT

    parsed = [one(s) if s else pd.NaT for s in stamp]   # per row: offsets may differ (daylight saving)
    # per row: offset-aware timestamps -> venue local date; naive -> read in spec.timezone / venue zone
    sessions = []
    tz_modes = set()
    out_of_range: dict[int, str] = {}                  # row position -> why (a date outside DATE_RANGE is a rejected row)
    for k, ts in enumerate(parsed):
        if pd.isna(ts):
            sessions.append(pd.NaT)
            continue
        if not DATE_MIN_YEAR - 1 <= ts.year <= DATE_MAX_YEAR + 1:      # far: no zone conversion is attempted
            out_of_range[k] = f"date {stamp.iloc[k]!r} is outside {DATE_RANGE}"
            sessions.append(pd.NaT)
            continue
        if ts.tzinfo is not None:
            day = ts.tz_convert(venue_timezone).tz_localize(None).normalize()
            tz_modes.add("offset-aware timestamps converted to the venue zone")
        elif ts.hour or ts.minute or ts.second:
            local = ts.tz_localize(spec.timezone or venue_timezone).tz_convert(venue_timezone)
            day = local.tz_localize(None).normalize()
            tz_modes.add(f"naive timestamps read in {spec.timezone or venue_timezone}")
        else:
            day = ts.normalize()
            tz_modes.add("dates taken as session dates")
        if not DATE_MIN_YEAR <= day.year <= DATE_MAX_YEAR:
            out_of_range[k] = f"date {stamp.iloc[k]!r} is outside {DATE_RANGE}"
            sessions.append(pd.NaT)
            continue
        sessions.append(day)
    report["timestamps"] = sorted(tz_modes)

    df = pd.DataFrame({"open": num(cols.open, "open"), "high": num(cols.high, "high"), "low": num(cols.low, "low"),
                       "close": num(cols.close, "close"), "volume": num(cols.volume, "volume")})
    df["adj_close"] = num(cols.adj_close, "adj_close") if cols.adj_close and cols.adj_close in raw else float("nan")
    df["dividends"] = (num(cols.dividends, "dividends").fillna(0.0) if cols.dividends and cols.dividends in raw else 0.0)
    split_why = None
    if cols.splits and cols.splits in raw:
        pairs = raw[cols.splits].map(_split_cell)
        df["split_ratio"] = pairs.map(lambda p: p[0] if p[0] is not None else float("nan"))
        hits = absent_token_counts(raw[cols.splits])
        if hits:
            absent_cells[cols.splits] = hits
        split_why = pairs.map(lambda p: p[1])
    else:
        df["split_ratio"] = 1.0
    has_oi = bool(cols.open_interest and cols.open_interest in raw)
    if has_oi:
        df["open_interest"] = num(cols.open_interest, "open_interest")
    session = pd.Series(sessions, index=raw.index)
    bad_cell = pd.Series(False, index=raw.index)
    for _, _, why in invalid:
        bad_cell |= why.notna()
    if split_why is not None:
        bad_cell |= split_why.notna()
    bad = session.isna() | bad_cell | df["close"].isna() | df["split_ratio"].isna() | (df["dividends"] < 0)
    for i in raw.index[bad]:
        reason = None
        if pd.isna(session[i]):
            reason = out_of_range.get(raw.index.get_loc(i), "invalid date")
        else:
            for what, col, why in invalid:
                if pd.notna(why[i]):
                    reason = f"invalid {what} (column '{col}'): {why[i]}"
                    break
            if reason is None and split_why is not None and pd.notna(split_why[i]):
                reason = f"invalid split (column '{cols.splits}'): {split_why[i]}"
        if reason is None:
            reason = ("missing close" if pd.isna(df.at[i, "close"]) else
                      "invalid split" if pd.isna(df.at[i, "split_ratio"]) else "negative dividend")
        report["rejected_rows"].append({"row": int(i) + 2, "reason": reason, "raw": raw.loc[i].to_dict()})
    df, session = df.loc[~bad], session[~bad]
    dup = session[session.duplicated(keep=False)]
    if len(dup):
        days = sorted({d.date().isoformat() for d in dup})
        raise ValidationError(f"CSV has more than one row for session(s) {days[:10]}: fix the file (rows are "
                              "never dropped silently).")
    df.index = pd.DatetimeIndex(session).tz_localize("UTC").rename("ts")
    df = df.sort_index()[BAR_COLUMNS + (["open_interest"] if has_oi else [])].astype("float64")
    report["absent_cells"] = absent_cells
    report["output_rows"] = len(df)
    report["first"] = df.index[0].date().isoformat() if len(df) else None
    report["last"] = df.index[-1].date().isoformat() if len(df) else None
    report["splits"] = int((df["split_ratio"] != 1.0).sum())
    report["dividend_rows"] = int((df["dividends"] > 0).sum())
    return df, report
