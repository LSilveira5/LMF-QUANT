"""CSV import.

Required columns (case-insensitive): Date, Open, High, Low, Close, Volume.
Optional: Adj Close, Dividends, Splits / Stock Splits.

The file is never interpolated or gap-filled. Rows with an unparseable date or a missing
close are rejected and reported back to the user.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import ValidationError
from lmf_quant.core.numbers import ABSENT_TOKENS, absent_token_counts, numeric_cells
from lmf_quant.data.csv_structured import (
    DATE_MAX_YEAR,
    DATE_MIN_YEAR,
    DATE_RANGE,
    SPLIT_MAX,
    SPLIT_MIN,
    SPLIT_RANGE,
    read_price_csv,
)
from lmf_quant.data.schema import BAR_COLUMNS, to_session_dates

_ALIASES = {
    "date": "ts",
    "datetime": "ts",
    "timestamp": "ts",
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "adj close": "adj_close",
    "adj_close": "adj_close",
    "adjusted_close": "adj_close",
    "volume": "volume",
    "dividends": "dividends",
    "splits": "split_ratio",
    "stock splits": "split_ratio",
    "split_ratio": "split_ratio",
}
REQUIRED = ["ts", "open", "high", "low", "close", "volume"]


@dataclass
class CSVParseResult:
    bars: pd.DataFrame
    rejected_rows: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def parse_csv(
    content: bytes | str,
    frequency: Frequency = Frequency.D1,
    timezone: str = "UTC",
    date_format: str | None = None,
    decimal: str = ".",
) -> CSVParseResult:
    sep = ";" if decimal == "," else ","
    raw = read_price_csv(content, sep=sep)
    raw.columns = [c.strip() for c in raw.columns]
    rename = {c: _ALIASES[c.lower()] for c in raw.columns if c.lower() in _ALIASES}
    df = raw.rename(columns=rename)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValidationError(
            f"CSV is missing required columns: {missing}. Expected Date,Open,High,Low,Close,Volume."
        )

    result = CSVParseResult(bars=pd.DataFrame())
    ts = pd.to_datetime(df["ts"], format=date_format, errors="coerce")
    raw_cells = df.copy()                                  # the cells as the file has them (for the absent-token count)
    absent_cells: dict[str, dict[str, int]] = {}
    original = {v: k for k, v in rename.items()}          # the column as the file names it
    invalid: list[tuple[str, str, pd.Series]] = []         # (what, column, reasons): a NON-EMPTY cell outside the grammar
    for col in BAR_COLUMNS:
        if col in df:
            values = df[col].str.strip()
            if decimal != ".":
                values = values.str.replace(decimal, ".", regex=False)
            # an empty cell is NaN (absent); in an OPTIONAL column so is a vendor absent token ("-", "null", "NA": main read every
            # unreadable text as absent); an invalid one is reported. In the close an absent token is "missing close".
            df[col], why = numeric_cells(values, ABSENT_TOKENS)
            if col != "close":
                hits = absent_token_counts(raw_cells[col])
                if hits:
                    absent_cells[original.get(col, col)] = hits
            if col == "split_ratio":                        # a positive ratio outside the range of a split is not a split
                out = (df[col] > 0) & ~((df[col] >= SPLIT_MIN) & (df[col] <= SPLIT_MAX))
                neg = df[col] < 0                           # (0 stays "no split"; a negative ratio is not one)
                why = why.where(~out, [f"{v:.10g}: the ratio is {SPLIT_RANGE}" for v in df[col]])
                why = why.where(~neg, [f"{v:g}: a split ratio must be positive" for v in df[col]])
                df.loc[out | neg, col] = float("nan")
            invalid.append((col, original.get(col, col), why))
        else:
            df[col] = float("nan")
    bad_cell = pd.Series(False, index=df.index)
    for _, _, why in invalid:
        bad_cell |= why.notna()

    year = pd.Series(pd.DatetimeIndex(ts).year, index=ts.index)
    far = ts.notna() & ~((year >= DATE_MIN_YEAR) & (year <= DATE_MAX_YEAR))     # a date outside DATE_RANGE: a rejected row
    bad = ts.isna() | far | bad_cell | df["close"].isna()
    for i in df.index[bad]:
        if far[i]:
            reason = f"date {raw_cells.at[i, 'ts']!r} is outside {DATE_RANGE}"
        elif pd.isna(ts[i]):
            reason = "invalid date"
        else:
            reason = next((f"invalid {what} (column '{col}'): {why[i]}" for what, col, why in invalid if pd.notna(why[i])),
                          "missing close")
        result.rejected_rows.append({"row": int(i) + 2, "reason": reason, "raw": raw.loc[i].to_dict()})
    df, ts = df.loc[~bad], ts[~bad]

    if absent_cells:
        listed = "; ".join(f"{c}: " + ", ".join(f"{n} x '{t}'" for t, n in h.items()) for c, h in absent_cells.items())
        result.warnings.append(f"Cells holding an absent-value token were read as empty (absent) in optional columns ({listed}).")
    if "adj_close" not in rename.values():
        result.warnings.append(
            "No adjusted close column: dividends cannot be reinvested for this asset "
            "unless a Dividends column is provided."
        )
    df["dividends"] = df["dividends"].fillna(0.0)
    df["split_ratio"] = df["split_ratio"].where(df["split_ratio"] > 0, 1.0)

    idx = pd.DatetimeIndex(ts)
    if idx.tz is None:
        idx = idx.tz_localize(timezone)
    if frequency.is_intraday:
        idx = idx.tz_convert("UTC").rename("ts")
    else:
        idx = to_session_dates(idx)
    bars = df[BAR_COLUMNS].astype("float64")
    bars.index = idx
    result.bars = bars
    return result
