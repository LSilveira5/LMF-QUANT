"""Normalization into the canonical bar format (see data.schema).

Normalization never invents data: it sorts, removes exact duplicate timestamps and rows
without a close (a bar without close is not a bar: providers emit such rows for sessions that
are not consolidated yet), and reports what it did. Other missing fields (e.g. open) are left
as NaN for the quality report to flag.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandas as pd

from lmf_quant.data.schema import BAR_COLUMNS, OPTIONAL_COLUMNS, PRICE_COLUMNS


@dataclass
class NormalizationReport:
    input_rows: int
    output_rows: int
    duplicates_removed: int
    empty_rows_removed: int
    was_unsorted: bool
    incomplete_timestamps: list[str] = field(default_factory=list)  # removed rows without close

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_bars(df: pd.DataFrame) -> tuple[pd.DataFrame, NormalizationReport]:
    n_in = len(df)
    out = df.copy()
    for col in BAR_COLUMNS:
        if col not in out:
            out[col] = float("nan")
    keep = BAR_COLUMNS + [c for c in OPTIONAL_COLUMNS if c in out.columns]
    out = out[keep].astype("float64")

    idx = pd.DatetimeIndex(out.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    out.index = idx.rename("ts")

    was_unsorted = not out.index.is_monotonic_increasing
    out = out.sort_index(kind="stable")

    dup_mask = out.index.duplicated(keep="last")
    duplicates = int(dup_mask.sum())
    out = out[~dup_mask]

    empty_mask = out[PRICE_COLUMNS].isna().all(axis=1)
    no_close = out["close"].isna() & ~empty_mask
    incomplete = [ts.isoformat() for ts in out.index[no_close]]
    empty = int(empty_mask.sum())
    out = out[~(empty_mask | no_close)]

    out["dividends"] = out["dividends"].fillna(0.0)
    out["split_ratio"] = out["split_ratio"].fillna(1.0)

    return out, NormalizationReport(
        input_rows=n_in,
        output_rows=len(out),
        duplicates_removed=duplicates,
        empty_rows_removed=empty,
        was_unsorted=was_unsorted,
        incomplete_timestamps=incomplete,
    )
