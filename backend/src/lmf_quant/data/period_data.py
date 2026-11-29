"""In-period data fingerprint of a run (B4.1.5 audit H1): ``data_snapshot.period_data``.

``dataset_hash`` covers every frame a run read INCLUDING its warm-up history, so two strategies with different warm-ups get
different dataset hashes over the same data, and the hash cannot tell an in-period revision from a longer warm-up. This
records, per input frame the run used (each listing's bars, benchmarks, risk factors, series levels, FX legs, the risk-free
accrual), a content hash of the rows that can act INSIDE the backtest window:

* every row with a timestamp in ``[start_date 00:00 UTC, end_date + 1 day)``, plus
* for an AS-OF series level (a frame whose only column is ``value``: a benchmark / risk-factor series, loaded from the first
  trading bar minus 10 days whatever the warm-up) the last row BEFORE ``start_date``: the observation in force at the start.

Listing bars and FX legs are loaded from the warm-up start, so a row before ``start_date`` exists or not depending on the
strategy's warm-up: only their in-window rows are hashed (otherwise two strategies over identical data would differ). Their
pre-window history is history read by the strategy, covered by the ``warmup`` / ``warmup_history`` / ``dataset`` comparison.

Each hash is ``data.service.dataset_hash`` of that one clipped frame (same key, index and column normalization), so it is
exactly as strict as the dataset hash. Informational: in no hash, never read by the engine, no number of any run changes.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from lmf_quant.data.service import dataset_hash

PERIOD_DATA_VERSION = 1
PERIOD_DATA_RULE = "rows in [start_date, end_date]; as-of series levels also the last row before start_date"


def _utc(index: pd.Index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    return idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")


def clip_to_period(frame: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """The rows of ``frame`` inside ``[start, end]`` and, for an as-of series level (only column ``value``), the last row
    before ``start``."""
    if frame is None or len(frame) == 0:
        return frame.iloc[:0] if frame is not None else pd.DataFrame()
    idx = _utc(frame.index)
    lo, hi = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end + timedelta(days=1), tz="UTC")
    inside = (idx >= lo) & (idx < hi)
    before = idx < lo
    keep = inside.copy()
    if before.any() and list(frame.columns) == ["value"]:
        keep[int(before.nonzero()[0][-1])] = True
    return frame[keep]


def period_data(frames: dict[str, pd.DataFrame], start: date, end: date) -> dict:
    """``{"version", "rule", "start", "end", "inputs": {key: {"hash", "rows"}}}`` over the frames a run read."""
    inputs = {}
    for key in sorted(frames):
        clipped = clip_to_period(frames[key], start, end)
        inputs[key] = {"hash": dataset_hash({key: clipped}), "rows": int(len(clipped))}
    return {"version": PERIOD_DATA_VERSION, "rule": PERIOD_DATA_RULE, "start": start.isoformat(), "end": end.isoformat(),
            "inputs": inputs}
