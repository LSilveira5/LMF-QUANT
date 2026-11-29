"""Stored values that are no observation (rules_v10, B4.0.2): what a run does with them, and what it says. Rules_v0..v9 never come here.

Stored bars (``clean_bars``, on every bar a run loads: assets, benchmarks, risk factors, futures contracts). The stored rows are untouched.

* An infinite open, high, low, close, adjusted close or volume: the bar is WITHHELD (no trade, marked at the last valid price, no
  observation for the criteria). A dividend or split on that bar is not moved to another date, which would invent an ex-date: it is
  named in the warning as not applied.
* A dividend of inf, -inf or NaN: EXCLUDED, read as no dividend. Inf and -inf say there was an event of unknown value, so they are also a
  grave error ``nonfinite_event`` for the listing's own bars (a new run stops; with the permission the value stays excluded, never used).
* A split_ratio of inf, -inf or NaN: EXCLUDED, read as no split (an unrecorded split is what ``scale_break`` looks for).
* A bid, ask or open interest of inf or -inf: EXCLUDED, read as not published. A bid or ask of 0 is left alone: the engine does not fill at
  it, and some sources use it for "not offered".
* NaN that means absent data is not reported. ``close``, ``dividends`` and ``split_ratio`` are NOT NULL columns, so a NaN there can only
  be a stored NaN: always reported. The other columns are nullable and the read path cannot tell NULL from a stored NaN, in the database
  or in a snapshot's parquet, so the rule is the shape: a NaN of open, high, low, volume, bid or ask is reported only when the column has a
  value before AND after it (a column the source never published, or started or stopped publishing, is absent data) and the bar is not
  close-only or complemented from another source, where the absence is known. The bar is kept: the engine and the criteria skip a NaN.

Series observations (``ObservationGuard``, on ``MarketDataService.load_series``, so risk-free, FX, benchmark, risk factor and point-in-time
series alike). A value that is not finite, or impossible for its unit (<= -100% per observation; an exchange rate <= 0), is ISOLATED: the
run reads the series as if the observation had not been published, bit for bit, and names it. Isolation keeps the integrity in every case,
so none stops a run; if nothing valid is left the loaders answer DATA NOT AVAILABLE as for an empty series. The effect, stated in the warning:
a risk-free series accrues nothing for that business day (act/360: the previous rate runs across it), an FX route uses the previous
fixing, an index level is held flat, a series of returns or period changes loses that period in its compounded level.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from lmf_quant.data.fx import FIXING_TIME_UTC
from lmf_quant.data.series import ACCRUAL_UNITS, RETURN_UNITS

WITHHOLDING_COLUMNS = ("open", "high", "low", "close", "adj_close", "volume")
NULLABLE_COLUMNS = ("open", "high", "low", "volume", "bid", "ask")
AS_ABSENT_COLUMNS = ("bid", "ask", "open_interest")
MAX_ROWS = 20       # rows of one listing in a warning (the counts are always complete)


def text_of(value: float) -> str:
    """A number as JSON-safe text."""
    return str(float(value))


def _known_absent(bars: pd.DataFrame) -> np.ndarray:
    """bool per bar: the run knows why values are missing there (close-only stretches, sessions complemented from another source)."""
    dates = set((bars.attrs.get("close_only") or {}).get("dates") or [])
    for c in bars.attrs.get("complemented") or []:
        dates |= set(c.get("dates") or [])
    if not dates:
        return np.zeros(len(bars), dtype=bool)
    return np.array(bars.index.strftime("%Y-%m-%d").isin(dates), dtype=bool)


def _interior(missing: np.ndarray) -> np.ndarray:
    """The True cells with a False cell on each side."""
    valid = np.flatnonzero(~missing)
    out = np.zeros(len(missing), dtype=bool)
    if len(valid):
        out[valid[0]:valid[-1] + 1] = missing[valid[0]:valid[-1] + 1]
    return out


def clean_bars(bars: pd.DataFrame) -> tuple[pd.DataFrame, dict | None]:
    """(the bars a run may use, what was found or None). ``bars`` itself comes back when it is clean. The findings: ``rows`` ({date, columns,
    action, value or events}, action withheld | excluded | recorded), ``counts`` per action, ``grave`` ({type, date, detail})."""
    if bars.empty:
        return bars, None
    days = [t.date().isoformat() for t in bars.index]
    rows: list[dict] = []
    grave: list[dict] = []
    out = bars
    held = [c for c in WITHHOLDING_COLUMNS if c in bars]
    infinite = np.isinf(bars[held].to_numpy(dtype="float64"))
    withhold = infinite.any(axis=1)
    known = _known_absent(bars)

    def edit() -> pd.DataFrame:
        return bars.copy() if out is bars else out

    for c, neutral in (("dividends", 0.0), ("split_ratio", 1.0)):
        if c not in bars:
            continue
        values = bars[c].to_numpy(dtype="float64")
        bad = ~np.isfinite(values) & ~known
        if bad.any():
            out = edit()
            out[c] = np.where(bad, neutral, values)
            for i in np.flatnonzero(bad & ~withhold):
                rows.append({"date": days[i], "columns": [c], "action": "excluded", "value": text_of(values[i])})
            if c == "dividends":
                for i in np.flatnonzero(np.isinf(values) & ~known):
                    grave.append({"type": "nonfinite_event", "date": days[i],
                                  "detail": f"{days[i]} (dividend = {text_of(values[i])}: excluded, its value is unknown)"})
    for c in AS_ABSENT_COLUMNS:
        if c in bars:
            values = bars[c].to_numpy(dtype="float64")
            if np.isinf(values).any():
                out = edit()
                out[c] = np.where(np.isinf(values), np.nan, values)
                for i in np.flatnonzero(np.isinf(values) & ~withhold):
                    rows.append({"date": days[i], "columns": [c], "action": "excluded", "value": text_of(values[i])})
    if "close" in bars:
        for i in np.flatnonzero(np.isnan(bars["close"].to_numpy(dtype="float64")) & ~known):
            rows.append({"date": days[i], "columns": ["close"], "action": "recorded", "value": "nan"})
    for c in NULLABLE_COLUMNS:
        if c in bars:
            for i in np.flatnonzero(_interior(np.isnan(bars[c].to_numpy(dtype="float64"))) & ~known & ~withhold):
                rows.append({"date": days[i], "columns": [c], "action": "recorded", "value": "nan"})
    for i in np.flatnonzero(withhold):
        row = {"date": days[i], "columns": [c for c, b in zip(held, infinite[i], strict=True) if b], "action": "withheld"}
        events = {}
        if "dividends" in bars and bars["dividends"].iloc[i] != 0 and not math.isnan(bars["dividends"].iloc[i]):
            events["dividends"] = text_of(bars["dividends"].iloc[i])
        if "split_ratio" in bars and bars["split_ratio"].iloc[i] not in (0.0, 1.0) and not math.isnan(bars["split_ratio"].iloc[i]):
            events["split_ratio"] = text_of(bars["split_ratio"].iloc[i])
        if events:
            row["events"] = events
        rows.append(row)
    if not rows and not grave:
        return bars, None
    rows.sort(key=lambda r: (r["date"], r["action"], r["columns"]))
    counts = {a: sum(r["action"] == a for r in rows) for a in ("withheld", "excluded", "recorded")}
    return (out[~withhold] if withhold.any() else out), {"rows": rows, "counts": counts, "grave": grave}


def _impossible(row, values: np.ndarray) -> np.ndarray:
    """bool per observation: a finite value its unit cannot hold."""
    unit = getattr(row, "unit", None)
    if unit in ACCRUAL_UNITS or unit == "percent_change":
        return values <= -100.0
    if unit in RETURN_UNITS:
        return values / RETURN_UNITS[unit] <= -1.0
    if getattr(row, "code", None) in FIXING_TIME_UTC:
        return values <= 0.0
    return np.zeros(len(values), dtype=bool)


class ObservationGuard:
    """``MarketDataService.series_filter``: a series frame without its invalid observations. The rows found stay here, with the service,
    because a research cache memoises what is computed from a series: the second cell of a study reads nothing and still has to say it."""

    def __init__(self) -> None:
        self.found: dict[tuple[str, str], dict] = {}

    def __call__(self, row, frame: pd.DataFrame) -> pd.DataFrame:
        values = frame["value"].to_numpy(dtype="float64")
        with np.errstate(invalid="ignore"):
            bad = ~np.isfinite(values) | _impossible(row, values)
        if not bad.any():
            return frame
        code = getattr(row, "code", "?")
        for i in np.flatnonzero(bad):
            day = pd.Timestamp(frame.index[i]).date().isoformat()
            self.found[(code, day)] = {"series": code, "date": day, "value": text_of(values[i]), "unit": getattr(row, "unit", None)}
        return frame[~bad]

    def rows(self, first: str, last: str) -> list[dict]:
        """What was isolated on dates inside the window, in a stable order."""
        return [self.found[k] for k in sorted(self.found) if first <= k[1] <= last]
