"""``RawPanels``: the raw bars an indicator reads (B4.1.1).

Five T x N float64 panels (open, high, low, close, volume) on one sorted, unique index and the same columns, NaN where
the listing has no value - NEVER forward-filled - and ``present`` (T x N bool): True where the row is a bar (a session) of
that listing.

How the library reads the two (docs/INDICATORS.md, "Missing data"):

* a row with ``present`` False is not a bar of that listing (a weekend of an equity on a calendar shared with crypto, a
  day before the listing starts): it is SKIPPED - it belongs to no window and its output is NaN;
* a row with ``present`` True where an input the indicator reads is NaN is a MISSING BAR: the indicator restarts after it
  (no value until its full warm-up has elapsed on the bars after the hole).

``present`` defaults to "any of the five fields holds something" - a value OR +/-inf (an infinite field is a bar with an
invalid value, i.e. a missing bar, never a non-bar). A caller that knows the listing's calendar passes it explicitly, so
that a data gap on a session day (present, all NaN) is treated as missing instead of skipped.

+/-inf is not a price: it becomes NaN on construction (a missing value). Zero and negative values are kept as given; each
indicator states what it does with them.

Immutable, deeply: the values live in private read-only arrays. ``open`` ... ``volume``, ``present`` and ``field(name)``
return a NEW DataFrame over those arrays at each access (no copy): writing through ``.loc`` / ``.iloc`` / ``to_numpy()``
raises, and replacing a column of the returned frame changes only that frame, never the panels.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

FIELDS = ("open", "high", "low", "close", "volume")


def _raw_values(name: str, frame: pd.DataFrame, index: pd.Index, columns: pd.Index) -> np.ndarray:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"RawPanels.{name}: a pandas DataFrame is required, got {type(frame).__name__}")
    if not frame.index.equals(index) or not frame.columns.equals(columns):
        raise ValueError(f"RawPanels.{name}: index and columns must be exactly those of close")
    return np.array(frame.to_numpy(dtype="float64", na_value=np.nan), dtype="float64", copy=True)


def _frozen(values: np.ndarray) -> np.ndarray:
    values.flags.writeable = False
    return values


class RawPanels:
    """Immutable holder of the raw bars (module notes)."""

    __slots__ = ("_index", "_columns", "_values", "_present")

    def __init__(self, open: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame,
                 volume: pd.DataFrame, present: pd.DataFrame | None = None) -> None:
        if not isinstance(close, pd.DataFrame):
            raise TypeError("RawPanels.close: a pandas DataFrame is required")
        index, columns = close.index, close.columns
        if not index.is_unique or not index.is_monotonic_increasing:
            raise ValueError("RawPanels: the index must be unique and sorted in increasing order")
        if not columns.is_unique:
            raise ValueError("RawPanels: the columns must be unique")
        given = {"open": open, "high": high, "low": low, "close": close, "volume": volume}
        values = {f: _raw_values(f, given[f], index, columns) for f in FIELDS}
        if present is None:
            mask = np.zeros((len(index), len(columns)), dtype=bool)
            for f in FIELDS:
                mask |= ~np.isnan(values[f])                    # BEFORE inf -> NaN: an inf bar is a (missing) bar
        else:
            if (not isinstance(present, pd.DataFrame) or not present.index.equals(index)
                    or not present.columns.equals(columns)):
                raise ValueError("RawPanels.present: a DataFrame with exactly the index and columns of close is required")
            if not all(dt == np.dtype(bool) for dt in present.dtypes):
                raise TypeError("RawPanels.present: every column must be of dtype bool (no NaN)")
            mask = np.array(present.to_numpy(dtype=bool), dtype=bool, copy=True)
            for f in FIELDS:
                if (~np.isnan(values[f]) & ~mask).any():
                    raise ValueError(f"RawPanels: {f} has a value on a row marked as not present (no bar there)")
        for f in FIELDS:
            values[f][np.isinf(values[f])] = np.nan
            _frozen(values[f])
        self._set(index.copy(), columns.copy(), values, _frozen(mask))

    def _set(self, index: pd.Index, columns: pd.Index, values: dict[str, np.ndarray], present: np.ndarray) -> None:
        object.__setattr__(self, "_index", index)
        object.__setattr__(self, "_columns", columns)
        object.__setattr__(self, "_values", values)
        object.__setattr__(self, "_present", present)

    def __setattr__(self, name, value):
        raise AttributeError("RawPanels is immutable")

    def __delattr__(self, name):
        raise AttributeError("RawPanels is immutable")

    @classmethod
    def from_bars(cls, bars: Mapping[str, pd.DataFrame], present: pd.DataFrame | None = None) -> RawPanels:
        """Panels from per-symbol frames with the five columns, on the UNION of their indexes. Nothing is filled: a
        symbol without a row at some label is NaN there (and not present, unless ``present`` says otherwise)."""
        if not bars:
            raise ValueError("RawPanels.from_bars: no symbols")
        index = None
        for frame in bars.values():
            index = frame.index if index is None else index.union(frame.index)
        index = index.sort_values()
        fields = {}
        for f in FIELDS:
            cols = {}
            for sym, frame in bars.items():
                if f not in frame.columns:
                    raise ValueError(f"RawPanels.from_bars: {sym} has no '{f}' column")
                cols[sym] = frame[f].reindex(index)
            fields[f] = pd.DataFrame(cols, index=index)
        return cls(**fields, present=present)

    def _frame(self, values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, index=self._index, columns=self._columns, copy=False)

    @property
    def index(self) -> pd.Index:
        return self._index

    @property
    def columns(self) -> pd.Index:
        return self._columns

    @property
    def open(self) -> pd.DataFrame:
        return self._frame(self._values["open"])

    @property
    def high(self) -> pd.DataFrame:
        return self._frame(self._values["high"])

    @property
    def low(self) -> pd.DataFrame:
        return self._frame(self._values["low"])

    @property
    def close(self) -> pd.DataFrame:
        return self._frame(self._values["close"])

    @property
    def volume(self) -> pd.DataFrame:
        return self._frame(self._values["volume"])

    @property
    def present(self) -> pd.DataFrame:
        return self._frame(self._present)

    def field(self, name: str) -> pd.DataFrame:
        if name not in FIELDS:
            raise ValueError(f"RawPanels: unknown field '{name}' (fields: {', '.join(FIELDS)})")
        return self._frame(self._values[name])

    def values(self, name: str) -> np.ndarray:
        """The read-only T x N float64 array of a field (no copy)."""
        if name not in FIELDS:
            raise ValueError(f"RawPanels: unknown field '{name}' (fields: {', '.join(FIELDS)})")
        return self._values[name]

    def present_values(self) -> np.ndarray:
        """The read-only T x N bool array of ``present`` (no copy)."""
        return self._present

    def truncate(self, end) -> RawPanels:
        """The panels up to and including the label ``end`` (what was known at the close of ``end``)."""
        cut = self._index.slice_indexer(None, end)
        out = object.__new__(RawPanels)
        out._set(self._index[cut], self._columns, {f: v[cut] for f, v in self._values.items()}, self._present[cut])
        return out

    def __repr__(self) -> str:
        return f"RawPanels({len(self._index)} rows x {len(self._columns)} columns)"
