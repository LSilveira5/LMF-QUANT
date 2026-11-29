"""Comparison helpers that keep three criteria apart, each named for what it applies.

1. ``assert_identical_bits``: the same representation. Float64 bytes are compared, so NaN == NaN (same payload), -0.0 != 0.0 and a
   1-ulp difference fails. Index, columns, dtypes and shape must be equal too.
2. ``assert_close``: numeric equality under an explicit, mandatory tolerance (no default: the caller states it).
3. ``assert_equivalent``: methodological equivalence, the same result under a stated criterion (a ``key`` function), not the same bits.

pandas' ``check_exact=True`` is NOT criterion 1: it treats -0.0 == 0.0 and ignores NaN payloads.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd


def _fail(what: str, msg: str) -> None:
    raise AssertionError(f"{what + ': ' if what else ''}{msg}")


def _array_bits(x: np.ndarray) -> bytes | None:
    if x.dtype.kind == "f":
        return np.ascontiguousarray(x, dtype="float64").tobytes()
    if x.dtype.kind in "iubmM":
        return np.ascontiguousarray(x).tobytes()
    return None


def _same_cell(p: Any, q: Any) -> bool:
    """The same representation of one object cell: the same type, then the same bits for a float, the same instant and zone for a timestamp.
    1 is not 1.0, True is not 1, None is not NaN, -0.0 is not 0.0, and two NaN payloads differ."""
    if type(p) is not type(q):
        return False
    if isinstance(p, float | np.floating):
        return np.float64(p).tobytes() == np.float64(q).tobytes()
    if isinstance(p, pd.Timestamp):
        return p.value == q.value and str(p.tz) == str(q.tz)
    if isinstance(p, dict):
        return list(p) == list(q) and all(_same_cell(k, m) and _same_cell(p[k], q[m]) for k, m in zip(p, q, strict=True))
    if isinstance(p, list | tuple):
        return len(p) == len(q) and all(_same_cell(a, b) for a, b in zip(p, q, strict=True))
    if isinstance(p, np.ndarray):
        return p.dtype == q.dtype and p.shape == q.shape and p.tobytes() == q.tobytes()
    if p is pd.NA or p is pd.NaT or p is None:
        return p is q
    return bool(p == q)


def _same_labels(a: pd.Index, b: pd.Index, what: str, role: str) -> None:
    if a.dtype != b.dtype or len(a) != len(b) or not a.equals(b) or list(a.names) != list(b.names):
        _fail(what, f"{role} differ ({a.dtype} vs {b.dtype}, {len(a)} vs {len(b)} labels)")
    bits = _array_bits(a.to_numpy())
    if bits is None:
        same = all(_same_cell(p, q) for p, q in zip(a.to_numpy(dtype=object), b.to_numpy(dtype=object), strict=True))
    else:
        same = bits == _array_bits(b.to_numpy())
    if not same:
        _fail(what, f"{role} differ in representation")


def _same_dtype(a: pd.Series, b: pd.Series, what: str) -> None:
    """The pandas dtype, before ``to_numpy`` erases it: category against object, a time zone against another, Float64 against float64."""
    if a.dtype != b.dtype:
        _fail(what, f"dtypes differ ({a.dtype} vs {b.dtype})")


def _values_identical(x: np.ndarray, y: np.ndarray, what: str) -> None:
    if x.dtype != y.dtype or x.shape != y.shape:
        _fail(what, f"dtype/shape differ ({x.dtype}{x.shape} vs {y.dtype}{y.shape})")
    bx, by = _array_bits(x), _array_bits(y)
    if bx is None:
        same = all(_same_cell(p, q) for p, q in zip(x.ravel(), y.ravel(), strict=True))
        if not same:
            _fail(what, "object values differ")
    elif bx != by:
        if x.dtype.kind == "f":
            xf, yf = x.astype("float64").ravel(), y.astype("float64").ravel()
            n = int(np.count_nonzero(xf.view("uint64") != yf.view("uint64")))
            first = int(np.flatnonzero(xf.view("uint64") != yf.view("uint64"))[0])
            _fail(what, f"{n} value(s) differ in bits; first at position {first}: {xf[first]!r} vs {yf[first]!r}")
        _fail(what, "values differ")


def assert_identical_bits(a: Any, b: Any, what: str = "") -> None:
    """Same representation: float64 bytes, index, columns, dtypes (DataFrame, Series, ndarray or float)."""
    if type(a) is not type(b):
        _fail(what, f"types differ ({type(a).__name__} vs {type(b).__name__})")
    if isinstance(a, pd.DataFrame):
        _same_labels(a.index, b.index, what, "index")
        _same_labels(a.columns, b.columns, what, "columns")
        for i, c in enumerate(a.columns):
            _same_dtype(a.iloc[:, i], b.iloc[:, i], f"{what} column {c!r}".strip())
            _values_identical(a.iloc[:, i].to_numpy(), b.iloc[:, i].to_numpy(), f"{what} column {c!r}".strip())
    elif isinstance(a, pd.Series):
        _same_labels(a.index, b.index, what, "index")
        if a.name != b.name:
            _fail(what, f"names differ ({a.name!r} vs {b.name!r})")
        _same_dtype(a, b, what)
        _values_identical(a.to_numpy(), b.to_numpy(), what)
    else:
        _values_identical(np.asarray(a), np.asarray(b), what)


def assert_close(a: Any, b: Any, *, rtol: float, atol: float, what: str = "") -> None:
    """Numeric equality within ``|a - b| <= atol + rtol * |b|``; NaN must sit in the same places, infinities must match."""
    if isinstance(a, pd.DataFrame):
        _same_labels(a.index, b.index, what, "index")
        _same_labels(a.columns, b.columns, what, "columns")
    elif isinstance(a, pd.Series):
        _same_labels(a.index, b.index, what, "index")
    x, y = np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64")
    if x.shape != y.shape:
        _fail(what, f"shapes differ ({x.shape} vs {y.shape})")
    if not np.array_equal(np.isnan(x), np.isnan(y)):
        _fail(what, "NaN positions differ")
    try:
        np.testing.assert_allclose(x, y, rtol=rtol, atol=atol, equal_nan=True)
    except AssertionError as exc:
        _fail(what, f"outside rtol={rtol}, atol={atol}: {str(exc).splitlines()[-3:]}")


def assert_equivalent(a: Any, b: Any, *, key: Callable[[Any], Any], what: str = "") -> None:
    """Methodological equivalence: ``key(a) == key(b)`` (e.g. the same selections, the same metric rounded to a stated precision)."""
    ka, kb = key(a), key(b)
    if ka != kb:
        _fail(what, f"not equivalent under the stated criterion: {ka!r} vs {kb!r}")
