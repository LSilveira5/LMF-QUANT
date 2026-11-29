"""Number grammar of the platform's user imports (CSV cells typed by hand or exported by a spreadsheet).

``float()`` is not a grammar: it accepts ``1_000``, Arabic-Indic and full-width digits, ``nan`` / ``inf`` and turns ``1e-400`` into
0.0. A user number is accepted only when it matches, in ASCII::

    ^[+-]?(\\d+(\\.\\d*)?|\\.\\d+)([eE][+-]?\\d+)?$        with \\d = [0-9]

The dot is the only decimal separator; there is no thousands separator. The value must also fit a finite float without being
rounded to zero: a magnitude above the largest float is an overflow, a non-zero one below ``sys.float_info.min`` (also a
subnormal) an underflow; true zeros (``0``, ``0.0``, ``0e5``, ``-0``) are +0.0.
"""

from __future__ import annotations

import re
import sys
from decimal import Decimal

GRAMMAR = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_NONFINITE = re.compile(r"[+-]?(?:nan|inf|infinity)", re.IGNORECASE)
_AMBIGUOUS = re.compile(r"[+-]?[1-9][0-9]{0,2}\.[0-9]{3}")      # 1.000, 12.345: pt-BR thousands or a decimal?
_SEPARATORS = frozenset("_.,'\u2019 \u00a0\u202f\u2009\u066b\u066c")
_MIN, _MAX = Decimal(sys.float_info.min), Decimal(sys.float_info.max)
_PARTS = re.compile(r"[+-]?([0-9]*)(?:\.([0-9]*))?(?:[eE]([+-]?[0-9]+))?")

FORMAT, SEPARATOR, NONFINITE, OVERFLOW, UNDERFLOW = "format", "separator", "non_finite", "overflow", "underflow"


class NumberFormatError(ValueError):
    """The text is not a number of the grammar. ``reason`` is one of FORMAT, SEPARATOR, NONFINITE, OVERFLOW, UNDERFLOW."""

    def __init__(self, text: str, reason: str, detail: str):
        super().__init__(detail)
        self.text, self.reason = text, reason


def _clip(text: str, n: int = 40) -> str:
    return repr(text if len(text) <= n else text[:n] + "...")


def looks_numeric(text: str) -> bool:
    """Number-like: digits of any script (Arabic-Indic, full-width ...) with the separators people write (``_ , . ' ’``, spaces),
    an optional sign and exponent, or a non-finite spelling (``nan``, ``-inf``, ``Infinity``). Not a code or a date
    (``PETR4``, ``2020-01``, ``64.10-7``) and not a word (``Energy``)."""
    t = text.strip()
    if _NONFINITE.fullmatch(t):
        return True
    if t[:1] in "+-":
        t = t[1:]
    body, has_exp, exp = t, False, ""
    for k, ch in enumerate(t):
        if ch in "eE":
            body, has_exp, exp = t[:k], True, t[k + 1:]
            break
    if has_exp:
        exp = exp[1:] if exp[:1] in ("+", "-") else exp
        if not exp or not all(c.isdecimal() for c in exp):
            return False
    if not any(c.isdecimal() for c in body):
        return False
    return all(c.isdecimal() or c in _SEPARATORS for c in body)


def is_ambiguous_thousands(text: str) -> bool:
    """``1.000`` / ``12.345`` / ``-1.000``: 1 to 3 digits (not led by zero), a dot and exactly 3 digits - the pt-BR thousands
    form as much as an English decimal. Read as a decimal only when the user says the value is numeric."""
    return _AMBIGUOUS.fullmatch(text) is not None


def parse_number(text: str) -> float:
    """The float of ``text`` by the grammar above, or NumberFormatError whose message says why (never float()'s leniency)."""
    if not isinstance(text, str):
        raise NumberFormatError(str(text), FORMAT, f"{_clip(str(text))} is not text")
    if text != text.strip():
        raise NumberFormatError(text, FORMAT, f"{_clip(text)} has leading or trailing whitespace")
    if _NONFINITE.fullmatch(text):
        raise NumberFormatError(text, NONFINITE, f"{_clip(text)} is not a finite number (nan / inf are not accepted)")
    if not GRAMMAR.fullmatch(text):
        if looks_numeric(text):
            raise NumberFormatError(text, SEPARATOR, f"{_clip(text)} uses a thousands separator, a decimal comma, spaces or "
                                    "non-ASCII digits; write the number with ASCII digits and a dot as the only decimal "
                                    "separator (1234.5)")
        raise NumberFormatError(text, FORMAT, f"{_clip(text)} is not a number (expected e.g. 12, -3.5, .5, 1.5e-3)")
    ip, fp, ex = _PARTS.fullmatch(text).groups()
    digits = (ip or "") + (fp or "")
    if not digits.strip("0"):
        return 0.0                                              # 0, 0.0, -0, 0e5 and 0e999999999999: a true zero
    adjusted = len(ip or "") - 1 - (len(digits) - len(digits.lstrip("0")))       # exponent of the leading digit
    exp_digits = (ex or "0").lstrip("+-").lstrip("0")
    if len(exp_digits) > 12:                                    # beyond any float (and Decimal's own range): sign decides
        adjusted = 10**13 if not (ex or "").startswith("-") else -(10**13)
    else:
        adjusted += int(ex or "0")
    if adjusted > 308:
        raise NumberFormatError(text, OVERFLOW, f"{_clip(text)} is too large: overflow (above {sys.float_info.max:.4e})")
    if adjusted < -308:
        raise NumberFormatError(text, UNDERFLOW, f"{_clip(text)} is too small: underflow (non-zero below "
                                f"{sys.float_info.min:.4e}, it would be stored as 0 or a subnormal)")
    d = Decimal(text)                                           # |exponent| <= 308 + the digits: exact, within Decimal's range
    mag = d.copy_abs()                                          # (abs() would round to the context precision)
    if mag > _MAX:
        raise NumberFormatError(text, OVERFLOW, f"{_clip(text)} is too large: overflow (above {sys.float_info.max:.4e})")
    if mag < _MIN:
        raise NumberFormatError(text, UNDERFLOW, f"{_clip(text)} is too small: underflow (non-zero below "
                                f"{sys.float_info.min:.4e}, it would be stored as 0 or a subnormal)")
    value = float(d)
    if value in (float("inf"), float("-inf")):                  # rounds above the largest float
        raise NumberFormatError(text, OVERFLOW, f"{_clip(text)} is too large: overflow (above {sys.float_info.max:.4e})")
    return value


# Tokens a data vendor writes for "no value" (pandas' own NA list, case-insensitive, plus the dash and dot of terminal exports):
# a spreadsheet / vendor export is full of them in optional columns, and they have always meant "absent" there
ABSENT_TOKENS = frozenset({"", "-", "--", "---", ".", "na", "n/a", "#n/a", "#na", "#n/a n/a", "<na>", "null", "nan", "-nan",
                           "none", "n.a.", "1.#ind", "-1.#ind", "1.#qnan", "-1.#qnan", "#n/d", "n/d"})


def is_absent_token(text) -> bool:
    return text is None or (isinstance(text, float) and text != text) or str(text).strip().lower() in ABSENT_TOKENS


def numeric_cells(cells, absent=None):
    """(values, reasons) of a Series of text cells. A cell is EMPTY (blank or missing: value NaN, no reason - the caller says
    what absent means), a number of the grammar (the value is what ``pd.to_numeric`` gives it, bit for bit, unless pandas
    disagrees with the exact value beyond the last digits - a long mantissa such as ``0.000...1e401`` - when the exact one
    wins) or INVALID (value NaN and ``reasons`` holds ``parse_number``'s message): non-finite, overflow, underflow to zero or
    subnormal, ``1_000``, non-ASCII digits, ``1.5M``, any other text. Never an artificial number (inf, 0.0).
    ``absent``: a set of lower-case tokens read as an empty cell (``ABSENT_TOKENS`` for a vendor export's optional column)."""
    import pandas as pd

    s = cells.where(cells.notna(), "").astype(str).str.strip()
    reason: dict[str, str | None] = {}
    exact: dict[str, float] = {}
    for text in s.unique():
        if text == "" or (absent is not None and text.lower() in absent):
            continue
        try:
            exact[text] = parse_number(text)
            reason[text] = None
        except NumberFormatError as exc:
            reason[text] = str(exc)
    reasons = s.map(reason)                                     # NaN for an empty / absent cell (not in the dict)
    reasons = reasons.where(reasons.notna(), None).astype(object)
    ok = (s != "") & reasons.isna() & s.isin(exact)
    values = pd.to_numeric(s.where(ok), errors="coerce")
    if exact:
        keys = list(exact)
        via_pandas = pd.to_numeric(pd.Series(keys), errors="coerce").to_numpy(dtype="float64")
        wrong = {k: exact[k] for k, p in zip(keys, via_pandas, strict=True)
                 if not (p == exact[k] or abs(p - exact[k]) <= 1e-12 * abs(exact[k]))}
        if wrong:
            fixed = s.map(wrong)
            values = values.where(fixed.isna(), fixed)
    return values, reasons


def absent_token_counts(cells, absent=ABSENT_TOKENS) -> dict[str, int]:
    """How many cells of a text Series hold each NON-EMPTY absent token (``{"-": 3, "null": 1}``)."""
    s = cells.where(cells.notna(), "").astype(str).str.strip()
    hits = s[s.str.lower().isin(absent) & (s != "")]
    return {str(k): int(v) for k, v in hits.value_counts().items()}


def strict_numeric(values):
    """The values of ``numeric_cells``: NaN for an empty or invalid cell (use ``numeric_cells`` to tell them apart)."""
    return numeric_cells(values)[0]


def invalid_cell_reason(text: str) -> str | None:
    """Why a non-empty cell is not a number of the grammar (``parse_number``'s message), None if it is one or is empty."""
    if text.strip() == "":
        return None
    try:
        parse_number(text)
    except NumberFormatError as exc:
        return str(exc)
    return None


def first_non_finite(obj, path: str = "") -> str | None:
    """The path of the first NaN / +-inf float inside a JSON-like structure (dict / list / tuple), or None. JSON bodies can carry
    ``NaN`` / ``Infinity`` (Python's decoder reads them); no config field means them, and a response cannot hold them."""
    stack = [(obj, path)]
    while stack:
        cur, p = stack.pop()
        if isinstance(cur, float):
            if cur != cur or cur in (float("inf"), float("-inf")):
                return p or "<value>"
        elif isinstance(cur, dict):
            stack.extend((v, f"{p}.{k}" if p else str(k)) for k, v in reversed(list(cur.items())))
        elif isinstance(cur, (list, tuple)):
            stack.extend((v, f"{p}[{i}]") for i, v in reversed(list(enumerate(cur))))
    return None


def json_safe(obj):
    """``obj`` with every non-finite float replaced by its text (``"NaN"``, ``"Infinity"``): for error bodies that echo the input.
    Iterative and without a depth cap (a deep structure must not overflow the stack of the error path itself)."""

    def fix(x):
        if isinstance(x, float) and (x != x or x in (float("inf"), float("-inf"))):
            return "NaN" if x != x else ("Infinity" if x > 0 else "-Infinity")
        return x

    def shell(x):
        return {} if isinstance(x, dict) else [] if isinstance(x, (list, tuple)) else fix(x)

    root = shell(obj)
    stack = [(obj, root)] if isinstance(root, (dict, list)) else []
    while stack:
        src, dst = stack.pop()
        items = src.items() if isinstance(src, dict) else enumerate(src)
        for k, v in items:
            child = shell(v)
            if isinstance(dst, dict):
                dst[k] = child
            else:
                dst.append(child)
            if isinstance(child, (dict, list)):
                stack.append((v, child))
    return root
