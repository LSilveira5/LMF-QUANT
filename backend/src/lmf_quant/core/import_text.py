"""Text guards shared by the user-file imports (universe CSVs, price CSVs): what a file may not contain, said with its position.

* ``no_controls`` - NUL and the other C0 / C1 control characters anywhere in the file (tab, CR and LF are line / cell syntax).
* ``no_format_chars`` - Unicode format characters (category Cf: bidi overrides U+202E, zero-width spaces U+200B, BOM U+FEFF in
  the middle of a value, soft hyphen ...) in identifiers: symbols, attribute names, sources. They are invisible, so two names that
  look identical are different keys, and a bidi override reorders what a reviewer reads.
* ``no_bidi`` - in FREE TEXT (a value, a note, an evidence) only the bidi controls are refused: the other format characters are
  legitimate there (the zero-width joiner of emoji sequences and of Persian / Indic scripts, variation selectors).
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from lmf_quant.core.errors import ValidationError

CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")      # NUL and the other C0 / C1 controls (tab, CR, LF are allowed)
LINE_BREAKS = re.compile(r"[\r\n\t\x0b\x0c\x85\u2028\u2029]")
BIDI = re.compile(r"[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")


# invisible or blank-looking characters outside category Cf: variation selectors (U+FE00-FE0F, U+E0100-E01EF), the combining grapheme
# joiner U+034F, Mongolian free variation selectors U+180B-180F, Hangul / Khmer fillers (U+115F, U+1160, U+3164, U+FFA0, U+17B4-5),
# the blank braille pattern U+2800 and the Unicode spaces (NBSP, U+1680, U+2000-200A, U+202F, U+205F, U+3000: only the plain space
# is a space in an identifier)
_INVISIBLE_EXTRA = (r"\ufe00-\ufe0f\U000e0100-\U000e01ef\u034f\u180b-\u180f\u115f\u1160\u3164\uffa0\u17b4\u17b5\u2800"
                    r"\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000")


@lru_cache(maxsize=1)
def _format_chars() -> re.Pattern:
    chars = "".join(chr(c) for c in range(0x110000) if unicodedata.category(chr(c)) == "Cf")
    return re.compile("[" + re.escape(chars) + _INVISIBLE_EXTRA + "]")


def _name(ch: str) -> str:
    return f"U+{ord(ch):04X} ({unicodedata.name(ch, 'format character')})"


def no_controls(text: str, what: str) -> None:
    m = CONTROL.search(text)
    if m:
        line = text.count("\n", 0, m.start()) + 1
        raise ValidationError(f"{what}: control character U+{ord(m.group()):04X} at line {line} (a NUL byte or another "
                              "non-printable character); remove it and send the file again.")


def no_format_chars(value: str, where: str, *, single_line: bool = False) -> None:
    """``where`` = e.g. "Row 3, column 'attribute'". ``single_line``: also no tab / line break (a name or a source)."""
    m = _format_chars().search(value)
    if m:
        what = _name(m.group())
    elif single_line and (m := LINE_BREAKS.search(value)):
        what = "a line break or tab"
    else:
        return
    raise ValidationError(f"{where}: {what} is not allowed in an identifier (invisible characters make different keys "
                          "look equal).")


def no_bidi(value: str, where: str) -> None:
    m = BIDI.search(value)
    if m:
        raise ValidationError(f"{where}: bidirectional control {_name(m.group())} is not allowed (it reorders the text a "
                              "reader sees).")
