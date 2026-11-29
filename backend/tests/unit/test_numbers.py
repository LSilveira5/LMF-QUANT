"""core.numbers: the number grammar of the user imports (B4.0.2 A6). ASCII, a dot, finite, no underflow to zero."""

from __future__ import annotations

import csv
import io
import sys

import pytest

from lmf_quant.core import numbers as n

OK = [
    ("0", 0.0), ("0.0", 0.0), ("0e5", 0.0), ("-0", 0.0), ("+0", 0.0), ("0e999999999999999999999", 0.0), ("-0.000", 0.0),
    ("5", 5.0), ("+5", 5.0), ("-5", -5.0), ("007", 7.0), ("1e6", 1e6), ("1E6", 1e6), ("1.5E-3", 0.0015), ("1.5e+3", 1500.0),
    (".5", 0.5), ("5.", 5.0), ("-.5", -0.5), ("1.000", 1.0), ("1234.5", 1234.5),
    (str(sys.float_info.max), sys.float_info.max), (str(sys.float_info.min), sys.float_info.min),
    ("1e308", 1e308), ("2.2250738585072014e-308", sys.float_info.min), ("0." + "0" * 300 + "1" + "0" * 20, 1e-301),
]


@pytest.mark.parametrize("text,expected", OK)
def test_accepted(text, expected):
    got = n.parse_number(text)
    assert got == expected and isinstance(got, float)
    assert str(got) != "-0.0"                 # a true zero is +0.0


REJECTED = [
    # (text, reason)
    ("1_000", n.SEPARATOR), ("1,5", n.SEPARATOR), ("1.000,50", n.SEPARATOR), ("1 000", n.SEPARATOR), ("1'000", n.SEPARATOR),
    ("1’000", n.SEPARATOR), ("1 000", n.SEPARATOR),
    ("١٢٣", n.SEPARATOR),                        # Arabic-Indic digits
    ("۱۲", n.SEPARATOR),                              # extended Arabic-Indic
    ("１２３", n.SEPARATOR),                        # full-width
    ("1٫5", n.SEPARATOR),                                  # Arabic decimal separator
    ("nan", n.NONFINITE), ("NaN", n.NONFINITE), ("-nan", n.NONFINITE), ("inf", n.NONFINITE), ("-inf", n.NONFINITE),
    ("+Inf", n.NONFINITE), ("Infinity", n.NONFINITE), ("-INFINITY", n.NONFINITE),
    ("1e400", n.OVERFLOW), ("-1e400", n.OVERFLOW), ("1e309", n.OVERFLOW), ("9" * 400, n.OVERFLOW),
    ("1e99999999999999999999999", n.OVERFLOW), ("1.797693134862316e308", n.OVERFLOW),
    ("1e-400", n.UNDERFLOW), ("1e-320", n.UNDERFLOW), ("-1e-320", n.UNDERFLOW), ("5e-324", n.UNDERFLOW),
    ("2.2250738585072013e-308", n.UNDERFLOW), ("1e-99999999999999999999999", n.UNDERFLOW),
    ("0." + "0" * 400 + "1", n.UNDERFLOW),
    ("", n.FORMAT), (" ", n.FORMAT), (" 5", n.FORMAT), ("5 ", n.FORMAT), ("5\n", n.FORMAT), ("--5", n.FORMAT),
    ("+-5", n.FORMAT), (".", n.FORMAT), ("+", n.FORMAT), ("e5", n.FORMAT), ("5e", n.FORMAT), ("5e+", n.FORMAT),
    ("1.2.3", n.SEPARATOR), ("0x10", n.FORMAT), ("1f", n.FORMAT), ("PETR4", n.FORMAT), ("Energy", n.FORMAT),
    ("64.10-7", n.FORMAT), ("2020-01", n.FORMAT), ("5%", n.FORMAT), ("R$ 5", n.FORMAT), ("1e5.5", n.FORMAT),
]


@pytest.mark.parametrize("text,reason", REJECTED)
def test_rejected_with_a_distinct_reason(text, reason):
    with pytest.raises(n.NumberFormatError) as exc:
        n.parse_number(text)
    assert exc.value.reason == reason
    assert isinstance(exc.value, ValueError)


def test_the_reasons_have_distinct_messages():
    msg = {r: str(pytest.raises(n.NumberFormatError, n.parse_number, t).value) for t, r in
           (("1e400", n.OVERFLOW), ("1e-400", n.UNDERFLOW), ("nan", n.NONFINITE), ("1_000", n.SEPARATOR), ("abc", n.FORMAT))}
    assert len(set(msg.values())) == 5
    assert "overflow" in msg[n.OVERFLOW] and "underflow" in msg[n.UNDERFLOW] and "finite" in msg[n.NONFINITE]
    assert "separator" in msg[n.SEPARATOR]


def test_float_would_have_accepted_what_the_grammar_refuses():
    """The reason for the module: float() reads these (and 1e-400 as a silent zero)."""
    for text in ("1_000", "١٢٣", "１２", "nan", "inf", " 5 ", "1e-400"):
        float(text)
        with pytest.raises(n.NumberFormatError):
            n.parse_number(text)
    assert float("1e-400") == 0.0


@pytest.mark.parametrize("text", ["1_000", "1,5", "1.000,50", "1 000", "1'000", "١٢٣", "１２３",
                                  "nan", "-inf", "Infinity", "1.5", "5", "-5", "1e6", "1.2.3", "+1,5e3", " 1 000", "1٫5"])
def test_looks_numeric(text):
    assert n.looks_numeric(text)


@pytest.mark.parametrize("text", ["64.10-7", "PETR4", "Energy", "2020-01", "", " ", "-", "e5", "5e", "n/a", "AA", "1-2", "12:30",
                                  "5%", "R$ 5", "A1", "1a"])
def test_does_not_look_numeric(text):
    assert not n.looks_numeric(text)


@pytest.mark.parametrize("text", ["1.000", "12.345", "-1.000", "+1.000", "999.999", "100.000"])
def test_ambiguous_thousands(text):
    assert n.is_ambiguous_thousands(text)


@pytest.mark.parametrize("text", ["0.500", "1.00", "1.0000", "1000.000", "1.5", "1,000", "1.000e3", "01.000", "1000", "0.000"])
def test_not_ambiguous(text):
    assert not n.is_ambiguous_thousands(text)


# --- the direct user price imports (csv_structured, csv_provider) refuse what float()/pandas turn into artificial numbers ------------

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lmf_quant.data.csv_structured import ColumnMap, CsvSpec, parse_split, parse_structured_csv  # noqa: E402
from lmf_quant.data.providers.csv_provider import parse_csv  # noqa: E402

PRICE_VALID = ["5", "+5", "-5", "1e5", "1E5", ".5", "5.", "1.5e-3", "007", "0", "0.0", "123456789.123456789", "1e308",
               "0.1", "10.25"]
PRICE_ARTIFICIAL = ["inf", "-inf", "Infinity", "1e400", "-1e400", "1e-400", "1e-320", "nan", "1_000", "١٢", "abc", ""]


def test_strict_numeric_equals_pandas_on_valid_cells_and_nan_on_the_rest():
    s = pd.Series(PRICE_VALID + PRICE_ARTIFICIAL)
    got, ref = n.strict_numeric(s), pd.to_numeric(s, errors="coerce")
    k = len(PRICE_VALID)
    assert got.iloc[:k].tolist() == ref.iloc[:k].tolist()                                   # byte-identical values
    assert np.array_equal(np.signbit(got.iloc[:k].to_numpy()), np.signbit(ref.iloc[:k].to_numpy()))
    assert got.iloc[k:].isna().all()
    assert ref.iloc[k:].notna().sum() >= 5                                                  # pandas alone made inf / 0.0 here


def _bars(rows, **kw):
    head = "Date,Open,High,Low,Close,Volume,Dividends,Splits\n"
    return parse_structured_csv((head + "\n".join(rows) + "\n").encode(), CsvSpec(**kw), "America/New_York")


@pytest.mark.parametrize("cell", ["inf", "-inf", "Infinity", "1e400", "1e-400", "1e-320", "1_000"])
def test_structured_import_rejects_an_artificial_close_with_the_row_and_column(cell):
    bars, rep = _bars(["2024-06-10,1,1,1,2,1,,", f"2024-06-11,1,1,1,{cell},1,,"])
    assert bars["close"].tolist() == [2.0]
    (rej,) = rep["rejected_rows"]
    assert rej["row"] == 3 and rej["raw"]["Close"] == cell
    assert "Close" in rej["reason"] and ("missing" not in rej["reason"] or cell == "nan")


def test_structured_import_never_stores_inf_or_zero_from_other_columns():
    bars, rep = _bars(["2024-06-10,1e400,1,1,2,1,,"])
    assert bars.empty and rep["rejected_rows"][0]["reason"].startswith("invalid open (column 'Open')")


def test_structured_import_valid_forms_and_decimal_comma_are_unchanged():
    bars, rep = _bars(["2024-06-10,+5,.5,5.,1e1,1E3,0.5,2"])
    assert bars.iloc[0][["open", "high", "low", "close", "volume", "dividends", "split_ratio"]].tolist() == [5, .5, 5, 10, 1000, .5, 2]
    spec = dict(columns=ColumnMap(date="D", open="O", high="H", low="L", close="C", volume="V"), delimiter=";", decimal=",")
    bars, rep = parse_structured_csv(b"D;O;H;L;C;V\n2024-06-10;1.010,50;1.020;1.000,25;1.015,25;1e3\n2024-06-11;1;1;1;inf;1\n",
                                     CsvSpec(**spec), "America/New_York")
    assert bars["close"].tolist() == [1015.25] and bars["open"].tolist() == [1010.5] and len(rep["rejected_rows"]) == 1


@pytest.mark.parametrize("raw,ratio", [("2", 2.0), ("2:1", 2.0), ("1:10", 0.1), ("+2", 2.0), (".5", 0.5), ("1e1", 10.0),
                                       ("", 1.0), ("0", 1.0), ("-2", None), ("inf", None), ("Infinity", None), ("1e400", None),
                                       ("1e-400", None), ("1e-320", None), ("1_000", None), ("١٢", None),
                                       ("١:٢", None), ("1e400:1", None), ("0:1", None), ("1:0", None)])
def test_split_ratio_refuses_what_float_turned_into_numbers(raw, ratio):
    assert parse_split(raw) == (pytest.approx(ratio) if ratio is not None else None)


def test_split_ratio_artificial_value_rejects_the_row_as_invalid_split():
    _, rep = _bars(["2024-06-10,1,1,1,1,1,,2", "2024-06-11,1,1,1,1,1,,1e-400", "2024-06-12,1,1,1,1,1,,inf"])
    assert [r["reason"][:31] for r in rep["rejected_rows"]] == ["invalid split (column 'Splits')"] * 2


def test_provider_csv_import_does_not_store_inf_or_underflowed_zero():
    text = "Date,Open,High,Low,Close,Volume\n2024-01-02,1,1,1,2,100\n2024-01-03,1,1,1,inf,100\n2024-01-04,1,1,1,1e-400,100\n" \
           "2024-01-05,1e400,1,1,3,1e-400\n2024-01-08,+5,.5,5.,1e1,1E3\n"
    res = parse_csv(text, timezone="UTC")
    assert res.bars["close"].tolist() == [2.0, 10.0]
    assert not np.isinf(res.bars.to_numpy()).any() and not res.bars[["open", "volume"]].isna().any().any()
    assert [r["row"] for r in res.rejected_rows] == [3, 4, 5]
    assert [r["reason"][:22] for r in res.rejected_rows] == ["invalid close (column ", "invalid close (column ", "invalid open (column '"]


# --- B4.0.2 audit fixes: F2 exponents, F3 every numeric column, F4 split bounds, F8 structure, F18 reasons, F19 text -------------------

from lmf_quant.core.errors import ValidationError  # noqa: E402
from lmf_quant.core.import_text import no_bidi, no_format_chars  # noqa: E402
from lmf_quant.data.adjustments import split_adjust  # noqa: E402
from lmf_quant.data.csv_structured import SPLIT_MAX, SPLIT_MIN, split_adjust_checked  # noqa: E402

BIG_EXPONENTS = ["1e309", "1e1000", "1e99999", "1e999999", "1e1000000", "1e1000001", "1e9999999", "1e99999999", "1e999999999",
                 "1e9999999999", "1e999999999999", "1e9999999999999", "1e999999999999999999", "1e9999999999999999999",
                 "1e" + "9" * 50, "1e" + "9" * 5000, "1e+" + "0" * 50 + "400", "9" * 400 + "e99999999", ".1e1000001"]


@pytest.mark.parametrize("text", BIG_EXPONENTS)
def test_f2_huge_exponents_are_an_overflow_never_a_raw_exception(text):
    for sign in ("", "-", "+"):
        with pytest.raises(n.NumberFormatError) as exc:
            n.parse_number(sign + text)
        assert exc.value.reason == n.OVERFLOW


@pytest.mark.parametrize("text", ["1e-309", "1e-1000", "1e-1000000", "1e-1000001", "1e-9999999", "1e-999999999", "1e-999999999999",
                                  "1e-999999999999999999", "1e-9999999999999999999", "1e-" + "9" * 5000, "0." + "0" * 400 + "1e-99999999999",
                                  "9e-99999999", "5e-324"])
def test_f2_huge_negative_exponents_are_an_underflow(text):
    for sign in ("", "-"):
        with pytest.raises(n.NumberFormatError) as exc:
            n.parse_number(sign + text)
        assert exc.value.reason == n.UNDERFLOW


@pytest.mark.parametrize("text,value", [("0e1000000", 0.0), ("0e" + "9" * 5000, 0.0), ("0.000e-99999999999", 0.0),
                                        ("1e0", 1.0), ("1e+0000000000000000000000000000000005", 1e5), ("0.0001e4", 1.0),
                                        ("1e308", 1e308), ("1e-307", 1e-307), ("10000e-4", 1.0), ("0.00001e5", 1.0)])
def test_f2_exponent_forms_inside_the_range_still_parse(text, value):
    assert n.parse_number(text) == value


def test_f2_the_boundaries_are_exact():
    assert n.parse_number("1.7976931348623157e308") == sys.float_info.max
    with pytest.raises(n.NumberFormatError):
        n.parse_number("1.7976931348623159e308")
    assert n.parse_number("2.2250738585072014e-308") == sys.float_info.min
    with pytest.raises(n.NumberFormatError):
        n.parse_number("2.2250738585072013e-308")


F3_COLUMNS = ["Open", "High", "Low", "Close", "Volume", "Adj", "Div", "OI"]
F3_CELLS = ["inf", "-inf", "1e999", "1e1000000", "1e-400", "1e-320", "1_000", "abc", "1,5", "١"]


def _full(cell, column):
    row = {"Date": "2024-06-11", "Open": "1", "High": "1", "Low": "1", "Close": "1", "Volume": "1", "Adj": "1", "Div": "0", "OI": "1",
           "Sp": "1"}
    ok = dict(row, Date="2024-06-10")
    row[column] = cell
    spec = CsvSpec(columns=ColumnMap(date="Date", open="Open", high="High", low="Low", close="Close", volume="Volume",
                                     adj_close="Adj", dividends="Div", splits="Sp", open_interest="OI"))
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows([list(row), list(ok.values()), list(row.values())])
    return parse_structured_csv(out.getvalue().encode(), spec, "America/New_York")


@pytest.mark.parametrize("column", F3_COLUMNS + ["Sp"])
@pytest.mark.parametrize("cell", F3_CELLS)
def test_f3_a_non_empty_invalid_cell_rejects_its_row_in_every_numeric_column(column, cell):
    bars, rep = _full(cell, column)
    assert len(bars) == 1 and not np.isinf(bars.to_numpy()).any()
    (rej,) = rep["rejected_rows"]
    assert rej["row"] == 3 and f"column '{column}'" in rej["reason"] and rej["reason"].startswith("invalid ")
    assert rej["raw"][column] == cell


@pytest.mark.parametrize("column,absent", [("Open", None), ("Adj", None), ("Div", 0.0), ("Sp", 1.0), ("OI", None), ("Volume", None)])
def test_f3_an_empty_cell_keeps_its_meaning(column, absent):
    bars, rep = _full("", column)
    assert len(bars) == 2 and rep["rejected_rows"] == []
    col = {"Open": "open", "Adj": "adj_close", "Div": "dividends", "Sp": "split_ratio", "OI": "open_interest", "Volume": "volume"}[column]
    got = bars[col].iloc[1]
    assert (got == absent) if absent is not None else np.isnan(got)


def test_f3_the_legacy_route_rejects_the_same_cells_with_the_same_reasons():
    head = "Date,Open,High,Low,Close,Volume,Dividends,Splits\n"
    for col, k in (("Open", 1), ("Close", 4), ("Volume", 5), ("Dividends", 6), ("Splits", 7)):
        for cell in ("inf", "1e999", "1_000", "1e-400"):
            cells = ["2024-06-11", "1", "1", "1", "1", "1", "0", "1"]
            cells[k] = cell
            res = parse_csv(head + "2024-06-10,1,1,1,1,1,0,1\n" + ",".join(cells) + "\n", timezone="UTC")
            assert len(res.bars) == 1 and not np.isinf(res.bars.to_numpy()).any(), (col, cell)
            (rej,) = res.rejected_rows
            assert rej["reason"].startswith("invalid ") and f"column '{col}'" in rej["reason"], (col, cell, rej["reason"])
    res = parse_csv(head + "2024-06-10,1,1,1,,1,,\n", timezone="UTC")                        # empty close: still "missing close"
    assert res.rejected_rows[0]["reason"] == "missing close"
    res = parse_csv(head + "2024-06-10,1,1,1,2,1,,\n", timezone="UTC")                       # empty dividends / splits: 0 / 1
    assert res.bars["dividends"].iloc[0] == 0.0 and res.bars["split_ratio"].iloc[0] == 1.0


def test_f18_legacy_and_structured_give_the_same_reason_for_the_same_close():
    for cell in ("inf", "1e-400", "1_000"):
        legacy = parse_csv("Date,Open,High,Low,Close,Volume\n2024-06-10,1,1,1," + cell + ",1\n", timezone="UTC").rejected_rows[0]["reason"]
        _, rep = _bars([f"2024-06-10,1,1,1,{cell},1,,"])
        struct = rep["rejected_rows"][0]["reason"]
        assert legacy == struct and legacy.startswith("invalid close (column 'Close')")


@pytest.mark.parametrize("raw", ["999" + "9" * 305 + ":0.1", "1:" + "9" * 308, "0.0000001:" + "9" * 308, "1e308:1e-10", "1e7", "1e-7",
                                 "1e6:1e-1", "1:1e7", "1e-7:1", "9" * 309 + ":1", "1e400:1", "0:5", "5:0"])
def test_f4_a_split_that_is_not_finite_or_outside_the_bounds_is_refused(raw):
    assert parse_split(raw) is None


@pytest.mark.parametrize("raw,ratio", [("1e6", 1e6), ("1e-6", 1e-6), ("1000:1", 1000.0), ("1:1000", 0.001), ("2", 2.0), ("1:2", 0.5)])
def test_f4_real_ratios_inside_the_bounds_stay(raw, ratio):
    assert SPLIT_MIN <= ratio <= SPLIT_MAX and parse_split(raw) == pytest.approx(ratio)


def test_f4_the_structured_import_rejects_a_huge_ratio_row_and_never_stores_its_numbers():
    bars, rep = _bars(["2024-06-10,10,10,10,10,100,,1", "2024-06-11,10,10,10,10,100,," + "9" * 308 + ":0.1"])
    assert len(bars) == 1 and rep["rejected_rows"][0]["reason"].startswith("invalid split (column 'Splits')")
    assert not np.isinf(bars.to_numpy()).any() and bars["split_ratio"].tolist() == [1.0]


def test_f4_split_adjust_is_refused_when_cumulative_ratios_leave_the_float_range():
    idx = pd.date_range("2020-01-01", periods=60, tz="UTC")
    bars = pd.DataFrame({"open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "adj_close": 10.0, "volume": 100.0, "dividends": 0.0,
                         "split_ratio": 1e6}, index=idx)                         # 60 splits of 1e6: the cumulative ratio is 1e354
    with pytest.raises(ValidationError, match="Split adjustment makes"):
        split_adjust_checked(bars, split_adjust)
    ok = bars.iloc[:5].copy()
    pd.testing.assert_frame_equal(split_adjust_checked(ok, split_adjust), split_adjust(ok))      # a normal one is unchanged


def test_f8_the_price_csv_structure_is_a_422_on_both_routes():
    h = b"Date,Open,High,Low,Close,Volume\n"
    junk = {"binary": bytes(range(256)) * 5, "empty": b"", "blank": b"\n\n", "ragged": h + b"2020-01-02,1,1,1,1,1,1,1,1\n",
            "quote": h + b'"2020-01-02,1,1,1,1,1\n', "nul": h + b"2020-01-02,1,1,1,1\x00,1\n",
            "latin1": h + "2020-01-02,1,1,1,1,é\n".encode("latin-1")}
    for name, body in junk.items():
        with pytest.raises(ValidationError):
            parse_csv(body)
        with pytest.raises(ValidationError):
            parse_structured_csv(body, CsvSpec(), "America/New_York")


def test_f19_invisible_characters():
    for bad in ("‮RATING", "a​b", "a﻿b", "a­b", "x⁦y", "a‍b"):
        with pytest.raises(ValidationError, match="not allowed"):
            no_format_chars(bad, "Row 2, column 'attribute'")
    with pytest.raises(ValidationError, match="line break"):
        no_format_chars("a\nb", "Row 2, column 'source'", single_line=True)
    no_format_chars("PETR4", "x", single_line=True)
    no_format_chars("a b", "x", single_line=True)
    for bad in ("‮abc", "a⁧b", "a‏b", "a؜b"):
        with pytest.raises(ValidationError, match="bidirectional"):
            no_bidi(bad, "Row 2, column 'value'")
    no_bidi("\U0001f468‍\U0001f469", "x")        # a ZWJ emoji sequence is legitimate free text
    no_bidi("می‌خواهم", "x")      # Persian ZWNJ


def test_valid_cells_are_bit_identical_to_the_previous_parser():
    """Differential: what a valid file holds gives EXACTLY the numbers pandas gave before (bit for bit, sign of zero included)."""
    rng = np.random.default_rng(7)
    cells = list(PRICE_VALID) + [repr(float(x)) for x in rng.normal(0, 1e3, 300)] + [f"{x:.6f}" for x in rng.uniform(0, 1e6, 300)] + \
        [f"{x:.15e}" for x in rng.uniform(-1e30, 1e30, 100)] + ["123456789012345678901234567890", "0.1234567890123456789", "-0", "-0.0",
                                                                "1e-300", "9.99e307"]
    s = pd.Series(cells)
    new, why = n.numeric_cells(s)
    old = pd.to_numeric(s, errors="coerce")
    assert why.isna().all()
    assert new.to_numpy().tobytes() == old.to_numpy().tobytes()


# --- B4.0.2 re-audit: N1 absent tokens, F3 legacy negative split, N2 long mantissa, F8 deep / generic JSON, F19 invisible --------------------

from lmf_quant.api.json_guard import MAX_DEPTH, check_json_body  # noqa: E402

ABSENT_SAMPLE = ["-", "--", "NA", "N/A", "n/a", "null", "NULL", "None", "nan", "NaN", "#N/A", ".", ""]
FULL_HEAD = "Date,Open,High,Low,Close,Volume,Dividends,Splits\n"
FULL_OK = "2020-01-02,10,10,10,10,100,0,1\n2020-01-06,11,11,11,11,100,0,1\n"
FULL_SPEC = CsvSpec(columns=ColumnMap(date="Date", open="Open", high="High", low="Low", close="Close", volume="Volume",
                                      dividends="Dividends", splits="Splits"))
ABSENT_VALUE = {1: ("open", float("nan")), 2: ("high", float("nan")), 3: ("low", float("nan")), 5: ("volume", float("nan")),
                6: ("dividends", 0.0), 7: ("split_ratio", 1.0)}


def _absent_row(tok, k):
    cells = ["2020-01-03", "10", "10", "10", "10", "100", "0", "1"]
    cells[k] = tok
    return FULL_HEAD + FULL_OK + ",".join(cells) + "\n"


@pytest.mark.parametrize("tok", ABSENT_SAMPLE)
@pytest.mark.parametrize("k", sorted(ABSENT_VALUE))
def test_n1_an_absent_token_in_an_optional_column_is_an_empty_cell_on_both_routes(tok, k):
    col, absent = ABSENT_VALUE[k]
    text = _absent_row(tok, k)
    bars, rep = parse_structured_csv(text.encode(), FULL_SPEC, "America/Sao_Paulo")
    res = parse_csv(text, timezone="UTC")
    for got, rejected in ((bars, rep["rejected_rows"]), (res.bars, res.rejected_rows)):
        assert len(got) == 3 and rejected == []                        # the bar is KEPT (main stored it)
        v = got.sort_index()[col].iloc[1]
        assert (np.isnan(v) if absent != absent else v == absent)
    if tok != "":
        counted = rep["absent_cells"]
        assert sum(sum(h.values()) for h in counted.values()) == 1 and any(w.startswith("Cells holding an absent") for w in res.warnings)
    else:
        assert rep["absent_cells"] == {}


@pytest.mark.parametrize("tok", [t for t in ABSENT_SAMPLE if t != ""])
def test_n1_in_the_close_an_absent_token_is_still_missing_close(tok):
    text = FULL_HEAD + FULL_OK + f"2020-01-03,10,10,10,{tok},100,0,1\n"
    _, rep = parse_structured_csv(text.encode(), FULL_SPEC, "America/Sao_Paulo")
    assert [r["reason"] for r in rep["rejected_rows"]] == ["missing close"]
    assert [r["reason"] for r in parse_csv(text, timezone="UTC").rejected_rows] == ["missing close"]


@pytest.mark.parametrize("tok", ["1.5M", "12K", "5%", "abc", "$5", "1e5x"])
@pytest.mark.parametrize("k", [1, 5, 6, 7])
def test_n1_a_number_like_or_unreadable_value_still_rejects_the_row_with_the_reason(tok, k):
    """Main read these as NaN silently (and kept the bar); they are not numbers we can read, so the row is rejected, named."""
    text = _absent_row(tok, k)
    col = FULL_HEAD.strip().split(",")[k]
    _, rep = parse_structured_csv(text.encode(), FULL_SPEC, "America/Sao_Paulo")
    (rej,) = rep["rejected_rows"]
    assert rej["reason"].startswith("invalid ") and f"column '{col}'" in rej["reason"] and rej["raw"][col] == tok
    (rej,) = parse_csv(text, timezone="UTC").rejected_rows
    assert rej["reason"].startswith("invalid ") and f"column '{col}'" in rej["reason"]


def test_n1_vendor_exports_keep_their_bars():
    yahoo = "Date,Open,High,Low,Close,Adj Close,Volume\n2020-01-02,10,10,10,10,10,null\n2020-01-03,10,10,10,10,10,null\n2020-01-06,11,11,11,11,11,null\n"
    res = parse_csv(yahoo, timezone="UTC")
    assert len(res.bars) == 3 and res.bars["volume"].isna().all() and res.rejected_rows == []
    assert "3 x 'null'" in " ".join(res.warnings)
    econ = "Date,Open,High,Low,Close,Volume,Dividends,Splits\n2020-01-02,-,-,-,10,100,-,-\n2020-01-03,11,11,11,11,-,0.5,-\n"
    bars, rep = parse_structured_csv(econ.encode(), FULL_SPEC, "America/Sao_Paulo")
    assert len(bars) == 2 and rep["rejected_rows"] == [] and bars["dividends"].tolist() == [0.0, 0.5] and bars["split_ratio"].tolist() == [1.0, 1.0]
    assert rep["absent_cells"]["Open"] == {"-": 1} and rep["absent_cells"]["Splits"] == {"-": 2}
    all_null = "Date,Open,High,Low,Close,Adj Close,Volume\n2020-01-02,10,10,10,10,10,100\n2020-01-03,null,null,null,null,null,null\n"
    res = parse_csv(all_null, timezone="UTC")
    assert len(res.bars) == 1 and [r["reason"] for r in res.rejected_rows] == ["missing close"]      # as on main


def test_f3_the_legacy_route_rejects_a_negative_split_like_the_structured_one():
    text = FULL_HEAD + FULL_OK + "2020-01-03,10,10,10,10,100,0,-2\n"
    (rej,) = parse_csv(text, timezone="UTC").rejected_rows
    assert rej["reason"].startswith("invalid split_ratio (column 'Splits')") and "positive" in rej["reason"]
    (rej,) = parse_structured_csv(text.encode(), FULL_SPEC, "America/Sao_Paulo")[1]["rejected_rows"]
    assert "positive" in rej["reason"]
    assert parse_csv(FULL_HEAD + FULL_OK + "2020-01-03,10,10,10,10,100,0,0\n", timezone="UTC").bars["split_ratio"].iloc[-1] == 1.0


def test_n2_a_long_exact_mantissa_is_not_stored_as_zero():
    text = FULL_HEAD + "2020-01-02,10,10,10,0." + "0" * 400 + "1e401,100,0,1\n"
    assert parse_csv(text, timezone="UTC").bars["close"].tolist() == [1.0]
    assert parse_structured_csv(text.encode(), FULL_SPEC, "America/Sao_Paulo")[0]["close"].tolist() == [1.0]
    vals, why = n.numeric_cells(pd.Series(["0." + "0" * 400 + "1e401", "1.5", "10.25", "-0"]))
    assert vals.tolist()[:3] == [1.0, 1.5, 10.25] and why.isna().all() and str(vals.iloc[3]) == "-0.0"       # ordinary cells: pandas' bits


def test_f8_json_safe_and_first_non_finite_handle_any_depth():
    deep = nan = float("nan")
    for _ in range(5000):
        deep = [deep]
    assert n.first_non_finite({"a": deep}) == "a" + "[0]" * 5000
    out = n.json_safe({"a": deep, "b": (1.0, float("inf")), "c": {"d": -float("inf")}})
    assert out["b"] == [1.0, "Infinity"] and out["c"] == {"d": "-Infinity"}
    d = out["a"]
    for _ in range(5000):
        d = d[0]
    assert d == "NaN" and nan != nan


@pytest.mark.parametrize("body,why", [(b'{"a": NaN}', "not finite"), (b'{"a": [1, Infinity]}', "not finite"), (b'{"a": -Infinity}', "not finite"),
                                      (b'{"a": 1e999}', "not finite"), (b'{"a": {"b": [{"c": -1e999}]}}', "not finite"),
                                      (b"[" * 70 + b"1" + b"]" * 70, "nested"), (b"[" * 5000 + b"]" * 5000, "nested"),
                                      (b'{"a":' * 70 + b"1" + b"}" * 70, "nested")])
def test_f8_the_json_guard_refuses_non_finite_numbers_and_absurd_nesting(body, why):
    assert why in check_json_body(body)


@pytest.mark.parametrize("body", [b"", b"  ", b'{"a": 1.5, "b": [1, 2e10, -3.5e-300], "c": {"d": null}}', b"not json", b"[" * MAX_DEPTH + b"]" * MAX_DEPTH,
                                  b'{"x": "NaN", "y": "Infinity"}', b'{"a": 1e308}'])
def test_f8_the_json_guard_lets_valid_bodies_through(body):
    assert check_json_body(body) is None


@pytest.mark.parametrize("ch", ["️", "ㅤ", "͏", "᠋", "⠀", " ", " ", "ᅟ", "\U000e0101", "឴"])
def test_f19_residual_invisible_non_format_characters_are_refused_in_identifiers(ch):
    with pytest.raises(ValidationError, match="not allowed"):
        no_format_chars("AB" + ch + "C", "Row 2, column 'symbol'")
    no_bidi("AB" + ch + "C", "x")                                  # free text keeps them (variation selectors in emoji, NBSP in prose)
