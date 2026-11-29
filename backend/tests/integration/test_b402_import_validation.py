"""B4.0.2 A3 + A6: the universe imports (attributes, membership) validate every field BEFORE any write.

A3 - a cell longer than its column (value/source 200, attribute/set code 40, symbol 50, evidence/note 500) was cut silently
     (`source[:200]`) or hit the database (HTTP 500); NUL bytes, non-UTF-8 bytes, ragged records, repeated columns, far dates
     and a huge row count were 500s too. Now: 422 naming the row and the column; 413 stays for the byte limit; nothing is written.
A6 - the value of a row follows the grammar of core.numbers (ASCII, a dot, finite, no underflow to zero), not float().

Tickers and values are SYNTHETIC."""

from __future__ import annotations

import csv
import io
from contextlib import asynccontextmanager
from datetime import date

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from lmf_quant.api import main as api_main
from lmf_quant.database.models import Asset, AssetAttribute, AssetAttributeVersion, UniverseMembership
from lmf_quant.database.seed import seed_reference_data
from lmf_quant.database.session import get_session
from lmf_quant.services import universes as svc
from tests.integration.test_f05_limits import settings_with

pytestmark = pytest.mark.integration
LONG_SYMBOL = "L" * 50
HEAD = ["symbol", "attribute", "valid_from", "value"]


@asynccontextmanager
async def _no_lifespan(app):
    yield


@pytest.fixture
def api(db_session):
    seed_reference_data(db_session)
    for s in ("AAA3", "BBB4", LONG_SYMBOL):
        db_session.add(Asset(symbol=s, asset_class="equity", currency="BRL", exchange="BVMF"))
    db_session.flush()
    app = api_main.create_app()
    app.router.lifespan_context = _no_lifespan

    def _session():
        yield db_session

    app.dependency_overrides[get_session] = _session
    with TestClient(app, raise_server_exceptions=False) as c:       # a 500 is an answer to assert on, not a crash
        yield c, db_session


def table(*rows, header=HEAD) -> bytes:
    out = io.StringIO(newline="")
    w = csv.writer(out, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return out.getvalue().encode()


def counts(s) -> tuple[int, int, int]:
    return tuple(s.scalar(select(func.count()).select_from(m)) for m in (AssetAttribute, AssetAttributeVersion, UniverseMembership))


def post_attr(c, content: bytes, source: str | None = "synthetic"):
    return c.post("/universes/attributes", files={"file": ("a.csv", content)}, data={"source": source} if source is not None else {})


def post_mem(c, content: bytes, code: str = "SET", source: str | None = "synthetic"):
    return c.post(f"/universes/memberships/{code}", files={"file": ("m.csv", content)},
                  data={"source": source} if source is not None else {})


def one(c, rows, header=HEAD, source="synthetic"):
    return post_attr(c, table(*rows, header=header), source)


def assert_422(r, *fragments):
    assert r.status_code == 422, (r.status_code, r.text[:300])
    for f in fragments:
        assert f in r.json()["detail"], (f, r.json()["detail"])


# --- A6: the number grammar through the API ------------------------------------------------------------------------------------

STORED = [
    # (attribute, value, value_type, stored number or None, stored text or None)
    ("rating", "5", "", 5.0, None), ("rating", "+5", "", 5.0, None), ("rating", "-5", "", -5.0, None),
    ("rating", "1e6", "", 1e6, None), ("rating", "1E6", "", 1e6, None), ("rating", "1.5E-3", "", 0.0015, None),
    ("rating", ".5", "", 0.5, None), ("rating", "5.", "", 5.0, None), ("rating", "007", "", 7.0, None),
    ("rating", "0", "", 0.0, None), ("rating", "-0", "", 0.0, None), ("rating", "0e5", "", 0.0, None),
    ("rating", "0.0", "", 0.0, None), ("rating", "1.0", "", 1.0, None), ("rating", "1.00", "", 1.0, None),
    ("rating", "1000.000", "", 1000.0, None),
    ("rating", "Energy", "", None, "Energy"), ("rating", "PETR4", "", None, "PETR4"), ("rating", "2020-01", "", None, "2020-01"),
    ("rating", "64.10-7", "", None, "64.10-7"), ("rating", "AA+", "", None, "AA+"), ("rating", "n/a", "", None, "n/a"),
    # value_type=text: whatever it looks like
    ("rating", "nan", "text", None, "nan"), ("rating", "Infinity", "text", None, "Infinity"),
    ("rating", "1_000", "text", None, "1_000"), ("rating", "007", "text", None, "007"), ("rating", "1.000", "text", None, "1.000"),
    ("rating", "1e-400", "text", None, "1e-400"), ("rating", "1,5", "text", None, "1,5"), ("rating", "5", "text", None, "5"),
    # value_type=numeric: 1.000 is 1.0 when declared
    ("rating", "1.000", "numeric", 1.0, None), ("rating", "12.345", "numeric", 12.345, None), ("rating", "-1.000", "numeric", -1.0, None),
    ("rating", "1e6", "numeric", 1e6, None),
    # a numeric attribute
    ("shares_outstanding", "1000000", "", 1e6, None), ("shares_outstanding", "1.5e6", "", 1.5e6, None),
    ("shares_outstanding", "1.000", "numeric", 1.0, None), ("shares_outstanding", "0", "", 0.0, None),
]


@pytest.mark.parametrize("attribute,value,vtype,num,text", STORED)
def test_a6_stored_type_and_value(api, attribute, value, vtype, num, text):
    c, s = api
    header = HEAD + (["value_type"] if vtype else [])
    row = ["AAA3", attribute, "2020-01-01", value] + ([vtype] if vtype else [])
    r = one(c, [row], header)
    assert r.status_code == 201, r.text
    cur = s.scalars(select(AssetAttribute)).one()
    ver = s.scalars(select(AssetAttributeVersion)).one()
    for stored in (cur, ver):
        assert (stored.value_num, stored.value_text) == (num, text)
    if num is not None:
        assert isinstance(cur.value_num, float) and str(cur.value_num) != "-0.0"


REFUSED = [
    # (attribute, value, value_type, fragments of the 422 message)
    ("rating", "1_000", "", ("separator", "value_type=text")), ("rating", "1,5", "", ("separator",)),
    ("rating", "1.000,50", "", ("separator",)), ("rating", "1 000", "", ("separator",)), ("rating", "1'000", "", ("separator",)),
    ("rating", "١٢٣", "", ("separator",)), ("rating", "１２３", "", ("separator",)),
    ("rating", "1.2.3", "", ("separator",)), ("rating", "5 000", "", ("separator",)),
    ("rating", "nan", "", ("finite", "value_type=text")), ("rating", "NaN", "", ("finite",)), ("rating", "inf", "", ("finite",)),
    ("rating", "-inf", "", ("finite",)), ("rating", "Infinity", "", ("finite",)), ("rating", "-INFINITY", "", ("finite",)),
    ("rating", "1e400", "", ("overflow",)), ("rating", "-1e400", "", ("overflow",)),
    ("rating", "1e99999999999999999999", "", ("overflow",)),
    ("rating", "1e-400", "", ("underflow",)), ("rating", "1e-320", "", ("underflow",)), ("rating", "5e-324", "", ("underflow",)),
    ("rating", "1.000", "", ("ambiguous", "value_type=numeric")), ("rating", "12.345", "", ("ambiguous",)),
    ("rating", "-1.000", "", ("ambiguous",)), ("rating", "", "", ("empty value",)),
    # value_type=numeric
    ("rating", "AA", "numeric", ("not a number",)), ("rating", "1_000", "numeric", ("separator",)),
    ("rating", "nan", "numeric", ("finite",)), ("rating", "1e400", "numeric", ("overflow",)),
    ("rating", "1e-400", "numeric", ("underflow",)), ("rating", "1,5", "numeric", ("separator",)),
    ("rating", "x", "date", ("value_type 'date'",)),
    # a numeric attribute
    ("shares_outstanding", "n/a", "", ("numeric", "'n/a'")), ("shares_outstanding", "1_000", "", ("separator",)),
    ("shares_outstanding", "1.000", "", ("ambiguous", "value_type=numeric")), ("shares_outstanding", "nan", "", ("finite",)),
    ("shares_outstanding", "1e-400", "", ("underflow",)), ("shares_outstanding", "5", "text", ("cannot be declared as text",)),
    ("shares_outstanding", "nan", "text", ("cannot be declared as text",)),
    # asset_class stays a class word
    ("asset_class", "5", "", ("asset_class",)), ("asset_class", "nan", "text", ("asset_class",)),
    ("asset_class", "equity", "numeric", ("class word",)),
]


@pytest.mark.parametrize("attribute,value,vtype,fragments", REFUSED)
def test_a6_refused_with_a_reason_and_nothing_written(api, attribute, value, vtype, fragments):
    c, s = api
    header = HEAD + (["value_type"] if vtype else [])
    # the bad row is the SECOND one: the good first row must not be written either
    good = ["BBB4", "sector", "2020-01-01", "Energy"] + ([""] if vtype else [])
    bad = ["AAA3", attribute, "2020-01-01", value] + ([vtype] if vtype else [])
    r = one(c, [good, bad], header)
    assert_422(r, "Row 3", *fragments)
    if value and attribute != "asset_class" and vtype != "date" and "cannot be declared" not in fragments[0]:
        assert repr(value) in r.json()["detail"]                              # the message quotes the value
    assert counts(s) == (0, 0, 0)


def test_a6_the_good_file_is_written_whole_or_not_at_all(api):
    c, s = api
    rows = [["AAA3", "rating", f"2020-01-{d:02d}", str(d)] for d in range(1, 10)]
    assert one(c, rows).status_code == 201 and counts(s)[:2] == (9, 9)
    rows[-1][3] = "1e-400"
    assert one(c, rows).status_code == 422 and counts(s)[:2] == (9, 9)


# --- A3: the size of every field -------------------------------------------------------------------------------------------------

def attr_file(**over):
    row = {"symbol": "AAA3", "attribute": "sector", "valid_from": "2020-01-01", "value": "Energy", "source": "src",
           "valid_to": "", "available_at": "", "availability_evidence": "", "source_kind": "", "note": ""}
    row.update(over)
    return table(list(row.values()), header=list(row))


ATTR_LIMITS = [("symbol", 50), ("attribute", 40), ("value", 200), ("source", 200), ("availability_evidence", 500),
               ("note", 500)]


def filler(field: str, n: int) -> str:
    return ("L" * n) if field == "symbol" else ("x" * n)


@pytest.mark.parametrize("field,limit", ATTR_LIMITS)
def test_a3_attribute_field_at_the_limit_is_stored_and_one_over_is_422(api, field, limit):
    c, s = api
    extra = {"available_at": "2020-02-01"} if field == "availability_evidence" else {}
    r = post_attr(c, attr_file(**{field: filler(field, limit)}, **extra), None)
    assert r.status_code == 201, r.text[:300]
    stored = {"symbol": None, "attribute": s.scalars(select(AssetAttributeVersion.attribute)).one(),
              "value": s.scalars(select(AssetAttributeVersion.value_text)).one(),
              "source": s.scalars(select(AssetAttributeVersion.source)).one(),
              "availability_evidence": s.scalars(select(AssetAttributeVersion.availability_evidence)).one(),
              "note": s.scalars(select(AssetAttributeVersion.note)).one()}
    if field != "symbol":
        assert stored[field] == filler(field, limit).lower()                  # whole, not cut
    before = counts(s)
    r = post_attr(c, attr_file(**{field: filler(field, limit + 1)}, **extra), None)
    assert_422(r, "Row 2", f"column '{field}'", str(limit + 1), f"at most {limit}")
    assert counts(s) == before


def test_a3_the_lowercased_attribute_is_measured_not_the_cell(api):
    c, s = api
    r = post_attr(c, attr_file(attribute="İ" * 21))                         # 21 characters, 42 once lowercased
    assert_422(r, "column 'attribute'", "42")
    assert counts(s) == (0, 0, 0)


def test_a3_source_kind_and_value_type_are_bounded_too(api):
    c, s = api
    assert_422(post_attr(c, attr_file(source_kind="k" * 21)), "column 'source_kind'", "at most 20")
    assert_422(post_attr(c, attr_file(source_kind="k" * 20)), "source_kind")        # at the column size but not a kind
    assert_422(one(c, [["AAA3", "rating", "2020-01-01", "1", "v" * 100000]], HEAD + ["value_type"]), "value_type")
    assert counts(s) == (0, 0, 0)


def test_a3_the_source_parameter_is_bounded(api):
    c, s = api
    f = table(["AAA3", "sector", "2020-01-01", "Energy"])
    assert post_attr(c, f, "s" * 200).status_code == 201
    assert s.scalars(select(AssetAttributeVersion.source)).one() == "s" * 200
    assert_422(post_attr(c, table(["AAA3", "sector", "2020-01-02", "Energy"]), "s" * 201), "Parameter 'source'", "201")
    assert_422(post_attr(c, table(["AAA3", "sector", "2020-01-02", "Energy"]), "a\x00b"), "Parameter 'source'", "U+0000")
    assert counts(s)[:2] == (1, 1)


def test_a3_the_error_names_the_row_and_column_after_a_quoted_line_break(api):
    c, s = api
    f = table(["AAA3", "sector", "2020-01-01", "a\nb"], ["AAA3", "sector", "2020-1-3", "Energy"])
    assert_422(post_attr(c, f), "Row 4", "column 'valid_from'")           # the first record spans lines 2-3: the next starts on 4
    assert counts(s) == (0, 0, 0)


MEM = ["symbol", "start_date", "end_date", "source"]


@pytest.mark.parametrize("field,limit", [("symbol", 50), ("source", 200)])
def test_a3_membership_field_at_the_limit_and_one_over(api, field, limit):
    c, s = api
    row = {"symbol": "AAA3", "start_date": "2020-01-01", "end_date": "", "source": "src"}
    row[field] = filler(field, limit)
    if field == "source":
        r = post_mem(c, table(list(row.values()), header=MEM), source=None)
        assert r.status_code == 201
        assert s.scalars(select(UniverseMembership.source)).one() == "x" * 200
    row[field] = filler(field, limit + 1)
    before = counts(s)
    assert_422(post_mem(c, table(list(row.values()), header=MEM), source=None), "Row 2", f"column '{field}'", f"at most {limit}")
    assert counts(s) == before


def test_a3_membership_set_code_and_source_parameter(api):
    c, s = api
    f = table(["AAA3", "2020-01-01", ""], header=MEM[:3])
    assert post_mem(c, f, "C" * 40).status_code == 201
    assert_422(post_mem(c, f, "C" * 41), "Set code", "40")
    assert_422(post_mem(c, f, "S1", "z" * 201), "Parameter 'source'")
    assert post_mem(c, f, "S2", "z" * 200).status_code == 201
    assert s.scalar(select(func.count()).select_from(UniverseMembership)) == 2


def test_a3_a_failed_membership_import_keeps_the_previous_set(api):
    c, s = api
    assert post_mem(c, table(["AAA3", "2020-01-01", ""], header=MEM[:3]), "KEEP").status_code == 201
    bad = table(["BBB4", "2020-01-01", "", "ok"], ["AAA3", "2020-01-01", "", "q" * 201], header=MEM)
    assert_422(post_mem(c, bad, "KEEP"), "Row 3")
    assert [x["symbol"] for x in c.get("/universes/memberships/KEEP").json()] == ["AAA3"]


# --- A3: the fuzz - every input is a 422 (never a 500) and nothing is written ---------------------------------------------------------

GOOD_ROW = "AAA3,sector,2020-01-01,Energy\n"
H = "symbol,attribute,valid_from,value\n"
FUZZ_ATTR = {
    "nul_in_value": (H + "AAA3,sector,2020-01-01,Ene\x00rgy\n").encode(),
    "nul_in_symbol": (H + "AAA\x003,sector,2020-01-01,Energy\n").encode(),
    "nul_in_header": ("symbol,attri\x00bute,valid_from,value\n" + GOOD_ROW).encode(),
    "nul_in_note": ("symbol,attribute,valid_from,value,note\nAAA3,sector,2020-01-01,Energy,n\x00ote\n").encode(),
    "control_char": (H + "AAA3,sector,2020-01-01,Ene\x01rgy\n").encode(),
    "delete_char": (H + "AAA3,sector,2020-01-01,Ene\x7frgy\n").encode(),
    "c1_control": (H + "AAA3,sector,2020-01-01,Ene\u0085rgy\n").encode(),
    "latin1_bytes": (H + "AAA3,sector,2020-01-01,Ene\xe9rgy\n").encode("latin-1"),
    "invalid_utf8": H.encode() + b"AAA3,sector,2020-01-01,\xff\xfe\xfd\n",
    "utf16": (H + GOOD_ROW).encode("utf-16"),
    "empty_file": b"",
    "only_newlines": b"\n\n\r\n",
    "only_bom": b"\xef\xbb\xbf",
    "header_only": H.encode(),
    "header_only_bom": b"\xef\xbb\xbf" + H.encode(),
    "missing_column": b"symbol,attribute,valid_from\nAAA3,sector,2020-01-01\n",
    "no_header_data_only": GOOD_ROW.encode(),
    "duplicate_column": b"symbol,attribute,valid_from,value,value\nAAA3,sector,2020-01-01,Energy,Other\n",
    "duplicate_column_case": b"symbol,attribute,valid_from,value,VALUE\nAAA3,sector,2020-01-01,Energy,Other\n",
    "too_few_fields": (H + "AAA3,sector,2020-01-01\n").encode(),
    "too_many_fields": (H + "AAA3,sector,2020-01-01,Energy,extra\n").encode(),
    "unterminated_quote": (H + 'AAA3,sector,2020-01-01,"Energy\n').encode(),
    "field_larger_than_csv_limit": (H + "AAA3,sector,2020-01-01," + "x" * 200_000 + "\n").encode(),
    "oversize_symbol": (H + "S" * 5000 + ",sector,2020-01-01,Energy\n").encode(),
    "oversize_attribute": (H + "AAA3," + "a" * 5000 + ",2020-01-01,Energy\n").encode(),
    "oversize_value": (H + "AAA3,sector,2020-01-01," + "v" * 20000 + "\n").encode(),
    "unknown_symbol_unicode": (H + "ÅÅ\U0001f600,sector,2020-01-01,Energy\n").encode(),
    "date_year_1": (H + "AAA3,sector,0001-01-01,Energy\n").encode(),
    "date_year_9999": (H + "AAA3,sector,9999-12-31,Energy\n").encode(),
    "date_1799": (H + "AAA3,sector,1799-12-31,Energy\n").encode(),
    "date_2201": (H + "AAA3,sector,2201-01-01,Energy\n").encode(),
    "date_year_0": (H + "AAA3,sector,0000-01-01,Energy\n").encode(),
    "date_invalid_day": (H + "AAA3,sector,2020-02-30,Energy\n").encode(),
    "date_short": (H + "AAA3,sector,2020-1-1,Energy\n").encode(),
    "date_basic_format": (H + "AAA3,sector,20200101,Energy\n").encode(),
    "date_week_format": (H + "AAA3,sector,2020-W01-1,Energy\n").encode(),
    "date_arabic_digits": (H + "AAA3,sector,٢٠٢٠-01-01,Energy\n").encode(),
    "date_empty": (H + "AAA3,sector,,Energy\n").encode(),
    "date_with_time": (H + "AAA3,sector,2020-01-01T00:00:00,Energy\n").encode(),
    "valid_to_9999": b"symbol,attribute,valid_from,value,valid_to\nAAA3,sector,2020-01-01,Energy,9999-12-31\n",
    "valid_to_before_from": b"symbol,attribute,valid_from,value,valid_to\nAAA3,sector,2020-01-01,Energy,2019-12-31\n",
    "valid_to_overflow": b"symbol,attribute,valid_from,value,valid_to\nAAA3,sector,2020-01-01,Energy,10000-01-01\n",
    "available_at_year_1_offset": b"symbol,attribute,valid_from,value,available_at\nAAA3,sector,2020-01-01,Energy,0001-01-01T00:00:00+14:00\n",
    "available_at_year_9999": b"symbol,attribute,valid_from,value,available_at\nAAA3,sector,2020-01-01,Energy,9999-12-31T23:59:59-14:00\n",
    "available_at_year_1": b"symbol,attribute,valid_from,value,available_at\nAAA3,sector,2020-01-01,Energy,0001-01-01\n",
    "available_at_naive_time": b"symbol,attribute,valid_from,value,available_at\nAAA3,sector,2020-01-01,Energy,2020-01-01T10:00:00\n",
    "available_at_garbage": b"symbol,attribute,valid_from,value,available_at\nAAA3,sector,2020-01-01,Energy,tomorrow\n",
    "available_at_future": b"symbol,attribute,valid_from,value,available_at\nAAA3,sector,2020-01-01,Energy,2199-01-01\n",
    "evidence_without_available_at": b"symbol,attribute,valid_from,value,availability_evidence\nAAA3,sector,2020-01-01,Energy,doc\n",
    "source_kind_unknown": b"symbol,attribute,valid_from,value,source_kind\nAAA3,sector,2020-01-01,Energy,legacy_import\n",
    "reserved_attribute": (H + "AAA3,price,2020-01-01,1\n").encode(),
    "empty_attribute": (H + "AAA3,,2020-01-01,1\n").encode(),
    "duplicate_key": (H + GOOD_ROW + GOOD_ROW).encode(),
    "duplicate_key_case": (H + GOOD_ROW + "aaa3,SECTOR,2020-01-01,Other\n").encode(),
    "good_row_then_nul": (H + GOOD_ROW + "AAA3,sector,2020-01-02,x\x00\n").encode(),
}


@pytest.mark.parametrize("name", sorted(FUZZ_ATTR))
def test_a3_fuzz_attributes_is_422_and_writes_nothing(api, name):
    c, s = api
    r = post_attr(c, FUZZ_ATTR[name], "fuzz")
    assert r.status_code == 422, (r.status_code, r.text[:300])
    body = r.json()
    assert body["error"] and body["detail"] and "Traceback" not in r.text and "psycopg" not in r.text
    assert counts(s) == (0, 0, 0)


def test_a3_the_valid_neighbours_of_the_fuzz_are_accepted(api):
    c, s = api
    assert post_attr(c, b"\xef\xbb\xbf" + (H + GOOD_ROW).encode()).status_code == 201                    # BOM
    assert post_attr(c, (H.replace("\n", "\r\n") + "AAA3,sector,2020-01-02,Other\r\n").encode()).status_code == 201   # CRLF
    assert post_attr(c, (H + "\n\nAAA3,sector,2020-01-03,Third\n\n").encode()).status_code == 201           # blank lines
    assert post_attr(c, ("Symbol, Attribute ,VALID_FROM,Value\n AAA3 , sector ,2020-01-04, Fourth \n").encode()).status_code == 201
    assert post_attr(c, ("symbol,attribute,valid_from,value,note,\nAAA3,sector,2020-01-05,Fifth,\"line1\nline2\",\n").encode()
                     ).status_code == 201                                                              # quoted break, empty header
    assert post_attr(c, (H + "AAA3,sector,2020-01-06,Énergie à 中文\n").encode()).status_code == 201
    assert post_attr(c, b"symbol,attribute,valid_from,value,valid_to\nAAA3,sector,2020-01-07,Seventh,2200-12-31\n"
                     ).status_code == 201
    assert post_attr(c, b"symbol,attribute,valid_from,value\nAAA3,sector,1800-01-01,Oldest\n").status_code == 201
    note = s.scalars(select(AssetAttributeVersion.note).where(AssetAttributeVersion.value_text == "Fifth")).one()
    assert note == "line1\nline2"
    assert s.scalars(select(AssetAttributeVersion.value_text).where(
        AssetAttributeVersion.valid_from == date(2020, 1, 4))).one() == "Fourth"
    assert counts(s)[:2] == (8, 8)


def test_a3_a_huge_row_count_within_the_byte_limit_is_422(api, monkeypatch):
    c, s = api
    monkeypatch.setattr(svc, "MAX_ROWS", 50)
    rows = "".join(f"AAA3,r{k},2020-01-01,1\n" for k in range(50))
    assert post_attr(c, (H + rows).encode()).status_code == 201
    r = post_attr(c, (H + rows + "AAA3,r50,2020-01-01,1\n").encode())
    assert_422(r, "more than 50 rows")
    assert counts(s)[:2] == (50, 50)


def test_a3_the_real_row_cap_is_far_below_the_byte_limit_and_cheap_to_refuse(api):
    c, _ = api
    r = post_attr(c, (H + "A,b,2020-01-01,1\n" * (svc.MAX_ROWS + 1)).encode())
    assert_422(r, f"more than {svc.MAX_ROWS} rows")


FUZZ_MEMBERSHIP = {
    "nul": b"symbol,start_date,end_date\nAAA3,2020-01-01,\x00\n",
    "nul_symbol": b"symbol,start_date,end_date\nAA\x00A3,2020-01-01,\n",
    "invalid_utf8": b"symbol,start_date,end_date\nAAA3,2020-01-01,\xff\n",
    "empty": b"", "header_only": b"symbol,start_date,end_date\n", "missing_column": b"symbol,start_date\nAAA3,2020-01-01\n",
    "duplicate_column": b"symbol,start_date,end_date,end_date\nAAA3,2020-01-01,,\n",
    "ragged": b"symbol,start_date,end_date\nAAA3,2020-01-01\n",
    "start_year_1": b"symbol,start_date,end_date\nAAA3,0001-01-01,\n",
    "end_year_9999": b"symbol,start_date,end_date\nAAA3,2020-01-01,9999-12-31\n",
    "start_2201": b"symbol,start_date,end_date\nAAA3,2201-01-01,\n",
    "end_before_start": b"symbol,start_date,end_date\nAAA3,2020-01-02,2020-01-01\n",
    "start_empty": b"symbol,start_date,end_date\nAAA3,,\n",
    "bad_date": b"symbol,start_date,end_date\nAAA3,2020-13-01,\n",
    "overlap": b"symbol,start_date,end_date\nAAA3,2020-01-01,2020-12-31\nAAA3,2020-06-01,\n",
    "unknown_symbol": b"symbol,start_date,end_date\nZZZ9,2020-01-01,\n",
    "no_source": b"symbol,start_date,end_date\nAAA3,2020-01-01,\n",
    "oversize_symbol": ("symbol,start_date,end_date\n" + "S" * 5000 + ",2020-01-01,\n").encode(),
}


@pytest.mark.parametrize("name", sorted(FUZZ_MEMBERSHIP))
def test_a3_fuzz_membership_is_422_and_writes_nothing(api, name):
    c, s = api
    r = post_mem(c, FUZZ_MEMBERSHIP[name], "FZ", None if name == "no_source" else "fuzz")
    assert r.status_code == 422, (r.status_code, r.text[:300])
    assert "Traceback" not in r.text and "psycopg" not in r.text
    assert counts(s) == (0, 0, 0)


def test_a3_membership_set_codes_that_the_database_cannot_take(api):
    c, s = api
    f = table(["AAA3", "2020-01-01", ""], header=MEM[:3])
    for code in ("%00", "A%00B", "%01", "%20", "%E2%80%8B" * 10 + "x"):
        r = c.post(f"/universes/memberships/{code}", files={"file": ("m.csv", f)}, data={"source": "x"})
        assert r.status_code in (404, 422, 201), (code, r.status_code, r.text[:200])
        assert r.status_code != 500
    assert_422(c.post("/universes/memberships/%00", files={"file": ("m.csv", f)}, data={"source": "x"}), "U+0000")


@pytest.mark.parametrize("url", ["/universes/attributes?symbol=%00", "/universes/attributes?symbol=A%00B",
                                 "/universes/attributes/history?symbol=%00", "/universes/attributes/history?symbol=A&attribute=%00",
                                 "/universes/memberships/%00", "/universes/memberships/A%00"])
def test_a3_read_endpoints_refuse_a_nul_in_the_parameter(api, url):
    c, _ = api
    assert_422(c.get(url), "U+0000")


def test_a3_read_endpoints_answer_normally(api):
    c, _ = api
    assert c.get("/universes/attributes", params={"symbol": "ZZZ"}).json() == []
    assert c.get("/universes/memberships/NOPE").status_code == 404


def test_a3_413_stays_413_for_the_byte_limit(api, monkeypatch):
    c, s = api
    small = settings_with(upload_max_bytes=1000, upload_max_archive_bytes=5000)
    for mod in ("lmf_quant.api.routers.universes", "lmf_quant.api.main"):
        monkeypatch.setattr(f"{mod}.get_settings", lambda: small)
    big = (H + "AAA3,sector,2020-01-01,Energy\n" * 100).encode()                                 # ~3 kB: over 1000, under 5000
    r = c.post("/universes/attributes", files={"file": ("a.csv", big)})
    assert r.status_code == 413 and r.json()["error"] == "PayloadTooLargeError"
    r = c.post("/universes/memberships/X", files={"file": ("a.csv", big)})
    assert r.status_code == 413
    assert counts(s) == (0, 0, 0)
    # a 422-worthy file that fits is still 422, not 413
    assert_422(c.post("/universes/attributes", files={"file": ("a.csv", b"")}, data={"source": "x"}), "empty")


# --- B4.0.2 audit fixes through the API: F2, F8, F19, F21 -----------------------------------------------------------------------------

import json  # noqa: E402

from lmf_quant.database.models import PriceBar  # noqa: E402

PH = b"Date,Open,High,Low,Close,Volume\n"
PRICE_STRUCT_FORM = {"ticker": "NEW2", "venue": "BVMF", "currency": "BRL", "instrument_type": "STOCK", "source": "s"}
PRICE_LEGACY_FORM = {"symbol": "NEW1", "currency": "BRL", "exchange": "BVMF"}


def post_price(c, route: str, body: bytes):
    form = PRICE_STRUCT_FORM if route == "structured" else PRICE_LEGACY_FORM
    url = "/data/import/structured" if route == "structured" else "/data/import"
    return c.post(url, files={"file": ("p.csv", body, "text/csv")}, data=form)


def bar_count(s) -> int:
    return s.scalar(select(func.count()).select_from(PriceBar))


@pytest.mark.parametrize("cell", ["1e1000000", "-1e1000000", "1e1000001", "1e9999999", "1e999999999", "1e999999999999",
                                  "1e999999999999999999", "1e" + "9" * 150, "1e-1000000", "1e-999999999999999999999"])
def test_f2_huge_exponents_are_422_on_every_import_route_never_500(api, cell):
    c, s = api
    r = post_attr(c, table(["AAA3", "rating", "2020-01-01", cell]))
    assert r.status_code == 422 and ("overflow" in r.json()["detail"] or "underflow" in r.json()["detail"])
    assert counts(s) == (0, 0, 0)
    for route in ("legacy", "structured"):
        body = PH + f"2020-01-02,1,1,1,{cell},1\n2020-01-03,1,1,1,2,1\n".encode()
        r = post_price(c, route, body)
        assert r.status_code in (201, 422), (route, r.status_code, r.text[:200])
        if r.status_code == 201:                                    # the bad row is rejected and named, the other one stored
            rej = r.json().get("rejected_rows") or r.json()["report"]["rejected_rows"]
            assert len(rej) == 1 and rej[0]["row"] == 2 and "close" in rej[0]["reason"]
    assert bar_count(s) == 2                                        # one good bar per route, none from the bad row


PRICE_JUNK = {
    "binary": bytes(range(256)) * 5, "empty": b"", "blank": b"\n\n\n", "ragged": PH + b"2020-01-02,1,1,1,1,1,1,1,1,1\n",
    "unterminated_quote": PH + b'"2020-01-02,1,1,1,1,1\n', "latin1": PH + "2020-01-02,1,1,1,1,é\n".encode("latin-1"),
    "utf16": (PH.decode() + "2020-01-02,1,1,1,1,1\n").encode("utf-16"), "nul_in_cell": PH + b"2020-01-02,1,1,1,1\x00,1\n",
    "nul_in_header": b"Date,Op\x00en,High,Low,Close,Volume\n2020-01-02,1,1,1,1,1\n", "control_char": PH + b"2020-01-02,1,1,1,1\x01,1\n",
}


@pytest.mark.parametrize("name", sorted(PRICE_JUNK))
@pytest.mark.parametrize("route", ["legacy", "structured"])
def test_f8_f21_price_csv_junk_is_422_on_both_routes_and_writes_nothing(api, route, name):
    c, s = api
    r = post_price(c, route, PRICE_JUNK[name])
    assert r.status_code == 422, (r.status_code, r.text[:300])
    assert "Traceback" not in r.text and r.json()["detail"]
    assert bar_count(s) == 0


def test_f8_price_import_413_stays_413(api, monkeypatch):
    c, s = api
    small = settings_with(upload_max_bytes=1000, upload_max_archive_bytes=5000)
    for mod in ("lmf_quant.api.routers.data", "lmf_quant.api.main"):
        monkeypatch.setattr(f"{mod}.get_settings", lambda: small)
    big = PH + b"2020-01-02,1,1,1,1,1\n" * 100
    assert post_price(c, "legacy", big).status_code == 413 and post_price(c, "structured", big).status_code == 413


DIVIDEND_HEAD = b"Date,Open,High,Low,Close,Volume,Dividends,Splits\n"


@pytest.mark.parametrize("cell,column", [("inf", "Dividends"), ("1e999", "Dividends"), ("1_000", "Dividends"), ("inf", "Splits"),
                                         ("1e-400", "Splits"), ("inf", "Open"), ("inf", "Volume")])
def test_f3_invalid_cells_are_rejected_and_named_on_both_routes(api, cell, column):
    c, s = api
    k = DIVIDEND_HEAD.decode().strip().split(",").index(column)
    cells = ["2020-01-03", "1", "1", "1", "1", "1", "0", "1"]
    cells[k] = cell
    body = DIVIDEND_HEAD + b"2020-01-02,1,1,1,1,1,0,1\n" + ",".join(cells).encode() + b"\n"
    spec = json.dumps({"columns": {"date": "Date", "open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume",
                                   "dividends": "Dividends", "splits": "Splits"}})
    r = c.post("/data/import/structured", files={"file": ("p.csv", body, "text/csv")}, data={**PRICE_STRUCT_FORM, "spec": spec})
    assert r.status_code == 201, r.text[:300]
    (rej,) = r.json()["report"]["rejected_rows"]
    assert rej["row"] == 3 and f"column '{column}'" in rej["reason"] and rej["raw"][column] == cell
    r = c.post("/data/import", files={"file": ("p.csv", body, "text/csv")}, data=PRICE_LEGACY_FORM)
    assert r.status_code == 201, r.text[:300]
    (rej,) = r.json()["rejected_rows"]
    assert rej["row"] == 3 and f"column '{column}'" in rej["reason"]
    rows = s.execute(select(PriceBar.dividends, PriceBar.split_ratio, PriceBar.open, PriceBar.volume)).all()
    assert len(rows) == 2 and all(math_isfinite(v) for r_ in rows for v in r_ if v is not None)


def math_isfinite(v) -> bool:
    import math
    return math.isfinite(v)


def test_f4_a_huge_split_ratio_is_422_or_a_rejected_row_and_nothing_non_finite_is_stored(api):
    c, s = api
    head = DIVIDEND_HEAD
    body = head + b"2020-01-02,10,10,10,10,100,0,1\n2020-01-03,11,11,11,11,100,0,1\n2020-01-06,12,12,12,12,100,0," + b"9" * 308 + b":0.1\n"
    spec = json.dumps({"columns": {"date": "Date", "open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume",
                                   "dividends": "Dividends", "splits": "Splits"}})
    r = c.post("/data/import/structured", files={"file": ("p.csv", body, "text/csv")}, data={**PRICE_STRUCT_FORM, "spec": spec})
    assert r.status_code == 201 and r.json()["report"]["rejected_rows"][0]["reason"].startswith("invalid split")
    r = c.post("/data/import", files={"file": ("p.csv", body.replace(b"9" * 308 + b":0.1", b"1e308"), "text/csv")},
               data={**PRICE_LEGACY_FORM, "prices_split_adjusted": "false"})
    assert r.status_code == 201 and r.json()["rejected_rows"][0]["reason"].startswith("invalid split")
    vals = s.execute(select(PriceBar.open, PriceBar.close, PriceBar.volume, PriceBar.split_ratio)).all()
    assert vals and all(math_isfinite(v) and (v > 0) for row in vals for v in row)


def test_f4_cumulative_ratios_beyond_the_float_range_are_a_422_on_both_routes(api):
    c, s = api
    days = pd_dates(60)
    body = DIVIDEND_HEAD + "".join(f"{d},10,10,10,10,100,0,1000000\n" for d in days).encode()
    spec = json.dumps({"columns": {"date": "Date", "open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume",
                                   "dividends": "Dividends", "splits": "Splits"}})
    r = c.post("/data/import/structured", files={"file": ("p.csv", body, "text/csv")}, data={**PRICE_STRUCT_FORM, "spec": spec})
    assert_422(r, "Split adjustment makes")
    r = c.post("/data/import", files={"file": ("p.csv", body, "text/csv")}, data={**PRICE_LEGACY_FORM, "prices_split_adjusted": "false"})
    assert_422(r, "Split adjustment makes")
    assert bar_count(s) == 0


def pd_dates(n: int) -> list[str]:
    import pandas as pd
    return [str(d.date()) for d in pd.bdate_range("2020-01-02", periods=n)]


BACKTEST_BASE = {"assets": ["AAA3", "BBB4"], "strategy": "BUY_AND_HOLD", "parameters": {}, "start_date": "2019-01-02",
                 "end_date": "2019-12-30", "initial_capital": 100000, "commission": 0.0005, "slippage": 0.0005, "currency": "BRL",
                 "risk_free": 0.0, "fractional_shares": True}
UNI = '"universe": {"type": "dynamic", "rebalance": "M", "filters": [{"criterion": "price", "op": ">", "value": %s}]}'
NONFINITE_BODIES = {
    "cap_nan": '"initial_capital": NaN', "cap_inf": '"initial_capital": Infinity', "com_nan": '"commission": NaN',
    "com_inf": '"commission": 1e999', "com_minf": '"commission": -Infinity', "slip_inf": '"slippage": Infinity',
    "slip_nan": '"slippage": NaN', "fee_nan": '"fixed_fee": NaN', "rf_inf": '"risk_free": Infinity', "rf_nan": '"risk_free": NaN',
    "param_nan": '"parameters": {"x": NaN}', "filter_inf": UNI % "Infinity", "filter_minf": UNI % "-Infinity", "filter_nan": UNI % "NaN",
    "filter_big": UNI % "1e999",
}


def _body(extra: str) -> str:
    key = extra.split(":")[0].strip('"')
    return json.dumps({k: v for k, v in BACKTEST_BASE.items() if k != key})[:-1] + ", " + extra + "}"


@pytest.mark.parametrize("name", sorted(NONFINITE_BODIES))
def test_f8_nan_and_infinity_in_a_backtest_body_are_422_never_500(api, name):
    c, _ = api
    r = c.post("/backtests", content=_body(NONFINITE_BODIES[name]), headers={"content-type": "application/json"})
    assert r.status_code == 422, (r.status_code, r.text[:300])
    def refuse(x):
        raise AssertionError(f"bare {x} in the answer")
    json.loads(r.text, parse_constant=refuse)                            # the answer is valid JSON: no bare NaN / Infinity
    assert r.json()["detail"]                                            # the JSON guard answers first (a message); the handler stays as a net


@pytest.mark.parametrize("name", ["cap_nan", "com_inf", "filter_nan", "param_nan"])
def test_f8_research_bodies_with_non_finite_numbers_are_422(api, name):
    c, _ = api
    cfg = _body(NONFINITE_BODIES[name])
    body = '{"name": "x", "config": ' + cfg + ', "grid": {"a": [1, 2]}, "metric": "sharpe"}'
    r = c.post("/research/sensitivity", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422, (r.status_code, r.text[:200])
    json.loads(r.text)


def test_f8_a_valid_config_is_unchanged_by_the_finite_check():
    from lmf_quant.backtest.config import BacktestConfig
    a = BacktestConfig.model_validate(BACKTEST_BASE)
    assert a.config_hash() == BacktestConfig.model_validate(json.loads(json.dumps(BACKTEST_BASE))).config_hash()
    nested = {**BACKTEST_BASE, "parameters": {"a": 1.5, "b": [1, 2.5], "c": {"d": 0.0}}}
    assert BacktestConfig.model_validate(nested).parameters == nested["parameters"]


def test_f19_invisible_characters_are_refused_in_identifiers_and_bidi_in_free_text(api):
    c, s = api
    for col, val in (("attribute", "rat‮ing"), ("attribute", "rat​ing"), ("symbol", "AAA​3"), ("source", "a\nb"),
                     ("source", "a‮b"), ("source", "a\rb"), ("attribute", "ra﻿ting")):
        r = post_attr(c, attr_file(**{col: val}), None)
        assert_422(r, "Row 2", f"column '{col}'")
        assert counts(s) == (0, 0, 0)
    for col, val in (("value", "evil‮txt"), ("note", "n⁧ote"), ("availability_evidence", "d‮oc")):
        extra = {"available_at": "2020-02-01"} if col == "availability_evidence" else {}
        assert_422(post_attr(c, attr_file(**{col: val}, **extra), None), f"column '{col}'", "bidirectional")
    assert_422(post_attr(c, attr_file(), "line1\nline2"), "Parameter 'source'")
    assert_422(post_attr(c, attr_file(), "a‮b"), "Parameter 'source'")
    assert_422(post_mem(c, table(["AAA3", "2020-01-01", "", "s​s"], header=MEM), "ZW", None), "column 'source'")
    assert counts(s) == (0, 0, 0)
    # allowed, and why: a ZWJ emoji sequence / Persian ZWNJ are legitimate text in a VALUE or a NOTE
    ok = attr_file(value="\U0001f468‍\U0001f469", note="می‌خواهم")
    assert post_attr(c, ok, None).status_code == 201


# --- re-audit: generic JSON guard through the API, identifiers --------------------------------------------------------------------------

def _raw(c, path: str, body: str | bytes):
    return c.post(path, content=body, headers={"content-type": "application/json"})


@pytest.mark.parametrize("path,body", [
    ("/research/sensitivity", '{"config": %s, "grid": {"fast_period": [NaN, 5]}, "metric": "sharpe"}' % json.dumps(BACKTEST_BASE)),
    ("/jobs", '{"kind": "sensitivity", "params": {"x": Infinity}}'),
    ("/jobs", '{"kind": "sensitivity", "params": {"x": [1, 1e999]}}'),
    ("/experiments", '{"name": "x", "study": {"dd_thresholds": [0.1, NaN]}}'),
    ("/backtests", json.dumps({**BACKTEST_BASE, "zzz": 0}).replace("0}", "NaN}")),
])
def test_f8_residual_nan_is_422_on_every_json_endpoint(api, path, body):
    c, _ = api
    r = _raw(c, path, body)
    assert r.status_code == 422 and "not finite" in r.json()["detail"], (path, r.status_code, r.text[:200])


@pytest.mark.parametrize("n", [49, 62, 65, 500, 3000, 100000])
def test_f8_residual_deep_nesting_is_422_not_500(api, n):
    c, _ = api
    for inner in ("NaN", "1"):
        body = json.dumps(BACKTEST_BASE)[:-1] + ', "zzz": ' + "[" * n + inner + "]" * n + "}"
        r = _raw(c, "/backtests", body)
        if n <= 62 and inner == "1":
            assert r.status_code == 422                                  # extra field is forbidden: the app's own 422
        elif inner == "NaN" and n <= 62:
            assert r.status_code == 422 and "not finite" in r.json()["detail"]
        else:
            assert r.status_code == 422 and ("nested" in r.json()["detail"] or "not finite" in r.json()["detail"]), (n, r.text[:200])
        json.loads(r.text)


def test_f8_residual_a_valid_json_body_still_reaches_the_application(api):
    c, _ = api
    r = _raw(c, "/backtests", json.dumps(BACKTEST_BASE))
    assert r.status_code != 422 or "not finite" not in r.text and "nested" not in r.text
    assert c.post("/universes/attributes", files={"file": ("a.csv", b"x")}).status_code in (422, 201)      # multipart is not inspected


def test_f19_residual_invisible_non_format_characters_via_the_api(api):
    c, s = api
    for col, val in (("attribute", "rat️ing"), ("symbol", "AAAㅤ"), ("source", "s⠀s"), ("attribute", "a b")):
        assert_422(post_attr(c, attr_file(**{col: val}), None), f"column '{col}'", "not allowed")
    assert counts(s) == (0, 0, 0)
