"""B4.0.3: the three import limits introduced in B4.0.2, each at its minimum, its maximum and just outside.

1. dates 1800-01-01..2200-12-31 in the attribute and membership files (operational: the engine holds dates as pandas ns
   timestamps, 1677-2262; the live data starts in 1962, the oldest membership 1962-02-09);
2. at most 200,000 rows per attribute / membership file (operational: the validation is a Python loop, the byte limit of 25 MiB
   alone admits millions of one-character rows);
3. a split ratio in [1e-6, 1e6] in the price CSVs (economic sanity bound: the ledger holds 1e-4..1e3 over 73k events; the float range
   is guarded separately and cumulatively by ``split_adjust_checked``).

For every bound: the value that is accepted is STORED EXACTLY, the value just outside is refused with row, column, value and limit,
and a refused file leaves nothing behind (no partial processing; an existing membership set survives a refused re-import).
Tickers and values are SYNTHETIC."""

from __future__ import annotations

import csv
import io
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import func, select

from lmf_quant.core.errors import ValidationError
from lmf_quant.data.adjustments import split_adjust
from lmf_quant.data.csv_structured import SPLIT_MAX, SPLIT_MIN, ColumnMap, CsvSpec, parse_structured_csv, split_adjust_checked
from lmf_quant.data.providers.csv_provider import parse_csv
from lmf_quant.database.models import Asset, AssetAttribute, AssetAttributeVersion, UniverseMembership
from lmf_quant.database.seed import seed_reference_data
from lmf_quant.services import universes as svc

pytestmark = pytest.mark.integration
HEAD = ["symbol", "attribute", "valid_from", "value"]
LIMIT_TEXT = "1800-01-01..2200-12-31"


@pytest.fixture
def world(db_session):
    seed_reference_data(db_session)
    for s in ("AAA3", "BBB4", "CCC5", "DDD6", "EEE7"):
        db_session.add(Asset(symbol=s, asset_class="equity", currency="BRL", exchange="BVMF"))
    db_session.flush()
    return db_session


def table(*rows, header=HEAD) -> bytes:
    out = io.StringIO(newline="")
    w = csv.writer(out, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return out.getvalue().encode()


def counts(s) -> tuple[int, int, int]:
    return tuple(s.scalar(select(func.count()).select_from(m)) for m in (AssetAttribute, AssetAttributeVersion, UniverseMembership))


def refused(fn, *fragments) -> str:
    with pytest.raises(ValidationError) as exc:
        fn()
    msg = str(exc.value)
    for f in fragments:
        assert f in msg, (f, msg)
    return msg


# --- 1. dates ------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("day", ["1800-01-01", "2200-12-31"])
def test_attribute_valid_from_at_both_limits_is_accepted_and_stored_exactly(world, day):
    out = svc.import_attributes(world, table(["AAA3", "sector", day, "Energy"]), "synthetic")
    assert out["rows"] == 1
    assert world.scalars(select(AssetAttribute.valid_from)).one() == date.fromisoformat(day)
    assert world.scalars(select(AssetAttributeVersion.valid_from)).one() == date.fromisoformat(day)


@pytest.mark.parametrize("day", ["1799-12-31", "2201-01-01"])
def test_attribute_valid_from_just_outside_is_refused_naming_row_column_value_and_limit_and_nothing_is_written(world, day):
    content = table(["AAA3", "sector", "2020-01-01", "Energy"], ["AAA3", "sector", day, "Old"])        # the bad row is line 3
    msg = refused(lambda: svc.import_attributes(world, content, "synthetic"), "Row 3", "column 'valid_from'", day, LIMIT_TEXT)
    assert "open end" not in msg                                         # valid_from has no open end: no hint
    assert counts(world) == (0, 0, 0)                                    # the good row 2 was not stored either


@pytest.mark.parametrize("day,ok", [("1800-01-01", True), ("2200-12-31", True), ("1799-12-31", False), ("2201-01-01", False)])
def test_attribute_valid_to_limits(world, day, ok):
    content = table(["AAA3", "sector", "1800-01-01", "Energy", day], header=HEAD + ["valid_to"])
    if ok:
        svc.import_attributes(world, content, "synthetic")
        assert world.scalars(select(AssetAttribute.valid_from)).one() == date(1800, 1, 1)
        assert world.scalars(select(AssetAttributeVersion.valid_to)).one() == date.fromisoformat(day)
    else:
        refused(lambda: svc.import_attributes(world, content, "synthetic"), "Row 2", "column 'valid_to'", day, LIMIT_TEXT,
                "leave it empty for an open end")
        assert counts(world) == (0, 0, 0)


def test_attribute_available_at_limits(world):
    """available_at is an INSTANT (an offset is converted to UTC): its date is bounded below by 1800-01-01 UTC. The upper limit
    2200-12-31 is unreachable in practice - an instant after the import is refused earlier as 'in the future' - but 2201 is named."""
    head = HEAD + ["available_at"]

    def run(value):
        return lambda: svc.import_attributes(world, table(["AAA3", "sector", "1800-01-01", "Energy", value], header=head), "synthetic")

    run("1800-01-01")()                                                  # a date: the END of that UTC day
    run("1800-01-01T00:00:00+00:00")()                                   # the first instant of the minimum day
    refused(run("1799-12-31T23:59:59+00:00"), "Row 2", "column 'available_at'", "1799-12-31T23:59:59+00:00", LIMIT_TEXT)
    refused(run("1800-01-01T00:00:00+05:00"), "column 'available_at'", LIMIT_TEXT)     # = 1799-12-31T19:00Z: the instant is out
    refused(run("2201-01-01"), "column 'available_at'", "2201-01-01", LIMIT_TEXT)
    refused(run("2200-12-31"), "in the future of this import")           # inside the limit, refused because nothing is published yet
    assert counts(world)[:2] == (1, 2)                                   # the two accepted versions only (same key: v1 then v2)


@pytest.mark.parametrize("column,day,ok", [("start_date", "1800-01-01", True), ("start_date", "2200-12-31", True),
                                           ("start_date", "1799-12-31", False), ("start_date", "2201-01-01", False),
                                           ("end_date", "1800-01-01", True), ("end_date", "2200-12-31", True),
                                           ("end_date", "1799-12-31", False), ("end_date", "2201-01-01", False)])
def test_membership_date_limits(world, column, day, ok):
    row = ["AAA3", "1800-01-01", day] if column == "end_date" else ["AAA3", day, ""]
    content = table(row, header=["symbol", "start_date", "end_date"])
    if ok:
        svc.import_membership(world, "S", content, "synthetic")
        m = world.scalars(select(UniverseMembership)).one()
        assert (m.start_date, m.end_date) == ((date(1800, 1, 1), date.fromisoformat(day)) if column == "end_date"
                                              else (date.fromisoformat(day), None))
    else:
        msg = refused(lambda: svc.import_membership(world, "S", content, "synthetic"), "Row 2", f"column '{column}'", day, LIMIT_TEXT)
        assert ("leave it empty for an open end" in msg) == (column == "end_date")
        assert counts(world)[2] == 0


def test_a_refused_membership_file_keeps_the_existing_set_untouched(world):
    svc.import_membership(world, "S", table(["AAA3", "2020-01-01", ""], header=["symbol", "start_date", "end_date"]), "synthetic")
    bad = table(["BBB4", "2020-01-01", ""], ["CCC5", "1799-12-31", ""], header=["symbol", "start_date", "end_date"])
    refused(lambda: svc.import_membership(world, "S", bad, "synthetic"), "Row 3", "1799-12-31")
    (m,) = world.scalars(select(UniverseMembership)).all()
    assert (m.asset_id, m.start_date, m.end_date) == (world.scalars(select(Asset.id).where(Asset.symbol == "AAA3")).one(),
                                                      date(2020, 1, 1), None)


def test_an_open_end_is_an_empty_cell_and_a_far_date_is_not_an_open_end(world):
    svc.import_membership(world, "S", table(["AAA3", "1962-02-09", ""], header=["symbol", "start_date", "end_date"]), "synthetic")
    assert world.scalars(select(UniverseMembership.end_date)).one() is None
    refused(lambda: svc.import_membership(world, "S2", table(["AAA3", "1962-02-09", "9999-12-31"],
                                                              header=["symbol", "start_date", "end_date"]), "synthetic"),
            "9999-12-31", "leave it empty for an open end")


PRICE6 = "Date,Open,High,Low,Close,Volume\n"


@pytest.mark.parametrize("route", ["structured", "legacy"])
def test_price_csv_dates_follow_the_same_limit_and_a_row_outside_is_rejected_named_never_dropped(route):
    """pandas 3 parses 0001-01-02 and 9999-12-30 without complaint, and the runner then needs ns timestamps (1677-2262): a bar
    outside 1800-01-01..2200-12-31 is a REJECTED ROW naming the cell and the limit (min and max are accepted, stored exactly)."""
    days = ["1800-01-01", "2200-12-31", "1799-12-31", "2201-01-01", "0001-01-02", "9999-12-30", "1677-09-21", "2262-04-12", "2020-01-02"]
    body = PRICE6 + "".join(f"{d},1,1,1,{k + 1},1\n" for k, d in enumerate(days))
    if route == "structured":
        bars, rep = parse_structured_csv(body.encode(), CsvSpec(), "UTC")
        rejected = rep["rejected_rows"]
    else:
        res = parse_csv(body)
        bars, rejected = res.bars, res.rejected_rows
    assert [r["row"] for r in rejected] == [4, 5, 6, 7, 8, 9]
    assert [r["raw"]["Date"] for r in rejected] == days[2:8]
    for r in rejected:
        assert r["reason"] == f"date '{r['raw']['Date']}' is outside {LIMIT_TEXT}"
    assert dict(zip([t.date().isoformat() for t in bars.index], bars["close"].tolist(), strict=True)) == {
        "1800-01-01": 1.0, "2200-12-31": 2.0, "2020-01-02": 9.0}                 # stored exactly, each on its own day


def test_price_csv_far_offset_aware_timestamps_are_rejected_rows_not_a_500():
    body = (PRICE6 + "0001-01-02T00:00:00Z,1,1,1,1,1\n9999-12-30T23:00:00+00:00,1,1,1,1,1\n"
            "1800-01-01T00:00:00+05:00,1,1,1,1,1\n2020-01-02T00:00:00Z,1,1,1,2,1\n")
    bars, rep = parse_structured_csv(body.encode(), CsvSpec(), "UTC")             # 1800-01-01T00:00+05:00 is 1799-12-31 in UTC
    assert [r["row"] for r in rep["rejected_rows"]] == [2, 3, 4] and len(bars) == 1
    assert all("is outside 1800-01-01..2200-12-31" in r["reason"] for r in rep["rejected_rows"])


def test_the_date_limits_of_the_three_import_paths_are_one_and_the_same():
    from lmf_quant.data.csv_structured import DATE_MAX_YEAR, DATE_MIN_YEAR, DATE_RANGE
    assert (date(DATE_MIN_YEAR, 1, 1), date(DATE_MAX_YEAR, 12, 31)) == (svc.DATE_MIN, svc.DATE_MAX)
    assert DATE_RANGE == LIMIT_TEXT


# --- 2. the row cap -------------------------------------------------------------------------------------------------------------

CAP = 200_000


def attribute_file(n: int) -> bytes:
    """n distinct keys: 10 attributes x ceil(n/10) consecutive days from 1800-01-01 (valid, one asset)."""
    per = -(-n // 10)
    d0 = date(1800, 1, 1)
    lines = ["symbol,attribute,valid_from,value"]
    k = 0
    for a in range(10):
        for j in range(per):
            if k == n:
                break
            lines.append(f"AAA3,a{a:02d},{(d0 + timedelta(days=j)).isoformat()},{k}")
            k += 1
    return ("\n".join(lines) + "\n").encode()


def test_the_cap_itself_is_accepted_by_the_reader_with_blank_lines_not_counted():
    body = attribute_file(CAP)
    df = svc._read_csv(body + b"\n\n,,,\n", svc.ATTRIBUTE_COLUMNS)
    assert len(df) == CAP and int(df[svc.LINE].iloc[-1]) == CAP + 1


def test_one_row_over_the_cap_is_refused_before_any_work_naming_the_row_the_cap_and_the_remedy(world):
    body = attribute_file(CAP + 1)
    t0 = time.perf_counter()
    msg = refused(lambda: svc.import_attributes(world, body, "synthetic"), f"Row {CAP + 2}", f"more than {CAP} rows",
                  f"split it into files of at most {CAP} rows", "nothing was imported")
    assert time.perf_counter() - t0 < 10                                 # refused at read time, not after validating 200k rows
    assert msg.count("\n") == 0
    assert counts(world) == (0, 0, 0)
    mem = ("symbol,start_date,end_date\n" + "AAA3,2020-01-01,\n" * (CAP + 1)).encode()
    refused(lambda: svc.import_membership(world, "S", mem, "synthetic"), f"Row {CAP + 2}", f"more than {CAP} rows")
    assert counts(world) == (0, 0, 0)


def test_a_ragged_row_past_the_cap_is_reported_as_the_cap(world):
    body = attribute_file(CAP) + b"AAA3,a00\n"
    refused(lambda: svc.import_attributes(world, body, "synthetic"), f"more than {CAP} rows")


def test_a_file_of_exactly_the_cap_is_imported_whole_and_exact(world):
    """200,000 attribute rows: all stored, none dropped; the elapsed time is printed (-s) as the evidence of the request cost."""
    body = attribute_file(CAP)
    t0 = time.perf_counter()
    out = svc.import_attributes(world, body, "synthetic")
    dt = time.perf_counter() - t0
    print(f"\n[b403] attribute import of {CAP} rows: {dt:.1f} s, {len(body) / 2**20:.2f} MiB")
    assert out["rows"] == CAP and out["versions_added"] == CAP and out["unchanged"] == 0
    assert counts(world)[:2] == (CAP, CAP)
    assert world.scalar(select(func.sum(AssetAttribute.value_num))) == CAP * (CAP - 1) / 2          # every value, exactly
    assert world.scalar(select(func.min(AssetAttribute.valid_from))) == date(1800, 1, 1)
    assert dt < 120


def test_a_membership_file_of_exactly_the_cap_is_imported_whole(world):
    d0 = date(1800, 1, 1)
    rows = []
    for sym in ("AAA3", "BBB4", "CCC5", "DDD6"):                          # one-day spans every other day: no overlap
        for j in range(CAP // 4):
            d = (d0 + timedelta(days=2 * j)).isoformat()
            rows.append([sym, d, d])
    t0 = time.perf_counter()
    out = svc.import_membership(world, "BIG", table(*rows, header=["symbol", "start_date", "end_date"]), "synthetic")
    print(f"\n[b403] membership import of {CAP} rows: {time.perf_counter() - t0:.1f} s")
    assert out["rows"] == CAP and counts(world)[2] == CAP and out["open_memberships"] == 0


def test_a_realistic_daily_series_fits_as_change_points_not_as_daily_rows():
    """Why the cap does not block shares outstanding: an attribute is a STEP function (valid from valid_from until the next row,
    attribute_pit), so a daily file repeats one value for nothing; 2,000 listings x 20 years x 4 changes a year is 160,000 rows."""
    assert 2000 * 20 * 4 <= CAP < 2000 * 20 * 252


# --- 3. split ratio bounds ---------------------------------------------------------------------------------------------------

SPEC = CsvSpec(columns=ColumnMap(date="Date", open="Open", high="High", low="Low", close="Close", volume="Volume",
                                 dividends="Dividends", splits="Splits"))
PRICE_HEAD = "Date,Open,High,Low,Close,Volume,Dividends,Splits\n"


def prices(cell: str, *, before: int = 1) -> str:
    """`before` ordinary bars, then one bar whose Splits cell is `cell`, then an ordinary one."""
    rows = [f"2020-01-{2 + k:02d},10,10,10,10,100,0,1\n" for k in range(before)]
    return PRICE_HEAD + "".join(rows) + f"2020-02-03,10,10,10,10,100,0,{cell}\n2020-02-04,11,11,11,11,100,0,1\n"


STRUCTURED_ONLY = {"1:1000000": 1e6, "1000000:1": 1e6, "1:1000001": None, "1000001:1": None, "1:1.000001e6": None}
AT_MIN = ["1e-6", "1e-06", "0.000001", "0.0000010", "1E-6", ".000001"]
AT_MAX = ["1e6", "1E6", "1000000", "1000000.0", "1.0e6", "1000000.000"]
OUTSIDE_LOW = ["0.999999e-6", "9.99999e-7", "0.0000009999999", "1e-7", "1e-9"]
OUTSIDE_HIGH = ["1.000001e6", "1000001", "1000000.5", "1e7", "9e9"]


def stored_ratio(cell: str, route: str) -> float:
    if route == "structured":
        bars, rep = parse_structured_csv(prices(cell).encode(), SPEC, "UTC")
        assert rep["rejected_rows"] == []
    else:
        res = parse_csv(prices(cell))
        assert res.rejected_rows == []
        bars = res.bars
    assert len(bars) == 3
    return float(bars["split_ratio"].iloc[1])


def rejection(cell: str, route: str) -> dict:
    if route == "structured":
        bars, rep = parse_structured_csv(prices(cell).encode(), SPEC, "UTC")
        rejected = rep["rejected_rows"]
    else:
        res = parse_csv(prices(cell))
        bars, rejected = res.bars, res.rejected_rows
    (rej,) = rejected
    assert len(bars) == 2 and bars["split_ratio"].tolist() == [1.0, 1.0]            # the refused row is absent, the others intact
    assert (bars["close"].tolist(), bars["volume"].tolist()) == ([10.0, 11.0], [100.0, 100.0])
    return rej


@pytest.mark.parametrize("route", ["structured", "legacy"])
@pytest.mark.parametrize("cell", AT_MIN)
def test_split_ratio_at_the_minimum_is_stored_exactly(cell, route):
    assert stored_ratio(cell, route) == SPLIT_MIN == 1e-6


@pytest.mark.parametrize("route", ["structured", "legacy"])
@pytest.mark.parametrize("cell", AT_MAX)
def test_split_ratio_at_the_maximum_is_stored_exactly(cell, route):
    assert stored_ratio(cell, route) == SPLIT_MAX == 1e6


@pytest.mark.parametrize("cell,expect", [("1:1000000", 1e-6), ("1000000:1", 1e6), ("1:10", 0.1), ("3:2", 1.5)])
def test_a_to_b_ratios_at_the_limits_structured(cell, expect):
    assert stored_ratio(cell, "structured") == expect


@pytest.mark.parametrize("route", ["structured", "legacy"])
@pytest.mark.parametrize("cell,shown", [(c, s) for c, s in zip(OUTSIDE_LOW, ["9.99999e-07", "9.99999e-07", "9.999999e-07", "1e-07", "1e-09"],
                                                               strict=True)]
                         + [(c, s) for c, s in zip(OUTSIDE_HIGH, ["1000001", "1000001", "1000000.5", "10000000", "9000000000"], strict=True)])
def test_split_ratio_just_outside_is_a_rejected_row_naming_row_column_value_and_limit(cell, shown, route):
    rej = rejection(cell, route)
    assert rej["row"] == 3                                               # header = row 1; the split is on the second data row
    assert "'Splits'" in rej["reason"] or "'split_ratio'" in rej["reason"] or "Splits" in rej["reason"]
    assert "outside [1e-06, 1e+06]" in rej["reason"] and shown in rej["reason"]      # the value is not rounded to the limit
    assert "not a split" in rej["reason"] and "new unit or currency" in rej["reason"]
    assert next(v for k, v in rej["raw"].items() if k in ("Splits", "split_ratio", "splits")) == cell


@pytest.mark.parametrize("cell", ["1:1000001", "1000001:1", "0.999999:1000000"])
def test_a_to_b_just_outside_is_a_rejected_row_structured(cell):
    rej = rejection(cell, "structured")
    assert rej["row"] == 3 and "outside [1e-06, 1e+06]" in rej["reason"] and repr(cell) in rej["reason"]


@pytest.mark.parametrize("route", ["structured", "legacy"])
def test_split_ratio_zero_or_empty_is_no_split_and_negative_or_non_finite_is_refused(route):
    for cell in ("0", "", "0.0"):
        assert stored_ratio(cell, route) == 1.0
    for cell in ("-2", "-1e-6", "inf", "1e400", "1e-400"):
        rej = rejection(cell, route)
        assert rej["row"] == 3 and "split" in rej["reason"].lower()


def test_a_price_file_whose_only_row_is_refused_for_its_ratio_is_a_422_and_creates_nothing(world):
    from lmf_quant.core.enums import InstrumentType
    from lmf_quant.services.csv_import import import_structured_csv
    body = (PRICE_HEAD + "2020-02-03,10,10,10,10,100,0,1000001\n").encode()
    with pytest.raises(ValidationError, match="No valid rows"):
        import_structured_csv(world, body, "p.csv", SPEC, ticker="NEW9", venue="BVMF", currency="BRL",
                              instrument_type=InstrumentType.STOCK, source="synthetic")
    assert world.scalars(select(Asset).where(Asset.symbol == "NEW9:BVMF")).first() is None      # no listing was created either


# --- 3b. the cumulative guard (what the per-event bound does not cover) ------------------------------------------------------

def adjust_frame(n: int, ratio: float, *, price=10.0, volume=100.0, dividends=0.0) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=n, tz="UTC")
    return pd.DataFrame({"open": price, "high": price, "low": price, "close": price, "adj_close": price, "volume": volume,
                         "dividends": dividends, "split_ratio": ratio}, index=idx)


@pytest.mark.parametrize("ratio", [1e6, 1e-6])
def test_the_cumulative_ratio_of_max_splits_is_accepted_while_finite_and_refused_at_the_first_overflow(ratio):
    ok = adjust_frame(52, ratio)                                         # 51 later splits: |ratio|^51 = 1e+-306, still a float
    out = split_adjust_checked(ok, split_adjust)
    assert np.isfinite(out.to_numpy()).all() and (out[["open", "close", "volume"]] > 0).all().all()
    with pytest.raises(ValidationError, match="Split adjustment makes"):
        split_adjust_checked(adjust_frame(53, ratio), split_adjust)     # 1e312: inf (or 0 / subnormal), never stored


def test_a_positive_volume_or_dividend_is_never_zeroed_or_made_subnormal_by_the_adjustment():
    """Prices stay finite here (price 1e-300), so only volume / dividends show the loss: the guard covers every column."""
    for n in (53, 54):                                                   # cum = 1e-312, 1e-318: subnormal, prices still finite
        with pytest.raises(ValidationError, match="'volume' non-finite, zero or subnormal on 2020-01-01"):
            split_adjust_checked(adjust_frame(n, 1e-6, price=1e-300, volume=1.0), split_adjust)
    with pytest.raises(ValidationError, match="'dividends' non-finite, zero or subnormal"):
        split_adjust_checked(adjust_frame(52, 1e6, dividends=1e-10), split_adjust)            # 1e-10 / 1e306 = 1e-316
    ok = adjust_frame(52, 1e-6, price=1e-300, volume=1.0)                # volume 1 x 1e-306: normal
    assert split_adjust_checked(ok, split_adjust)["volume"].iloc[0] == pytest.approx(1e-306)
    zero = adjust_frame(54, 1e-6, price=1e-300, volume=0.0)              # an existing zero volume stays zero: not a new loss
    assert (split_adjust_checked(zero, split_adjust)["volume"] == 0.0).all()


def test_the_per_event_limit_values_are_the_documented_ones():
    assert (SPLIT_MIN, SPLIT_MAX) == (1e-6, 1e6)
    assert (svc.DATE_MIN, svc.DATE_MAX) == (date(1800, 1, 1), date(2200, 12, 31)) and svc.MAX_ROWS == CAP
