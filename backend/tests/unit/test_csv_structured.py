"""Structured CSV parsing (multi-asset B4). SYNTHETIC files; the mapping mimics a terminal export."""

import pytest

from lmf_quant.core.errors import ValidationError
from lmf_quant.data.csv_structured import ColumnMap, CsvSpec, file_sha256, parse_split, parse_structured_csv

NY = "America/New_York"


def csv(*rows, header="Date,Open,High,Low,Close,Volume,Dividends,Splits"):
    return ("\n".join([header, *rows]) + "\n").encode()


def test_dates_are_sessions_and_missing_bars_stay_missing():
    bars, rep = parse_structured_csv(csv("2024-06-10,10,11,9,10.5,100,,", "2024-06-11,10.5,11,10,10.8,120,,",
                                         "2024-06-13,10.8,11,10,10.9,90,,"), CsvSpec(), NY)
    assert [d.date().isoformat() for d in bars.index] == ["2024-06-10", "2024-06-11", "2024-06-13"]
    assert all(d.hour == 0 and str(d.tz) == "UTC" for d in bars.index)
    assert rep["output_rows"] == 3 and rep["timestamps"] == ["dates taken as session dates"]


def test_offset_timestamps_map_to_the_new_york_date_across_daylight_saving():
    # US close 16:00: 21:00Z in EST (before 2024-03-10), 20:00Z in EDT; 01:30Z is still the previous NY day
    rows = ["2024-03-08T21:00:00Z,1,1,1,1,1,,", "2024-03-11T20:00:00Z,2,2,2,2,1,,",
            "2024-03-13T01:30:00Z,3,3,3,3,1,,",
            "2024-11-01 16:00:00-04:00,4,4,4,4,1,,", "2024-11-04 16:00:00-05:00,5,5,5,5,1,,"]
    bars, rep = parse_structured_csv(csv(*rows), CsvSpec(), NY)
    assert [d.date().isoformat() for d in bars.index] == ["2024-03-08", "2024-03-11", "2024-03-12",
                                                          "2024-11-01", "2024-11-04"]
    assert rep["timestamps"] == ["offset-aware timestamps converted to the venue zone"]


def test_naive_timestamps_are_read_in_the_declared_zone():
    # 23:30 in Sao Paulo on the 11th is 22:30 in New York (EDT, June): still the 11th
    bars, _ = parse_structured_csv(csv("2024-06-11 23:30:00,1,1,1,1,1,,"), CsvSpec(timezone="America/Sao_Paulo"), NY)
    assert bars.index[0].date().isoformat() == "2024-06-11"
    # 02:00 in UTC on the 12th is 22:00 of the 11th in New York
    bars, _ = parse_structured_csv(csv("2024-06-12 02:00:00,1,1,1,1,1,,"), CsvSpec(timezone="UTC"), NY)
    assert bars.index[0].date().isoformat() == "2024-06-11"


@pytest.mark.parametrize("raw,ratio", [("2:1", 2.0), ("1:10", 0.1), ("3/2", 1.5), ("4", 4.0), ("0.5", 0.5),
                                       ("", 1.0), ("0", 1.0), (None, 1.0), ("abc", None), ("-2", None)])
def test_split_formats(raw, ratio):
    assert parse_split(raw) == (pytest.approx(ratio) if ratio else None)


def test_mapping_decimal_comma_and_rejections():
    spec = CsvSpec(columns=ColumnMap(date="Data", open="Abertura", high="Maxima", low="Minima", close="Fechamento",
                                     volume="Volume", dividends="Proventos", splits="Desdobramento"),
                   date_format="%d/%m/%Y", delimiter=";", decimal=",")
    content = ("Data;Abertura;Maxima;Minima;Fechamento;Volume;Proventos;Desdobramento;Moeda\n"
               "10/06/2024;1.010,50;1.020,00;1.000,00;1.015,25;100;0,50;;USD\n"
               "31/02/2024;1;1;1;1;1;;;USD\n"
               "11/06/2024;1;1;1;;1;;;USD\n"
               "12/06/2024;1;1;1;1;1;;xx;USD\n").encode()
    bars, rep = parse_structured_csv(content, spec, NY)
    assert bars["close"].tolist() == [1015.25] and bars["dividends"].tolist() == [0.5]
    reasons = [r["reason"] for r in rep["rejected_rows"]]
    assert reasons[:2] == ["invalid date", "missing close"] and reasons[2].startswith("invalid split (column 'Desdobramento')")
    assert rep["ignored_columns"] == ["Moeda"]


def test_duplicate_sessions_are_an_error():
    with pytest.raises(ValidationError, match="more than one row"):
        parse_structured_csv(csv("2024-06-10,1,1,1,1,1,,", "2024-06-10T20:00:00Z,2,2,2,2,1,,"), CsvSpec(), NY)


def test_missing_mapped_column_is_explicit():
    with pytest.raises(ValidationError, match="close='Fechamento'"):
        parse_structured_csv(csv("2024-06-10,1,1,1,1,1,,"), CsvSpec(columns=ColumnMap(close="Fechamento")), NY)


def test_file_hash_is_of_the_bytes():
    a, b = csv("2024-06-10,1,1,1,1,1,,"), csv("2024-06-10,1,1,1,1,2,,")
    assert file_sha256(a) != file_sha256(b) and len(file_sha256(a)) == 64
