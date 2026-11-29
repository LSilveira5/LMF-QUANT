"""COTAHIST parsing on synthetic fixed-width records (layout documented in the provider)."""

import zipfile
from datetime import date

import pandas as pd
import pytest

from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import ProviderError
from lmf_quant.data.providers.b3_cotahist import B3CotahistProvider, parse_cotahist


def record(day, codneg, tpmerc="010", bdi="02", nomres="EMPRESA", especi="ON  NM", o=1000, h=1100, lo=990, avg=1050,
           c=1080, bid=1079, ask=1081, trades=10, shares=5000, fin=5_250_000, fatcot=1, isin="BRXXXXACNOR0"):
    """Build one 245-byte type-01 record; prices in cents (2 implied decimals)."""
    f = [
        "01", day, bdi, f"{codneg:<12}", tpmerc, f"{nomres:<12}", f"{especi:<10}", "   ", "R$  ",
        f"{o:013d}", f"{h:013d}", f"{lo:013d}", f"{avg:013d}", f"{c:013d}", f"{bid:013d}", f"{ask:013d}",
        f"{trades:05d}", f"{shares:018d}", f"{fin:018d}", "0" * 13, "0", "99991231", f"{fatcot:07d}", "0" * 13,
        f"{isin:<12}", "001",
    ]
    line = "".join(f)
    assert len(line) == 245, len(line)
    return line


@pytest.fixture
def zfile(tmp_path):
    lines = ["00COTAHIST.2024BOVESPA 20240110".ljust(245),
             record("20240103", "ABCD3", c=1080),
             record("20240102", "ABCD3", c=1000, o=990),
             record("20240102", "ABCD3F", tpmerc="020", bdi="96"),        # fractional market: excluded
             record("20240102", "OLD3", o=240_000, h=260_000, lo=230_000, avg=250_000,
                    c=250_000, fatcot=1000),                               # quoted per 1000 shares
             "99COTAHIST.2024BOVESPA 20240110".ljust(245)]
    p = tmp_path / "COTAHIST_A2024.ZIP"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("COTAHIST_A2024.TXT", "\r\n".join(lines) + "\r\n")
    return p


def test_parse_cash_market_only_and_price_scaling(zfile):
    df = parse_cotahist(zfile)
    assert set(df["codneg"]) == {"ABCD3", "OLD3"}
    abcd = df[df["codneg"] == "ABCD3"]
    assert abcd["date"].tolist() == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]  # sorted
    assert abcd["close"].tolist() == [10.00, 10.80] and abcd["open"].iloc[0] == 9.90
    assert abcd["fin_volume"].iloc[0] == 52_500.0 and abcd["shares"].iloc[0] == 5000
    assert df[df["codneg"] == "OLD3"]["close"].iloc[0] == pytest.approx(2.5)  # 2500.00 / 1000


def test_fetch_bars_raw_and_reference(zfile, tmp_path):
    prov = B3CotahistProvider(cache_dir=tmp_path.parent / tmp_path.name / "..")
    prov.cache_dir = tmp_path  # use the synthetic file as the cached 2024 archive
    prov._stale = lambda path, year: not path.exists()  # noqa: SLF001 - no download in tests
    bars = prov.fetch_bars("ABCD3", Frequency.D1, date(2024, 1, 1), date(2024, 1, 31))
    assert bars["close"].tolist() == [10.0, 10.8]
    assert bars["adj_close"].isna().all() and (bars["dividends"] == 0).all()  # raw: no corporate actions
    assert bars.attrs["provider_lineage"]["archives"][0]["sha256"]
    ref = prov.instrument_reference("ABCD3", [2024])
    assert ref["isin"] == ["BRXXXXACNOR0"] and ref["bdi_label"] == ["shares (standard lot)"]
    assert prov.fetch_bars("NOPE3", Frequency.D1, date(2024, 1, 1), date(2024, 1, 31)).empty


def test_zero_quote_fields_are_missing_not_zero(tmp_path):
    p = tmp_path / "COTAHIST_A2024.ZIP"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("COTAHIST_A2024.TXT", record("20240102", "ZERO3", o=0, h=0, lo=0, avg=0, c=0) + "\r\n")
    df = parse_cotahist(p)
    assert df[["open", "high", "low", "avg", "close"]].isna().all().all()


def test_truncated_parsed_cache_is_rebuilt_from_the_zip(zfile, tmp_path):
    prov = B3CotahistProvider(cache_dir=tmp_path)
    prov.cache_dir = tmp_path
    prov._stale = lambda path, year: not path.exists()  # noqa: SLF001 - no download in tests
    first = prov.year_frame(2024)
    cache = prov._parsed_path(2024)  # noqa: SLF001
    cache.write_bytes(cache.read_bytes()[: cache.stat().st_size // 2])   # a save cut short
    prov._frames.clear()  # noqa: SLF001
    pd.testing.assert_frame_equal(prov.year_frame(2024), first)
    pd.read_pickle(cache)                                                # rewritten complete
    assert not list(tmp_path.glob("*.part"))


def test_plain_ticker_never_concatenates_two_instruments(zfile, tmp_path):
    # The same B3 ticker can be re-used after an instrument change.  A single price
    # series must not silently join the two economic instruments.
    p = tmp_path / "COTAHIST_A2024.ZIP"
    lines = [
        "00COTAHIST.2024BOVESPA 20240110".ljust(245),
        record("20240102", "REUSE3", isin="BRFIRSTACN01"),
        record("20240103", "REUSE3", isin="BRSECONDXN01"),
        "99COTAHIST.2024BOVESPA 20240110".ljust(245),
    ]
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("COTAHIST_A2024.TXT", "\r\n".join(lines) + "\r\n")
    prov = B3CotahistProvider(cache_dir=tmp_path)
    prov.cache_dir = tmp_path
    with pytest.raises(ProviderError, match="ambiguous ticker"):
        prov.fetch_bars("REUSE3", Frequency.D1, date(2024, 1, 1), date(2024, 1, 31))


def test_exact_duplicate_is_deduplicated_but_conflicting_duplicate_is_rejected(tmp_path):
    line = record("20240102", "DUPL3")
    p = tmp_path / "COTAHIST_A2024.ZIP"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("COTAHIST_A2024.TXT", "\r\n".join([line, line]) + "\r\n")
    assert len(parse_cotahist(p)) == 1

    conflict = record("20240102", "DUPL3", c=1090)
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("COTAHIST_A2024.TXT", "\r\n".join([line, conflict]) + "\r\n")
    with pytest.raises(ProviderError, match="conflicting duplicate"):
        parse_cotahist(p)


def test_inconsistent_ohlc_is_rejected(tmp_path):
    p = tmp_path / "COTAHIST_A2024.ZIP"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("COTAHIST_A2024.TXT", record("20240102", "BAD3", h=900) + "\r\n")
    with pytest.raises(ProviderError, match="invalid OHLCV quality"):
        parse_cotahist(p)


def test_specification_changes_are_scoped_to_each_isin(tmp_path):
    p = tmp_path / "COTAHIST_A2024.ZIP"
    lines = [
        record("20240102", "REUSE3", especi="ON", isin="BRFIRSTACN01"),
        record("20240103", "REUSE3", especi="PN", isin="BRFIRSTACN01"),
        record("20240104", "REUSE3", especi="CI", isin="BRSECONDXN01"),
    ]
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("COTAHIST_A2024.TXT", "\r\n".join(lines) + "\r\n")
    prov = B3CotahistProvider(cache_dir=tmp_path)
    prov.cache_dir = tmp_path
    ref = prov.instrument_reference("REUSE3", [2024])
    assert ref["specification_changes"] == [
        {"date": "2024-01-02", "isin": "BRFIRSTACN01", "specification": "ON"},
        {"date": "2024-01-03", "isin": "BRFIRSTACN01", "specification": "PN"},
        {"date": "2024-01-04", "isin": "BRSECONDXN01", "specification": "CI"},
    ]
