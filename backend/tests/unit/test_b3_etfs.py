"""B3 ETFs from COTAHIST (multi-asset B3): instrument-level series (TICKER@ISIN), tickers carried by
several ISINs, provisional fund-kind rule. Synthetic records; the real-history checks are in
test_b3_etfs_real.py."""

import zipfile
from datetime import date

import pytest

from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import ProviderError
from lmf_quant.data.providers.b3_cotahist import (
    B3CotahistProvider,
    classify_fund,
    split_provider_symbol,
)
from tests.unit.test_b3_cotahist import record

ISIN_ETF, ISIN_OLD, ISIN_NEW = "BRXETFCTF001", "BRRGHTR01M10", "BRRGHTR02M18"


@pytest.fixture
def prov(tmp_path):
    lines = ["00COTAHIST.2024BOVESPA 20240110".ljust(245),
             record("20240102", "XETF11", bdi="14", nomres="ISHARES XETF", especi="CI", o=9_900, h=10_100,
                    lo=9_800, avg=10_000, c=10_000, isin=ISIN_ETF),
             record("20240103", "XETF11", bdi="14", nomres="ISHARES XETF", especi="CI  ATZ", o=10_000, h=10_200,
                    lo=9_900, avg=10_100, c=10_100,
                    isin=ISIN_ETF),
             record("20240104", "XETF11", bdi="14", nomres="ISHARES XETF", especi="CI", o=10_100, h=10_300,
                    lo=10_000, avg=10_200, c=10_200, isin=ISIN_ETF),
             record("20240102", "AGRO11", bdi="14", nomres="FIAGRO AGRO", especi="CI", isin="BRAGROCTF009"),
             # a ticker re-used by another instrument: the old ISIN until Jan 3, the new one from Jan 4
             record("20240102", "RGHT12", bdi="02", nomres="EMPRESA", especi="DIR", o=45, h=55, lo=40, avg=50,
                    c=50, isin=ISIN_OLD),
             record("20240103", "RGHT12", bdi="02", nomres="EMPRESA", especi="DIR", o=35, h=45, lo=30, avg=40,
                    c=40, isin=ISIN_OLD),
             record("20240104", "RGHT12", bdi="02", nomres="EMPRESA", especi="DIR", o=65, h=75, lo=60, avg=70,
                    c=70, isin=ISIN_NEW),
             # two instruments under one ticker on the same day
             record("20240102", "DUAL11", bdi="14", nomres="IT NOW DUAL", especi="CI", o=90, h=110, lo=80, avg=100,
                    c=100, isin="BRDUALCTF001"),
             record("20240102", "DUAL11", bdi="14", nomres="IT NOW DUAL", especi="CI", o=190, h=210, lo=180, avg=200,
                    c=200, isin="BRDUALCTF002"),
             "99COTAHIST.2024BOVESPA 20240110".ljust(245)]
    with zipfile.ZipFile(tmp_path / "COTAHIST_A2024.ZIP", "w") as z:
        z.writestr("COTAHIST_A2024.TXT", "\r\n".join(lines) + "\r\n")
    p = B3CotahistProvider(cache_dir=tmp_path)
    p.cache_dir = tmp_path
    p._stale = lambda path, year: not path.exists()  # noqa: SLF001 - no download in tests
    return p


JAN = (date(2024, 1, 1), date(2024, 1, 31))


def test_provider_symbol_with_isin():
    assert split_provider_symbol("bova11@brbovactf003") == ("BOVA11", "BRBOVACTF003")
    assert split_provider_symbol(" PETR4 ") == ("PETR4", None)


def test_etf_bars_preserve_raw_prices_volume_and_dates(prov):
    bars = prov.fetch_bars(f"XETF11@{ISIN_ETF}", Frequency.D1, *JAN)
    assert [d.day for d in bars.index] == [2, 3, 4]
    assert bars["close"].tolist() == [100.0, 101.0, 102.0]
    assert (bars["volume"] == 5000).all()
    assert bars["adj_close"].isna().all() and (bars["dividends"] == 0).all() and (bars["split_ratio"] == 1).all()
    assert bars.equals(prov.fetch_bars("XETF11", Frequency.D1, *JAN))      # single ISIN: same series
    assert "provider_note" not in bars.attrs


def test_isin_selects_one_instrument_of_a_reused_ticker(prov):
    old = prov.fetch_bars(f"RGHT12@{ISIN_OLD}", Frequency.D1, *JAN)
    new = prov.fetch_bars(f"RGHT12@{ISIN_NEW}", Frequency.D1, *JAN)
    assert old["close"].tolist() == [0.5, 0.4] and new["close"].tolist() == [0.7]
    with pytest.raises(ProviderError, match="TICKER@ISIN"):
        prov.fetch_bars("RGHT12", Frequency.D1, *JAN)


def test_two_instruments_on_the_same_day_are_an_error(prov):
    with pytest.raises(ProviderError, match="TICKER@ISIN"):
        prov.fetch_bars("DUAL11", Frequency.D1, *JAN)
    assert prov.fetch_bars("DUAL11@BRDUALCTF002", Frequency.D1, *JAN)["close"].tolist() == [2.0]


def test_listing_is_per_ticker_and_isin(prov):
    lst = prov.list_instruments(2024)
    rg = lst[lst["codneg"] == "RGHT12"].sort_values("first_date")
    assert rg["isin"].tolist() == [ISIN_OLD, ISIN_NEW] and rg["sessions"].tolist() == [2, 1]


def test_reference_keeps_specification_changes_uninterpreted(prov):
    ref = prov.instrument_reference(f"XETF11@{ISIN_ETF}", [2024])
    assert ref["isin"] == [ISIN_ETF] and ref["bdi"] == ["14"]
    assert [c["specification"] for c in ref["specification_changes"]] == ["CI", "CI ATZ", "CI"]


@pytest.mark.parametrize("name,especi,bdi,kind", [
    # names as they appear in the 2024-2026 COTAHIST files
    ("ISHARES BOVA", "CI", "14", "ETF"), ("IT NOW IDIV", "CI", "14", "ETF"), ("XPETFACWI", "CI", "14", "ETF"),
    ("TREND OURO", "CI", "14", "ETF"), ("HASHDEX NCI", "CI", "14", "ETF"),
    ("FIAGRO AAGR", "CI", "14", "FIAGRO"), ("FI AGRO FYTO", "CI ER", "14", "FIAGRO"),
    ("FIAGRO AAGR", "CI", "13", "FIAGRO"), ("FIP ATHON", "CI", "14", "FIP"), ("FDC INFRA", "FIDC", "14", "FIDC"),
    ("FIDC CAURIS", "FIDC", "14", "FIDC"), ("FII BTG AGRO", "CI ER", "14", "FII"),
    ("INFRA BCDI", "CI", "14", "FI-INFRA"), ("KINEA INFRAF", "CI", "14", "FI-INFRA"),
    ("CAPINFR CPDI", "CI", "14", "FI-INFRA"), ("FIC FI BCNA", "CI", "14", "FUND"), ("FINAM", "CI *", "14", "FUND"),
    ("PORTO VM", "TPR", "14", "FUND"), ("ISHARES BOVA", "CI", "12", "FII"),
])
def test_provisional_fund_kind_rule(name, especi, bdi, kind):
    got, reason = classify_fund(name, especi, bdi)
    assert got == kind and reason


def test_only_bdi_14_can_be_a_provisional_etf():
    for bdi in ("12", "13"):
        assert classify_fund("ISHARES BOVA", "CI", bdi)[0] != "ETF"
