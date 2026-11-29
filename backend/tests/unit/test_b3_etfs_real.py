"""Real B3 ETF history from the official COTAHIST files (BOVA11, SMAL11, 2024-2025).

Uses the local COTAHIST cache (``<data_dir>/b3``); skipped when the files are absent. The network test
downloads an older year to check that the history and the ISIN go back further."""

from datetime import date
from pathlib import Path

import pytest

from lmf_quant.config import get_settings
from lmf_quant.core.enums import Frequency
from lmf_quant.data.calendars import expected_sessions
from lmf_quant.data.providers.b3_cotahist import B3CotahistProvider, classify_fund

CACHE = Path(get_settings().data_dir)
YEARS = (2024, 2025)          # past years: final files, never re-downloaded
ETFS = {"BOVA11": "BRBOVACTF003", "SMAL11": "BRSMALCTF002"}


def _provider(allow_download=False):
    p = B3CotahistProvider(cache_dir=CACHE)
    if not allow_download:
        p._stale = lambda path, year: not path.exists()  # noqa: SLF001
    return p


needs_cache = pytest.mark.skipif(
    not all((CACHE / "b3" / f"COTAHIST_A{y}.ZIP").exists() for y in YEARS),
    reason="COTAHIST 2024-2025 files not in the local cache")


@needs_cache
@pytest.mark.parametrize("ticker", sorted(ETFS))
def test_real_etf_history_is_complete_and_consistent(ticker):
    p = _provider()
    isin = ETFS[ticker]
    bars = p.fetch_bars(f"{ticker}@{isin}", Frequency.D1, date(2024, 1, 1), date(2025, 12, 31))
    expected, _ = expected_sessions("BVMF", bars.index[0].date(), bars.index[-1].date())
    assert list(bars.index) == list(expected)                        # every B3 session, nothing extra
    assert len(bars) == 501
    assert (bars["volume"] > 0).all()
    assert (bars["low"] <= bars[["open", "close"]].min(axis=1)).all()
    assert (bars["high"] >= bars[["open", "close"]].max(axis=1)).all()
    assert bars.equals(p.fetch_bars(ticker, Frequency.D1, date(2024, 1, 1), date(2025, 12, 31)))  # one ISIN


@needs_cache
@pytest.mark.parametrize("ticker", sorted(ETFS))
def test_real_etf_reference_and_provisional_kind(ticker):
    ref = _provider().instrument_reference(ticker, list(YEARS))
    assert ref["isin"] == [ETFS[ticker]] and ref["bdi"] == ["14"]
    assert all(s.startswith("CI") for s in ref["specification"])
    assert classify_fund(ref["name"], "CI", "14")[0] == "ETF"
    # the file flags windows of the quota's specification (e.g. "CI ATZ") without event amounts
    assert len(ref["specification_changes"]) > 1


@needs_cache
def test_real_fiagro_in_bdi_14_is_not_an_etf():
    lst = _provider().list_instruments(2025)
    agro = lst[lst["codneg"] == "AAGR11"]
    assert not agro.empty
    assert classify_fund(agro["name"].iloc[0], agro["specification"].iloc[0], agro["bdi"].iloc[0])[0] == "FIAGRO"


@pytest.mark.network
def test_real_bova11_isin_is_stable_back_to_2010():
    p = _provider(allow_download=True)
    ref = p.instrument_reference("BOVA11", [2010])
    assert ref["isin"] == [ETFS["BOVA11"]] and ref["bdi"] == ["14"]
    bars = p.fetch_bars("BOVA11@BRBOVACTF003", Frequency.D1, date(2010, 1, 1), date(2010, 12, 31))
    expected, _ = expected_sessions("BVMF", bars.index[0].date(), bars.index[-1].date())
    assert len(bars) >= 0.98 * len(expected)
