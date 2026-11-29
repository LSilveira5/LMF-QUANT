from datetime import date, timedelta

import pytest

from lmf_quant.data.providers.binance_fx import BinanceStablecoinFXProvider

pytestmark = pytest.mark.network


@pytest.mark.parametrize("pair, start, end", [("USDTBRL", date(2024, 12, 2), date(2024, 12, 12)),
                                              ("USDCBRL", date(2025, 9, 2), date(2025, 9, 12))])
def test_stablecoin_brl_closes(pair, start, end, tmp_path):
    from lmf_quant.data.providers.binance_public import BinancePublicDataProvider

    data = BinanceStablecoinFXProvider(archive=BinancePublicDataProvider(cache_dir=tmp_path)).fetch_series(
        pair, start, end)
    assert len(data) == (end - start).days + 1 and data.index.is_unique
    assert data["value"].between(3.0, 8.0).all()            # BRL per coin: a sanity band, not a peg assumption


@pytest.mark.parametrize("pair, first_month, month_before, first_kline", [
    ("USDTBRL", "2020-10", "2020-09", date(2020, 10, 13)),        # observed 2026-10-08: listed mid-month
    ("USDCBRL", "2025-08", "2025-07", date(2025, 8, 12))])
def test_first_archive_month_is_the_real_start(pair, first_month, month_before, first_kline, tmp_path):
    """The start declared in binance_fx (first_archive_month) matches the real archive: the month before has no file
    (404), the first month has one. The pair was listed mid-month: a request that starts earlier returns its first
    fixing the day after the first kline (D+1 dating), and the days before are stated (DATA NOT AVAILABLE / fixings
    without a kline), never filled."""
    from lmf_quant.data.providers.binance_fx import CATALOG
    from lmf_quant.data.providers.binance_public import BASE_URL, BinancePublicDataProvider

    assert next(i for i in CATALOG if i.source_id == pair).extra["first_archive_month"] == first_month
    archive = BinancePublicDataProvider(cache_dir=tmp_path)
    url = f"{BASE_URL}/monthly/klines/{pair}/1d/{pair}-1d-{{}}.zip"
    assert archive._get(url.format(month_before)) is None
    assert archive._get(url.format(first_month)) is not None
    y, m = map(int, first_month.split("-"))
    data = BinanceStablecoinFXProvider(archive=archive).fetch_series(pair, date(y, m, 1) - timedelta(days=20),
                                                                     first_kline + timedelta(days=10))
    assert data.index[0].date() == first_kline + timedelta(days=1)
    assert len(data) == 10 and data["value"].between(3.0, 8.0).all()
    note = data.attrs["provider_note"]
    assert "DATA NOT AVAILABLE" in note and "fixings without a kline (not filled)" in note
