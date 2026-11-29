"""Binance public kline archives and 24/7 annualization (multi-asset block 7). SYNTHETIC archives in
the documented format (no header; epoch ms before 2025, microseconds from 2025-01-01)."""

import hashlib
import io
import zipfile
from datetime import date

import pandas as pd
import pytest

from lmf_quant.core.annualization import periods_per_year, stored_periods_per_year
from lmf_quant.core.enums import Frequency
from lmf_quant.core.errors import ProviderError
from lmf_quant.data.calendars import expected_sessions
from lmf_quant.data.providers.binance_public import BinancePublicDataProvider, epoch_to_utc, parse_klines

DAY_MS = 86_400_000


def kline_rows(days: list[date], start_price=100.0) -> str:
    lines = []
    for i, d in enumerate(days):
        ms = int(pd.Timestamp(d, tz="UTC").value // 1_000_000)
        unit = 1000 if d >= date(2025, 1, 1) else 1                    # microseconds from 2025
        open_t, close_t = ms * unit, (ms + DAY_MS) * unit - 1
        p = start_price + i
        lines.append(f"{open_t},{p},{p + 2},{p - 1},{p + 1},{10 + i},{close_t},1,1,1,1,0")
    return "\n".join(lines) + "\n"


def zipped(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name.replace(".zip", ".csv"), text)
    return buf.getvalue()


def test_epoch_units_by_magnitude():
    ts = epoch_to_utc([1735603200000, 1735689600000000])        # 2024-12-31 (ms), 2025-01-01 (us)
    assert [t.isoformat() for t in ts] == ["2024-12-31T00:00:00+00:00", "2025-01-01T00:00:00+00:00"]


def test_weekends_are_sessions_and_missing_days_stay_missing():
    days = [date(2024, 12, 27), date(2024, 12, 28), date(2024, 12, 29), date(2024, 12, 31), date(2025, 1, 1)]
    bars = parse_klines(kline_rows(days).encode())                # Dec 30 absent from the archive
    assert [d.date() for d in bars.index] == days                 # Sat 28 and Sun 29 are bars; 30 is not filled
    expected, method = expected_sessions("24/7", "2024-12-27", "2025-01-01")
    assert len(expected) == 6 and "24/7" in method
    assert sorted(set(expected.date) - {d.date() for d in bars.index}) == [date(2024, 12, 30)]
    assert bars.loc["2024-12-28", "close"].item() == 102.0 and bars["volume"].iloc[0] == 10


def test_daily_bar_is_the_utc_day_whatever_the_local_zone():
    bars = parse_klines(kline_rows([date(2024, 3, 10), date(2024, 11, 3)]).encode())   # US DST switch days
    assert all(t.hour == 0 and str(t.tz) == "UTC" for t in bars.index)
    assert [t.date() for t in bars.index] == [date(2024, 3, 10), date(2024, 11, 3)]
    # 00:00 UTC is 21:00 of the PREVIOUS day in Sao Paulo: the session stays the UTC date, not the local one
    assert bars.index[0].tz_convert("America/Sao_Paulo").date() == date(2024, 3, 9)


def test_quote_volume_and_quality_fields_are_preserved_as_lineage_metadata():
    bars = parse_klines(kline_rows([date(2024, 3, 10)]).encode())
    assert bars.attrs["binance_quote_volume"][0] == 1
    assert bars.attrs["binance_trade_count"][0] == 1
    assert bars.attrs["timezone"] == "UTC" and bars.attrs["calendar"] == "24/7"


def test_invalid_ohlc_is_rejected():
    bad = kline_rows([date(2024, 3, 10)]).replace(",102.0,", ",99.0,", 1)
    with pytest.raises(ProviderError, match="quality validation"):
        parse_klines(bad.encode())


def test_non_midnight_daily_open_is_rejected_and_a_header_line_is_tolerated():
    with pytest.raises(ProviderError, match="not 00:00 UTC"):
        parse_klines(f"{1735693200000},1,1,1,1,1,0,1,1,1,1,0\n".encode())             # 01:00 UTC
    head = "open_time,open,high,low,close,volume,close_time,qv,n,tb,tq,ignore\n"
    assert len(parse_klines((head + kline_rows([date(2024, 5, 1)])).encode())) == 1


class FakeArchive(BinancePublicDataProvider):
    """Serves archives from a dict url -> bytes (missing = 404)."""

    def __init__(self, tmp_path, files):
        super().__init__(cache_dir=tmp_path)
        self.files, self.requested = files, []

    def _get(self, url):
        self.requested.append(url)
        return self.files.get(url)


def _publish(files, period, symbol, label, text, checksum=None):
    name = f"{symbol}-1d-{label}.zip"
    url = f"https://data.binance.vision/data/spot/{period}/klines/{symbol}/1d/{name}"
    data = zipped(name, text)
    files[url] = data
    files[url + ".CHECKSUM"] = f"{checksum or hashlib.sha256(data).hexdigest()}  {name}\n".encode()
    return url


def test_monthly_then_daily_archives_with_verified_checksums(tmp_path):
    files = {}
    nov = [date(2024, 11, d) for d in range(1, 31)]
    _publish(files, "monthly", "BTCUSDT", "2024-11", kline_rows(nov))
    for d in (date(2024, 12, 1), date(2024, 12, 2)):                   # December monthly not published: daily
        _publish(files, "daily", "BTCUSDT", d.isoformat(), kline_rows([d]))
    p = FakeArchive(tmp_path, files)
    bars = p.fetch_bars("btcusdt", Frequency.D1, date(2024, 11, 1), date(2024, 12, 3))
    assert len(bars) == 32 and bars.index[-1].date() == date(2024, 12, 2)     # Dec 3 absent: not filled
    assert "monthly 2024-11 sha256=" in bars.attrs["provider_note"] and "00:00 UTC" in bars.attrs["provider_note"]
    assert bars.attrs["quality_report"]["missing_sessions"] == ["2024-12-03"]
    assert (tmp_path / "binance" / "monthly" / "BTCUSDT" / "BTCUSDT-1d-2024-11.zip").exists()   # cached


def test_checksum_mismatch_is_an_error(tmp_path):
    files = {}
    _publish(files, "monthly", "ETHUSDT", "2024-11", kline_rows([date(2024, 11, 1)]), checksum="0" * 64)
    with pytest.raises(ProviderError, match="differs from its CHECKSUM"):
        FakeArchive(tmp_path, files).fetch_bars("ETHUSDT", Frequency.D1, date(2024, 11, 1), date(2024, 11, 30))


@pytest.mark.parametrize("freq,calendars,expected", [
    (Frequency.D1, ["BVMF"], 252), (Frequency.D1, ["XNYS", "XLON"], 252), (Frequency.D1, ["24/7"], 365),
    (Frequency.D1, ["24/7", "XNYS"], 365), (Frequency.W1, ["24/7"], 52), (Frequency.MO1, ["24/7"], 12),
    (Frequency.H1, ["24/7"], 365 * 24), (Frequency.H4, ["24/7"], 365 * 6), (Frequency.D1, [None], 252),
])
def test_annualization_follows_the_listing_calendars(freq, calendars, expected):
    ppy, basis = periods_per_year(freq, calendars)
    assert ppy == pytest.approx(expected) and basis
    if "24/7" in calendars and len(calendars) > 1:
        assert "mixed" in basis


def test_stored_factor_falls_back_to_the_frequency_for_older_backtests():
    assert stored_periods_per_year({"frequency": "1d"}, {}) == 252
    assert stored_periods_per_year({"frequency": "1d"}, {"annualization": {"periods_per_year": 365}}) == 365
