"""Stablecoin FX series from the Binance archive (offline, SYNTHETIC klines served by the existing FakeArchive with
verified checksums): the close of the UTC day D is dated D+1, nothing is filled, only USDT/USDC vs BRL."""

import hashlib
from datetime import date

import pandas as pd
import pytest

from lmf_quant.core.errors import DataUnavailableError, ProviderError
from lmf_quant.data.licensing import license_info
from lmf_quant.data.providers.base import MarketDataCapability, SeriesCapability
from lmf_quant.data.providers.binance_fx import CATALOG, LINEAGE_NOTE, BinanceStablecoinFXProvider
from tests.unit.test_binance_public import FakeArchive, _publish


def rows(pairs):
    out = []
    for d, p in pairs:
        ms = int(pd.Timestamp(d, tz="UTC").value // 1_000_000)
        out.append(f"{ms},{p},{p * 1.001},{p * 0.999},{p},1000,{ms + 86_399_999},1,1,1,1,0")
    return "\n".join(out) + "\n"


def provider(tmp_path, closes: dict[date, float], symbol="USDTBRL", checksum=None):
    files = {}
    _publish(files, "monthly", symbol, "2024-03", rows(sorted(closes.items())), checksum=checksum)
    return BinanceStablecoinFXProvider(archive=FakeArchive(tmp_path, files))


def test_close_of_day_d_is_dated_d_plus_one_and_gaps_stay_gaps(tmp_path):
    closes = {date(2024, 3, 1): 4.95, date(2024, 3, 2): 4.96, date(2024, 3, 4): 4.98}   # 3rd missing (synthetic)
    df = provider(tmp_path, closes).fetch_series("USDTBRL", date(2024, 3, 2), date(2024, 3, 5))
    # fixing dated 2024-03-02 = close of the kline of 03-01 (printed at 00:00 UTC of 03-02)
    assert df.index.strftime("%Y-%m-%d").tolist() == ["2024-03-02", "2024-03-03", "2024-03-05"]
    assert df["value"].tolist() == [4.95, 4.96, 4.98]
    assert df.index.tz is None and list(df.columns) == ["value"]
    assert df.attrs["lineage_note"] == LINEAGE_NOTE and "D+1" in df.attrs["fixing_rule"]
    # the archive gap (kline of 03-03) is reported, not filled, in FIXING dates (the series' index): 03-04
    assert df.attrs["missing_sessions"] == df.attrs["missing_fixing_dates"] == ["2024-03-04"]
    assert df.attrs["missing_kline_dates"] == ["2024-03-03"]
    assert "fixings without a kline (not filled): 1 [2024-03-04]" in df.attrs["provider_note"]


def test_today_s_kline_is_never_a_fixing_of_today(tmp_path):
    """Causality: a fixing dated D never contains a price traded on D."""
    closes = {date(2024, 3, d): 5.0 + d / 100 for d in range(1, 11)}
    df = provider(tmp_path, closes).fetch_series("USDTBRL", date(2024, 3, 1), date(2024, 3, 10))
    for fixing_date, value in df["value"].items():
        traded_on = fixing_date.date().replace(day=fixing_date.day - 1)
        assert value == closes[traded_on] and traded_on < fixing_date.date()
    assert pd.Timestamp("2024-03-01") not in df.index                       # its kline (02-29) is not published


def test_bad_checksum_and_unknown_pairs_are_explicit(tmp_path):
    with pytest.raises(ProviderError, match="CHECKSUM"):
        provider(tmp_path, {date(2024, 3, 1): 5.0}, checksum="0" * 64).fetch_series("USDTBRL", date(2024, 3, 2),
                                                                                     date(2024, 3, 3))
    for sid in ("USDTUSD", "DAIBRL", "BTCBRL"):
        with pytest.raises(DataUnavailableError, match="only USDT and USDC"):
            BinanceStablecoinFXProvider().fetch_series(sid, date(2024, 3, 1), date(2024, 3, 2))


def test_catalogue_capability_and_licence():
    assert {(s.extra["base"], s.extra["quote"]) for s in CATALOG} == {("USDT", "BRL"), ("USDC", "BRL")}
    assert all(s.unit == "brl_per_unit" and s.category == "fx" and "not an official fixing" in s.notes for s in CATALOG)
    prov = BinanceStablecoinFXProvider()
    assert prov.supports(SeriesCapability) and not prov.supports(MarketDataCapability)
    lic = license_info("binance_fx")
    assert lic["status"] == "academic_use_assumed" and lic["checked"] == "2026-10-07"


def test_nonpositive_close_is_dropped_and_recorded_never_filled(tmp_path):
    closes = {date(2024, 3, d): (0.0 if d == 2 else 5.0) for d in range(1, 5)}       # SYNTHETIC zero close on 03-02
    df = provider(tmp_path, closes).fetch_series("USDTBRL", date(2024, 3, 2), date(2024, 3, 5))
    assert df.index.strftime("%Y-%m-%d").tolist() == ["2024-03-02", "2024-03-04", "2024-03-05"]   # 03-03 absent
    assert df.attrs["nonpositive_close_fixing_dates"] == ["2024-03-03"]
    assert df.attrs["missing_sessions"] == []                         # dropped != missing: each reported once
    assert ("non-positive closes dropped (DATA NOT AVAILABLE, not filled): 1 fixings [2024-03-03]"
            in df.attrs["provider_note"])


def test_provider_note_names_every_archive_file_with_its_hash(tmp_path):
    """MEDIUM-2: the series exposes the archive files and their SHA-256 under ``provider_note`` (persisted by
    ensure_series); one archive call per month, so more than 40 files are never cut."""
    files, shas = {}, {}
    for m in (1, 2, 3):
        days = pd.date_range(f"2024-{m:02d}-01", periods=28, freq="D").date
        url = _publish(files, "monthly", "USDTBRL", f"2024-{m:02d}", rows([(d, 5.0) for d in days]))
        shas[m] = hashlib.sha256(files[url]).hexdigest()
    p = BinanceStablecoinFXProvider(archive=FakeArchive(tmp_path, files))
    note = p.fetch_series("USDTBRL", date(2024, 1, 2), date(2024, 3, 29)).attrs["provider_note"]
    assert note.startswith("binance_fx USDTBRL: daily kline close") and "binance public archive USDTBRL 1d" in note
    for m, sha in shas.items():
        assert f"monthly 2024-{m:02d} sha256={sha[:12]}" in note
    assert " ..." not in note


def test_start_is_clamped_to_the_first_archive_month(tmp_path):
    """LOW-5: before the first monthly archive nothing is requested (no daily 404 walk); it is DATA NOT AVAILABLE."""
    files = {}
    _publish(files, "monthly", "USDCBRL", "2025-08", rows([(date(2025, 8, d), 5.4) for d in range(1, 32)]))
    archive = FakeArchive(tmp_path, files)
    df = BinanceStablecoinFXProvider(archive=archive).fetch_series("USDCBRL", date(2020, 1, 1), date(2025, 8, 31))
    assert all("USDCBRL-1d-2025-08" in u for u in archive.requested)     # the monthly zip and its CHECKSUM only
    assert df.index[0] == pd.Timestamp("2025-08-02") and len(df) == 30
    assert "no Binance archive for USDCBRL before 2025-08" in df.attrs["provider_note"]
    assert df.attrs["missing_sessions"] == []                         # the clamped period is not a "gap"
    empty = BinanceStablecoinFXProvider(archive=archive).fetch_series("USDCBRL", date(2024, 1, 1), date(2024, 12, 31))
    assert empty.empty and "DATA NOT AVAILABLE" in empty.attrs["provider_note"]
    assert {s.source_id: s.extra["first_archive_month"] for s in CATALOG} == {"USDTBRL": "2020-10",
                                                                              "USDCBRL": "2025-08"}
