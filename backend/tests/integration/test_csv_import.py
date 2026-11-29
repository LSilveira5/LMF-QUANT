"""Structured CSV as a formal source of a US listing (multi-asset B4): instrument master, file hash
and stored copy, no silent overwrite, splits/dividends, missing sessions, backtest and snapshot.
All prices are SYNTHETIC."""

from datetime import date

import pytest
from sqlalchemy import select

from lmf_quant.backtest.config import BacktestConfig
from lmf_quant.backtest.runner import BacktestRunner
from lmf_quant.core.enums import Frequency, InstrumentType
from lmf_quant.core.errors import ValidationError
from lmf_quant.data.csv_structured import CsvSpec, file_sha256
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.snapshots import RecordingMarketData, SnapshotData, SnapshotMarketData, write_snapshot
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import DataIngestion
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services.csv_import import import_structured_csv

pytestmark = pytest.mark.integration
HEADER = "Date,Open,High,Low,Close,Volume,Dividends,Splits"


def rows(n_days=60, split_on=None, gap=None, bump=None):
    import pandas as pd
    days = [d for d in pd.bdate_range("2024-01-02", periods=n_days) if d.date() != gap]
    out = [HEADER]
    for i, d in enumerate(days):
        px = 200.0 + i if (split_on is None or d.date() < split_on) else (200.0 + i) / 2
        if bump and d.date() == bump:
            px += 1
        out.append(f"{d.date()},{px},{px + 1},{px - 1},{px},{1000},{0.5 if i == 10 else ''},"
                   f"{'2:1' if split_on and d.date() == split_on else ''}")
    return ("\n".join(out) + "\n").encode()


@pytest.fixture
def s(db_session):
    db_session.add(ProviderRow(code="csv", name="CSV"))
    db_session.flush()
    return db_session


def imp(s, content, tmp_path, **kw):
    args = dict(ticker="LMFX", venue="XNAS", currency="USD", instrument_type=InstrumentType.STOCK,
                source="synthetic test export", data_dir=str(tmp_path))
    args.update(kw)
    return import_structured_csv(s, content, "lmfx.csv", CsvSpec(), **args)


def test_csv_creates_a_us_listing_with_file_lineage(s, tmp_path):
    content = rows()
    out = imp(s, content, tmp_path)
    sha = file_sha256(content)
    a = repo.get_asset_by_symbol(s, "LMFX:XNAS")
    assert out["created"] and out["sha256"] == sha and out["rows_written"] == 60
    assert (a.exchange, a.currency, a.calendar, a.timezone, a.listing_country) == \
        ("XNAS", "USD", "XNYS", "America/New_York", "US")
    assert a.provider.code == "csv" and a.instrument_type == "STOCK"
    assert (tmp_path / "imports" / f"{sha}.csv").read_bytes() == content            # original kept
    src = a.metadata_["csv_sources"][0]
    assert src["sha256"] == sha and src["source"] == "synthetic test export" and src["schema_version"]
    ing = s.scalars(select(DataIngestion).where(DataIngestion.asset_id == a.id)).one()
    assert ing.source_id == f"sha256:{sha}" and "lmf-csv-bars-v1" in ing.transformation
    again = imp(s, content, tmp_path)
    assert again["already_imported"] and again["rows_written"] == 0


def test_source_is_required(s, tmp_path):
    with pytest.raises(ValidationError, match="origin"):
        imp(s, rows(), tmp_path, source=" ")


def test_stored_history_is_never_overwritten_silently(s, tmp_path):
    imp(s, rows(40), tmp_path)
    with pytest.raises(ValidationError, match="differs from the stored bars"):
        imp(s, rows(60, bump=date(2024, 1, 10)), tmp_path)
    out = imp(s, rows(60), tmp_path)                    # same overlap + 20 new sessions: accepted
    assert out["rows_written"] == 60
    assert len(repo.get_asset_by_symbol(s, "LMFX:XNAS").metadata_["csv_sources"]) == 2


def test_raw_prices_with_split_and_dividend_columns(s, tmp_path):
    imp(s, rows(30, split_on=date(2024, 1, 22)), tmp_path)
    a = repo.get_asset_by_symbol(s, "LMFX")
    bars = repo.load_bars(s, a.id, "1d")
    # a 2:1 split on Jan 22: earlier raw prices halved (split-adjusted basis), ratio kept on the date
    assert bars.loc["2024-01-19", "close"].item() == pytest.approx((200 + 13) / 2)
    assert bars.loc["2024-01-22", "close"].item() == pytest.approx((200 + 14) / 2)
    assert bars.loc["2024-01-22", "split_ratio"].item() == 2.0
    assert bars.loc["2024-01-16", "dividends"].item() == pytest.approx(0.25)      # 0.5 before the split
    assert bars.loc["2024-01-16", "volume"].item() == pytest.approx(2000)


def test_missing_session_is_preserved_and_reported(s, tmp_path):
    imp(s, rows(30, gap=date(2024, 1, 10)), tmp_path)
    a = repo.get_asset_by_symbol(s, "LMFX")
    svc = RecordingMarketData(s, ProviderRegistry([]), today=date(2024, 6, 1))
    q = svc.quality(a, Frequency.D1, date(2024, 1, 2), date(2024, 2, 12), persist=False)
    assert q.missing_sessions >= 1 and "XNYS" in q.calendar_method
    assert date(2024, 1, 10) not in {d.date() for d in repo.load_bars(s, a.id, "1d").index}


def test_backtest_snapshot_names_the_csv_file(s, tmp_path):
    content = rows(80)
    imp(s, content, tmp_path)
    rec = RecordingMarketData(s, ProviderRegistry([]), today=date(2024, 6, 1))
    cfg = BacktestConfig(assets=["LMFX:XNAS"], strategy="BUY_AND_HOLD", start_date=date(2024, 2, 1),
                         end_date=date(2024, 4, 19), initial_capital=10_000, commission=0.0, slippage=0.0,
                         currency="USD", risk_free=0.0, fractional_shares=True)
    out = BacktestRunner(s, rec).run(cfg, persist=False)
    sid, manifest, _ = write_snapshot(rec.recording, tmp_path / "snap")
    item = next(i for i in manifest["items"] if i["key"].startswith("bars:"))
    assert item["provider"] == "csv" and item["source_files"][0]["sha256"] == file_sha256(content)
    replay = SnapshotMarketData(SnapshotData(tmp_path / "snap", sid))
    again = BacktestRunner(s, replay).run(cfg, persist=False)
    assert again.engine.timeseries["equity"].equals(out.engine.timeseries["equity"])
