"""B3.7 closure C7: the dataset-basis-change path of ``MarketDataService.ensure_bars`` (``basis_delete_pending``).

Alpaca iex -> sip (a provider whose ``dataset_basis`` differs from the one stored) replaces the whole stored history.
The B3.7 M2-db fix: the delete runs only AFTER the new download succeeded (fetch first, then delete + insert in one
short window); a failed fetch deletes nothing. SYNTHETIC values, no network: canned provider pages, injected failures.
"""

import json
from datetime import date

import httpx
import pytest
from sqlalchemy import func, select

from lmf_quant.api.schemas import AssetCreate
from lmf_quant.core.enums import AssetClass, Frequency
from lmf_quant.core.errors import ProviderError
from lmf_quant.data.registry import ProviderRegistry
from lmf_quant.data.service import MarketDataService
from lmf_quant.database import repositories as repo
from lmf_quant.database.models import DataIngestion, PriceBar
from lmf_quant.database.models import DataProvider as ProviderRow
from lmf_quant.services.assets import register_asset
from tests.unit.test_alpaca import FakeAlpaca, bar

pytestmark = pytest.mark.integration

TODAY = date(2024, 6, 20)
NO_ACTIONS = {"0": {"corporate_actions": {}, "next_page_token": None}}
ASSET = {"symbol": "XYZ", "name": "XYZ Corp", "class": "us_equity", "exchange": "NASDAQ", "status": "active"}


def _pages(volume, closes=(100.0, 101.0, 102.0)):
    days = ("2024-06-10", "2024-06-11", "2024-06-13")
    return {"0": {"bars": {"XYZ": [bar(f"{d}T04:00:00Z", c, volume) for d, c in zip(days, closes)]},
                  "next_page_token": None}}


class Hooked(FakeAlpaca):
    """FakeAlpaca whose ``fetch_bars`` can fail and reports what was stored at the moment of the download."""

    def __init__(self, *a, fail=None, on_fetch=None, **k):
        super().__init__(*a, **k)
        self.fail, self.on_fetch, self.fetches = fail, on_fetch, 0

    def fetch_bars(self, *a, **k):
        self.fetches += 1
        if self.on_fetch:
            self.on_fetch()
        if self.fail is not None:
            raise self.fail
        return super().fetch_bars(*a, **k)


@pytest.fixture
def world(db_session):
    """An XYZ listing with 3 daily bars stored on the iex basis (volume 1000)."""
    s = db_session
    s.add(ProviderRow(code="alpaca", name="Alpaca"))
    s.flush()
    iex = FakeAlpaca(_pages(1_000), NO_ACTIONS, asset=ASSET, feed="iex")
    a, _ = register_asset(s, AssetCreate(symbol="XYZ", provider="alpaca", asset_class=AssetClass.EQUITY),
                          ProviderRegistry([iex]))
    MarketDataService(s, ProviderRegistry([iex]), today=TODAY).ensure_bars(
        a, Frequency.D1, date(2024, 6, 10), date(2024, 6, 12))
    s.flush()
    return s, a


def _sip(**k):
    return Hooked(_pages(50_000, closes=(100.5, 101.5, 102.5)), NO_ACTIONS, asset=ASSET, feed="sip", **k)


def _run(s, a, prov):
    return MarketDataService(s, ProviderRegistry([prov]), today=TODAY).ensure_bars(
        a, Frequency.D1, date(2024, 6, 12), date(2024, 6, 14))


def _state(s, a):
    """Everything a failed basis change must leave untouched."""
    bars = repo.load_bars(s, a.id, "1d")
    ings = s.scalars(select(DataIngestion).where(DataIngestion.asset_id == a.id).order_by(DataIngestion.id)).all()
    (src,) = [r for r in repo.asset_sources(s, a) if r.role == "primary"]
    return {"bars": bars.copy(), "ings": [(i.id, i.requested_start, i.requested_end, i.rows, i.transformation)
                                          for i in ings], "basis": (src.metadata_ or {}).get("dataset_basis")}


def _same(before, after):
    assert after["bars"].equals(before["bars"])
    assert after["ings"] == before["ings"]
    assert after["basis"] == before["basis"]


def test_baseline_is_on_the_iex_basis(world):
    s, a = world
    st = _state(s, a)
    assert st["bars"]["volume"].tolist() == [1_000.0] * 3 and "iex" in st["basis"]
    assert len(st["ings"]) == 1 and "dataset_basis=alpaca feed=iex" in st["ings"][0][4]


@pytest.mark.parametrize("exc", [ProviderError("alpaca: HTTP 500"), httpx.ReadTimeout("timed out"),
                                 httpx.ConnectError("refused"), RuntimeError("boom")])
def test_1_3_failed_fetch_leaves_old_bars_lineage_and_basis_untouched(world, exc):
    """(1) bars (count AND values) and (3) basis state / lineage note do not advance; same ingestion rows."""
    s, a = world
    before = _state(s, a)
    prov = _sip(fail=exc)
    with pytest.raises(type(exc)):
        _run(s, a, prov)
    assert prov.fetches == 1
    s.flush()
    _same(before, _state(s, a))
    assert "basis changed" not in before["ings"][0][4] and "iex" in _state(s, a)["basis"]


def test_2_nothing_is_removed_before_the_new_basis_is_downloaded(world):
    """(2) at the instant of the download the old bars, their coverage and the old basis are all still stored."""
    s, a = world
    seen = {}

    def probe():
        seen["bars"] = s.scalar(select(func.count()).select_from(PriceBar).where(PriceBar.asset_id == a.id))
        seen["ings"] = s.scalar(select(func.count()).select_from(DataIngestion).where(DataIngestion.asset_id == a.id))
        seen["vol"] = repo.load_bars(s, a.id, "1d")["volume"].tolist()
    prov = _sip(on_fetch=probe)
    _run(s, a, prov)
    assert seen == {"bars": 3, "ings": 1, "vol": [1_000.0] * 3}
    assert prov.fetches == 1                      # one download of the whole span, nothing fetched twice


def test_4_retry_after_the_failure_completes_the_change(world):
    s, a = world
    with pytest.raises(ProviderError):
        _run(s, a, _sip(fail=ProviderError("alpaca: HTTP 503")))
    s.flush()
    ok = _sip()
    summary = _run(s, a, ok)
    assert summary.full_refresh and ok.fetches == 1
    st = _state(s, a)
    assert st["bars"]["volume"].tolist() == [50_000.0] * 3
    assert st["bars"]["close"].tolist() == [100.5, 101.5, 102.5]
    assert st["basis"] == "alpaca feed=sip actions=v2"
    (ing,) = st["ings"]
    text = ing[4]
    assert "dataset basis changed (alpaca feed=iex actions=v2 -> alpaca feed=sip actions=v2)" in text
    diff = json.loads(text.split("basis_refresh_diff=", 1)[1].split("; ", 1)[0])
    assert diff["columns"]["volume"]["changed"] == 3 and diff["removed"]["n"] == 0
    assert (ing[1], ing[2]) == (date(2024, 6, 10), date(2024, 6, 14))


def test_5_no_duplicates_no_orphan_bars_after_failure_retry_and_rerun(world):
    s, a = world
    with pytest.raises(httpx.ReadTimeout):
        _run(s, a, _sip(fail=httpx.ReadTimeout("t")))
    s.flush()
    _run(s, a, _sip())
    again = _sip()
    assert not _run(s, a, again).full_refresh and again.fetches == 0       # settled: same basis, nothing refetched
    s.flush()
    rows = s.execute(select(PriceBar.ts, func.count()).where(PriceBar.asset_id == a.id)
                     .group_by(PriceBar.ts)).all()
    assert len(rows) == 3 and all(n == 1 for _, n in rows)
    ings = s.scalars(select(DataIngestion).where(DataIngestion.asset_id == a.id)).all()
    assert len(ings) == 1                                   # the old coverage row was replaced, not accumulated
    ts = {t.date() for t, _ in rows}
    assert ts == {date(2024, 6, 10), date(2024, 6, 11), date(2024, 6, 13)}      # all inside the ingestion's span
    assert all(ings[0].requested_start <= d <= ings[0].requested_end for d in ts)


def test_6_failure_inside_the_write_rolls_back_to_the_old_basis(world, monkeypatch):
    """(6) the delete is executed just before the upsert; if the upsert then fails, the unit of work (a savepoint,
    as the job layer / request transaction does) restores the old bars, coverage and basis."""
    s, a = world
    before = _state(s, a)
    seen = {}

    def broken(session, asset_id, frequency, provider_id, bars):
        seen["bars_at_failure"] = session.scalar(
            select(func.count()).select_from(PriceBar).where(PriceBar.asset_id == asset_id))
        raise RuntimeError("disk full mid-upsert")
    monkeypatch.setattr(repo, "upsert_bars", broken)
    sp = s.begin_nested()
    with pytest.raises(RuntimeError, match="disk full"):
        _run(s, a, _sip())
    sp.rollback()
    assert seen["bars_at_failure"] == 0       # the test is real: the delete HAD executed when the upsert failed
    _same(before, _state(s, a))
    monkeypatch.undo()
    _run(s, a, _sip())                        # and the retry then completes
    assert _state(s, a)["bars"]["volume"].tolist() == [50_000.0] * 3


def test_7_empty_new_basis_answer_keeps_the_old_basis_and_the_retry_completes(world):
    """C7 regression: an EMPTY (non-failing) answer of the new basis never replaces the stored history."""
    from lmf_quant.core.errors import DataUnavailableError
    s, a = world
    before = _state(s, a)
    empty = Hooked({"0": {"bars": {}, "next_page_token": None}}, NO_ACTIONS, asset=ASSET, feed="sip")
    with pytest.raises(DataUnavailableError):
        _run(s, a, empty)
    s.flush()
    _same(before, _state(s, a))
    _run(s, a, _sip())
    st = _state(s, a)
    assert st["bars"]["volume"].tolist() == [50_000.0] * 3 and st["basis"] == "alpaca feed=sip actions=v2"


def test_8_empty_split_rebase_full_refresh_keeps_the_stored_history(world):
    """C7: the split / rebase full refresh whose re-download is empty deletes nothing."""
    from lmf_quant.core.errors import DataUnavailableError
    s, a = world
    before = _state(s, a)
    split = {"0": {"corporate_actions": {"forward_splits": [
        {"ex_date": "2024-06-13", "new_rate": 4, "old_rate": 1, "process_date": "2024-06-13"}]},
        "next_page_token": None}}
    iex = Hooked(_pages(1_000), split, asset=ASSET, feed="iex")
    orig = iex.fetch_bars

    def fetch(*args, **kw):
        out = orig(*args, **kw)
        iex.bars_pages = {"0": {"bars": {}, "next_page_token": None}}      # the full-refresh download is empty
        return out
    iex.fetch_bars = fetch
    with pytest.raises(DataUnavailableError):
        _run(s, a, iex)
    assert iex.fetches == 2                    # gap download (split seen) + the empty full-refresh download
    s.flush()
    _same(before, _state(s, a))
