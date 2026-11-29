"""B4.0.3 audit (LOW): reads whose ORDER BY was not total followed the physical row order, which an UPDATE or a VACUUM changes.

Each read below is given rows whose physical order differs from the tie-break, then a no-op UPDATE moves a row to the end of the heap: the
result must be the same both times and follow the insertion key (``id``) or, where a table has none, the primary key / the writer's order.
Covered: served metrics (``api.routers.backtests._metrics``), membership rows (``MarketDataService.membership_rows``, the frame a snapshot
hashes, and ``GET /universes/memberships/{code}``), current attributes (``GET /universes/attributes?symbol=``), the attribute history and the
ingestion lineage of an experiment (``services.experiments._lineage``). SYNTHETIC data."""

from __future__ import annotations

from datetime import UTC, date, datetime
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from lmf_quant.api.routers.backtests import _metrics
from lmf_quant.core.enums import InstrumentType
from lmf_quant.database.models import AssetAttribute, AssetAttributeVersion, DataIngestion, DataProvider, UniverseMembership
from lmf_quant.services import experiments as svc
from lmf_quant.services import instruments as ins
from lmf_quant.services.universes import attribute_history
from tests import db_state
from tests.integration.test_attributes_pit_runs import SRC, cfg, runner, world  # noqa: F401  (fixture)
from tests.integration.test_b402_warning_propagation import _client, data

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _fresh_heap(db_engine):
    """B4.1.0c (flaky in a full run, 1 of 1: ``[lo, hi] != [hi, lo]``): these tests assert the PHYSICAL row order of the
    tables they touch, which depends on the free space / reusable line pointers that earlier rolled-back transactions
    left in the heap (a ``TRUNCATE`` gives a fresh file). The per-module reset that used to give every module a fresh
    heap by accident is gone (``tests/db_state.py`` only cleans committed state), so this module asks for one
    explicitly: the committed state is empty at the start of every test (the isolation hook guarantees it), so a
    guarded TRUNCATE only renews the files."""
    db_state.truncate_all(db_engine)
    yield


def seq_scan(s) -> None:
    """The planner reads the heap in physical order (no index order to hide a missing tie-break), for this test's transaction only."""
    for knob in ("enable_indexscan", "enable_bitmapscan", "enable_indexonlyscan"):
        s.execute(text(f"SET LOCAL {knob} = off"))


def heap(s, sql: str, **params) -> list:
    return [r[0] for r in s.execute(text(sql + " ORDER BY ctid"), params)]


def twin(world) -> int:
    """A second listing named AAA3 (another venue): the symbol ties, the listing does not. Its id is HIGHER than the first AAA3's."""
    s = world.s
    seq_scan(s)
    prov = s.query(DataProvider).filter_by(code="csv").one()
    sec = ins.ensure_security(s, isin="USAAA3TWIN01", name="AAA3 twin (synthetic)", source=SRC)
    a = ins.create_listing(s, ticker="AAA3", venue="XNAS", currency="USD", instrument_type=InstrumentType.STOCK, instrument_type_source=SRC,
                           security=sec, listed_at=date(2015, 1, 2), delisted_at=None, provider_id=prov.id, provider_symbol="AAA3.TWIN")
    s.flush()
    assert a.id > world.assets["AAA3"].id
    return a.id


def test_served_metrics_follow_the_writers_order_whatever_the_heap(world):
    s = world.s
    seq_scan(s)
    out = runner(s).run(cfg(None), persist=True)
    s.flush()
    bid = out.backtest.id
    want = [k for k, v in out.report.items() if v]       # the order the runner wrote them (an empty scope has no row)
    assert len(want) >= 2 and want[0] == "strategy"
    assert list(_metrics(s, bid)) == want
    s.execute(text("UPDATE backtest_metrics SET metrics = metrics WHERE backtest_id = :b AND scope = 'strategy'"), {"b": bid})
    assert heap(s, "SELECT scope FROM backtest_metrics WHERE backtest_id = :b", b=bid)[-1] == "strategy"   # the heap moved
    s.expire_all()
    assert list(_metrics(s, bid)) == want


def test_membership_rows_break_the_symbol_tie_by_listing(world):
    s = world.s
    seq_scan(s)
    hi, lo = twin(world), world.assets["AAA3"].id
    for aid in (hi, lo):                                  # physical order: the higher listing first
        s.add(UniverseMembership(set_code="TIE", asset_id=aid, start_date=date(2016, 1, 4), end_date=None, source="test (synthetic)"))
    s.flush()
    assert heap(s, "SELECT asset_id FROM universe_memberships WHERE set_code = 'TIE'") == [hi, lo]
    s.execute(text("UPDATE assets SET name = name WHERE id = :a"), {"a": lo})       # the joined table's heap too: hi before lo
    assert heap(s, "SELECT id FROM assets WHERE id IN (:a, :b)", a=lo, b=hi) == [hi, lo]
    md = data(world)
    first = md.membership_rows("TIE")
    assert list(first["asset_id"]) == [lo, hi]
    s.execute(text("UPDATE universe_memberships SET source = source WHERE set_code = 'TIE' AND asset_id = :a"), {"a": lo})
    assert heap(s, "SELECT asset_id FROM universe_memberships WHERE set_code = 'TIE'") == [hi, lo]
    s.execute(text("UPDATE universe_memberships SET source = source WHERE set_code = 'TIE' AND asset_id = :a"), {"a": hi})
    assert heap(s, "SELECT asset_id FROM universe_memberships WHERE set_code = 'TIE'") == [lo, hi]
    s.expire_all()
    assert md.membership_rows("TIE").equals(first)
    with _client(world) as c:
        rows = c.get("/universes/memberships/TIE").json()
        assert [r["symbol"] for r in rows] == ["AAA3", "AAA3"] and len(rows) == 2


def test_current_attributes_and_the_history_break_ties_by_listing_and_id(world):
    s = world.s
    seq_scan(s)
    hi, lo = twin(world), world.assets["AAA3"].id
    t0 = datetime(2016, 1, 4, tzinfo=UTC)
    for aid, value in ((hi, "twin"), (lo, "first")):
        s.add(AssetAttribute(asset_id=aid, attribute="sector", valid_from=date(2016, 1, 4), value_text=value, source="test (synthetic)"))
        s.add(AssetAttributeVersion(asset_id=aid, attribute="sector", valid_from=date(2016, 1, 4), version=1, value_text=value,
                                    available_at=t0, availability_status="evidenced", availability_evidence="doc (synthetic)",
                                    source="test (synthetic)", source_kind="manual_import", imported_at=t0))
        s.flush()
    s.execute(text("UPDATE asset_attribute_versions SET source = source WHERE asset_id = :a"), {"a": hi})
    assert heap(s, "SELECT asset_id FROM asset_attributes WHERE attribute = 'sector'") == [hi, lo]           # heap against listing order
    assert heap(s, "SELECT asset_id FROM asset_attribute_versions WHERE attribute = 'sector'") == [lo, hi]   # heap against id order
    s.expire_all()
    assert [r["value"] for r in attribute_history(s, "AAA3")] == ["twin", "first"]          # by id: the order the rows were written
    with _client(world) as c:
        assert [r["value"] for r in c.get("/universes/attributes", params={"symbol": "AAA3"}).json()] == ["first", "twin"]   # by listing


def test_the_lineage_of_an_experiment_breaks_ties_by_id(world):
    s = world.s
    seq_scan(s)
    aid = world.assets["AAA3"].id
    ids = []
    for status in ("first", "second"):
        i = DataIngestion(asset_id=aid, provider_code="csv", source_id=status, frequency="1d", requested_start=date(2015, 1, 2),
                          requested_end=date(2022, 12, 30), rows=1, status="ok")
        s.add(i)
        s.flush()
        ids.append(i.id)
    s.execute(text("UPDATE data_ingestions SET rows = rows WHERE id = :i"), {"i": ids[0]})
    assert heap(s, "SELECT id FROM data_ingestions WHERE asset_id = :a", a=aid)[-1] == ids[0]
    s.expire_all()
    rec = SimpleNamespace(meta={"bars:AAA3": {"kind": "bars", "asset_id": aid, "provider": "csv"}})
    assert [x["source_id"] for x in svc._lineage(s, rec)["bars:AAA3"]] == ["first", "second"]
