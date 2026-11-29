"""Weekly CVM IPE refresh (B3.6.5, agenda ``cvm_ipe_refresh``): due on Saturdays only, once per day; the handler
re-ingests the CURRENT year's index (append-only: an unchanged file writes nothing) and recomputes the knowledge layer
incrementally (listings with new ledger events; every Brazilian listing with events when the index changed)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest
from sqlalchemy import func, select

from lmf_quant.config.settings import DEFAULT_SCHEDULE, Settings
from lmf_quant.core.enums import InstrumentType
from lmf_quant.data import corporate_actions as ca
from lmf_quant.database.models import CorporateActionKnowledge, RegulatoryFiling
from lmf_quant.jobs import handlers, schedule
from lmf_quant.services import instruments as ins
from tests import ipe_files as F

pytestmark = pytest.mark.integration
SAT = datetime(2026, 10, 17, tzinfo=UTC)          # a Saturday


class Ctx:
    def progress(self, *a, **k):
        pass

    def cancelled(self):
        return False


class FakeIPE:
    """The provider the handler builds (no network): serves a synthetic yearly zip."""

    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def held_years(self):
        return []

    def fetch(self, year, keep_held=True):
        self.calls.append(year)
        rows = self.rows.get(year, []) if isinstance(self.rows, dict) else self.rows
        return F.ipe_zip(year, rows), {"Last-Modified": "test"}


def test_weekly_entry_is_due_on_saturday_only():
    st = Settings(schedule=[e for e in DEFAULT_SCHEDULE if e.name == "cvm_ipe_refresh"])
    assert [e.name for e, _ in schedule.due_entries(st, SAT + timedelta(hours=9, minutes=5))] == ["cvm_ipe_refresh"]
    for d in range(1, 7):
        assert schedule.due_entries(st, SAT + timedelta(days=d, hours=9, minutes=5)) == []
    assert schedule.next_run(st.schedule[0], st, SAT + timedelta(days=1), False) == SAT + timedelta(days=7, hours=9)
    assert "cvm_ipe_refresh" in handlers.HANDLERS


def test_refresh_ingests_the_current_year_and_recomputes_knowledge_incrementally(db_session, tmp_path, monkeypatch):
    s = db_session
    fake = FakeIPE(F.rows_2026())
    monkeypatch.setattr(handlers, "_ipe_provider", lambda data_dir: fake)
    a = ins.create_listing(s, ticker="KNWX", venue="XNYS", currency="USD", instrument_type=InstrumentType.STOCK,
                           instrument_type_source="test")
    ca.ingest(s, a, ca.CorporateActionBatch(provider="alpaca", provider_symbol="KNWX", origin="dataset",
                                            window=(None, None), records=[ca.CorporateActionRecord(
                                                provider="alpaca", origin="dataset", event_key="alpaca:k1",
                                                action_type="cash_dividend", ex_date=date(2026, 3, 2),
                                                cash_amount=0.3, cash_currency="USD", symbol="KNWX")]))
    s.flush()
    before = s.scalar(select(func.count()).select_from(RegulatoryFiling))
    out = handlers.HANDLERS["cvm_ipe_refresh"](s, {"year": 2026, "data_dir": str(tmp_path)}, Ctx())
    assert fake.calls == [2026] and out["index"]["status"] != "already_ingested"
    assert s.scalar(select(func.count()).select_from(RegulatoryFiling)) > before
    assert a.id in handlers.knowledge_targets(s, True) or out["knowledge_listings"] >= 1
    k = s.scalars(select(CorporateActionKnowledge).where(CorporateActionKnowledge.asset_id == a.id)).all()
    assert len(k) == 1 and k[0].knowledge_basis == "ex_bar_open"
    # a second run: the same file is already ingested, nothing new in the ledger -> nothing to recompute
    out2 = handlers.HANDLERS["cvm_ipe_refresh"](s, {"year": 2026, "data_dir": str(tmp_path)}, Ctx())
    assert out2["index"]["status"] == "already_ingested" and out2["knowledge_listings"] == 0
    assert out2["knowledge"] is None


def test_refresh_in_january_also_refreshes_the_previous_year(db_session, tmp_path, monkeypatch):
    fake = FakeIPE({2026: F.rows_2024(), 2027: F.rows_2026()})     # distinct rows per yearly file
    monkeypatch.setattr(handlers, "_ipe_provider", lambda data_dir: fake)
    out = handlers.HANDLERS["cvm_ipe_refresh"](db_session, {"today": "2027-01-09", "data_dir": str(tmp_path)}, Ctx())
    assert fake.calls == [2026, 2027] and out["years"] == [2026, 2027]
    fake.calls.clear()
    handlers.HANDLERS["cvm_ipe_refresh"](db_session, {"today": "2027-02-06", "data_dir": str(tmp_path)}, Ctx())
    assert fake.calls == [2027]
