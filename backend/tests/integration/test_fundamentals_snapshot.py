"""Phase B, block 10E: point-in-time fundamentals and normalized metrics frozen in the dataset snapshot.

1. an experiment extracts ROIC, net debt / EBITDA, revenue and net income of a B3 listing (CVM issuer) and a US
   listing (SEC issuer) at past dates;
2. its snapshot holds the issuers and the full fact history as stored at that moment;
3. AFTER the snapshot: a CVM restatement is ingested (received 2026-09-18, i.e. BEFORE the as_of 2026-09-21, so a
   live run sees it) and a stored SEC fact is altered;
4. the reproduction from the snapshot is 100% identical (values and provenance) - the later restatement is
   ignored; a live re-run sees and reports the changes.
Values SYNTHETIC (tests/fundamentals_world.py).
"""


import pytest
from sqlalchemy import text

from lmf_quant.core.enums import InstrumentType
from lmf_quant.database.models import DatasetSnapshot, Experiment
from lmf_quant.fundamentals.cvm import CVMOpenDataProvider
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.services import experiments as xsvc
from lmf_quant.services import fundamentals as fsvc
from lmf_quant.services import instruments
from tests.fundamentals_world import cvm_industrial, ingest_all

pytestmark = pytest.mark.integration
AS_OF = ["2026-02-20", "2026-03-20", "2026-09-21"]
METRICS = ["roic", "net_debt_to_ebitda", "revenue", "net_income"]


@pytest.fixture
def world(db_session, tmp_path, monkeypatch):
    monkeypatch.setattr(xsvc, "snapshots_root", lambda: tmp_path / "snapshots")
    s = db_session
    ids = ingest_all(s, tmp_path)
    for ticker, venue, ccy, isin, cid in (("TSTB3", "BVMF", "BRL", "BRTSTBACNOR1", ids["cvm"]),
                                          ("TSTX", "XNAS", "USD", "US0000000001", ids["sec"])):
        sec = instruments.ensure_security(s, isin=isin, name=ticker, source="test")
        instruments.create_listing(s, ticker=ticker, venue=venue, currency=ccy, instrument_type=InstrumentType.STOCK,
                                   instrument_type_source="test", security=sec)
        fsvc.link_security(s, sec.id, cid, "test: issuer stated in the synthetic filings")
    s.flush()
    return s, ids, tmp_path


def spec():
    return ResearchSpec.model_validate({"config": {
        "assets": ["TSTB3:BVMF", "TSTX:XNAS"], "strategy": "BUY_AND_HOLD", "start_date": "2025-01-02",
        "end_date": "2026-09-21", "initial_capital": 100000, "commission": 0.0, "slippage": 0.0, "currency": "BRL"},
        "study": {"type": "fundamentals", "metrics": METRICS, "as_of_dates": AS_OF, "basis": "ttm"}})


def run(s, e):
    xsvc.submit(s, e)
    xsvc.run(s, e.id, workers=1)
    s.refresh(e)
    assert e.status == "succeeded", e.error
    return e


def rows(e, symbol, as_of, metric):
    return next(r for r in e.results["fundamentals"]["rows"]
                if (r["symbol"], r["as_of"], r["metric"]) == (symbol, as_of, metric))


def test_fundamentals_are_frozen_in_the_snapshot_and_later_restatements_ignored(world):
    s, ids, tmp = world
    orig = run(s, xsvc.create(s, spec(), "fundamentals"))
    roic_br = rows(orig, "TSTB3:BVMF", "2026-09-21", "roic")
    assert roic_br["status"] == "available" and roic_br["value"] == pytest.approx(200 * (1 - 45 / 150) / 2600)
    assert rows(orig, "TSTB3:BVMF", "2026-02-20", "roic")["status"] == "unavailable"     # DFP received 03-15
    lev_us = rows(orig, "TSTX:XNAS", "2026-03-20", "net_debt_to_ebitda")
    assert lev_us["value"] == pytest.approx(1_500_000 / 1_000_000) and lev_us["regulator"] == "SEC"
    assert {c.get("source_concept") for c in lev_us["components"]} >= {"LongTermDebt", "OperatingIncomeLoss"}
    assert any(c.get("term") == "short_term_borrowings" and c["value"] is None for c in lev_us["components"])

    snap = s.get(DatasetSnapshot, orig.dataset_snapshot_id)
    items = {i["key"]: i for i in snap.manifest["items"]}
    assert items[f"facts:{ids['cvm']}"]["kind"] == "fundamental_facts"
    # point in time: the frozen facts keep BOTH the financial period and the date it became usable
    pit = {"period_start", "period_end", "filing_date", "availability_date"}
    assert pit <= set(items[f"facts:{ids['cvm']}"]["columns"]) and pit <= set(items[f"facts:{ids['sec']}"]["columns"])
    assert items[f"facts:{ids['sec']}"]["rows_by_regulator"] == {"SEC": items[f"facts:{ids['sec']}"]["rows"]}
    assert any(k.startswith("company:") for k in items)

    # 3. after the snapshot: a CVM restatement (received 2026-09-18 < as_of 2026-09-21) and an altered SEC fact
    restated = cvm_industrial(version=2, doc=9002, receb="2026-09-18", revenue=1_100.0, ebit=260.0)
    rep = fsvc.ingest_financials(s, CVMOpenDataProvider(), restated, "DFP", data_dir=str(tmp))
    assert rep["filings_new"] == 1 and rep["facts_written"] > 0
    s.execute(text("UPDATE fundamental_facts SET value = value * 2 WHERE company_id = :c AND account_code = "
                   "'OperatingIncomeLoss'"), {"c": ids["sec"]})
    s.flush()

    # 4. reproduction from the snapshot: identical, restatement ignored
    r = s.get(Experiment, xsvc.reproduce(s, orig.id, "snapshot").id)
    xsvc.run(s, r.id, workers=1)
    s.refresh(r)
    assert r.status == "succeeded", r.error
    assert r.reproduction["exact"] and r.results == orig.results
    assert rows(r, "TSTB3:BVMF", "2026-09-21", "revenue")["value"] == 1_000_000.0

    # live re-run: sees the restatement and the altered fact, and says the dataset changed
    live = s.get(Experiment, xsvc.reproduce(s, orig.id, "live").id)
    xsvc.run(s, live.id, workers=1)
    s.refresh(live)
    v = live.reproduction
    assert not v["exact"] and not v["dataset_identical"] and not v["results_identical"]
    assert {d["key"] for d in v["dataset_changes"]} >= {f"facts:{ids['cvm']}", f"facts:{ids['sec']}"}
    rev = rows(live, "TSTB3:BVMF", "2026-09-21", "revenue")
    assert rev["value"] == 1_100_000.0 and rev["components"][0]["source_document"] == "9002"
    assert rows(live, "TSTB3:BVMF", "2026-03-20", "revenue")["value"] == 1_000_000.0    # as known in March


def test_a_listing_without_an_issuer_is_data_not_available(world):
    s, _, _ = world
    sec = instruments.ensure_security(s, isin="BRNOISSUER01", name="NOISSUER", source="test")
    instruments.create_listing(s, ticker="NOISS3", venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                               instrument_type_source="test", security=sec)
    sp = spec().model_dump(mode="json")
    sp["config"]["assets"] = ["NOISS3:BVMF"]
    sp["universe"] = None
    e = run(s, xsvc.create(s, ResearchSpec.model_validate(sp), "no issuer"))
    assert all(r["status"] == "unavailable" and "no issuer" in r["reason"] for r in e.results["fundamentals"]["rows"])


def test_future_as_of_dates_are_refused(world):
    s, _, _ = world
    sp = spec().model_dump(mode="json")
    sp["study"]["as_of_dates"] = ["2099-01-01"]
    e = xsvc.create(s, ResearchSpec.model_validate(sp), "future")
    xsvc.submit(s, e)
    with pytest.raises(Exception, match="not in the past"):
        xsvc.run(s, e.id, workers=1)

