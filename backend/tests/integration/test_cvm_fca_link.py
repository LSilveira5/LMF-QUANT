"""Block F1: CVM FCA valor_mobiliario -> issuer <-> listing link (synthetic values; real file layout).

* a declared B3 ticker resolved point in time links the listing's security to the issuer (evidence: document,
  version, DT_RECEB); re-delivery is idempotent; a re-delivered document with another receipt date is a conflict
  and the stored date wins;
* causality: an FCA received after as_of is not read, nor a version superseded on as_of;
* ambiguity (two listings carried the ticker in the trading period) and absence (no listing / not registered)
  are explicit and link nothing; never by name;
* an existing different link is reported, never overwritten;
* the link a run consumed stays frozen in its snapshot (``company:<asset_id>``) after the live link changes.
"""

from __future__ import annotations

from datetime import date

import pytest
from sqlalchemy import text

from lmf_quant.core.enums import InstrumentType
from lmf_quant.data.snapshots import SnapshotData, SnapshotMarketData
from lmf_quant.database.models import Company, DatasetSnapshot, Experiment, Filing, FundamentalIngestion, Security
from lmf_quant.fundamentals.cvm import CVMOpenDataProvider
from lmf_quant.research.experiment import ResearchSpec
from lmf_quant.services import experiments as xsvc
from lmf_quant.services import fundamentals as fsvc
from lmf_quant.services import instruments as ins
from tests import cvm_files as C
from tests.fundamentals_world import ingest_all

pytestmark = pytest.mark.integration
SRC = "test fixture (synthetic)"
V1 = C.filing(7001, 1, "2025-01-01", "2025-05-30", form="FCA")        # usable 2025-06-02


def listing(s, ticker, isin, listed=None, delisted=None):
    sec = ins.ensure_security(s, isin=isin, name=f"{ticker} (synthetic)", source=SRC)
    return ins.create_listing(s, ticker=ticker, venue="BVMF", currency="BRL", instrument_type=InstrumentType.STOCK,
                              instrument_type_source=SRC, security=sec, listed_at=listed, delisted_at=delisted)


def ingest(s, tmp_path, raw, as_of=None):
    return fsvc.ingest_fca(s, CVMOpenDataProvider(), raw, as_of=as_of, data_dir=str(tmp_path))


def by_ticker(rep):
    return {o["ticker"]: o for o in rep["links"]}


def test_declared_ticker_links_the_security_with_fca_evidence(db_session, tmp_path):
    s = db_session
    a = listing(s, "TSTB3", "BRTSTBACNOR1", listed=date(2010, 1, 4))
    raw = C.fca_zip(2025, [V1], [C.fca_security(7001, 1, "TSTB3", end="2021-05-07", segment="Básico"),
                                 C.fca_security(7001, 1, "TSTB3", start="2021-05-10"),
                                 C.fca_security(7001, 1, "", kind="Debêntures")])
    rep = ingest(s, tmp_path, raw)
    o = by_ticker(rep)["TSTB3"]
    assert o["status"] == "linked" and o["listing_id"] == a.id and o["period"] == ["2010-01-04", "2026-09-25"]
    sec = s.get(Security, a.security_id)
    company = fsvc.company_by_tax_id(s, "12345678000195")
    assert sec.company_id == company.id
    assert sec.company_link_source.startswith("CVM FCA valor_mobiliario doc 7001 v1 DT_RECEB 2025-05-30 "
                                              "(usable 2025-06-02) ticker TSTB3")
    f = s.query(Filing).filter_by(document_id="7001").one()
    assert (f.form_type, f.availability_date, f.values_published) == ("FCA", date(2025, 6, 2), False)
    ing = s.get(FundamentalIngestion, rep["ingestion_id"])
    assert ing.dataset == "fca" and ing.sha256 == rep["sha256"] and ing.report["link_counts"] == {"linked": 1}
    assert ing.report["links"][0]["evidence"] == sec.company_link_source
    # the listing has a known start (listed_at): TEMPORAL_MATCH, recorded in the outcome and in the evidence
    assert o["resolution"]["status"] == "TEMPORAL_MATCH" and "resolution_note" not in o
    assert "ticker TSTB3 [TEMPORAL_MATCH];" in sec.company_link_source
    assert ing.report["resolution_counts"] == {"TEMPORAL_MATCH": 1}

    # re-delivery: idempotent, the first evidence is kept
    again = ingest(s, tmp_path, raw)
    assert again["filings"]["filings_new"] == 0 and by_ticker(again)["TSTB3"]["status"] == "already_linked"
    assert s.get(Security, a.security_id).company_link_source == sec.company_link_source
    # the same document re-delivered with another receipt date: conflict reported, stored date wins
    moved = C.fca_zip(2025, [C.filing(7001, 1, "2025-01-01", "2025-07-01", form="FCA")],
                      [C.fca_security(7001, 1, "TSTB3")])
    rep3 = ingest(s, tmp_path, moved)
    assert rep3["filings"]["conflicts"][0]["document_id"] == "7001"
    assert s.query(Filing).filter_by(document_id="7001").one().filing_date == date(2025, 5, 30)


def test_fca_received_after_as_of_is_not_read(db_session, tmp_path):
    s = db_session
    a = listing(s, "TSTB3", "BRTSTBACNOR1")
    raw = C.fca_zip(2025, [V1], [C.fca_security(7001, 1, "TSTB3")])
    for as_of in (date(2025, 5, 29), date(2025, 5, 30)):          # before / on the receipt day
        rep = ingest(s, tmp_path, raw, as_of=as_of)
        assert by_ticker(rep)["TSTB3"]["status"] == "not_usable_on_as_of"
        assert s.get(Security, a.security_id).company_id is None
    assert by_ticker(ingest(s, tmp_path, raw, as_of=date(2025, 6, 2)))["TSTB3"]["status"] == "linked"


def test_superseded_version_is_not_read(db_session, tmp_path):
    """v2 (received 2025-08-15, usable 08-18) is stored; an older copy of the file whose rows are v1's is then
    ingested with as_of after 08-18: v1 is superseded on as_of, nothing is read from it."""
    s = db_session
    a = listing(s, "TSTB3", "BRTSTBACNOR1")
    v2 = C.filing(7002, 2, "2025-01-01", "2025-08-15", form="FCA")
    ingest(s, tmp_path, C.fca_zip(2025, [V1, v2], [C.fca_security(7002, 2, "OTHR3")]), as_of=date(2025, 9, 1))
    old = C.fca_zip(2025, [V1], [C.fca_security(7001, 1, "TSTB3")])
    rep = ingest(s, tmp_path, old, as_of=date(2025, 9, 1))
    assert by_ticker(rep)["TSTB3"]["status"] == "not_usable_on_as_of"
    assert s.get(Security, a.security_id).company_id is None
    # as known before v2 was usable, v1 is the version to read
    assert by_ticker(ingest(s, tmp_path, old, as_of=date(2025, 8, 1)))["TSTB3"]["status"] == "linked"


def test_ambiguous_and_absent_listings_link_nothing(db_session, tmp_path):
    s = db_session
    old = listing(s, "REUS3", "BRREUSACN001", date(2010, 1, 4), date(2018, 12, 28))
    new = listing(s, "REUS3", "BRREUSACN002", date(2022, 1, 3))
    gone = listing(s, "GONE3", "BRGONEACN001", date(2005, 1, 3), date(2008, 12, 30))
    raw = C.fca_zip(2025, [V1], [
        C.fca_security(7001, 1, "REUS3", start="2012-01-02"),          # spans both carriers
        C.fca_security(7001, 1, "GONE3", start="2015-01-02"),          # carried only before the period
        C.fca_security(7001, 1, "NOPE3"),                              # no listing ever carried it
        C.fca_security(7001, 1, "NOST3", start=""),                    # trading start not stated
        C.fca_security(7001, 1, "OTCX3", admin="", market="Balcão Não-Organizado"),
    ])
    o = by_ticker(ingest(s, tmp_path, raw))
    assert o["REUS3"]["status"] == "ambiguous" and "ambiguous" in o["REUS3"]["reason"]
    assert o["GONE3"]["status"] == "data_not_available" and "DATA NOT AVAILABLE" in o["GONE3"]["reason"]
    assert o["NOPE3"]["status"] == "data_not_available" and "not registered" in o["NOPE3"]["reason"]
    assert o["NOST3"]["status"] == "data_not_available" and "trading start" in o["NOST3"]["reason"]
    assert o["OTCX3"]["status"] == "not_b3"
    assert o["REUS3"]["resolution"]["status"] == "AMBIGUOUS"
    assert o["GONE3"]["resolution"]["status"] == "UNRESOLVED"
    assert o["NOPE3"]["resolution"]["status"] == "UNRESOLVED"
    assert "resolution" not in o["NOST3"] and "resolution" not in o["OTCX3"]       # never reached the resolution
    for a in (old, new, gone):
        assert s.get(Security, a.security_id).company_id is None


def test_unbounded_single_candidate_is_linked_and_recorded(db_session, tmp_path):
    """A2: a listing with no recorded start (no listed_at, no TICKER valid_from) matches only through a validity
    of unknown start - UNBOUNDED. The single candidate is accepted for the link, and the status (with its reason)
    is recorded in the report and in the link evidence."""
    s = db_session
    a = listing(s, "TSTB3", "BRTSTBACNOR1")                    # no listed_at
    rep = ingest(s, tmp_path, C.fca_zip(2025, [V1], [C.fca_security(7001, 1, "TSTB3")]))
    o = by_ticker(rep)["TSTB3"]
    assert o["status"] == "linked" and o["listing_id"] == a.id
    assert o["resolution"]["status"] == "UNBOUNDED" and o["resolution"]["identifier_type"] == "ticker_mic"
    assert "start unknown" in o["resolution"]["basis"] and o["resolution_note"].startswith("UNBOUNDED:")
    assert rep["resolution_counts"] == {"UNBOUNDED": 1}
    sec = s.get(Security, a.security_id)
    assert sec.company_link_source == o["evidence"] and "ticker TSTB3 [UNBOUNDED];" in sec.company_link_source
    assert len(sec.company_link_source) <= 200 and sec.company_link_source.endswith(rep["sha256"][:12])
    # the CLI summary counts it
    summary = fsvc.fca_summary(rep, 1.0, 123)
    assert summary["unbounded_linked"] == 1 and summary["link_counts"] == {"linked": 1}


def test_existing_different_link_is_reported_not_overwritten(db_session, tmp_path):
    s = db_session
    a = listing(s, "TSTB3", "BRTSTBACNOR1")
    other = Company(tax_id_type="CNPJ", tax_id="11111111000111", country="BR", legal_name="OUTRA S.A.", source=SRC)
    s.add(other)
    s.flush()
    fsvc.link_security(s, a.security_id, other.id, "manual: B3 issuer page")
    o = by_ticker(ingest(s, tmp_path, C.fca_zip(2025, [V1], [C.fca_security(7001, 1, "TSTB3")])))["TSTB3"]
    assert o["status"] == "conflict" and o["linked_company_id"] == other.id
    assert fsvc.fca_summary({"links": [o]}, 0, 0)["conflicts"][0]["linked_company_id"] == other.id
    sec = s.get(Security, a.security_id)
    assert (sec.company_id, sec.company_link_source) == (other.id, "manual: B3 issuer page")


def test_a_security_declared_by_two_issuers_is_ambiguous(db_session, tmp_path):
    s = db_session
    a = listing(s, "TSTB3", "BRTSTBACNOR1")
    other = "98.765.432/0001-10"
    raw = C.fca_zip(2025, [V1, C.filing(7003, 1, "2025-01-01", "2025-05-30", cnpj=other, code="088888",
                                        form="FCA")],
                    [C.fca_security(7001, 1, "TSTB3"), C.fca_security(7003, 1, "TSTB3", cnpj=other)])
    rep = ingest(s, tmp_path, raw)
    assert [o["status"] for o in rep["links"]] == ["ambiguous", "ambiguous"]
    assert s.get(Security, a.security_id).company_id is None


def test_link_consumed_by_a_run_stays_frozen_in_its_snapshot(db_session, tmp_path, monkeypatch):
    monkeypatch.setattr(xsvc, "snapshots_root", lambda: tmp_path / "snapshots")
    s = db_session
    ids = ingest_all(s, tmp_path)
    a = listing(s, "TSTB3", "BRTSTBACNOR1")
    rep = ingest(s, tmp_path, C.fca_zip(2025, [V1], [C.fca_security(7001, 1, "TSTB3")]))
    assert by_ticker(rep)["TSTB3"]["status"] == "linked"
    evidence = s.get(Security, a.security_id).company_link_source
    spec = ResearchSpec.model_validate({"config": {
        "assets": ["TSTB3:BVMF"], "strategy": "BUY_AND_HOLD", "start_date": "2025-01-02", "end_date": "2026-09-21",
        "initial_capital": 100000, "commission": 0.0, "slippage": 0.0, "currency": "BRL"},
        "study": {"type": "fundamentals", "metrics": ["revenue"], "as_of_dates": ["2026-09-21"], "basis": "ttm"}})

    orig = xsvc.create(s, spec, "fca link")
    xsvc.submit(s, orig)
    xsvc.run(s, orig.id, workers=1)
    s.refresh(orig)
    assert orig.status == "succeeded", orig.error
    row = orig.results["fundamentals"]["rows"][0]
    assert row["company"] == "CNPJ:12345678000195" and row["status"] == "available"
    snap = s.get(DatasetSnapshot, orig.dataset_snapshot_id)
    assert f"company:{a.id}" in {i["key"] for i in snap.manifest["items"]}
    frozen = SnapshotMarketData(SnapshotData(tmp_path / "snapshots", orig.dataset_snapshot_id)).company_of(a)
    assert frozen["link_source"] == evidence and frozen["tax_id"] == "12345678000195"

    # the live link changes after the run (another issuer - the synthetic bank - and another source)
    s.execute(text("UPDATE securities SET company_id = :c, company_link_source = 'changed' WHERE id = :i"),
              {"c": ids["bank"], "i": a.security_id})
    s.flush()
    s.expire_all()

    r = s.get(Experiment, xsvc.reproduce(s, orig.id, "snapshot").id)
    xsvc.run(s, r.id, workers=1)
    s.refresh(r)
    assert r.status == "succeeded", r.error
    assert r.reproduction["exact"] and r.results == orig.results
    live = s.get(Experiment, xsvc.reproduce(s, orig.id, "live").id)
    xsvc.run(s, live.id, workers=1)
    s.refresh(live)
    assert not live.reproduction["exact"]
    assert live.results["fundamentals"]["rows"][0]["company"] == "CNPJ:98765432000110"
