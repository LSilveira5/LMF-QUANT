"""B3.6.4a - CVM IPE index storage (append-only) and the knowledge layer of ledger events, in the database.

* the index: a file twice writes nothing; a rebuilt file that drops a row and changes another keeps every old row
  (absent reported, the change is another row); duplicate rows of a file are stored once; classes per rule version;
* knowledge: golden PETR / ITUB / BBAS rows (decision, not proposal; conservative choice between close announcements;
  text tier before 2022-10-07), weekend delivery -> next session, the shared foreign CNPJ never matched, issuer by the
  FCA ticker index (and ambiguity), unmatched -> ex bar open; non-Brazil: provider announcement or ex bar open;
* append-only versions, idempotency, a ledger revision re-versions the knowledge row; the LEDGER is untouched
  (same rows, same hashes: no number of any run can change); ``visible`` never shows an event before ``usable_at``;
* the migration: upgrade from the previous head, tables equal to the models, downgrade, upgrade.

Every listing and protocol is SYNTHETIC; dates follow the real filings documented in the gate (section 12)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from sqlalchemy import create_engine, func, inspect, select, text

from lmf_quant.core.enums import InstrumentType
from lmf_quant.data import corporate_actions as ca
from lmf_quant.data import event_knowledge as ek
from lmf_quant.database.models import (
    Company,
    CompanyRegistration,
    CorporateAction,
    CorporateActionKnowledge,
    FundamentalIngestion,
    RegulatoryFiling,
    RegulatoryFilingClass,
)
from lmf_quant.services import instruments as ins
from tests import ipe_files as F
from tests.integration.test_corporate_actions_ledger import _alembic, scratch_db  # noqa: F401 (fixture)

pytestmark = pytest.mark.integration
SRC = "test fixture (synthetic)"
T0 = datetime(2026, 10, 20, 12, tzinfo=UTC)


def company(s, issuer, codes=None):
    cnpj, name, code = issuer
    c = Company(tax_id_type="CNPJ", tax_id="".join(ch for ch in cnpj if ch.isdigit()), country="BR",
                legal_name=name, source=SRC)
    s.add(c)
    s.flush()
    for k in codes or [code]:
        s.add(CompanyRegistration(company_id=c.id, regulator="CVM", code=k, source=SRC))
    s.flush()
    return c


def listing(s, ticker, venue="BVMF", currency="BRL", comp=None, isin=None):
    sec = ins.ensure_security(s, isin=isin, name=f"{ticker} (synthetic)", source=SRC) if (comp or isin) else None
    if comp is not None:
        sec.company_id, sec.company_link_source = comp.id, "test link (synthetic)"
    a = ins.create_listing(s, ticker=ticker, venue=venue, currency=currency, instrument_type=InstrumentType.STOCK,
                           instrument_type_source=SRC, security=sec)
    s.flush()
    return a


def ledger(s, a, provider, origin, records, now=T0):
    b = ca.CorporateActionBatch(provider=provider, provider_symbol=a.symbol, origin=origin, window=(None, None),
                                records=records)
    rep = ca.ingest(s, a, b, now=now)
    assert not rep["rejected"], rep["rejected"]


def cash(provider, ex, amount=1.0, key=None, **kw):
    return ca.make_record(provider, "embedded_bars", key or f"embedded:cash_dividend:{ex}", "cash_dividend", ex,
                          cash_amount=amount, cash_currency="BRL", **kw)


def marker(ex, code="EB"):
    comps = list(code[1:]) if code in ca.ESPECI_TABLE else ["?"]
    onsets = [{"ex_date": ex, "code": code, "especi": f"ON {code} NM", "components": comps}]
    return ca.marker_records(onsets, "X")


@pytest.fixture
def world(db_session, tmp_path):
    s = db_session
    for year, rows in ((2018, F.rows_2018()), (2024, F.rows_2024()), (2026, F.rows_2026())):
        rep = ek.ingest_index(s, F.ipe_zip(year, rows), data_dir=str(tmp_path))
        assert rep["status"] == "ingested"
    bb, pe, it, te = (company(s, F.BBAS), company(s, F.PETR), company(s, F.ITUB, ["19348", "1279"]),
                      company(s, F.TEST))
    a = {"BBAS3": listing(s, "BBAS3", comp=bb, isin="BRBBASACNOR3"), "PETR4": listing(s, "PETR4", comp=pe,
                                                                                    isin="BRPETRACNPR6"),
         "ITUB4": listing(s, "ITUB4", comp=it, isin="BRITUBACNPR1"), "TSTE3": listing(s, "TSTE3", comp=te,
                                                                                    isin="BRTSTEACNOR1")}
    ledger(s, a["BBAS3"], "yahoo", "embedded_bars", [
        ca.make_record("yahoo", "embedded_bars", "embedded:split:2024-04-16", "split", date(2024, 4, 16),
                       ratio_new=2.0, ratio_old=1.0),
        cash("yahoo", date(2026, 2, 24)), cash("yahoo", date(2026, 3, 3))])
    ledger(s, a["BBAS3"], "b3_cotahist", "marker", marker(date(2024, 4, 16)))
    ledger(s, a["PETR4"], "yahoo", "embedded_bars", [cash("yahoo", date(2026, 8, 24)),
                                                     cash("yahoo", date(2025, 1, 10))])   # no filing: unmatched
    ledger(s, a["ITUB4"], "b3_cotahist", "marker", marker(date(2018, 11, 21)) + marker(date(2026, 6, 19), "EJ"))
    ledger(s, a["TSTE3"], "yahoo", "embedded_bars", [cash("yahoo", date(2026, 9, 21)), cash("yahoo", date(2026, 3, 10)),
                                                     cash("yahoo", date(2002, 6, 3))])
    sina = listing(s, "600000", venue="XSHG", currency="CNY")
    ledger(s, sina, "sina", "dataset", [ca.make_record("sina", "dataset", "sina:1", "cash_dividend",
                                                       date(2025, 7, 10), cash_amount=0.1, cash_currency="CNY",
                                                       announcement_date=date(2025, 7, 3),
                                                       knowledge_basis="announcement")])
    us = listing(s, "SYNT", venue="XNYS", currency="USD")
    ledger(s, us, "alpaca", "dataset", [ca.make_record("alpaca", "dataset", "alpaca:1", "cash_dividend",
                                                       date(2025, 3, 3), cash_amount=0.2, cash_currency="USD")])
    a.update({"SINA": sina, "SYNT": us})
    return s, a


def current(s, a):
    return {k.event_key: k for k in s.scalars(select(CorporateActionKnowledge).where(
        CorporateActionKnowledge.asset_id == a.id, CorporateActionKnowledge.superseded_at.is_(None)))}


def ledger_state(s):
    return sorted(s.execute(select(CorporateAction.id, CorporateAction.record_hash, CorporateAction.superseded_at,
                                   CorporateAction.knowledge_basis, CorporateAction.announced_at)).all())


# --- index

def test_index_is_append_only_and_idempotent(db_session, tmp_path):
    s = db_session
    raw = F.ipe_zip(2026, F.rows_2026())
    r1 = ek.ingest_index(s, raw, data_dir=str(tmp_path))
    n = len(F.rows_2026()) - 1                                       # the duplicate row is stored once
    assert (r1["inserted"], r1["duplicate_rows_in_file"], r1["changed"], r1["absent_from_file"]) == (n, 1, 0, 0)
    assert s.scalar(select(func.count()).select_from(RegulatoryFiling)) == n
    ing = s.get(FundamentalIngestion, r1["ingestion_id"])
    assert (ing.provider, ing.dataset, ing.year, ing.sha256) == ("cvm_ipe", "ipe_cia_aberta", 2026, r1["sha256"])
    assert (tmp_path / ing.stored_as).exists()
    assert ek.ingest_index(s, raw, data_dir=str(tmp_path))["status"] == "already_ingested"
    assert s.scalar(select(func.count()).select_from(RegulatoryFiling)) == n
    # the CVM rebuilds the file in place: one row dropped, one subject edited, one new row
    rows = [dict(r) for r in F.rows_2026() if r["Link_Download"] != F.link(9_200_043)]
    next(r for r in rows if r["Link_Download"] == F.link(9_200_001))["Assunto"] = "Petrobras sobre remuneração"
    rows.append(F.row(F.PETR, "2026-10-19", F.FR, "Petrobras informa sobre dividendos", num=9_200_099))
    r2 = ek.ingest_index(s, F.ipe_zip(2026, rows, retrieved=T0 + timedelta(days=1)), data_dir=str(tmp_path))
    assert (r2["inserted"], r2["changed"], r2["absent_from_file"]) == (2, 1, 1)
    assert s.scalar(select(func.count()).select_from(RegulatoryFiling)) == n + 2      # nothing deleted
    assert s.scalar(select(func.count()).select_from(RegulatoryFiling).where(
        RegulatoryFiling.num_protocolo == 9_200_043)) == 1
    two = s.scalars(select(RegulatoryFiling).where(RegulatoryFiling.num_protocolo == 9_200_001)).all()
    assert {f.subject for f in two} == {"Petrobras informa sobre remuneração aos acionistas",
                                        "Petrobras sobre remuneração"}
    cls = s.scalars(select(RegulatoryFilingClass).join(RegulatoryFiling, RegulatoryFiling.id ==
                                                       RegulatoryFilingClass.filing_id)
                    .where(RegulatoryFiling.num_protocolo == 9_200_012)).one()
    assert (cls.rule_version, cls.topic, cls.stage, cls.excluded) == ("ipe_class_v3", "bonus", "excluded",
                                                                     {"bonus": "second-order notice (leilao)"})
    assert ek.classify_missing(s) == 0                              # every new row was classified on insert


def test_shared_foreign_cnpj_is_never_an_issuer_key(world):
    s, _ = world
    bb = s.scalar(select(Company).where(Company.tax_id == "00000000000191"))
    iss = ek.Issuer("00000000000191", frozenset({"1023"}), "security_company_link", "", bb.id)
    nums = {c.num_protocolo for c in ek.issuer_candidates(s, iss)}
    assert 9_200_020 in nums and 9_200_030 not in nums
    foreign = ek.Issuer("00000000000000", frozenset(), "fca_ticker", "")       # placeholder CNPJ, no CVM code
    assert ek.issuer_candidates(s, foreign) == []


# --- knowledge

def test_golden_knowledge_rows(world):
    s, a = world
    before = ledger_state(s)
    rep = ek.ingest_knowledge(s, now=T0)
    assert rep["events"] == rep["inserted"] == s.scalar(select(func.count()).select_from(CorporateActionKnowledge))
    assert ledger_state(s) == before                              # the ledger is untouched

    petr = current(s, a["PETR4"])["embedded:cash_dividend:2026-08-24"]
    assert (petr.knowledge_basis, petr.knowledge_date, petr.usable_from, petr.match_confidence) == \
        ("cvm_ipe_decision_filing", date(2026, 8, 6), date(2026, 8, 7), "window")
    assert petr.knowledge_at == datetime(2026, 8, 7, 3, tzinfo=UTC)       # end of the filing day, 24:00 BRT
    assert petr.usable_at == datetime(2026, 8, 7, 13, tzinfo=UTC)          # B3 open 10:00 BRT
    assert petr.ex_bar_open_at == datetime(2026, 8, 24, 13, tzinfo=UTC) and not petr.ambiguous
    dec = s.get(RegulatoryFiling, petr.decision_filing_id)
    assert dec.num_protocolo == 9_200_001 and petr.detail["issuer"]["basis"] == "security_company_link"

    bb = current(s, a["BBAS3"])
    split = bb["embedded:split:2024-04-16"]
    assert (split.knowledge_date, split.usable_from, split.announcement_bound) == \
        (date(2024, 2, 5), date(2024, 2, 6), date(2024, 1, 3))
    assert "earlier_filing_before_decision" in split.flags and split.knowledge_basis == "cvm_ipe_decision_filing"
    mk = next(k for key, k in bb.items() if key.startswith("marker:2024-04-16"))
    assert mk.knowledge_date == date(2024, 2, 5)                           # ON marker: same issuer-level match
    first, second = bb["embedded:cash_dividend:2026-02-24"], bb["embedded:cash_dividend:2026-03-03"]
    assert first.ambiguous and "ipe_ambiguous" in first.flags and first.knowledge_date == date(2026, 2, 19)
    assert second.knowledge_date == date(2026, 2, 19)
    assert len({m["cluster"] for m in first.matches if m["cluster"] is not None}) == 2

    it = current(s, a["ITUB4"])
    sp = next(k for key, k in it.items() if key.startswith("marker:2018-11-21"))
    assert sp.knowledge_basis == "cvm_ipe_text_match" and {"ipe_text_only", "ipe_ambiguous"} <= set(sp.flags)
    assert sp.knowledge_date == date(2018, 11, 1) and sp.match_confidence == "text"
    jcp = next(k for key, k in it.items() if key.startswith("marker:2026-06-19"))
    assert jcp.knowledge_date == date(2026, 5, 28)

    te = current(s, a["TSTE3"])
    sat = te["embedded:cash_dividend:2026-09-21"]
    assert sat.knowledge_date == date(2026, 9, 12) and sat.usable_from == date(2026, 9, 14)   # Sat -> Monday
    po = te["embedded:cash_dividend:2026-03-10"]
    assert po.knowledge_basis == "ex_bar_open" and {"ipe_unmatched", "ipe_proposal_only"} <= set(po.flags)
    assert po.usable_from == date(2026, 3, 10) and po.announcement_bound == date(2026, 3, 2)
    assert "ipe_not_covered" in te["embedded:cash_dividend:2002-06-03"].flags

    un = current(s, a["PETR4"])["embedded:cash_dividend:2025-01-10"]
    assert (un.knowledge_basis, un.usable_from, un.knowledge_date) == ("ex_bar_open", date(2025, 1, 10), None)
    assert un.knowledge_at == un.usable_at == un.ex_bar_open_at == datetime(2025, 1, 10, 13, tzinfo=UTC)

    sina = current(s, a["SINA"])["sina:1"]
    assert (sina.knowledge_basis, sina.knowledge_date, sina.usable_from) == \
        ("provider_announcement", date(2025, 7, 3), date(2025, 7, 4))
    us = current(s, a["SYNT"])["alpaca:1"]
    assert us.knowledge_basis == "ex_bar_open" and us.flags == ["no_provider_announcement"]

    sessions = ek.Sessions()
    for k in s.scalars(select(CorporateActionKnowledge)):          # invariants over every row
        assert k.usable_from <= (k.ex_bar_open_at.date() if k.ex_bar_open_at else k.ex_date)
        if k.usable_at and k.ex_bar_open_at:
            assert k.usable_at <= k.ex_bar_open_at
        if k.knowledge_date is not None:
            tz = sessions.timezone("BVMF" if k.knowledge_basis.startswith("cvm_ipe") else k.detail["calendar"])
            assert k.knowledge_date < k.ex_date and k.knowledge_at == ek._end_of_day(k.knowledge_date, tz)
            assert k.knowledge_at.astimezone(ZoneInfo(tz)).time() == datetime.min.time()


def test_idempotent_and_append_only_versions(world):
    s, a = world
    ek.ingest_knowledge(s, now=T0)
    n = s.scalar(select(func.count()).select_from(CorporateActionKnowledge))
    again = ek.ingest_knowledge(s, now=T0 + timedelta(hours=1))
    assert (again["inserted"], again["revised"], again["closed"]) == (0, 0, 0) and again["unchanged"] == n
    # a ledger revision of the PETR4 event (new amount) -> a new knowledge version pointing at the new ledger row
    ledger(s, a["PETR4"], "yahoo", "embedded_bars", [cash("yahoo", date(2026, 8, 24), 1.5),
                                                     cash("yahoo", date(2025, 1, 10))], now=T0 + timedelta(hours=2))
    rep = ek.ingest_knowledge(s, now=T0 + timedelta(hours=3))
    assert rep["revised"] == 1 and rep["inserted"] == 0
    vs = s.scalars(select(CorporateActionKnowledge).where(
        CorporateActionKnowledge.event_key == "embedded:cash_dividend:2026-08-24").order_by(
        CorporateActionKnowledge.id)).all()
    assert len(vs) == 2 and vs[0].superseded_by == vs[1].id and vs[1].superseded_at is None
    assert s.get(CorporateAction, vs[1].corporate_action_id).superseded_at is None
    assert vs[0].knowledge_date == vs[1].knowledge_date == date(2026, 8, 6)
    # an event that disappears from the current ledger closes its knowledge row without successor
    b = ca.CorporateActionBatch(provider="yahoo", provider_symbol="PETR4", origin="embedded_bars",
                                window=(date(2025, 1, 1), date(2026, 12, 31)),
                                records=[cash("yahoo", date(2026, 8, 24), 1.5)])
    assert ca.ingest(s, a["PETR4"], b, now=T0 + timedelta(hours=4))["disappeared"] == 1
    rep2 = ek.ingest_knowledge(s, now=T0 + timedelta(hours=5))
    # the 2026-08-24 event is re-versioned too: its prior_ex (an input of knowledge_v2) was the closed 2025 event
    assert (rep2["closed"], rep2["inserted"], rep2["revised"]) == (1, 0, 1)
    gone = s.scalars(select(CorporateActionKnowledge).where(
        CorporateActionKnowledge.event_key == "embedded:cash_dividend:2025-01-10")).one()
    assert gone.superseded_at is not None and gone.superseded_by is None


def test_issuer_through_the_fca_ticker_index(world):
    s, _ = world
    loose = listing(s, "TSTE4")                                        # no security, no issuer link
    ledger(s, loose, "yahoo", "embedded_bars", [cash("yahoo", date(2026, 9, 21))])
    fca = ek.FcaTickerIndex({"TSTE4": [("12345678000195", date(2010, 1, 4), None, "doc1")]})
    ek.ingest_knowledge(s, asset_ids=[loose.id], fca=fca, now=T0)
    k = current(s, loose)["embedded:cash_dividend:2026-09-21"]
    assert k.knowledge_date == date(2026, 9, 12) and k.detail["issuer"]["basis"] == "fca_ticker"
    # the event precedes the only declared period (latest FCA version): the single issuer, recorded as unbounded
    late = ek.FcaTickerIndex({"TSTE4": [("12345678000195", date(2026, 10, 1), None, "doc1")]})
    ek.ingest_knowledge(s, asset_ids=[loose.id], fca=late, now=T0 + timedelta(hours=1))
    k = current(s, loose)["embedded:cash_dividend:2026-09-21"]
    assert k.detail["issuer"]["basis"] == "fca_ticker_unbounded" and "issuer_unbounded" in k.flags
    assert k.knowledge_date == date(2026, 9, 12)
    after = ek.FcaTickerIndex({"TSTE4": [("12345678000195", date(2010, 1, 4), date(2020, 1, 2), "doc1")]})
    ek.ingest_knowledge(s, asset_ids=[loose.id], fca=after, now=T0 + timedelta(hours=2))
    assert "issuer_unresolved" in current(s, loose)["embedded:cash_dividend:2026-09-21"].flags   # after the period
    # two issuers declare the ticker on the date: ambiguous, nothing matched
    loose2 = listing(s, "TSTE5")
    ledger(s, loose2, "yahoo", "embedded_bars", [cash("yahoo", date(2026, 9, 21))])
    fca2 = ek.FcaTickerIndex({"TSTE5": [("12345678000195", None, None, "d1"), ("33000167000101", None, None, "d2")]})
    ek.ingest_knowledge(s, asset_ids=[loose2.id], fca=fca2, now=T0)
    k2 = current(s, loose2)["embedded:cash_dividend:2026-09-21"]
    assert k2.knowledge_basis == "ex_bar_open" and "issuer_unresolved" in k2.flags
    assert k2.detail["issuer_reason"].startswith("ambiguous")
    ek.ingest_knowledge(s, asset_ids=[loose2.id], fca=None, now=T0)  # no FCA index: unresolved, said why
    assert "no FCA ticker index" in current(s, loose2)["embedded:cash_dividend:2026-09-21"].detail["issuer_reason"]


def test_visible_never_before_usable_at(world):
    s, a = world
    ek.ingest_knowledge(s, now=T0)
    df = ek.knowledge_frame(s, a["BBAS3"].id)
    key = "embedded:split:2024-04-16"
    assert key not in set(ek.visible(df, "2024-02-05T23:59:00Z")["event_key"])
    assert key not in set(ek.visible(df, "2024-02-06T12:59:00Z")["event_key"])
    assert key in set(ek.visible(df, "2024-02-06T13:00:00Z")["event_key"])
    it = ek.knowledge_frame(s, a["ITUB4"].id)
    sp = next(k for k in it["event_key"] if k.startswith("marker:2018-11-21"))
    assert sp in set(ek.visible(it, "2018-11-05T13:00:00Z")["event_key"])           # text tier accepted
    refused = ek.visible(it, "2018-11-05T13:00:00Z", accept=("cvm_ipe_decision_filing",))
    assert sp not in set(refused["event_key"])                                       # falls back to the ex open
    assert sp in set(ek.visible(it, "2018-11-21T13:00:00Z", accept=("cvm_ipe_decision_filing",))["event_key"])
    assert list(df.columns) == ek.KNOWLEDGE_COLUMNS and df["id"].is_monotonic_increasing
    assert ek.knowledge_frame(s, a["BBAS3"].id).equals(df)                          # stable


def test_recall_report_shape(world):
    s, _ = world
    ek.ingest_knowledge(s, now=T0)
    rep = ek.recall_report(s, symbols=("PETR4", "ITUB4", "BBAS3", "NOPE3"), start=date(2014, 1, 1))
    assert rep["per_symbol"]["NOPE3"].startswith("DATA NOT AVAILABLE")
    band = rep["bands"]["2022-10-07..2026-12-31"]["cash"]["all"]
    assert band["events"] >= 4 and 0 < band["recall"] <= 1 and band["lag_days"]["median"] is not None
    assert rep["text_rule_vs_full_2022_10_07_on"]["events"] >= 1


# --- migration

def test_migration_adds_the_three_tables_and_downgrades(scratch_db):  # noqa: F811
    from lmf_quant.database.models import Base

    _alembic(scratch_db, "upgrade", "a4c7e1d9b352")
    eng = create_engine(scratch_db)
    names = ("regulatory_filing_index", "regulatory_filing_classes", "corporate_action_knowledge")
    assert not set(names) & set(inspect(eng).get_table_names())
    _alembic(scratch_db, "upgrade", "b9e4c2a7d815")
    insp = inspect(eng)
    for t in names:
        model = Base.metadata.tables[t]
        cols = {c["name"]: c for c in insp.get_columns(t)}
        assert {n: cols[n]["nullable"] for n in cols} == {c.name: c.nullable for c in model.columns}, t
        idx = {i["name"] for i in insp.get_indexes(t) if not i.get("duplicates_constraint")}
        assert idx == {i.name for i in model.indexes}, t
        checks = {c["name"] for c in insp.get_check_constraints(t)}
        assert {c.name for c in model.constraints if c.__class__.__name__ == "CheckConstraint"} == checks, t
    with eng.connect() as c:
        assert c.scalar(text("SELECT version_num FROM alembic_version")) == "b9e4c2a7d815"
    _alembic(scratch_db, "downgrade", "a4c7e1d9b352")
    assert not set(names) & set(inspect(eng).get_table_names())
    assert "corporate_actions" in inspect(eng).get_table_names()
    _alembic(scratch_db, "upgrade", "head")
    eng.dispose()


def test_frame_dtypes_are_text_for_snapshot_stability(world):
    s, a = world
    ek.ingest_knowledge(s, now=T0)
    df = ek.knowledge_frame(s, a["PETR4"].id)
    row = df[df["event_key"] == "embedded:cash_dividend:2026-08-24"].iloc[0]
    assert row["usable_from"] == "2026-08-07" and row["knowledge_at"].startswith("2026-08-07T03:00:00")
    assert isinstance(row["matches"], str) and pd.notna(row["record_hash"])


# --- audit 2026-10-21 regressions

def test_audit_regressions_csan_bbas_in_the_database(db_session, tmp_path):
    s = db_session
    ek.ingest_index(s, F.ipe_zip(2021, F.rows_2021_csan()), data_dir=str(tmp_path))
    ek.ingest_index(s, F.ipe_zip(2024, F.rows_2024_bbas_feb()), data_dir=str(tmp_path))
    cs, bb = company(s, F.CSAN), company(s, F.BBAS)
    csan = listing(s, "CSAN3", comp=cs, isin="BRCSANACNOR6")
    bbas = listing(s, "BBAS3", comp=bb, isin="BRBBASACNOR3")
    ledger(s, csan, "b3_cotahist", "marker", marker(date(2021, 5, 6), "EDB"))
    ledger(s, bbas, "b3_cotahist", "marker", marker(date(2024, 2, 22), "EX"))
    ledger(s, bbas, "yahoo", "embedded_bars", [cash("yahoo", date(2024, 3, 12))])
    ek.ingest_knowledge(s, now=T0)
    for k in current(s, csan).values():                        # dividend AND split markers of 2021-05-06
        assert (k.knowledge_date, k.usable_from) == (date(2021, 4, 30), date(2021, 5, 3)), k.event_key
        assert k.knowledge_basis == "cvm_ipe_text_match" and "issuer_link_not_pit" in k.flags
    jcp = current(s, bbas)["embedded:cash_dividend:2024-03-12"]
    assert (jcp.knowledge_date, jcp.usable_from) == (date(2024, 2, 23), date(2024, 2, 26))
    assert jcp.detail["prior_ex"] == "2024-02-22" and jcp.detail["not_anchors"] == {"minutes_before_prior_ex": 1}
    assert s.get(RegulatoryFiling, jcp.decision_filing_id).num_protocolo == 9_100_044


def test_issuer_link_point_in_time(world):
    s, a = world
    # an FCA row covering the date: the PIT link (no flag); without it: the static link, flagged
    fca = ek.FcaTickerIndex({"PETR4": [("33000167000101", date(2010, 1, 4), None, "d")]})
    ek.ingest_knowledge(s, asset_ids=[a["PETR4"].id], fca=fca, now=T0)
    k = current(s, a["PETR4"])["embedded:cash_dividend:2026-08-24"]
    assert k.detail["issuer"]["pit"] is True and "issuer_link_not_pit" not in k.flags
    ek.ingest_knowledge(s, asset_ids=[a["PETR4"].id], fca=None, now=T0 + timedelta(hours=1))
    k = current(s, a["PETR4"])["embedded:cash_dividend:2026-08-24"]
    assert k.detail["issuer"]["pit"] is False and "issuer_link_not_pit" in k.flags
    # the FCA names ANOTHER issuer on the date: conflict, nothing matched
    other = ek.FcaTickerIndex({"PETR4": [("12345678000195", date(2010, 1, 4), None, "d")]})
    ek.ingest_knowledge(s, asset_ids=[a["PETR4"].id], fca=other, now=T0 + timedelta(hours=2))
    k = current(s, a["PETR4"])["embedded:cash_dividend:2026-08-24"]
    assert k.knowledge_basis == "ex_bar_open" and k.detail["issuer_reason"].startswith("conflict")


def test_as_of_reproduces_the_state_of_the_time(world):
    s, a = world
    ek.ingest_knowledge(s, now=T0)
    ledger(s, a["PETR4"], "yahoo", "embedded_bars", [cash("yahoo", date(2026, 8, 24), 1.5),
                                                     cash("yahoo", date(2025, 1, 10))], now=T0 + timedelta(hours=2))
    ek.ingest_knowledge(s, now=T0 + timedelta(hours=3))
    key = "embedded:cash_dividend:2026-08-24"
    old = ek.knowledge_frame(s, a["PETR4"].id, as_of=T0 + timedelta(hours=1))
    new = ek.knowledge_frame(s, a["PETR4"].id)
    assert len(old) == 2 and len(new) == 3                       # the later version did not exist at as_of
    assert old["superseded_at"].isna().all()                      # closed only after as_of: open then
    o = ek.visible(old, "2026-08-10T13:00:00Z")
    n = ek.visible(new, "2026-08-10T13:00:00Z", as_of=T0 + timedelta(hours=1))
    assert list(o["id"]) == list(n["id"]) and key in set(o["event_key"])
    assert list(ek.visible(new, "2026-08-10T13:00:00Z")["id"]) != list(o["id"])


def test_refused_basis_without_ex_open_falls_back_to_the_ex_date():
    df = pd.DataFrame([{"id": 1, "event_key": "e", "knowledge_basis": "provider_announcement",
                        "usable_from": "2025-07-04", "usable_at": None, "ex_bar_open_at": None,
                        "ex_date": "2025-07-10", "superseded_at": None, "first_seen_at": "2025-01-01T00:00:00+00:00"}])
    assert len(ek.visible(df, "2025-07-05T12:00:00Z")) == 1                      # accepted: by usable_from
    assert len(ek.visible(df, "2025-07-05T12:00:00Z", accept=("cvm_ipe_decision_filing",))) == 0   # M4
    assert len(ek.visible(df, "2025-07-10T12:00:00Z", accept=("cvm_ipe_decision_filing",))) == 1


def test_ex_before_calendar_start_is_flagged(db_session):
    s = db_session
    old = listing(s, "OLDX3")
    ledger(s, old, "yahoo", "embedded_bars", [cash("yahoo", date(1985, 6, 3))])
    ek.ingest_knowledge(s, asset_ids=[old.id], now=T0)
    k = current(s, old)["embedded:cash_dividend:1985-06-03"]
    assert "ex_before_calendar_start" in k.flags and "no_session_schedule" not in k.flags
    assert k.usable_from == date(1985, 6, 3) and k.usable_at is None


def test_v1_rows_stay_as_closed_versions_when_v2_runs(world, monkeypatch):
    s, a = world
    monkeypatch.setattr(ek, "RULE_VERSION", "knowledge_v1")
    ek.ingest_knowledge(s, now=T0)
    monkeypatch.undo()
    rep = ek.ingest_knowledge(s, now=T0 + timedelta(hours=1))
    assert rep["revised"] == rep["events"] and rep["inserted"] == 0
    rows = s.scalars(select(CorporateActionKnowledge)).all()
    assert {r.rule_version for r in rows if r.superseded_at is None} == {"knowledge_v2"}
    assert {r.rule_version for r in rows if r.superseded_at is not None} == {"knowledge_v1"}
