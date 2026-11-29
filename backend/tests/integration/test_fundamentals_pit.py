"""Phase B, blocks 10A / 10D / 10F: CVM company master, filings and point-in-time fundamentals.

The central test (10F, fundamental causality): net revenue for FY2025 (2025-01-01..2025-12-31) filed
with the CVM on 2026-03-15 must be UNAVAILABLE on 2026-01-30 and AVAILABLE on 2026-03-20.
All values are SYNTHETIC, in the exact CVM file layout (tests/cvm_files.py).
"""

from datetime import date, datetime

import pytest
from sqlalchemy import func, select

from lmf_quant.core.errors import ValidationError
from lmf_quant.database.models import Company, CompanyRegistration, Filing, FundamentalFact, Security
from lmf_quant.fundamentals import pit
from lmf_quant.fundamentals.cvm import CVMOpenDataProvider
from lmf_quant.services import fundamentals as svc
from tests.cvm_files import CNPJ, filing, financials_zip, line, register

pytestmark = pytest.mark.integration
CVM = CVMOpenDataProvider()
REV = "3.01"                     # Receita de Venda de Bens e/ou Servicos (fixed CVM account)
FY25 = (date(2025, 1, 1), date(2025, 12, 31))


def dfp_2025(receb="2026-03-15", revenue=1_000_000.0):
    return financials_zip(2025, [filing(9001, 1, "2025-12-31", receb)], dre_con=[
        line("2025-12-31", 1, REV, "Receita de Venda de Bens e/ou Serviços", revenue, "2025-12-31", "2025-01-01"),
        line("2025-12-31", 1, REV, "Receita de Venda de Bens e/ou Serviços", 800_000.0, "2024-12-31", "2024-01-01",
             comparative=True)])


def company_id(s):
    return s.scalar(select(Company.id).where(Company.tax_id == "12345678000195"))


# --- 10F: fundamental causality (mandatory) ------------------------------------------------------

def test_fundamental_causality_fy2025_revenue(db_session, tmp_path):
    s = db_session
    svc.ingest_financials(s, CVM, dfp_2025(), "DFP", data_dir=str(tmp_path))
    cid = company_id(s)

    before = pit.fact_as_of(s, cid, date(2026, 1, 30), account_code=REV, period_start=FY25[0], period_end=FY25[1])
    assert before.status == "unavailable" and before.value is None          # look-ahead prevented
    assert "DATA NOT AVAILABLE" in before.reason and "2026-03" not in before.reason   # no hint of the future

    after = pit.fact_as_of(s, cid, date(2026, 3, 20), account_code=REV, period_start=FY25[0], period_end=FY25[1])
    assert after.status == "available"
    assert after.value == 1_000_000.0 * 1000                                # ESCALA_MOEDA = MIL applied
    assert (after.period_start, after.period_end) == FY25
    assert after.filing_date == date(2026, 3, 15) and after.form_type == "DFP" and after.version == 1
    assert after.filing_date <= date(2026, 3, 20)


def test_availability_is_the_next_b3_session_after_receipt(db_session, tmp_path):
    """DT_RECEB has no time of day: a filing received on d is usable from the next B3 session, never on d."""
    s = db_session
    svc.ingest_financials(s, CVM, dfp_2025(), "DFP", data_dir=str(tmp_path))    # 2026-03-15 is a Sunday
    cid = company_id(s)
    f = s.scalar(select(Filing))
    assert f.filing_date == date(2026, 3, 15) and f.availability_date == date(2026, 3, 16)
    q = dict(account_code=REV, period_start=FY25[0], period_end=FY25[1])
    assert pit.fact_as_of(s, cid, date(2026, 3, 15), **q).status == "unavailable"     # the receipt day itself
    assert pit.fact_as_of(s, cid, date(2026, 3, 16), **q).status == "available"


def test_as_of_is_mandatory_and_a_date(db_session):
    s = db_session
    for bad in (None, datetime(2026, 3, 20, 12, 0), "2026-03-20"):
        with pytest.raises(ValidationError, match="as_of"):
            pit.fact_as_of(s, 1, bad, account_code=REV, period_end=FY25[1])
        with pytest.raises(ValidationError, match="as_of"):
            pit.facts_as_of(s, 1, bad)
    with pytest.raises(TypeError):
        pit.facts_as_of(s, 1)                       # no default: the virtual date can never be omitted


# --- restatements and comparatives ---------------------------------------------------------------

def test_restatement_replaces_the_value_only_from_its_own_availability(db_session, tmp_path):
    s = db_session
    # first weekly file: version 1 (filed 03-12) with its values
    svc.ingest_financials(s, CVM, dfp_2025(receb="2026-03-12", revenue=1_000_000.0), "DFP", data_dir=str(tmp_path))
    # a later weekly file: CVM now lists v1 and v2 (filed 03-24) but publishes only v2's values
    restated = financials_zip(2025, [filing(9001, 1, "2025-12-31", "2026-03-12"),
                                     filing(9002, 2, "2025-12-31", "2026-03-24")], dre_con=[
        line("2025-12-31", 2, REV, "Receita", 950_000.0, "2025-12-31", "2025-01-01")])
    rep = svc.ingest_financials(s, CVM, restated, "DFP", data_dir=str(tmp_path))
    assert rep["filings_new"] == 1 and rep["versions_already_stored"] == 0 and rep["conflicts"] == []
    cid = company_id(s)
    q = dict(account_code=REV, period_start=FY25[0], period_end=FY25[1])
    mid = pit.fact_as_of(s, cid, date(2026, 3, 20), **q)
    assert (mid.value, mid.version) == (1_000_000_000.0, 1)                # the original, as known then
    late = pit.fact_as_of(s, cid, date(2026, 3, 30), **q)
    assert (late.value, late.version, late.filing_date) == (950_000_000.0, 2, date(2026, 3, 24))


def test_values_of_an_unpublished_version_are_never_backdated(db_session, tmp_path):
    """First ingestion AFTER a restatement: CVM lists v1 (filed 03-12) and v2 (03-24) but only v2's values
    exist. v2's numbers must NOT be served on dates when only v1 was public."""
    s = db_session
    raw = financials_zip(2025, [filing(9001, 1, "2025-12-31", "2026-03-12"),
                                filing(9002, 2, "2025-12-31", "2026-03-24")], dre_con=[
        line("2025-12-31", 2, REV, "Receita", 950_000.0, "2025-12-31", "2025-01-01")])
    rep = svc.ingest_financials(s, CVM, raw, "DFP", data_dir=str(tmp_path))
    assert rep["versions_without_published_values"] == 1
    v1 = s.scalar(select(Filing).where(Filing.version == 1))
    assert v1.values_published is False and v1.filing_date == date(2026, 3, 12)
    cid = company_id(s)
    q = dict(account_code=REV, period_start=FY25[0], period_end=FY25[1])
    assert pit.fact_as_of(s, cid, date(2026, 3, 20), **q).status == "unavailable"
    assert pit.fact_as_of(s, cid, date(2026, 3, 25), **q).value == 950_000_000.0


def test_comparative_restatement_of_a_prior_year(db_session, tmp_path):
    s = db_session
    fy24 = financials_zip(2024, [filing(8001, 1, "2024-12-31", "2025-03-10")], dre_con=[
        line("2024-12-31", 1, REV, "Receita", 800_500.0, "2024-12-31", "2024-01-01")])
    svc.ingest_financials(s, CVM, fy24, "DFP", data_dir=str(tmp_path))
    svc.ingest_financials(s, CVM, dfp_2025(), "DFP", data_dir=str(tmp_path))   # comparative FY2024 = 800,000
    cid = company_id(s)
    q = dict(account_code=REV, period_start=date(2024, 1, 1), period_end=date(2024, 12, 31))
    orig = pit.fact_as_of(s, cid, date(2025, 6, 30), **q)
    assert (orig.value, orig.comparative) == (800_500_000.0, False)
    later = pit.fact_as_of(s, cid, date(2026, 6, 30), **q)
    assert (later.value, later.comparative, later.document_id) == (800_000_000.0, True, "9001")


def test_latest_period_known_on_a_date(db_session, tmp_path):
    s = db_session
    itr = financials_zip(2025, [filing(7001, 1, "2025-09-30", "2025-11-10", form="ITR")], form="ITR", dre_con=[
        line("2025-09-30", 1, REV, "Receita", 250_000.0, "2025-09-30", "2025-07-01"),      # quarter
        line("2025-09-30", 1, REV, "Receita", 700_000.0, "2025-09-30", "2025-01-01")])     # year to date
    svc.ingest_financials(s, CVM, itr, "ITR", data_dir=str(tmp_path))
    svc.ingest_financials(s, CVM, dfp_2025(), "DFP", data_dir=str(tmp_path))
    cid = company_id(s)
    q3 = pit.latest_as_of(s, cid, date(2026, 1, 30), account_code=REV, months=3)
    assert (q3.value, q3.period_start, q3.form_type) == (250_000_000.0, date(2025, 7, 1), "ITR")
    annual_jan = pit.latest_as_of(s, cid, date(2026, 1, 30), account_code=REV, months=12)
    assert annual_jan.status == "unavailable"                  # FY2024 only as a comparative filed in 2026
    annual_mar = pit.latest_as_of(s, cid, date(2026, 3, 20), account_code=REV, months=12)
    assert (annual_mar.period_end, annual_mar.value) == (date(2025, 12, 31), 1_000_000_000.0)


def test_balance_sheet_position_has_no_period_start(db_session, tmp_path):
    s = db_session
    raw = financials_zip(2025, [filing(9001, 1, "2025-12-31", "2026-03-15")], bpa_con=[
        line("2025-12-31", 1, "1", "Ativo Total", 5_000.0, "2025-12-31", group="DF Consolidado - Balanço Patrimonial "
             "Ativo"),
        line("2025-12-31", 1, "1", "Ativo Total", 4_000.0, "2024-12-31", comparative=True,
             group="DF Consolidado - Balanço Patrimonial Ativo")])
    svc.ingest_financials(s, CVM, raw, "DFP", data_dir=str(tmp_path))
    cid = company_id(s)
    r = pit.latest_as_of(s, cid, date(2026, 4, 1), account_code="1", months=None)
    assert (r.statement, r.period_start, r.period_end, r.value) == ("BPA", None, date(2025, 12, 31), 5_000_000.0)


# --- ingestion: lineage, idempotence ---------------------------------------------------------------

def test_ingestion_is_idempotent_and_keeps_lineage(db_session, tmp_path):
    s = db_session
    a = svc.ingest_financials(s, CVM, dfp_2025(), "DFP", data_dir=str(tmp_path))
    b = svc.ingest_financials(s, CVM, dfp_2025(), "DFP", data_dir=str(tmp_path))
    assert a["facts_written"] == 2 and b["facts_written"] == 0 and b["versions_already_stored"] == 1
    assert s.scalar(select(func.count()).select_from(FundamentalFact)) == 2
    assert (tmp_path / "regulatory" / "cvm" / f"{a['sha256']}.zip").exists()
    # the stored receipt date of a document is never overwritten by a file that states another one
    moved = financials_zip(2025, [filing(9001, 1, "2025-12-31", "2026-03-01")])
    c = svc.ingest_financials(s, CVM, moved, "DFP", data_dir=str(tmp_path))
    assert c["conflicts"] and s.scalar(select(Filing.filing_date)) == date(2026, 3, 15)


# --- 10A: company master ---------------------------------------------------------------------------

def test_company_master_from_the_cvm_register(db_session, tmp_path):
    s = db_session
    base = {"CNPJ_CIA": CNPJ, "DENOM_SOCIAL": "EMPRESA TESTE S.A.", "DENOM_COMERC": "TESTE", "DT_REG": "2001-05-02",
            "DT_CONST": "1990-01-01", "SIT": "ATIVO", "DT_INI_SIT": "2001-05-02", "CD_CVM": "99999",
            "SETOR_ATIV": "Energia Elétrica", "CATEG_REG": "Categoria A", "DT_INI_CATEG": "2010-01-01",
            "SIT_EMISSOR": "FASE OPERACIONAL", "DT_INI_SIT_EMISSOR": "2001-05-02", "CONTROLE_ACIONARIO": "PRIVADO"}
    old = {**base, "CD_CVM": "12345", "DT_REG": "1980-01-01", "SIT": "CANCELADA", "DT_CANCEL": "1999-12-31",
           "MOTIVO_CANCEL": "CANCELAMENTO VOLUNTÁRIO", "DENOM_SOCIAL": "EMPRESA TESTE ANTIGA S.A."}
    rows = [{**base, "TP_MERC": "BOLSA"}, {**base, "TP_MERC": "BALCÃO ORGANIZADO"}, {**old, "TP_MERC": "BOLSA"}]
    rep = svc.ingest_register(s, CVM, register(rows), data_dir=str(tmp_path))
    assert rep["registrations"] == 2 and rep["merged_market_types"] == 1 and rep["companies_created"] == 1
    c = s.scalar(select(Company))
    assert (c.tax_id, c.legal_name, c.country) == ("12345678000195", "EMPRESA TESTE S.A.", "BR")
    regs = {r.code: r for r in s.scalars(select(CompanyRegistration))}
    assert regs["99999"].status == "ATIVO" and regs["99999"].registration_date == date(2001, 5, 2)
    assert regs["99999"].market_type == "BALCÃO ORGANIZADO; BOLSA"
    assert regs["12345"].cancel_date == date(1999, 12, 31) and regs["12345"].company_id == c.id
    # a DFP filed under code 099999 attaches to the same legal entity
    svc.ingest_financials(s, CVM, dfp_2025(), "DFP", data_dir=str(tmp_path))
    assert s.scalar(select(func.count()).select_from(Company)) == 1
    assert s.scalar(select(Filing.company_id)) == c.id


def test_security_links_to_its_issuer_explicitly(db_session, tmp_path):
    s = db_session
    svc.ingest_financials(s, CVM, dfp_2025(), "DFP", data_dir=str(tmp_path))
    sec = Security(isin="BRTESTACNOR0", name="EMPRESA TESTE ON")
    s.add(sec)
    s.flush()
    with pytest.raises(ValidationError, match="source"):
        svc.link_security(s, sec.id, company_id(s), "")
    svc.link_security(s, sec.id, company_id(s), "test: issuer stated in the offering document")
    assert sec.company_id == company_id(s) and sec.company_link_source.startswith("test")
