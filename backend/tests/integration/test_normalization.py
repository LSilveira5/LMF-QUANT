"""Phase B, block 10C: normalized metrics over CVM accounts and SEC XBRL tags, point-in-time, with provenance.
Synthetic filers: tests/fundamentals_world.py."""

from datetime import date

import pytest
from sqlalchemy import func, select

from lmf_quant.database.models import Filing, FundamentalFact
from lmf_quant.fundamentals import pit
from lmf_quant.fundamentals.normalization import MAPPING_VERSION, normalized
from tests.fundamentals_world import K10, ingest_all

pytestmark = pytest.mark.integration


@pytest.fixture
def world(db_session, tmp_path):
    ids = ingest_all(db_session, tmp_path)
    facts = {k: pit.load_company_facts(db_session, v) for k, v in ids.items()}
    return db_session, ids, facts


def test_cross_source_revenue_in_one_standard_metric(world):
    """The same metric 'revenue' from a CVM account (3.01) and a SEC XBRL tag (Revenues) on one as_of date."""
    _, _, facts = world
    as_of = date(2026, 3, 20)
    br = normalized(facts["cvm"], "revenue", as_of, basis="fy")
    us = normalized(facts["sec"], "revenue", as_of, basis="fy")
    for m in (br, us):
        assert m.status == "available" and m.metric == "revenue" and m.mapping_version == MAPPING_VERSION
        assert (m.period_start, m.period_end) == (date(2025, 1, 1), date(2025, 12, 31))
    assert (br.value, br.unit, br.regulator) == (1_000_000.0, "BRL", "CVM")
    assert (us.value, us.unit, us.regulator) == (5_000_000.0, "USD", "SEC")
    (cb,), (cu,) = br.components, us.components
    assert (cb["source_concept"], cb["statement"], cb["source_document"], cb["form_type"]) == ("3.01", "DRE", "9001",
                                                                                              "DFP")
    assert cb["account_name"] == "Receita de Venda de Bens e/ou Serviços" and cb["filing_date"] == date(2026, 3, 15)
    assert (cu["source_concept"], cu["statement"], cu["source_document"], cu["form_type"]) == ("Revenues", "us-gaap",
                                                                                              K10, "10-K")
    assert cu["filing_date"] == date(2026, 2, 20) and cu["availability_date"] == date(2026, 2, 20)


def test_each_source_is_used_only_from_its_availability(world):
    _, _, facts = world
    feb = date(2026, 2, 20)            # SEC 10-K accepted 10:00 ET that day: usable; CVM DFP received 03-15
    assert normalized(facts["sec"], "revenue", feb).status == "available"
    cvm = normalized(facts["cvm"], "revenue", feb)
    assert cvm.status == "unavailable" and "DATA NOT AVAILABLE" in cvm.reason and "2026-03" not in cvm.reason
    assert normalized(facts["sec"], "revenue", date(2026, 2, 19)).status == "unavailable"


def test_ttm_uses_fy_plus_ytd_minus_prior_ytd_only_once_the_10q_is_available(world):
    _, _, facts = world
    # 10-Q accepted 2026-05-01 16:30 ET (after the 15:30 cut-off): usable from the next session, 2026-05-04
    before = normalized(facts["sec"], "revenue", date(2026, 5, 1), basis="ttm")
    assert (before.value, before.period_end) == (5_000_000.0, date(2025, 12, 31))
    after = normalized(facts["sec"], "revenue", date(2026, 5, 4), basis="ttm")
    assert (after.value, after.period_end) == (5_000_000.0 + 1_400_000.0 - 1_200_000.0, date(2026, 3, 31))
    signs = sorted((c["period_end"], c["weight"]) for c in after.components)
    assert signs == [(date(2025, 3, 31), -1.0), (date(2025, 12, 31), 1.0), (date(2026, 3, 31), 1.0)]


def test_all_base_concepts_and_derived_metrics(world):
    _, _, facts = world
    d = date(2026, 3, 20)
    cvm = {m: normalized(facts["cvm"], m, d) for m in ("ebit", "ebitda", "net_income", "total_assets", "total_equity",
                                                     "net_debt", "operating_cash_flow", "capex", "roe", "roic",
                                                     "net_debt_to_ebitda")}
    assert all(m.status == "available" for m in cvm.values()), {k: m.reason for k, m in cvm.items()}
    k = 1000.0                                                      # CVM file in thousands
    assert cvm["ebitda"].value == (200 + 80) * k
    assert cvm["net_debt"].value == ((200 + 100 + 500 + 200) - (300 + 100)) * k         # leases (999) excluded
    assert cvm["capex"].value == (120 + 30) * k                                          # disposals (40) excluded
    assert {c["account_name"] for c in cvm["capex"].components} == {"Aquisição de imobilizado",
                                                                     "Aquisição de intangível"}
    assert cvm["roe"].value == pytest.approx(105 / 2000)
    assert cvm["roic"].value == pytest.approx(200 * (1 - 45 / 150) / (2000 + 600))
    assert cvm["net_debt_to_ebitda"].value == pytest.approx(600 / 280)
    assert {c["part"] for c in cvm["roic"].components} == {"ebit", "income_tax", "pretax_income", "total_equity",
                                                            "net_debt"}

    sec = {m: normalized(facts["sec"], m, d) for m in ("ebitda", "net_debt", "roic", "capex", "total_equity")}
    assert all(m.status == "available" for m in sec.values()), {k: m.reason for k, m in sec.items()}
    assert sec["ebitda"].value == 1_000_000.0
    assert sec["net_debt"].value == (2_000_000 + 500_000) - (700_000 + 300_000)
    assert sec["roic"].value == pytest.approx(900_000 * (1 - 0.25) / (4_000_000 + 1_500_000))
    assert any(c.get("note", "").startswith("not reported") for c in sec["capex"].components)   # optional intangibles
    assert sec["total_equity"].components[0]["source_concept"] == "StockholdersEquity"   # no NCI tag: fallback


def test_bank_layout_is_not_mapped_as_an_industrial_company(world):
    """In the CVM bank layout 3.05 is PRE-TAX income: it must never be read as EBIT."""
    _, _, facts = world
    d = date(2026, 3, 20)
    for m in ("revenue", "ebit", "ebitda", "net_debt", "roic"):
        r = normalized(facts["bank"], m, d)
        assert r.status == "unavailable" and "DATA NOT AVAILABLE" in r.reason, m
    assert normalized(facts["bank"], "pretax_income", d).value == 3_000_000.0
    assert normalized(facts["bank"], "net_income", d).value == 2_100_000.0
    eq = normalized(facts["bank"], "total_equity", d)
    assert (eq.value, eq.components[0]["source_concept"]) == (12_000_000.0, "2.07")
    assert normalized(facts["bank"], "roe", d).value == pytest.approx(2_100 / 12_000)


def test_normalization_never_changes_the_original_facts(world):
    s, ids, facts = world
    n = s.scalar(select(func.count()).select_from(FundamentalFact))
    before = pit.load_company_facts(s, ids["cvm"])
    for m in ("revenue", "roic", "net_debt"):
        normalized(facts["cvm"], m, date(2026, 3, 20))
    assert s.scalar(select(func.count()).select_from(FundamentalFact)) == n
    assert pit.load_company_facts(s, ids["cvm"]).equals(before)


def test_sec_exchanges_are_deduplicated(db_session, tmp_path):
    """A filer with many listed series (e.g. preferred shares) states one exchange per ticker at the SEC."""
    import json

    from lmf_quant.database.models import CompanyRegistration
    from lmf_quant.fundamentals.sec import SECEdgarProvider
    from lmf_quant.services import fundamentals as fsvc
    from tests.fundamentals_world import sec_testco

    raw = sec_testco(q1=False)
    b = json.loads(raw.content)
    b["submissions"]["exchanges"] = ["NYSE"] * 16 + ["OTC"]
    raw.content = json.dumps(b).encode()
    fsvc.ingest_sec_company(db_session, SECEdgarProvider(user_agent="lmf-quant t@example.org"), raw=raw,
                            data_dir=str(tmp_path))
    reg = db_session.scalar(select(CompanyRegistration).where(CompanyRegistration.regulator == "SEC"))
    assert reg.market_type == "NYSE; OTC"


def test_sec_filings_keep_acceptance_time_and_availability_basis(world):
    s, ids, _ = world
    rows = {f.document_id: f for f in s.scalars(select(Filing).where(Filing.company_id == ids["sec"]))}
    k = rows[K10]
    assert k.accepted_at.isoformat() == "2026-02-20T15:00:00+00:00" and k.availability_date == date(2026, 2, 20)
    assert "10:00 ET" in k.availability_basis and "same NYSE session" in k.availability_basis
    q = rows["0009999999-26-000020"]
    assert q.availability_date == date(2026, 5, 4) and "next NYSE session" in q.availability_basis
