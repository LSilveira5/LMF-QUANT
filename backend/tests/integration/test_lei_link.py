"""LEI enrichment stored as a company_registrations row (no schema change); exact CNPJ match only."""

import json
from pathlib import Path

import httpx
import pytest
from sqlalchemy import select

from lmf_quant.data.providers.gleif import GLEIFProvider
from lmf_quant.database.models import Company, CompanyRegistration
from lmf_quant.services.lei import link_company_lei

pytestmark = pytest.mark.integration
FIX = Path(__file__).parents[1] / "fixtures" / "gleif" / "petrobras_cnpj.json"


def provider(body):
    prov = GLEIFProvider(rate_limit_per_minute=0)
    prov._get = lambda url, params: httpx.Response(200, json=body)  # noqa: SLF001
    return prov


def company(s, tax_id, name="X", tax_id_type="CNPJ"):
    c = Company(tax_id_type=tax_id_type, tax_id=tax_id, country="BR", legal_name=name, source="test")
    s.add(c)
    s.flush()
    return c


def copy(obj):
    return json.loads(json.dumps(obj))


def test_link_refresh_conflict_and_misses(db_session):
    s = db_session
    body = json.loads(FIX.read_text(encoding="utf-8"))
    petr = company(s, "33000167000101", "Petrobras (local name; irrelevant for the match)")
    out = link_company_lei(s, petr, provider(body))
    assert out["outcome"] == "linked" and out["lei"] == "5493000J801JZRCMFE49"
    row = s.scalar(select(CompanyRegistration).where(CompanyRegistration.regulator == "GLEIF"))
    assert row.company_id == petr.id and row.code == "5493000J801JZRCMFE49" and row.status == "ISSUED"
    assert str(row.registration_date) == "2013-05-27" and "RA000681" in row.source and row.retrieved_at
    assert link_company_lei(s, petr, provider(body))["outcome"] == "refreshed"

    # another company whose (synthetic) lookup returns the same LEI: conflict, nothing changed
    other = company(s, "11111111000111")
    synthetic = copy(body)
    synthetic["data"][0]["attributes"]["entity"]["registeredAs"] = "11.111.111/0001-11"
    assert link_company_lei(s, other, provider(synthetic))["outcome"] == "conflict"
    owners = s.scalars(select(CompanyRegistration.company_id).where(CompanyRegistration.regulator == "GLEIF")).all()
    assert owners == [petr.id]

    # exact identifier only: another CNPJ with the same NAME is never linked
    same_name = company(s, "22222222000122", "PETROLEO BRASILEIRO S A PETROBRAS")
    assert link_company_lei(s, same_name, provider(body))["outcome"] == "not_found"

    # ambiguous: two records for one CNPJ (synthetic) -> nothing stored
    two = copy(body)
    two["data"].append(copy(two["data"][0]))
    two["data"][1]["attributes"]["lei"] = "549300CTUU1RFXHQJE44"
    two["meta"]["pagination"]["total"] = 2
    amb = link_company_lei(s, petr, provider(two))
    assert amb["outcome"] == "ambiguous" and len(amb["leis"]) == 2
    assert link_company_lei(s, company(s, "123", tax_id_type="EIN"), provider(body))["outcome"] == "unsupported"
