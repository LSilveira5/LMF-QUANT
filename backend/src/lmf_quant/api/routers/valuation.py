"""Valuation (v2.0): DCF starting point of a company and the DCF calculator (docs/contracts/v2_valuation.md)."""

from datetime import UTC, date, datetime

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile
from sqlalchemy.orm import Session

from lmf_quant.api.limits import read_upload
from lmf_quant.api.routers.fundamentals import _company, _company_out
from lmf_quant.database.session import get_session
from lmf_quant.fundamentals import pit
from lmf_quant.services import three_statement as model
from lmf_quant.services import valuation as svc
from lmf_quant.valuation.workbook import MAX_BYTES

XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

router = APIRouter(prefix="/valuation", tags=["valuation"])


@router.get("/base/{tax_id}")
def base(tax_id: str, as_of: date | None = Query(None, description="Virtual date (default: today)"),
         id_type: str = "CNPJ", session: Session = Depends(get_session)):
    """Reported starting point of a DCF for a company, as known on ``as_of``."""
    c = _company(session, tax_id, id_type)
    day = pit._check_as_of(as_of or datetime.now(UTC).date())
    return {"company": _company_out(session, c), "base": svc.base(pit.load_company_facts(session, c.id, day), day)}


@router.post("/dcf")
def dcf(body: svc.ValuationRequest):
    """Runs the assumption set: base case, scenarios, sensitivity, multiples, reverse DCF and Monte Carlo."""
    return svc.compute(body)


@router.get("/model/{tax_id}/template")
def model_template(tax_id: str, as_of: date | None = Query(None, description="Virtual date (default: today)"),
                   years: int = Query(5, ge=1, le=15), id_type: str = "CNPJ",
                   session: Session = Depends(get_session)):
    """Spreadsheet of the three-statement model, pre-filled with what the company reported as known on ``as_of``."""
    c = _company(session, tax_id, id_type)
    day = pit._check_as_of(as_of or datetime.now(UTC).date())
    content = model.template(pit.load_company_facts(session, c.id, day), day, years, c.trade_name or c.legal_name)
    return Response(content, media_type=XLSX,
                    headers={"Content-Disposition": f'attachment; filename="modelo_{c.tax_id}_{day}.xlsx"'})


@router.post("/model")
def model_run(file: UploadFile = File(..., description="The filled template (.xlsx)"),
              format: str = Query("json", pattern="^(json|xlsx)$")):
    """Runs a filled template: income statement, cash flow, balance sheet and valuation. ``format=xlsx`` returns the
    same workbook with the result sheets added. Nothing is stored."""
    content = read_upload(file, MAX_BYTES, "valuation workbook")
    if format == "xlsx":
        return Response(model.run_workbook(content), media_type=XLSX,
                        headers={"Content-Disposition": 'attachment; filename="modelo_resultado.xlsx"'})
    return model.run(content)
