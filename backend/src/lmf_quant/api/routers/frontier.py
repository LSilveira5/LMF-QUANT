"""Efficient frontier of assets and fixed-income blocks (v2.0). Contract: docs/contracts/v2_frontier.md."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from lmf_quant.database.session import get_session
from lmf_quant.services import frontier as svc

router = APIRouter(prefix="/frontier", tags=["frontier"])


@router.get("/blocks")
def blocks(session: Session = Depends(get_session)):
    """Fixed-income blocks that can enter a frontier (sub-indices of Tesouro bonds by type and maturity band)."""
    return {"blocks": svc.block_catalog(session), "rule": svc.fb.RULE,
            "note": "Equal-weighted sub-indices of Tesouro Direto bonds; not ANBIMA IMA indices."}


@router.post("")
def frontier(body: svc.FrontierRequest, session: Session = Depends(get_session)):
    """Mean-variance efficient frontier of the chosen items over a window. Nothing is stored except the market data
    the computation had to download."""
    out = svc.compute(session, body)
    session.commit()          # bars downloaded on demand are kept
    return out
