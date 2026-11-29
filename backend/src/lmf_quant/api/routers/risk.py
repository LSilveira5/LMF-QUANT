"""Portfolio risk tools that do not need a backtest."""

from datetime import date

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from lmf_quant.database.session import get_session
from lmf_quant.risk.fixed_income import portfolio_rate_risk

router = APIRouter(prefix="/risk", tags=["risk"])


class FixedIncomeRiskRequest(BaseModel):
    holdings: dict[str, float] = Field(..., min_length=1, description="{symbol: market value}")
    valuation_date: date


@router.post("/fixed-income")
def fixed_income(body: FixedIncomeRiskRequest, session: Session = Depends(get_session)):
    """Durations, convexity, DV01, key rate durations and curve exposure of a set of holdings,
    from the stored quotes (latest on or before the date) and zero curves."""
    return portfolio_rate_risk(session, {k.upper(): v for k, v in body.holdings.items()}, body.valuation_date)
