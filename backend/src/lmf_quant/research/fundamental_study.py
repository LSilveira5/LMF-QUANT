"""Fundamental extraction study (phase B, block 10E): normalized metrics of the configuration's assets at given
past dates, point-in-time, as an experiment - so the facts it read are frozen in the dataset snapshot and a
reproduction serves exactly them (filings ingested after the snapshot, restatements included, are ignored).

Every row keeps the metric's provenance (source concepts and documents), so a reproduction is compared value
by value, sources included.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from lmf_quant.core.errors import AmbiguousSymbolError, DataUnavailableError, ValidationError
from lmf_quant.fundamentals.normalization import MAPPING_VERSION, METRICS, normalized
from lmf_quant.fundamentals.pit import AVAILABILITY_RULE


class FundamentalStudy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["fundamentals"] = "fundamentals"
    metrics: list[str] = Field(..., min_length=1, max_length=20, description=f"Normalized metrics: {METRICS}")
    as_of_dates: list[date] = Field(..., min_length=1, max_length=120, description="Virtual dates of the queries")
    basis: Literal["ttm", "fy"] = "ttm"

    @field_validator("metrics")
    @classmethod
    def _known(cls, v):
        bad = [m for m in v if m not in METRICS]
        if bad:
            raise ValueError(f"unknown metrics {bad}; available: {list(METRICS)}")
        return v


def _json(v):
    return json.loads(json.dumps(v, default=str))


def run_fundamental_study(data, symbols: list[str], study: FundamentalStudy) -> dict:
    """``data``: the data service (live recording or snapshot). Rows: symbol x as_of x metric."""
    today = getattr(data, "today", None)
    future = [d for d in study.as_of_dates if today is not None and d >= today]
    if future:
        raise ValidationError(f"as_of dates {future} are not in the past (data known up to {today}).")
    rows = []
    # historical resolution (B3.2.1): the listing that carried the symbol at some time in the queried dates
    period = (min(study.as_of_dates), max(study.as_of_dates))
    for sym in symbols:
        try:
            asset, _ = data.resolve_asset(sym, period=period)
            reason = "DATA NOT AVAILABLE: no issuer linked to this listing's security"
        except AmbiguousSymbolError:
            raise
        except (DataUnavailableError, ValidationError) as exc:   # not carried then / not registered: per row
            asset, reason = None, str(exc)
        company = data.company_of(asset) if asset is not None else None
        if company is None:
            for d in study.as_of_dates:
                for m in study.metrics:
                    rows.append({"symbol": sym, "company": None, "as_of": d, "metric": m, "status": "unavailable",
                                 "reason": reason})
            continue
        facts = data.company_facts(company["company_id"])
        for d in sorted(study.as_of_dates):
            for m in study.metrics:
                r = normalized(facts, m, d, basis=study.basis).to_dict()
                rows.append({"symbol": sym, "company": f"{company['tax_id_type']}:{company['tax_id']}", **r})
    return _json({"mapping_version": MAPPING_VERSION, "basis": study.basis, "availability_rule": AVAILABILITY_RULE,
                  "rows": rows})
